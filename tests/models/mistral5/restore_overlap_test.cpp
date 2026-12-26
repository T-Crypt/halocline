// tests/models/mistral5/restore_overlap_test.cpp - deferred verify-state restore ordering and copy cost.
//
// settle() queues the 31.65 MB GDP/conv slot->state copy on a side stream so the MTP draft graph runs while it
// lands.  This focused GPU test checks that protocol: the copy waits for the source slot's writes on the main
// stream, a consumer stream waits the done event before reading the restored state, and a later overwrite on the
// consumer stream stays ordered after the copy.  It also reports the median device time of the copy that the
// overlap hides.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
constexpr size_t kGdpBytes = (size_t) 32 * 24 * 64 * 128 * 4;
constexpr size_t kConvBytes = (size_t) 32 * 3 * 16896 * 4;
constexpr size_t kTotalBytes = kGdpBytes + kConvBytes;
constexpr size_t kChunk = (size_t) 16 * 1024;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("FAIL %s: %s\n", what, cudaGetErrorString(e));
    ++failures;
    return false;
}

bool all_bytes(const std::vector<uint8_t>& v, uint8_t value) {
    for (uint8_t b : v)
        if (b != value) return false;
    return true;
}

bool copy_side(cudaStream_t side, cudaEvent_t start, cudaEvent_t end, uint8_t* src_gdp, uint8_t* src_conv,
               uint8_t* dst_gdp, uint8_t* dst_conv) {
    if (start != nullptr && !ck(cudaEventRecord(start, side), "record start")) return false;
    if (!ck(cudaMemcpyAsync(dst_gdp, src_gdp, kGdpBytes, cudaMemcpyDeviceToDevice, side), "gdp copy")) return false;
    if (!ck(cudaMemcpyAsync(dst_conv, src_conv, kConvBytes, cudaMemcpyDeviceToDevice, side), "conv copy")) return false;
    if (end != nullptr) {
        if (start != nullptr && !ck(cudaEventRecord(end, side), "record end")) return false;
    }
    return true;
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    cudaStream_t main_stream = nullptr, side = nullptr;
    cudaEvent_t src_ready = nullptr, done = nullptr, t_start = nullptr, t_end = nullptr;
    uint8_t *src_gdp = nullptr, *src_conv = nullptr, *dst_gdp = nullptr, *dst_conv = nullptr;
    bool ok = ck(cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking), "main stream") &&
              ck(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking), "side stream") &&
              ck(cudaEventCreateWithFlags(&src_ready, cudaEventDisableTiming), "src event") &&
              ck(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "done event") &&
              ck(cudaEventCreate(&t_start), "start event") && ck(cudaEventCreate(&t_end), "end event") &&
              ck(cudaMalloc((void**) &src_gdp, kGdpBytes), "src gdp") &&
              ck(cudaMalloc((void**) &src_conv, kConvBytes), "src conv") &&
              ck(cudaMalloc((void**) &dst_gdp, kGdpBytes), "dst gdp") &&
              ck(cudaMalloc((void**) &dst_conv, kConvBytes), "dst conv");
    if (!ok) return 1;

    // Source slot is written on the main stream, the restore copy waits for it, and the consumer stream waits
    // the done event before it reads the restored state back.
    const uint8_t kGdpFill = 0x5a, kConvFill = 0xa5;
    ok = ck(cudaMemsetAsync(src_gdp, kGdpFill, kGdpBytes, main_stream), "fill gdp") &&
         ck(cudaMemsetAsync(src_conv, kConvFill, kConvBytes, main_stream), "fill conv") &&
         ck(cudaMemsetAsync(dst_gdp, 0, kGdpBytes, main_stream), "zero dst gdp") &&
         ck(cudaMemsetAsync(dst_conv, 0, kConvBytes, main_stream), "zero dst conv") &&
         ck(cudaEventRecord(src_ready, main_stream), "record src ready") &&
         ck(cudaStreamWaitEvent(side, src_ready, 0), "side waits source") &&
         copy_side(side, nullptr, nullptr, src_gdp, src_conv, dst_gdp, dst_conv) &&
         ck(cudaEventRecord(done, side), "record done") &&
         ck(cudaStreamWaitEvent(main_stream, done, 0), "consumer waits done");
    std::vector<uint8_t> h_gdp((size_t) (kGdpBytes / 4)), h_conv((size_t) (kConvBytes / 4));
    if (ok) {
        ok = ck(cudaMemcpyAsync(h_gdp.data(), dst_gdp, kGdpBytes / 4, cudaMemcpyDeviceToHost, main_stream),
                "read gdp") &&
             ck(cudaMemcpyAsync(h_conv.data(), dst_conv, kConvBytes / 4, cudaMemcpyDeviceToHost, main_stream),
                "read conv") &&
             ck(cudaStreamSynchronize(main_stream), "consumer sync");
    }
    if (ok) {
        check(all_bytes(h_gdp, kGdpFill), "ordered copy restored the GDP state");
        check(all_bytes(h_conv, kConvFill), "ordered copy restored the conv state");
    }

    // A later target write ordered after the wait must not be overtaken by the side copy.
    if (ok) {
        ok = ck(cudaMemsetAsync(src_gdp, 0x11, kGdpBytes, main_stream), "source update") &&
             ck(cudaEventRecord(src_ready, main_stream), "record source update") &&
             ck(cudaStreamWaitEvent(side, src_ready, 0), "side waits source update") &&
             copy_side(side, nullptr, nullptr, src_gdp, src_conv, dst_gdp, dst_conv) &&
             ck(cudaEventRecord(done, side), "record done 2") &&
             ck(cudaStreamWaitEvent(main_stream, done, 0), "consumer waits done 2") &&
             ck(cudaMemsetAsync(dst_gdp, 0xcc, kGdpBytes, main_stream), "consumer overwrites gdp") &&
             ck(cudaMemcpyAsync(h_gdp.data(), dst_gdp, kGdpBytes / 4, cudaMemcpyDeviceToHost, main_stream),
                "read overwritten gdp") &&
             ck(cudaStreamSynchronize(main_stream), "consumer sync 2");
    }
    if (ok) check(all_bytes(h_gdp, 0xcc), "consumer write stays ordered after the restore copy");

    // The copy time is what the draft graph shadow hides on a partial accept.
    std::vector<float> times;
    if (ok) {
        for (int i = 0; i < 5; ++i)
            ok = ok && copy_side(side, nullptr, nullptr, src_gdp, src_conv, dst_gdp, dst_conv);
        if (ok) ok = ck(cudaStreamSynchronize(side), "warmup sync");
        for (int i = 0; i < 40 && ok; ++i) {
            ok = copy_side(side, t_start, t_end, src_gdp, src_conv, dst_gdp, dst_conv);
            if (ok) ok = ck(cudaEventSynchronize(t_end), "timing sync");
            float ms = 0.0f;
            if (ok) ok = ck(cudaEventElapsedTime(&ms, t_start, t_end), "elapsed");
            if (ok) times.push_back(ms);
        }
    }
    if (ok && !times.empty()) {
        std::sort(times.begin(), times.end());
        const float median = times[times.size() / 2];
        std::printf("restore copy: %zu bytes, median %.3f ms (%.1f GB/s), min %.3f ms, max %.3f ms\n",
                    kTotalBytes, (double) median, (double) kTotalBytes / (median * 1e6), (double) times.front(),
                    (double) times.back());
    }

    if (dst_conv != nullptr) cudaFree(dst_conv);
    if (dst_gdp != nullptr) cudaFree(dst_gdp);
    if (src_conv != nullptr) cudaFree(src_conv);
    if (src_gdp != nullptr) cudaFree(src_gdp);
    if (t_end != nullptr) cudaEventDestroy(t_end);
    if (t_start != nullptr) cudaEventDestroy(t_start);
    if (done != nullptr) cudaEventDestroy(done);
    if (src_ready != nullptr) cudaEventDestroy(src_ready);
    if (side != nullptr) cudaStreamDestroy(side);
    if (main_stream != nullptr) cudaStreamDestroy(main_stream);
    if (failures != 0) return 1;
    std::printf("deferred restore overlap protocol: PASS\n");
    return 0;
}
