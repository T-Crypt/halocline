// src/core/staged_copy.cpp - see include/halo/core/staged_copy.hpp.
#include "halo/core/staged_copy.hpp"

#include "halo/core/host_plan.hpp"
#include "halo/core/on_device.hpp"
#include "halo/log.hpp"
#include "halo/platform/memory.hpp"

#include <algorithm>

namespace halo::core {

StagedCopy::~StagedCopy() { release(); }

void StagedCopy::release() {
    for (int b = 0; b < kBufs; ++b) {
        if (buf_[b] != nullptr) {
            if (pageable_) halo::platform::free_aligned(buf_[b]);
            else cudaFreeHost(buf_[b]);
        }
        buf_[b] = nullptr;
        live_[b] = false;
    }
    pageable_ = false;
    if (src_dev_ >= 0) {
        const OnDevice on(src_dev_);
        if (src_stream_ != nullptr) { cudaStreamSynchronize(src_stream_); cudaStreamDestroy(src_stream_); }
        for (cudaEvent_t& e : d2h_) { if (e != nullptr) cudaEventDestroy(e); e = nullptr; }
    }
    if (dst_dev_ >= 0) {
        const OnDevice on(dst_dev_);
        if (dst_stream_ != nullptr) { cudaStreamSynchronize(dst_stream_); cudaStreamDestroy(dst_stream_); }
        for (cudaEvent_t& e : h2d_) { if (e != nullptr) cudaEventDestroy(e); e = nullptr; }
    }
    src_stream_ = dst_stream_ = nullptr;
    src_dev_ = dst_dev_ = -1;
}

bool StagedCopy::init(int src_dev, int dst_dev, size_t piece_bytes, std::string& err) {
    release();
    src_dev_ = src_dev;
    dst_dev_ = dst_dev;
    piece_ = piece_bytes;
    if (piece_ == 0) {
        release();
        err = "a staged copy between two cards: zero-byte pieces";
        return false;
    }
    // The staging buffers: pinned when the page-lock budget and the driver allow it (the path of before); otherwise
    // pageable memory with synchronous copies in copy() (the "pageable fallback" line).
    uint64_t room = 0, registered = 0;
    std::string why;
    bool pinned = halo::platform::pin_budget_allows((uint64_t) piece_ * kBufs, room, why);
    if (pinned) {
        for (int b = 0; b < kBufs; ++b) {
            if (host_alloc((void**) &buf_[b], piece_, cudaHostAllocPortable) != cudaSuccess) {
                const cudaError_t e = cudaGetLastError();
                why = e == cudaSuccess ? "host allocation refused" : cudaGetErrorString(e);
                pinned = false;
                break;
            }
            registered += piece_;
        }
    }
    const halo::platform::PinVerdict pv = halo::platform::pin_verdict("staged copy buffers",
                                                                      (uint64_t) piece_ * kBufs,
                                                                      pinned ? registered : 0, room, why);
    if (pv.backing != halo::platform::PinBacking::Pinned) {
        for (int b = 0; b < kBufs; ++b) {
            if (buf_[b] != nullptr) cudaFreeHost(buf_[b]);
            buf_[b] = nullptr;
        }
        pageable_ = true;
        if (!pv.line.empty()) halo::log::warn("halo", "%s", pv.line.c_str());
        for (int b = 0; b < kBufs; ++b) {
            buf_[b] = (uint8_t*) halo::platform::alloc_aligned(piece_, 4096);
            if (buf_[b] == nullptr) {
                release();
                err = "a staged copy between two cards: its staging buffers";
                return false;
            }
        }
    }
    bool ok = true;
    {
        const OnDevice on(src_dev_);
        ok = ok && cudaStreamCreateWithFlags(&src_stream_, cudaStreamNonBlocking) == cudaSuccess;
        for (int b = 0; ok && b < kBufs; ++b) ok = cudaEventCreateWithFlags(&d2h_[b], cudaEventDisableTiming) == cudaSuccess;
    }
    {
        const OnDevice on(dst_dev_);
        ok = ok && cudaStreamCreateWithFlags(&dst_stream_, cudaStreamNonBlocking) == cudaSuccess;
        for (int b = 0; ok && b < kBufs; ++b) ok = cudaEventCreateWithFlags(&h2d_[b], cudaEventDisableTiming) == cudaSuccess;
    }
    if (!ok) {
        (void) cudaGetLastError();
        release();
        err = "a staged copy between two cards: its pinned buffers or streams";
        return false;
    }
    return true;
}

namespace {
bool is_host(const void* p) {
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return a.type == cudaMemoryTypeHost;
}
}  // namespace

bool StagedCopy::copy(void* dst, const void* src, uint64_t bytes, std::string& err) {
    if (pageable_) {
        // the pageable fallback: every piece is copied synchronously through a pageable staging buffer
        for (uint64_t at = 0; at < bytes;) {
            const size_t n = (size_t) std::min<uint64_t>(piece_, bytes - at);
            const int b = next_;
            next_ = (next_ + 1) % kBufs;
            bool ok = true;
            {
                const OnDevice on(src_dev_);
                ok = cudaMemcpy(buf_[b], (const uint8_t*) src + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            }
            {
                const OnDevice on(dst_dev_);
                ok = ok && cudaMemcpy((uint8_t*) dst + at, buf_[b], n, cudaMemcpyHostToDevice) == cudaSuccess;
            }
            if (!ok) {
                err = std::string("a staged copy between two cards: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            at += n;
        }
        return true;
    }
    // pinned host memory on one side: one copy over that card's link, ordered on the destination stream
    if (bytes > 0 && (is_host(src) || is_host(dst))) {
        bool ok = true;
        if (is_host(src)) {
            const OnDevice on(dst_dev_);
            ok = cudaMemcpyAsync(dst, src, (size_t) bytes, cudaMemcpyHostToDevice, dst_stream_) == cudaSuccess;
        } else {
            const int b = next_;
            next_ = (next_ + 1) % kBufs;
            {
                const OnDevice on(src_dev_);
                ok = cudaMemcpyAsync(dst, src, (size_t) bytes, cudaMemcpyDeviceToHost, src_stream_) == cudaSuccess &&
                     cudaEventRecord(d2h_[b], src_stream_) == cudaSuccess;
            }
            const OnDevice on(dst_dev_);
            ok = ok && cudaStreamWaitEvent(dst_stream_, d2h_[b], 0) == cudaSuccess &&
                 cudaEventRecord(h2d_[b], dst_stream_) == cudaSuccess;
            live_[b] = ok;
        }
        if (!ok) err = std::string("a staged copy between two cards: ") + cudaGetErrorString(cudaGetLastError());
        return ok;
    }
    for (uint64_t at = 0; at < bytes;) {
        const size_t n = (size_t) std::min<uint64_t>(piece_, bytes - at);
        const int b = next_;
        next_ = (next_ + 1) % kBufs;
        bool ok = true;
        {
            const OnDevice on(src_dev_);
            if (live_[b]) ok = cudaStreamWaitEvent(src_stream_, h2d_[b], 0) == cudaSuccess;   // the buffer's last upload
            ok = ok && cudaMemcpyAsync(buf_[b], (const uint8_t*) src + at, n, cudaMemcpyDeviceToHost, src_stream_) == cudaSuccess &&
                 cudaEventRecord(d2h_[b], src_stream_) == cudaSuccess;
        }
        {
            const OnDevice on(dst_dev_);
            ok = ok && cudaStreamWaitEvent(dst_stream_, d2h_[b], 0) == cudaSuccess &&
                 cudaMemcpyAsync((uint8_t*) dst + at, buf_[b], n, cudaMemcpyHostToDevice, dst_stream_) == cudaSuccess &&
                 cudaEventRecord(h2d_[b], dst_stream_) == cudaSuccess;
        }
        if (!ok) {
            err = std::string("a staged copy between two cards: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        live_[b] = true;
        at += n;
    }
    return true;
}

bool StagedCopy::wait(std::string& err) {
    const OnDevice on(dst_dev_);
    if (cudaStreamSynchronize(dst_stream_) != cudaSuccess) {
        err = std::string("a staged copy between two cards: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

}  // namespace halo::core
