// tests/models/mistral5/sparse_bypass_gpu_test.cpp - the short-prefix bypass on the card (GPU).
//
// Section 1, no pack: the sparse attention kernel's contiguous mode (idx == nullptr, the bypass path) against
// the same kernel with an identity index table (bitwise), and against a CPU reference that dequantizes the
// BF16 cache and accumulates in double.
// Section 2, with a pack: one fixed 12-token prompt through the real engine with --diag-sparse-force full
// and bypass, greedy picks printed side by side. The comparison is printed, not asserted: whether the two
// visit orders keep the output is exactly what the pending greedy-identity and KLD gates in
// branches/halo-mistral/SHORT-PREFIX.md decide.
// Needs a GPU; section 2 also needs a mistral5 pack (argument or HALO_MISTRAL5_PACK). Exits 77 without a GPU.
#include "halo/kernels/bf16_bits.hpp"
#include "halo/model/adapter.hpp"
#include "halo/models/mistral5/kernels.hpp"
#include "halo/models/mistral5/options.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

// as builtin.cpp declares it: the model's own headers stay out of the shared registration file
namespace halo::models::mistral5 {
std::unique_ptr<halo::model::ModelAdapter> make_adapter();
}  // namespace halo::models::mistral5

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
bool same_bits(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

constexpr int kHeads = 16;
constexpr int kHeadDim = 256;
constexpr float kScale = 1.0f / 16.0f;

// Section 1: the kernel's contiguous mode against the identity index table and a double CPU reference.
template <int kPositions>
void kernel_section() {
    using namespace halo::models::mistral5::kernels;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> q((size_t) kHeads * kHeadDim);
    for (float& v : q) v = dist(rng);
    std::vector<uint16_t> kc((size_t) kPositions * kHeadDim), vc((size_t) kPositions * kHeadDim);
    std::vector<float> kref((size_t) kPositions * kHeadDim), vref((size_t) kPositions * kHeadDim);
    for (size_t i = 0; i < kc.size(); ++i) {
        kref[i] = dist(rng);
        vref[i] = dist(rng);
        kc[i] = halo::kernels::bf16_from_f32(kref[i]);
        vc[i] = halo::kernels::bf16_from_f32(vref[i]);
        // the reference reads the cache's bf16 values, not the unrounded samples
        kref[i] = halo::kernels::f32_from_bf16(kc[i]);
        vref[i] = halo::kernels::f32_from_bf16(vc[i]);
    }
    std::vector<int32_t> identity((size_t) kPositions);
    for (int j = 0; j < kPositions; ++j) identity[(size_t) j] = j;

    float* dq = nullptr;
    uint16_t *dkc = nullptr, *dvc = nullptr;
    int32_t* didx = nullptr;
    float *dout_id = nullptr, *dout_ct = nullptr;
    check(cudaMalloc((void**) &dq, q.size() * 4) == cudaSuccess, "malloc q");
    check(cudaMalloc((void**) &dkc, kc.size() * 2) == cudaSuccess, "malloc kc");
    check(cudaMalloc((void**) &dvc, vc.size() * 2) == cudaSuccess, "malloc vc");
    check(cudaMalloc((void**) &didx, identity.size() * 4) == cudaSuccess, "malloc idx");
    check(cudaMalloc((void**) &dout_id, q.size() * 4) == cudaSuccess, "malloc out identity");
    check(cudaMalloc((void**) &dout_ct, q.size() * 4) == cudaSuccess, "malloc out contiguous");
    cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dkc, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvc, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(didx, identity.data(), identity.size() * 4, cudaMemcpyHostToDevice);

    sparse_attn(dq, dkc, dvc, didx, kPositions, 1, kHeads, kHeadDim, kScale, dout_id, nullptr);
    sparse_attn(dq, dkc, dvc, nullptr, kPositions, 1, kHeads, kHeadDim, kScale, dout_ct, nullptr);
    std::vector<float> got_id(q.size()), got_ct(q.size());
    check(cudaDeviceSynchronize() == cudaSuccess, "attention sync");
    check(cudaMemcpy(got_id.data(), dout_id, got_id.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "identity copy");
    check(cudaMemcpy(got_ct.data(), dout_ct, got_ct.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "contiguous copy");
    bool bitwise = true;
    for (size_t i = 0; i < got_id.size(); ++i) bitwise = bitwise && same_bits(got_id[i], got_ct[i]);
    check(bitwise, "contiguous mode is bitwise the identity index table");

    // Increasing scores force the opposite visit order without changing the selected set.
    std::vector<float> scores(kPositions);
    for (int j = 0; j < kPositions; ++j) scores[j] = (float) j;
    constexpr int cap = 2048;
    int32_t* ranked = nullptr;
    check(cudaMalloc((void**) &ranked, cap * sizeof(int32_t)) == cudaSuccess, "malloc ranked");
    check(cudaMemcpy(dout_id, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
          "scores copy");
    indexer_topk(dout_id, 1, 0, kPositions, 0, cap, ranked, nullptr);
    std::vector<int32_t> order(kPositions);
    check(cudaMemcpy(order.data(), ranked, order.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess,
          "ranked indices copy");
    for (int j = 0; j < kPositions; ++j) check(order[j] == kPositions - 1 - j, "rank order");
    sparse_attn(dq, dkc, dvc, ranked, kPositions, 1, kHeads, kHeadDim, kScale, dout_id, nullptr);
    check(cudaMemcpy(got_id.data(), dout_id, got_id.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "ranked copy");
    check(cudaFree(ranked) == cudaSuccess, "free ranked");

    double rank_abs = 0.0, rank_rel = 0.0;
    std::printf("positions %d\n", kPositions);
    static_assert(kPositions <= cap && cap <= kHeads * kHeadDim);
    double max_abs = 0.0, max_rel = 0.0;
    for (int h = 0; h < kHeads; ++h) {
        double s[(size_t) kPositions];
        double m = -1e300;
        for (int j = 0; j < kPositions; ++j) {
            double dot = 0.0;
            for (int d = 0; d < kHeadDim; ++d)
                dot += (double) q[(size_t) h * kHeadDim + d] * (double) kref[(size_t) j * kHeadDim + d];
            s[j] = dot * kScale;
            if (s[j] > m) m = s[j];
        }
        double e[(size_t) kPositions], sum = 0.0;
        for (int j = 0; j < kPositions; ++j) {
            e[j] = std::exp(s[j] - m);
            sum += e[j];
        }
        for (int d = 0; d < kHeadDim; ++d) {
            double acc = 0.0;
            for (int j = 0; j < kPositions; ++j) acc += (e[j] / sum) * (double) vref[(size_t) j * kHeadDim + d];
            const double got = (double) got_ct[(size_t) h * kHeadDim + d];
            const double abs = std::fabs(got - acc);
            const double rel = abs / (std::fabs(acc) > 1e-3 ? std::fabs(acc) : 1e-3);
            const double ordered = got_id[(size_t) h * kHeadDim + d];
            check(std::isfinite(got) && std::isfinite(ordered), "finite attention");
            const double delta = std::fabs(got - ordered);
            const double relative = delta / (std::fabs(ordered) > 1e-3 ? std::fabs(ordered) : 1e-3);
            if (delta > rank_abs) rank_abs = delta;
            if (relative > rank_rel) rank_rel = relative;
            if (abs > max_abs) max_abs = abs;
            if (rel > max_rel) max_rel = rel;
        }
    }
    std::printf("sparse_attn contiguous vs CPU double reference: max abs %.3e, max rel %.3e\n", max_abs, max_rel);
    check(max_rel < 1e-4 && max_abs < 1e-4, "contiguous mode matches the double CPU reference");
    std::printf("contiguous vs ranked: max abs %.3e, max rel %.3e\n", rank_abs, rank_rel);
    check(rank_rel < 1e-4 && rank_abs < 1e-4, "contiguous mode matches ranked attention within tolerance");

    cudaFree(dq); cudaFree(dkc); cudaFree(dvc); cudaFree(didx); cudaFree(dout_id); cudaFree(dout_ct);
}

// Section 2: one fixed 12-token prompt through the real engine in one forced mode.
std::vector<int32_t> engine_section(const std::string& pack, const char* force) {
    const std::unique_ptr<halo::model::ModelAdapter> a = halo::models::mistral5::make_adapter();
    halo::model::LoadRequest req;
    req.paths = {pack};
    auto options = std::make_shared<halo::models::mistral5::LoadOptions>();
    options->diag_sparse_force = force;
    req.model_options = options;
    req.max_context = 4096;
    req.draft = false;
    req.spec = 0;
    std::unique_ptr<halo::model::LoadedModel> loaded;
    if (const halo::model::Result e = a->load(req, loaded); !e.ok()) {
        std::fprintf(stderr, "load (%s): %s\n", force, e.message.c_str());
        ++failures;
        return {};
    }
    std::unique_ptr<halo::model::ModelSession> s;
    if (const halo::model::Result e = loaded->make_session(s); !e.ok() || !s->prepare().ok()) {
        std::fprintf(stderr, "session (%s): %s\n", force, e.message.c_str());
        ++failures;
        return {};
    }
    const int32_t prompt[12] = {451, 8923, 17, 3401, 905, 12, 88, 2, 4501, 66, 931, 7};
    halo::model::PrefillRequest p;
    p.tokens = prompt;
    p.n_tokens = 11;
    p.total_tokens = 11;
    if (const halo::model::Result e = s->prefill_chunk(p); !e.ok()) {
        std::fprintf(stderr, "prefill (%s): %s\n", force, e.message.c_str());
        ++failures;
        return {};
    }
    std::vector<int32_t> picks;
    int32_t tok = prompt[11];
    for (int64_t pos = 11; pos < 19; ++pos) {
        int32_t next = -1;
        halo::model::DecodeRequest r;
        r.tokens = &tok;
        r.n_tokens = 1;
        r.pos = pos;
        r.next_token = &next;
        if (const halo::model::Result e = s->decode_window(r); !e.ok()) {
            std::fprintf(stderr, "decode (%s): %s\n", force, e.message.c_str());
            ++failures;
            break;
        }
        picks.push_back(next);
        tok = next;
    }
    // the session must free its device memory before the next forced load
    s.reset();
    loaded.reset();
    cudaDeviceSynchronize();
    return picks;
}

void streamed_growth(const std::string& pack) {
    auto adapter = halo::models::mistral5::make_adapter();
    halo::model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 4096;
    req.kv_resident = 128;
    req.prefill_given = true;
    req.prefill_chunk = 128;
    req.expert_cache = 4096;
    req.adapt_swaps = 0;
    std::vector<int32_t> ids(257);
    for (int i = 0; i < (int) ids.size(); ++i) ids[i] = 451 + i % 12;
    std::vector<float> reference(262144), grown(reference.size());
    for (bool reuse : {false, true}) {
        // Both paths must start with the same expert placement and use the same block boundaries.
        std::unique_ptr<halo::model::LoadedModel> model;
        std::unique_ptr<halo::model::ModelSession> session;
        if (!adapter->load(req, model).ok() || !model->make_session(session).ok() || !session->prepare().ok()) {
            check(false, "prepare streamed prompt");
            return;
        }
        for (int pos : {0, 128}) {
            halo::model::PrefillRequest part;
            part.tokens = ids.data() + pos;
            part.n_tokens = 128;
            part.pos = pos;
            part.total_tokens = 256 - pos;
            part.more = pos == 0 && reuse;
            if (!session->prefill_chunk(part).ok()) {
                check(false, "streamed prompt block");
                return;
            }
            if (!part.more) session->end_prompt();
        }
        halo::model::DecodeRequest last;
        last.tokens = ids.data() + 256;
        last.n_tokens = 1;
        last.pos = 256;
        last.logits = reuse ? grown.data() : reference.data();
        check(session->decode_window(last).ok(), "decode after streamed prefill");
    }
    check(std::memcmp(reference.data(), grown.data(), grown.size() * sizeof(float)) == 0 &&
              std::all_of(grown.begin(), grown.end(), [](float x) { return std::isfinite(x); }),
          "growing KV staging in place matches a fresh layout");
}
}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    kernel_section<1>();
    kernel_section<37>();
    kernel_section<257>();
    kernel_section<2047>();
    kernel_section<2048>();

    const char* env = std::getenv("HALO_MISTRAL5_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    if (pack.empty()) {
        std::printf("engine section skipped: no mistral5 pack (argument or HALO_MISTRAL5_PACK)\n");
    } else {
        streamed_growth(pack);
        const std::vector<int32_t> full = engine_section(pack, "full");
        const std::vector<int32_t> bypass = engine_section(pack, "bypass");
        bool valid = full.size() == 8 && bypass.size() == 8;
        for (const int32_t t : full) valid = valid && t >= 0 && t < 262144;
        for (const int32_t t : bypass) valid = valid && t >= 0 && t < 262144;
        check(valid, "both forced modes complete the 12-token prompt with valid picks");
        std::printf("full   :");
        for (const int32_t t : full) std::printf(" %d", t);
        std::printf("\nbypass :");
        for (const int32_t t : bypass) std::printf(" %d", t);
        std::printf("\npicks %s (printed for the greedy-identity gate, not asserted here)\n",
                    full == bypass ? "identical" : "differ");
    }
    if (failures != 0) return 1;
    std::printf("all sparse bypass GPU fixture sections passed\n");
    return 0;
}
