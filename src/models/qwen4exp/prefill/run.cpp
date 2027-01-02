#include "run.hpp"
#include "halo/models/qwen4exp/prefill/prefill.hpp"
#include "halo/models/qwen4exp/decode/mtp.hpp"
#include "halo/core/progress.hpp"
#include "halo/models/qwen4exp/decode/layout.hpp"
#include <algorithm>
#include <string>

namespace halo::prefill {
using namespace detail;

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    err.clear();
    if (!stage_covers(pos0, n)) {
        err = "prefill: prompt exceeds the staged K/V prefix";
        return false;
    }
    Run run(*this, tokens, n, pos0, err);
    return run.execute();
}

bool Prefill::run_batch(std::span<const Segment> parts, core::MtpDrafter* mtp, std::string& err) {
    err.clear();
    int64_t total = 0;
    for (const Segment& part : parts) {
        if (!part.session || !part.tokens || part.rows < 1 || part.rows > impl_->T - total || part.pos < 0 ||
            part.prompt_length < 1 || part.prompt_length > part.session->max_cells || part.pos >= part.prompt_length - part.rows) {
            err = "prefill: invalid slot range";
            return false;
        }
        total += part.rows;
    }
    if (!total) { err = "prefill: empty prompt batch"; return false; }
    std::vector<int64_t> packed;
    packed.reserve((size_t) total);
    for (const Segment& part : parts) packed.insert(packed.end(), part.tokens, part.tokens + part.rows);
    Run run(*this, packed.data(), total, 0, err);
    run.parts = parts;
    if (!run.execute()) return false;
    if (!mtp) return true;
    std::vector<int32_t> next;
    int64_t row = 0;
    for (const Segment& part : parts) {
        const float* residual = impl_->R + row * D;
        next.assign(part.tokens + 1, part.tokens + part.rows);
        next.push_back(part.next);
        mtp->set_prompt_len(part.prompt_length);
        mtp->set_ple_session(part.session);
        if (!draft_kv(*mtp, part.slot, residual, next.data(), part.rows, part.pos, err) &&
            (!err.empty() || !mtp->prefill_cur(residual, next.data(), part.rows, part.pos, err))) return false;
        row += part.rows;
    }
    mtp->set_ple_session(impl_->ss);
    return mtp->use_main(err) && mtp->idle(err);
}

bool Prefill::Run::execute() {
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    if (m.hist_on) m.hist_tokens += n;
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, (int64_t) identity_entries((size_t) m.T), m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) {
        if (parts.empty() && owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        Chunk chunk(*this, c0);
        if (!chunk.execute()) return false;
        const int flow = chunk.finish();
        if (flow < 0) return false;
        if (flow > 0) break;
    }
    return finish();
}

bool Prefill::Run::finish() {
    // Do not drain the successor here. This is the overlap: an intermediate
    // stage can return while later GPUs are still processing the previous chunk.
    if (!parts.empty() && ss.ple.ready()) {
        for (const Segment& part : parts) {
            auto* hist = part.session->ple_prev;
            hist[0] = part.rows == 1 ? hist[1] : part.tokens[part.rows - 2];
            hist[1] = part.tokens[part.rows - 1];
        }
    } else if (ss.ple.ready()) {
        ss.ple_prev[0] = prev[0];
        ss.ple_prev[1] = prev[1];
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    owner.stats_.ms_total += ms_since(t_start);
    return true;
}

bool Prefill::Run::Chunk::execute() {
    core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);
    ++owner.stats_.chunks;
    if (!inputs()) return false;
    if (!start_stream()) return false;
    m.ahead_layer[0] = m.ahead_layer[1] = m.guess_layer = -1;
    for (int64_t l = LB; l < LE; ++l) {
        if (!layer(l)) return false;
    }
    return true;
}

}  // namespace halo::prefill
