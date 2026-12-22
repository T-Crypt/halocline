#include "halo/core/start_refusal.hpp"
#include "halo/models/qwen4exp/shared_names.hpp"
#include "context.hpp"

#include <algorithm>
#include <cstdio>

namespace halo::models::qwen4exp::generate {

int vision(Context& context) {
    auto& o = *context.o;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& K = *context.K;
    auto& wt = *context.wt;
    auto& ss = *context.ss;

    // ================================ THE PLE ================================
    //
    // Layer 1's PLE module is optional in the pack.  When the pack carries no `per_layer_token_embd.weight` and no
    // `blk.*.ple_*` tensors, `ple_optional` is set and the session's PleRun stays not ready, so every layer path
    // skips the PLE add.  Otherwise the table is a mapping of the ORIGINAL second GGUF shard, the six weights are
    // already loaded in the arena, and the three buffers are the only allocation.
    halo::kernels::PleTable ple_table;
    std::vector<float> ple_emb_host((size_t) halo::kernels::ple_n_embd());
    float* ple_emb_dev = nullptr;
    float* ple_scratch = nullptr;
    if (context.ple_optional) {
        halo::log::info("halo generate", "PLE off: %s has no per_layer_token_embd.weight and no blk.*.ple_* tensors",
                        o.model.c_str());
    }
    if (!context.ple_optional) {
        halo::kernels::PleIoOptions pio;
        pio.mode = o.ple_io == "ram" ? halo::kernels::PleIo::Mmap : halo::kernels::PleIo::Direct;
        pio.lock = o.ple_io == "ram";
        const auto tpl = Clock::now();
        pio.max_inflight = (uint32_t) o.ple_inflight;
        pio.cache_rows = (uint64_t) o.ple_row_cache;
        // Keep the SSD awake while rows are being asked for (PleReader::set_keepalive): some SSDs stall the first reads
        // after a short idle period.  The keepalive reads one page after a read-free interval, from the table open
        // on and for a window after the last row request; then the SSD may sleep until the next request.  The
        // interval is well under the idle period after which the SSD drops its power state.
        {
            pio.keepalive_ms = 40.0;
            pio.keepalive_window_s = 60.0;
            if (pio.mode != halo::kernels::PleIo::Direct) pio.keepalive_ms = 0;
        }
        if (!ple_table.open(o.model, err, pio)) {
            return fatal_start_error(err);
        }
        if (pio.mode == halo::kernels::PleIo::Direct) {
            // --ple-io direct's random reads (up to --ple-inflight at once) are for SSDs; a rotational disk can take
            // longer than the stall watchdog's limit for one prompt chunk's rows.  Recommended, not forced.
            std::string dev;
            if (halo::platform::disk_rotational(o.model, dev) == 1)
                halo::log::warn("halo generate", "the n-gram table (%s) is on a rotational disk (%s): "
                                     "--ple-io direct reads it at random and can stall a prompt for minutes. "
                                     "--ple-io ram (it then needs RAM for the table) or the model on an SSD is "
                                     "recommended", o.model.c_str(), dev.c_str());
        }
        if (pio.lock)
            halo::log::info("halo generate", "PLE table %s (--ple-io ram) in %.1f s",
                         ple_table.locked() ? "locked in RAM" : "loaded (not locked)",
                         std::chrono::duration<double>(Clock::now() - tpl).count());
        if (pio.keepalive_ms > 0)
            halo::log::info("halo generate", "the SSD is kept awake while rows are read: one page of the table after "
                                 "%.0f ms without a read, until %.0f s after the last request ", pio.keepalive_ms, pio.keepalive_window_s);
        else if (pio.mode == halo::kernels::PleIo::Direct)
            halo::log::info("halo generate", "SSD keep-alive off: the SSD may fall asleep between reads");
        const halo::core::WeightRef* wk = wt.find("blk.1.ple_key.weight");
        const halo::core::WeightRef* wv = wt.find("blk.1.ple_value.weight");
        const halo::core::WeightRef* wnk = wt.find("blk.1.ple_norm_key.weight");
        const halo::core::WeightRef* wnq = wt.find("blk.1.ple_norm_query.weight");
        const halo::core::WeightRef* wnc = wt.find("blk.1.ple_norm_conv.weight");
        const halo::core::WeightRef* wc = wt.find("blk.1.ple_conv1d.weight");
        if (!wk || !wv || !wnk || !wnq || !wnc || !wc) {
            halo::log::error("halo generate", "%s", halo::core::refuse_settings("the model has no blk.1.ple_* tensors, so the PLE cannot be wired").c_str());
            return 1;
        }
        // `ple_key` is S2 and the loader has already widened its scales to f32, so the two planes are located
        // by the sizes the `WeightRef` records rather than re-derived - the same rule `plane_ptrs` follows.
        if (!wk->quantized()) {
            // a BF16 key
            ss.ple.w.key_bf16 = (const uint16_t*) wk->data;
        } else if (wk->data != nullptr) {
            ss.ple.w.key_codes = (const uint8_t*) wk->data;
            ss.ple.w.key_scales = (const float*) ((const uint8_t*) wk->data + wk->codes_bytes);
        }
        if (wk->quantized()) {
            if (!wk->native_data || (wk->native_type != 42 && wk->native_type != 18 && wk->native_type != 23 &&
                                     wk->native_type != 8) || !wk->native_q8_1) {
                halo::log::error("halo generate", "%s", halo::core::refuse_settings("native PLE key is absent or incompatible").c_str());
                return 1;
            }
            ss.ple.w.key_native_data = wk->native_data;
            ss.ple.w.key_native_type = wk->native_type;
            ss.ple.w.key_native_q8_1 = wk->native_q8_1;
        }
        ss.ple.w.value_bf16 = (const uint16_t*) wv->data;
        ss.ple.w.norm_key = (const float*) wnk->data;
        ss.ple.w.norm_query = (const float*) wnq->data;
        ss.ple.w.norm_conv = (const float*) wnc->data;
        // The conv1d kernel reads F16, so this cast is a claim about the stored form.  A tensor kept as F32 would hand
        // the kernel the low halves of the f32 words: a plausible wrong layer-1 routing, not an error.  The converter
        // narrows it (index kind 3); a file that was not converted that way is refused here.  BF16 (kind 4) has the
        // same size and is not F16.
        const bool f16 = wc->kind == halo::core::WeightKind::F16InF32 ||
                         (wc->kind == halo::core::WeightKind::Verbatim && wc->code_bits == 0);
        if (!f16 || wc->bytes != (uint64_t) wc->elements * 2) {
            char msg[256];
            std::snprintf(msg, sizeof msg, "blk.1.ple_conv1d.weight is not stored as F16 (index kind %d, "
                          "%llu B for %lld values); the PLE conv1d kernel reads F16 - convert the model again "
                          "with tools/convert/convert.py",
                          (int) wc->kind, (unsigned long long) wc->bytes, (long long) wc->elements);
            halo::log::error("halo generate", "%s", halo::core::refuse_settings(msg).c_str());
            return 1;
        }
        ss.ple.w.conv1d_f16 = (const uint16_t*) wc->data;
        {   // the n-gram hash constants from the pack's metadata (the shapes differ in their PLE vocabularies)
            std::string ce;
            try {
                const halo::GgufFile mg(o.native_shards.front());
                ce = halo::kernels::ple_consts_from(mg, ss.ple.consts);
            } catch (const std::exception& e) {
                ce = e.what();
            }
            if (!ce.empty()) {
                halo::log::error("halo generate", "%s", halo::core::refuse_settings(o.model + ": the PLE constants: " + ce).c_str());
                return 1;
            }
        }
        if (o.ple_delay_us > 0) ple_table.set_injected_delay_us(o.ple_delay_us);
        ss.ple.table = &ple_table;
        ss.ple.token = &ss.ple_token;
        ss.ple.prev = ss.ple_prev;
        // `ss.ple.hist` and the ready() check wait for `session_init`, which carves the history - the session is
        // allocated after the layer-split search (see the carve), and the wiring lands there
        ss.ple.emb_host = ple_emb_host.data();
        if (cudaMalloc((void**) &ple_emb_dev, (size_t) halo::kernels::ple_n_embd() * 4) != cudaSuccess ||
            cudaMalloc((void**) &ple_scratch, halo::core::ple_run_scratch_bytes()) != cudaSuccess) {
            halo::log::error("halo generate", "the PLE buffers failed");
            return 1;
        }
        ss.ple.emb_dev = ple_emb_dev;
        ss.ple.scratch = ple_scratch;
    }

    // ---- --vision: the image encoder's weights staged in pinned host memory, its stream and product handle made,
    // and one full-size encode run in a temporary region (the product library loads its kernels on first use), all
    // before the expert cache is sized: afterwards the encoder holds no VRAM until an ENC borrows cache slots
    halo::vision::CudaEncoder vis_enc;
    const int vis_max_tokens = halo::vision::Geometry{}.max_tokens;
    if (o.vision_in_engine && o.serve) {
        const auto t0 = Clock::now();
        std::string verr;
        halo::vision::Mmproj mp;
        if (context.srcs->vision.empty()) verr = o.model + " has no vision/mmproj section";
        if (!verr.empty() || !mp.open(context.srcs->vision, verr) || !vis_enc.stage(mp, true, verr) || !vis_enc.create(verr)) {
            halo::log::error("halo generate", "the image encoder: %s", verr.c_str());
            return 1;
        }
        mp.release();
        void* tmp = nullptr;
        const size_t tmp_bytes = vis_enc.arena_bytes(vis_max_tokens);
        if (cudaMalloc(&tmp, tmp_bytes) != cudaSuccess || !vis_enc.attach(tmp, tmp_bytes, vis_max_tokens, verr)) {
            halo::log::error("halo generate", "the image encoder warm-up: %s", verr.empty() ? "out of device memory" : verr.c_str());
            return 1;
        }
        const halo::vision::Image gray{2048, 2048, std::vector<uint8_t>((size_t) 2048 * 2048 * 3, 128)};
        const halo::vision::Geometry geo;
        const halo::vision::Size sz = halo::vision::fit_size(gray.w, gray.h, geo);
        std::vector<float> planar, patches, out;
        halo::vision::normalize_planar(halo::vision::to_canvas(gray, sz), planar);
        halo::vision::patchify(planar, sz, geo, patches);
        const bool warm = vis_enc.encode(patches, sz, out);
        vis_enc.detach();
        cudaFree(tmp);
        // `--vision-weights on-demand`: this stage was only a warm-up, since an ENC request opens the projector and
        // stages its own copy and ends it once it has uploaded.  `resident` keeps this copy for the process's life.
        const bool on_demand = o.vision_weights == "on-demand";
        if (on_demand) vis_enc.release_weights();
        if (!warm) {
            halo::log::error("halo generate", "the image encoder warm-up failed: %s", vis_enc.last_error().c_str());
            return 1;
        }
        halo::log::info("halo serve", "image encoder ready: %.0f MiB of weights (%s), an image borrows up to %.2f GiB "
                             "of expert-cache slots while it is read (%.1f s)",
                     (double) vis_enc.weights_bytes() / 1048576.0,
                     on_demand ? "pinned per image, none between them" : "held in pinned memory",
                     (double) tmp_bytes / 1073741824.0,
                     std::chrono::duration<double>(Clock::now() - t0).count());
    }

    float* d_parts = nullptr;
    // a pack without routed experts (K 0) still passes a nonnull buffer; it is never read
    const size_t parts_bytes = std::max<size_t>((size_t) 1, (size_t) K * g.n_embd * 4);
    if (cudaMalloc(&d_parts, parts_bytes) != cudaSuccess || cudaMemset(d_parts, 0, parts_bytes) != cudaSuccess) {
        halo::log::error("halo generate", "the parts buffer failed");
        return 1;
    }

    halo::core::Verifier::set_commit_async(true);   // see Verifier::set_commit_async

    context.ple_table = &ple_table;
    context.vis_enc = &vis_enc;
    context.d_parts = &d_parts;
    return sessions(context);
}

}
