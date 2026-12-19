#include "halo/core/start_refusal.hpp"
#include "halo/model/rope_flags.hpp"
#include "halo/models/qwen4exp/shared_names.hpp"
#include "../meta.hpp"
#include "context.hpp"

namespace halo::models::qwen4exp::generate {

int model(Context& context) {
    auto& o = *context.o;
    auto& pack_files = *context.pack_files;
    auto& no_spec = *context.no_spec;
    auto& rope_cfg = *context.rope_cfg;
    auto& err = *context.err;

    halo::core::ModelGeometry g;   // read from the model file below; the pack's check refused any shape the kernels lack
    int64_t K = g.n_expert_used;
    int64_t n_vocab = 0;           // the pack's tokenizer vocabulary (tokenizer.ggml.tokens), read below
    // THE ROPE CONFIG RESOLVES HERE, BEFORE ANY WEIGHT MOVES - the CLI and the model file have both spoken,
    // and `session_init` below builds the rope table from it and captures the kernels reading its constants
    // (rope_scaling.hpp); the only hard constraint is "set before that", and dying on a bad rope key beats
    // scanning gigabytes of shards first (precedence: halo/model/rope_flags.hpp).
    {
        halo::model::RopeKeys keys;   // the model file's rope keys, when it carries any
        {
            // the model file is the authority on its own geometry (a pruned variant has fewer experts); a shape the
            // compiled kernels do not run stops here, before any weight moves
            try {
                halo::GgufFile model_gguf(o.native_shards.front());   // the metadata shard
                std::string ge = read_geometry(model_gguf, g);
                if (ge.empty()) ge = unsupported_geometry(g);
                if (!ge.empty()) {
                    halo::log::error("halo generate", "%s", halo::core::refuse_settings(o.model + ": " + ge).c_str());
                    return 2;
                }
                K = g.n_expert_used;
                halo::kernels::Qwen4Shape shape = halo::kernels::Qwen4Shape::FlashNext;
                shape_of(g, shape);   // refused above unless one of the compiled shapes
                halo::kernels::set_active_shape(shape);
                if (const MetaValue* toks = model_gguf.get("tokenizer.ggml.tokens")) n_vocab = (int64_t) toks->count;
                keys = halo::model::rope_keys(model_gguf, "qwen4exp");
            } catch (const std::exception& e) {
                halo::log::error("halo generate", "reading the model's expert shape from %s: %s",
                             o.model.c_str(), e.what());
                return 1;
            }
        }
        if (!halo::model::resolve_rope_scaling(o.rope, keys, o.max_context, "halo generate", rope_cfg, err)) {
            halo::log::error("halo generate", "%s", halo::core::refuse_settings(o.model + ": " + err).c_str());
            return 2;
        }
        halo::kernels::rope_scaling_set(rope_cfg);
    }
    halo::core::NativeEmbed native_embed;
    {
        if ((o.spec < 2 && !no_spec) || (o.prefill_chunk <= 0 && o.tokens.size() > 1)) {
            halo::log::error("halo generate", "%s", halo::core::refuse_settings(o.model + " runs its experts in verify windows: it needs --spec T (T >= 2; "
                                 "--serve also takes 0) and --prefill CHUNK").c_str());
            return 2;
        }
        if (n_vocab <= 0) {
            halo::log::error("halo generate", "%s: the model file has no tokenizer.ggml.tokens vocabulary for the embedding",
                         o.model.c_str());
            return 2;
        }
        const auto embed_t0 = std::chrono::steady_clock::now();
        if (!native_embed.load(o.native_shards, g.n_embd, n_vocab, err)) {
            return fatal_start_error(err);
        }
        halo::core::set_native_embed(&native_embed);
        halo::log::info("halo generate", "%s experts (largest blob %.2f MB), token embedding "
                             "%s in mapped host memory (%.0f MiB, %.1f s), its first %lld rows in VRAM (%.1f MiB)",
                     o.model.c_str(), (double) halo::kernels::cpu::expert_layout().max_blob / 1e6,
                     halo::ggml_type_name((uint32_t) native_embed.type()), (double) native_embed.bytes() / 1048576.0,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - embed_t0).count(),
                     (long long) native_embed.hot_rows(), (double) native_embed.hot_bytes() / 1048576.0);
    }
    // Tensors served from the source tensors are not also loaded into the weight arena.
    std::set<std::string> skip;
    {
        if (!halo::core::NativeDense::served_names(o.native_shards, true, skip, err)) {
            return fatal_start_error(err);
        }
        skip.insert("output.weight");
        // a PLE key the dense index holds in BF16 stays in the arena
        if (!halo::core::NativeDense::keep_unquantized_ple_key(pack_files, skip, err)) {
            return fatal_start_error(err);
        }
        skip.insert("token_embd.weight");
    }
    // A pack without routed experts has no expert profile, however one was named.
    if (g.n_expert == 0) {
        o.expert_profile.clear();
        o.expert_profile_save.clear();
    }
    std::vector<std::pair<int32_t, int32_t>> profile;
    if (g.n_expert > 0 && !o.expert_profile.empty()) {
        int64_t pslots = 0;
        // --expert-profile-save's file from an earlier run of this model: the start places what that run's adaptive
        // tier learned instead of the model's profile (the same format; another model's file is refused by its shape)
        bool learned = false;
        if (o.serve && !o.expert_profile_save.empty()) {
            uint64_t bytes = 0;
            std::string perr;
            if (halo::platform::file_size(o.expert_profile_save, bytes) && bytes > 0) {
                if (halo::core::read_expert_profile(halo::core::FileRange(o.expert_profile_save), g.n_layers,
                                                      g.n_expert, profile, pslots, perr)) {
                    learned = true;
                    o.expert_profile = o.expert_profile_save;
                } else {
                    halo::log::warn("halo generate", "%s not used (%s): the engine's profile instead",
                                      o.expert_profile_save.c_str(), perr.c_str());
                    profile.clear();
                }
            }
        }
        if (!learned && !halo::core::read_expert_profile(halo::core::FileRange(o.expert_profile), g.n_layers,
                                                           g.n_expert, profile, pslots, err)) {
            return fatal_start_error(err);
        }
        // An explicit number truncates the ranked list ("what would 2,000 slots give" without rebuilding the file).
        // `--expert-cache 0` means auto: the profile ranks every pair.
        if (o.expert_cache == 0) o.expert_cache = -1;
        halo::log::info("halo generate", "profile %s: %zu ranked pairs, built for %lld slots",
                     o.expert_profile.c_str(), profile.size(), (long long) pslots);
    }
    // the whole ranking as loaded, the prior of --expert-profile-save's order (a layer split keeps only CUDA0's pairs
    // in `profile` below).  Empty without --expert-profile-save.
    std::vector<std::pair<int32_t, int32_t>> profile_loaded;
    if (g.n_expert > 0 && !o.expert_profile_save.empty()) profile_loaded = profile;

    context.g = &g;
    context.K = &K;
    context.skip = &skip;
    context.profile = &profile;
    context.profile_loaded = &profile_loaded;
    return layer_plan(context);
}

}
