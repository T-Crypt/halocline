#include "gpu.hpp"

#include "halo/build_archs.hpp"
#include "halo/core/model_file.hpp"
#include "halo/core/start_refusal.hpp"
#include "halo/log.hpp"
#include "halo/model/adapter.hpp"
#include "halo/program/memory_plan.hpp"
#include "halo/program/options.hpp"

#include <cstdio>
#include <cuda_runtime.h>

namespace halo::program::cli {

std::optional<int> select_gpus(CommonOptions& o, std::vector<GpuCard>& chosen_cards) {
    namespace bp = halo::program;
    bp::GpuSpec spec;
    std::string gerr;
    if (!bp::parse_gpu_spec(o.gpu, spec, gerr)) {
        if (o.gpu_plan) {
            bp::GpuChoice bad;
            bad.error = gerr;
            std::printf("%s\n", bp::gpu_plan_json({}, bad).c_str());
        } else {
            halo::log::error("halo", "%s", halo::core::refuse_settings(gerr).c_str());
        }
        return 2;
    }
    bool known = false;
    const std::vector<bp::GpuCard> visible = bp::visible_gpus(known);
    const bp::GpuChoice choice = bp::choose_gpus(spec, visible, known);
    if (o.gpu_plan) {
        std::string lossy;
        for (const auto& f : o.lossy) lossy += (lossy.empty() ? "" : ",") + f.flag;
        // the memory section: the start's dry run, from the pack's tables alone (no weight byte is read); only the
        // chosen card's free VRAM is queried
        std::string memory;
        if (choice.error.empty() && !o.model.empty()) {
            const auto null_memory = [&](const std::string& why) { memory = bp::memory_plan_null_json(why); };
            halo::core::ModelFile mf;
            std::string merr;
            if (!mf.open(o.model, merr) || !mf.load_meta(merr) || !mf.register_gguf_view(merr)) {
                null_memory(merr);
            } else {
                const halo::core::Json* kv = mf.meta().get("gguf_kv");
                const halo::core::Json* ar = kv ? kv->get("general.architecture") : nullptr;
                const std::string arch = ar != nullptr && ar->is_string() ? ar->s : std::string();
                const halo::model::ModelAdapter* adapter = halo::model::find_adapter(arch);
                if (adapter == nullptr) {
                    null_memory(halo::model::unavailable_architecture(arch));
                } else {
                    size_t free_b = 0, total_b = 0;
                    bool read = false;
                    if (choice.cards.size() == 1 && cudaSetDevice(choice.cards[0]) == cudaSuccess &&
                        cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                        read = true;
                    } else {
                        (void) cudaGetLastError();
                    }
                    halo::program::MemoryProfile prof;
                    if (!adapter->plan_memory(o, o.model, read ? (uint64_t) free_b : 0, prof, merr)) {
                        null_memory(merr.empty() ? std::string("no memory plan for this model") : merr);
                    } else {
                        if (read) prof.total_vram = (uint64_t) total_b;
                        memory = bp::memory_plan_json(prof, bp::compute_memory_plan(prof));
                    }
                }
            }
        }
        std::printf("%s\n", bp::gpu_plan_json(visible, choice, o.arch, o.quality_flags, o.quality_window, o.plan_spec, o.max_context,
                                             o.model_name, lossy, memory).c_str());
        return choice.error.empty() ? 0 : 2;
    }
    if (!choice.error.empty()) {
        halo::log::error("halo", "%s", halo::core::refuse_settings(choice.error).c_str());
        return 2;
    }
    // Halocline runs on exactly one card (operator, 2026-11-16: one GPU, high bandwidth, sm_89 only).
    if (choice.cards.size() != 1) {
        char why[160];
        std::snprintf(why, sizeof why, "gpu %s: Halocline runs on exactly one GPU; %zu were chosen",
                      o.gpu.empty() ? "0" : o.gpu.c_str(), choice.cards.size());
        halo::log::error("halo", "%s", halo::core::refuse_settings(why).c_str());
        return 2;
    }
    for (const std::string& s : choice.notes) halo::log::info("halo", "%s", s.c_str());
    if (!choice.warning.empty()) halo::log::warn("halo", "%s", choice.warning.c_str());
    bp::apply_gpus(visible, choice.cards);
    int seen = 0;
    if (cudaGetDeviceCount(&seen) != cudaSuccess || seen < (int) choice.cards.size()) {
        halo::log::error("halo", "gpu %s: CUDA sees %d of the %zu GPUs chosen", o.gpu.empty() ? "0" : o.gpu.c_str(),
                           seen, choice.cards.size());
        return 2;
    }
    // every chosen card needs device code of its own architecture in this build (build_archs.hpp)
    for (int d = 0; d < (int) choice.cards.size(); ++d) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;   // device_info's own check stops the start then
        }
        if (!halo::build_has_arch(major, minor)) {
            const int i = choice.cards[(size_t) d];
            char why[256];
            std::snprintf(why, sizeof why, "gpu: %s is sm_%d%d and this build has device code for %s only; Halocline runs "
                          "on compute capability 8.9 (sm_89) alone", bp::gpu_label(visible, i).c_str(), major, minor,
                          halo::build_archs());
            halo::log::error("halo", "%s", halo::core::refuse_settings(why).c_str());
            return 2;
        }
    }
    bp::GpuCard card = choice.cards[0] >= 0 && (size_t) choice.cards[0] < visible.size() ? visible[(size_t) choice.cards[0]]
                                                                                           : bp::GpuCard{};
    halo::log::info("halo", "gpu: %s%s", card.name.empty() ? "GPU" : card.name.c_str(),
                      card.smi >= 0 ? (" (nvidia-smi " + std::to_string(card.smi) + ")").c_str() : "");
    chosen_cards = {card};
    return std::nullopt;
}

}  // namespace halo::program::cli
