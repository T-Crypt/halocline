// src/kernels/cvec_loader.cpp - see include/halo/kernels/cvec_loader.hpp.
#include "halo/models/mistral5/cvec_loader_m5.hpp"

#include "halo/artifact/gguf_reader.hpp"
#include "halo/models/mistral5/cvec_m5.hpp"
#include "halo/log.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <vector>

namespace halo::mistral5::kernels {

// --control-vector-scaled: llama.cpp's `common_control_vector_load` (every file's `direction.<l>` times its scale,
// summed; layer 0 has none) and `llama_adapter_cvec::apply` with the projection-mode patch (project: the unit
// direction and its norm as the scale), into the tables `cvec_upload` takes.  `summary` is what INFO reports.
bool load_control_vectors(const ControlVectorSpec& spec, int64_t n_layers, int64_t n_embd, int64_t hc,
                          std::string& summary, std::string& err) {
    const int64_t L = n_layers, N = n_embd;
    if (L < 1 || N < 1) { err = "control vector: bad model geometry"; return false; }
    std::vector<float> data((size_t) (L * N), 0.0f);
    std::vector<bool> have((size_t) L, false);
    for (const auto& [path, scale] : spec.files) {
        try {
            GgufFile f(path);
            const MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
                return false;
            }
            const MetaValue* hint = f.get("controlvector.model_hint");
            if (hint != nullptr && hint->s != spec.arch)
                halo::log::warn("halo generate", "%s was made for '%s', not %s", path.c_str(), hint->s.c_str(),
                                spec.arch.c_str());
            int found = 0;
            for (const TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
                if (l < 1 || l >= L) continue;   // layer 0 has no vector; past the model is ignored, as in llama.cpp
                if (t.type != 0 || t.elements() != (uint64_t) N) {
                    err = path + ": " + t.name + " must be " + std::to_string((long long) N) + " f32";
                    return false;
                }
                const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
                for (int64_t j = 0; j < N; ++j) data[(size_t) (l * N + j)] += scale * src[j];
                have[(size_t) l] = true;
                ++found;
            }
            if (found == 0) { err = path + ": no direction.<layer> tensors"; return false; }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    const int first = spec.first <= 0 ? 1 : spec.first;
    const int last = (spec.last <= 0 || spec.last >= L) ? (int) L - 1 : spec.last;
    const int single = spec.mode == 0 ? spec.single : -1;
    if (single >= 0 && (single >= L || !have[(size_t) single])) {
        err = "--cvec-dir single:" + std::to_string(single) + ": the vector has no direction for that layer";
        return false;
    }
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    int steered = 0;
    for (int64_t l = first; l <= last; ++l) {
        const int64_t src = single >= 0 ? single : l;
        if (!have[(size_t) src]) continue;
        const float* d = data.data() + (size_t) (src * N);
        if (spec.mode == 0) {
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += (double) d[j] * d[j];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[(size_t) l] = (float) nrm;
            for (int64_t j = 0; j < N; ++j) dir[(size_t) (l * N + j)] = (float) (d[j] / nrm);
        } else {
            s[(size_t) l] = 1.0f;
            std::copy(d, d + N, dir.begin() + (size_t) (l * N));
        }
        ++steered;
    }
    if (steered == 0) {
        err = "the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last);
        return false;
    }
    if (!cvec_upload(dir, s, spec.mode, first, last, N, hc, err)) return false;
    summary = std::string(spec.mode == 0 ? "project" : "add") + ":" + std::to_string(first) + "-" +
              std::to_string(last) + (single >= 0 ? ":single" + std::to_string(single) : "");
    // the line llama.cpp's patched build prints, so a log shows the same thing
    halo::log::info("halo generate", "control vector mode = %s, dir = %s, layers %d..%d (%d steered)",
                    spec.mode == 0 ? "project" : "add", single >= 0 ? "single" : "per-layer", first, last, steered);
    return true;
}

}  // namespace halo::mistral5::kernels
