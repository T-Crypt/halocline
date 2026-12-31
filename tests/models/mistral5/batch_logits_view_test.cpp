#include "models/mistral5/logits_view.hpp"

#include <cstdio>
#include <cstdint>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    using halo::models::mistral5::BatchLogitsView;
    constexpr int kVocab = 3;
    std::vector<float> own(4 * kVocab), combined(3 * kVocab);
    for (size_t i = 0; i < own.size(); ++i) own[i] = (float) i;
    for (size_t i = 0; i < combined.size(); ++i) combined[i] = 100.f + (float) i;
    constexpr uint64_t kGen = 7;
    const BatchLogitsView view{combined.data(), 3, kGen};
    check(view.resolve(own.data(), 4, 0, 1, kVocab, kGen) == combined.data(),
          "view resolves its first row");
    check(view.resolve(own.data(), 4, 2, 1, kVocab, kGen) == combined.data() + 2 * kVocab,
          "view offsets rows inside its window");
    check(view.resolve(own.data(), 4, 2, 2, kVocab, kGen) == nullptr,
          "view rejects a span past its row count");
    check(view.resolve(own.data(), 4, 1, 1, kVocab, kGen + 1) == nullptr,
          "view rejects a stale generation");
    check(view.resolve(own.data(), 4, -1, 1, kVocab, kGen) == nullptr,
          "view rejects a negative row");
    check(view.resolve(own.data(), 4, 0, 0, kVocab, kGen) == nullptr,
          "view rejects an empty span");
    check(view.resolve(own.data(), 4, 0, 1, 0, kGen) == nullptr,
          "view rejects an empty vocabulary");
    const BatchLogitsView none{};
    check(none.resolve(own.data(), 4, 2, 2, kVocab, kGen + 1) == own.data() + 2 * kVocab,
          "fallback resolves its own row window");
    check(none.resolve(own.data(), 4, 3, 2, kVocab, kGen) == nullptr,
          "fallback rejects a span past its row count");
    const BatchLogitsView lead{combined.data(), 1, kGen};
    check(lead.resolve(nullptr, 0, 0, 1, kVocab, kGen) == combined.data(),
          "lead view accepts its own row");
    check(lead.resolve(nullptr, 0, 1, 1, kVocab, kGen) == nullptr,
          "lead view rejects a peer row in the combined buffer");
    if (failures == 0) {
        std::printf("all batch logits view checks passed\n");
        return 0;
    }
    return 1;
}
