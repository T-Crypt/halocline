// tests/models/qwen4exp/mtp_vocab_test.cpp - the MTP drafter's draft-vocabulary id list, host only.
//
// The file is strictly ascending int32 token ids inside the vocabulary: a repeated or descending id would give q two
// slots for one token while the verifier looks a token up once, so bind refuses it and names the index. An empty list
// is legal and means the whole vocabulary.
#include "halo/models/qwen4exp/decode/mtp_vocab.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {
int failed = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++failed;
}
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }
std::string check_ids(const std::vector<int32_t>& ids, int64_t n_vocab) {
    return halo::core::draft_vocab_error(ids.data(), (int64_t) ids.size(), n_vocab);
}
}  // namespace

int main() {
    std::printf("mtp_vocab_test\n");
    check(check_ids({0, 3, 7, 42}, 248320).empty(), "a strictly ascending list inside the vocabulary passes");

    const std::string dup = check_ids({1, 2, 2, 5}, 8);
    check(!dup.empty() && has(dup, "index 2") && has(dup, "strictly ascending"),
          "a repeated id is refused, naming index 2");
    const std::string down = check_ids({1, 5, 4}, 8);
    check(!down.empty() && has(down, "index 2") && has(down, "strictly ascending"),
          "a descending pair is refused, naming index 2");
    const std::string neg = check_ids({-1, 2}, 8);
    check(!neg.empty() && has(neg, "index 0") && has(neg, "outside the vocabulary"),
          "a negative id is refused, naming index 0");
    const std::string past = check_ids({1, 8}, 8);
    check(!past.empty() && has(past, "index 1") && has(past, "outside the vocabulary"),
          "an id at the vocabulary size is refused, naming index 1");
    check(check_ids({}, 8).empty(), "an empty list passes: the draft head runs over the whole vocabulary");

    std::printf("%s\n", failed == 0 ? "PASS" : "FAIL");
    return failed == 0 ? 0 : 1;
}
