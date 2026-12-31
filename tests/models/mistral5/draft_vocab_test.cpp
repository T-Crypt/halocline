// tests/models/mistral5/draft_vocab_test.cpp - the --draft-vocab file's format, host only: strictly ascending int32
// token ids inside the model's vocabulary, every other shape a named refusal.
#include "models/mistral5/draft_vocab.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

std::string write_ids(const std::string& name, const std::vector<int32_t>& ids) {
    const std::filesystem::path p = std::filesystem::temp_directory_path() / name;
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(ids.data()), (std::streamsize) ids.size() * 4);
    f.close();
    return p.string();
}
std::string write_bytes(const std::string& name, const std::vector<uint8_t>& v) {
    const std::filesystem::path p = std::filesystem::temp_directory_path() / name;
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize) v.size());
    f.close();
    return p.string();
}
}  // namespace

int main() {
    using namespace halo::models::mistral5;
    {
        std::vector<int32_t> ids;
        std::string err;
        const std::string ok = write_ids("mistral5_draft_vocab_ok.bin", {0, 3, 7, 42, 262143});
        check(read_draft_vocab(ok, 262144, ids, err), "a sorted list of ids reads: " + err);
        check(ids == std::vector<int32_t>({0, 3, 7, 42, 262143}), "and comes back in the file's order");
        std::remove(ok.c_str());
    }
    {
        std::vector<int32_t> ids;
        std::string err;
        check(!read_draft_vocab((std::filesystem::temp_directory_path() / "mistral5_draft_vocab_missing.bin").string(), 8, ids,
                                err),
              "a missing file is refused");
        check(has(err, "cannot open"), "and the error names the open");

        const std::string not4 = write_bytes("mistral5_draft_vocab_5.bin", {1, 0, 0, 0, 2});
        check(!read_draft_vocab(not4, 8, ids, err), "a file of 5 bytes is refused");
        check(has(err, "5 bytes"), "and the error names the size");
        std::remove(not4.c_str());

        const std::string empty = write_bytes("mistral5_draft_vocab_empty.bin", {});
        check(!read_draft_vocab(empty, 8, ids, err), "an empty file is refused");
        std::remove(empty.c_str());

        const std::string neg = write_ids("mistral5_draft_vocab_neg.bin", {-1, 2});
        check(!read_draft_vocab(neg, 8, ids, err), "a negative id is refused");
        check(has(err, "outside [0, 8)"), "and the error names the vocabulary's range");
        std::remove(neg.c_str());

        const std::string big = write_ids("mistral5_draft_vocab_big.bin", {1, 8});
        check(!read_draft_vocab(big, 8, ids, err), "an id at the vocabulary's size is refused");
        std::remove(big.c_str());

        const std::string dup = write_ids("mistral5_draft_vocab_dup.bin", {2, 2});
        check(!read_draft_vocab(dup, 8, ids, err), "a duplicate id is refused");
        check(has(err, "strictly ascending"), "and the error names the order");
        std::remove(dup.c_str());

        const std::string desc = write_ids("mistral5_draft_vocab_desc.bin", {5, 2});
        check(!read_draft_vocab(desc, 8, ids, err), "a descending pair is refused");
        std::remove(desc.c_str());

        const std::string too_many = write_ids("mistral5_draft_vocab_many.bin", {0, 1, 2, 3, 4, 5, 6, 7, 8});
        check(!read_draft_vocab(too_many, 8, ids, err), "more ids than the vocabulary is refused");
        std::remove(too_many.c_str());
    }
    if (failures != 0) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("all draft vocabulary tests passed\n");
    return 0;
}
