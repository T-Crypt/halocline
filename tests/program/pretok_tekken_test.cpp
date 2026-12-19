// tests/program/pretok_tekken_test.cpp - the tekken pre-tokenizer against the tokenizer.json Split regex on fixed
// cases (the regex oracle was Python's `regex` package; see branches/halo-nvidia/README.md).
#include "halo/program/nemotron_forms.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

std::vector<std::string> split(const std::string& s) {
    std::vector<size_t> ends;
    halo::program::tokenizer::pretok_tekken(s.data(), s.size(), ends);
    std::vector<std::string> out;
    size_t prev = 0;
    for (size_t e : ends) {
        out.push_back(s.substr(prev, e - prev));
        prev = e;
    }
    if (prev != s.size()) out.push_back("<leftover>");
    return out;
}

void check(const std::string& in, const std::vector<std::string>& want) {
    const auto got = split(in);
    if (got == want) return;
    std::fprintf(stderr, "FAIL tekken %zu bytes:\n  want:", in.size());
    for (const auto& p : want) std::fprintf(stderr, " [%s]", p.c_str());
    std::fprintf(stderr, "\n  got :");
    for (const auto& p : got) std::fprintf(stderr, " [%s]", p.c_str());
    std::fprintf(stderr, "\n");
    ++failures;
}

}  // namespace

int main() {
    check("", {});
    check("Hello, world!", {"Hello", ",", " world", "!"});
    check("MixedCASE_and-dashes", {"Mixed", "CASE", "_and", "-dashes"});
    check("  leading  ", {" ", " leading", "  "});
    check("a\n\nb", {"a", "\n\n", "b"});
    check("x/ y// z", {"x", "/", " y", "//", " z"});
    check("AbCd", {"Ab", "Cd"});
    check("ABCdefGhi", {"ABCdef", "Ghi"});
    check("caf\xC3\xA9\xC3\x89" "cole", {"caf\xC3\xA9", "\xC3\x89" "cole"});
    check("e\xCC\x81\xCC\x81 combining", {"e\xCC\x81\xCC\x81", " combining"});
    check("\r\n\r\n", {"\r\n\r\n"});
    check(" \n ", {" \n", " "});
    check("123abc", {"1", "2", "3", "abc"});
    check("don't", {"don", "'t"});
    check("\xE4\xB8\xAD\xE6\x96\x87\xE6\xB5\x8B\xE8\xAF\x95", {"\xE4\xB8\xAD\xE6\x96\x87\xE6\xB5\x8B\xE8\xAF\x95"});
    check("x\xF0\x9F\x98\x80y", {"x", "\xF0\x9F\x98\x80y"});
    return failures ? 1 : 0;
}
