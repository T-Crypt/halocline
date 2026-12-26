// tests/program/tokens_test.cpp - parse_i64_list: comma and ASCII whitespace separators, int32 bounds and errors.
#include "program/cli/tokens.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

constexpr const char* kInvalid = "invalid token id: expected an integer in [0, 2147483647]";
constexpr const char* kEmpty = "token list was empty";

void expect_ok(const char* input, const std::vector<int64_t>& want) {
    std::vector<int64_t> out = {99, 98};
    std::string err = "keep";
    CHECK(halo::program::cli::parse_i64_list(input, out, err));
    CHECK(out == want);
    CHECK(err == "keep");   // success does not touch err, as before
}

void expect_fail(const char* input, const char* want_err) {
    std::vector<int64_t> out = {7, 8};
    std::string err = "stale";
    CHECK(!halo::program::cli::parse_i64_list(input, out, err));
    CHECK(out.empty());
    CHECK(err == want_err);
}

void parse_cases() {
    expect_ok("0", {0});
    expect_ok("1", {1});
    expect_ok("2147483647", {2147483647});
    expect_ok("-0", {0});
    expect_ok("001", {1});
    expect_ok("1,2,3", {1, 2, 3});
    expect_ok("1 2 3", {1, 2, 3});
    expect_ok("  42\t\n,\r\v\f 7  ", {42, 7});
    expect_ok("1,,2, 3", {1, 2, 3});
    expect_ok("1,2 3\t4\n5\v6\f7\r8,9", {1, 2, 3, 4, 5, 6, 7, 8, 9});
    expect_ok(", , 5 ,", {5});
    expect_ok("0000000000000000000000000000000000000005", {5});

    const std::string nul("1,2\0,3", 6);
    expect_ok(nul.c_str(), {1, 2});

    std::string many;
    std::vector<int64_t> many_want;
    for (int i = 0; i < 2000; ++i) {
        if (i) many += (i % 3 == 0) ? ' ' : (i % 3 == 1) ? ',' : '\t';
        many += std::to_string(i);
        many_want.push_back(i);
    }
    expect_ok(many.c_str(), many_want);

    expect_fail("", kEmpty);
    expect_fail("   ", kEmpty);
    expect_fail(",,,\t\n\r\v\f", kEmpty);
    expect_fail("-1", kInvalid);
    expect_fail("+1", kInvalid);
    expect_fail("-2147483648", kInvalid);
    expect_fail("-2147483649", kInvalid);
    expect_fail("2147483648", kInvalid);
    expect_fail("999999999999999999999999999999", kInvalid);
    expect_fail("1,2,x", kInvalid);
    expect_fail("1 2x", kInvalid);
    expect_fail("1.5", kInvalid);
    expect_fail("1e2", kInvalid);
    expect_fail("0x10", kInvalid);
    expect_fail("1_000", kInvalid);
    expect_fail("1\b2", kInvalid);
    expect_fail(" 2147483648 ", kInvalid);
}

}  // namespace

int main() {
    parse_cases();
    if (failures) return 1;
    std::printf("tokens_test: parse_i64_list checks passed\n");
    return 0;
}
