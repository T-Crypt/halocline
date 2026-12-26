#include "tokens.hpp"

#include "halo/log.hpp"

#include <charconv>
#include <fstream>
#include <iterator>

namespace halo::program::cli {

bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err) {
    out.clear();
    auto is_sep = [](char c) {
        return c == ',' || c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r';
    };
    const char* p = s;
    while (true) {
        while (*p != '\0' && is_sep(*p)) ++p;
        if (*p == '\0') break;
        const char* const begin = p;
        while (*p != '\0' && !is_sep(*p)) ++p;
        int32_t id = 0;
        const auto parsed = std::from_chars(begin, p, id);
        if (parsed.ec != std::errc{} || parsed.ptr != p || id < 0) {
            err = "invalid token id: expected an integer in [0, 2147483647]";
            out.clear();
            return false;
        }
        out.push_back(id);
    }
    if (out.empty()) { err = "token list was empty"; return false; }
    return true;
}


std::optional<int> load_tokens_file(const char* path, std::vector<int64_t>& tokens) {
    std::ifstream input(path);
    if (!input) { halo::log::error("halo", "cannot open token file"); return 2; }
    std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    if (input.bad()) { halo::log::error("halo", "cannot read token file"); return 2; }
    std::string error;
    if (text.find('\0') != std::string::npos || !parse_i64_list(text.c_str(), tokens, error)) {
        halo::log::error("halo", "malformed token file: %s", error.c_str()); return 2;
    }
    return std::nullopt;
}

std::optional<int> load_spec_oracle(const std::string& path, std::vector<int64_t>& oracle) {
    if (!path.empty()) {
        std::ifstream in(path);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::string e;
        if (!in || !parse_i64_list(text.c_str(), oracle, e)) {
            halo::log::error("halo generate", "cannot read --spec-oracle %s", path.c_str());
            return 2;
        }
    }
    return std::nullopt;
}

}  // namespace halo::program::cli
