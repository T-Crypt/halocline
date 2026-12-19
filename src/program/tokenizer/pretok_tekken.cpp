// src/program/tokenizer/pretok_tekken.cpp - the tekken pre-tokenizer of the Nemotron-Cascade tokenizer: the text split
// into the pieces BPE merges.
//
// The rule is the `Split` regex in the model's tokenizer.json, transcribed from llama.cpp's
// LLAMA_VOCAB_PRE_TYPE_TEKKEN (src/llama-vocab.cpp at b11115, which carries the original tokenizer.json regex in a
// comment):
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//   |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//   |\p{N}
//   | ?[^\s\p{L}\p{N}]+[\r\n/]*
//   |\s*[\r\n]+
//   |\s+(?!\S)
//   |\s+
// A = [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] and B = [\p{Ll}\p{Lm}\p{Lo}\p{M}]; the Unicode category flags of every code
// point (with kUpper/kLower for Lu/Lt and Ll) come from unicode_flags.
#include "halo/program/nemotron_forms.hpp"
#include "unicode_flags.hpp"

#include <algorithm>

namespace halo::program::tokenizer {

namespace {

inline bool is_a(uint16_t f) { return (f & kMark) || ((f & kLetter) && !(f & kLower)); }
inline bool is_b(uint16_t f) { return (f & kMark) || ((f & kLetter) && !(f & kUpper)); }
inline bool is_ws(uint16_t f) { return (f & kWhitespace) != 0; }
inline bool is_punct_class(uint16_t f) { return !(f & (kWhitespace | kLetter | kNumber)); }

}  // namespace

void pretok_tekken(const char* text, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    const uint8_t* s = (const uint8_t*) text;
    const uint16_t* table = cpt_flag_table();
    std::vector<uint32_t> cps;
    std::vector<uint16_t> fl;
    std::vector<size_t> off;
    cps.reserve(size);
    fl.reserve(size);
    off.reserve(size + 1);
    for (size_t i = 0; i < size;) {
        size_t len = 0;
        const uint32_t c = decode_cp(s, size, i, len);
        off.push_back(i);
        cps.push_back(c);
        fl.push_back(table[c]);
        i += len;
    }
    off.push_back(size);
    const size_t n = cps.size();
    size_t prev_end = 0;
    auto add = [&](size_t end) {
        if (end > prev_end) ends.push_back(off[end]);
        prev_end = end;
    };

    // A*B+ at q; 0 when no prefix matches. A* consumes the maximal A prefix [q, a), then B+ tries s = a first and
    // backtracks the split down to q, as the regex engine does.
    const auto alt_a = [&](size_t q) -> size_t {
        size_t a = q;
        while (a < n && is_a(fl[a])) ++a;
        const size_t s0 = std::min(a, n - 1);
        for (size_t s = s0;; --s) {
            if (is_b(fl[s])) {
                size_t e = s;
                while (e < n && is_b(fl[e])) ++e;
                return e;
            }
            if (s == q) break;
        }
        return 0;
    };
    // A+B* at q; 0 when there is no A character there.
    const auto alt_b = [&](size_t q) -> size_t {
        size_t a = q;
        while (a < n && is_a(fl[a])) ++a;
        if (a == q) return 0;
        size_t e = a;
        while (e < n && is_b(fl[e])) ++e;
        return e;
    };

    for (size_t pos = 0; pos < n;) {
        // The two letter alternatives with the optional leading `[^\r\n\p{L}\p{N}]?`: alt A, then alt B; each
        // tries the leading character once, then backtracks without it.
        const bool can_pref = !(cps[pos] == '\r' || cps[pos] == '\n' || (fl[pos] & (kLetter | kNumber)));
        bool matched = false;
        for (int alt = 0; alt < 2 && !matched; ++alt) {
            for (int p = can_pref ? 1 : 0; p >= 0; --p) {
                const size_t q = pos + (size_t) p;
                if (q >= n) continue;
                const size_t e = alt == 0 ? alt_a(q) : alt_b(q);
                if (e > q) {
                    pos = e;
                    add(pos);
                    matched = true;
                    break;
                }
            }
        }
        if (matched) continue;

        // \p{N}
        if (fl[pos] & kNumber) {
            add(++pos);
            continue;
        }

        // ' '?[^\s\p{L}\p{N}]+[\r\n/]*
        if (cps[pos] == ' ') {
            if (pos + 1 < n && is_punct_class(fl[pos + 1])) {
                ++pos;
                while (pos < n && is_punct_class(fl[pos])) ++pos;
                while (pos < n && (cps[pos] == '\r' || cps[pos] == '\n' || cps[pos] == '/')) ++pos;
                add(pos);
                continue;
            }
        } else if (is_punct_class(fl[pos])) {
            while (pos < n && is_punct_class(fl[pos])) ++pos;
            while (pos < n && (cps[pos] == '\r' || cps[pos] == '\n' || cps[pos] == '/')) ++pos;
            add(pos);
            continue;
        }

        // The whitespace alternatives. Count the run and find the last CR/LF in it.
        size_t num_ws = 0, last_rn_end = 0;
        while (pos + num_ws < n && is_ws(fl[pos + num_ws])) {
            const uint32_t c = cps[pos + num_ws];
            if (c == '\r' || c == '\n') last_rn_end = pos + num_ws + 1;
            ++num_ws;
        }
        if (last_rn_end > 0) {   // \s*[\r\n]+
            pos = last_rn_end;
            add(pos);
            continue;
        }
        if (num_ws > 1 && pos + num_ws < n) {   // \s+(?!\S): all but the last whitespace
            pos += num_ws - 1;
            add(pos);
            continue;
        }
        if (num_ws > 0) {   // \s+
            pos += num_ws;
            add(pos);
            continue;
        }
        add(++pos);
    }
}

}  // namespace halo::program::tokenizer
