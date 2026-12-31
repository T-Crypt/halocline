// src/program/tokenizer/pretok_mistral.cpp - the Mistral Tekken v15 pre-tokenizer: the text split into the pieces BPE
// merges.
//
// The splitting rules are the `config.pattern` regex of mistral-common's tekken.json v15 (the tiktoken `pat_str`):
//
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//   |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//   |\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
//   |\p{N}{1,2}
//   | ?[^\s\p{L}\p{N}]+[\r\n/]*
//   |\s*[\r\n]+
//   |\s+(?!\S)
//   |\s+
//
// by hand, without backtracking, with the leftmost-first alternation and greedy quantifiers of the regex engine.
// The Unicode classes are Unicode 16.0.0, the version of the regex crate used by tiktoken 0.14. Pieces come back as
// UTF-8 byte offsets. The second `\p{N}{1,2}` alternative is unreachable: every run of numbers has a 1..3 digit
// prefix that leaves a multiple of three digits and alt 3 matches it.
#include "halo/program/tokenizer.hpp"
#include "tk_unicode_flags.hpp"

namespace halo::program::tokenizer {
using namespace tk;

namespace {

// Lu, Lt, Lm, Lo, M and Ll, Lm, Lo, M: the letter classes of the first two alternatives.
inline bool is_u(uint16_t f) { return ((f & kLetter) && !(f & kLower)) || (f & kMark); }
inline bool is_v(uint16_t f) { return ((f & kLetter) && !(f & kUpper) && !(f & kTitle)) || (f & kMark); }

inline bool is_prefix(uint32_t cp, uint16_t f) {
    return cp != '\r' && cp != '\n' && !(f & (kLetter | kNumber));
}

inline bool is_other(uint16_t f) { return !(f & (kWhitespace | kLetter | kNumber)); }

}  // namespace

void pretok_mistral(const char* text, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    const uint8_t* s = (const uint8_t*) text;
    const uint16_t* table = cpt_flag_table();
    thread_local std::vector<uint32_t> cps;
    thread_local std::vector<uint16_t> fl;
    thread_local std::vector<size_t> off;
    cps.clear();
    fl.clear();
    off.clear();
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

    // [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
    // Greedy U* then V+: if V+ fails at the end of the U run, U* backtracks to the rightmost U character that is also
    // in V, and V+ takes that one character (the characters after it up to the U run's end are not in V).
    auto ustar_vplus = [&](size_t q, size_t& end) -> bool {
        size_t k = q;
        while (k < n && is_u(fl[k])) ++k;
        if (k < n && is_v(fl[k])) {
            end = k;
            while (end < n && is_v(fl[end])) ++end;
            return true;
        }
        for (size_t j = k; j > q;) {
            --j;
            if (is_v(fl[j])) { end = j + 1; return true; }
        }
        return false;
    };

    // [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
    auto uplus_vstar = [&](size_t q, size_t& end) -> bool {
        if (q >= n || !is_u(fl[q])) return false;
        end = q;
        while (end < n && is_u(fl[end])) ++end;
        while (end < n && is_v(fl[end])) ++end;
        return true;
    };

    size_t number_run_end = 0;
    for (size_t pos = 0; pos < n;) {
        const uint32_t cp = cps[pos];
        const uint16_t f = fl[pos];
        size_t end = 0;
        if (is_prefix(cp, f) && ustar_vplus(pos + 1, end)) { add(end); pos = end; continue; }
        if (ustar_vplus(pos, end)) { add(end); pos = end; continue; }
        if (is_prefix(cp, f) && uplus_vstar(pos + 1, end)) { add(end); pos = end; continue; }
        if (uplus_vstar(pos, end)) { add(end); pos = end; continue; }

        // \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})): the first piece of a digit run leaves a multiple of 3 digits.
        if (f & kNumber) {
            if (pos >= number_run_end) {
                number_run_end = pos + 1;
                while (number_run_end < n && (fl[number_run_end] & kNumber)) ++number_run_end;
            }
            const size_t rem = number_run_end - pos;
            const size_t take = rem % 3 == 0 ? 3 : rem % 3;
            add(pos + take);
            pos += take;
            continue;
        }

        //  ?[^\s\p{L}\p{N}]+[\r\n/]*
        const size_t q = cp == ' ' ? pos + 1 : pos;
        if (q < n && is_other(fl[q])) {
            end = q + 1;
            while (end < n && is_other(fl[end])) ++end;
            while (end < n && (cps[end] == '\r' || cps[end] == '\n' || cps[end] == '/')) ++end;
            add(end);
            pos = end;
            continue;
        }

        // \s*[\r\n]+ | \s+(?!\S) | \s+
        if (f & kWhitespace) {
            size_t ws_end = pos, last_rn = (size_t) -1;
            while (ws_end < n && (fl[ws_end] & kWhitespace)) {
                if (cps[ws_end] == '\r' || cps[ws_end] == '\n') last_rn = ws_end;
                ++ws_end;
            }
            if (last_rn != (size_t) -1) {
                add(last_rn + 1);
                pos = last_rn + 1;
                continue;
            }
            if (ws_end == n) {
                add(ws_end);
                pos = ws_end;
                continue;
            }
            if (ws_end - pos > 1) {
                add(ws_end - 1);
                pos = ws_end - 1;
                continue;
            }
            add(ws_end);
            pos = ws_end;
            continue;
        }

        add(pos + 1);   // unreachable for Unicode text; a stray byte decodes as U+FFFD and takes alt 5
        pos += 1;
    }
}

}  // namespace halo::program::tokenizer
