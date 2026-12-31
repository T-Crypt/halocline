// src/program/tokenizer/tekken.cpp - load a Mistral Tekken v15 tokenizer from the raw tokenizer/tekken.json section.
//
// tekken.json holds config.pattern (pretok_mistral), vocab entries {rank, token_bytes (base64), token_str} with
// contiguous ranks 0..n_vocab-1, and special_tokens {rank, token_str, is_control} with ids 0..n_special-1.
// tiktoken's byte BPE merges a pair whenever the concatenated bytes name a vocabulary token, using that token's
// rank; the pair table here holds every split of a vocabulary token into two vocabulary tokens, at the token's rank.
#include "halo/program/tokenizer.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "bytes_hash.hpp"
#include "halo/program/json_scan.hpp"
#include "tk_unicode_flags.hpp"

namespace halo::program {

namespace {

using json::Scan;

bool skip_value(Scan& sc) {
    sc.ws();
    if (sc.i >= sc.s.size()) return false;
    const char c = sc.s[sc.i];
    if (c == '"') {
        std::string tmp;
        return sc.str(tmp);
    }
    if (c == '{') {
        if (!sc.eat('{')) return false;
        if (sc.eat('}')) return true;
        for (;;) {
            std::string key;
            if (!sc.str(key) || !sc.eat(':') || !skip_value(sc)) return false;
            if (sc.eat('}')) return true;
            if (!sc.eat(',')) return false;
        }
    }
    if (c == '[') {
        if (!sc.eat('[')) return false;
        if (sc.eat(']')) return true;
        for (;;) {
            if (!skip_value(sc)) return false;
            if (sc.eat(']')) return true;
            if (!sc.eat(',')) return false;
        }
    }
    const size_t begin = sc.i;
    while (sc.i < sc.s.size()) {
        const char d = sc.s[sc.i];
        if (d == ',' || d == '}' || d == ']' || d == ' ' || d == '\n' || d == '\t' || d == '\r') break;
        ++sc.i;
    }
    return sc.i > begin;
}

int b64_digit(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

bool b64_decode(std::string_view in, std::string& out) {
    out.clear();
    if (in.size() % 4 != 0) return false;
    out.reserve(in.size() / 4 * 3);
    for (size_t i = 0; i < in.size(); i += 4) {
        const char c0 = in[i], c1 = in[i + 1], c2 = in[i + 2], c3 = in[i + 3];
        const int v0 = b64_digit(c0), v1 = b64_digit(c1);
        if (v0 < 0 || v1 < 0) return false;
        if (c2 == '=' || c3 == '=') {
            if (i + 4 != in.size()) return false;
            if (c2 == '=' && c3 != '=') return false;
            const int v2 = c2 == '=' ? 0 : b64_digit(c2);
            const int v3 = c3 == '=' ? 0 : b64_digit(c3);
            if (v2 < 0 || v3 < 0) return false;
            if ((c2 == '=' && (v1 & 0x0F) != 0) || (c2 != '=' && c3 == '=' && (v2 & 0x03) != 0)) return false;
            out += (char) ((v0 << 2) | (v1 >> 4));
            if (c2 != '=') out += (char) (((v1 & 0x0F) << 4) | (v2 >> 2));
            if (c3 != '=') out += (char) (((v2 & 0x03) << 6) | v3);
            continue;
        }
        const int v2 = b64_digit(c2), v3 = b64_digit(c3);
        if (v2 < 0 || v3 < 0) return false;
        out += (char) ((v0 << 2) | (v1 >> 4));
        out += (char) (((v1 & 0x0F) << 4) | (v2 >> 2));
        out += (char) (((v2 & 0x03) << 6) | v3);
    }
    return true;
}

inline uint64_t pair_key(int32_t left, int32_t right) { return ((uint64_t) (uint32_t) left << 32) | (uint32_t) right; }
inline size_t pair_slot(uint64_t key, uint64_t mask) { return (size_t) (((key * 0x9E3779B97F4A7C15ull) >> 24) & mask); }

struct VocabEntry {
    std::string bytes;
};

struct SpecialEntry {
    int64_t rank = -1;
    std::string str;
};

}  // namespace

bool Tokenizer::load_tekken(std::string_view tekken_json, std::string& err) {
    reset_tables();
    (void) tokenizer::tk::cpt_flag_table();
    auto fail = [&](std::string message) {
        reset_tables();
        err = std::move(message);
        return false;
    };

    int64_t cfg_n_special = -1, cfg_vocab_size = -1;
    std::vector<VocabEntry> vocab;
    std::vector<SpecialEntry> specials;

    Scan sc{tekken_json};
    if (!sc.eat('{')) return fail("tekken.json: not an object");
    if (!sc.eat('}')) {
        for (;;) {
            std::string key;
            if (!sc.str(key) || !sc.eat(':')) return fail("tekken.json: bad top-level entry");
            if (key == "config") {
                if (!sc.eat('{')) return fail("tekken.json: config is not an object");
                if (!sc.eat('}')) {
                    for (;;) {
                        std::string ck;
                        if (!sc.str(ck) || !sc.eat(':')) return fail("tekken.json: bad config entry");
                        if (ck == "default_num_special_tokens") {
                            if (!sc.integer(cfg_n_special)) return fail("tekken.json: bad default_num_special_tokens");
                        } else if (ck == "default_vocab_size") {
                            if (!sc.integer(cfg_vocab_size)) return fail("tekken.json: bad default_vocab_size");
                        } else if (!skip_value(sc)) {
                            return fail("tekken.json: bad config value");
                        }
                        if (sc.eat('}')) break;
                        if (!sc.eat(',')) return fail("tekken.json: bad config object");
                    }
                }
            } else if (key == "vocab") {
                if (!sc.eat('[')) return fail("tekken.json: vocab is not an array");
                if (!sc.eat(']')) {
                    for (;;) {
                        if (!sc.eat('{')) return fail("tekken.json: vocab entry is not an object");
                        int64_t rank = -1;
                        std::string bytes;
                        bool have_rank = false, have_bytes = false;
                        if (!sc.eat('}')) {
                            for (;;) {
                                std::string vk;
                                if (!sc.str(vk) || !sc.eat(':')) return fail("tekken.json: bad vocab entry");
                                if (vk == "rank") {
                                    if (!sc.integer(rank)) return fail("tekken.json: bad vocab rank");
                                    have_rank = true;
                                } else if (vk == "token_bytes") {
                                    std::string text;
                                    if (!sc.str(text) || !b64_decode(text, bytes))
                                        return fail("tekken.json: bad token_bytes");
                                    have_bytes = true;
                                } else if (!skip_value(sc)) {
                                    return fail("tekken.json: bad vocab field");
                                }
                                if (sc.eat('}')) break;
                                if (!sc.eat(',')) return fail("tekken.json: bad vocab object");
                            }
                        }
                        if (!have_rank || !have_bytes) return fail("tekken.json: vocab entry misses rank or token_bytes");
                        if (rank < 0) return fail("tekken.json: negative vocab rank");
                        if ((int64_t) vocab.size() != rank) return fail("tekken.json: vocab rank is not its index");
                        vocab.push_back({std::move(bytes)});
                        if (sc.eat(']')) break;
                        if (!sc.eat(',')) return fail("tekken.json: bad vocab array");
                    }
                }
            } else if (key == "special_tokens") {
                if (!sc.eat('[')) return fail("tekken.json: special_tokens is not an array");
                if (!sc.eat(']')) {
                    for (;;) {
                        if (!sc.eat('{')) return fail("tekken.json: special entry is not an object");
                        SpecialEntry e;
                        bool have_rank = false, have_str = false;
                        if (!sc.eat('}')) {
                            for (;;) {
                                std::string sk;
                                if (!sc.str(sk) || !sc.eat(':')) return fail("tekken.json: bad special entry");
                                if (sk == "rank") {
                                    if (!sc.integer(e.rank)) return fail("tekken.json: bad special rank");
                                    have_rank = true;
                                } else if (sk == "token_str") {
                                    if (!sc.str(e.str)) return fail("tekken.json: bad special token_str");
                                    have_str = true;
                                } else if (!skip_value(sc)) {
                                    return fail("tekken.json: bad special field");
                                }
                                if (sc.eat('}')) break;
                                if (!sc.eat(',')) return fail("tekken.json: bad special object");
                            }
                        }
                        if (!have_rank || !have_str) return fail("tekken.json: special entry misses rank or token_str");
                        specials.push_back(std::move(e));
                        if (sc.eat(']')) break;
                        if (!sc.eat(',')) return fail("tekken.json: bad special_tokens array");
                    }
                }
            } else if (!skip_value(sc)) {
                return fail("tekken.json: bad top-level value");
            }
            if (sc.eat('}')) break;
            if (!sc.eat(',')) return fail("tekken.json: unterminated object");
        }
    }
    sc.ws();
    if (sc.i != sc.s.size()) return fail("tekken.json: trailing bytes after the object");
    if (vocab.empty()) return fail("tekken.json: empty vocabulary");

    const int64_t n_special = cfg_n_special >= 0 ? cfg_n_special : (int64_t) specials.size();
    if (n_special < 0) return fail("tekken.json: negative special token count");
    const int64_t n_words = cfg_vocab_size >= 0 ? cfg_vocab_size : n_special + (int64_t) vocab.size();
    if (n_words < n_special) return fail("tekken.json: default_vocab_size is below the special token count");
    const size_t inner = (size_t) (n_words - n_special);
    if (inner > vocab.size()) return fail("tekken.json: default_vocab_size exceeds vocab");

    raw_.assign((size_t) n_words, std::string());
    n_special_ = (size_t) n_special;
    std::vector<uint8_t> special_seen((size_t) n_special, 0);
    std::vector<std::string> special_str((size_t) n_special);
    for (auto& e : specials) {
        if (e.rank < 0 || e.rank >= n_special) return fail("tekken.json: special rank out of range");
        if (special_seen[(size_t) e.rank]) return fail("tekken.json: duplicate special rank");
        special_seen[(size_t) e.rank] = 1;
        special_str[(size_t) e.rank] = std::move(e.str);
    }
    std::vector<Literal> literals;
    literals.reserve((size_t) n_special);
    for (size_t r = 0; r < (size_t) n_special; ++r) {
        if (!special_seen[r]) special_str[r] = "<SPECIAL_" + std::to_string(r) + ">";
        raw_[r] = std::move(special_str[r]);
        literals.push_back({raw_[r], (int32_t) r, true});
    }
    for (size_t r = 0; r < inner; ++r) {
        const int32_t id = (int32_t) (n_special + (int64_t) r);
        raw_[(size_t) id] = std::move(vocab[r].bytes);
        if (r < 256) {
            if (raw_[(size_t) id].size() != 1 || (uint8_t) raw_[(size_t) id][0] != r)
                return fail("tekken.json: byte tokens are not ranks 0..255");
            byte_id_[r] = id;
        }
    }

    // Direct token lookup: tiktoken returns a piece that is itself a token without merging it.
    size_t cap = 1024;
    while (cap < inner * 2) cap <<= 1;
    direct_.assign(cap, DirectEntry());
    direct_mask_ = cap - 1;
    for (size_t r = 0; r < inner; ++r) {
        const int32_t id = (int32_t) (n_special + (int64_t) r);
        const std::string& bytes = raw_[(size_t) id];
        const uint64_t h = tokenizer::hash_bytes(bytes.data(), bytes.size());
        size_t slot = (size_t) ((h ^ (h >> 32)) & direct_mask_);
        for (;;) {
            DirectEntry& e = direct_[slot];
            if (e.id == ~0u) {
                e = {h, (uint32_t) id};
                break;
            }
            if (e.hash == h && raw_[e.id] == bytes) return fail("tekken.json: duplicate token bytes");
            slot = (slot + 1) & direct_mask_;
        }
    }

    // Every split of a token into two vocabulary tokens is a mergeable pair at the token's rank.
    size_t mcap = 1024;
    while (mcap < inner * 2) mcap <<= 1;
    merges_.assign(mcap, Merge());
    merge_mask_ = mcap - 1;
    size_t used = 0;
    auto merge_grow = [&]() {
        const size_t ncap = merges_.size() * 2;
        std::vector<Merge> bigger(ncap);
        for (const Merge& m : merges_) {
            if (m.key == ~0ull) continue;
            size_t s = pair_slot(m.key, ncap - 1);
            while (bigger[s].key != ~0ull) s = (s + 1) & (ncap - 1);
            bigger[s] = m;
        }
        merges_.swap(bigger);
        merge_mask_ = ncap - 1;
    };
    for (size_t r = 256; r < inner; ++r) {
        const int32_t id = (int32_t) (n_special + (int64_t) r);
        const std::string& bytes = raw_[(size_t) id];
        const size_t len = bytes.size();
        if (len < 2) continue;
        for (size_t split = 1; split < len; ++split) {
            const int32_t left = find_direct(bytes.data(), split);
            if (left < 0) continue;
            const int32_t right = find_direct(bytes.data() + split, len - split);
            if (right < 0) continue;
            if ((used + 1) * 10 > merges_.size() * 7) merge_grow();
            const uint64_t key = pair_key(left, right);
            size_t s = pair_slot(key, merge_mask_);
            while (merges_[s].key != ~0ull && merges_[s].key != key) s = (s + 1) & merge_mask_;
            if (merges_[s].key == ~0ull) ++used;
            merges_[s] = {key, (uint32_t) r, id};
        }
    }

    build_literals(always_, {});
    build_literals(all_, literals);
    err.clear();
    return true;
}

}  // namespace halo::program
