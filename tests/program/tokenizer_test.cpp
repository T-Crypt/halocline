// tests/program/tokenizer_test.cpp - the C++ tokenizer: a synthetic vocabulary (always), and, given a pack's tokenizer
// directory and a golden file made by tokenizer_parity.py, exact ids against the reference tokenizer.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "halo/program/tokenizer.hpp"
#include "unicode_flags.hpp"

// The Qwen pre-tokenizer is shared (the tokenizer library); the others belong to the models this build contains.
#ifdef HALO_MODEL_DEEPSEEK41
#include "models/deepseek41/adapter.hpp"
#endif
namespace halo::program::tokenizer { void pretok_qwen35(const char* text, size_t size, std::vector<size_t>& ends); }

using halo::program::Tokenizer;

namespace {
using PreTok = void (*)(const char*, size_t, std::vector<size_t>&);
#ifdef HALO_MODEL_DEEPSEEK41
constexpr PreTok kJoyai = halo::models::deepseek41::pretok_joyai;
#else
constexpr PreTok kJoyai = nullptr;
#endif
constexpr PreTok kQwen35 = halo::program::tokenizer::pretok_qwen35;
constexpr PreTok kMistral = halo::program::tokenizer::pretok_mistral;
}  // namespace

namespace {

int failures = 0;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

std::string read_all(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// the byte alphabet spelling of a raw string, UTF-8
std::string spell(const std::string& raw) {
    std::string out;
    uint32_t next = 256;
    uint32_t map[256];
    for (int b = 0; b < 256; ++b) {
        const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        map[b] = plain ? (uint32_t) b : next++;
    }
    for (unsigned char c : raw) {
        const uint32_t cp = map[c];
        if (cp < 0x80) out += (char) cp;
        else { out += (char) (0xC0 | (cp >> 6)); out += (char) (0x80 | (cp & 0x3F)); }
    }
    return out;
}

void synthetic() {
    // vocabulary: the 256 byte tokens, then merges a+b, ab+c, b+c, aa, then specials
    std::string vocab = "{", merges, types = "[";
    std::vector<std::string> toks;
    for (int b = 0; b < 256; ++b) toks.push_back(spell(std::string(1, (char) b)));
    const char* extra[] = {"ab", "abc", "bc", "aa", "aaa"};
    for (const char* e : extra) toks.push_back(e);
    toks.push_back("<|ctl|>");
    toks.push_back("<usr>");
    for (size_t i = 0; i < toks.size(); ++i) {
        std::string key;
        for (char c : toks[i]) { if (c == '"' || c == '\\') key += '\\'; key += c; }
        vocab += (i ? "," : "") + std::string("\"") + key + "\":" + std::to_string(i);
        types += (i ? "," : "") + std::string(i == 261 ? "3" : i == 262 ? "4" : "1");
    }
    vocab += "}";
    types += "]";
    merges = "b c\na b\nab c\na a\naa a";   // ranks: bc 0, ab 1, abc 2, aa 3, aaa 4
    Tokenizer t;
    std::string err;
    t.set_pretokenize(kQwen35);
    CHECK(t.load(vocab, merges, types, err));
    std::vector<int32_t> ids;
    CHECK(t.encode("abc", false, {}, ids, err));
    // lowest rank first: b+c (0) beats a+b (1), so a, bc
    CHECK((ids == std::vector<int32_t>{'a', 258}));
    // the winning merge is the last pair of a 2-byte and of a 3-byte piece
    CHECK(t.encode("ab", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{256}));
    CHECK(t.encode("bc", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{258}));
    CHECK(t.encode("aab", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'a', 256}));
    CHECK(t.encode("xbc", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'x', 258}));
    CHECK(t.encode("aaa", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{260}));
    CHECK(t.encode("aaaa", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{259, 259}));
    // a long run takes the heap path and must equal the rescanning path piece by piece
    std::string longw(200, 'a');
    CHECK(t.encode(longw, false, {}, ids, err));
    size_t total = 0;
    for (int32_t id : ids) total += t.token_bytes(id).size();
    CHECK(total == 200);
    CHECK(t.encode("x<|ctl|>y<usr>", false, {}, ids, err));
    CHECK(ids.back() == 262 && std::find(ids.begin(), ids.end(), 261) == ids.end());
    CHECK(t.encode("x<|ctl|>y<usr>", true, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'x', 261, 'y', 262}));
    CHECK(t.encode("x<|ctl|>y", true, {{1, 8}}, ids, err));
    CHECK(std::find(ids.begin(), ids.end(), 261) == ids.end());
    CHECK(t.encode("", true, {}, ids, err) && ids.empty());
    // the same piece twice: the memo returns the same ids
    CHECK(t.encode("abcabc abcabc", false, {}, ids, err));
    CHECK(t.encode("abcabc abcabc", false, {}, ids, err));
    std::string bad;
    CHECK(!t.load("{\"a\":1", "", "[]", bad));
}

std::string b64(const std::string& raw) {
    static const char tab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < raw.size(); i += 3) {
        const uint32_t a = (uint8_t) raw[i];
        const uint32_t b = i + 1 < raw.size() ? (uint8_t) raw[i + 1] : 0;
        const uint32_t c = i + 2 < raw.size() ? (uint8_t) raw[i + 2] : 0;
        out += tab[a >> 2];
        out += tab[((a & 3) << 4) | (b >> 4)];
        out += i + 1 < raw.size() ? tab[((b & 15) << 2) | (c >> 6)] : '=';
        out += i + 2 < raw.size() ? tab[c & 63] : '=';
    }
    return out;
}

std::string json_string(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { out += '\\'; out += (char) c; }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out += (char) c;
    }
    out += '"';
    return out;
}

struct RefLiteral {
    std::string text;
    int32_t id = -1;
};

std::vector<int32_t> ref_encode_bytes(const std::string& text, const std::vector<Tokenizer::Span>& plain,
                                      const std::vector<RefLiteral>& literals, int32_t byte_base) {
    std::vector<RefLiteral> sorted = literals;
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const RefLiteral& a, const RefLiteral& b) { return a.text.size() > b.text.size(); });
    std::vector<uint32_t> by_first[256];
    for (uint32_t i = 0; i < sorted.size(); ++i)
        if (!sorted[i].text.empty()) by_first[(uint8_t) sorted[i].text[0]].push_back(i);
    std::vector<int32_t> out;
    size_t pos = 0, scan = 0;
    const size_t n = text.size();
    auto emit_bytes = [&](size_t end) {
        for (size_t i = pos; i < end; ++i) out.push_back(byte_base + (int32_t) (uint8_t) text[i]);
    };
    while (scan < n && !sorted.empty()) {
        size_t at = scan;
        const RefLiteral* hit = nullptr;
        while (at < n) {
            for (uint32_t idx : by_first[(uint8_t) text[at]]) {
                const RefLiteral& lit = sorted[idx];
                if (lit.text.size() <= n - at &&
                    std::memcmp(text.data() + at, lit.text.data(), lit.text.size()) == 0) {
                    hit = &lit;
                    break;
                }
            }
            if (hit != nullptr) break;
            ++at;
        }
        if (hit == nullptr) break;
        const size_t end = at + hit->text.size();
        bool inside = false;
        for (const Tokenizer::Span& s : plain) inside = inside || (s.begin <= at && at < s.end);
        scan = end;
        if (inside) continue;
        emit_bytes(at);
        out.push_back(hit->id);
        pos = end;
    }
    emit_bytes(n);
    return out;
}

void check_ref_encode(Tokenizer& t, const std::string& text, bool parse_special,
                      const std::vector<Tokenizer::Span>& plain, const std::vector<RefLiteral>& literals,
                      int32_t byte_base) {
    std::vector<int32_t> got;
    std::string err;
    if (!t.encode(text, parse_special, plain, got, err)) {
        std::fprintf(stderr, "FAIL encode error: %s\n", err.c_str());
        ++failures;
        return;
    }
    const std::vector<int32_t> want = ref_encode_bytes(text, plain, literals, byte_base);
    std::string back;
    for (int32_t id : got) back += t.token_bytes(id);
    if (got == want && back == text) return;
    ++failures;
    size_t d = 0;
    while (d < got.size() && d < want.size() && got[d] == want[d]) ++d;
    std::fprintf(stderr, "FAIL literal parity: %zu text bytes, got %zu ids, want %zu, first diff %zu, special=%d",
                 text.size(), got.size(), want.size(), d, parse_special ? 1 : 0);
    if (got != want) {
        std::fprintf(stderr, " got[%zu]=%d want[%zu]=%d", d, d < got.size() ? got[d] : -1, d,
                     d < want.size() ? want[d] : -1);
    }
    if (back != text) std::fprintf(stderr, " round-trip differs");
    std::fprintf(stderr, "\n");
}

std::string make_byte_tekken(int n_special, const std::vector<std::pair<int, std::string>>& specials) {
    std::string json = "{\"config\":{\"pattern\":\"x\",\"num_vocab_tokens\":256,\"default_vocab_size\":" +
                       std::to_string(n_special + 256) + ",\"default_num_special_tokens\":" +
                       std::to_string(n_special) + ",\"version\":\"v15\"},\"vocab\":[";
    for (int r = 0; r < 256; ++r) {
        json += std::string(r ? "," : "") + "{\"rank\":" + std::to_string(r) + ",\"token_bytes\":" +
                json_string(b64(std::string(1, (char) r))) + ",\"token_str\":null}";
    }
    json += "],\"special_tokens\":[";
    for (size_t i = 0; i < specials.size(); ++i) {
        json += std::string(i ? "," : "") + "{\"rank\":" + std::to_string(specials[i].first) +
                ",\"token_str\":" + json_string(specials[i].second) + ",\"is_control\":true}";
    }
    json += "]}";
    return json;
}

void literal_trie_tekken() {
    constexpr int n_special = 40;
    const std::vector<std::pair<int, const char*>> defined = {
        {0, "<s>"}, {2, "</s>"}, {4, "<unk>"}, {5, "[INST]"}, {6, "[/INST]"}, {7, "[DUP]"}, {8, "[DUP]"},
        {9, "[THINK]"}, {10, "[/THINK]"}, {11, "[TOOL_CALLS]"}, {12, "[ARGS]"},
        {13, "[MODEL_SETTINGS]"}, {14, "[/MODEL_SETTINGS]"}, {15, "<div>"}, {16, "</div>"},
        {17, "<div class=\"x\">"}, {18, "<a href=\""}, {19, "<span>"}, {20, "</span>"}, {21, "<!--"},
        {22, "-->"}, {23, "<script>"}, {24, "</script>"}, {25, "<br/>"}, {26, "<s>x"}, {27, "<"}, {28, "</"},
        {29, "["}, {31, "[I"}, {32, "]"}, {33, "\xE4\xBD\xA0"}, {34, "<s>\xE4\xBD\xA0"}, {35, "<|im_start|>"},
        {36, "<|im_end|>"}, {37, "a<b"}, {38, "a<"}, {39, "<!-- c -->"}};
    std::vector<std::string> by_rank(n_special);
    std::vector<std::pair<int, std::string>> specials;
    for (const auto& [rank, text] : defined) {
        by_rank[(size_t) rank] = text;
        specials.push_back({rank, text});
    }
    for (int r = 0; r < n_special; ++r)
        if (by_rank[(size_t) r].empty()) by_rank[(size_t) r] = "<SPECIAL_" + std::to_string(r) + ">";

    Tokenizer t;
    std::string err;
    t.set_pretokenize(kMistral);
    CHECK(t.load_tekken(make_byte_tekken(n_special, specials), err));
    CHECK(t.n_special() == (size_t) n_special);
    CHECK(t.token_bytes(1) == "<SPECIAL_1>");
    CHECK(t.token_bytes(3) == "<SPECIAL_3>");
    CHECK(t.token_bytes(30) == "<SPECIAL_30>");
    std::vector<int32_t> ids;
    CHECK(t.encode("[DUP]", true, {}, ids, err) && (ids == std::vector<int32_t>{7}));
    CHECK(t.encode("<SPECIAL_30>", true, {}, ids, err) && (ids == std::vector<int32_t>{30}));
    CHECK(t.encode("<SPECIAL_3>", true, {}, ids, err) && (ids == std::vector<int32_t>{3}));
    CHECK(t.encode("<s>x", true, {}, ids, err) && (ids == std::vector<int32_t>{26}));
    CHECK(t.encode("<div class=\"x\">hi</div>", true, {}, ids, err) &&
          (ids == std::vector<int32_t>{17, (int32_t) (n_special + 'h'), (int32_t) (n_special + 'i'), 16}));
    CHECK(t.encode("<s>[INST]</s>", true, {{3, 9}}, ids, err) &&
          (ids == std::vector<int32_t>{0, (int32_t) (n_special + '['), (int32_t) (n_special + 'I'),
                                       (int32_t) (n_special + 'N'), (int32_t) (n_special + 'S'),
                                       (int32_t) (n_special + 'T'), (int32_t) (n_special + ']'), 2}));

    std::vector<RefLiteral> ref;
    for (int r = 0; r < n_special; ++r) ref.push_back({by_rank[(size_t) r], r});
    const std::vector<RefLiteral> no_lits;

    const std::vector<std::string> fixed = {
        "", "<", "</", "<s>", "</s>", "<s>x", "<s>x</s>", "<s><s>", "[", "[I", "[INST]", "[/INST]", "[DUP]",
        "[DUP][DUP]", "[DUP]x[DUP]",
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]",
        "[THINK]x[/THINK][TOOL_CALLS]fn[ARGS]{}[/TOOL_CALLS]", "<SPECIAL_1>", "<SPECIAL_3>", "<SPECIAL_30>",
        "<SPECIAL_30>x", "<SPECIAL_3><SPECIAL_30>", "<SPECIAL_1><SPECIAL_30>x", "<div>", "<div class=\"x\">",
        "<div class=\"x\">hi</div>", "<div class=\"y\">hi</div>", "<span>a</span>", "</span>",
        "<a href=\"x\">link</a>", "<!-- c -->", "<!-- hi -->", "<script>if (a<b) x</script>", "<br/>", "<br/>x",
        "<p>Hello <b>world</b></p>", "<div><span>x</span></div>", "a<b", "a<", "a<b<", "<s>\xE4\xBD\xA0<s>\xE4\xBD\xA0",
        "\xE4\xBD\xA0", "x<s>y", "x</s>y", "x[INST]y", "x[DUP]y", "<|im_start|>user\nHi<|im_end|>\n",
        "x<SPECIAL_3>y<SPECIAL_30>z"};
    for (const std::string& text : fixed) {
        const std::vector<Tokenizer::Span> none;
        check_ref_encode(t, text, true, none, ref, n_special);
        check_ref_encode(t, text, false, none, no_lits, n_special);
        if (!text.empty()) {
            check_ref_encode(t, text, true, {{0, text.size()}}, ref, n_special);
            check_ref_encode(t, text, true, {{0, 1}}, ref, n_special);
            if (text.size() > 2) check_ref_encode(t, text, true, {{1, text.size() - 1}}, ref, n_special);
        }
    }

    const std::vector<std::string> atoms = {
        "<s>", "</s>", "<SPECIAL_1>", "<SPECIAL_3>", "<SPECIAL_30>", "<", "</", "[", "[I", "[INST]", "[/INST]",
        "[DUP]", "[THINK]", "[ARGS]", "<!--", "-->", "<div>", "<div class=\"x\">", "</div>", "<span>", "</span>",
        "<script>", "</script>", "<br/>", "a", "b", "x", "y", " ", "\n", "0", ">", "/", "\xE4\xBD\xA0",
        "<s>\xE4\xBD\xA0", "a<b", "a<", "&amp;", "\""};
    std::mt19937 rng(0x5eed);
    for (int n = 0; n < 1500; ++n) {
        std::string text;
        const int parts = (int) (rng() % 7);
        for (int k = 0; k < parts; ++k) text += atoms[rng() % atoms.size()];
        const bool special = rng() % 2 == 0;
        std::vector<Tokenizer::Span> plain;
        if (rng() % 3 == 0 && !text.empty()) {
            const size_t a = rng() % (text.size() + 1);
            const size_t b = a + rng() % (text.size() - a + 1);
            plain.push_back({a, b});
            if (rng() & 1) {
                const size_t c = rng() % (text.size() + 1);
                const size_t d = c + rng() % (text.size() - c + 1);
                plain.push_back({c, d});
            }
        }
        check_ref_encode(t, text, special, plain, special ? ref : no_lits, n_special);
    }
}

void literal_trie_single_first() {
    constexpr int n_special = 12;
    const std::vector<std::pair<int, const char*>> defined = {
        {0, "<s>"}, {2, "</s>"}, {3, "<div>"}, {4, "<div class=\"x\">"}, {6, "<br/>"},
        {7, "<span>"}, {8, "<script>"}, {9, "<a>"}, {10, "<s>x"}};
    std::vector<std::string> by_rank(n_special);
    std::vector<std::pair<int, std::string>> specials;
    for (const auto& [rank, text] : defined) {
        by_rank[(size_t) rank] = text;
        specials.push_back({rank, text});
    }
    for (int r = 0; r < n_special; ++r)
        if (by_rank[(size_t) r].empty()) by_rank[(size_t) r] = "<SPECIAL_" + std::to_string(r) + ">";
    for (const std::string& s : by_rank) CHECK(!s.empty() && s[0] == '<');

    Tokenizer t;
    std::string err;
    t.set_pretokenize(kMistral);
    CHECK(t.load_tekken(make_byte_tekken(n_special, specials), err));
    std::vector<RefLiteral> ref;
    for (int r = 0; r < n_special; ++r) ref.push_back({by_rank[(size_t) r], r});
    const std::vector<RefLiteral> no_lits;

    const std::vector<std::string> fixed = {
        "", "x", "no specials here", "<", "<s>", "<s>x", "<div>", "<div class=\"x\">y</div>", "</s>",
        "<SPECIAL_1>", "<SPECIAL_11>", "<SPECIAL_1><SPECIAL_11>", "a<s>b", "a<div class=\"x\">b", "<span>",
        "<script>x</script>", "<br/>", "<a>x</a>"};
    for (const std::string& text : fixed) {
        check_ref_encode(t, text, true, {}, ref, n_special);
        check_ref_encode(t, text, false, {}, no_lits, n_special);
        if (!text.empty()) check_ref_encode(t, text, true, {{0, text.size()}}, ref, n_special);
    }
    const std::vector<std::string> atoms = {"<", "<s", "<s>", "<div", "<div class=\"x\">", "</s>", "<SPECIAL_1",
                                            "<SPECIAL_11>", "<span>", "a", " ", "x", "\n", ">"};
    std::mt19937 rng(0x51f1);
    for (int n = 0; n < 600; ++n) {
        std::string text;
        const int parts = (int) (rng() % 6);
        for (int k = 0; k < parts; ++k) text += atoms[rng() % atoms.size()];
        const bool special = rng() % 2 == 0;
        check_ref_encode(t, text, special, {}, special ? ref : no_lits, n_special);
    }
}

void literal_trie_load() {
    const std::vector<std::pair<const char*, int>> extra = {
        {"<b>", 4}, {"</b>", 4}, {"<b class=\"x\">", 4}, {"<s>", 4}, {"[INST]", 4}, {"<SPECIAL_1>", 4},
        {"a<b", 4}, {"a<", 4}, {"[ctl]", 3}, {"[ctl long]", 3}, {"<i>", 3}};
    std::string vocab = "{", types = "[";
    for (int b = 0; b < 256; ++b) {
        vocab += std::string(b ? "," : "") + json_string(spell(std::string(1, (char) b))) + ":" + std::to_string(b);
        types += std::string(b ? "," : "") + "1";
    }
    for (size_t i = 0; i < extra.size(); ++i) {
        vocab += "," + json_string(extra[i].first) + ":" + std::to_string(256 + i);
        types += "," + std::to_string(extra[i].second);
    }
    vocab += "}";
    types += "]";

    Tokenizer t;
    std::string err;
    t.set_pretokenize(kMistral);
    CHECK(t.load(vocab, "", types, err));
    CHECK(t.vocab_size() == 256 + extra.size());
    std::vector<RefLiteral> always, all_lits;
    for (size_t i = 0; i < extra.size(); ++i) {
        const RefLiteral lit{extra[i].first, (int32_t) (256 + i)};
        all_lits.push_back(lit);
        if (extra[i].second == 4) always.push_back(lit);
    }
    const std::vector<std::string> fixed = {
        "", "<b>x</b>", "<b class=\"x\">y", "a<b", "a<x", "<s>[INST]<SPECIAL_1>", "[ctl]", "[ctl][ctl long]",
        "[ctl long]x", "<i>x</i>", "<b class=\"y\">", "no tags", "<b><b>", "a<b c", "<s><s>", "[INST]", "<i>"};
    for (const std::string& text : fixed) {
        check_ref_encode(t, text, false, {}, always, 0);
        check_ref_encode(t, text, true, {}, all_lits, 0);
        if (!text.empty()) {
            check_ref_encode(t, text, false, {{0, text.size()}}, always, 0);
            check_ref_encode(t, text, true, {{0, text.size()}}, all_lits, 0);
            check_ref_encode(t, text, true, {{0, text.size() > 3 ? 3 : text.size()}}, all_lits, 0);
        }
    }
    const std::vector<std::string> atoms = {"<b>", "</b>", "<b class=\"x\">", "<s>", "[INST]", "<SPECIAL_1>",
                                            "a<b", "a<", "[ctl]", "[ctl long]", "<i>", "<", "<b", "[", "a", "x", " ",
                                            "\n", ">"};
    std::mt19937 rng(0x10ad);
    for (int n = 0; n < 800; ++n) {
        std::string text;
        const int parts = (int) (rng() % 7);
        for (int k = 0; k < parts; ++k) text += atoms[rng() % atoms.size()];
        std::vector<Tokenizer::Span> plain;
        if (rng() % 3 == 0 && !text.empty()) {
            const size_t a = rng() % (text.size() + 1);
            const size_t b = a + rng() % (text.size() - a + 1);
            plain.push_back({a, b});
        }
        const bool parse_special = rng() % 2 == 0;
        check_ref_encode(t, text, parse_special, plain, parse_special ? all_lits : always, 0);
    }
}

std::vector<std::string> mistral_pieces(const std::string& text) {
    std::vector<size_t> ends;
    kMistral(text.data(), text.size(), ends);
    std::vector<std::string> out;
    size_t begin = 0;
    for (size_t end : ends) {
        out.push_back(text.substr(begin, end - begin));
        begin = end;
    }
    CHECK(begin == text.size());
    return out;
}

void check_pieces(const std::string& text, const std::vector<std::string>& want) {
    const std::vector<std::string> got = mistral_pieces(text);
    if (got == want) return;
    std::fprintf(stderr, "FAIL mistral pieces of:");
    for (unsigned char c : text) std::fprintf(stderr, " %02x", c);
    std::fprintf(stderr, "\n  got:");
    for (const auto& p : got) std::fprintf(stderr, " [%s]", p.c_str());
    std::fprintf(stderr, "\n  want:");
    for (const auto& p : want) std::fprintf(stderr, " [%s]", p.c_str());
    std::fprintf(stderr, "\n");
    ++failures;
}

void pretok_offsets_and_reuse() {
    std::vector<size_t> ends(3, 999);
    kMistral("", 0, ends);
    CHECK(ends.empty());
    kMistral("1234567", 7, ends);
    CHECK((ends == std::vector<size_t>{1, 4, 7}));
    const std::string cn = "\xE4\xBD\xA0\xE5\xA5\xBD\xEF\xBC\x8C\xE4\xB8\x96\xE7\x95\x8C";
    kMistral(cn.data(), cn.size(), ends);
    CHECK((ends == std::vector<size_t>{6, 15}));
    std::string big;
    for (int i = 0; i < 500; ++i) big += "The quick brown fox 1234567!\n  <s>[INST]\xE4\xBD\xA0";
    kMistral(big.data(), big.size(), ends);
    const std::vector<size_t> big_ends = ends;
    CHECK(!big_ends.empty() && big_ends.back() == big.size());
    bool increasing = true;
    size_t prev = 0;
    for (size_t e : big_ends) {
        if (e <= prev || e > big.size()) increasing = false;
        prev = e;
    }
    CHECK(increasing);
    ends.assign(4, 777);
    kMistral("Hi", 2, ends);
    CHECK((ends == std::vector<size_t>{2}));
    ends.assign(4, 777);
    kMistral("", 0, ends);
    CHECK(ends.empty());
    check_pieces("Hello, world!", {"Hello", ",", " world", "!"});
    kMistral(big.data(), big.size(), ends);
    CHECK(ends == big_ends);
}

void synthetic_tekken() {
    // 4 specials and 263 regular tokens: the 256 bytes, then ab, bc, abc, he, ll, hello, aa.
    const char* specials[] = {"<unk>", "<s>", "</s>", "[INST]"};
    const char* extra[] = {"ab", "bc", "abc", "he", "ll", "hello", "aa"};
    std::string json = "{\"config\":{\"pattern\":\"x\",\"num_vocab_tokens\":263,\"default_vocab_size\":267,"
                       "\"default_num_special_tokens\":4,\"version\":\"v15\"},\"vocab\":[";
    for (int r = 0; r < 256; ++r) {
        json += std::string(r ? "," : "") + "{\"rank\":" + std::to_string(r) + ",\"token_bytes\":" +
                json_string(b64(std::string(1, (char) r))) + ",\"token_str\":null}";
    }
    for (int i = 0; i < 7; ++i) {
        const int r = 256 + i;
        json += ",{\"rank\":" + std::to_string(r) + ",\"token_bytes\":" + json_string(b64(extra[i])) +
                ",\"token_str\":" + json_string(extra[i]) + "}";
    }
    json += "],\"special_tokens\":[";
    for (int i = 0; i < 4; ++i) {
        json += std::string(i ? "," : "") + "{\"rank\":" + std::to_string(i) + ",\"token_str\":" +
                json_string(specials[i]) + ",\"is_control\":true}";
    }
    json += "]}";

    Tokenizer t;
    std::string err;
    t.set_pretokenize(kMistral);
    CHECK(t.load_tekken(json, err));
    CHECK(t.vocab_size() == 267);
    CHECK(t.n_special() == 4);
    CHECK(t.token_bytes(0) == "<unk>");
    CHECK(t.token_bytes(1) == "<s>");
    CHECK(t.token_bytes(2) == "</s>");
    CHECK(t.token_bytes(3) == "[INST]");
    for (int b = 0; b < 256; ++b)
        CHECK(t.token_bytes(4 + b) == std::string(1, (char) b));
    CHECK(t.token_bytes(4 + 256) == "ab");
    CHECK(t.token_bytes(4 + 262) == "aa");

    std::vector<int32_t> ids;
    // direct token fast path and mergeable ranks: ab/abc/bc/hello/aa are full-piece tokens
    CHECK(t.encode("ab", false, {}, ids, err) && (ids == std::vector<int32_t>{4 + 256}));
    CHECK(t.encode("abc", false, {}, ids, err) && (ids == std::vector<int32_t>{4 + 258}));
    CHECK(t.encode("bc", false, {}, ids, err) && (ids == std::vector<int32_t>{4 + 257}));
    CHECK(t.encode("hello", false, {}, ids, err) && (ids == std::vector<int32_t>{4 + 261}));
    CHECK(t.encode("aa", false, {}, ids, err) && (ids == std::vector<int32_t>{4 + 262}));
    // lowest rank pair first: ab (256) beats aa (262) in "aab"
    CHECK(t.encode("aab", false, {}, ids, err) && (ids == std::vector<int32_t>{4 + 'a', 4 + 256}));

    // special literals: ordinary text unless parse_special; ids are their ranks 0..3
    CHECK(t.encode("x<s>y", false, {}, ids, err) && std::find(ids.begin(), ids.end(), 1) == ids.end());
    CHECK(t.encode("x<s>y", true, {}, ids, err) && (ids == std::vector<int32_t>{4 + 'x', 1, 4 + 'y'}));
    CHECK(t.encode("x[INST]y", true, {}, ids, err) && (ids == std::vector<int32_t>{4 + 'x', 3, 4 + 'y'}));
    CHECK(t.encode("x[INST]y", true, {{1, 7}}, ids, err) &&
          std::find(ids.begin(), ids.end(), 3) == ids.end());
    CHECK(t.encode("<s>[INST]</s>", true, {}, ids, err) && (ids == std::vector<int32_t>{1, 3, 2}));
    CHECK(t.encode("x<s>y", true, {}, ids, err));
    std::string joined;
    for (int32_t id : ids) joined += t.token_bytes(id);
    CHECK(joined == "x<s>y");
    CHECK(t.encode("", true, {}, ids, err) && ids.empty());

    // byte round trip through a piece with every byte: bytes 0..255 one at a time via token_bytes
    std::string all;
    for (int b = 0; b < 256; ++b) all += t.token_bytes(4 + b);
    CHECK(all.size() == 256);
    for (int b = 0; b < 256; ++b) CHECK((uint8_t) all[(size_t) b] == b);

    // malformed tekken.json
    Tokenizer bad;
    std::string berr;
    CHECK(!bad.load_tekken("{\"config\":{},\"vocab\":[]}", berr));

    // the v15 pre-tokenizer: leftmost-first alternatives, greedy quantifiers and Unicode classes
    check_pieces("", {});
    check_pieces("Hello, world!", {"Hello", ",", " world", "!"});
    check_pieces("hello world", {"hello", " world"});
    check_pieces("  leading", {" ", " leading"});
    check_pieces("a  b", {"a", " ", " b"});
    check_pieces("it's", {"it", "'s"});
    check_pieces("1234567", {"1", "234", "567"});
    check_pieces("1234", {"1", "234"});
    check_pieces("123", {"123"});
    check_pieces("\xE1\xB5\x83" "A", {"\xE1\xB5\x83", "A"});                 // Lm + Lu: U* V+ backtracks
    check_pieces("A\xCC\x81" "B", {"A\xCC\x81", "B"});                       // Lu + M + Lu
    check_pieces("a\xC7\x85", {"a", "\xC7\x85"});                            // Ll + Lt: Lt is not in V
    check_pieces("\xC7\x85" "a", {"\xC7\x85" "a"});
    check_pieces(" \n/\n?x", {" \n", "/\n", "?x"});
    check_pieces("\n \n x", {"\n \n", " x"});
    check_pieces("\xF0\x9F\x98\x80\xF0\x9F\x98\x80", {"\xF0\x9F\x98\x80\xF0\x9F\x98\x80"});
    check_pieces("\xE4\xBD\xA0\xE5\xA5\xBD\xEF\xBC\x8C\xE4\xB8\x96\xE7\x95\x8C",
                 {"\xE4\xBD\xA0\xE5\xA5\xBD", "\xEF\xBC\x8C\xE4\xB8\x96\xE7\x95\x8C"});
}

int parity(const std::string& dir, const std::string& golden) {
    Tokenizer t;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    const std::string tekken_json = read_all(dir + "/tekken.json");
    if (!tekken_json.empty()) {
        t.set_pretokenize(kMistral);
        if (!t.load_tekken(tekken_json, err)) {
            std::fprintf(stderr, "load tekken.json: %s\n", err.c_str());
            return 1;
        }
    } else {
        const PreTok pre = read_all(dir + "/tokenizer.json").find("\"pre\": \"joyai-llm\"") != std::string::npos ? kJoyai : kQwen35;
        if (pre == nullptr) {
            std::fprintf(stderr, "the pre-tokenizer of this pack belongs to a model this build left out\n");
            return 1;
        }
        t.set_pretokenize(pre);
        if (!t.load(read_all(dir + "/vocab.json"), read_all(dir + "/merges.txt"), read_all(dir + "/token_type.json"), err)) {
            std::fprintf(stderr, "load: %s\n", err.c_str());
            return 1;
        }
    }
    std::fprintf(stderr, "load %.0f ms, %zu tokens\n",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), t.vocab_size());
    const std::string g = read_all(golden);
    size_t pos = 0, cases = 0, bad = 0;
    while (pos < g.size()) {
        const size_t nl = g.find('\n', pos);
        char name[512];
        int special = 0, nplain = 0;
        unsigned long nbytes = 0, nids = 0;
        if (std::sscanf(g.c_str() + pos, "CASE %511s %d %lu %lu %d", name, &special, &nbytes, &nids, &nplain) != 5) {
            std::fprintf(stderr, "golden: bad header at %zu\n", pos);
            return 1;
        }
        pos = nl + 1;
        const std::string text = g.substr(pos, nbytes);
        pos += nbytes + 1;
        const size_t sl = g.find('\n', pos);
        std::vector<Tokenizer::Span> plain;
        {
            std::string spans = g.substr(pos, sl - pos);
            size_t p = 0;
            while (p < spans.size()) {
                size_t a = 0, b = 0;
                int used = 0;
                if (std::sscanf(spans.c_str() + p, "%zu:%zu%n", &a, &b, &used) != 2) break;
                plain.push_back({a, b});
                p += (size_t) used;
                if (p < spans.size() && spans[p] == ',') ++p;
            }
        }
        pos = sl + 1;
        const size_t il = g.find('\n', pos);
        std::vector<int32_t> want;
        {
            const char* p = g.c_str() + pos;
            const char* end = g.c_str() + il;
            while (p < end) {
                char* e = nullptr;
                want.push_back((int32_t) std::strtol(p, &e, 10));
                p = e < end && *e == ',' ? e + 1 : e;
                if (e == p && p < end) break;
            }
        }
        pos = il + 1;
        std::vector<int32_t> got;
        ++cases;
        const bool ok = t.encode(text, special != 0, plain, got, err);
        std::string back;
        for (int32_t id : got) back += t.token_bytes(id);
        if (!ok || got != want || back != text) {
            ++bad;
            size_t d = 0;
            while (d < got.size() && d < want.size() && got[d] == want[d]) ++d;
            std::fprintf(stderr, "MISMATCH %s: got %zu ids, want %zu, first difference at %zu%s%s\n", name, got.size(),
                         want.size(), d, ok ? "" : ", error: ", ok ? "" : err.c_str());
            if (back != text) std::fprintf(stderr, "  round trip differs\n");
        }
    }
    std::fprintf(stderr, "%zu cases, %zu mismatches\n", cases, bad);
    return bad == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    synthetic();
    synthetic_tekken();
    literal_trie_tekken();
    literal_trie_single_first();
    literal_trie_load();
    pretok_offsets_and_reuse();
    if (failures) return 1;
    if (argc >= 3) return parity(argv[1], argv[2]);
    std::printf("tokenizer_test: synthetic and tekken checks passed\n");
    return 0;
}
