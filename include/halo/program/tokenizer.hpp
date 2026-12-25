// include/halo/program/tokenizer.hpp - the byte-level BPE tokenizer the engine runs on request text.
//
// Two table layouts load from the pack's tokenizer files:
//   * GPT-2 BPE: tokenizer/vocab.json, tokenizer/merges.txt, tokenizer/token_type.json (Qwen and the other gpt2
//     packs). The pre-tokenizer is named in tokenizer/tokenizer.json ("qwen35" or "joyai-llm").
//   * Tekken v15: tokenizer/tekken.json, a raw copy of the checkpoint's tekken.json (vocab entries with base64
//     token_bytes and contiguous rank, special_tokens with rank and token_str, config.default_num_special_tokens).
//     Special token ids are their ranks 0..n_special-1; regular token ids are n_special + rank; the byte tokens are
//     ranks 0..255. load_tekken() reads that section; set pretokenize to pretok_mistral (the pack's tokenizer.json
//     records "model": "tekken" and "pre": "mistral"). See load_tekken() below.
//
// encode() splits the text at special-token literals, pre-tokenizes the plain spans, and merges each piece by lowest
// rank first. The ids equal tools/tokenizer.py's. Nothing here knows a GPU or an OS. One thread encodes at a time.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace halo::program::tokenizer {
/// The Tekken v15 pre-tokenizer (the Mistral 5 Nano pattern in tekken.json config.pattern): `ends` gets where each
/// piece of the text ends, in UTF-8 byte offsets.
void pretok_mistral(const char* text, size_t size, std::vector<size_t>& ends);
}  // namespace halo::program::tokenizer

namespace halo::program {

class Tokenizer {
public:
    /// A byte range of the text in which special-token literals stay ordinary text.
    struct Span {
        size_t begin = 0;
        size_t end = 0;
    };

    /// `vocab_json` is {"token text": id}, `merges_txt` one "left right" pair per line, best rank first, `types_json`
    /// one type per id (3 control, 4 user-defined). False with `err` on a malformed table.
    /// The rule that splits text into pieces: byte offsets of the pieces' ends. Set before encode().
    using PreTokenize = void (*)(const char* text, size_t size, std::vector<size_t>& ends);
    void set_pretokenize(PreTokenize fn) { pretokenize_ = fn; }

    bool load(std::string_view vocab_json, std::string_view merges_txt, std::string_view types_json, std::string& err);
    /// Loads a Mistral Tekken v15 tokenizer from the raw text of tokenizer/tekken.json. Regular tokens are the
    /// mergeable ranks over bytes (rank 0..255 are the single bytes; id = n_special + rank); special_tokens are the
    /// literals of ids 0..n_special-1 and match only when encode()'s parse_special is set. Sets the tables for
    /// pretok_mistral; call set_pretokenize(pretok_mistral) before encode(). False with `err` on malformed input.
    bool load_tekken(std::string_view tekken_json, std::string& err);
    bool loaded() const { return !raw_.empty(); }
    size_t vocab_size() const { return raw_.size(); }
    size_t n_special() const { return n_special_; }

    /// Tokenizes UTF-8 `text` into `out`. Type-4 literals always become their token, type-3 ones only with
    /// `parse_special`; a literal that starts inside a `plain` span is text. False with `err` if a piece cannot be built
    /// from the vocabulary.
    bool encode(std::string_view text, bool parse_special, const std::vector<Span>& plain, std::vector<int32_t>& out,
                std::string& err);

    /// The raw bytes one token stands for (empty for an id without a token).
    const std::string& token_bytes(int32_t id) const { return raw_[(size_t) id]; }

private:
    struct Merge {
        uint64_t key = ~0ull;
        uint32_t rank = 0;
        int32_t result = -1;
    };
    struct Literal {
        std::string text;
        int32_t id = -1;
        bool control = false;   // type 3: a literal only when parse_special is set
    };
    struct LiteralSet {
        struct Node {
            int32_t lit = -1;           // index in lits, or -1 when no literal ends here
            uint32_t edge_begin = 0;
            uint32_t edge_count = 0;
        };
        std::vector<Literal> lits;
        std::vector<Node> nodes;              // byte trie, root at 0
        std::vector<uint8_t> edge_byte;       // each node's children, sorted by byte
        std::vector<uint32_t> edge_child;
        bool first[256] = {};
        int distinct_first = 0;
        int single_first = -1;
    };
    struct MemoEntry {
        uint64_t hash = 0;
        uint32_t key_off = 0, key_len = 0, ids_off = 0, ids_len = 0;   // key_len 0: empty slot
    };
    struct DirectEntry {
        uint64_t hash = 0;
        uint32_t id = ~0u;      // ~0u: empty slot
    };

    void reset_tables();
    int32_t find_merge(int32_t left, int32_t right, uint32_t& rank) const;
    int32_t find_direct(const char* p, size_t n) const;
    bool merge_piece(const uint8_t* p, size_t n, std::vector<int32_t>& out, std::string& err);
    bool encode_plain(std::string_view text, std::vector<int32_t>& out, std::string& err);
    void memo_grow();
    static void build_literals(LiteralSet& set, const std::vector<Literal>& all);

    std::vector<std::string> raw_;          // token id -> bytes
    int32_t byte_id_[256];                  // byte -> its single-byte token, or -1
    std::vector<Merge> merges_;             // open addressing, power-of-two size
    uint64_t merge_mask_ = 0;
    std::vector<DirectEntry> direct_;       // token bytes -> id, Tekken fast path (empty in GPT-2 mode)
    uint64_t direct_mask_ = 0;
    size_t n_special_ = 0;                  // Tekken special tokens at ids 0..n_special_-1
    LiteralSet always_, all_;               // type 4 only, and types 3 and 4

    std::vector<MemoEntry> memo_;
    size_t memo_used_ = 0;
    std::string memo_keys_;
    std::vector<int32_t> memo_ids_;

    PreTokenize pretokenize_ = nullptr;
    // scratch for the pre-tokenizer and the merger, kept between calls
    std::vector<size_t> ends_;
    std::vector<int32_t> sym_;
    std::vector<uint32_t> rank_;
};

}  // namespace halo::program
