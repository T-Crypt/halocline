"""The reference tokenizers: the GPT-2 byte-level BPE read from a Qwen pack's `tokenizer/` directory, and the
Mistral Tekken v15 tokenizer (`TekkenTokenizer`) read from a checkpoint's `tekken.json` or pack section.

The GGUF metadata carries the whole GPT-2 tokenizer (gpt2 model, tokens, merges, token types, `qwen35` pre-tokenizer,
chat template), so no weights are needed. Any byte maps to a printable character, so there is no UNK token, and
`decode(encode(s)) == s` is the check that catches byte-offset, merge-order and pre-tokenizer mistakes. For Tekken the
mergeable ranks are over bytes, special token ids are their ranks 0..n_special-1 and regular ids are n_special + rank.
"""
from __future__ import annotations

import base64
import json
import pathlib
import sys
import unicodedata

import regex

# ------------------------------------------------------------------ byte <-> unicode (GPT-2 byte-level BPE)
def bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 byte encoder: bytes 33..126, 161..172, 174..255 map to themselves, the other 68 are shifted to
    256+n in order; a wrong order is invisible in the ids."""
    bs = (list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE_TO_UNICODE = bytes_to_unicode()
UNICODE_TO_BYTE = {v: k for k, v in BYTE_TO_UNICODE.items()}

# The `qwen35` pre-tokenizer, transcribed from llama.cpp's LLAMA_VOCAB_PRE_TYPE_QWEN35. Unlike the QWEN3 pattern it
# keeps `\p{M}` in the letter class and out of the punctuation class; without that a combining mark is swallowed into
# the next punctuation run. Round trips cannot see the difference; only an oracle comparison can.
QWEN35_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# The `joyai-llm` pre-tokenizer (llama.cpp LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM): the regexes apply in turn, each one
# splitting the pieces the previous left; text a regex does not match stays a piece for the next.
JOYAI_PATTERNS = [
    r"\p{N}{1,3}",
    "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"
    r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
]
PRE_PATTERNS = {"joyai-llm": JOYAI_PATTERNS}


class Tokenizer:
    def __init__(self, tokens: list[str], merges: list[str], token_types: list[int] | None = None,
                 pre: str = "qwen35", special_ids: dict[str, int] | None = None):
        self.tokens = tokens
        self.pre = pre
        self.token_types = token_types
        self.special_ids = special_ids or {}
        self.ids = {t: i for i, t in enumerate(tokens)}
        if len(self.ids) != len(tokens):
            raise ValueError("vocabulary has duplicate tokens: %d entries, %d unique"
                             % (len(tokens), len(self.ids)))
        # merges as (left, right) -> rank; a non-total order or an unknown token would silently change ids, so check
        self.ranks: dict[tuple[str, str], int] = {}
        for i, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) != 2:
                raise ValueError("merge %d is not a pair: %r" % (i, m))
            if parts[0] not in self.ids or parts[1] not in self.ids:
                raise ValueError("merge %d names a token outside the vocabulary: %r" % (i, m))
            self.ranks[(parts[0], parts[1])] = i
        self._res = [regex.compile(p) for p in PRE_PATTERNS.get(pre, [QWEN35_PATTERN])]

        # Literals matched directly instead of through BPE (GGUF token types):
        #   * type 4 (USER_DEFINED: `<think>`, `<tool_call>`, ...) always matches, with or without parse_special;
        #   * type 3 (CONTROL: `<|im_start|>`, `<|im_end|>`, ...) matches only when parse_special is set.
        # This mirrors llama.cpp; treating them alike changes chat prompts.
        self.special_tokens: dict[str, int] = {}
        if token_types:
            for i, ty in enumerate(token_types):
                if ty in (3, 4):
                    self.special_tokens[tokens[i]] = i
        always = [t for t, i in self.special_tokens.items() if token_types and token_types[i] == 4]
        # longest literal first so `<|im_end|>` cannot match a shorter prefix; regex.escape for metacharacters
        self._always_re = self._alt(always)
        self._special_re = self._alt(list(self.special_tokens))

    @staticmethod
    def _alt(literals: list[str]):
        if not literals:
            return None
        return regex.compile("|".join(regex.escape(s) for s in sorted(literals, key=len, reverse=True)))

    # -------------------------------------------------------------- constructors
    @classmethod
    def from_gguf(cls, path) -> "Tokenizer":
        return cls.from_metadata(_gguf_metadata(path))

    @classmethod
    def from_metadata(cls, md: dict) -> "Tokenizer":
        """From GGUF tokenizer metadata (`tokenizer.ggml.*`), as a GGUF file or a converter carries it."""
        need = ["tokenizer.ggml.tokens", "tokenizer.ggml.merges"]
        missing = [k for k in need if k not in md]
        if missing:
            raise ValueError("GGUF is missing %s; it does not carry a tokenizer" % ", ".join(missing))
        model = md.get("tokenizer.ggml.model")
        if model != "gpt2":
            raise ValueError("expected a byte-level BPE tokenizer (model 'gpt2'), got %r" % model)
        special = {k: int(md[k]) for k in md
                   if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
        return cls(list(md["tokenizer.ggml.tokens"]), list(md["tokenizer.ggml.merges"]),
                   list(md.get("tokenizer.ggml.token_type") or []) or None,
                   md.get("tokenizer.ggml.pre", "qwen35"), special)

    # -------------------------------------------------------------- the algorithm
    def _bpe(self, word: str) -> list[str]:
        """Merge `word` (already byte-mapped) by lowest rank first, not left to right; long words go to _bpe_heap."""
        if len(word) > self.HEAP_MIN:
            return self._bpe_heap(word)
        ranks_get = self.ranks.get      # read once: the scan below works on a local, not on `self` per symbol pair
        parts = list(word)
        while len(parts) > 1:
            best, best_rank = None, None
            for i in range(len(parts) - 1):
                r = ranks_get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        return parts

    HEAP_MIN = 64       # longer words use the heap

    def _bpe_heap(self, word: str) -> list[str]:
        """_bpe's result in O(n log n): a linked list of symbols and a heap of ranked pairs keyed (rank, position);
        stale pairs are skipped."""
        import heapq
        parts = list(word)
        n = len(parts)
        nxt = list(range(1, n)) + [-1]
        prv = list(range(-1, n - 1))
        ranks = self.ranks
        heap = []
        for i in range(n - 1):
            r = ranks.get((parts[i], parts[i + 1]))
            if r is not None:
                heap.append((r, i, parts[i], parts[i + 1]))
        heapq.heapify(heap)
        while heap:
            r, i, left, right = heapq.heappop(heap)
            j = nxt[i]
            if parts[i] != left or j < 0 or parts[j] != right:
                continue                                # stale: a symbol has merged since
            parts[i] = left + right
            parts[j] = None                             # j merged into i
            k = nxt[j]
            nxt[i] = k
            if k >= 0:
                prv[k] = i
                r2 = ranks.get((parts[i], parts[k]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, i, parts[i], parts[k]))
            p = prv[i]
            if p >= 0:
                r2 = ranks.get((parts[p], parts[i]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, p, parts[p], parts[i]))
        return [s for s in parts if s is not None]

    PIECE_CACHE_MAX = 200_000    # pre-tokenizer pieces remembered; bounds the memo's memory

    def _split(self, text: str) -> list[str]:
        if len(self._res) == 1:
            return self._res[0].findall(text)
        pieces = [text]
        for rx in self._res:
            nxt = []
            for p in pieces:
                pos = 0
                for m in rx.finditer(p):
                    if m.start() > pos:
                        nxt.append(p[pos:m.start()])
                    if m.end() > m.start():
                        nxt.append(m.group(0))
                    pos = m.end()
                if pos < len(p):
                    nxt.append(p[pos:])
            pieces = nxt
        return pieces

    def _encode_plain(self, text: str) -> list[int]:
        out: list[int] = []
        # A piece's ids depend on the piece alone, so repeated pieces (most of a resent conversation) are looked up
        # instead of merged again. Same ids as running _bpe each time. Idea from Strata f346dc6 (MIT).
        cache = self.__dict__.setdefault("_piece_ids", {})
        for piece in self._split(text):
            got = cache.get(piece)
            if got is None:
                mapped = "".join(BYTE_TO_UNICODE[b] for b in piece.encode("utf-8"))
                got = []
                for tok in self._bpe(mapped):
                    i = self.ids.get(tok)
                    if i is None:
                        raise KeyError("BPE produced a token outside the vocabulary: %r" % tok)
                    got.append(i)
                if len(cache) < self.PIECE_CACHE_MAX:
                    cache[piece] = got
            out.extend(got)
        return out

    def _encode_matching(self, text: str, pat, plain=()) -> list[int]:
        """Encode `text`, emitting literal `pat` matches as single tokens and BPE-ing the rest. The split is on raw
        text; matches inside `plain` spans are left to the text around them."""
        if pat is None:
            return self._encode_plain(text)
        out: list[int] = []
        pos = 0
        for m in pat.finditer(text):
            if plain and any(a <= m.start() < b for a, b in plain):
                continue
            if m.start() > pos:
                out.extend(self._encode_plain(text[pos:m.start()]))
            out.append(self.special_tokens[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(self._encode_plain(text[pos:]))
        return out

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        """Tokenize `text`. `parse_special` governs only type-3 CONTROL literals; type-4 USER_DEFINED ones always match.
        `plain`: (start, end) spans that stay ordinary text even where they spell a literal."""
        return self._encode_matching(text, self._special_re if parse_special else self._always_re, plain)

    def token_bytes(self, i: int) -> bytes:
        """The raw bytes of one token (a multi-byte character can be split across tokens)."""
        cache = self.__dict__.setdefault("_bytes_cache", {})
        b = cache.get(i)
        if b is None:
            if i < 0 or i >= len(self.tokens):
                raise IndexError("token id %d is outside the vocabulary (%d)" % (i, len(self.tokens)))
            raw = bytearray()
            for ch in self.tokens[i]:
                v = UNICODE_TO_BYTE.get(ch)
                if v is None:
                    if self.special_tokens.get(self.tokens[i]) == i:    # a special's text is the literal itself
                        raw = bytearray(self.tokens[i].encode("utf-8"))
                        break
                    raise KeyError("token %d contains a character outside the byte alphabet: %r" % (i, ch))
                raw.append(v)
            b = cache[i] = bytes(raw)
        return b

    def decode(self, ids: list[int], errors: str = "replace") -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors=errors)


# ------------------------------------------------------------------ Mistral Tekken v15 (mistral-common 2.0.0rc1)
# The `config.pattern` of a Mistral 5 Nano tekken.json v15. The text is split by this regex with tiktoken's Rust
# regex engine (fancy-regex over regex 1.13.1, Unicode 16.0.0). The transcription below implements the same
# leftmost-first alternatives and greedy quantifiers with Unicode 16 categories (Python 3.14's unicodedata matches
# Unicode 16.0.0), so it also matches on code points added after Unicode 16 where the `regex` package's newer tables
# would differ.
MISTRAL_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))"
    r"|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

_MISTRAL_WS = frozenset(
    [0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B),
     0x2028, 0x2029, 0x202F, 0x205F, 0x3000]
)
# category bits shared with the C++ flag table: N 0x02, L 0x04, M 0x10, whitespace 0x100, Ll 0x200, Lu 0x400, Lt 0x800
_MISTRAL_U_BIT = 0x1000  # Lu, Lt, Lm, Lo, M
_MISTRAL_V_BIT = 0x2000  # Ll, Lm, Lo, M
_MISTRAL_CAT = {
    "Lu": 0x04 | 0x400 | _MISTRAL_U_BIT, "Ll": 0x04 | 0x200 | _MISTRAL_V_BIT,
    "Lt": 0x04 | 0x800 | _MISTRAL_U_BIT, "Lm": 0x04 | _MISTRAL_U_BIT | _MISTRAL_V_BIT,
    "Lo": 0x04 | _MISTRAL_U_BIT | _MISTRAL_V_BIT,
    "Mn": 0x10 | _MISTRAL_U_BIT | _MISTRAL_V_BIT, "Mc": 0x10 | _MISTRAL_U_BIT | _MISTRAL_V_BIT,
    "Me": 0x10 | _MISTRAL_U_BIT | _MISTRAL_V_BIT,
    "Nd": 0x02, "Nl": 0x02, "No": 0x02,
}
_MISTRAL_FLAG_CACHE: dict[int, int] = {}


def _mistral_flags(cp: int) -> int:
    if cp < 128:
        return _ASCII_MISTRAL_FLAGS[cp]
    f = _MISTRAL_FLAG_CACHE.get(cp)
    if f is None:
        f = (0x100 if cp in _MISTRAL_WS else 0) | _MISTRAL_CAT.get(unicodedata.category(chr(cp)), 0)
        _MISTRAL_FLAG_CACHE[cp] = f
    return f


_ASCII_MISTRAL_FLAGS = tuple(
    (0x100 if cp in _MISTRAL_WS else 0) | _MISTRAL_CAT.get(unicodedata.category(chr(cp)), 0)
    for cp in range(128)
)


def mistral_split(text: str) -> list[str]:
    """Split `text` by the Tekken v15 regex, piece for piece as tiktoken's encode_ordinary sees it."""
    if not text:
        return []
    cps = [ord(ch) for ch in text]
    fl = [_mistral_flags(cp) for cp in cps]
    n = len(cps)
    out: list[str] = []

    def is_prefix(i: int) -> bool:
        return cps[i] != 13 and cps[i] != 10 and not (fl[i] & (0x04 | 0x02))

    def is_other(i: int) -> bool:
        return not (fl[i] & (0x100 | 0x04 | 0x02))

    def ustar_vplus(q: int) -> int | None:
        k = q
        while k < n and (fl[k] & _MISTRAL_U_BIT):
            k += 1
        if k < n and (fl[k] & _MISTRAL_V_BIT):
            e = k
            while e < n and (fl[e] & _MISTRAL_V_BIT):
                e += 1
            return e
        j = k
        while j > q:
            j -= 1
            if fl[j] & _MISTRAL_V_BIT:
                return j + 1
        return None

    def uplus_vstar(q: int) -> int | None:
        if q >= n or not (fl[q] & _MISTRAL_U_BIT):
            return None
        e = q
        while e < n and (fl[e] & _MISTRAL_U_BIT):
            e += 1
        while e < n and (fl[e] & _MISTRAL_V_BIT):
            e += 1
        return e

    pos = 0
    while pos < n:
        f = fl[pos]
        cp = cps[pos]
        end = None
        if is_prefix(pos):
            end = ustar_vplus(pos + 1)
            if end is not None:
                out.append(text[pos:end])
                pos = end
                continue
        end = ustar_vplus(pos)
        if end is not None:
            out.append(text[pos:end])
            pos = end
            continue
        if is_prefix(pos):
            end = uplus_vstar(pos + 1)
            if end is not None:
                out.append(text[pos:end])
                pos = end
                continue
        end = uplus_vstar(pos)
        if end is not None:
            out.append(text[pos:end])
            pos = end
            continue
        if f & 0x02:
            j = pos + 1
            while j < n and (fl[j] & 0x02):
                j += 1
            rem = j - pos
            take = 3 if rem % 3 == 0 else rem % 3
            out.append(text[pos:pos + take])
            pos += take
            continue
        q = pos + 1 if cp == 32 else pos
        if q < n and is_other(q):
            e = q + 1
            while e < n and is_other(e):
                e += 1
            while e < n and cps[e] in (13, 10, 47):
                e += 1
            out.append(text[pos:e])
            pos = e
            continue
        if f & 0x100:
            ws = pos
            last_rn = -1
            while ws < n and (fl[ws] & 0x100):
                if cps[ws] == 13 or cps[ws] == 10:
                    last_rn = ws
                ws += 1
            if last_rn >= 0:
                out.append(text[pos:last_rn + 1])
                pos = last_rn + 1
                continue
            if ws == n or ws - pos > 1:
                e = ws if ws == n else ws - 1
                out.append(text[pos:e])
                pos = e
                continue
            out.append(text[pos:ws])
            pos = ws
            continue
        out.append(text[pos])
        pos += 1
    return out


class TekkenTokenizer:
    """Mistral Tekken v15 reference tokenizer, matching mistral-common 2.0.0rc1's Tekkenizer (tiktoken).

    Loads a raw tekken.json (file, JSON text or dict) or a pack's tokenizer/tekken.json section. Special token ids
    are their ranks 0..n_special-1; regular token ids are n_special + rank. `encode(text, parse_special=False)` is
    tiktoken's encode_ordinary; with `parse_special=True` the special-token literals become their ids (the
    engine's parse_special for chat templates). `decode()` follows mistral-common's `special_token_policy`
    ("ignore" by default, "keep" prints the literals, "raise" rejects special ids).
    """
    PIECE_CACHE_MAX = 200_000
    HEAP_MIN = 64

    def __init__(self, source, *, pattern: str | None = None):
        if isinstance(source, dict):
            data = source
        elif isinstance(source, (bytes, bytearray)):
            data = json.loads(bytes(source).decode("utf-8"))
        elif isinstance(source, str):
            if source.lstrip().startswith("{"):
                data = json.loads(source)
            else:
                data = json.loads(pathlib.Path(source).read_text(encoding="utf-8"))
        elif isinstance(source, pathlib.Path):
            data = json.loads(source.read_text(encoding="utf-8"))
        else:
            raise TypeError("TekkenTokenizer needs a tekken.json path, JSON text, bytes or dict")

        config = data.get("config")
        if not isinstance(config, dict):
            raise ValueError("tekken.json: missing config")
        self.version = config.get("version")
        self.pattern = pattern if pattern is not None else config.get("pattern")
        if not isinstance(self.pattern, str) or not self.pattern:
            raise ValueError("tekken.json: missing config.pattern")
        self._regex = None if self.pattern == MISTRAL_PATTERN else regex.compile(self.pattern)

        vocab = data.get("vocab")
        if not isinstance(vocab, list) or not vocab:
            raise ValueError("tekken.json: missing or empty vocab")
        specials = data.get("special_tokens") or []
        n_special = config.get("default_num_special_tokens")
        if n_special is None:
            n_special = len(specials)
        n_special = int(n_special)
        if n_special < 0:
            raise ValueError("tekken.json: negative default_num_special_tokens")
        vocab_size = config.get("default_vocab_size")
        if vocab_size is None:
            vocab_size = n_special + len(vocab)
        vocab_size = int(vocab_size)
        if vocab_size < n_special or vocab_size - n_special > len(vocab):
            raise ValueError("tekken.json: default_vocab_size does not match vocab and special token counts")
        inner = vocab_size - n_special

        rank_tokens: list[bytes] = []
        for i in range(inner):
            entry = vocab[i]
            if not isinstance(entry, dict) or entry.get("rank") != i or not isinstance(entry.get("token_bytes"), str):
                raise ValueError("tekken.json: vocab entry %d is malformed" % i)
            try:
                rank_tokens.append(base64.b64decode(entry["token_bytes"], validate=True))
            except Exception as e:
                raise ValueError("tekken.json: vocab entry %d has bad token_bytes: %s" % (i, e)) from e
        for b in range(256):
            if b >= inner or rank_tokens[b] != bytes([b]):
                raise ValueError("tekken.json: byte tokens are not ranks 0..255")
        self._rank_tokens = rank_tokens
        self._rank_by_bytes = {b: r for r, b in enumerate(rank_tokens)}
        if len(self._rank_by_bytes) != inner:
            raise ValueError("tekken.json: duplicate token bytes")

        special_str: list[str | None] = [None] * n_special
        seen = [False] * n_special
        for entry in specials:
            if not isinstance(entry, dict):
                raise ValueError("tekken.json: malformed special token entry")
            rank = entry.get("rank")
            s = entry.get("token_str")
            if not isinstance(rank, int) or not (0 <= rank < n_special) or not isinstance(s, str) or seen[rank]:
                raise ValueError("tekken.json: bad special token entry %r" % (entry,))
            special_str[rank] = s
            seen[rank] = True
        for i in range(n_special):
            if not seen[i]:
                special_str[i] = "<SPECIAL_%d>" % i
        self._special_str: list[str] = special_str  # type: ignore[assignment]
        self._special_bytes = [s.encode("utf-8") for s in self._special_str]
        self.special_tokens = {s: i for i, s in enumerate(self._special_str)}
        if len(self.special_tokens) != n_special:
            raise ValueError("tekken.json: duplicate special token strings")

        self.n_special = n_special
        self.n_words = vocab_size
        self.vocab_size = vocab_size
        self._special_re = self._literal_re(self._special_str)
        self._piece_ids: dict[str, list[int]] = {}
        self._bytes_cache: dict[int, bytes] = {}

    @staticmethod
    def _literal_re(literals: list[str]):
        lits = [s for s in literals if s]
        if not lits:
            return None
        return regex.compile("|".join(regex.escape(s) for s in sorted(lits, key=len, reverse=True)))

    @classmethod
    def from_json(cls, data) -> "TekkenTokenizer":
        return cls(data)

    @classmethod
    def from_dict(cls, data) -> "TekkenTokenizer":
        return cls(data)

    @classmethod
    def from_file(cls, path) -> "TekkenTokenizer":
        p = pathlib.Path(path)
        if p.is_dir():
            for cand in (p / "tekken.json", p / "tokenizer" / "tekken.json"):
                if cand.is_file():
                    return cls(json.loads(cand.read_text(encoding="utf-8")))
            raise FileNotFoundError("%s has no tekken.json" % p)
        return cls(json.loads(p.read_text(encoding="utf-8")))

    @classmethod
    def from_pack(cls, files) -> "TekkenTokenizer":
        """From a pack's tokenizer sections ({"tekken.json": bytes} or {"tokenizer/tekken.json": bytes}) or a dir."""
        if isinstance(files, dict):
            for name in ("tekken.json", "tokenizer/tekken.json"):
                if name in files:
                    return cls(files[name])
            raise ValueError("the pack has no tokenizer/tekken.json section")
        return cls.from_file(files)

    @property
    def control_tokens(self) -> list[str]:
        return list(self.special_tokens)

    @property
    def special_ids(self) -> set[int]:
        return set(range(self.n_special))

    @property
    def num_special_tokens(self) -> int:
        return self.n_special

    def get_special_token(self, s: str) -> int:
        try:
            return self.special_tokens[s]
        except KeyError:
            raise ValueError("Unknown control token %r" % s) from None

    @property
    def bos_id(self) -> int:
        return self.get_special_token("<s>")

    @property
    def eos_id(self) -> int:
        return self.get_special_token("</s>")

    @property
    def pad_id(self) -> int:
        return self.get_special_token("<pad>")

    @property
    def unk_id(self) -> int:
        return self.get_special_token("<unk>")

    def is_special(self, token) -> bool:
        if isinstance(token, int):
            return 0 <= token < self.n_special
        if isinstance(token, str):
            return token in self.special_tokens
        raise TypeError("Expected int or str, got %s" % type(token).__name__)

    def _split(self, text: str) -> list[str]:
        if self._regex is None:
            return mistral_split(text)
        return self._regex.findall(text)

    def _bpe(self, piece: bytes) -> list[int]:
        ranks = self._rank_by_bytes
        r = ranks.get(piece)
        if r is not None:
            return [r + self.n_special]
        n = len(piece)
        if n == 1:
            raise KeyError("a byte has no token in the vocabulary")
        n_special = self.n_special
        if n <= self.HEAP_MIN:
            parts = [piece[i:i + 1] for i in range(n)]
            get = ranks.get
            while len(parts) > 1:
                best, best_rank = None, None
                for i in range(len(parts) - 1):
                    rr = get(parts[i] + parts[i + 1])
                    if rr is not None and (best_rank is None or rr < best_rank):
                        best, best_rank = i, rr
                if best is None:
                    break
                parts[best:best + 2] = [parts[best] + parts[best + 1]]
            return [ranks[p] + n_special for p in parts]

        import heapq
        parts = [piece[i:i + 1] for i in range(n)]
        nxt = list(range(1, n)) + [-1]
        prv = list(range(-1, n - 1))
        heap = []
        for i in range(n - 1):
            rr = ranks.get(parts[i] + parts[i + 1])
            if rr is not None:
                heap.append((rr, i, parts[i], parts[i + 1]))
        heapq.heapify(heap)
        while heap:
            _rr, i, left, right = heapq.heappop(heap)
            j = nxt[i]
            if parts[i] != left or j < 0 or parts[j] != right:
                continue
            parts[i] = left + right
            parts[j] = None                              # type: ignore[call-overload]
            k = nxt[j]
            nxt[i] = k
            if k >= 0:
                prv[k] = i
                r2 = ranks.get(parts[i] + parts[k])
                if r2 is not None:
                    heapq.heappush(heap, (r2, i, parts[i], parts[k]))
            p = prv[i]
            if p >= 0:
                r2 = ranks.get(parts[p] + parts[i])
                if r2 is not None:
                    heapq.heappush(heap, (r2, p, parts[p], parts[i]))
        return [ranks[p] + n_special for p in parts if p is not None]

    def _encode_plain(self, text: str) -> list[int]:
        out: list[int] = []
        cache = self._piece_ids
        for piece in self._split(text):
            if not piece:
                continue
            got = cache.get(piece)
            if got is None:
                got = self._bpe(piece.encode("utf-8"))
                if len(cache) < self.PIECE_CACHE_MAX:
                    cache[piece] = got
            out.extend(got)
        return out

    def _encode_matching(self, text: str, pat, plain=()) -> list[int]:
        if pat is None:
            return self._encode_plain(text)
        out: list[int] = []
        pos = 0
        for m in pat.finditer(text):
            if plain and any(a <= m.start() < b for a, b in plain):
                continue
            if m.start() > pos:
                out.extend(self._encode_plain(text[pos:m.start()]))
            out.append(self.special_tokens[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(self._encode_plain(text[pos:]))
        return out

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        """Tokenize `text`. `parse_special` turns the 1000 special-token literals into their ids; `plain`: (start,
        end) character spans that stay ordinary text even where they spell a special literal."""
        return self._encode_matching(text, self._special_re if parse_special else None, plain)

    def token_bytes(self, i: int) -> bytes:
        """The raw bytes of one token; a special token's bytes are its literal text."""
        if not isinstance(i, int) or i < 0 or i >= self.n_words:
            raise IndexError("token id %r is outside the vocabulary (%d)" % (i, self.n_words))
        b = self._bytes_cache.get(i)
        if b is None:
            b = self._special_bytes[i] if i < self.n_special else self._rank_tokens[i - self.n_special]
            self._bytes_cache[i] = b
        return b

    def id_to_piece(self, token_id: int) -> str:
        if token_id < 0 or token_id >= self.n_words:
            raise ValueError("Token ID must be in [0, %d), got %d" % (self.n_words, token_id))
        if token_id < self.n_special:
            return self._special_str[token_id]
        return self._rank_tokens[token_id - self.n_special].decode("utf-8", errors="replace")

    def id_to_byte_piece(self, token_id: int, special_token_policy: str = "ignore") -> bytes:
        policy = getattr(special_token_policy, "value", special_token_policy)
        if policy not in ("ignore", "keep", "raise"):
            raise ValueError("Invalid `special_token_policy` %r" % (special_token_policy,))
        if not 0 <= token_id < self.n_words:
            raise ValueError("Token ID must be in [0, %d), got %d" % (self.n_words, token_id))
        if token_id < self.n_special:
            if policy == "keep":
                return self._special_bytes[token_id]
            if policy == "raise":
                raise ValueError("%d is a special token" % token_id)
            return b""
        return self._rank_tokens[token_id - self.n_special]

    def decode(self, ids: list[int], special_token_policy: str = "ignore", errors: str = "replace") -> str:
        """Decode ids as mistral-common's Tekkenizer.decode: specials are ignored by default, kept with "keep"."""
        policy = getattr(special_token_policy, "value", special_token_policy)
        if policy not in ("ignore", "keep", "raise"):
            raise ValueError("Invalid `special_token_policy` %r" % (special_token_policy,))
        out: list[str] = []
        i, n = 0, len(ids)
        while i < n:
            t = int(ids[i])
            if t < 0:
                raise ValueError("Token ID must be in [0, %d), got %d" % (self.n_words, t))
            if t < self.n_special:
                j = i + 1
                while j < n and 0 <= int(ids[j]) < self.n_special:
                    j += 1
                if policy == "raise":
                    raise ValueError("Decoding `tokens` that contain special tokens is not allowed")
                if policy == "keep":
                    out.extend(self._special_str[int(x)] for x in ids[i:j])
                i = j
                continue
            if t >= self.n_words:
                raise ValueError("Token ID must be in [0, %d), got %d" % (self.n_words, t))
            j = i + 1
            while j < n:
                u = int(ids[j])
                if u < self.n_special or u >= self.n_words:
                    break
                j += 1
            raw = bytearray()
            for x in ids[i:j]:
                raw += self._rank_tokens[int(x) - self.n_special]
            out.append(bytes(raw).decode("utf-8", errors=errors))
            i = j
        return "".join(out)


# ------------------------------------------------------------------ the pack's tokenizer/ directory
def _gguf_metadata(path) -> dict:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from gguf_reader import GGUFFile
    return GGUFFile(pathlib.Path(path)).metadata


def extract(gguf_path, out_dir) -> dict:
    """Write the tokenizer into `<out_dir>/tokenizer/` so the engine never opens the weight shards for it."""
    return extract_metadata(_gguf_metadata(gguf_path), out_dir)


def extract_metadata(md: dict, out_dir) -> dict:
    """`extract` from GGUF tokenizer metadata held in a dict."""
    out = pathlib.Path(out_dir) / "tokenizer"
    out.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer.from_metadata(md)
    cfg = {
        "model": "gpt2",
        "pre": tk.pre,
        "vocab_size": len(tk.tokens),
        "n_merges": len(tk.ranks),
        "special_ids": tk.special_ids,
        "add_bos_token": False,
        # shipped rather than re-derived by readers, so a port cannot lose the `\p{M}` classes
    }
    if tk.pre in PRE_PATTERNS:
        cfg["pre_patterns"] = PRE_PATTERNS[tk.pre]
        cfg["pre_pattern_source"] = "llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM), applied in order"
    else:
        cfg["pre_pattern"] = QWEN35_PATTERN
        cfg["pre_pattern_source"] = "llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_QWEN35)"
    (out / "vocab.json").write_text(json.dumps(tk.ids, ensure_ascii=False), encoding="utf-8")
    (out / "merges.txt").write_text("\n".join("%s %s" % k for k, _ in
                                              sorted(tk.ranks.items(), key=lambda kv: kv[1])), encoding="utf-8",
                                    newline="\n")
    (out / "token_type.json").write_text(json.dumps(tk.token_types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8",
                                        newline="\n")
    # fine-tunes change the chat template, so the model's own is shipped
    tpl = md.get("tokenizer.chat_template")
    if tpl:
        (out / "chat_template.jinja").write_text(tpl, encoding="utf-8", newline="\n")
    return cfg


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="round-trip a corpus and report")
    args = ap.parse_args()
    cfg = extract(args.gguf, args.out)
    print("tokenizer/: vocab %d, merges %d, pre %s, specials %s"
          % (cfg["vocab_size"], cfg["n_merges"], cfg["pre"], cfg["special_ids"]))
    if args.check:
        tk = Tokenizer.from_gguf(args.gguf)
        corpus = ["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb",
                  "def f(x):\n\treturn x  # comment\n", "\u4f60\u597d\uff0c\u4e16\u754c", "\u0645\u0631\u062d\u0628\u0627",
                  "\U0001f600\U0001f680\U0001f1fa\U0001f1f8", "e\u0301\u0301 combining", "\x00\x01\x7f control",
                  "\u00a0non-breaking\u00a0space", "1234567890", "MixedCASE_and-dashes", "\r\n\r\n", "\u2028\u2029",
                  "x" * 5000]
        bad = 0
        for s in corpus:
            ids = tk.encode(s)
            back = tk.decode(ids)
            if back != s:
                print("  *** ROUND TRIP FAILED *** %r -> %d ids -> %r" % (s[:40], len(ids), back[:40]))
                bad += 1
        print("round trip: %d strings, %d failed" % (len(corpus), bad))
        return 0 if bad == 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
