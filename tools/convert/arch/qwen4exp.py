"""Flash-Next (and any architecture without its own entry)."""
from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

from . import Arch, register

LICENSE_TEXT = (Path(__file__).resolve().parent.parent / "qwen-community-license-1.0.txt").read_text(encoding="utf-8")

# float form the engine reads each dense tensor in; other forms are converted and recorded in meta.conversions:
#   F32 -> BF16 when exactly BF16 (low 16 bits zero)              exact, by default
#   other F32, F16 or quantized -> BF16                           rounds (nearest-even): only with --compat-bf16
#   F32 -> F16 (ple_conv1d)                                       index kind 3, narrowed by the loader
#   F16 / BF16 -> F32                                             exact widening
# tensors not listed are written as stored (floats) or served from the `gguf` section (quantized)
FORM = {
    "ffn_gate.weight": "BF16", "ffn_up.weight": "BF16", "ffn_down.weight": "BF16",
    "ffn_gate_inp.weight": "BF16", "ffn_gate_inp_shexp.weight": "BF16",
    "hc_attn_down.weight": "BF16", "hc_attn_up.weight": "BF16", "hc_attn_inject.weight": "BF16",
    "hc_ffn_down.weight": "BF16", "hc_ffn_up.weight": "BF16", "hc_ffn_inject.weight": "BF16",
    "output_hc_down.weight": "BF16", "output_hc_up.weight": "BF16",
    "indexer.k_proj.weight": "BF16", "indexer.q_proj.weight": "BF16",
    "ssm_alpha.weight": "BF16", "ssm_beta.weight": "BF16",
    "ple_key.weight": "BF16", "ple_value.weight": "BF16", "ple_conv1d.weight": "F16",
    "attn_q_norm.weight": "F32", "attn_k_norm.weight": "F32", "hc_attn_norm.weight": "F32",
    "hc_ffn_norm.weight": "F32", "output_hc_norm.weight": "F32", "indexer.q_norm.weight": "F32",
    "indexer.k_norm.weight": "F32", "ple_norm_conv.weight": "F32", "ple_norm_key.weight": "F32",
    "ple_norm_query.weight": "F32", "ssm_a": "F32", "ssm_conv1d.weight": "F32", "ssm_dt.bias": "F32",
    "ssm_norm.weight": "F32",
}
# PLE key encodings the engine reads natively; other quantized keys need --compat-bf16
NATIVE_PLE_KEY = {"Q2_0", "Q8_0"}
# Dense SwiGLU FFN projections: kept as native GGUF blocks when quantized; converted to BF16 for float sources.
DENSE_FFN = frozenset({"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"})
NATIVE_FFN_CODE_BITS = {
    "Q2_0": 2, "Q4_0": 4, "Q5_0": 5, "Q8_0": 8,
    "Q3_K": 3, "Q4_K": 4, "Q5_K": 5, "Q6_K": 6, "IQ4_NL": 4, "IQ4_XS": 4,
}

# The candidate shapes of the dense Qwen4-27B (docs/qwen4-27b.md). No config is public, so the FFN width, the
# hyper-connection rank and the indexer each take every value the public code names. Sparse Flash-Next and A3B packs
# keep their existing metadata unchanged, and are not checked against this table.
DENSE_27B_GEOMETRY = {
    "qwen4exp.block_count": 64,
    "qwen4exp.embedding_length": 5120,
    "qwen4exp.feed_forward_length": (14336, 17408),
    "qwen4exp.attention.head_count": 24,
    "qwen4exp.attention.head_count_kv": 4,
    "qwen4exp.attention.key_length": 256,
    "qwen4exp.hyper_connection.low_rank": (320, 640),
    "qwen4exp.ssm.group_count": 16,
    "qwen4exp.ssm.time_step_rank": 48,
    "qwen4exp.ssm.inner_size": 6144,
    "qwen4exp.full_attention_interval": 4,
}
DENSE_27B_OPTIONAL = {
    "qwen4exp.attention.indexer.top_k": 2048,
    "qwen4exp.hyper_connection.count": 4,
    "qwen4exp.ssm.state_size": 128,
    "qwen4exp.ssm.conv_kernel": 4,
    "qwen4exp.ple.conv_kernel": 4,
    "qwen4exp.rope.dimension_count": 64,
}
DENSE_27B_INDEXERS = ((4, 128), (16, 256))   # (heads, key width): the pairs the indexer kernels are built for
DENSE_27B_PLE_WIDTH = 320
DENSE_27B_LAYERS = 64
PLE_NGRAM_SIZE = 3
PLE_HEADS_PER_NGRAM = 8
PLE_N_HEADS = (PLE_NGRAM_SIZE - 1) * PLE_HEADS_PER_NGRAM


class Qwen4Exp(Arch):
    name = "qwen4exp"
    form_table = FORM
    # the PLE table comes from the `gguf` section, never the dense pool
    not_in_dense = frozenset({"per_layer_token_embd.weight"})
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95, "general.sampling.top_k": 20}

    def native(self, name, type_name):
        if self._bare(name) in DENSE_FFN:
            return type_name in NATIVE_FFN_CODE_BITS
        return self.form_of(name) is None or (name == "blk.1.ple_key.weight" and type_name in NATIVE_PLE_KEY)

    def native_row(self, name, type_name):
        if self._bare(name) in DENSE_FFN:
            from gguf_reader import BLOCK_GEOMETRY
            group = BLOCK_GEOMETRY.get(type_name, (32, 0))[0]
            return str(NATIVE_FFN_CODE_BITS.get(type_name, 8)), "0", str(group)
        return super().native_row(name, type_name)

    def check(self, kv, own):
        from model_sections import ConvertError
        arch = kv.get("general.architecture")
        if arch != "qwen4exp":
            raise ConvertError(f"architecture is {arch!r}, this converter requires 'qwen4exp'")
        # transformers' output_gate_type falls back to hidden_act; GGUF carries llama.cpp's
        # qwen4exp.hidden_activation when it has one.  Store the resolved gate under its own key.
        gate = kv.get("qwen4exp.output_gate_type")
        gate_key = "qwen4exp.output_gate_type"
        if gate is None:
            gate_key = "qwen4exp.hidden_activation"
            gate = kv.get(gate_key)
        if gate is None:
            gate, gate_key = "sigmoid", "qwen4exp.output_gate_type"
        if not isinstance(gate, str) or gate not in ("sigmoid", "silu"):
            raise ConvertError(f"{gate_key} is {gate!r}, expected 'sigmoid' or 'silu'")
        kv["qwen4exp.output_gate_type"] = gate
        count = kv.get("qwen4exp.expert_count")
        dense = isinstance(count, int) and not isinstance(count, bool) and count == 0
        if dense:
            self._check_dense_27b(kv, ConvertError)
        elif any(key.startswith("qwen4exp.ple.") for key in kv):
            self._check_ple_constants(kv, ConvertError, "qwen4exp")

    @staticmethod
    def _check_dense_27b(kv, ConvertError):
        def expect(key, want):
            if key not in kv:
                raise ConvertError(f"missing {key}")
            value = kv[key]
            allowed = want if isinstance(want, tuple) else (want,)
            if isinstance(value, bool) or value not in allowed:
                raise ConvertError(f"{key} is {value!r}, the dense Qwen4-27B shape requires "
                                   f"{' or '.join(str(w) for w in allowed)}")

        layers = kv.get("qwen4exp.block_count")
        if isinstance(layers, bool) or not isinstance(layers, int) or layers <= 0:
            raise ConvertError(f"qwen4exp.block_count is {layers!r}, the dense Qwen4-27B shape requires a positive layer count")
        if layers > DENSE_27B_LAYERS:
            raise ConvertError(f"qwen4exp.block_count is {layers}, the dense Qwen4-27B shape has at most "
                               f"{DENSE_27B_LAYERS} layers")
        for key, want in DENSE_27B_GEOMETRY.items():
            if key == "qwen4exp.block_count":
                continue
            expect(key, want)
        for key, want in DENSE_27B_OPTIONAL.items():
            if key in kv:
                expect(key, want)
        used = kv.get("qwen4exp.expert_used_count")
        if used is not None and (isinstance(used, bool) or used != 0):
            raise ConvertError(f"qwen4exp.expert_used_count is {used!r}, the dense Qwen4-27B shape requires 0")

        heads_key, width_key = "qwen4exp.attention.indexer.head_count", "qwen4exp.attention.indexer.key_length"
        indexer = (kv.get(heads_key, 4), kv.get(width_key, 128))   # an absent key reads as the loader's 4 x 128
        if indexer not in DENSE_27B_INDEXERS:
            raise ConvertError(f"{heads_key} x {width_key} is {indexer[0]!r} x {indexer[1]!r}, the dense Qwen4-27B "
                               f"shape requires {' or '.join(f'{h} x {w}' for h, w in DENSE_27B_INDEXERS)}")

        # The n-gram table is optional; its keys come with it (convert.py checks them against the tensors).
        ple_width = "qwen4exp.embedding_length_per_layer_input"
        if ple_width in kv or any(key.startswith("qwen4exp.ple.") for key in kv):
            expect(ple_width, DENSE_27B_PLE_WIDTH)
            Qwen4Exp._check_ple_constants(kv, ConvertError, "dense Qwen4-27B shape")

        # unfuse() lowers block_count to the main layers when the source holds its drafter; the per-layer arrays keep
        # the drafter's entry, which is a QSA layer, as the loader reads them (src/models/qwen4exp/meta.hpp).
        nextn = kv.get("qwen4exp.nextn_predict_layers", 0)
        if isinstance(nextn, bool) or nextn not in (0, 1):
            raise ConvertError(f"qwen4exp.nextn_predict_layers is {nextn!r}, the dense Qwen4-27B shape requires 0 or 1")
        lengths = {layers, layers + nextn}
        is_qsa = [layer % 4 == 3 or layer >= layers for layer in range(layers + nextn)]

        ratios = kv.get("qwen4exp.attention.compress_ratios")
        want_ratios = [4 if qsa else 0 for qsa in is_qsa]
        if not isinstance(ratios, list) or len(ratios) not in lengths:
            got = len(ratios) if isinstance(ratios, list) else type(ratios).__name__
            raise ConvertError(f"qwen4exp.attention.compress_ratios has {got} entries, "
                               f"expected qwen4exp.block_count {layers}")
        for i, (value, want) in enumerate(zip(ratios, want_ratios)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value != want:
                raise ConvertError(f"qwen4exp.attention.compress_ratios[{i}] is {value!r}, expected {want}")
        rec = kv.get("qwen4exp.attention.recurrent_layers")
        want_rec = [not qsa for qsa in is_qsa]
        if not isinstance(rec, list) or len(rec) not in lengths:
            got = len(rec) if isinstance(rec, list) else type(rec).__name__
            raise ConvertError(f"qwen4exp.attention.recurrent_layers has {got} entries, "
                               f"expected qwen4exp.block_count {layers}")
        for i, (value, want) in enumerate(zip(rec, want_rec)):
            if value not in (0, 1, False, True) or bool(value) != want:
                raise ConvertError(f"qwen4exp.attention.recurrent_layers[{i}] is {value!r}, expected {want!r}")

    @staticmethod
    def _check_ple_constants(kv, ConvertError, shape):
        def expect(key, want):
            if key not in kv:
                raise ConvertError(f"missing {key}")
            value = kv[key]
            if isinstance(value, bool) or value != want:
                raise ConvertError(f"{key} is {value!r}, the {shape} requires {want}")

        def int_list(key, n):
            if key not in kv:
                raise ConvertError(f"missing {key}")
            values = kv[key]
            if not isinstance(values, list) or len(values) != n:
                got = len(values) if isinstance(values, list) else type(values).__name__
                raise ConvertError(f"{key} has {got} entries, the {shape} requires {n}")
            out = []
            for i, value in enumerate(values):
                if not isinstance(value, int) or isinstance(value, bool):
                    raise ConvertError(f"{key}[{i}] is {value!r}, expected an integer")
                out.append(value)
            return out

        expect("qwen4exp.ple.ngram_size", PLE_NGRAM_SIZE)
        expect("qwen4exp.ple.heads_per_ngram", PLE_HEADS_PER_NGRAM)
        mult = int_list("qwen4exp.ple.layer_multipliers", PLE_NGRAM_SIZE)
        if any(v < 0 for v in mult):
            raise ConvertError("qwen4exp.ple.layer_multipliers must be non-negative integers")
        vocab = int_list("qwen4exp.ple.head_vocab_sizes", PLE_N_HEADS)
        if any(v <= 0 for v in vocab):
            raise ConvertError("qwen4exp.ple.head_vocab_sizes must be positive integers")
        offsets = int_list("qwen4exp.ple.head_offsets", PLE_N_HEADS)
        at = 0
        for i, (size, want) in enumerate(zip(vocab, offsets)):
            if want != at:
                raise ConvertError(f"qwen4exp.ple.head_offsets[{i}] is {want}, expected {at} "
                                   f"(the running sum of qwen4exp.ple.head_vocab_sizes)")
            at += size

    def license(self, kv):
        """The model's license, with its full text and provenance from the GGUF's general.license* keys."""
        lic = {"name": "Qwen Community License 1.0", "text": LICENSE_TEXT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        for key in sorted(kv):
            if key.startswith("general.license"):
                lic[key] = kv[key]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        """The model's name from the source file: "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf" becomes
        "Qwen3.8-Flash-Next UD-IQ4_XS", so a row's quant label is the file's, not a guess."""
        name = Path(first_gguf).name
        tail = name.split("Next-")[-1] if "Next-" in name else ""
        for sep in ("-00001-of", ".gguf", ".halo", ".basalt"):
            tail = tail.split(sep)[0]
        if tail:
            return "Qwen3.8-Flash-Next " + tail
        return kv.get("general.name") or "Qwen3.8-Flash-Next"

    # The Qwen4 release GGUFs (llama.cpp's converter; unsloth's among them) fuse three tensor pairs that the pack
    # format stores apart: the GDN q, k, v and z projections as one attn_qkv_gate, the gated-residual down matrix and
    # its inject columns as one hc_*_down_inject, and beta and alpha as one ssm_beta_alpha (beta first). GGML blocks
    # run along ne0, so a range of columns of a quantized tensor is one byte range: the splits copy bytes and never
    # requantize. The release also counts its nextn/MTP layer as a layer and stores it last; the pack's drafter
    # comes from --mtp-source, so those layers leave the table and the stored block_count drops to the main layers.
    FUSED = {"attn_qkv_gate.weight", "hc_attn_down_inject.weight", "hc_ffn_down_inject.weight",
             "ssm_beta_alpha.weight"}

    @staticmethod
    def _bare(name: str) -> str:
        return re.sub(r"^blk\.\d+\.", "", name)

    @staticmethod
    def _col_bytes(t) -> int:
        from gguf_reader import BLOCK_GEOMETRY
        from model_sections import ConvertError
        geom = BLOCK_GEOMETRY.get(t.type_name)
        if geom is None or int(t.shape[0]) % geom[0]:
            raise ConvertError(f"{t.name}: {t.type_name} columns cannot be sliced byte for byte")
        return int(t.shape[0]) // geom[0] * geom[1]

    def _split(self, model, name: str, parts: list[tuple[str, int]]) -> None:
        """Replace `name` with (suffix, columns) parts, in order, over the same bytes."""
        from model_sections import ConvertError
        g, t, p = model.where.pop(name)
        ne0 = int(t.shape[0])
        cb = self._col_bytes(t)
        if sum(c for _, c in parts) != int(t.shape[1]):
            raise ConvertError(f"{name}: {t.shape} does not split into {parts}")
        at = 0
        for suffix, cols in parts:
            bare = self._bare(name)
            new = name[: len(name) - len(bare)] + suffix
            if new in model.where:
                raise ConvertError(f"{name}: {new} is already in the source")
            model.where[new] = (g, replace(t, name=new, shape=[ne0, cols], offset=t.offset + at * cb), p)
            at += cols

    def unfuse(self, model, mtp_source: bool, drop_nextn: bool = False) -> dict:
        from model_sections import ConvertError
        meta = model.files[0].metadata
        n_nextn = int(meta.get("qwen4exp.nextn_predict_layers") or 0)
        fused = [n for n in model.where if self._bare(n) in self.FUSED]
        if not fused and not n_nextn:
            return {}
        m = lambda k: int(meta["qwen4exp." + k])
        n_qkv, n_gate = 2 * m("ssm.group_count") * m("ssm.state_size") + m("ssm.inner_size"), m("ssm.inner_size")
        n_lr, n_hc, n_ab = m("hyper_connection.low_rank"), m("hyper_connection.count"), m("ssm.time_step_rank")
        for name in fused:
            bare = self._bare(name)
            if bare == "attn_qkv_gate.weight":
                self._split(model, name, [("attn_qkv.weight", n_qkv), ("attn_gate.weight", n_gate)])
            elif bare.endswith("_down_inject.weight"):
                self._split(model, name, [(bare.replace("_down_inject", "_down"), n_lr),
                                          (bare.replace("_down_inject", "_inject"), n_hc)])
            else:
                self._split(model, name, [("ssm_beta.weight", n_ab), ("ssm_alpha.weight", n_ab)])
        if not n_nextn:
            return {}
        n_main = m("block_count") - n_nextn
        drop = {n for n in list(model.where)
                if (d := re.match(r"blk\.(\d+)\.", n)) and int(d.group(1)) >= n_main}
        if not drop:
            raise ConvertError(f"nextn_predict_layers is {n_nextn}, but layers {n_main}.. are not in the source")
        if not mtp_source and not drop_nextn:
            raise ConvertError(f"the source stores its nextn layer's {len(drop)} tensors as layers {n_main}..; "
                               f"the pack's drafter needs --mtp-source (or --drop-nextn to build without one)")
        for n in drop:
            del model.where[n]
        return {"qwen4exp.block_count": n_main}


register(Qwen4Exp())
