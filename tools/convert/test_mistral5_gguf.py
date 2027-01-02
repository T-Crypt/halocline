"""Tests for tools/convert/mistral5_gguf.py.

    python3 -m unittest tools/convert/test_mistral5_gguf.py
"""
import base64
import copy
import hashlib
import io
import json
import struct
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import gguf_reader  # noqa: E402
import mistral5 as M5  # noqa: E402
import mistral5_gguf as M  # noqa: E402
import model_file  # noqa: E402
import tokenizer as tokmod  # noqa: E402


class Tensor:
    def __init__(self, name, shape, type_name="IQ3_XXS", type_id=18, offset=0):
        self.name = name
        self.shape = list(shape)
        self.type_name = type_name
        self.type_id = type_id
        self.offset = offset
        n = 1
        for d in self.shape:
            n *= d
        e, b = M.BLOCK_GEOMETRY[type_name]
        self.bytes = n // e * b

    def expected_bytes(self):
        return self.bytes

    @property
    def elements(self):
        n = 1
        for d in self.shape:
            n *= d
        return n


def _one_file_source(path, src):
    """The part of model_sections.SourceModel a Plan reads, for a file of tensor bytes without a GGUF header."""
    return types.SimpleNamespace(
        paths=[path], abs_range=lambda name: (path, src[name].offset, src[name].expected_bytes()))


_TYPE_IDS = {name: type_id for type_id, name in gguf_reader.GGML_TYPES.items()}


def _tensor(name, shape, type_name):
    return Tensor(name, shape, type_name, _TYPE_IDS[type_name])


def _blocks_metadata(pattern=M.PATTERN):
    blocks = M.pattern_blocks(pattern)
    return {
        "nemochonk.block_count": len(blocks),
        "nemochonk.attention.head_count_kv": [0 if b.mix == "M" else 1 for b in blocks],
        "nemochonk.feed_forward_length": [12288 if b.ffn_kind == "-" else 0 for b in blocks],
        "nemochonk.expert_feed_forward_length": [4096 if b.ffn_kind == "E" else 0 for b in blocks],
    }


def _full_metadata():
    md = _blocks_metadata()
    md.update({
        "general.architecture": "nemochonk", "general.name": "NemoChonk test",
        "general.type": "model", "general.license": "other",
        "general.license.name": "mistral-5-ecosystem-open-weight-license",
        "general.license.link": "LICENSE.md",
        "general.sampling.temp": 1.0, "general.sampling.top_p": 1.0,
        "general.sampling.min_p": 0.005, "general.sampling.top_k": 0,
        "nemochonk.embedding_length": 3072, "nemochonk.context_length": 1048576,
        "nemochonk.vocab_size": 262144, "nemochonk.expert_count": 512,
        "nemochonk.expert_used_count": 10, "nemochonk.expert_shared_count": 1,
        "nemochonk.moe_latent_size": 768, "nemochonk.hyper_connection.count": 3,
        "nemochonk.attention.head_count": 16, "nemochonk.attention.key_length": 256,
        "nemochonk.attention.value_length": 256,
        "nemochonk.attention.indexer.head_count": 4,
        "nemochonk.attention.indexer.key_length": 128,
        "nemochonk.attention.indexer.top_k": 2048,
        "nemochonk.attention.layer_norm_epsilon": 1e-6,
        "nemochonk.attention.layer_norm_rms_epsilon": 1e-5,
        "nemochonk.ssm.conv_kernel": 4, "nemochonk.ssm.group_count": 24,
        "nemochonk.ssm.inner_size": 1536, "nemochonk.ssm.state_size": 128,
        "nemochonk.ssm.time_step_rank": 24,
        "nemochonk.expert_weights_scale": 3.16,
        "nemochonk.router_bias_space": "score",
    })
    return md


def _b2u():
    return {v: k for k, v in tokmod.UNICODE_TO_BYTE.items()}


def _tokenizer_metadata(specials=("<unk>", "<s>", "</s>", "[THINK]"), extra_raw=(),
                        special_types=None, model="gpt2", pre="tekken-num3"):
    b2u = _b2u()
    tokens = list(specials) + [b2u[b] for b in range(256)]
    types = list(special_types if special_types is not None else [3] * len(specials)) + [1] * 256
    for raw in extra_raw:
        tokens.append("".join(b2u[b] for b in raw))
        types.append(1)
    return {
        "tokenizer.ggml.model": model,
        "tokenizer.ggml.pre": pre,
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": types,
    }


def _small_token_info(specials=("<unk>", "<s>", "</s>", "[THINK]"), extra_raw=(b"ab", b"abc", b"bc")):
    return M.tekken_info_from_metadata(_tokenizer_metadata(specials=specials, extra_raw=extra_raw))


def _expected_output_names(pattern=M.PATTERN):
    names = {"tok_embeddings.weight", "output.weight", "norm.weight",
             "wide_residual_readout.read_logit"}
    for b in M.pattern_blocks(pattern):
        a = b.attn_sublayer
        ap = f"layers.{a}."
        names |= {
            ap + "attention_norm.weight",
            ap + "attention_connection.reader.read_logit",
            ap + "attention_connection.writer.write_logit",
            ap + "attention_connection.writer.discount.retention_logit",
        }
        if b.mix == "M":
            names |= {ap + n for n in (
                "attention.wq.weight", "attention.wk.weight", "attention.wv.weight",
                "attention.wo_gate.weight", "attention.wo.weight", "attention.w_decay.weight",
                "attention.w_beta.weight", "attention.decay.A_log", "attention.decay.dt_bias",
                "attention.o_norm.weight", "attention.q_conv1d.weight",
                "attention.k_conv1d.weight", "attention.v_conv1d.weight",
            )}
        elif b.mix == "*":
            names |= {ap + n for n in (
                "attention.wq.weight", "attention.wk.weight", "attention.wv.weight",
                "attention.wo.weight", "attention.indexer.q_input_norm.weight",
                "attention.indexer.q_input_norm.bias", "attention.indexer.wq_b.weight",
                "attention.indexer.wk.weight", "attention.indexer.weights_proj.weight",
                "attention.indexer.k_norm.weight", "attention.indexer.k_norm.bias",
            )}
        else:
            raise AssertionError(f"unexpected mixer {b.mix!r}")
        if b.ffn_kind == "-":
            fp = f"layers.{b.ffn_sublayer}."
            names |= {fp + n for n in (
                "ffn.ffn.w1.weight", "ffn.ffn.w2.weight", "ffn_norm.weight",
                "ffn_connection.reader.read_logit", "ffn_connection.writer.write_logit",
                "ffn_connection.writer.discount.retention_logit",
            )}
        elif b.ffn_kind == "E":
            fp = f"layers.{a}."
            names |= {fp + n for n in (
                "shared_experts.w1.weight", "shared_experts.w2.weight",
                "routed_expert_down_proj.weight", "routed_expert_up_proj.weight",
                "gate.weight", "router_biases", "shortcut_moe_pre_norm.weight",
                "routed_expert_norm.weight", "ffn_norm.weight",
                "ffn_connection.reader.read_logit", "ffn_connection.writer.write_logit",
                "ffn_connection.writer.discount.retention_logit",
                "shortcut_moe_reader.read_logit",
            )}
    return names


def _source_tensors():
    src = {}

    def add(name, shape, type_name="F32"):
        assert name not in src, name
        src[name] = _tensor(name, shape, type_name)

    add("token_embd.weight", [3072, 262144], "BF16")
    add("output.weight", [3072, 262144], "IQ4_XS")
    add("output_norm.weight", [3072])
    add("hc_head_read.weight", [3])
    expert_types = ["IQ3_XXS", "IQ2_XS", "IQ3_S", "IQ2_S", "IQ4_XS", "IQ2_XXS"]
    moe_ord = 0
    for b in M.pattern_blocks():
        p = f"blk.{b.index}."
        add(p + "attn_norm.weight", [3072])
        add(p + "hc_attn_mix.weight", [3, 3])
        add(p + "hc_attn_read.weight", [3])
        add(p + "hc_attn_write.weight", [3])
        if b.mix == "M":
            add(p + "attn_q.weight", [3072, 3072], "IQ3_XXS")
            add(p + "attn_k.weight", [3072, 9216], "IQ3_S")
            add(p + "attn_v.weight", [3072, 4608], "IQ4_XS")
            add(p + "attn_gate.weight", [3072, 1536], "Q4_K")
            add(p + "attn_output.weight", [1536, 3072], "Q5_K")
            add(p + "ssm_alpha.weight", [3072, 24], "BF16")
            add(p + "ssm_beta.weight", [3072, 72], "BF16")
            add(p + "ssm_a.weight", [24])
            add(p + "ssm_dt.bias", [24])
            add(p + "ssm_norm.weight", [1536])
            add(p + "ssm_conv1d.weight", [4, 16896])
        else:
            add(p + "attn_q.weight", [3072, 4096], "Q8_0")
            add(p + "attn_k.weight", [3072, 256], "IQ3_XXS")
            add(p + "attn_v.weight", [3072, 256], "IQ3_XXS")
            add(p + "attn_output.weight", [4096, 3072], "Q8_0")
            add(p + "indexer.attn_q_b.weight", [3072, 512], "IQ3_XXS")
            add(p + "indexer.attn_k.weight", [3072, 128], "IQ3_XXS")
            for suffix, shape in (("q_norm.weight", [3072]), ("q_norm.bias", [3072]),
                                  ("k_norm.weight", [128]), ("k_norm.bias", [128]),
                                  ("proj.weight", [3072, 4])):
                add(p + "indexer." + suffix, shape)
        if b.ffn_kind == "-":
            add(p + "ffn_up.weight", [3072, 12288], "IQ3_XXS")
            add(p + "ffn_down.weight", [12288, 3072], "IQ3_S")
            add(p + "ffn_norm.weight", [3072])
            add(p + "hc_ffn_mix.weight", [3, 3])
            add(p + "hc_ffn_read.weight", [3])
            add(p + "hc_ffn_write.weight", [3])
        elif b.ffn_kind == "E":
            add(p + "ffn_up_shexp.weight", [3072, 4096], "IQ3_XXS")
            add(p + "ffn_down_shexp.weight", [4096, 3072], "IQ3_S")
            add(p + "ffn_latent_down.weight", [3072, 768], "IQ3_XXS")
            add(p + "ffn_latent_up.weight", [768, 3072], "IQ3_XXS")
            add(p + "ffn_gate_inp.weight", [3072, 512])
            add(p + "exp_probs_b.bias", [512])
            add(p + "ffn_pre_exp_norm.weight", [3072])
            add(p + "ffn_routed_norm.weight", [768])
            add(p + "ffn_norm.weight", [3072])
            add(p + "hc_ffn_mix.weight", [3, 3])
            add(p + "hc_ffn_read.weight", [3])
            add(p + "hc_ffn_write.weight", [3])
            add(p + "hc_moe_read.weight", [3])
            add(p + "ffn_up_exps.weight", [768, 4096, 512],
                expert_types[moe_ord % len(expert_types)])
            add(p + "ffn_down_exps.weight", [4096, 768, 512],
                expert_types[(moe_ord + 1) % len(expert_types)])
            moe_ord += 1
    return src


def _mtp_metadata():
    md = _full_metadata()
    md["nemochonk.block_count"] = M.MTP_BLOCKS
    md["nemochonk.nextn_predict_layers"] = 1
    md["general.name"] = "NemoChonk test MTP"
    for key, last in (("nemochonk.attention.head_count_kv", 1),
                      ("nemochonk.feed_forward_length", 0),
                      ("nemochonk.expert_feed_forward_length", 4096)):
        md[key] = list(md[key]) + [last]
    return md


def _mtp_tensors():
    return {
        "blk.40.ffn_up_exps.weight": _tensor("blk.40.ffn_up_exps.weight", [768, 4096, 512], "MXFP4"),
        "blk.40.ffn_down_exps.weight": _tensor("blk.40.ffn_down_exps.weight", [4096, 768, 512], "MXFP4"),
        "blk.40.indexer.attn_q_b.weight": _tensor("blk.40.indexer.attn_q_b.weight", [3072, 512], "Q8_0"),
        "blk.40.attn_k.weight": _tensor("blk.40.attn_k.weight", [3072, 256], "Q8_0"),
        "blk.40.attn_output.weight": _tensor("blk.40.attn_output.weight", [4096, 3072], "Q8_0"),
        "blk.40.attn_q.weight": _tensor("blk.40.attn_q.weight", [3072, 4096], "Q8_0"),
        "blk.40.attn_v.weight": _tensor("blk.40.attn_v.weight", [3072, 256], "Q8_0"),
        "blk.40.exp_probs_b.bias": _tensor("blk.40.exp_probs_b.bias", [512], "F32"),
        "blk.40.ffn_up_shexp.weight": _tensor("blk.40.ffn_up_shexp.weight", [3072, 4096], "Q8_0"),
        "blk.40.ffn_down_shexp.weight": _tensor("blk.40.ffn_down_shexp.weight", [4096, 3072], "Q8_0"),
        "blk.40.nextn.eh_proj.weight": _tensor("blk.40.nextn.eh_proj.weight", [6144, 3072], "Q8_0"),
        "blk.40.indexer.k_norm.bias": _tensor("blk.40.indexer.k_norm.bias", [128], "F32"),
        "blk.40.indexer.k_norm.weight": _tensor("blk.40.indexer.k_norm.weight", [128], "F32"),
        "blk.40.indexer.q_norm.bias": _tensor("blk.40.indexer.q_norm.bias", [3072], "F32"),
        "blk.40.indexer.q_norm.weight": _tensor("blk.40.indexer.q_norm.weight", [3072], "F32"),
        "blk.40.indexer.proj.weight": _tensor("blk.40.indexer.proj.weight", [3072, 4], "F32"),
        "blk.40.indexer.attn_k.weight": _tensor("blk.40.indexer.attn_k.weight", [3072, 128], "Q8_0"),
        "blk.40.attn_norm.weight": _tensor("blk.40.attn_norm.weight", [3072], "F32"),
        "token_embd.weight": _tensor("token_embd.weight", [3072, 262144], "Q8_0"),
        "blk.40.ffn_norm.weight": _tensor("blk.40.ffn_norm.weight", [3072], "F32"),
        "blk.40.ffn_gate_inp.weight": _tensor("blk.40.ffn_gate_inp.weight", [3072, 512], "F32"),
        "blk.40.ffn_latent_down.weight": _tensor("blk.40.ffn_latent_down.weight", [3072, 768], "Q8_0"),
        "blk.40.ffn_routed_norm.weight": _tensor("blk.40.ffn_routed_norm.weight", [768], "F32"),
        "blk.40.ffn_latent_up.weight": _tensor("blk.40.ffn_latent_up.weight", [768, 3072], "Q8_0"),
        "blk.40.ffn_pre_exp_norm.weight": _tensor("blk.40.ffn_pre_exp_norm.weight", [3072], "F32"),
        "blk.40.nextn.shared_head_norm.weight": _tensor("blk.40.nextn.shared_head_norm.weight", [3072], "F32"),
        "blk.40.nextn.enorm.weight": _tensor("blk.40.nextn.enorm.weight", [3072], "F32"),
        "blk.40.nextn.hnorm.weight": _tensor("blk.40.nextn.hnorm.weight", [3072], "F32"),
        "output.weight": _tensor("output.weight", [3072, 262144], "Q8_0"),
    }


def _mmproj_tensors():
    out = [Tensor("v.token_embd.img_break", [3072], "F32", 0)]
    for src, (_, shape) in M.MMPROJ_BASE.items():
        out.append(Tensor(src, shape, "F32" if src in {
            "mm.patch_merger.weight", "mm.input_norm.weight", "v.pre_ln.weight", "v.patch_embd.weight",
        } else "BF16", 0))
    for layer in range(30):
        for part, (_, shape) in M.MMPROJ_LAYERS.items():
            out.append(Tensor(f"v.blk.{layer}.{part}.weight", shape, "BF16", 30))
    return out


def _mmproj_metadata():
    return {
        "general.architecture": "clip", "clip.projector_type": "pixtral",
        "clip.vision.image_size": 1540, "clip.vision.patch_size": 14,
        "clip.vision.embedding_length": 2048, "clip.vision.feed_forward_length": 6144,
        "clip.vision.block_count": 30, "clip.vision.attention.head_count": 16,
        "clip.vision.spatial_merge_size": 2, "clip.vision.projection_dim": 3072,
        "clip.vision.attention.layer_norm_epsilon": 1e-5,
        "clip.projector.gelu_tanh_approximate": True,
        "clip.vision.image_mean": [0.48145466, 0.4578275, 0.40821073],
        "clip.vision.image_std": [0.26862954, 0.26130258, 0.27577711],
    }


class _PatternGeometry:
    pattern = M.PATTERN
    kinds = {"M": "gdp", "*": "sparse_mqa"}


class PatternTests(unittest.TestCase):
    def test_blocks_match_template_geometry(self):
        blocks = M.pattern_blocks()
        self.assertEqual(len(blocks), 40)
        self.assertEqual(sum(b.mix == "M" for b in blocks), 32)
        self.assertEqual(sum(b.mix == "*" for b in blocks), 8)
        self.assertEqual(sum(b.ffn_kind == "E" for b in blocks), 28)
        self.assertEqual(sum(b.ffn_kind == "-" for b in blocks), 4)
        self.assertIsNone(blocks[2].ffn_kind)
        self.assertEqual(blocks[3].attn_sublayer, 5)
        self.assertEqual(blocks[3].ffn_kind, "E")
        self.assertEqual(blocks[38].ffn_sublayer, 69)

    def test_head_house_order_is_bijective(self):
        order = M._head_house_block_order(72)
        self.assertEqual(sorted(order), list(range(72)))
        self.assertEqual(order[:6], [0, 24, 48, 1, 25, 49])
        self.assertEqual(M.head_house_order(1), 24)
        self.assertEqual(M.head_house_order(3), 1)


class TransformTests(unittest.TestCase):
    def test_neutral_values_map_to_zero_logits(self):
        self.assertEqual(M._hyper_read(np.array([0.5])).tolist(), [0.0])
        self.assertEqual(M._hyper_write(np.array([1.0])).tolist(), [0.0])
        np.testing.assert_allclose(M._hyper_retention(np.array([0.95])), [0.0], atol=1e-12)
        self.assertEqual(M._ssm_a_to_log(np.array([-1.0])).tolist(), [0.0])

    def test_half_retention_rounds_to_source_bf16(self):
        start, end = np.array([0.9, 1.0], dtype='<f2').view('<u2')
        values = np.arange(start, end + 1, dtype='<u2').view('<f2')
        try:
            logits = M._hyper_retention(values)
        except M.ConvertError as error:
            self.fail(f'rounded endpoint rejected: {error}')
        self.assertTrue(np.isfinite(logits).all())
        stored = (np.frombuffer(M._bf16_bytes(logits), '<u2').astype(np.uint32) << 16).view(np.float32)
        self.assertEqual(M._bf16_bytes(1 - 0.1 / (1 + np.exp(stored))),
                         M._bf16_bytes(values.astype(np.float32)))
        for v in (0.899, 1.01, np.nan):
            with self.assertRaises(M.ConvertError):
                M._hyper_retention(np.array([v], dtype='<f2'))

    def test_saturated_hyperconnection_factors(self):
        self.assertEqual(M._hyper_read(np.array([1.0])).tolist(), [16.75])
        self.assertEqual(M._hyper_write(np.array([2.0])).tolist(), [16.75])

    def test_ssm_a_inverse_round_trip(self):
        a_log = np.array([2.359375, -2.015625], dtype=np.float32)
        ssm_a = (-np.exp(a_log.astype(np.float64))).astype(np.float32)
        np.testing.assert_allclose(M._ssm_a_to_log(ssm_a), a_log, rtol=0, atol=2e-6)

    def test_head_house_conv_order(self):
        n = 4 * 16896
        values = np.arange(n, dtype=np.float32)
        out_q = np.frombuffer(M._conv_bf16(values, "conv_q"), dtype="<u2")
        q_expected = M._bf16_bytes(values[:4 * 3072])
        self.assertEqual(out_q.tobytes(), q_expected)
        k = np.frombuffer(M._conv_bf16(values, "conv_k_perm"), dtype="<u2")
        src = values[4 * 3072:4 * (3072 + 9216)].reshape(72, 128 * 4)
        order = M._head_house_block_order(72)
        want = np.frombuffer(M._bf16_bytes(np.concatenate([src[i] for i in order])), dtype="<u2")
        np.testing.assert_array_equal(k, want)
        v = np.frombuffer(M._conv_bf16(values, "conv_v_perm"), dtype="<u2")
        src = values[4 * (3072 + 9216):].reshape(72, 64 * 4)
        want = np.frombuffer(M._bf16_bytes(np.concatenate([src[i] for i in order])), dtype="<u2")
        np.testing.assert_array_equal(v, want)

    def test_permuted_quantized_rows_keep_source_bytes(self):
        plan = object.__new__(M.Plan)
        plan.by_name = {}
        plan.tensors = []
        plan.consumed = set()
        t = Tensor("blk.0.attn_k.weight", [3072, 9216], "IQ3_S", 21)
        plan._add("layers.0.attention.wk.weight", t, "raw_rows_d128")
        spec = plan.by_name["layers.0.attention.wk.weight"]
        self.assertEqual(spec.type_name, "IQ3_S")
        self.assertEqual(spec.type_id, 21)
        self.assertEqual(spec.nbytes, t.expected_bytes())
        self.assertEqual(spec.nbytes, 9216 * 12 * 110)

    def test_wrong_permutation_rejected(self):
        with self.assertRaises(M.ConvertError):
            M._head_house_block_order(71)


class VisionPlanTests(unittest.TestCase):
    def _plan(self, metadata=None, tensors=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "mmproj.gguf"
        path.write_bytes(b"\0" * 8)
        gg = types.SimpleNamespace(path=path, metadata=metadata if metadata is not None else _mmproj_metadata(),
                                   tensors=tensors if tensors is not None else _mmproj_tensors(), data_start=0)
        with mock.patch.object(M, "GGUFFile", return_value=gg), \
                mock.patch.object(M, "_validate_tensor_ranges"):
            return M.VisionPlan(path)

    def test_absent_gelu_flag_is_the_tanh_projector(self):
        metadata = _mmproj_metadata()
        del metadata["clip.projector.gelu_tanh_approximate"]
        self.assertIs(self._plan(metadata).hparams["gelu_tanh_approximate"], True)

    def test_hf_layout_maps_to_pixtral_pack(self):
        vision = self._plan()
        self.assertEqual(len(vision.tensors), 276)
        self.assertEqual({e["name"] for e in vision.tensors}, set(M._mmproj_expected()))
        self.assertEqual(vision.hparams["gelu_tanh_approximate"], True)
        self.assertEqual(vision.metadata["clip.projector_type"], "pixtral")
        kv, tensors, data_off = M5.parse_vision_gguf_head(vision.head)
        self.assertEqual(kv["clip.vision.block_count"], 30)
        self.assertEqual(data_off, vision.data_offset)
        self.assertEqual(len(tensors), 276)
        self.assertTrue(all(t["type_id"] == 30 for t in tensors))
        by_source = {e["source"]: e for e in vision.tensors}
        self.assertEqual(by_source["mm.patch_merger.weight"]["name"], "patch_merger.merging_layer.weight")
        self.assertEqual(by_source["v.blk.29.ffn_up.weight"]["name"],
                         "vision_encoder.transformer.layers.29.feed_forward.w3.weight")
        self.assertNotIn("v.token_embd.img_break", by_source)

    def test_rejects_bad_mmproj(self):
        cases = []
        missing = _mmproj_tensors()
        missing = [t for t in missing if t.name != "v.blk.0.ln1.weight"]
        cases.append(("missing tensor", _mmproj_metadata(), missing, "missing tensor"))
        extra = _mmproj_tensors() + [Tensor("v.blk.30.attn_q.weight", [2048, 2048], "BF16", 30)]
        cases.append(("unknown tensor", _mmproj_metadata(), extra, "not part"))
        q8 = _mmproj_tensors()
        for t in q8:
            if t.name == "v.blk.0.attn_q.weight":
                t.type_name, t.type_id = "Q8_0", 8
        cases.append(("quantized tensor", _mmproj_metadata(), q8, "BF16 projector"))
        wrong_shape = _mmproj_tensors()
        for t in wrong_shape:
            if t.name == "v.blk.0.ln1.weight":
                t.shape = [2047]
                t.bytes = 2047 * 2
        cases.append(("wrong shape", _mmproj_metadata(), wrong_shape, "shape"))
        bad_meta = _mmproj_metadata()
        bad_meta["clip.vision.image_size"] = 1536
        cases.append(("wrong image size", bad_meta, _mmproj_tensors(), "image_size"))
        bad_meta = _mmproj_metadata()
        bad_meta["general.architecture"] = "llama"
        cases.append(("wrong architecture", bad_meta, _mmproj_tensors(), "Pixtral clip projector"))
        bad_meta = _mmproj_metadata()
        bad_meta["clip.projector.gelu_tanh_approximate"] = False
        cases.append(("false gelu flag", bad_meta, _mmproj_tensors(), "gelu_tanh_approximate"))
        for label, metadata, tensors, needle in cases:
            with self.subTest(label):
                with self.assertRaises(M.ConvertError) as cm:
                    self._plan(metadata, tensors)
                self.assertIn(needle, str(cm.exception))

    def test_chunks_convert_f32_and_preserve_bf16(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "mmproj.gguf"
        path.write_bytes(struct.pack("<f", 1.0) + struct.pack("<H", 0x3f80))
        vision = object.__new__(M.VisionPlan)
        vision.path, vision.gg = path, types.SimpleNamespace(data_start=0)
        vision.head, vision.data_offset = b"HEAD", 8
        vision.tensors = [
            {"name": "f", "source": "f", "shape": [1], "source_type": "F32", "source_offset": 0,
             "source_bytes": 4, "bytes": 2, "offset": 0},
            {"name": "b", "source": "b", "shape": [1], "source_type": "BF16", "source_offset": 4,
             "source_bytes": 2, "bytes": 2, "offset": 32},
        ]
        vision.src_lookup = {"f": types.SimpleNamespace(offset=0), "b": types.SimpleNamespace(offset=4)}
        vision.bytes = 42
        self.assertEqual(b"".join(vision.chunks()),
                         b"HEAD" + b"\0" * 4 + struct.pack("<H", 0x3f80) +
                         b"\0" * 30 + struct.pack("<H", 0x3f80))


class MetadataTests(unittest.TestCase):
    @staticmethod
    def blocks_md(pattern=M.PATTERN):
        return _blocks_metadata(pattern)

    def test_blocks_from_metadata(self):
        blocks, pattern = M.blocks_from_metadata(self.blocks_md())
        self.assertEqual(pattern, M.PATTERN)
        self.assertEqual(blocks, M.pattern_blocks())
        self.assertEqual(len(blocks), 40)
        self.assertEqual(sum(b.mix == "M" for b in blocks), 32)
        self.assertEqual(sum(b.mix == "*" for b in blocks), 8)
        self.assertEqual(sum(b.ffn_kind == "E" for b in blocks), 28)
        self.assertEqual(sum(b.ffn_kind == "-" for b in blocks), 4)
        self.assertIsNone(blocks[2].ffn_kind)
        self.assertEqual(blocks[3].attn_sublayer, 5)
        self.assertEqual(blocks[3].ffn_kind, "E")
        self.assertEqual(blocks[38].ffn_sublayer, 69)

    def test_blocks_reject_bad_layout(self):
        md = self.blocks_md()
        md["nemochonk.feed_forward_length"][0] = 1
        with self.assertRaises(M.ConvertError):
            M.blocks_from_metadata(md)
        md = self.blocks_md()
        md["nemochonk.attention.head_count_kv"][3] = 2
        with self.assertRaises(M.ConvertError):
            M.blocks_from_metadata(md)

    def test_tekken_from_gguf_metadata(self):
        b2u = {v: k for k, v in tokmod.UNICODE_TO_BYTE.items()}
        raw_tokens = [b"ab", b"abc", b"bc"]
        tokens = ["<unk>", "[THINK]"] + [b2u[b] for b in range(256)]
        tokens += ["".join(b2u[x] for x in t) for t in raw_tokens]
        types = [3, 3] + [1] * (len(tokens) - 2)
        md = {
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.pre": "tekken-num3",
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.token_type": types,
        }
        info = M.tekken_info_from_metadata(md)
        self.assertEqual(info["n_special"], 2)
        self.assertEqual(info["total"], len(tokens))
        self.assertEqual(info["special_tokens"][1]["is_control"], False)
        tk = tokmod.TekkenTokenizer(info["raw"])
        self.assertEqual(tk.encode("abc"), tk.encode("abc"))
        self.assertEqual(tk.decode(tk.encode("abc")), "abc")
        self.assertEqual(tk.encode("[THINK]", parse_special=True), [1])
        sections = M.tokenizer_sections(info, "{{ messages }}")
        tekken = json.loads(sections["tokenizer/tekken.json"])
        self.assertEqual(tekken["config"]["default_vocab_size"], len(tokens))
        self.assertEqual(base64.b64decode(tekken["vocab"][0]["token_bytes"]), b"\x00")
        self.assertIn("tokenizer/vocab.json", sections)
        self.assertEqual(sections["tokenizer/chat_template.jinja"], b"{{ messages }}")

    def test_metadata_maps_to_mistral5(self):
        md = self.blocks_md()
        md.update({
            "general.architecture": "nemochonk", "general.name": "NemoChonk test",
            "general.license": "other", "general.license.name": "mistral-5-ecosystem-open-weight-license",
            "nemochonk.block_count": 40, "nemochonk.embedding_length": 3072,
            "nemochonk.context_length": 1048576, "nemochonk.vocab_size": 262144,
            "nemochonk.expert_count": 512, "nemochonk.expert_used_count": 10,
            "nemochonk.expert_shared_count": 1, "nemochonk.moe_latent_size": 768,
            "nemochonk.hyper_connection.count": 3, "nemochonk.attention.head_count": 16,
            "nemochonk.attention.key_length": 256,
            "nemochonk.attention.indexer.head_count": 4,
            "nemochonk.attention.indexer.key_length": 128,
            "nemochonk.attention.indexer.top_k": 2048,
            "nemochonk.attention.layer_norm_epsilon": 1e-6,
            "nemochonk.attention.layer_norm_rms_epsilon": 1e-5,
            "nemochonk.ssm.conv_kernel": 4, "nemochonk.ssm.group_count": 24,
            "nemochonk.ssm.inner_size": 1536, "nemochonk.expert_weights_scale": 3.16,
            "nemochonk.router_bias_space": "score",
        })
        blocks, pattern = M.blocks_from_metadata(md)
        b2u = {v: k for k, v in tokmod.UNICODE_TO_BYTE.items()}
        tokens = ["<unk>", "<s>"] + [b2u[b] for b in range(256)]
        info = M.tekken_info_from_metadata({
            "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "tekken-num3",
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.token_type": [3, 3] + [1] * 256,
        })
        kv = M.build_gguf_kv(md, blocks, pattern, info, "{{ messages }}")
        self.assertEqual(kv["general.architecture"], "mistral5")
        self.assertEqual(kv["mistral5.block_count"], 72)
        self.assertEqual(kv["mistral5.hybrid_layer_pattern"], pattern)
        self.assertEqual(kv["mistral5.gdp_layer_indices"][:3], [0, 2, 4])
        self.assertEqual(kv["mistral5.moe_weight_layer_indices"][:3], [5, 7, 9])
        self.assertEqual(kv["mistral5.moe.expert_format"], "native_gguf_iq")
        self.assertEqual(kv["mistral5.moe.experts_layout_version"], 2)
        self.assertEqual(kv["mistral5.gdp.qk_head_dim"], 128)
        self.assertEqual(kv["mistral5.gdp.v_head_dim"], 64)
        self.assertEqual(kv["tokenizer.ggml.model"], "tekken")
        self.assertFalse(kv["mistral5.vision.present"])


class BlockAndMetadataValidationTests(unittest.TestCase):
    def test_blocks_reject_malformed_layouts(self):
        cases = [
            ("wrong block count", lambda md: md.update({"nemochonk.block_count": 39}), "block_count"),
            ("missing block count", lambda md: md.pop("nemochonk.block_count"), "block_count"),
            ("missing head_count_kv",
             lambda md: md.pop("nemochonk.attention.head_count_kv"), "head_count_kv"),
            ("wrong head_count_kv length",
             lambda md: md["nemochonk.attention.head_count_kv"].pop(), "head_count_kv"),
            ("missing dense FFN list",
             lambda md: md.pop("nemochonk.feed_forward_length"), "feed_forward_length"),
            ("missing expert FFN list",
             lambda md: md.pop("nemochonk.expert_feed_forward_length"), "expert_feed_forward_length"),
            ("invalid mixer value",
             lambda md: md["nemochonk.attention.head_count_kv"].__setitem__(0, -1), "head_count_kv"),
            ("both dense and expert FFN",
             lambda md: (md["nemochonk.feed_forward_length"].__setitem__(3, 12288),
                         md["nemochonk.expert_feed_forward_length"].__setitem__(3, 4096)), "both"),
            ("wrong dense FFN size",
             lambda md: md["nemochonk.feed_forward_length"].__setitem__(0, 8192), "feed_forward_length"),
            ("wrong expert FFN size",
             lambda md: md["nemochonk.expert_feed_forward_length"].__setitem__(3, 2048),
             "expert_feed_forward_length"),
            ("mixer layout changes pattern",
             lambda md: md["nemochonk.attention.head_count_kv"].__setitem__(3, 0), "derived hybrid pattern"),
        ]
        for label, mutate, needle in cases:
            with self.subTest(label=label):
                md = _blocks_metadata()
                mutate(md)
                with self.assertRaises(M.ConvertError) as cm:
                    M.blocks_from_metadata(md)
                self.assertIn(needle, str(cm.exception))

    def test_blocks_reject_non_integer_metadata(self):
        cases = [
            ("float dense FFN size",
             lambda md: md["nemochonk.feed_forward_length"].__setitem__(0, 12288.5), "feed_forward_length"),
            ("float mixer value",
             lambda md: md["nemochonk.attention.head_count_kv"].__setitem__(0, 0.5), "head_count_kv"),
            ("string block count",
             lambda md: md.update({"nemochonk.block_count": "40"}), "block_count"),
        ]
        for label, mutate, needle in cases:
            with self.subTest(label=label):
                md = _blocks_metadata()
                mutate(md)
                with self.assertRaises(M.ConvertError) as cm:
                    M.blocks_from_metadata(md)
                self.assertIn(needle, str(cm.exception))

    def test_weight_layer_map_and_block_ordering(self):
        blocks, pattern = M.blocks_from_metadata(_blocks_metadata())
        self.assertEqual(pattern, M.PATTERN)
        pos = 0
        for i, block in enumerate(blocks):
            self.assertEqual(block.index, i)
            self.assertEqual(block.mix, pattern[pos])
            self.assertEqual(block.attn_sublayer, pos)
            pos += 1
            if pos < len(pattern) and pattern[pos] in "-E":
                self.assertEqual(block.ffn_kind, pattern[pos])
                self.assertEqual(block.ffn_sublayer, pos)
                pos += 1
            else:
                self.assertIsNone(block.ffn_kind)
                self.assertIsNone(block.ffn_sublayer)
        self.assertEqual(pos, len(pattern))

        layer_map = M._weight_layer_map(pattern)
        self.assertEqual(layer_map, M5.Geometry.weight_layer_map(_PatternGeometry()))
        self.assertEqual([e["layer"] for e in layer_map], sorted(e["layer"] for e in layer_map))
        self.assertEqual(len(layer_map), 44)
        by_layer = {e["layer"]: e for e in layer_map}
        self.assertEqual(by_layer[0], {
            "layer": 0,
            "attention": {"sublayer": 0, "kind": "gdp", "prefix": "layers.0.attention",
                          "indexer": False},
            "ffn": None,
        })
        self.assertIsNone(by_layer[1]["attention"])
        self.assertEqual(by_layer[1]["ffn"], {
            "sublayer": 1, "kind": "dense_ffn", "prefix": "layers.1.ffn.ffn",
        })
        self.assertEqual(by_layer[5]["attention"], {
            "sublayer": 5, "kind": "sparse_mqa", "prefix": "layers.5.attention", "indexer": True,
        })
        self.assertEqual(by_layer[5]["ffn"], {
            "sublayer": 6, "kind": "moe", "prefix": "layers.5",
            "experts_prefix": "layers.5.experts",
        })
        for entry in layer_map:
            layer = entry["layer"]
            if entry["attention"] is not None:
                attn = entry["attention"]
                self.assertEqual(attn["sublayer"], layer)
                self.assertEqual(attn["prefix"], f"layers.{layer}.attention")
                self.assertEqual(attn["kind"], "gdp" if pattern[layer] == "M" else "sparse_mqa")
                self.assertEqual(attn["indexer"], pattern[layer] == "*")
            if entry["ffn"] is not None:
                ffn = entry["ffn"]
                if ffn["kind"] == "moe":
                    self.assertEqual(pattern[layer + 1], "E")
                    self.assertEqual(ffn["sublayer"], layer + 1)
                    self.assertEqual(ffn["prefix"], f"layers.{layer}")
                    self.assertEqual(ffn["experts_prefix"], f"layers.{layer}.experts")
                else:
                    self.assertEqual(ffn["kind"], "dense_ffn")
                    self.assertEqual(pattern[layer], "-")
                    self.assertEqual(ffn["sublayer"], layer)
                    self.assertEqual(ffn["prefix"], f"layers.{layer}.ffn.ffn")

    def test_validate_metadata_rejects_bad_geometry_and_epsilons(self):
        cases = [
            ("wrong architecture",
             lambda md: md.update({"general.architecture": "mistral5"}), "general.architecture"),
            ("missing head_count",
             lambda md: md.pop("nemochonk.attention.head_count"), "nemochonk.attention.head_count"),
            ("missing embedding_length",
             lambda md: md.pop("nemochonk.embedding_length"), "nemochonk.embedding_length"),
            ("missing layer norm epsilon",
             lambda md: md.pop("nemochonk.attention.layer_norm_epsilon"), "layer_norm_epsilon"),
            ("missing rms epsilon",
             lambda md: md.pop("nemochonk.attention.layer_norm_rms_epsilon"), "layer_norm_rms_epsilon"),
            ("rms epsilon mismatch",
             lambda md: md.update({"nemochonk.attention.layer_norm_rms_epsilon": 1e-4}), "epsilons"),
            ("layer norm epsilon mismatch",
             lambda md: md.update({"nemochonk.attention.layer_norm_epsilon": 1e-4}), "epsilons"),
            ("missing FFN lists",
             lambda md: md.pop("nemochonk.feed_forward_length"), "FFN geometry lists"),
            ("missing weights scale",
             lambda md: md.pop("nemochonk.expert_weights_scale"), "expert_weights_scale"),
            ("missing router bias space",
             lambda md: md.pop("nemochonk.router_bias_space"), "router_bias_space"),
        ]
        for label, mutate, needle in cases:
            with self.subTest(label=label):
                md = copy.deepcopy(_full_metadata())
                mutate(md)
                plan = object.__new__(M.Plan)
                plan.meta = md
                with self.assertRaises(M.ConvertError) as cm:
                    plan._validate_metadata()
                self.assertIn(needle, str(cm.exception))

    def test_validate_metadata_rejects_wrong_tokenizer_vocab_size(self):
        md = copy.deepcopy(_full_metadata())
        md.update(_tokenizer_metadata())
        plan = object.__new__(M.Plan)
        plan.meta = md
        with self.assertRaises(M.ConvertError) as cm:
            plan._validate_metadata()
        self.assertIn("262144", str(cm.exception))

    def test_build_gguf_kv_rejects_bad_ffn_and_missing_gdp_fields(self):
        info = _small_token_info()
        blocks, pattern = M.blocks_from_metadata(_full_metadata())
        cases = [
            ("wrong dense FFN",
             lambda md: md["nemochonk.feed_forward_length"].__setitem__(0, 8192),
             "feed_forward_length"),
            ("wrong expert FFN",
             lambda md: md["nemochonk.expert_feed_forward_length"].__setitem__(3, 2048),
             "expert_feed_forward_length"),
            ("missing gdp group", lambda md: md.pop("nemochonk.ssm.group_count"), "group/inner"),
            ("missing gdp inner", lambda md: md.pop("nemochonk.ssm.inner_size"), "group/inner"),
            ("gdp embedding not divisible",
             lambda md: md.update({"nemochonk.embedding_length": 3073}), "group/inner"),
        ]
        for label, mutate, needle in cases:
            with self.subTest(label=label):
                md = _full_metadata()
                mutate(md)
                with self.assertRaises(M.ConvertError) as cm:
                    M.build_gguf_kv(md, blocks, pattern, info, None)
                self.assertIn(needle, str(cm.exception))

    def test_build_gguf_kv_rejects_non_divisible_inner_size(self):
        md = _full_metadata()
        md["nemochonk.ssm.inner_size"] = 1535
        blocks, pattern = M.blocks_from_metadata(md)
        with self.assertRaises(M.ConvertError):
            M.build_gguf_kv(md, blocks, pattern, _small_token_info(), None)


class PlanFixtureBase(unittest.TestCase):
    def make_plan(self, src=None, meta=None):
        if src is None:
            src = _source_tensors()
        if meta is None:
            meta = _full_metadata()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "source.gguf"
        path.write_bytes(b"\0" * 36)
        plan = object.__new__(M.Plan)
        plan.gguf_path = path
        plan.mtp_path = None
        plan.source = _one_file_source(path, src)
        plan.mtp = None
        plan.mtp_src = {}
        plan.mtp_consumed = set()
        plan.mtp_expert = None
        plan.meta = meta
        plan.blocks, plan.pattern = M.blocks_from_metadata(_blocks_metadata())
        plan.src = M._by_name(src.values())
        plan.tensors = []
        plan.by_name = {}
        plan.experts = []
        plan.consumed = set()
        plan._build()
        plan._finish()
        return plan


class TensorContractTests(PlanFixtureBase):
    def test_padded_mixed_experts(self):
        src = _source_tensors()
        for key, dtype in {
            'token_embd.weight': 'Q5_K', 'output.weight': 'Q6_K',
            'blk.0.hc_attn_mix.weight': 'F16', 'blk.0.attn_k.weight': 'Q6_K',
            'blk.0.ssm_alpha.weight': 'Q8_0', 'blk.0.ssm_beta.weight': 'Q8_0',
            'blk.3.ffn_up_exps.weight': 'MXFP4', 'blk.3.ffn_down_exps.weight': 'IQ2_XS',
        }.items():
            src[key] = _tensor(key, src[key].shape, dtype)
        for t in src.values():
            t.shape.extend([1] * (4 - len(t.shape)))
        try:
            plan = self.make_plan(src)
        except M.ConvertError as error:
            self.fail(f'valid padded GGUF rejected: {error}')
        for name, typ, shape in [('tok_embeddings.weight', 'Q5_K', [3072, 262144]),
                                 ('output.weight', 'Q6_K', [3072, 262144]),
                                 ('layers.0.attention.wk.weight', 'Q6_K', [3072, 9216]),
                                 ('layers.0.attention.w_decay.weight', 'Q8_0', [3072, 24]),
                                 ('layers.0.attention.w_beta.weight', 'Q8_0', [3072, 72])]:
            spec = plan.by_name[name]
            self.assertEqual((spec.type_name, spec.shape), (typ, shape))
        e = plan.experts[0]
        self.assertEqual((e.up_type_id, e.up_bytes, e.down_type_id, e.down_bytes),
                         (39, 24 * 17 * 4096, 17, 16 * 74 * 768))
        mix = np.diag(np.array([0.92, 0.95, 0.98], dtype='<f2'))
        plan.gguf_path.write_bytes(mix.tobytes())
        spec = plan.by_name['layers.0.attention_connection.writer.discount.retention_logit']
        self.assertEqual(b''.join(plan.tensor_chunks(spec)),
                         M._bf16_bytes(M._hyper_retention(np.diag(mix))))

    def test_invalid_padding_and_unsupported_down_projection(self):
        for key, shape, dtype in [('token_embd.weight', [3072, 262144, 1, 2], 'Q5_K'),
                                  ('output.weight', [3072, 262144, 1, 1, 1], 'Q6_K'),
                                  ('blk.3.ffn_down_exps.weight', [4096, 768, 512, 1], 'MXFP4')]:
            src = _source_tensors()
            src[key] = _tensor(key, shape, dtype)
            with self.subTest(key=key), self.assertRaisesRegex(M.ConvertError, key):
                self.make_plan(src)

    def test_head_factors_become_logits_in_both_source_types(self):
        factors = np.array([0.25, 0.5, 0.75], dtype='<f4')
        logits = M._bf16_bytes(np.array([-np.log(3), 0, np.log(3)]))
        for dtype, data in [('F32', factors.tobytes()), ('BF16', M._bf16_bytes(factors))]:
            with self.subTest(dtype=dtype):
                src = _source_tensors()
                key = 'hc_head_read.weight'
                src[key] = Tensor(key, [3], dtype, _TYPE_IDS[dtype])
                plan = self.make_plan(src)
                plan.gguf_path.write_bytes(data)
                spec = plan.by_name['wide_residual_readout.read_logit']
                self.assertEqual(b''.join(plan.tensor_chunks(spec)), logits)

    def test_tensor_mapping_contract(self):
        plan = self.make_plan()
        expected = _expected_output_names()
        self.assertEqual(len(plan.tensors), len(plan.by_name))
        self.assertEqual(len({spec.name for spec in plan.tensors}), len(plan.tensors))
        self.assertEqual(set(plan.by_name), expected)
        self.assertEqual(plan.consumed, set(plan.src))
        for spec in plan.tensors:
            self.assertTrue(spec.source_names)
            source = plan.src[spec.source_names[0]]
            self.assertEqual(spec.source_names, (source.name,))
            if spec.op == "raw" or spec.op.startswith("raw_rows_d"):
                self.assertEqual(spec.shape, source.shape)
                self.assertEqual(spec.type_name, source.type_name)
                self.assertEqual(spec.type_id, source.type_id)
                self.assertEqual(spec.nbytes, source.expected_bytes())
            else:
                self.assertEqual(spec.type_name, M.BF16)
                self.assertEqual(spec.type_id, M.BF16_ID)
                elements = 1
                for d in spec.shape:
                    elements *= d
                self.assertEqual(spec.nbytes, elements * 2)

        checks = {
            "tok_embeddings.weight": ("raw", "BF16", 30, [3072, 262144]),
            "output.weight": ("raw", "IQ4_XS", 23, [3072, 262144]),
            "norm.weight": ("f32_to_bf16", "BF16", 30, [3072]),
            "wide_residual_readout.read_logit": ("hyper_read", "BF16", 30, [3]),
            "layers.0.attention_norm.weight": ("f32_to_bf16", "BF16", 30, [3072]),
            "layers.0.attention.wq.weight": ("raw", "IQ3_XXS", 18, [3072, 3072]),
            "layers.0.attention.wk.weight": ("raw_rows_d128", "IQ3_S", 21, [3072, 9216]),
            "layers.0.attention.wv.weight": ("raw_rows_d64", "IQ4_XS", 23, [3072, 4608]),
            "layers.0.attention.w_beta.weight": ("raw_rows_d1", "BF16", 30, [3072, 72]),
            "layers.0.attention.w_decay.weight": ("raw", "BF16", 30, [3072, 24]),
            "layers.0.attention.decay.A_log": ("ssm_a_to_log", "BF16", 30, [24]),
            "layers.0.attention.decay.dt_bias": ("f32_to_bf16", "BF16", 30, [24]),
            "layers.0.attention.o_norm.weight": ("f32_to_bf16", "BF16", 30, [1536]),
            "layers.0.attention.q_conv1d.weight": ("conv_q", "BF16", 30, [4, 3072]),
            "layers.0.attention.k_conv1d.weight": ("conv_k_perm", "BF16", 30, [4, 9216]),
            "layers.0.attention.v_conv1d.weight": ("conv_v_perm", "BF16", 30, [4, 4608]),
            "layers.0.attention_connection.reader.read_logit": ("hyper_read", "BF16", 30, [3]),
            "layers.0.attention_connection.writer.write_logit": ("hyper_write", "BF16", 30, [3]),
            "layers.0.attention_connection.writer.discount.retention_logit":
                ("hyper_retention", "BF16", 30, [3]),
            "layers.1.ffn.ffn.w1.weight": ("raw", "IQ3_XXS", 18, [3072, 12288]),
            "layers.1.ffn.ffn.w2.weight": ("raw", "IQ3_S", 21, [12288, 3072]),
            "layers.1.ffn_norm.weight": ("f32_to_bf16", "BF16", 30, [3072]),
            "layers.5.attention.wq.weight": ("raw", "Q8_0", 8, [3072, 4096]),
            "layers.5.attention.indexer.wq_b.weight": ("raw", "IQ3_XXS", 18, [3072, 512]),
            "layers.5.attention.indexer.wk.weight": ("raw", "IQ3_XXS", 18, [3072, 128]),
            "layers.5.attention.indexer.q_input_norm.weight":
                ("f32_to_bf16", "BF16", 30, [3072]),
            "layers.5.shared_experts.w1.weight": ("raw", "IQ3_XXS", 18, [3072, 4096]),
            "layers.5.shared_experts.w2.weight": ("raw", "IQ3_S", 21, [4096, 3072]),
            "layers.5.routed_expert_down_proj.weight": ("raw", "IQ3_XXS", 18, [3072, 768]),
            "layers.5.routed_expert_up_proj.weight": ("raw", "IQ3_XXS", 18, [768, 3072]),
            "layers.5.gate.weight": ("f32_to_bf16", "BF16", 30, [3072, 512]),
            "layers.5.router_biases": ("raw", "F32", 0, [512]),
            "layers.5.shortcut_moe_pre_norm.weight": ("f32_to_bf16", "BF16", 30, [3072]),
            "layers.5.routed_expert_norm.weight": ("f32_to_bf16", "BF16", 30, [768]),
            "layers.5.shortcut_moe_reader.read_logit": ("hyper_read", "BF16", 30, [3]),
        }
        for name, expected_spec in checks.items():
            spec = plan.by_name[name]
            self.assertEqual(
                (spec.op, spec.type_name, spec.type_id, spec.shape), expected_spec, name)
        self.assertEqual(plan.by_name["layers.0.attention.wk.weight"].nbytes,
                         9216 * 12 * 110)
        with self.assertRaises(M.ConvertError):
            plan._add("norm.weight", plan.src["output_norm.weight"], "f32_to_bf16")

    def test_all_matrix_types_and_quantized_indexer_wk_accepted(self):
        base = _source_tensors()
        matrix_types = sorted(M.TRUNK_QUANT_TYPES | {M.BF16})
        self.assertIn("IQ3_XXS", matrix_types)
        for type_name in matrix_types:
            with self.subTest(type_name=type_name):
                src = dict(base)
                src["blk.0.attn_q.weight"] = _tensor(
                    "blk.0.attn_q.weight", [3072, 3072], type_name)
                plan = self.make_plan(src=src)
                spec = plan.by_name["layers.0.attention.wq.weight"]
                self.assertEqual(spec.op, "raw")
                self.assertEqual(spec.type_name, type_name)
                self.assertEqual(spec.type_id, _TYPE_IDS[type_name])
                self.assertEqual(spec.shape, [3072, 3072])
                self.assertEqual(spec.nbytes, src["blk.0.attn_q.weight"].expected_bytes())

        src = dict(base)
        src["blk.3.indexer.attn_k.weight"] = _tensor(
            "blk.3.indexer.attn_k.weight", [3072, 128], "IQ3_XXS")
        plan = self.make_plan(src=src)
        spec = plan.by_name["layers.5.attention.indexer.wk.weight"]
        self.assertEqual((spec.op, spec.type_name, spec.type_id),
                         ("raw", "IQ3_XXS", 18))
        self.assertEqual(spec.source_names, ("blk.3.indexer.attn_k.weight",))

    def test_unsupported_tensor_types_rejected(self):
        base = _source_tensors()
        cases = [
            ("unsupported embedding", "token_embd.weight",
             [3072, 262144], "IQ3_XXS"),
            ("unsupported decay matrix", "blk.0.ssm_alpha.weight",
             [3072, 24], "IQ3_XXS"),
            ("unsupported beta matrix", "blk.0.ssm_beta.weight",
             [3072, 72], "IQ3_XXS"),
            ("norm source must be F32", "blk.0.attn_norm.weight", [3072], "BF16"),
            ("unsupported hyper mix", "blk.0.hc_attn_mix.weight", [3, 3], "BF16"),
            ("readout must be F32 or BF16", "hc_head_read.weight", [3], "IQ3_XXS"),
            ("router bias must be F32", "blk.3.exp_probs_b.bias", [512], "BF16"),
            ("gate source must be F32", "blk.3.ffn_gate_inp.weight",
             [3072, 512], "BF16"),
            ("ssm_a must be F32", "blk.0.ssm_a.weight", [24], "BF16"),
            ("matrix rejects F16", "output.weight", [3072, 262144], "F16"),
            ("matrix rejects F16 row", "blk.0.attn_q.weight", [3072, 3072], "F16"),
            ("expert rejects BF16", "blk.3.ffn_up_exps.weight",
             [768, 4096, 512], "BF16"),
            ("expert rejects Q4_K", "blk.3.ffn_down_exps.weight",
             [4096, 768, 512], "Q4_K"),
        ]
        for label, name, shape, type_name in cases:
            with self.subTest(label=label):
                src = dict(base)
                src[name] = _tensor(name, shape, type_name)
                with self.assertRaises(M.ConvertError) as cm:
                    self.make_plan(src=src)
                self.assertIn(name, str(cm.exception))

    def test_missing_extra_unexpected_and_shape_errors_rejected(self):
        base = _source_tensors()
        src = dict(base)
        del src["blk.0.attn_norm.weight"]
        with self.assertRaises(M.ConvertError) as cm:
            self.make_plan(src=src)
        self.assertIn("blk.0.attn_norm.weight", str(cm.exception))

        src = dict(base)
        src["blk.0.unused.weight"] = _tensor("blk.0.unused.weight", [3072], "F32")
        with self.assertRaises(M.ConvertError) as cm:
            self.make_plan(src=src)
        self.assertIn("unconverted tensors", str(cm.exception))

        src = dict(base)
        src["blk.2.ffn_norm.weight"] = _tensor("blk.2.ffn_norm.weight", [3072], "F32")
        with self.assertRaises(M.ConvertError) as cm:
            self.make_plan(src=src)
        self.assertIn("blk.2.ffn_norm.weight", str(cm.exception))

        src = dict(base)
        src["blk.0.attn_k.weight"] = _tensor("blk.0.attn_k.weight", [3072, 4608], "IQ3_S")
        with self.assertRaises(M.ConvertError) as cm:
            self.make_plan(src=src)
        self.assertIn("shape", str(cm.exception))

        src = dict(base)
        src["blk.3.ffn_up_exps.weight"] = _tensor(
            "blk.3.ffn_up_exps.weight", [768, 4096, 511], "IQ3_XXS")
        with self.assertRaises(M.ConvertError) as cm:
            self.make_plan(src=src)
        self.assertIn("shape", str(cm.exception))

    def test_row_permutation_rejects_bad_geometry_or_types(self):
        cases = [
            ("row width not whole blocks", Tensor("bad.width", [300, 9216], "IQ3_XXS", 18)),
            ("row groups mismatch", Tensor("bad.groups", [256, 9215], "IQ3_XXS", 18)),
            ("unsupported permutation type", Tensor("bad.type", [3072, 9216], "Q4_0", 2)),
            ("non-2d matrix", Tensor("bad.rank", [3072], "IQ3_XXS", 18)),
        ]
        for label, t in cases:
            with self.subTest(label=label):
                plan = object.__new__(M.Plan)
                plan.src = {t.name: t}
                plan.tensors = []
                plan.by_name = {}
                plan.consumed = set()
                with self.assertRaises(M.ConvertError):
                    plan._raw_permuted(t.name, "out.weight", 128)

    def test_row_permutation_chunks_preserve_quantized_block_layout(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for group, rows, shape in ((128, 9216, [256, 9216]), (64, 4608, [256, 4608])):
            with self.subTest(row_group=group):
                n_in = shape[0]
                row_bytes = n_in // 256 * 98
                total = rows * row_bytes
                data = bytes((i * 37 + 11) & 0xFF for i in range(total))
                path = Path(tmp.name) / f"perm-{group}.bin"
                path.write_bytes(data)
                t = Tensor("blk.0.attn_k.weight", shape, "IQ3_XXS", 18, offset=0)
                plan = object.__new__(M.Plan)
                plan.src = {t.name: t}
                plan.source = _one_file_source(path, plan.src)
                plan.tensors = []
                plan.by_name = {}
                plan.consumed = set()
                plan._raw_permuted(t.name, "layers.0.attention.wk.weight", group)
                spec = plan.by_name["layers.0.attention.wk.weight"]
                self.assertEqual(spec.op, f"raw_rows_d{group}")
                self.assertEqual(spec.nbytes, total)
                got = b"".join(plan.tensor_chunks(spec))
                group_bytes = group * row_bytes
                order = M._head_house_block_order(rows // group)
                expect = b"".join(
                    data[src_block * group_bytes:(src_block + 1) * group_bytes]
                    for src_block in order)
                self.assertEqual(len(got), total)
                self.assertEqual(got, expect)
                self.assertNotEqual(order, list(range(rows // group)))

    def test_expert_layers_split_compact(self):
        plan = self.make_plan()
        moe_blocks = [b for b in plan.blocks if b.ffn_kind == "E"]
        self.assertEqual(len(plan.experts), 28)
        self.assertEqual([e.ordinal for e in plan.experts], list(range(28)))
        self.assertEqual([e.block for e in plan.experts], [b.index for b in moe_blocks])
        self.assertEqual([e.pack_layer for e in plan.experts],
                         [b.attn_sublayer for b in moe_blocks])
        self.assertEqual(
            [e.pack_layer for e in plan.experts],
            [5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45,
             48, 50, 52, 54, 57, 59, 61, 64, 66])
        offset = 0
        source_expert_bytes = 0
        bf16_expert_bytes = 0
        for layer in plan.experts:
            up = plan.src[layer.up_name]
            down = plan.src[layer.down_name]
            self.assertEqual(layer.up_name, f"blk.{layer.block}.ffn_up_exps.weight")
            self.assertEqual(layer.down_name, f"blk.{layer.block}.ffn_down_exps.weight")
            self.assertIn(layer.up_type, M.NATIVE_EXPERT_TYPES)
            self.assertIn(layer.down_type, M.NATIVE_EXPERT_TYPES)
            self.assertEqual(layer.up_type_id, _TYPE_IDS[layer.up_type])
            self.assertEqual(layer.down_type_id, _TYPE_IDS[layer.down_type])
            self.assertEqual(layer.up_bytes, up.expected_bytes() // 512)
            self.assertEqual(layer.down_bytes, down.expected_bytes() // 512)
            self.assertGreater(layer.up_bytes, 0)
            self.assertGreater(layer.down_bytes, 0)
            self.assertEqual(layer.blob_bytes, layer.up_bytes + layer.down_bytes)
            self.assertEqual(layer.offset, offset)
            offset += layer.blob_bytes * 512
            source_expert_bytes += up.expected_bytes() + down.expected_bytes()
            bf16_expert_bytes += 2 * (up.elements + down.elements)
        self.assertEqual(offset, plan.expert_total)
        self.assertEqual(plan.expert_total, source_expert_bytes)
        self.assertEqual(plan.max_expert_bytes, max(e.blob_bytes for e in plan.experts))
        self.assertGreater(len({e.blob_bytes for e in plan.experts}), 1)
        self.assertLess(plan.expert_total, bf16_expert_bytes)

    def test_experts_chunks_split_over_512_experts_in_order(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        up_per, down_per = 4, 6
        up_total = M.EXPECTED_N_EXPERT * up_per
        down_total = M.EXPECTED_N_EXPERT * down_per
        data = bytes((i * 13 + 5) & 0xFF for i in range(up_total + down_total))
        path = Path(tmp.name) / "experts.bin"
        path.write_bytes(data)
        plan = object.__new__(M.Plan)
        up = Tensor("up", [1], "BF16", 30, offset=0)
        down = Tensor("down", [1], "BF16", 30, offset=up_total)
        plan.src = {"up": up, "down": down}
        plan.source = _one_file_source(path, plan.src)
        plan.experts = [M.ExpertLayer(
            0, 3, 5, "up", "down", "IQ3_XXS", 18, up_per, "IQ3_S", 21, down_per, 0)]
        chunks = list(plan.experts_chunks())
        self.assertEqual(len(chunks), 2 * M.EXPECTED_N_EXPERT)
        expected = []
        for expert in range(M.EXPECTED_N_EXPERT):
            expected.append(data[expert * up_per:(expert + 1) * up_per])
            expected.append(data[up_total + expert * down_per:
                                 up_total + (expert + 1) * down_per])
        self.assertEqual(b"".join(chunks), b"".join(expected))


class OutputMetadataTests(PlanFixtureBase):
    @staticmethod
    def _aligned_offsets(plan):
        offsets = []
        pos = 0
        for spec in plan.tensors:
            pos += (-pos) % M.TENSOR_ALIGN
            offsets.append(pos)
            pos += spec.nbytes
        return offsets, pos

    def test_new_meta_native_experts_trunk_layer_map_and_tokenizer(self):
        plan = self.make_plan()
        info = _small_token_info()
        tok_sections = M.tokenizer_sections(info, None)
        self.assertNotIn("tokenizer/chat_template.jinja", tok_sections)
        offsets, gguf_bytes = self._aligned_offsets(plan)
        meta = M._new_meta(plan, offsets, gguf_bytes, "Test Name", tok_sections, info, None)

        self.assertEqual(meta["format"], "halo")
        self.assertEqual(meta["version"], 2)
        self.assertEqual(meta["name"], "Test Name")
        self.assertEqual(meta["arch"], "mistral5")
        self.assertEqual(meta["converter"]["source_architecture"], "nemochonk")
        self.assertEqual(meta["converter"]["layout_version"], 2)
        self.assertEqual(meta["experts_layout_version"], 2)
        self.assertEqual(meta["experts"]["layout_version"], 2)
        self.assertEqual(meta["experts"]["format"], "native_gguf_iq")
        self.assertEqual(meta["experts"]["n_layers"], 28)
        self.assertEqual(meta["experts"]["n_expert"], 512)
        self.assertEqual(meta["experts"]["target_layers"], [e.pack_layer for e in plan.experts])
        self.assertEqual(meta["experts"]["mtp_layers"], [])
        self.assertEqual(meta["experts"]["bytes"], plan.expert_total)
        self.assertEqual(meta["experts"]["max_blob_bytes"], plan.max_expert_bytes)
        self.assertEqual(meta["experts"]["layer_blob_bytes"],
                         [e.blob_bytes for e in plan.experts])
        self.assertEqual(meta["gguf"]["section"], "gguf")
        self.assertEqual(meta["gguf"]["tensor_count"], len(plan.tensors))
        self.assertEqual(meta["gguf"]["bytes"], gguf_bytes)
        self.assertEqual(meta["gguf"]["metadata"], "meta.gguf_kv")
        self.assertFalse(meta["gguf"]["bytes_as_stored"])
        self.assertIn("GGUF order", meta["gguf"]["shape_order"])
        self.assertEqual(meta["trunk"]["format"], "native_gguf_iq")
        self.assertEqual(meta["vision"], {"present": False, "packed": False})
        self.assertEqual(meta["layers"], M._weight_layer_map(plan.pattern))
        self.assertEqual(meta["layers"], M5.Geometry.weight_layer_map(_PatternGeometry()))

        kv = meta["gguf_kv"]
        self.assertEqual(kv["general.architecture"], "mistral5")
        self.assertEqual(kv["general.name"], "Test Name")
        self.assertEqual(kv["mistral5.block_count"], len(plan.pattern))
        self.assertEqual(kv["mistral5.hybrid_layer_pattern"], plan.pattern)
        self.assertEqual(kv["mistral5.moe.expert_format"], "native_gguf_iq")
        self.assertEqual(kv["mistral5.moe.experts_layout_version"], 2)
        self.assertEqual(kv["mistral5.moe.expert_layers_section"], "experts.layout")
        self.assertEqual(kv["mistral5.moe.expert_layer_count"], 28)
        self.assertEqual(kv["mistral5.moe.expert_count"], 512)
        self.assertEqual(kv["mistral5.moe.expert_used_count"], 10)
        self.assertEqual(kv["mistral5.moe.shared_expert_count"], 1)
        self.assertEqual(kv["mistral5.moe.expert_feed_forward_length"], 4096)
        self.assertEqual(kv["mistral5.moe.expert_latent_dim"], 768)
        self.assertEqual(kv["mistral5.moe.router_bias_space"], "score")
        self.assertEqual(kv["mistral5.moe_weight_layer_indices"],
                         [e.pack_layer for e in plan.experts])
        self.assertEqual(kv["mistral5.moe_layer_indices"],
                         [i for i, c in enumerate(plan.pattern) if c == "E"])
        self.assertEqual(kv["mistral5.gdp_layer_indices"],
                         [i for i, c in enumerate(plan.pattern) if c == "M"])
        self.assertEqual(kv["mistral5.sparse_mqa_layer_indices"],
                         [i for i, c in enumerate(plan.pattern) if c == "*"])
        self.assertEqual(kv["mistral5.dense_ffn_layer_indices"],
                         [i for i, c in enumerate(plan.pattern) if c == "-"])
        self.assertEqual(kv["mistral5.norm_epsilon"], 1e-5)
        self.assertEqual(kv["mistral5.dsa.norm_epsilon"], 1e-6)
        self.assertEqual(kv["mistral5.gdp.qk_head_count"], 24)
        self.assertEqual(kv["mistral5.gdp.v_head_count"], 24)
        self.assertEqual(kv["mistral5.gdp.qk_head_dim"], 128)
        self.assertEqual(kv["mistral5.gdp.v_head_dim"], 64)
        self.assertEqual(kv["tokenizer.ggml.model"], "tekken")
        self.assertEqual(kv["tokenizer.ggml.version"], "v15")
        self.assertEqual(kv["tokenizer.ggml.vocab_size"], info["total"])
        self.assertEqual(kv["tokenizer.ggml.n_special_tokens"], info["n_special"])
        self.assertEqual(kv["tokenizer.ggml.pretokenizer"], "tekken")
        self.assertNotIn("tokenizer.chat_template", kv)

        self.assertEqual(set(meta["tensors"]), set(plan.by_name))
        self.assertEqual(len(meta["tensors"]), len(plan.tensors))
        for spec, off in zip(plan.tensors, offsets):
            record = meta["tensors"][spec.name]
            self.assertEqual(record["type"], spec.type_name)
            self.assertEqual(record["type_id"], spec.type_id)
            self.assertEqual(record["shape"], spec.shape)
            self.assertEqual(record["bytes"], spec.nbytes)
            self.assertEqual(record["offset"], off)
            self.assertEqual(record["source"], spec.source_names[0])
            self.assertEqual(record["op"], spec.op)
            self.assertEqual(record["offset"] % M.TENSOR_ALIGN, 0)
        self.assertEqual(meta["tensors"]["layers.5.attention.indexer.wk.weight"]["type"],
                         "IQ3_XXS")
        self.assertEqual(meta["tensors"]["layers.5.attention.indexer.wk.weight"]["op"], "raw")
        self.assertEqual(meta["tensors"]["layers.0.attention.wk.weight"]["op"],
                         "raw_rows_d128")

        self.assertEqual(len(meta["native_experts"]), len(plan.experts))
        for entry, layer in zip(meta["native_experts"], plan.experts):
            self.assertEqual(entry["ordinal"], layer.ordinal)
            self.assertEqual(entry["pack_layer"], layer.pack_layer)
            self.assertEqual(entry["w1_type"], layer.up_type)
            self.assertEqual(entry["w1_type_id"], layer.up_type_id)
            self.assertEqual(entry["w1_bytes"], layer.up_bytes)
            self.assertEqual(entry["w2_type"], layer.down_type)
            self.assertEqual(entry["w2_type_id"], layer.down_type_id)
            self.assertEqual(entry["w2_bytes"], layer.down_bytes)
            block_elems, block_bytes = M.BLOCK_GEOMETRY[layer.up_type]
            self.assertEqual(entry["w1_bytes"], (768 * 4096 // block_elems) * block_bytes)
            block_elems, block_bytes = M.BLOCK_GEOMETRY[layer.down_type]
            self.assertEqual(entry["w2_bytes"], (4096 * 768 // block_elems) * block_bytes)

        self.assertEqual(meta["tokenizer"]["mode"], "tekken")
        self.assertEqual(meta["tokenizer"]["version"], "v15")
        self.assertEqual(meta["tokenizer"]["vocab_size"], info["total"])
        self.assertEqual(meta["tokenizer"]["n_special_tokens"], info["n_special"])
        self.assertIsNone(meta["tokenizer"]["chat_template_source"])
        self.assertEqual(set(meta["tokenizer"]["sections"]), set(tok_sections))
        for name, data in tok_sections.items():
            record = meta["tokenizer"]["sections"][name]
            self.assertEqual(record["bytes"], len(data))
            self.assertEqual(record["sha256"], hashlib.sha256(data).hexdigest())

        self.assertEqual(meta["sources"][0]["path"], plan.gguf_path.name)
        self.assertEqual(meta["sources"][0]["size"], plan.gguf_path.stat().st_size)
        self.assertEqual(
            len(meta["sources"][0]["fingerprint_sha256_first_last_64mib_and_size"]), 64)
        self.assertEqual(meta["license"]["spdx"], "other")
        self.assertEqual(meta["license"]["name"],
                         "mistral-5-ecosystem-open-weight-license")

    def test_new_meta_with_vision(self):
        plan = self.make_plan()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        mmproj = Path(tmp.name) / "mmproj.gguf"
        mmproj.write_bytes(b"projector")
        plan.mmproj_path = mmproj
        plan.vision = types.SimpleNamespace(
            path=mmproj, bytes=3339257984, data_offset=26752,
            tensors=[{"name": "vision_encoder.ln_pre.weight", "source": "v.pre_ln.weight",
                      "shape": [2048], "source_type": "F32", "source_offset": 0,
                      "source_bytes": 8192, "bytes": 4096}],
            hparams=dict(M.MMPROJ_HPARAMS), metadata={"clip.projector_type": "pixtral"})
        info = _small_token_info()
        tok_sections = M.tokenizer_sections(info, None)
        offsets, gguf_bytes = self._aligned_offsets(plan)
        meta = M._new_meta(plan, offsets, gguf_bytes, "Vision Test", tok_sections, info, None)
        self.assertEqual(meta["vision"]["present"], True)
        self.assertEqual(meta["vision"]["packed"], True)
        self.assertEqual(meta["vision"]["section"], "vision/mmproj")
        self.assertEqual(meta["vision"]["bytes"], 3339257984)
        self.assertEqual(meta["vision"]["tensor_count"], 1)
        self.assertEqual(meta["vision"]["hparams"], M.MMPROJ_HPARAMS)
        self.assertEqual(meta["vision"]["tensors"]["vision_encoder.ln_pre.weight"]["source"], "v.pre_ln.weight")
        self.assertTrue(meta["gguf_kv"]["mistral5.vision.present"])
        self.assertTrue(meta["gguf_kv"]["mistral5.vision.packed"])
        self.assertEqual(meta["sources"][-1]["role"], "mmproj")
        self.assertEqual(meta["sources"][-1]["path"], "mmproj.gguf")
        self.assertEqual(meta["sources"][-1]["size"], mmproj.stat().st_size)

    def test_new_meta_with_chat_template_metadata(self):
        plan = self.make_plan()
        info = _small_token_info()
        template = "{{ messages }}"
        tok_sections = M.tokenizer_sections(info, template)
        self.assertEqual(tok_sections["tokenizer/chat_template.jinja"],
                         template.encode("utf-8"))
        offsets, gguf_bytes = self._aligned_offsets(plan)
        meta = M._new_meta(plan, offsets, gguf_bytes, "Templated",
                           tok_sections, info, template)
        self.assertEqual(meta["tokenizer"]["chat_template_source"],
                         "GGUF tokenizer.chat_template")
        record = meta["tokenizer"]["sections"]["tokenizer/chat_template.jinja"]
        self.assertEqual(record["bytes"], len(template.encode("utf-8")))
        self.assertEqual(record["sha256"],
                         hashlib.sha256(template.encode("utf-8")).hexdigest())
        self.assertEqual(meta["gguf_kv"]["tokenizer.chat_template"], template)

    def test_experts_layout_json_compact_offsets(self):
        plan = self.make_plan()
        layout = json.loads(M._experts_layout(plan))
        self.assertEqual(layout["version"], 2)
        self.assertEqual(layout["format"], "native_gguf_iq")
        self.assertEqual(layout["n_layers"], 28)
        self.assertEqual(layout["n_expert"], 512)
        self.assertEqual(layout["total_bytes"], plan.expert_total)
        self.assertEqual(layout["max_blob_bytes"], plan.max_expert_bytes)
        self.assertEqual(layout["blob_order"], ["w1", "w2"])
        self.assertEqual(len(layout["layers"]), 28)
        offset = 0
        for entry, layer in zip(layout["layers"], plan.experts):
            self.assertEqual(entry["ordinal"], layer.ordinal)
            self.assertEqual(entry["source_block"], layer.block)
            self.assertEqual(entry["pack_layer"], layer.pack_layer)
            self.assertEqual(entry["w1"], {
                "tensor": layer.up_name, "type": layer.up_type,
                "type_id": layer.up_type_id, "bytes": layer.up_bytes,
            })
            self.assertEqual(entry["w2"], {
                "tensor": layer.down_name, "type": layer.down_type,
                "type_id": layer.down_type_id, "bytes": layer.down_bytes,
            })
            self.assertEqual(entry["blob_bytes"], layer.blob_bytes)
            self.assertEqual(entry["blob_bytes"],
                             entry["w1"]["bytes"] + entry["w2"]["bytes"])
            self.assertEqual(entry["offset"], offset)
            self.assertEqual(entry["expert_offset_stride"], layer.blob_bytes)
            offset += entry["blob_bytes"] * layout["n_expert"]
        self.assertEqual(offset, layout["total_bytes"])


class MtpPlanTests(PlanFixtureBase):
    def _make_mtp_plan(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "source.gguf"
        mtp_path = Path(tmp.name) / "mtp.gguf"
        path.write_bytes(b"\0" * 36)
        mtp_path.write_bytes(b"\0" * 36)
        plan = object.__new__(M.Plan)
        plan.gguf_path = path
        plan.mtp_path = mtp_path
        plan.mtp = types.SimpleNamespace(path=mtp_path, metadata=_mtp_metadata(), data_start=0)
        plan.mtp_src = _mtp_tensors()
        plan.mtp_consumed = set()
        plan.mtp_expert = None
        plan.meta = _full_metadata()
        plan.blocks, plan.pattern = M.blocks_from_metadata(_blocks_metadata())
        plan.src = _source_tensors()
        plan.source = _one_file_source(path, plan.src)
        plan.tensors = []
        plan.by_name = {}
        plan.experts = []
        plan.consumed = set()
        plan._build()
        plan._build_mtp()
        plan._finish()
        return plan

    def test_mtp_mapping_metadata_layout_and_sources(self):
        plan = self._make_mtp_plan()
        self.assertEqual(len(plan.mtp_src), 29)
        self.assertEqual(len(plan.tensors), 1081)
        self.assertEqual(plan.mtp_expert.ordinal, 28)
        self.assertEqual(plan.mtp_expert.blob_bytes, 3342336)
        self.assertEqual(plan.max_expert_bytes, 3342336)
        self.assertEqual(plan.expert_total,
                         sum(e.blob_bytes for e in plan.experts) * 512 + 3342336 * 512)
        for name in ("mtp_linear.weight", "mtp_layers.0.attention.wq.weight",
                     "mtp_layers.0.attention.indexer.wk.weight",
                     "mtp_layers.0.routed_expert_down_proj.weight",
                     "mtp_layers.0.routed_expert_up_proj.weight",
                     "mtp_layers.0.shared_experts.w1.weight",
                     "mtp_layers.0.router_biases", "mtp_norm.weight"):
            self.assertIn(name, plan.by_name)
        self.assertEqual(plan.by_name["mtp_layers.0.attention.indexer.wk.weight"].type_name, "Q8_0")
        self.assertEqual(plan.by_name["mtp_layers.0.router_biases"].type_name, "F32")
        self.assertEqual(plan.by_name["mtp_layers.0.gate.weight"].type_name, "BF16")
        offsets, gguf_bytes = OutputMetadataTests._aligned_offsets(plan)
        info = _small_token_info()
        tok_sections = M.tokenizer_sections(info, None)
        meta = M._new_meta(plan, offsets, gguf_bytes, "MTP Test", tok_sections, info, None)
        self.assertEqual(meta["mtp"]["n_layers"], 1)
        self.assertEqual(meta["mtp"]["experts_layout_ordinal"], 28)
        self.assertEqual(meta["experts"]["format"], "mixed_native_iq_mxfp4")
        self.assertEqual(meta["experts"]["n_layers"], 29)
        self.assertEqual(meta["experts"]["mtp_layers"], [0])
        self.assertEqual(meta["experts"]["layer_blob_bytes"][-1], 3342336)
        self.assertEqual(meta["native_experts"][-1],
                         {"ordinal": 28, "format": "mxfp4_e2m1_ue8m0", "blob_bytes": 3342336})
        self.assertEqual(meta["native_experts"][0]["format"], "native_gguf_iq")
        self.assertEqual(len(meta["sources"]), 2)
        self.assertEqual(meta["sources"][1]["role"], "mtp")
        self.assertEqual(meta["sources"][1]["path"], "mtp.gguf")
        self.assertEqual(meta["gguf"]["tensor_count"], 1081)
        self.assertEqual(meta["gguf_kv"]["mistral5.moe.expert_format"], "mixed_native_iq_mxfp4")
        self.assertEqual(meta["gguf_kv"]["mistral5.moe.expert_layer_count"], 29)
        self.assertEqual(meta["gguf_kv"]["mistral5.mtp.experts_ordinal"], 28)
        self.assertEqual(meta["gguf_kv"]["mistral5.mtp.linear_tensor"], "mtp_linear.weight")
        rec = meta["tensors"]["mtp_linear.weight"]
        self.assertEqual(rec["source"], "blk.40.nextn.eh_proj.weight")
        self.assertEqual(rec["source_file"], "mtp")
        layout = json.loads(M._experts_layout(plan))
        self.assertEqual(layout["format"], "mixed_native_iq_mxfp4")
        self.assertEqual(layout["n_layers"], 29)
        self.assertEqual(layout["mtp_layers"], [0])
        self.assertEqual(layout["layers"][-1]["format"], "mxfp4_e2m1_ue8m0")
        self.assertEqual(layout["layers"][-1]["blob_bytes"], 3342336)
        self.assertEqual(layout["layers"][-1]["offset"],
                         sum(e.blob_bytes for e in plan.experts) * 512)

    def test_mxfp4_plane_reorder(self):
        qs = bytes([0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
                    0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef])
        raw = bytes([0x79]) + qs + bytes([0x80]) + bytes(reversed(qs))
        codes, scales = M._mxfp4_plane_bytes(raw, 2, 1)
        self.assertEqual(scales, bytes([0x79, 0x80]))
        self.assertEqual(codes[:16], bytes([0x20, 0x64, 0xa8, 0xec, 0x31, 0x75, 0xb9, 0xfd,
                                            0x31, 0x75, 0xb9, 0xfd, 0x20, 0x64, 0xa8, 0xec]))

    def test_mxfp4_plane_reorder_multiblock_rows(self):
        raw = bytearray()
        for row in range(2):
            for block in range(2):
                raw.append(0xa0 + row * 0x10 + block)
                high = (row * 3 + block) << 4
                raw.extend(high | index for index in range(16))
        codes, scales = M._mxfp4_plane_bytes(bytes(raw), 2, 2)
        self.assertEqual(scales, bytes([0xa0, 0xa1, 0xb0, 0xb1]))
        low = bytes([0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe])
        expected = b"".join(low + bytes([high] * 8) for high in (0x00, 0x11, 0x33, 0x44))
        self.assertEqual(codes, expected)

    def test_tensor_range_validation_rejects_short_file(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "short.gguf"
        path.write_bytes(b"\0" * 16)
        good = _tensor("good", [4], "F32")
        M._validate_tensor_ranges(path, 0, {"good": good}, "source")
        bad = _tensor("bad", [8], "F32")
        with self.assertRaises(M.ConvertError) as cm:
            M._validate_tensor_ranges(path, 0, {"bad": bad}, "MTP")
        self.assertIn("extends past", str(cm.exception))
        shifted = _tensor("shifted", [4], "F32")
        shifted.offset = 1
        with self.assertRaises(M.ConvertError):
            M._validate_tensor_ranges(path, 0, {"shifted": shifted}, "source")

    def test_mtp_rejects_wrong_metadata_and_missing_tensor(self):
        plan = object.__new__(M.Plan)
        plan.mtp_path = Path("/tmp/mtp.gguf")
        md = _mtp_metadata()
        md["nemochonk.nextn_predict_layers"] = 2
        plan.mtp = types.SimpleNamespace(path=plan.mtp_path, metadata=md)
        plan.meta = _full_metadata()
        plan.mtp_src = _mtp_tensors()
        plan.mtp_consumed = set()
        plan.mtp_expert = None
        plan.tensors = []
        plan.by_name = {}
        plan.consumed = set()
        with self.assertRaises(M.ConvertError):
            plan._build_mtp()
        for key, value in (("nemochonk.expert_weights_norm", False),
                           ("nemochonk.expert_gating_func", 1)):
            plan.mtp.metadata = _mtp_metadata()
            plan.mtp.metadata[key] = value
            with self.assertRaises(M.ConvertError) as cm:
                plan._build_mtp()
            self.assertIn(key, str(cm.exception))
        plan.mtp.metadata = _mtp_metadata()
        plan.mtp_src = _mtp_tensors()
        del plan.mtp_src["blk.40.attn_q.weight"]
        with self.assertRaises(M.ConvertError):
            plan._build_mtp()
        plan.mtp_src = _mtp_tensors()
        plan.mtp_src["blk.40.unexpected.weight"] = _tensor("blk.40.unexpected.weight", [4], "F32")
        with self.assertRaises(M.ConvertError):
            plan._build_mtp()
        plan.mtp_src = _mtp_tensors()
        plan.mtp_src["token_embd.weight"] = _tensor("token_embd.weight", [3072, 262144], "BF16")
        with self.assertRaises(M.ConvertError):
            plan._build_mtp()


def _gguf_value(value):
    if isinstance(value, bool):
        return 7, struct.pack("<?", value)
    if isinstance(value, int):
        return 10, struct.pack("<Q", value)
    if isinstance(value, float):
        return 12, struct.pack("<d", value)
    if isinstance(value, str):
        return 8, M5._gguf_str(value)
    kind = _gguf_value(value[0])[0]
    return 9, struct.pack("<IQ", kind, len(value)) + b"".join(_gguf_value(v)[1] for v in value)


def _write_gguf(path, metadata, tensors, data):
    """A GGUF of full-size tensors as a sparse file: `data` holds {tensor name: leading bytes}, the rest reads as zero."""
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata)))
    for key, value in metadata.items():
        kind, raw = _gguf_value(value)
        out += M5._gguf_str(key) + struct.pack("<I", kind) + raw
    at, offsets = 0, {}
    for t in tensors:
        offsets[t.name] = at
        shape = t.shape + [1] * (4 - len(t.shape))      # as Unsloth's files store every tensor
        out += M5._gguf_str(t.name) + struct.pack("<I4Q", 4, *shape)
        out += struct.pack("<IQ", t.type_id, at)
        at += (t.expected_bytes() + 31) // 32 * 32
    start = (len(out) + 31) // 32 * 32
    with open(path, "wb") as f:
        f.write(out)
        for name, offset in offsets.items():
            if name in data:
                f.seek(start + offset)
                f.write(data[name])
        f.truncate(start + at)


E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])


def _decode_gguf_mxfp4(raw, rows, cols):
    """llama.cpp's block: a scale exponent, then byte j holds value j (low nibble) and value j + 16 (high nibble)."""
    raw = np.frombuffer(raw, np.uint8)
    r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    block = (r * (cols // 32) + c // 32) * 17
    code = raw[block + 1 + c % 16] >> np.where(c % 32 < 16, 0, 4) & 15
    return E2M1[code] * 2.0 ** (raw[block].astype(int) - 127)


def _decode_pack_blob(blob):
    """The engine's blob (mistral5.py's layout table): w1 codes, w1 scales, w2 codes, w2 scales; even value low nibble."""
    blob = np.frombuffer(blob, np.uint8)
    out, at = [], 0
    for rows, cols in ((4096, 768), (768, 4096)):
        r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
        code = blob[at + r * (cols // 2) + c // 2] >> (c % 2) * 4 & 15
        at += rows * cols // 2
        out.append(E2M1[code] * 2.0 ** (blob[at + r * (cols // 32) + c // 32].astype(int) - 127))
        at += rows * cols // 32
    assert at == len(blob)
    return out


class SplitMxfp4Tests(unittest.TestCase):
    """Full-geometry sparse GGUF files opened through Plan itself; two experts per layer are read."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.info = _small_token_info()
        patcher = mock.patch.object(M, "tekken_info_from_metadata", return_value={**self.info, "total": 262144})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.rng = np.random.default_rng(5)

    def shard(self, i, n=2):
        return self.dir / f"model-{i:05d}-of-{n:05d}.gguf"

    def random_matrix(self, t, experts=2):
        raw = self.rng.integers(0, 256, t.expected_bytes() // 512 * experts, dtype=np.uint8)
        if t.type_name == "MXFP4":
            raw[::17] = self.rng.integers(110, 140, len(raw[::17]))
        return raw.tobytes()

    def write_split(self, expert_type="MXFP4", change=None):
        """Two shards cut inside the first MoE layer: its w1 matrix ends shard 1, its w2 matrix starts shard 2."""
        src = _source_tensors()
        if expert_type is not None:
            for name in src:
                if "_exps." in name:
                    src[name] = _tensor(name, src[name].shape, expert_type)
        tensors = list(src.values())
        cut = list(src).index("blk.3.ffn_down_exps.weight")
        parts = [tensors[:cut], tensors[cut:]]
        self.data = {name: self.random_matrix(src[name]) for name in (
            "blk.3.ffn_up_exps.weight", "blk.3.ffn_down_exps.weight",
            "blk.37.ffn_up_exps.weight", "blk.37.ffn_down_exps.weight")}
        metas = [{"split.no": i, "split.count": 2, "split.tensors.count": len(tensors)} for i in range(2)]
        if change is not None:
            change(metas, parts)
        _write_gguf(self.shard(1), {**_full_metadata(), **metas[0]}, parts[0], self.data)
        _write_gguf(self.shard(2), metas[1], parts[1], self.data)
        return src

    def write_mtp(self):
        tensors = _mtp_tensors()
        self.mtp_data = {name: self.random_matrix(tensors[name])
                         for name in ("blk.40.ffn_up_exps.weight", "blk.40.ffn_down_exps.weight")}
        path = self.dir / "mtp.gguf"
        _write_gguf(path, _mtp_metadata(), list(tensors.values()), self.mtp_data)
        return path

    @staticmethod
    def blobs(plan, size):
        """The blobs of the first two experts of every layer, in pack order."""
        with mock.patch.object(M, "EXPECTED_N_EXPERT", 2):
            data = b"".join(plan.experts_chunks())
        assert len(data) % (2 * size) == 0
        return [data[i:i + size] for i in range(0, len(data), size)]

    def meta(self, plan):
        offsets, gguf_bytes = OutputMetadataTests._aligned_offsets(plan)
        with mock.patch.object(M, "_fingerprint", return_value="x"):
            return M._new_meta(plan, offsets, gguf_bytes, "Split", {}, self.info, None)

    def test_split_mxfp4_expert_values(self):
        src = self.write_split()
        plan = M.Plan(self.shard(1), self.write_mtp())
        self.assertEqual({n: t.shape for n, t in plan.src.items()}, {n: t.shape for n, t in src.items()})
        self.assertEqual(plan.by_name["norm.weight"].shape, [3072])
        self.assertEqual(plan.by_name["mtp_linear.weight"].shape, [6144, 3072])
        self.assertEqual({e.blob_bytes for e in plan.experts}, {3342336})
        self.assertEqual(plan.expert_total, 29 * 512 * 3342336)
        blobs = self.blobs(plan, 3342336)
        self.assertEqual(len(blobs), 29 * 2)
        for ordinal, block, data in ((0, 3, self.data), (27, 37, self.data), (28, 40, self.mtp_data)):
            for expert in range(2):
                w1, w2 = _decode_pack_blob(blobs[ordinal * 2 + expert])
                for got, name, rows, cols in ((w1, "up", 4096, 768), (w2, "down", 768, 4096)):
                    raw = data[f"blk.{block}.ffn_{name}_exps.weight"]
                    per = rows * cols // 32 * 17
                    want = _decode_gguf_mxfp4(raw[expert * per:(expert + 1) * per], rows, cols)
                    self.assertTrue(np.array_equal(got, want), (ordinal, expert, name))
                    self.assertGreater(np.count_nonzero(got), got.size // 2)

    def test_split_mxfp4_metadata_is_the_uniform_pack(self):
        self.write_split()
        for mtp in (None, self.write_mtp()):
            with self.subTest(mtp=mtp is not None):
                plan = M.Plan(self.shard(1), mtp)
                layers = 28 + (mtp is not None)
                meta = self.meta(plan)
                self.assertNotIn("native_experts", meta)
                self.assertEqual(meta["experts"]["format"], "mxfp4_e2m1_ue8m0")
                self.assertEqual(meta["experts"]["blob_bytes"], 3342336)
                self.assertEqual(meta["experts"]["n_layers"], layers)
                self.assertEqual(meta["experts"]["layer_blob_bytes"], [3342336] * layers)
                self.assertEqual(meta["gguf_kv"]["mistral5.moe.expert_format"], "mxfp4_e2m1_ue8m0")
                self.assertEqual(meta["gguf_kv"]["mistral5.moe.expert_blob_bytes"], 3342336)
                self.assertEqual(meta["gguf_kv"]["mistral5.moe.expert_layer_count"], layers)
                self.assertEqual([s["path"] for s in meta["sources"]][:2], [self.shard(1).name, self.shard(2).name])
                self.assertEqual("mtp" in meta, mtp is not None)
                layout = json.loads(M._experts_layout(plan))
                self.assertEqual({e["format"] for e in layout["layers"]}, {"mxfp4_e2m1_ue8m0"})
                self.assertEqual([e["offset"] for e in layout["layers"]],
                                 [i * 512 * 3342336 for i in range(layers)])
                self.assertEqual({tuple(e["byte_order"]) for e in layout["layers"]}, {M5.EXPERT_FIELDS})

    def test_split_iq_route_keeps_source_bytes(self):
        self.write_split(expert_type=None)
        plan = M.Plan(self.shard(1))
        first = plan.experts[0]
        self.assertEqual((first.up_type, first.down_type), ("IQ3_XXS", "IQ2_XS"))
        up, down = (self.data[f"blk.3.ffn_{n}_exps.weight"] for n in ("up", "down"))
        with mock.patch.object(M, "EXPECTED_N_EXPERT", 2):
            got = b"".join(plan.experts_chunks())
        u, d = first.up_bytes, first.down_bytes
        self.assertEqual(got[:2 * (u + d)], up[:u] + down[:d] + up[u:] + down[d:])
        meta = self.meta(plan)
        self.assertEqual([e["format"] for e in meta["native_experts"]], ["native_gguf_iq"] * 28)
        self.assertEqual(meta["experts"]["format"], "native_gguf_iq")
        self.assertNotIn("blob_bytes", meta["experts"])
        self.assertEqual(meta["trunk"]["format"], "native_gguf_iq")

    def test_incomplete_or_inconsistent_shards_rejected(self):
        self.write_split()
        self.shard(2).unlink()
        with self.assertRaisesRegex(M.ConvertError, "missing model shards: .*model-00002-of-00002.gguf"):
            M.Plan(self.shard(1))

        def set_key(shard, key, value):
            return lambda metas, parts: metas[shard].__setitem__(key, value)

        def duplicate(metas, parts):
            parts[1][-1] = parts[0][0]

        for label, change, needle in (
                ("shard count", set_key(1, "split.count", 3), "shard 2 of 2"),
                ("shard number", set_key(1, "split.no", 0), "shard 2 of 2"),
                ("tensor total differs", set_key(1, "split.tensors.count", 9), "shard 2 of 2"),
                ("tensor lost", lambda metas, parts: parts[1].pop(), "split.tensors.count is"),
                ("duplicate", duplicate, "duplicate tensor token_embd.weight")):
            with self.subTest(label=label):
                self.write_split(change=change)
                with self.assertRaisesRegex(M.ConvertError, needle):
                    M.Plan(self.shard(1))

        self.write_split()
        renamed = self.dir / "renamed.gguf"
        self.shard(1).rename(renamed)
        with self.assertRaisesRegex(M.ConvertError, "shard 1 of 2"):
            M.Plan(renamed)

    def test_split_mixed_up_preserves_gguf_blocks(self):
        src = _source_tensors()
        up, down = ('blk.3.ffn_' + n + '_exps.weight' for n in ('up', 'down'))
        src[up] = _tensor(up, src[up].shape, 'MXFP4')
        tensors = list(src.values())
        cut = list(src).index(down)
        data = {name: self.random_matrix(src[name]) for name in (up, down)}
        for i, part in enumerate((tensors[:cut], tensors[cut:])):
            md = _full_metadata() if i == 0 else {}
            md.update({'split.no': i, 'split.count': 2, 'split.tensors.count': len(tensors)})
            _write_gguf(self.shard(i+1), md, part, data)
        try:
            plan = M.Plan(self.shard(1))
        except M.ConvertError as error:
            self.fail(f'mixed target projections rejected: {error}')
        self.assertFalse(plan.uniform_mxfp4)
        self.assertEqual(self.meta(plan)['native_experts'][0]['w1_type_id'], 39)
        first = plan.experts[0]
        with mock.patch.object(M, 'EXPECTED_N_EXPERT', 2):
            chunks = plan.experts_chunks()
            self.assertEqual(next(chunks), data[up][:first.up_bytes])
            self.assertEqual(next(chunks), data[down][:first.down_bytes])
            chunks.close()

    def test_mixed_target_expert_formats_rejected(self):
        for name in ("blk.3.ffn_up_exps.weight", "blk.3.ffn_down_exps.weight", "blk.37.ffn_down_exps.weight"):
            with self.subTest(iq_matrix=name):
                def one_iq(metas, parts):
                    for part in parts:
                        for i, t in enumerate(part):
                            if t.name == name:
                                part[i] = _tensor(name, t.shape, "IQ4_XS")
                self.write_split(change=one_iq)
                with self.assertRaisesRegex(M.ConvertError, "55 of 56 target expert matrices are MXFP4.*" + name):
                    M.Plan(self.shard(1))


class TokenizerContractTests(unittest.TestCase):
    def test_special_tokens_control_flags_and_derived_sections(self):
        specials = ("<unk>", "<s>", "</s>", "[INST]", "[THINK]", "[/THINK]", "[IMG]", "<pad>")
        md = _tokenizer_metadata(specials=specials, extra_raw=(b"ab", b"abc", b"bc"))
        info = M.tekken_info_from_metadata(md)
        b2u = _b2u()
        expected_control = {s: s not in {"[THINK]", "[/THINK]"} for s in specials}
        self.assertEqual(info["n_special"], len(specials))
        self.assertEqual(info["total"], len(specials) + 256 + 3)
        self.assertEqual([s["rank"] for s in info["special_tokens"]],
                         list(range(len(specials))))
        self.assertEqual([s["token_str"] for s in info["special_tokens"]], list(specials))
        for entry in info["special_tokens"]:
            self.assertEqual(entry["is_control"], expected_control[entry["token_str"]])
        self.assertEqual(info["special_ids"], {s: i for i, s in enumerate(specials)})

        sections = M.tokenizer_sections(info, None)
        self.assertEqual(set(sections), {
            "tokenizer/tekken.json", "tokenizer/vocab.json",
            "tokenizer/token_type.json", "tokenizer/tokenizer.json",
        })
        tekken = json.loads(sections["tokenizer/tekken.json"])
        self.assertEqual(tekken["config"]["version"], "v15")
        self.assertEqual(tekken["config"]["pattern"], tokmod.MISTRAL_PATTERN)
        self.assertEqual(tekken["config"]["default_num_special_tokens"], len(specials))
        self.assertEqual(tekken["config"]["default_vocab_size"], info["total"])
        self.assertEqual(tekken["config"]["num_vocab_tokens"], info["total"])
        self.assertEqual(tekken["special_tokens"], info["special_tokens"])
        ranks = [entry["rank"] for entry in tekken["vocab"]]
        self.assertEqual(ranks, list(range(info["total"] - len(specials))))
        for rank in range(256):
            self.assertEqual(
                base64.b64decode(tekken["vocab"][rank]["token_bytes"]), bytes([rank]))

        types = json.loads(sections["tokenizer/token_type.json"])
        self.assertEqual(len(types), info["total"])
        for i, special in enumerate(specials):
            self.assertEqual(types[i], 3 if expected_control[special] else 4)
        self.assertTrue(all(t == 1 for t in types[len(specials):]))

        vocab = json.loads(sections["tokenizer/vocab.json"])
        self.assertEqual(len(vocab), info["total"])
        for i, special in enumerate(specials):
            self.assertEqual(vocab[special], i)
        for b in (0, 1, 65, 255):
            self.assertEqual(vocab[b2u[b]], len(specials) + b)

        cfg = json.loads(sections["tokenizer/tokenizer.json"])
        self.assertEqual(cfg["model"], "tekken")
        self.assertEqual(cfg["pre"], "tekken")
        self.assertEqual(cfg["version"], "v15")
        self.assertEqual(cfg["vocab_size"], info["total"])
        self.assertEqual(cfg["n_special_tokens"], len(specials))
        self.assertEqual(cfg["pre_pattern"], tokmod.MISTRAL_PATTERN)
        self.assertEqual(cfg["unk_token_id"], 0)
        self.assertEqual(cfg["bos_token_id"], 1)
        self.assertEqual(cfg["eos_token_id"], 2)
        self.assertEqual(cfg["image_token_id"], 6)
        self.assertEqual(cfg["padding_token_id"], 7)

        tk = tokmod.TekkenTokenizer(info["raw"])
        self.assertEqual(tk.n_special, len(specials))
        self.assertEqual(tk.vocab_size, info["total"])
        self.assertEqual(tk.decode(tk.encode("abc")), "abc")
        self.assertEqual(tk.encode("[THINK]", parse_special=True), [4])
        self.assertEqual(tk.encode("[/THINK]", parse_special=True), [5])
        self.assertEqual(tk.encode("<s>", parse_special=True), [1])
        self.assertEqual(tk.decode([4], special_token_policy="keep"), "[THINK]")
        self.assertEqual(
            M.tekken_info_from_metadata(_tokenizer_metadata(
                specials=specials, extra_raw=(b"ab", b"abc", b"bc"), pre="tekken"))["special_ids"],
            info["special_ids"])

    def test_tokenizer_rejects_invalid_metadata(self):
        base = _tokenizer_metadata()
        cases = [
            ("wrong model", lambda md: md.update({"tokenizer.ggml.model": "llama"}), "gpt2"),
            ("wrong pretokenizer", lambda md: md.update({"tokenizer.ggml.pre": "other"}),
             "pretokenizer"),
            ("missing tokens", lambda md: md.pop("tokenizer.ggml.tokens"), "missing"),
            ("missing types", lambda md: md.pop("tokenizer.ggml.token_type"), "missing"),
            ("token/type length mismatch",
             lambda md: md["tokenizer.ggml.token_type"].pop(), "differ in length"),
            ("invalid special token type",
             lambda md: md["tokenizer.ggml.token_type"].__setitem__(0, 2),
             "unsupported token_type"),
            ("special type after regular token",
             lambda md: md["tokenizer.ggml.token_type"].__setitem__(
                 len(md["tokenizer.ggml.tokens"]) - 1, 3), "regular tokens"),
            ("no special prefix",
             lambda md: md.update({
                 "tokenizer.ggml.token_type": [1] * len(md["tokenizer.ggml.tokens"])}),
             "fewer than 256"),
            ("too few byte tokens",
             lambda md: md.update({
                 "tokenizer.ggml.tokens": md["tokenizer.ggml.tokens"][:-10],
                 "tokenizer.ggml.token_type": md["tokenizer.ggml.token_type"][:-10]}),
             "fewer than 256"),
            ("empty special token",
             lambda md: md["tokenizer.ggml.tokens"].__setitem__(0, ""), "non-empty"),
            ("non-string special token",
             lambda md: md["tokenizer.ggml.tokens"].__setitem__(0, 123), "non-empty"),
            ("duplicate special token",
             lambda md: md["tokenizer.ggml.tokens"].__setitem__(1, "<unk>"),
             "duplicate special"),
            ("byte tokens out of order",
             lambda md: (
                 md["tokenizer.ggml.tokens"].__setitem__(4, _b2u()[1]),
                 md["tokenizer.ggml.tokens"].__setitem__(5, _b2u()[0])),
             "byte token 0"),
            ("duplicate regular token bytes",
             lambda md: (
                 md["tokenizer.ggml.tokens"].append(md["tokenizer.ggml.tokens"][4]),
                 md["tokenizer.ggml.token_type"].append(1)),
             "duplicate token bytes"),
            ("token outside byte alphabet",
             lambda md: (
                 md["tokenizer.ggml.tokens"].append("\u20ac"),
                 md["tokenizer.ggml.token_type"].append(1)),
             "outside the byte alphabet"),
            ("non-string regular token",
             lambda md: (
                 md["tokenizer.ggml.tokens"].append(7),
                 md["tokenizer.ggml.token_type"].append(1)),
             "is not a string"),
        ]
        for label, mutate, needle in cases:
            with self.subTest(label=label):
                md = copy.deepcopy(base)
                mutate(md)
                with self.assertRaises(M.ConvertError) as cm:
                    M.tekken_info_from_metadata(md)
                self.assertIn(needle, str(cm.exception))

    def test_tokenizer_sections_reject_duplicate_vocab_key(self):
        info = M.tekken_info_from_metadata(_tokenizer_metadata(extra_raw=(b"<unk>",)))
        with self.assertRaises(M.ConvertError) as cm:
            M.tokenizer_sections(info, None)
        self.assertIn("duplicate byte-level key", str(cm.exception))

    def test_chat_template_metadata_kv_and_sections(self):
        md = _full_metadata()
        blocks, pattern = M.blocks_from_metadata(md)
        info = _small_token_info()
        kv_none = M.build_gguf_kv(md, blocks, pattern, info, None)
        self.assertNotIn("tokenizer.chat_template", kv_none)
        self.assertEqual(kv_none["tokenizer.ggml.model"], "tekken")
        self.assertEqual(kv_none["tokenizer.ggml.version"], "v15")
        self.assertEqual(kv_none["tokenizer.ggml.vocab_size"], info["total"])
        self.assertEqual(kv_none["tokenizer.ggml.n_special_tokens"], info["n_special"])
        self.assertEqual(kv_none["tokenizer.ggml.pretokenizer"], "tekken")
        self.assertEqual(kv_none["tokenizer.ggml.unk_token_id"], 0)
        self.assertEqual(kv_none["tokenizer.ggml.bos_token_id"], 1)
        self.assertEqual(kv_none["tokenizer.ggml.eos_token_id"], 2)
        template = "{{ messages }}"
        kv = M.build_gguf_kv(md, blocks, pattern, info, template)
        self.assertEqual(kv["tokenizer.chat_template"], template)
        sections_without = M.tokenizer_sections(info, None)
        sections_with = M.tokenizer_sections(info, template)
        self.assertNotIn("tokenizer/chat_template.jinja", sections_without)
        self.assertEqual(sections_with["tokenizer/chat_template.jinja"],
                         template.encode("utf-8"))
        for name in ("tokenizer/tekken.json", "tokenizer/vocab.json",
                     "tokenizer/token_type.json", "tokenizer/tokenizer.json"):
            self.assertEqual(sections_without[name], sections_with[name])

    def test_build_gguf_kv_full_layer_indices_and_minimal_metadata(self):
        md = _full_metadata()
        for key in ("general.name", "general.type", "general.license", "general.license.name",
                    "general.license.link", "general.sampling.temp",
                    "general.sampling.top_p", "general.sampling.min_p",
                    "general.sampling.top_k"):
            md.pop(key)
        blocks, pattern = M.blocks_from_metadata(md)
        info = _small_token_info()
        kv = M.build_gguf_kv(md, blocks, pattern, info, None)
        self.assertEqual(kv["general.architecture"], "mistral5")
        self.assertEqual(kv["general.name"], "NemoChonk Nano")
        self.assertEqual(kv["mistral5.block_count"], len(pattern))
        self.assertEqual(kv["mistral5.hybrid_layer_pattern"], pattern)
        self.assertEqual(kv["mistral5.gdp_layer_indices"],
                         [i for i, c in enumerate(pattern) if c == "M"])
        self.assertEqual(kv["mistral5.sparse_mqa_layer_indices"],
                         [i for i, c in enumerate(pattern) if c == "*"])
        self.assertEqual(kv["mistral5.moe_layer_indices"],
                         [i for i, c in enumerate(pattern) if c == "E"])
        self.assertEqual(kv["mistral5.moe_weight_layer_indices"],
                         [b.attn_sublayer for b in blocks if b.ffn_kind == "E"])
        self.assertEqual(kv["mistral5.dense_ffn_layer_indices"],
                         [i for i, c in enumerate(pattern) if c == "-"])
        self.assertEqual(kv["mistral5.moe.expert_format"], "native_gguf_iq")
        self.assertEqual(kv["mistral5.moe.experts_layout_version"], 2)
        self.assertEqual(kv["mistral5.moe.expert_layers_section"], "experts.layout")
        self.assertEqual(kv["mistral5.moe.expert_layer_count"], 28)
        self.assertEqual(kv["mistral5.norm_epsilon"], 1e-5)
        self.assertEqual(kv["mistral5.dsa.norm_epsilon"], 1e-6)
        self.assertEqual(kv["mistral5.gdp.qk_head_count"], 24)
        self.assertEqual(kv["mistral5.gdp.v_head_count"], 24)
        self.assertEqual(kv["mistral5.gdp.qk_head_dim"], 128)
        self.assertEqual(kv["mistral5.gdp.v_head_dim"], 64)
        self.assertEqual(kv["mistral5.gdp.conv_kernel_size"], 4)
        self.assertEqual(kv["mistral5.gdp.num_householder"], 3)
        self.assertEqual(kv["mistral5.gdp.decay_activation"], "softplus")
        self.assertEqual(kv["mistral5.gdp.decay_lower_bound"], "none")
        self.assertEqual(kv["mistral5.gdp.output_gate"], "mamba2")
        self.assertEqual(kv["mistral5.moe.expert_count"], 512)
        self.assertEqual(kv["mistral5.moe.expert_used_count"], 10)
        self.assertEqual(kv["mistral5.moe.shared_expert_count"], 1)
        self.assertEqual(kv["mistral5.moe.expert_feed_forward_length"], 4096)
        self.assertEqual(kv["mistral5.moe.expert_latent_dim"], 768)
        self.assertAlmostEqual(kv["mistral5.moe.routed_scale"], 3.16)
        self.assertEqual(kv["mistral5.moe.router_score"], "sigmoid")
        self.assertEqual(kv["mistral5.moe.router_renorm"], "normalized_sigmoid")
        self.assertEqual(kv["mistral5.moe.router_bias_space"], "score")
        self.assertTrue(kv["mistral5.moe.shortcut_pos1"])
        self.assertTrue(kv["mistral5.moe.latent_rms_norm"])
        self.assertEqual(kv["mistral5.attention.head_count"], 16)
        self.assertEqual(kv["mistral5.attention.head_count_kv"], 1)
        self.assertEqual(kv["mistral5.attention.head_dim"], 256)
        self.assertEqual(kv["mistral5.dsa.top_k"], 2048)
        self.assertEqual(kv["mistral5.dsa.n_heads"], 4)
        self.assertEqual(kv["mistral5.dsa.head_dim"], 128)
        self.assertEqual(kv["mistral5.wide_residual.num_streams"], 3)
        self.assertFalse(kv["mistral5.vision.present"])


class ConversionAccountingTests(PlanFixtureBase):
    def empty_plan(self):
        plan = self.make_plan()
        plan.token_info = _small_token_info()
        plan.meta.pop("tokenizer.chat_template", None)
        plan.tensors = []
        plan.experts = []
        plan.expert_total = 0
        plan.max_expert_bytes = 0
        plan.mtp_path = None
        plan.mtp_expert = None
        plan.tensor_chunks = lambda spec: iter(())
        plan.experts_chunks = lambda: iter(())
        return plan

    def test_competing_writer_keeps_its_pack(self):
        plan = self.empty_plan()
        out = plan.gguf_path.with_suffix('.halo')
        partial = Path(str(out) + '.partial')
        partial.write_bytes(b'other conversion')

        def publish_first():
            out.write_bytes(b'winner')
            return iter(())

        plan.experts_chunks = publish_first
        with mock.patch.object(M, 'Plan', return_value=plan), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(M.ConvertError, 'exists'):
                M.convert(plan.gguf_path, out)
        self.assertEqual(out.read_bytes(), b'winner')
        self.assertEqual(partial.read_bytes(), b'other conversion')
        self.assertEqual(set(out.parent.iterdir()), {out, partial, plan.gguf_path})

    def test_failed_verification_keeps_previous_pack(self):
        plan = self.empty_plan()
        out = plan.gguf_path.with_suffix('.halo')
        out.write_bytes(b'previous')
        with mock.patch.object(M, 'Plan', return_value=plan), redirect_stdout(io.StringIO()):
            with mock.patch.object(M, 'check_pack', return_value=1):
                with self.assertRaisesRegex(M.ConvertError, 'verification failed'):
                    M.convert(plan.gguf_path, out, force=True, verify=True)
            self.assertEqual(out.read_bytes(), b'previous')
            M.convert(plan.gguf_path, out, force=True, verify=True)
        self.assertTrue(model_file.ModelFile(str(out)).verify('meta'))
        self.assertEqual(set(out.parent.iterdir()), {out, plan.gguf_path})

    def test_convert_mmproj_writes_readable_vision_section(self):
        plan = self.empty_plan()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        mmproj = Path(tmp.name) / "mmproj.gguf"
        mmproj.write_bytes(b"source projector")
        plan.mmproj_path = mmproj
        kv = dict(M5.VISION_HYPER)
        name = "vision_encoder.ln_pre.weight"
        shape = [2048]
        payload = b"\x00\x3f" * 2048
        header = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kv))
        header += b"".join(M5._vision_kv_bytes(k, kind, value) for k, (kind, value) in kv.items())
        directory = (M5._gguf_str(name) + struct.pack("<I", len(shape)) +
                     struct.pack("<" + "Q" * len(shape), *shape) + struct.pack("<IQ", 30, 0))
        data_offset = (len(header) + len(directory) + 31) // 32 * 32
        head = header + directory + b"\0" * (data_offset - len(header) - len(directory))
        plan.vision = types.SimpleNamespace(
            path=mmproj, gg=types.SimpleNamespace(tensors=[1]), bytes=data_offset + len(payload),
            data_offset=data_offset, tensors=[{
                "name": name, "source": "v.pre_ln.weight", "shape": shape, "source_type": "BF16",
                "source_offset": 0, "source_bytes": len(payload), "bytes": len(payload), "offset": 0,
            }],
            hparams=dict(M.MMPROJ_HPARAMS),
            metadata={k: (list(v) if isinstance(v, tuple) else v) for k, (_, v) in kv.items()},
            chunks=lambda: iter((head, payload)))
        out = Path(tmp.name) / "pack.halo"

        def open_plan(gguf, mtp_source=None, mmproj_source=None):
            self.assertEqual(Path(gguf), plan.gguf_path)
            self.assertIsNone(mtp_source)
            self.assertEqual(Path(mmproj_source), mmproj)
            return plan

        with mock.patch.object(M, "Plan", side_effect=open_plan), redirect_stdout(io.StringIO()):
            returned = M.convert(plan.gguf_path, out, mmproj_source=mmproj)
        self.assertIs(returned, plan)
        pack = model_file.ModelFile(str(out))
        self.assertTrue(pack.verify("vision/mmproj"))
        section = pack.read("vision/mmproj")
        parsed_kv, tensors, parsed_data_offset = M5.parse_vision_gguf_head(section)
        self.assertIs(parsed_kv["clip.projector.gelu_tanh_approximate"], True)
        self.assertEqual(tensors, [{"name": name, "type_id": 30, "shape": shape, "offset": 0}])
        self.assertEqual(parsed_data_offset, data_offset)
        self.assertEqual(section[data_offset:], payload)
        meta = json.loads(pack.read("meta"))
        self.assertTrue(meta["vision"]["present"])
        self.assertEqual(meta["vision"]["bytes"], len(section))
        self.assertEqual(meta["vision"]["tensor_count"], 1)
        self.assertTrue(meta["gguf_kv"]["mistral5.vision.packed"])

    def test_dry_run_reports_compact_estimate_without_writing(self):
        plan = self.make_plan()
        info = _small_token_info()
        plan.token_info = info
        plan.meta.pop("tokenizer.chat_template", None)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name) / "pack.halo"
        buf = io.StringIO()
        with mock.patch.object(M, "Plan", return_value=plan), redirect_stdout(buf):
            returned = M.convert(plan.gguf_path, out, dry_run=True)
        self.assertIs(returned, plan)
        self.assertFalse(out.exists())
        self.assertFalse(Path(str(out) + ".partial").exists())
        gguf_len = sum(((-spec.nbytes) % M.TENSOR_ALIGN) + spec.nbytes
                       for spec in plan.tensors)
        output = buf.getvalue()
        self.assertIn(
            f"source: {plan.gguf_path} ({plan.gguf_path.stat().st_size:,} bytes, "
            f"{len(plan.src)} tensors)", output)
        self.assertIn(
            f"plan: {len(plan.tensors)} gguf tensors, {len(plan.experts)} expert layers "
            f"({plan.expert_total:,} bytes), max expert blob {plan.max_expert_bytes:,}",
            output)
        self.assertIn(
            f"dry run: gguf section {gguf_len:,} bytes, experts {plan.expert_total:,} bytes, "
            f"estimated pack {gguf_len + plan.expert_total:,} bytes", output)
        compact_bytes = sum(spec.nbytes for spec in plan.tensors)
        bf16_equivalent = 0
        for spec in plan.tensors:
            elements = 1
            for d in spec.shape:
                elements *= d
            bf16_equivalent += elements * 2
        self.assertLess(compact_bytes, bf16_equivalent)
        self.assertEqual(
            plan.expert_total,
            sum(plan.src[e.up_name].expected_bytes() +
                plan.src[e.down_name].expected_bytes() for e in plan.experts))

    def test_convert_rejects_existing_output_and_missing_directory(self):
        plan = self.make_plan()
        plan.token_info = _small_token_info()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        existing = Path(tmp.name) / "existing.halo"
        existing.write_bytes(b"keep")
        with mock.patch.object(M, "Plan", return_value=plan):
            with self.assertRaises(M.ConvertError) as cm:
                M.convert(plan.gguf_path, existing, dry_run=False)
        self.assertIn("exists", str(cm.exception))
        self.assertEqual(existing.read_bytes(), b"keep")

        missing = Path(tmp.name) / "missing" / "out.halo"
        buf = io.StringIO()
        with mock.patch.object(M, "Plan", return_value=plan), redirect_stdout(buf):
            with self.assertRaises(M.ConvertError) as cm:
                M.convert(plan.gguf_path, missing, dry_run=False)
        self.assertIn("output directory does not exist", str(cm.exception))
        self.assertFalse(missing.exists())
        self.assertFalse(Path(str(missing) + ".partial").exists())


if __name__ == "__main__":
    unittest.main()
