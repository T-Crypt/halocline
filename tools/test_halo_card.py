"""The preservation card's bit counts come from the pack, and a card that disagrees with its pack does not verify.

    python3 -m unittest tools.test_halo_card

The packs are synthetic: a meta tensor table and an experts.layout of a small qwen4exp shape, no tensor bytes. No GPU.
"""
import json
import tempfile
import unittest
from pathlib import Path

import tools.halo_card as hc
from tools.model_file import ModelFile, ModelWriter

N_EMBD, N_FF, N_EXPERT = 256, 512, 4
BASE = "ca42cdb0a114c9192e6f854279725ed74be09ea43d91fbdcf082574b2d70f641"
SOURCES = {"control": {"org": "unsloth", "repos": ["unsloth/Qwen4-35B-A3B-GGUF"]},
           "recipe": {"org": "ttindall", "collection": None, "repos": ["ttindall/test-pack"]}}


def tensor(type_name, shape):
    n = 1
    for d in shape:
        n *= d
    return {"type": type_name, "type_id": 0, "shape": shape, "bytes": hc.type_bytes(type_name, n), "offset": 0}


def mxfp8_tensors(rows=N_EMBD, cols=64):
    n = rows * cols
    return {
        "blk.1.attn_k.weight": {"type": "F8_E4M3", "type_id": 44, "shape": [rows, cols], "bytes": n, "offset": 0},
        "blk.1.attn_k.qscale_weight": {"type": "I8", "type_id": 24, "shape": [cols // 32, rows],
                                      "bytes": n // 32, "offset": 0},
    }


def write_pack(path, expert_types=("IQ3_XXS", "IQ3_XXS", "IQ4_XS"), attn="Q6_K", meta_extra=None,
               extra_tensors=None):
    tensors = {
        "token_embd.weight": tensor("Q8_0", [N_EMBD, 1024]),
        "output.weight": tensor("Q6_K", [N_EMBD, 1024]),
        "output_norm.weight": tensor("F32", [N_EMBD]),
        "per_layer_token_embd.weight": tensor("IQ4_NL", [128, 2048]),
        "blk.0.attn_qkv.weight": tensor("Q5_K", [N_EMBD, 768]),
        "blk.0.attn_gate.weight": tensor("Q5_K", [N_EMBD, 256]),
        "blk.0.ssm_out.weight": tensor("Q5_K", [256, N_EMBD]),
        "blk.0.ssm_a": tensor("F32", [16]),
        "blk.0.ssm_alpha.weight": tensor("BF16", [N_EMBD, 16]),
        "blk.1.attn_q.weight": tensor(attn, [N_EMBD, 512]),
        "blk.1.attn_output.weight": tensor(attn, [512, N_EMBD]),
        "blk.1.attn_norm.weight": tensor("F32", [N_EMBD]),
        "blk.0.ffn_gate_inp.weight": tensor("BF16", [N_EMBD, N_EXPERT]),
        "blk.1.ffn_gate_inp.weight": tensor("BF16", [N_EMBD, N_EXPERT]),
        "blk.0.ffn_up_shexp.weight": tensor("Q8_0", [N_EMBD, N_FF]),
        "blk.1.hc_attn_down.weight": tensor("BF16", [N_EMBD, 64]),
    }
    tensors.update(extra_tensors or {})
    kv = {"general.architecture": "qwen4exp", "qwen4exp.embedding_length": N_EMBD,
          "qwen4exp.expert_feed_forward_length": N_FF}
    meta = {"format": "halo", "version": 2, "name": "test pack", "gguf_kv": kv, "tensors": tensors,
            "conversions": {"compat_bf16": False, "tensors": []},
            "sources": [{"path": "test-00001-of-00001.gguf", "size": 1,
                         "fingerprint_sha256_first_last_64mib_and_size": "ab"}], **(meta_extra or {})}
    gu, up, d = (hc.type_bytes(t, N_EMBD * N_FF) for t in expert_types)
    ids = {v: k for k, v in hc.GGML_TYPES.items()}
    blob = gu + up + d
    layout = f"# experts v7: layer gu_type d_type offset blob_bytes up_type (n_expert {N_EXPERT}, total {2 * blob * N_EXPERT})\n"
    layout += "".join(f"{l} {ids[expert_types[0]]} {ids[expert_types[2]]} {l * blob * N_EXPERT} {blob} "
                      f"{ids[expert_types[1]]}\n" for l in range(2))
    w = ModelWriter(str(path))
    w.add_bytes("meta", json.dumps(meta).encode())
    w.add_bytes("experts.layout", layout.encode())
    w.add_bytes("mtp/dense", b"\0" * 4096)
    w.close()
    return ModelFile(str(path))


class Bpw(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.pack = write_pack(self.dir / "p.halo")

    def tearDown(self):
        self.tmp.cleanup()

    def test_components(self):
        b = hc.bpw(self.pack)
        c = b["components"]
        # IQ3_XXS 98 B / 256 = 3.0625 bpw for gate and up, IQ4_XS 4.25 for down: the mean of the three
        self.assertAlmostEqual(c["experts"]["bpw"], (3.0625 * 2 + 4.25) / 3, places=4)
        self.assertEqual(c["experts"]["params"], 2 * 3 * N_EXPERT * N_EMBD * N_FF)
        # the GDN layer's attn_qkv / attn_gate count as ssm; layer 1's attention as attn
        self.assertEqual(c["ssm"]["types"]["Q5_K"], N_EMBD * 768 + N_EMBD * 256 + 256 * N_EMBD)
        self.assertEqual(c["attn"]["bpw"], 6.5625)
        self.assertEqual(c["embed"]["bpw"], 8.5)
        self.assertEqual(c["ple"]["bpw"], 4.5)
        self.assertNotIn("other", c)
        body = sum(c[k]["bytes"] for k in hc.BODY if k in c) * 8 / sum(c[k]["params"] for k in hc.BODY if k in c)
        self.assertAlmostEqual(b["body"]["bpw"], body, places=4)
        self.assertEqual(b["tensors"]["blk.1.ffn_down_exps.weight"], "IQ4_XS")

    def test_mxfp8_weight_counts_scale_bytes(self):
        pack = write_pack(self.dir / "m.halo", extra_tensors=mxfp8_tensors())
        b = hc.bpw(pack)
        self.assertEqual(b["tensors"]["blk.1.attn_k.weight"], "F8_E4M3")
        self.assertNotIn("blk.1.attn_k.qscale_weight", b["tensors"])
        params = N_EMBD * 64
        self.assertEqual(b["components"]["attn"]["types"]["F8_E4M3"], params)
        self.assertEqual(b["components"]["attn"]["params"], 2 * N_EMBD * 512 + params)
        # two Q6_K tensors plus F8_E4M3 codes and their I8 UE8M0 scales (one byte per 32 values)
        want_bytes = 2 * hc.type_bytes("Q6_K", N_EMBD * 512) + params + params // 32
        self.assertEqual(b["components"]["attn"]["bytes"], want_bytes)
        self.assertEqual(b["components"]["attn"]["bpw"], round(8 * want_bytes / (2 * N_EMBD * 512 + params), 4))

    def test_unpaired_i8_scale_is_refused(self):
        extra = {"blk.1.attn_k.qscale_weight": mxfp8_tensors()["blk.1.attn_k.qscale_weight"]}
        pack = write_pack(self.dir / "bad.halo", extra_tensors=extra)
        with self.assertRaisesRegex(hc.CardError, "no paired F8_E4M3"):
            hc.bpw(pack)

    def test_mxfp8_bad_scale_shape_is_refused(self):
        extra = mxfp8_tensors()
        extra["blk.1.attn_k.qscale_weight"]["shape"] = [N_EMBD, 1]
        extra["blk.1.attn_k.qscale_weight"]["bytes"] = N_EMBD
        pack = write_pack(self.dir / "bad2.halo", extra_tensors=extra)
        with self.assertRaisesRegex(hc.CardError, "one UE8M0 byte per 32"):
            hc.bpw(pack)

    def test_drafter_sections_listed_not_counted(self):
        b = hc.bpw(self.pack)
        self.assertEqual(b["drafter_sections"], {"mtp/dense": 4096})
        self.assertNotIn("drafter", b["components"])

    def test_layout_widths_are_checked(self):
        kv_wrong = write_pack(self.dir / "q.halo")
        meta = json.loads(kv_wrong.read("meta"))
        meta["gguf_kv"]["qwen4exp.expert_feed_forward_length"] = 640
        w = ModelWriter(str(self.dir / "r.halo"))
        w.add_bytes("meta", json.dumps(meta).encode())
        w.add_bytes("experts.layout", kv_wrong.read("experts.layout"))
        w.close()
        with self.assertRaises(hc.CardError):
            hc.bpw(ModelFile(str(self.dir / "r.halo")))


class Check(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.bases = hc.load_json(hc.BASES)

    def tearDown(self):
        self.tmp.cleanup()

    def card(self, pack, kind="quant-lab", repo="ttindall/test-pack", target=None):
        out = self.dir / "card.json"
        args = ["init", pack.path, "--kind", kind, "--repo", repo, "--revision", "0" * 40, "--base", BASE,
                "--out", str(out)]
        if kind == "quant-lab":
            recipe = self.dir / "recipe.json"
            recipe.write_text(json.dumps({"tool": "quant-lab", "version": "0.1"}))
            args += ["--recipe", str(recipe)]
        if target is not None:
            args += ["--target-bpw", str(target)]
        self.assertEqual(hc.main(args), 0)
        card = json.loads(out.read_text())
        card["quality"] = {"reference": {"args": "-b 8192 -ub 8192"}, "engine": {"mean_kld": 0.05}}
        return card

    def test_good_card_verifies(self):
        pack = write_pack(self.dir / "p.halo")
        self.assertEqual(hc.check(pack, self.card(pack), SOURCES, self.bases), [])

    def test_card_for_another_pack_fails(self):
        pack = write_pack(self.dir / "p.halo")
        card = self.card(pack)
        other = write_pack(self.dir / "o.halo", attn="Q4_K")
        bad = hc.check(other, card, SOURCES, self.bases)
        self.assertTrue(any(b.startswith("pack:") for b in bad))
        self.assertTrue(any(b.startswith("tensors:") for b in bad))
        self.assertTrue(any(b.startswith("bpw.body") for b in bad))

    def test_source_outside_the_allowlist_fails(self):
        pack = write_pack(self.dir / "p.halo")
        bad = hc.check(pack, self.card(pack, repo="someone/else"), SOURCES, self.bases)
        self.assertTrue(any("ttindall org" in b for b in bad))
        bad = hc.check(pack, self.card(pack, repo="ttindall/unlisted"), SOURCES, self.bases)
        self.assertTrue(any("not in" in b for b in bad))

    def test_experimental_org_fails_on_main(self):
        # Phrourios holds the maintainer's experimental models: they serve only on experimental branches, so a card
        # naming one does not verify against main's allowlist (2026-12-10)
        pack = write_pack(self.dir / "p.halo")
        real = hc.load_json(hc.SOURCES)
        self.assertEqual(real["recipe"]["org"], "ttindall")
        bad = hc.check(pack, self.card(pack, repo="Phrourios/anything"), real, self.bases)
        self.assertTrue(any("ttindall org" in b for b in bad))

    def test_mxfp8_pack_cards(self):
        pack = write_pack(self.dir / "m.halo", extra_tensors=mxfp8_tensors())
        self.assertEqual(hc.check(pack, self.card(pack), SOURCES, self.bases), [])

    def test_requantized_pack_fails_d1(self):
        pack = write_pack(self.dir / "p.halo", meta_extra={"dense_requant": {"to": "Q6_K"}})
        bad = hc.check(pack, self.card(pack), SOURCES, self.bases)
        self.assertTrue(any("dense_requant" in b for b in bad))

    def test_ladder_tolerance(self):
        pack = write_pack(self.dir / "p.halo")
        body = hc.bpw(pack)["body"]["bpw"]
        self.assertEqual(hc.check(pack, self.card(pack, target=round(body, 2)), SOURCES, self.bases), [])
        bad = hc.check(pack, self.card(pack, target=round(body + 0.1, 2)), SOURCES, self.bases)
        self.assertTrue(any(b.startswith("ladder:") for b in bad))

    def test_reference_off_the_base_batch_shape_fails(self):
        pack = write_pack(self.dir / "p.halo")
        card = self.card(pack)
        card["quality"]["reference"]["args"] = "-b 2048 -ub 2048"
        self.assertIn("quality.reference: not scored in the base's batch shape",
                      hc.check(pack, card, SOURCES, self.bases))


class Rows(unittest.TestCase):
    def test_paired_difference(self):
        a = {(0, i): (2.0, 2.0, 0.02 + 0.001 * (i % 3), 1) for i in range(300)}
        b = {(0, i): (2.0, 2.0, 0.01 + 0.001 * (i % 3), 1) for i in range(300)}
        p = hc.paired(a, b)
        self.assertEqual(p["rows"], 300)
        self.assertAlmostEqual(p["mean_dkld"], 0.01, places=6)
        self.assertEqual(p["se"], 0.0)

    def test_llama_perplexity_parse(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "l.txt"
            f.write_text("kl_divergence: computing over 20 chunks, n_ctx=512, batch_size=8192, n_seq=16\n"
                         "Mean    KLD:   0.013585 ±   0.000587\nMedian  KLD:   0.003918\n"
                         "99.0%   KLD:   0.170000\nSame top p: 95.490 ± 0.291 %\n")
            r = hc.read_llama_perplexity(str(f))
        self.assertEqual((r["chunks"], r["batch_size"], r["n_seq"]), (20, 8192, 16))
        self.assertEqual((r["mean_kld"], r["kld_se"], r["p99_kld"], r["same_top1"]), (0.013585, 0.000587, 0.17, 95.49))

    def test_batch_shape(self):
        self.assertEqual(hc.batch_of("-ngl 99 -b 8192 -ub 8192 -c 512"), "-b 8192 -ub 8192")
        self.assertEqual(hc.batch_of("-ngl 99"), "-b 2048 -ub 512")


class Graph(unittest.TestCase):
    def test_one_parent_per_graph(self):
        def card(kind, bpw, kld, base=BASE):
            return {"name": f"{kind} {bpw}", "source": {"kind": kind}, "bpw": {"body": {"bpw": bpw}},
                    "base": {"sha256": base, "parent": "Qwen/Qwen4-35B-A3B"},
                    "floor": {"floor": hc.load_json(hc.BASES)[BASE]["floor"]},
                    "quality": {"engine": {"mean_kld": kld, "p99_kld": kld * 10}}}
        cards = [card("unsloth", 4.3, 0.066), card("unsloth", 6.6, 0.027), card("quant-lab", 3.0, 0.11),
                 card("quant-lab", 4.0, 0.06)]
        svg = hc.svg_graph(cards, "mean_kld", "engine")
        self.assertIn("Unsloth (control)", svg)
        self.assertIn("BF16 floor", svg)
        self.assertEqual(svg.count("<circle"), 4)
        with self.assertRaises(hc.CardError):
            hc.svg_graph(cards + [card("quant-lab", 3.5, 0.08, base="0" * 64)], "mean_kld", "engine")


if __name__ == "__main__":
    unittest.main()
