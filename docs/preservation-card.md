# Preservation card

A pack's card states its weights bit for bit and their distance from the BF16 parent. You get what an EXL3 release
gives you: an exact bits-per-weight number on the label, the per-tensor types behind it, and a quality curve across
sizes against a stated reference. Standing order 9 in the
[roadmap](roadmap.md#standing-orders-maintainer-2026-11-17-evening) (D1 as amended on 2026-12-10) requires one for every
recipe pack. Unsloth packs get one too and form the control series on the same chart.

The card is a JSON file published beside the pack (`<pack>.card.json`). You measure quality after you build the pack,
and writing those numbers into `meta` would change the pack's hashes, so the card lives outside it. The card binds to
the pack by the SHA-256 of its `meta`, `gguf`, `experts`, `experts.layout` and `dense.index` sections (the
directory entries the writer already stores, [model file](model-file.md#integrity)) and the file's size.

`tools/halo_card.py` writes, checks, re-measures and graphs cards. It leaves packs and the engine as they are.

## Where EXL3's precision comes from, and the GGUF equivalent

turboderp's EXL3 converter measures each layer's error at several bitrates and fills a bpw budget with the mix of
least error. The bpw on the label is total bits over parameters. GGUF types support the same method: the quant-lab
allocator picks a type per tensor, `llama-quantize --tensor-type-file` writes that mix, and you know the bpw to the
decimal. The kernels already decode each GGUF type a recipe would pick (`dq_dispatch` in
`src/kernels/cuda/iq_kernels.cu`, the MMQ instances in `src/prefill/mmq/instances/`), so no kernel changes.

## Bits per weight

`halo_card.py bpw PACK.halo` computes it from the pack alone: `meta.tensors` for every non-expert tensor,
and `experts.layout` (v5 or v7) with the widths in `gguf_kv` for the routed experts. The tool derives each tensor's bytes from
its type's block geometry (`tools/gguf_reader.py`) and refuses a pack whose stated bytes or expert blob sizes disagree.

| Line | Counts | Why it is separate |
|---|---|---|
| **body** (the headline) | attention (QSA), GDN (`ssm`), dense FFN, routed experts, shared expert, router, hyper-connections, norms | the decoder's weights: EXL3 also states bpw without the head |
| head | `token_embd`, `output` | EXL3 reports head bits on their own; recipes keep them high |
| ple | `per_layer_token_embd` and the `ple_*` tensors | the 11.5 GB n-gram table is read from storage, not the card |
| all_but_drafter | everything above | the size on disk, less the drafter |
| (drafter) | `mtp.*`, `nextn.*`, `dflash.*` tensors in `meta.tensors`; a sparse pack's `mtp/*` sections | left out of the totals: the sparse drafter is BF16 from the checkpoint whatever the quant. Tensors in `meta.tensors` get a `drafter` component row; the `mtp/*` sections sit outside the tensor table, so the tool lists their bytes under `drafter_sections` with no bpw |

A GDN layer names its projections `attn_qkv` and `attn_gate`; a layer that holds `ssm_*` tensors counts them as `ssm`.
Each component also lists its parameter share per type, so a body figure comes with its mix (for example, experts 61% IQ3_S and 39% IQ4_XS).

## The card

| Field | Holds |
|---|---|
| `card`, `version` | `"halo-preservation-card"`, `1` |
| `name` | the pack's `meta.name` |
| `pack` | the binding: `file_bytes` and the section hashes |
| `source` | `kind` (`unsloth` or `quant-lab`), `repo` (Hugging Face `org/name`), `revision` (the commit), and `files`: each source GGUF's name, size and the fingerprint `meta.sources` records |
| `recipe` | quant-lab cards only: tool and version, llama.cpp build, the `--tensor-type-file`'s SHA-256, the imatrix (SHA-256, corpus, chunks), the allocator's target |
| `ladder` | `target_bpw` and `tolerance` (0.02) for a ladder rung; null for the control |
| `bpw` | the lines above and every component with its types |
| `tensors` | each tensor's type, with the routed experts per layer and role |
| `base` | the KLD base's SHA-256 and, copied from the registry, its parent model, BF16 weights, corpus and the run that wrote it |
| `floor` | the base's self-check and floor, copied from the registry |
| `quality` | `reference`, `engine`, `vs_control` and `eval`, below |

`check PACK.halo CARD.json` fails (exit 1) on any of: a card written for another file; a type, tensor or bpw line that
differs from the pack; a type that is not a GGUF weight type the kernels read (NVFP4, F8_E4M3 and Q2_0 are Halocline
conversions); a pack whose `meta` shows a requantize (`dense_requant`, `checkpoint`, `conversions.compat_bf16`); a
source outside the allowlist; a rung more than 0.02 bpw from its target; a base that is not registered, or a floor that
differs from the registry; no quality block; a reference that was not scored in the base's batch shape.

## Sources

[`data/packs/sources.json`](../data/packs/sources.json) is the allowlist. The control lane is the `unsloth` org; the
recipe lane is the Phrourios org and only the repos listed, which mirror the maintainer's Hugging Face collection. A
listed repo is a maintainer change to that file. The check reads the file, not the network, so it runs offline and an
upload to the org does not verify by itself.

2026-12-10, later: the recipe lane is the `ttindall` account and its Halo Packs collection
(`ttindall/halo-packs-6b1973f30a5086e07b27e046`), not Phrourios. Phrourios holds experimental models, which serve only
on experimental branches such as `halo-cyber` and never get a card on `main`.

The engine still loads any pack. The allowlist decides whether a card verifies, so you can measure a local build
before you publish it.

## Ladders

A release is a fixed-bpw ladder, like an EXL3 release: 3.0, 3.5, 4.0 and 4.5 body bpw to start. GGUF types are discrete
(IQ3_XXS 3.06, IQ3_S 3.44, IQ4_XS 4.25, Q4_K 4.5 bpw), so each rung is a per-tensor mix that lands within 0.02 of its
target, and the card shows the exact figure. A best-pack-per-VRAM-tier listing is secondary and is drawn from the same
cards: the lowest-KLD rung whose `all_but_drafter` bytes, less the PLE table, fit the tier with the profile's KV.

## Measuring quality

Each number is against the parent's BF16, through a base registered in
[`data/packs/kld-bases.json`](../data/packs/kld-bases.json). One graph holds one parent: a card's KLD compares only with
cards that cite the same base. A pack of a fine-tuned parent needs a base written from that parent's BF16 first.

**The A3B floor.** Scored against its BF16 base, the BF16 GGUF itself reads back at KLD 0 in the base's batch shape and
at 0.0136 to 0.0162 with only the arithmetic changed (another batch shape, or the CPU's experts on the CPU), with about
4.5% of top-1 tokens flipped ([`a3b-bf16-same-weights`](../evals/2026-12-09/a3b-bf16-same-weights/); Q8 shows 0.0173 to
0.0180, [`a3b-q8kxl-same-weights`](../evals/2026-12-07/a3b-q8kxl-same-weights/)). The suspected cause, untested, is the
router: a small change in activations flips a token's expert choice. That floor belongs to the model. A quantized pack's
rounding changes the arithmetic too, so its score carries the same amplification, and users see that drift in the
output. The protocol removes the part the scorer adds:

1. **reference**: `llama-perplexity --kl-divergence` at the base writer's build, in the base's batch shape (for the A3B
   base, `fb8774a79`, `-b 8192 -ub 8192`, 16 sequences). `halo_card.py quality` refuses another build or shape. This
   is the number to compare with other engines and with Unsloth's published figures. `--n-cpu-moe` may differ to fit;
   the registry's self-check records what that costs (one top-1 flip in 4,080 positions at 40 against 10).
2. **engine**: `tools/ppl_gate.py`, 100 chunks, against the same base, through Halocline's decode path. Its `rows.tsv`
   hash goes in the card. This is the arm `remeasure` repeats.
3. **vs_control**: the engine rows paired position by position with the Unsloth pack's rows from the same build and
   placement: mean KLD difference, standard error, z. Both runs share the engine's arithmetic, so the pairing
   leaves the weights' difference. Claim a win over the control only where z clears 3. On this model the unpaired KLD
   of two near-lossless packs cannot rank them.
4. **floor**: the base's self-check and floor, copied from the registry, so each chart shows the band no pack goes
   under.

The floor matters at the top of the curve: UD-Q8_K_XL scores 0.0216 and UD-Q6_K_XL 0.0269 on the engine
([`a3b-q8kxl-kld`](../evals/2026-12-06/a3b-q8kxl-kld/), [`a3b-gdn-a3b-and-kld`](../evals/2026-12-04/a3b-gdn-a3b-and-kld/)),
0.005 to 0.013 above it. UD-IQ4_XS scores 0.0659, so the 3.0 to 4.5 ladder sits well above it.

## The graph

`halo_card.py graph CARD.json ... --out kld-vs-bpw.svg` draws mean (or p99) KLD against body bpw on a log scale: the
Unsloth packs as the control line, the recipe ladder as the second, and the BF16 floor as a band. Each point's tooltip
names the pack. `--arm reference` draws the llama.cpp arm instead of the engine's.

## Workflow

```sh
python3 tools/halo_card.py bpw PACK.halo
python3 tools/halo_card.py init PACK.halo --kind quant-lab --repo ttindall/NAME --revision COMMIT \
    --base ca42cdb0a114c9192e6f854279725ed74be09ea43d91fbdcf082574b2d70f641 --target-bpw 3.5 \
    --recipe recipe.json --out PACK.card.json
# reference: the pack's GGUF in the base's batch shape, at the base writer's build
llama-perplexity -m MODEL.gguf -f wiki.test.raw --kl-divergence-base BASE.kld --kl-divergence -c 512 \
    -b 8192 -ub 8192 -ngl 99 -fa on -ot per_layer_token_embd=CPU --n-cpu-moe N -t 16 > reference.txt
python3 tools/ppl_gate.py --model PACK.halo --base BASE.kld --out run --chunks 100
python3 tools/halo_card.py quality PACK.card.json --reference reference.txt --reference-args "-b 8192 -ub 8192 ..." \
    --engine run/rows.tsv --engine-build COMMIT --control unsloth-run/rows.tsv --control-card UNSLOTH.card.json \
    --eval evals/DATE/NAME
python3 tools/halo_card.py check PACK.halo PACK.card.json
```

Book GPU runs on the reference machine through Berth, as with other evals. Put the command, raw output and cards of a
release's measurements in `evals/<date>/<name>/`.

## Not done

- No card exists yet: the recipe lane in `sources.json` is empty until the first recipe pack is published.
- The server and console do not read cards; `halo_card.py` is the reader.
- No base for a fine-tuned parent (Blackweave) is registered.

2026-12-31: F8_E4M3 (GGUF type 44) is now a cardable weight type for MXFP8 packs. A block-32 MXFP8 `.weight` has a
`I8` (type 24) `.qscale_weight` companion with one UE8M0 byte per 32 values; `halo_card.py` folds the scale tensor's
bytes into the weight's bpw (33/32 = 1.03125 bytes per weight, 8.25 bpw) and lists only the `.weight` under `tensors`. An
unpaired `I8` tensor, or a scale whose shape/bytes are not one byte per 32 weight values, is refused. NVFP4 and Q2_0
stay excluded. The earlier exclusion of F8_E4M3 in the check list above is superseded for MXFP8 packs.
