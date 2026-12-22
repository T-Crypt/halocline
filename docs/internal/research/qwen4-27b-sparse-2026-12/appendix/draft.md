> **Unverified draft, 2026-12-22.** Kept as written, except for one private link and one private path. Read
> [the review](../README.md) first: it lists what the draft gets wrong.

# Qwen4-27B and Qwen4-Sparse: improvements and prep

As of December 22, 2026. Halocline `main` at 0.5.3 (`f0800af`), branch `feat/qwen4-27b-shape` at `49acb9f` (PR #167), llama.cpp at `a1798ca`.

**A Qwen4-27B release would probably be refused today, by the converter first and the loader second.** Both accept one exact shape, and the public evidence now points to a different one. The fix is small, needs no weights, and should come before any new kernel.

- **27B shape:** the best public evidence says a 14,336-wide FFN, no n-gram table, and an indexer key 256 wide. The repo predicts 17,408, a table, and 128.
- **27B branch:** it is a real start, but it conflicts with `main` in 10 files and none of it has run on a GPU.
- **Sparse decode:** each extra token in an A3B verify window costs 1.58 ms. Its expert bytes need 0.82 ms at most. That gap is the best speed target.
- **DFlash2 on A3B:** it does not pay everywhere at today’s window cost. By my arithmetic it loses to MTP on prose, ties or wins slightly on code, and wins on math.
- **Shared work:** the indexer, the hyper-connection reads, streamed int8 KV and the numerics serve both lines. They follow the release-day blockers.

## The first decision is yours

**Should the 27B path accept every shape the public code allows, instead of the one in `docs/qwen4-27b.md`?** I recommend yes.

- **It overrides your December 6 note** that the 27B ships with an n-gram table. The table would still load if it comes. It would stop being required.
- **What it costs:** a wider pack check and two or three more parity shapes in the first GPU session.
- **What it buys:** a release-day pack that either loads or names a truly new key, instead of failing on a width you could have allowed.

## How to read this

- **Measured** means a run in your repo, or a CPU check I ran on a clone. **Reported** means someone else’s number. **Estimated** means arithmetic, shown.
- **“Qwen4-Sparse” is not a public Qwen model name.** The only match I found is one community repo. I read it as your sparse path: Qwen4-35B-A3B (released), Qwen3.8-Flash-Next (stand-in) and Qwen4-Flash (named only).
- **I used the same boundaries as the roadmap:** one card, sm\_89, Linux x64, the Qwen4 family, no chat UI, and no lossy change without a flag and a measured cost.
- I built nothing, ran nothing on your machines, and changed nothing in the repo.

# Part 1: Qwen4-27B

## What is public today

**No official weights or config exist for Qwen4-27B or Qwen4-Flash.** Qwen’s Hugging Face page lists only Qwen4-35B-A3B and its FP8 build. The repos named “Qwen4-27B” are community merges, pruned A3B models or empty pages, so none of them is evidence of the shape.

| Date | Source | What it says |
| --- | --- | --- |
| Sep 22 | Apsara talk, as covered in the press | An open 27B is coming. Flash is named with no shape |
| Oct 19 | Intel’s vllm-xpu-kernels #22, cited in [llama.cpp #31072](https://github.com/ggml-org/llama.cpp/issues/31072) | Hidden 5,120, 4 streams, rank 640 on one card and 320 per card on two, FFN 14,336 read from tuning tables |
| Dec 3 | [transformers #51678](https://github.com/huggingface/transformers/pull/51678) | The dense `qwen4` class has no n-gram table. Default indexer is 16 heads by 256 |
| Dec 10 | Basalt issue #2188 | No table. Indexer width and FFN width listed as open, 14,336 against 17,408 |
| Dec 21 | llama.cpp `a1798ca` | Loads a dense Qwen4 as `qwen4exp`. With no table layers it writes no `ple.*` keys |
| Dec 22 | [vllm-ascend #27644](https://github.com/vllm-project/vllm-ascend/pull/27644) | “Dense Qwen4-27B has `hidden_size=5120` and `indexer_head_dim=256`.” Tested on simulated weights |
| Dec 22 | [vLLM #76682](https://github.com/vllm-project/vllm/pull/76682) | Plain SwiGLU with `gate_proj`, `up_proj`, `down_proj`. Tested on simulated weights |

**Read these as strong hints, not facts.** The two newest come from one author working with simulated weights. The transformers defaults are weaker still: the sparse class defaults also differ from the A3B that shipped.

**For Flash I found nothing beyond the name.** The candidate shapes in 0.5.3 are the right amount of prep.

## The parameter count favors 14,336

I counted parameters from the tensor list in `docs/qwen4-27b.md`. This is arithmetic, not a source.

| FFN | Rank | Total, no table, no MTP |
| --- | --- | --- |
| **14,336** | **640** | **27.2B** |
| 14,336 | 320 | 25.5B |
| 17,408 | 320 | 28.6B |
| 17,408 | 640 | 30.2B |

- **The naming rule holds on two known models.** The same count gives 35.0B for Qwen4-35B-A3B and 26.9B for Qwen3.8-27B. Both names leave out the table and the drafter.
- **Rank 640 adds 3.4B parameters** in the hyper-connections. A narrower FFN is how the total stays at 27B.
- **The maintainer's own notes agree.** They list FFN 14,336 and rank 640. `docs/qwen4-27b.md` in Halocline lists 17,408.

## Prediction check, and what breaks if it is wrong

| Key | Repo predicts | Best evidence now | Confidence | If the repo is wrong |
| --- | --- | --- | --- | --- |
| Layers, hidden, heads | 64, 5,120, 24/4 | Same | High | New kernels at a new width |
| GDN and QSA split | 48 and 16 | Same | High | Layer map and KV size change |
| FFN | 17,408 | 14,336 | Medium to high | Refused by converter and loader. Kernels take the width at run time |
| Rank | 640 | 640 | High | Refused. Rank 320 at width 5,120 has no parity test |
| Indexer | 4 × 128 | 256 wide, probably 16 heads | Medium | Refused. Keys double, prefill scoring grows 8 times |
| n-gram table | Present | Absent | Medium to high | Refused by the converter as a missing key |
| Output gate | Sigmoid | Sigmoid or SiLU both possible | Medium | Refused by name, which is right. Needs a kernel |
| Rotary dimensions | 64 | Not stated | Medium | Loads and answers wrong, since `meta.hpp` never reads the key |
| MTP | One layer | One layer, 4 drafts tested by Intel | Medium | No drafter on day one |

**The rotary row is the dangerous one.** Every other mismatch stops with a message. This one would only show up in KLD. Make the loader read `rope.dimension_count` and refuse anything but 64.

## What I proved on the CPU

I called `Qwen4Exp.check` from the converter with made-up metadata for each likely shape. No weights were involved.

| Metadata | Result on `main` |
| --- | --- |
| The predicted shape, with a table | Accepted |
| Same, with no table | Refused: `missing qwen4exp.embedding_length_per_layer_input` |
| FFN 14,336 | Refused: requires 17,408 |
| Rank 320 | Refused: requires 640 |
| Indexer 16 × 256 | Refused: requires 4 heads |
| 65 `compress_ratios`, as llama.cpp writes when the drafter is in the file | Refused: expects 64 |
| `block_count` 65 | Refused: at most 64 layers |

`tools/day0_config.py` agrees. I ran it on 16 combinations of those keys and only the exact predicted shape matched. The converter and day-0 tests I ran on `main` pass (103 tests, 4 skipped), so this is the intended behavior of a check that is too narrow.

**The last two rows matter on their own.** Qwen3.8-27B’s GGUF counts the drafter as a layer, and `gguf_qwen35.py` lowers the count to match. The `qwen4exp` converter has no such step.

## Gap list

### Closed

| Work | Where |
| --- | --- |
| Dense pack converts, `dense27b` synthetic shape, `--no-ple` | `main` (#176, #180, #201) |
| Pack with no table loads | `main` (#201) |
| Optional keys that differ are refused by name | `main` (#198, #199, #200) |
| Indexer kernels at 16 × 256, for Flash-Next widths | `main` (#203), test build only |
| Dense loader, dense FFN, 5,120-wide heads, QSA query group of 6, rank 640 reads | Branch |
| Dense MTP wiring, drafter head sizing fix, prefill buffer fix | Branch |
| GPU checklist and four new Q27 parity tests | Branch, never run |

### Open, by file

| File | What is missing | Needs weights? |
| --- | --- | --- |
| Ten conflicting files, `meta.hpp` first | Merge `main` into the branch. The no-table and 16 × 256 work exists only on `main` | No |
| `tools/convert/arch/qwen4exp.py` | Allow both FFN widths, both ranks, the indexer candidates, no table, and a drafter layer in the count | No |
| `src/models/qwen4exp/meta.hpp` | Same set in `shape_of` and `unsupported_geometry`. Read `rope.dimension_count` | No |
| `tools/day0_config.py` | List the 27B candidates, as 0.5.3 did for Flash | No |
| `qsa_select.cu`, `native_qsa_indexer.cu`, `qsa_dec_fused.cu` | Prove 16 × 256 with 4 KV heads and query groups of 6. Add 4 × 256, which neither kernel set covers | GPU only |
| `qsa_select.cu`, tensor-core scorer | 4 × 128 only. A 256-wide indexer falls back to the slow scorer in prefill | GPU only |
| `hc8_gr.cu`, `hc_read_ada.cu` | A fast read at 5,120 × 640. The branch uses the generic one | GPU only |
| `verify_kernels.cu:860` | The unrolled GDN kernel is 2,560 wide only | GPU only |
| `tools/longctx/profiles.json` | The 27B profile still describes Qwen3.8: `qwen35` path, no QSA floor, q4\_0, 262K | No |
| Q6\_K verify heads and proxies at 5,120 | Refused today, so a Q6\_K head takes the slower exact path | GPU only |

### What each stage can prove

- **On a CPU, now:** the merge, the pack checks, converter runs on tiny synthetic files, buffer sizes with `layout_check_test`, and `tools/verify.sh`.
- **On your 4090, now:** every parity test in the branch checklist, then a small synthetic pack end to end against llama.cpp. Use `--layers 8`, because a full synthetic F16 file is about 57 GiB and the branch notes say the host had 23 GB free.
- **Only with weights:** KLD, acceptance, real speed, long-context behavior, and the choice of tier.

## VRAM on 24 GB

**UD-Q4\_K\_XL should fit at 262,144 tokens with better KV than you serve today. UD-Q5\_K\_XL should not.** All figures here are estimates.

### Weights

The old sizes in the doc come from Qwen3.8-27B, which has no hyper-connections. Your engine keeps those matrices at 8 bits whatever the file says, so I priced them at 8.5 bits and the rest at Unsloth’s Qwen3.8 rate.

| Tier | Old figure | FFN 14,336 | FFN 17,408 |
| --- | --- | --- | --- |
| UD-Q4\_K\_XL | 17.7 GB | 19.3 GB (18.0 GiB) | 21.3 GB (19.8 GiB) |
| UD-Q5\_K\_XL | 21.0 GB | 22.2 GB (20.7 GiB) | 24.6 GB (22.9 GiB) |
| UD-Q6\_K\_XL | 25.3 GB | 26.0 GB, does not fit | 28.9 GB, does not fit |

As a cross-check, an NInfer community port reports 19.27 GB for the 14,336 shape with no table.

### Context state

| Item | At 262,144 | At 1,048,576 |
| --- | --- | --- |
| int8 KV, all 16 layers (2,112 B a cell) | 8.25 GiB | 33.0 GiB |
| q4\_0 KV (1,152 B a cell) | 4.5 GiB | 18.0 GiB |
| int8 KV streamed, 20,480-cell pool | 0.64 GiB VRAM, 8.25 GiB RAM | 0.64 GiB VRAM, 33 GiB RAM |
| Indexer keys, FP32, 128 wide | 0.5 GiB | 2.0 GiB |
| Indexer keys, FP32, 256 wide | 1.0 GiB | 4.0 GiB |

### Totals

I anchored on a measured run. Qwen3.8-27B at 262K with q4\_0 peaks at 23,458 MiB, which leaves 1.93 GiB for everything except weights and KV. That 1.93 GiB includes the prompt workspace that vision borrows.

| Profile, streamed int8 KV | Sum | Verdict |
| --- | --- | --- |
| Q4\_K\_XL, FFN 14,336, 262K, smallest pool | 18.0 + 1.93 + 0.64 + 1.0 = 21.6 GiB | Fits. A 65,536-cell pool brings it to about 23.0 |
| Q4\_K\_XL, FFN 17,408, 262K, smallest pool | 19.8 + 1.93 + 0.64 + 1.0 = 23.4 GiB | Too tight. Shrink the prompt chunk or the context |
| Q5\_K\_XL, FFN 14,336, 262K | 20.7 + 1.93 + 0.64 + 1.0 = 24.3 GiB | Does not fit |
| Q4\_K\_XL, FFN 14,336, 1M | 18.0 + 1.93 + 0.64 + 4.0 = 24.6 GiB | Fits only with smaller indexer keys |

- **n-gram table:** if one ships, it stays in RAM or on storage, as on the A3B. It changes RAM, not VRAM.
- **MTP:** one dense layer is included in the weight sizes above. Its KV is small if you keep the 32K ring.
- **Vision:** keep borrowing the prompt workspace, or use `--vision-weights on-demand` to save about 870 MiB of RAM.
- **Prefill scratch:** the branch notes about 2.3 GB for the dense FFN at 8,192-token chunks. Start at 2,048.

**Plan on streamed int8 as the default.** On Qwen3.8-27B, q4\_0 costs about 0.0011 mean KLD over K8V4 at every measured depth. QSA reads 2,048 cells a token, so streaming is cheap here in a way it is not on Qwen3.8.

[HiSparse](https://arxiv.org/abs/2608.07009) saw 6.7% of selected cells miss with an 8,192-cell cache. At that rate the 27B would move 4.6 MB a token, or about 0.2 ms at 25 GB/s. Your A3B run already showed streamed output is byte-identical once expert placement is pinned, and the 27B has no experts to pin.

## Speed to expect

**About 42 tokens/s with no drafter, before tuning (estimated).** The window reads about 18.4 GB, which is 18.3 ms at 1,008 GB/s. Your Qwen3.8 profile ran at 76% of that limit, which gives 24 ms.

- **Hyper-connection reads are 3.5 ms of that floor,** or 19%. No fast kernel exists at 5,120 × 640, so this is the first speed job.
- **The indexer adds about 1.1 ms a window** at 262K if it is 256 wide and FP32.
- **Depth should cost less than on Qwen3.8,** whose one-token window grew from 22.0 to 27.4 ms at 137K because it reads every cell.
- **`ffn-down` breaks at 4 and 5 rows** on Qwen3.8 (4.3 to 7.4 ms). The same kernel serves the 27B, so fix it once.

**A 16 × 256 indexer would hurt long prompts most.** Scoring work per layer is N² × 128 operations at 4 × 128 and N² × 1,024 at 16 × 256. For a 262K prompt over 16 layers that is 1.1 × 10¹⁵ operations, about 37 seconds at the 30 TFLOPS your notes give the current scorer. An FP16 tensor-core version at 179 TFLOPS would take about 6. It needs an exact check, covered below.

# Part 2: release-day runbook

Stop at the first failure. Nothing gets published without your approval.

**Have ready the night before:** about 120 GB free (BF16 near 55 GB, one quant and its pack near 40 GB, a KLD base near 13 GB), a built llama.cpp for the reference, and a merged branch with the GPU checklist green.

**Step 1. Header check.** Compare the real config and headers with every candidate. A new key stops the day here.

```sh
python3 tools/day0_config.py config.json --gguf SHARD.gguf
python3 tools/day0_formats.py SHARD.gguf
```

**Step 2. Read four keys by eye:** `rope.dimension_count`, `output_gate_type`, `indexer.head_count` with `indexer.key_length`, and `ple.eos_token_id` if a table exists.

**Step 3. Convert UD-Q4\_K\_XL, then check the pack.**

```sh
python3 tools/convert/convert.py --gguf SHARD.gguf --mmproj MMPROJ.gguf --mtp-source MTP_DIR --out PACK.halo
python3 tools/convert/verify_pack.py PACK.halo
python3 tools/model_file.py verify PACK.halo
```

**Step 4. Load.** Run `--gpu-plan` first and read the fits verdict. Then start at 8K context with `--spec 0` and send one short prompt.

**Step 5. Make the BF16 reference** from Unsloth’s BF16 file, with the settings your other bases use. Score it once more at another batch size to get the model’s own floor.

```sh
# -ngl: as many layers as fit; BF16 is about 55 GB
llama-perplexity -m BF16.gguf -f wikitext-2-raw/wiki.test.raw --kl-divergence-base q27-bf16-base.kld \
    -c 512 -b 8192 -ub 8192 --chunks 100 -ngl 16
```

**Step 6. KLD.** Score Halocline and llama.cpp on the same quant. A good result is level with llama.cpp and near the 0.0058 that Qwen3.8-27B gets.

```sh
python3 tools/ppl_gate.py --model PACK.halo --base q27-bf16-base.kld --t 3 --out kld-t3 -- --kv int8
python3 tools/ppl_gate.py --model PACK.halo --base q27-bf16-base.kld --t 8 --out kld-t8 -- --kv int8
python3 tools/ppl_gate.py --diff kld-t3/rows.tsv kld-t8/rows.tsv
```

**Step 7. Speed.** Run `halocline-bench` on `conv,struct,prose`, first with `--spec 0`, then with MTP. Record the window time by token count.

**Step 8. Identity.** Compare `--spec 0` with speculation, and one stream with several (`tools/batch_identity.py`). Issue #204 already shows dense output changing between runs with speculation on, so expect this to need care.

**Step 9. Long context.** The 512-token gate never reaches sparse selection, which starts past 2,051 cells. Run the `longctx` gates at 32K, 131K and 261K with streamed int8 against fully resident int8, then against q4\_0. Add 512K and 1M only after 262K passes.

**Step 10. Server checks.** Tool calls, sampling distribution, and `serve_soak.py`.

**Step 11. Publish decision.** Make the preservation card with `tools/halo_card.py`, read the model’s real license text, and decide.

**You can stop after step 8 for an early build.** Label it experimental, cap it at 32K, and hold the 262K claim until step 9.

# Part 3: Qwen4-Sparse

## Where an A3B window goes

Your December 5 kernel run is the best data in the repo: UD-Q6\_K\_XL, int8 KV, over 99% of expert reads already served from the card.

| Tokens in window | Before | With the fused read and Q8\_0 heads |
| --- | --- | --- |
| 1 | 6.73 ms | 6.14 ms |
| 2 | 8.60 | 7.70 |
| 3 | 10.32 | 9.28 |
| 4 | 12.02 | 10.87 |
| 5 | 13.47 | 12.45 |

Decode rose from 176, 212 and 162 tokens/s to 223, 273 and 205.

- **One token costs 6.14 ms and reads about 3.2 GB,** which takes 3.2 ms at full bandwidth. The window runs at 52% of the limit. Your dense model runs at 76%.
- **Each extra token costs 1.58 ms and reads at most 0.83 GB,** or 0.82 ms. Neighboring tokens often share experts, so the true need is lower. One study cites 44% to 48% sharing on [Qwen3-30B-A3B](https://arxiv.org/abs/2610.34440). I found no such measurement for Qwen4.
- **So about half of both numbers is not memory bandwidth.** It is launches, waits, and per-token work.

**What it is worth (estimated tokens/s):**

| Change | conv | struct | prose |
| --- | --- | --- | --- |
| Today | 223 | 273 | 205 |
| Extra token at 1.10 ms | 244 | 305 | 220 |
| First token 1.0 ms faster | 253 | 302 | 235 |
| Both | 277 | 340 | 253 |

The roadmap doc told you to find this cost first. The one-token figure already exists: 6.14 ms, or about 163 tokens/s with no drafter on Q6\_K\_XL.

## Ranked sparse work

### S1. Profile the window at forced widths

`ppl_gate.py --t N` forces the width, so it needs no new flag. Run T = 1, 2, 3, 5 and 8 with `--profile` on IQ4\_XS, Q6\_K\_XL and Q8\_K\_XL. Record the number of distinct experts per window as well. The November dense profile found its two kernel jobs this way.

- **Gate:** none, it is a measurement.
- **It decides** S2, S3 and S5. Do it first.

### S2. Give A3B the fused read-and-route kernel

`hc_fused_ada_supported()` returns true for Flash-Next only (`hc_fused_ada.cu:1169`). That kernel joins the hyper-connection read, the router and the activation quantizing in one launch. A3B runs them as separate launches in each of 40 layers.

- **Expected:** part of the 2.9 ms in the first token that bandwidth does not explain. The simpler `hc_read_ada` port saved 0.54 ms.
- **Also useful for the 27B:** template it on width and rank, and the same change gives you the 5,120 × 640 read.
- **Risk:** register and shared-memory limits at the new sizes.
- **Gate:** bitwise parity, unchanged Flash-Next SASS, greedy identity, ABBA speed.
- **First experiment:** build the A3B template and check that it fits, before wiring it in.

### S3. Cut the cost of each extra token

Grouping tokens by expert reads fewer bytes but can run at lower bandwidth. [The same study](https://arxiv.org/abs/2610.34440) found grouping only won from about 5 to 8 tokens in many setups. Your windows are mostly 2 to 4.

- **Look at** `dm_group` and the gate/up and down kernels in `dec_moe.cuh`, then the per-row GDN and QSA steps.
- **Expected:** 7% to 11% if an extra token drops to 1.10 ms.
- **Risk:** a new summing order changes output. Keep the current order per row.
- **First experiment:** time grouped against ungrouped at T = 2, 3 and 4 with recorded expert ids.

### S4. Run the multi-token Q8 CPU kernel on your own CPU

`use_q8_multi()` in `native_expert.cpp` requires AVX-512, but the comment says the rows only use AVX2. The i9-14900K has no AVX-512, so your machine never takes the faster path. A3B’s default pack is Q8\_K\_XL with 56% of expert slots on the card.

- **Measured on a 7950X3D:** 3% to 26% less time in the CPU pool, bitwise equal.
- **Expected:** about 5% on a four-slot window, if 32 of its 55 ms is CPU experts and the pool gains 9%. Less with one user.
- **Gate:** the existing `evals/2026-12-12/q8-pool` screen, run on the 14900K.
- **This is the cheapest speed item here.** It is one condition and one test run.

### S5. DFlash2, with a width cap

**I would not port it as a fixed 8-token block.** The [drafter card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) lists accepted length per dataset, so I priced it with your window times. I allowed 1 ms for drafting and overhead and extended the 1.58 ms slope to 8 tokens.

| Workload | Accepted at 8 | Tokens/s at 8 | Best width | Tokens/s there |
| --- | --- | --- | --- | --- |
| MT-Bench | 2.79 | 153 | 3 | 202 |
| HumanEval | 4.52 | 248 | 5 | 263 |
| MATH-500 | 5.02 | 276 | 6 | 283 |
| GSM8K | 5.54 | 304 | 7 | 306 |

Your MTP gives 205 on prose and 273 on structured text. The prompts differ, so this is a screen and not a result. One outside 4090 report has DFlash2 20% ahead of MTP in Strata at 128K, so your own run has the last word.

- **Your rule is 15% or more on two of three fixtures.** At today’s cost I expect a miss, unless your fixtures are math-heavy.
- **After S2 and S3 it looks different.** With an extra token at 1.10 ms, HumanEval reaches about 311 and GSM8K about 373.
- **Pick width from drafter confidence.** Your draft policy already does this for MTP.
- **A GGUF now exists:** Unsloth ships Q4\_K\_M and Q8\_0 versions in the A3B repo’s `MTP` folder, which suits your source rules.
- **Wait on DMTP.** The [paper](https://arxiv.org/abs/2611.37561) reports up to 28% more accepted tokens on Qwen3.6-35B-A3B, but it needs a trained adapter. The A3B checkpoint says its runtime is unfinished.
- **First experiment:** record hidden states on your three fixtures, run the drafter offline, and count accepted tokens at each width.

### S6. Make CPU and GPU experts agree

Issue #214 shows logits moving by up to 0.19 nat on Flash-Next, depending on which experts sit on the card. The code shows two concrete differences.

- **On IQ4\_XS and other K or IQ types, the block sizes differ.** The CPU rounds activations in blocks of 256 values (ggml’s `Q8_K`). The GPU uses blocks of 32 (`q8_1`). The CPU version is coarser. I think this is the main cause of #214, but nobody has tested it.
- **On Q8\_0 packs, the rounding rule differs.** The GPU divides by the scale and rounds half away from zero. The CPU multiplies by the inverse and rounds to nearest even. Your December 17 trace already records this.

What to do:

- **Test it offline first.** Take real activation rows, run one expert through both paths, then swap only the activation blocks. No engine change is needed.
- **Then give the CPU kernels the GPU’s activation format,** in `native_quant_act` and `native_quant_h`, and match the order of the float sums.
- **It can be done at speed.** [TwinCore](https://arxiv.org/abs/2612.28716) matched GPU logits exactly on A3B FP8 and kept 97.8% of normal hybrid throughput. In its audit, ordinary CPU math changed 234 of 364 greedy answers.
- **Do not expect better mean KLD on A3B Q8.** A run on your campaign branch scored 0.0217 with 94% of experts on the CPU and 0.0231 with 55%. The win is repeatable answers and a cleaner gate.
- **Risk:** smaller blocks need more scale multiplies, so the CPU kernels may slow down.
- **Gate:** the same prompt at three `--expert-cache` sizes gives identical rows.

### S7. KV and experts sharing VRAM

| Situation | What limits you | What to do |
| --- | --- | --- |
| IQ4\_XS up to 262K | Nothing, all experts fit | Leave it alone |
| Q8\_K\_XL at 262K | 56% of slots | Streaming int8 KV frees 2.4 GiB, room for about 760 more of the 10,240 experts |
| Q8\_K\_XL near 900K | 71 tokens/s at a 48% hit rate | Streaming matters most here |
| Several users | Each session’s KV evicts experts | Admission by expected throughput, not free memory |

- **At 900K, use streamed int8, not k8v4.** `options.cpp:131` refuses k8v4 with streaming, so that run kept about 9 GiB of cells and keys in VRAM. Your review estimated 105 to 120 tokens/s with streaming.
- **Watch the miss cost.** HiSparse measured 7 to 8 ms a token on a 78-layer model at eight users. A3B has 10 such layers.
- **For several users,** [BigRabbit](https://arxiv.org/abs/2612.22935) found the best batch on a 4090 was about 8 with Flash-Next, and that it shrinks as contexts grow. Its tests ran without speculative decoding, so refit it with your drafter on.
- **First experiment:** Q8\_K\_XL at 262K, 500K and 900K, streamed int8 with 20,480 and 65,536 cells. No code needed.

### S8. The indexer: smaller keys, fused selection

This is one job for three models.

- **Prefill at depth:** your notes attribute about 61 of 148.5 seconds to quadratic scoring at 900K. That is a two-point fit, so profile it first.
- **Decode:** FP32 keys cost A3B 0.33 ms a token at 262K. That is not worth touching. It grows to about 1.1 ms at 900K, and the 27B may pay that at 262K.
- **Keep it exact.** Score in FP16 with an FP32 sum, bound the error, and rescore only the blocks near the cutoff from FP32. Your family note already sketches this.
- **Do not simply store FP8 keys.** vLLM and SGLang do, and it changes which cells get picked.
- **Gate:** the same blocks as FP32 on every position of the depth corpus. One mismatch ends it.

### S9. A3B prompt experts

The fused prompt-expert kernels are hard-coded for Flash-Next’s 2,560 and 640. A3B takes the general path and still reads 11,500 to 12,200 tokens/s, your clearest lead. Profile a 16K prompt, and only port the kernel if experts take more than half the time.

Eleven open Bacongineer PRs (#209 to #220) also change prefill memory. Merge or close those first, or every prefill change will collide.

### S10. Flash-Next quality floor

Flash-Next sits at 0.082 KLD, the largest number in the family, and nobody knows how much of it can be removed. Score llama.cpp’s UD-IQ4\_XS against its own base at another batch size. If the floor is above 0.04, stop working on weights and look at routing.

## Ideas to leave alone

- **Dropping or pruning experts inside a draft window.** Several new papers do this. It changes the model’s output.
- **More CPU cores for the expert pool.** Your December 6 matrix covers it.
- **Another 4-bit KV format for A3B at 262K.** Speed there was 143 to 158 tokens/s across formats.
- **Predicting KV misses from the previous layer.** HiSparse tried it and saw no gain.

# Part 4: one order of work

## What carries over

| Work | 27B | A3B | Flash-Next or Flash |
| --- | --- | --- | --- |
| Shape checks that accept a family | Yes | No | Yes, for Flash |
| Hyper-connection reads by width and rank | 5,120 × 640 | 2,048 × 256 | Done at 2,560 × 320 |
| 256-wide indexer and tensor-core scorer | Likely | No | Possible |
| Smaller exact indexer keys | At 262K | Past 500K | Past 500K |
| Streamed int8 KV | Default | Q8 pack and long context | Yes |
| Exact Q8\_0 GDN gates | Yes | Yes | Yes |
| Width-independent output | Yes | Yes | Yes |
| Exact CPU experts, expert cache | No | Yes | Yes |
| DFlash2 loader | When a drafter exists | Yes | Yes |

## Ranked order

Size is S for small, M for medium, L for large.

| # | Work | Helps | Size | Gate | Cheapest first step |
| --- | --- | --- | --- | --- | --- |
| 1 | Merge `main` into the 27B branch | 27B | M | `tools/verify.sh`, layout tests, unchanged SASS for old shapes | Resolve `meta.hpp` first |
| 2 | Accept the candidate shapes, no table, drafter layer in the count | 27B, Flash | S | One test per shape, plus a wrong `top_k` still refused | Turn my seven metadata cases into tests |
| 3 | Read and check `rope.dimension_count` | All | S | A pack with another value is refused | One key in `validate_optional_keys` |
| 4 | First GPU session on synthetic packs | 27B | M | Branch checklist, then an 8-layer pack against llama.cpp | The seven existing parity binaries |
| 5 | A3B window profile at forced widths (S1) | Sparse | S | Measurement | `--t 1` and `--t 3` on Q6\_K\_XL |
| 6 | Multi-token Q8 CPU kernel on AVX2 (S4) | Sparse | S | Bitwise parity, pool screen | Run the screen on the 14900K |
| 7 | Hyper-connection kernels by width and rank (S2) | All | M to L | Bitwise parity, SASS, ABBA | Build both templates |
| 8 | CPU experts that match the GPU (S6) | Sparse | M | Same rows at three cache sizes | One expert through both paths on real rows |
| 9 | Streamed int8 as the 27B default, A3B at depth (S7) | All | S to M | Identical rows, then depth KLD | A3B Q8 at 262K, 500K and 900K |
| 10 | 256-wide tensor-core scorer (S8) | 27B, Flash | M | Same blocks as FP32 | Only if step 1 of the runbook shows 256 |
| 11 | Cheaper extra tokens (S3) | Sparse | M | Greedy identity, ABBA | Grouped against ungrouped timing |
| 12 | DFlash2 with a width cap (S5) | Sparse | L | 15% on two of three fixtures | Offline acceptance |
| 13 | Several users sharing VRAM (S7) | Sparse | L | Beats every fixed slot count | Sweep 1 to 8 slots |

**If the 27B lands before item 4 is done,** pause everything else and go straight to the runbook. Items 1 to 4 are the only ones that can make release day fail.

**What would change this order:**

- A real config with a 4 × 128 indexer drops item 10.
- If S1 shows the extra-token cost sits in GDN or QSA rather than experts, item 11 moves up and changes target.
- If 27B weights slip well into the new year, items 5 to 8 come before item 4.

# What I could not check

- **The papers, in full.** I read HiSparse’s evaluation and limits sections whole. For BigRabbit, TwinCore, DMTP and the expert-bytes study I had the relevant passages, not every page. arXiv downloads were limited.
- **The two newest vLLM pull requests** I read as descriptions only, not as code.
- **Anything on a GPU.** Every speed gain above is an estimate. The 27B sizes assume Unsloth quantizes it the way it did Qwen3.8-27B.
- **Your fixtures’ accepted length with DFlash2.** That one number decides item 12.

# Sources

**Halocline:** `docs/qwen4-27b.md` on both branches, `docs/longctx-gates.md`, `docs/precision/quality.md`, `docs/internal/research/qwen4-family-2026-12`, `docs/internal/research/qwen4-a3b-plans-2026-12`, and these evals:

- `2026-11-18/halocline-long-context` and `2026-11-19/halocline-dense-profile-fixed`
- `2026-12-05/a3b-e0-kernels` and `2026-12-05/a3b-q8kxl`
- `2026-12-07/a3b-q8kxl-same-weights` and `2026-12-09/a3b-kv-resident-identity`
- `2026-12-10/a3b-full-1m-deployment-validation` and `2026-12-12/q8-pool`
- `2026-12-09/campaign`, on its own branch

**Models:** [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Unsloth GGUF files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), [RadixArk DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).

**Papers:** [HiSparse](https://arxiv.org/abs/2608.07009), [BigRabbit](https://arxiv.org/abs/2612.22935), [TwinCore](https://arxiv.org/abs/2612.28716), [DMTP](https://arxiv.org/abs/2611.37561), [expert bytes and draft length](https://arxiv.org/abs/2610.34440).
