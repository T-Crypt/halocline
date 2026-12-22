# Qwen4-27B and the sparse path: review of the 2026-12-22 round

Review of [the draft](appendix/draft.md), checked on 2026-12-22 against `main` at `f0800af`, PR #167 at `49acb9f`, the
headers of the shipped packs and the cited pull requests. No GPU run backs this page. Speed gains quoted from the draft
are its estimates.

## Verdict

The main finding holds. On `main`, the converter refuses every 27B shape except the predicted one, and the best public
evidence points to a different one. Accept all the candidate values.

The draft's order of work holds too, with two changes. The first GPU session (item 4) is mostly done. The converter gap
for a source with a drafter layer is smaller than the draft says.

## What the draft gets wrong

| Draft | What the repo shows |
| --- | --- |
| None of the 27B branch has run on a GPU | It has. PR #167 records the checklist passing on the RTX 4090 on 2026-12-19, and a 64-layer synthetic pack that converts, loads and decodes 4 tokens on 2026-12-20 |
| The `qwen4exp` converter has no step that lowers `block_count` for a drafter layer | `unfuse()` in `tools/convert/arch/qwen4exp.py` does that before `check()` runs. The draft called `check()` alone. The real gap: the per-layer arrays keep 65 entries, and `check()` refused them |
| Ten conflicting files are the merge work | Two more spots merge with no conflict and break the 27B. `mtp_router_refusal` refuses a drafter with 0 experts, and `q6k_head_mmvq` sends width 5,120 to the generic path, past the kernel the branch adds |
| Only the rotary dimension fails without a message | `rope.dimension_sections` and `attention.layer_norm_rms_epsilon` have the same problem. The kernels use 11/11/10 and 1e-6, and nothing read either key |
| vllm-ascend #27644 and vLLM #76682 are the newest evidence for the shape | Both were closed without a merge on 2026-12-22, about five hours after they opened. Both used simulated weights. Treat the 256-wide indexer as a candidate, not a finding |
| Runbook step 4 starts with `--spec 0` | That works with `--serve`. `halocline generate` refuses it and needs `--spec 2` or more |

## What holds

- **Shape refusals.** `DENSE_27B_GEOMETRY` takes FFN 17,408, rank 640 and a table only.
- **Parameter count.** A separate count from the tensor list gives 27.1B at FFN 14,336 and rank 640, 25.4B at rank 320,
  and 30.1B at FFN 17,408 and rank 640 (*arithmetic*, 16 x 256 indexer).
- **A3B window times.** `evals/2026-12-05/a3b-e0-kernels` has 6.73, 8.60 and 10.32 ms on main at T = 1, 2 and 3, and
  6.14, 7.70 and 9.28 ms with all changes.
- **`hc_fused_ada_supported()`** is true for Flash-Next only.
- **The tensor-core scorer** takes a 4 x 128 indexer only. A 16 x 256 indexer uses the warp kernel.
- **The Q8_0 multi-token CPU rows** use AVX2 but run on AVX-512 hosts only.
- **The papers.** All five arXiv ids exist and carry the names the draft gives them. Their contents were not checked again.

## One open question closed

`docs/qwen4-27b.md` says no shipped pack's `ple.eos_token_id` had been read. The two Flash-Next packs and the two A3B
Q6_K packs on the reference machine carry 248044, the compiled value. They also carry `rope.dimension_count` 64, sections
11/11/10/0 and epsilon 1e-6, so the new checks refuse none of them.

## Status of the ranked work

| # | Work | State on 2026-12-22 |
| --- | --- | --- |
| 1 | Merge `main` into the 27B branch | In review on PR #167. Needs a new card run |
| 2 | Accept the candidate shapes | Converter and `day0_config.py` in review. The loader follows on the 27B branch |
| 3 | Check `rope.dimension_count` | In review, with the sections and the epsilon |
| 4 | First GPU session on synthetic packs | Done for the predicted shape (PR #167). Open: FFN 14,336, rank 320, a 16 x 256 indexer with 4 KV heads, and a compare against llama.cpp |
| 5 | A3B window profile at forced widths | Waits for the card |
| 6 | Q8_0 multi-token CPU rows on AVX2 | Code ready. Waits for the speed screen on the i9-14900K |
| 7 to 13 | Kernels, exact CPU experts, streaming, DFlash2, several users | Not started. Items 7, 11 and 12 depend on item 5 |

A 4 x 256 indexer stays refused, because no kernel set covers it.
