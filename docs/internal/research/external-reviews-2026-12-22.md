# Three external reviews of 0.5.3, 2026-12-22: verdicts and the work they lead to

Three outside texts came in on one day: a feature comparison with upstream Basalt (A), a hardware-ceiling plan in seven
pillars (B) and a repository review (C). Each claim was checked against `main` at `f0800af` or a run in `evals/`.
None of the three authors ran the engine.

## Verdict

Review C sets the order: make output repeatable first, then make it faster. Today's run backs it
([expert-split-kld](../../../evals/2026-12-22/expert-split-kld/README.md)). Moving experts from the GPU to the CPU
leaves mean KLD unchanged and changes the top token on 3.4% to 5.5% of rows. No new expert cache or residency work
starts before that is fixed or bounded.

## Review C: repository review

| Point | Verdict | What happens |
|---|---|---|
| Expert placement changes the logits | **True, and wider than #214 reports.** Leading suspect, from reading the code and not proven: for i-quant experts the CPU rounds activations as `Q8_K`, one scale per 256 values (`src/kernels/cpu/native_expert.cpp:140`), and the GPU as `q8_1`, one per 32 (`src/kernels/cuda/iq_kernels.cu`). For Q8_0 experts both use 32, but the two round differently (`docs/precision/quality.md`) | #214, first |
| Drafting can change greedy output between runs | **True** (#204). `DraftPolicy` picks a window from measured round times (`include/halo/spec/draft_policy.hpp`), and a window's width can change rounding | #204: a mode with fixed windows, and a repeat test |
| Correctness and speed need separate gates | **Right.** `greedy_identity.py` compared two builds only | #231 compares one build with drafts on and off, and a restored read with a full one |
| An FP32 or FP64 reference on the pack's own weights | **Right and unbuilt** | #42 and #43, after #214 |
| Intervals must account for correlated rows | **Mostly done.** `ppl_gate.py` prints per-window intervals and a block bootstrap (#84). `tools/longctx/metrics.py` and a few older pages still need it | #42 |
| Dense decode does not beat NInfer everywhere | **True.** Prose is 10% to 13% slower at 262K. The README makes no such claim | the bar in the roadmap stays unmet |
| 1M context is not validated | **True, and the model pages say so:** served at 262,144 | #79 |
| A default API key does not stop a request without it | **True.** `serve/server.py:350`. It was a deliberate choice for 0.5.x | the maintainer decides |
| A GPU runner for the full gates | **Right.** GPU gates run by hand under a lease | needs a runner that public pull requests cannot reach |
| One maintainer, and inherited code with no upstream | **True.** `LIFTS.md` records what was read and taken | keep reading upstream fixes per release |
| Windows or WSL2 differences | Not relevant to the reference machine, which runs Arch Linux | none |

## Review B: seven pillars

| Pillar | Verdict |
|---|---|
| 1. Pin hot buffers in L2, fuse the layer spine | Partly there: `k_mid_ada` and `k_hc_ada` are fused persistent kernels. Changing the prompt kernel's block order won nothing (`evals/2026-11-17/halocline-prompt-l2`). A small L2 prefetch in the draft gave +2.7% on prose (`evals/2026-12-05/draft-prefetch-ab`) |
| 2. "Activations stay in FP16" | **False on the sparse path.** Experts take `q8_1` activations on the GPU, and the published KLD includes that |
| 2. 16 rows cost what 1 row costs | **False.** A dense 27B window took 22.0 ms at 1 row and 32.0 ms at 6 (`evals/2026-11-19/halocline-dense-profile-fixed`) |
| 3. Pin the pool to 8 P-cores | **Slower here:** -1.7% on struct, -7.6% with a small cache (`evals/2026-12-06/pcie-frac-cpu-matrix`) |
| 3. Prefetch cold experts over idle PCIe | Untested. The pool already reads RAM at about 76 GB/s against 73.7 measured, and PCIe reads come from the same RAM |
| 4. Chunkwise GDN on tensor cores | Prefill has it. The dense GDN decode recurrence is about 1.5% of a window (roadmap) |
| 5. Draft trees and a suffix automaton | Prompt lookup exists (`--suffix-draft`). A tree would need recurrent state per branch. Exact sampling is #170 |
| 6. Checkpoints with recurrent state | Exists, in RAM and on disk. #231 adds the equivalence check, on tokens and not on logits |
| 7. Drafts on against drafts off, checkpoint equivalence | **Both were missing.** Added in #231 |
| Speed targets (240 to 520 tok/s) | No run behind them. They rest on the row cost above |

## Review A: comparison with upstream Basalt

| Point | Verdict |
|---|---|
| `--ple-io direct` would free 10 GB of RAM | It is already the default |
| Lone requests pay for the batch window | False here: a solo request launches the solo graph |
| Tool tags in replayed thinking become control tokens | **A real bug.** Fixed in #233, and in call arguments too |
| Run gates in ABBA order and reject a bad host | Added in #231 |
| `k8v5` KV cache | The best of the larger ideas. Upstream's KLD is close to `int8`. It has no sm_89 kernels, so it is new kernel work, after the correctness items |

## Order of work

1. **#214:** measure one expert on both paths with the same input, name the source of the difference, then remove or
   bound it. Gates: parity, the split KLD above, speed.
2. **#204:** fixed draft windows as a mode, tested by repeated runs.
3. **#43:** a layer-by-layer FP64 reference on the pack's own weights.
4. **#231** into the release checks.
5. Kernel speed work, chosen from a profile, and `k8v5`.

## Status, 2026-12-22 afternoon

| Point of review C | State |
|---|---|
| Expert placement changes the logits (#214) | **Open.** The rounding suspect above is real but is not the main cause: with matched rounding, 4.7% of the A3B's top tokens still change ([follow-up](../../../evals/2026-12-22/expert-split-kld/README.md)). Next is a layer-by-layer run |
| Drafting changes greedy output (#204) | #238 adds `--draft-costs fixed`. Its repeat runs on the card are not done |
| Separate gates for correctness and speed | Merged (#231). #228 was the first change to pass the ABBA gate. The two self-checks are now rows in [testing](../../testing.md) |
| FP64 reference (#43) | One-layer reference and engine dump written, no card run yet |
| Correlated rows (#42) | Merged (#240): the longctx metrics use per-window errors, and `--diff` reports changed top tokens |
| API key | Merged (#237): a request from the network needs the key |
| Dense decode against NInfer | Unchanged |
| 1M context (#79) | Unchanged |
| A GPU runner | Unchanged: needs a machine and an owner decision |
