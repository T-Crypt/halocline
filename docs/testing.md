# Testing and quality gates

What runs today, what each gate proves, and what is still missing. The method pages are `docs/precision/quality.md` and
`docs/internal/research/FINDINGS.md`; this page is the checklist.

## What runs on every engine change

| Gate | What it proves | How it runs | Current result |
|---|---|---|---|
| Build | the tree compiles for sm_89 with no warnings | `cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=89 && ninja -C build` | 0.6.0 integration build: 948 of 948 targets (2026-12-31, CUDA 13.5, `HALO_MODELS=all`) |
| SASS per object and per function | device code the change does not target is byte-identical | `tools/halocline/sass_gate.py`, hashes in `gates/` | Mistral 5 Gate 1: 107 identical / 0 differ / 0 gone / 41 new objects; 2,783 / 0 / 2,212 functions (2026-12-31, `gates/sass-m5-compare*.txt`) |
| CPU suite | host logic, formats, tokenizers, planning | `ctest -L cpu -j 16` | 0.6.0: 143 of 146 on the reference host, the 3 failures environment-only (`model_layering` needs a git checkout, `convert_tests` the Python `regex` module, `direct_file_async_test` a baked build path); 143 of 145 on omarchy (2 environment-only) (2026-12-31, `evals/2026-12-31/release-0.6.0/`) |
| GPU suite | kernels and their parity tests against CPU or double references | `ctest -L gpu -j 1` under a GPU lease | 0.6.0 registers 158 tests (23 `mistral5_*`); release gate A1: 156 passed, 2 skipped, 0 failed in 674 s (`window_gemm_two_gpu` needs two cards; `generate_prompt_test` needs the missing `Qwen3.8-FN-NVFP4.basalt` pack); `prefill_layout_a3b` 1,590 cases, 0 failed (2026-12-31, `evals/2026-12-31/release-0.6.0/`) |
| Python server suite | request parsing, streaming, tools, config, images | `python -m unittest discover -s serve/tests -t .` | 1,275 test cases OK (2026-12-31, `rel/0.6.0`) |
| Console suite | fleet file, load, swap through `/v1`, unload, an outside engine left alone, origin checks, static paths, stream deltas, Berth mode against a stand-in gateway, prefill points and live read rate (mock engine, no GPU) | `python -m unittest console.tests.test_console` | 60 OK (2027-01-01, `rel/0.6.1`) |
| No-GPU checks, one command | the structure checks, the Python suites, the label rule and the CPU suite, as a reviewer runs them | `tools/verify.sh [BUILD_DIR]` (see below) | 12 of 12 pass (2026-12-17) |
| KLD gate, sparse | output distribution against the frozen BF16 base | `halocline-bench --quality 100 --kld-base ...` | Flash-Next UD-IQ4_XS 0.08098 / 90.62% (`evals/2026-12-29/release-0.5.5/`; 0.6.0 A3 rerun 0.08098 / 90.62%, PPL 3.22995 against base 3.27327); Qwen4-35B-A3B UD-Q8_K_XL 0.02164 / 93.98% (`evals/2026-12-06/a3b-q8kxl-kld/`); 0.6.0 A3B6 UD-Q6_K_XL 0.02687 / 93.22% (published 0.02690 / 93.33%: KLD matches, top-1 0.11 pp low) (`evals/2026-12-31/release-0.6.0/kld-summary.md`) |
| KLD gate, dense | the same, against `qwen38-27b-bf16-base.kld` | the same | UD-Q4_K_XL 0.00582 / 96.67% (0.6.0 A3 rerun 0.00582 / 96.67%, PPL 6.7336 against 6.74111); UD-IQ4_XS 0.01618 / 94.31% (int8 KV) (`evals/2026-12-31/release-0.6.0/kld-summary.md`) |
| KLD gate, Mistral 5 | the same, against the BF16-trunk self-reference `mistral5-bf16-trunk-base.kld` | `ppl_gate.py --chunks 100 --t 1` | UD-Q8_K_XL `--kv bf16` 0.00119 / 98.57% (PPL 6.9265 against base 6.9232); `--kv fp8` 0.00150 / 98.37% (2026-12-31, `gates/m5-v060.md` B4) |
| Dense state round trip | a saved session restores to the same bytes and tokens | `qwen35_checkpoint_round_trip` with `HALO_QWEN35_PACK` | passes on the UD-IQ4_XS pack, plain and with the drafter |
| Greedy identity | a change that must not alter output does not | `tools/greedy_identity.py REF NEW --model PACK` | 0.6.0 A2 against v0.5.5 on the final gate binaries, 900 tokens: GREEDY IDENTICAL on QFN, A3B6, A3BB, A3B8, A3B8 `--spec 0` and D27 `--spec 0` (QFNA skipped: pack removed), `evals/2026-12-31/release-0.6.0/`; 900 of 900 tokens, pre-removal build to published build |
| ABBA gate | a change costs neither speed nor KLD, and the host was fit to measure it | `tools/abba_gate.py REF_BENCH NEW_BENCH --model PACK --base BASE --out DIR` under a GPU lease (see below) | 0.6.0 A4 at 350 W: QFN, D27 and A3B6 PASS (A3B6 after re-judge with the `tg_conv` expectation corrected to 117; paired KLD difference 0 on all three) (`evals/2026-12-31/release-0.6.0/speed-summary.md`); #228 on 2026-12-22: PASS, four 10-minute runs (`evals/2026-12-22/q8-pool-avx2/serving`) |
| Drafting keeps greedy output | the draft window does not change a token | `tools/greedy_identity.py BIN BIN --model PACK --new-args "--spec 0"` with `--expert-cache` pinned | Mistral 5 pinned width and prompt path GREEDY IDENTICAL; unpinned `--spec 4` differs (measured draft costs, #204) (2026-12-31, `gates/m5-v060.md` B3); Qwen A2 greedy identity against v0.5.5 GREEDY IDENTICAL on QFN, A3B6, A3BB, A3B8, A3B8 `--spec 0` and D27 on the final gate binaries (`evals/2026-12-31/release-0.6.0/`) |
| A restored read keeps greedy output | a reply from a checkpoint equals the first one | `tools/greedy_identity.py BIN BIN --model PACK --repeat 2`; the `DONE` lines must show that a checkpoint was used | tool added in #231; no result recorded here yet |
| Smoke | the served model answers, streams, calls a tool, and retrieves at 36K and 137K | `lsw.py smoke --long` through llama-swap | all checks pass; 0.6.0 Mistral 5 UD-Q8_K_XL serve smoke: chat and `get_weather` tool call HTTP 200 (2026-12-31, `gates/m5-v060.md` B2) |

The 0.6.0 build registers 158 GPU tests. The 23 `mistral5_*` tests need `HALO_MISTRAL5_PACK`; on the non-AVX-512
i9-14900K `mistral5_colmajor_down_test` and `mistral5_device_moe_gpu_test` skip their CPU-pool sections and still run
their GPU checks. `window_gemm_two_gpu` needs two cards, and a pack test skips when its pack is absent. The ctest
summary lists every skip by name. The 2026-12-17 build had 129 GPU tests and 7 skips (four sm_120-only kernels, two
GPUs, a 27B pack and generate/prompt).

Use `ctest --test-dir build -N -L gpu` to list the GPU tests in your build.
Report skipped tests separately from passes. Check `build/Testing/Temporary/LastTest.log` for the reasons.
`window_gemm_two_gpu` needs two GPUs. `generate_prompt_test` needs `models/Qwen3.8-FN-NVFP4.basalt`.
Set `HALO_QWEN35_PACK` to the 27B pack for the dense tests.
Set `HALO_QWEN4EXP_PACK` to the Flash-Next pack for `qwen4exp_batch_prefill_test`.

## What the gates do not cover yet

Each row is a gate that is missing or has been run once. "Blocks" says what cannot be claimed until it runs.

| Gate | Why it matters | Acceptance | Blocks |
|---|---|---|---|
| Dense 262K, identity, speed | the 262,144-token load passed on 2026-11-18 (release ea5868de, a needle at 252,483 tokens found); the like-for-like NInfer smoke ran the same day at K8V4/175,616, prose 9-10% under; build-to-build greedy identity has not run | build-to-build greedy identity, and decode at or above NInfer on prose at 262K | the claim that dense replaces NInfer |
| Varying-context KLD | the gate scores 512-token chunks with a 256-token prefill, so KV error at depth is invisible | KLD of scored windows at 200K and beyond, per KV format, against the same base (dense is measured at 65,536 and 140,288 for int8, K8V4 and rotated 4-bit, and at 174,080 for K8V4 and rotated 4-bit) | per-KV-format depth claims on the dense path; depth KLD on the served KV is measured and calibrated on all three profiles (`evals/2026-12-09/a3b-gates`, `evals/2026-12-13/gates`, [long-context gates](longctx-gates.md), updated 2026-12-17) |
| Sampling distribution | greedy identity says nothing about the sampler under temperature | seeded sampling, N runs per prompt, top-1 and top-10 frequency within the run-to-run interval of the reference build (`tools/sampling_dist/` exists; not yet run) | "sampling is unchanged" |
| Task suite (SWE-bench) | KLD does not predict task outcomes near the baseline | fixed subset, fixed scaffold, resolve rate with an interval, recorded per config | any "as good as BF16 on tasks" claim |
| Broader tool-call set | the paper behind the tool check found that whether-to-call flips before which-tool | 20 or more prompts, whether-to-call accuracy against the BF16 reference path (`tools/tool_calls/` holds 24 labelled cases; not yet run) | "tool calls are preserved" beyond one example |
| RULER-style long context | one needle at two depths is a retrieval check, not a context-quality check | multi-needle, multi-hop and aggregation tasks at 36K, 137K, 200K; retrieval and variable tracking at each model's depths (to 261K) are in `tools/longctx` ([long-context gates](longctx-gates.md)) | long-context quality claims beyond retrieval and tracing; RULER retrieval and tracing measured and calibrated on all three profiles (`evals/2026-12-13/gates`, 2026-12-17) |
| Degeneration and KV streaming at depth | long contexts provoke repetition loops that KLD means do not show; `--kv-resident` must serve the same cells as the whole cache | loop rate, seq-rep-4 and distinct-4 of seeded long generations against the fp16-KV arm; `--kv-resident` rows byte-identical to the whole cache ([long-context gates](longctx-gates.md)) | seeded long-generation arms and per-format KV claims; loop baselines measured on the A3B, 27B and Flash-Next, and `--kv-resident` identity measured on the A3B (`evals/2026-12-13/gates`, `evals/2026-12-09/a3b-kv-resident-identity`, 2026-12-17) |
| Strata KLD | retired with Strata 0.2.10 on 2026-11-18; that engine is no longer served | not planned | nothing |
| Concurrency and cancellation | one slot is the supported mode; cancellation and reconnect paths are untested under load | scripted concurrent clients, aborts mid-stream, no stuck leases (2026-12-29: the mock-engine gate `serve/tests/test_load_gate.py` runs the storm with one turn and two slots and checks the server returns to idle; a live card run must still show the real engine STOP and drain, slot reuse after an abort, and no stuck leases under `tools/serve_soak.py`) | multi-client serving |
| Live server contract suite | the server suite runs on MockEngine, so protocol drift against a real engine is untested | `HALO_LIVE_URL=http://127.0.0.1:8080 python -m unittest serve.tests.test_live_contract -v` (optional `HALO_LIVE_KEY`, `HALO_LIVE_MODEL`; the module skips unless `HALO_LIVE_URL` is set; no live run recorded yet, 2026-12-29) | the claim that the HTTP API matches a live engine over every route |
| Mistral 5 speed ABBA | no 0.6.0 ABBA ran; B5 was skipped when IQ3_S was withdrawn | ABBA at 350 W on UD-Q8_K_XL with `pcie_share` logged | any Mistral 5 speed claim on 0.6.0 |
| Mistral 5 MXFP8 trunk 100-chunk KLD | only a 20-chunk branch screen exists (0.00372 / 97.27%) | 100-chunk gate against `mistral5-bf16-trunk-base.kld` | a 100-chunk MXFP8 trunk quality claim |
| Mistral 5 external reference | no scorer exists on 0.6.0 for `basalt-quality-v2` | score against `ref_mistral5_nano_assistant.safetensors` with a committed scorer | an independent quality claim beyond the self-reference |
| Mistral 5 vision parity | encoder parity and known-answer image checks have not run on the card | encoder parity and known-answer images on an Ada card | a Mistral 5 vision quality claim |

2026-12-31: the combined 0.6.0 release gate is [m5-v060.md](../gates/m5-v060.md), with records in
[evals/2026-12-31/release-0.6.0/](../evals/2026-12-31/release-0.6.0/README.md) and raw logs under
`~/halo-gates/rel060/RESULT.md` on aphotic. All three sections passed: A1 GPU suite 156 passed, 2 skipped, 0 failed
of 158; A2 greedy identity identical on all six arms; A3 100-chunk KLD on target (A3B6 top-1 0.11 pp below the
published 93.33%); A4 ABBA PASS on QFN, D27 and A3B6 after the A3B6 re-judge; Section B as above; Section C
`telemetry_shm_test` ok and the live page packed (magic `0x48414c4f`, version 1, seq 8, 24,576 nonzero cells). The
spec-stack `sampling_dist` arms and the prefill-stack extra runs are still finishing. The separate console telemetry
gate passed (shm test ok, greedy identity and open and closed ABBA arms PASS).

### Speculative sampling on the sparse path (2026-12-18)

A sampled request without its own seed keeps the sparse path's drafts by speculative sampling: row t keeps draft d with
probability min(1, p(d) / q(d)) and otherwise draws the residual max(p - q, 0) (`include/halo/kernels/speculative_pick.hpp`,
the rule `sampler.cu` runs). A request with a seed, and temperature 0, take the old path. The sparse drafter's drafts
are argmax picks, a point mass q: such a draft is kept with probability p(d), the same rate as the row's own draw
landing on it, so the acceptance rate moves only once the drafter draws its drafts from q. Three checks cover it:

- CPU, every change: `ctest -R spec_sampling_law_test` enumerates the rule's output law exactly on vocabularies of 4
  to 8 and over whole windows, and runs a seeded chi-square of the serve loop's order. It also shows that a window
  width that reads the same round's acceptance, or a q handed over without its represented-mass denominator, breaks
  the law. Passed on 2026-12-18 (`feat/spec-exact-sampling`).
- GPU, the kernel against p: `ctest -L gpu -R sampler_drawn_parity` (`sampler_parity --drawn`) under a GPU lease. Not
  run for this change.
- GPU, end to end: `tools/sampling_dist/` against a sparse pack, the reference build (`origin/main`) and the candidate
  served in turn on the same port with the same flags. Only unseeded requests draw drafts, so the unseeded arm is the
  gate; the seeded arm must match reference A exactly, since a seeded request takes the old path. Sparse runs need
  `--prompt-cache 0 --short-read 0 --prefill-cpu-share 0 --adapt-every 0 --adapt-swaps 0` to pin expert residency
  (issue #214); without them, two runs of one build fail the test. Passed on 2026-12-19
  (`evals/2026-12-19/sampling-law-drawn-mtp/`):

```sh
SD=tools/sampling_dist/sampling_dist.py
# reference build: halocline serve PACK.halo --host 127.0.0.1 --port 8091 --prompt-cache 0 --short-read 0 \
#   --prefill-cpu-share 0 --adapt-every 0 --adapt-swaps 0
python $SD run --url http://127.0.0.1:8091 --model NAME --no-seed --requests 400 --max-tokens 8 --out ref-a.jsonl
python $SD run --url http://127.0.0.1:8091 --model NAME --no-seed --requests 400 --max-tokens 8 --out ref-b.jsonl
python $SD run --url http://127.0.0.1:8091 --model NAME --seeds 0-31  --out ref-seeded.jsonl
python $SD run --url http://127.0.0.1:8091 --model NAME --seeds 32-63 --out ref-seeded-b.jsonl
# candidate build, the same command line
python $SD run --url http://127.0.0.1:8091 --model NAME --no-seed --requests 400 --max-tokens 8 --out cand.jsonl
python $SD run --url http://127.0.0.1:8091 --model NAME --seeds 0-31  --out cand-seeded.jsonl
python $SD compare --no-seed ref-a.jsonl cand.jsonl         # unseeded gate: no per-position test rejects
python $SD compare --no-seed ref-a.jsonl ref-b.jsonl        # null control: the reference build twice
python $SD compare ref-seeded.jsonl ref-seeded-b.jsonl cand-seeded.jsonl   # seeded: every difference 0
```

## BF16 comparison: what is and is not possible here

The reference is a file, not a running model. `flashnext-bf16-base.kld` holds the BF16 next-token distribution for 100
chunks of wikitext-2, made with llama.cpp. Scoring against it is cheap and repeatable.

A like-for-like BF16 serve of Qwen3.8-Flash-Next is not possible on this card: at BF16 the model needs about 250 GB
against 24 GB of VRAM and 64 GB of RAM. The comparison therefore stays distributional for the sparse model. That is why
the canaries exist: KLD cannot see everything.

For the dense 27B the same limit applies in milder form. The BF16 GGUF is about 54 GB, more than the card holds, so the
dense gate is also a KLD comparison against `qwen38-27b-bf16-base.kld`, plus decode speed against the floor. It has run:
UD-Q4_K_XL scores mean KLD 0.00582 and top-1 96.67% with int8 KV (roadmap D4,
`evals/2026-11-17/halocline-dense-quality`), and the depth bases add 65,536 to 174,080
(`evals/2026-11-17/halocline-d8-depth`, `evals/2026-11-18/halocline-long-context`).

## SWE-bench

SWE-bench measures issue resolution on real repositories. It is the first task-level gate worth adding, because it
exercises long context, tool use and code editing together, and because a 4-bit MoE is exactly the case where
distributional distance can hide task regressions.

The plan, with the commands and the blocker list, is in `docs/roadmap.md#p2-task-level-eval-swe-bench`. The short version: use a fixed
subset (SWE-bench Lite first), one scaffold, temperature 0, a pinned container set, and report the resolve rate with a
confidence interval next to the KLD numbers for the same pack and KV format.

## What a release needs

A release is gated when every row in the first table passes on the release commit, the dense path has its own row of
those gates, and no item in the second table is marked as blocking for the claims in the README. Today the sparse path
meets the first table and the second table's rows are open work. The dense path meets the build, SASS, suite, KLD,
state and smoke rows; its greedy identity row and the second table's rows are open.

## Comparing two builds (`tools/abba_gate.py`)

It runs `halocline-bench` as REF, NEW, NEW, REF and gives one verdict:

| Verdict | Exit | Meaning |
|---|---|---|
| PASS | 0 | no metric lost more than 3%, and the paired KLD interval of NEW - REF holds 0 or lies below it. A gain over 3% prints FASTER and passes |
| FAIL | 1 | a loss of speed or KLD |
| INVALID | 2 | a run crashed or its `rows.tsv` is short. The gate stops there |
| REFUSED | 3 | too little RAM, VRAM in use, or another power limit than `--power` |
| RETRY | 4 | the host moved: RAM ran low, two runs of one build differ by more than 3%, or REF is over 10% below `--expect` |

```sh
python3 tools/abba_gate.py REF/bin/halocline-bench NEW/bin/halocline-bench --model PACK.halo --base BASE.kld --out DIR \
    --power 350 --expect pp131072=6019 --expect tg_conv=131.8 -- --kv int8 --spec 8 --expert-cache 6400
```

Pin `--expert-cache` on a sparse pack. Two builds that fit a different number of experts in VRAM round differently, and
their tokens and KLD rows then differ without a fault in either.

The RETRY verdict comes from the run of 2026-11-17 (`evals/2026-11-17/halocline-sparse-regress`). The host ran out of
RAM, two of the four runs died, and the script of that day reported a 31.8% speed failure for equal builds.

## Running the no-GPU checks (`tools/verify.sh`)

Hosted CI on every pull request and push to `main` runs the server suite and builds every target for sm_89 with the CPU
suite under CUDA hidden (`.github/workflows/ci.yml`). CodeQL and dependency review also run. This script is the fuller
local list a reviewer runs before the GPU gates:

```sh
PYTHON=<python with requirements-test.txt> tools/verify.sh            # structure checks and Python suites
PYTHON=<python with requirements-test.txt> tools/verify.sh build-w    # plus the label rule and ctest -L cpu
```

It prints one PASS or FAIL line per step and exits non-zero on any failure. Two host conditions fail the CPU suite
without a code fault, and the script handles or names both:

- `conversation_store_test` needs 4 GiB free where it writes (`kSpaceFloor` in `src/core/conversation_store.cpp`). On a
  host whose `/tmp` is a small tmpfs the script sets `TMPDIR` to a directory in the build tree; the engine's
  `temp_dir()` honours `TMPDIR` for this reason.
- `convert_tests` runs under the Python that CMake found at configure time. Without `requirements.txt` installed there
  (`regex`, `numpy`) it fails on import; the script says so, and `-DPython3_EXECUTABLE=` at configure time fixes it.

First run, 2026-11-18, found and fixed: the stderr and `.cu`-include allowlists named code that `575a92c0` and
`dd23a24a` had removed; the server's log-level reader did not recognise `halocline-bench:` lines as engine output
(the rename in `4a1ee136` turned `basalt(?:-[a-z]+)?` into `halo(?:-[a-z]+)?`), so bench warnings showed as info; and a
fixture test still read the DeepSeek fixtures that `e8af75c6` removed.
With a build tree it also found: the engine help offered `--draft-experts` and `--no-prompt-skip`, whose parsers
`e8af75c6` removed (now gone from the help), and `tools/test_bench_flags.py` did not scan `src/model/rope_flags.cpp`;
and `--gpu auto` returned every sm_89 card, which the one-card check then refused (fixed in `gpu_select.cpp`).

