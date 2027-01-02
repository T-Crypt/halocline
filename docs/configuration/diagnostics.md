# Diagnostics and measurement flags

Flags for measuring, debugging and testing the engine. All are off by default and are not settings.

Binary: **CLI** = `halocline generate` (one-shot, `--tokens IDS`), **serve** = the engine under the server or
`--serve`, **bench** = `halocline-bench`. "Flash-Next" marks a flag the sparse adapter takes; the dense path rejects it
as an unknown argument.

## One-shot generation

| Flag | Binary | Default | What it does |
|---|---|---|---|
| `--tokens`, `--tokens-file` | CLI | required | The prompt as token ids. |
| `--max-new` | CLI | 16 | Tokens to generate. |
| `--greedy` | CLI | on | Argmax decoding. |
| `--seed` | CLI | | Sample with this seed under the default `--top-k` 20, `--top-p` 0.95, `--temperature` 1.0. |
| `--stop-eos` | CLI | off | Stop at an end-of-turn token. |
| `--eos-ids` | engine | the pack's | The end-of-turn tokens; implies `--stop-eos`. |
| `--gpu-plan` | engine | | Print the `--gpu` choice as JSON and exit. |

## Timing and profiles

| Flag | Binary | What it does |
|---|---|---|
| `--stats` | CLI | Flash-Next. Per-token wall time, host phases and the pool's breakdown. |
| `--no-pool` | CLI | Flash-Next. Skip the CPU expert pool: the GPU-only floor. |
| `--no-capture` | CLI | Flash-Next. Run layers directly, not as graphs. Needs `--no-pool`. |
| `--stage-timing` | CLI | Flash-Next. Per-stage shares by kernel count. Needs `--no-capture`. |
| `--graph-only` | CLI | Flash-Next. Time the per-layer `pre` graphs only, not the GPU floor. |
| `--gpu-only-full` | CLI | Flash-Next. Replay every graph and the head, no pool: the per-token GPU floor. |
| `--gpu-stages` | CLI | Flash-Next. Time each layer's three graphs from outside the capture, print, exit. |
| `--profile` | serve | GPU stage times of the decode windows. Both paths. It runs the window as launched, not as a graph, so decode is 3 to 8% below the served build: compare shares and step changes, not absolute ms ([`halocline-dense-profile`](../../evals/2026-11-18/halocline-dense-profile/)). |
| `--wait-stats` | serve | Flash-Next. Host wait times in the decode loop. |
| `--decode-timing` | serve | Flash-Next. One line per request on where decode time went. |
| `--draft-log FILE` | serve | Both paths. One line per verify window (width, accepted, time). |

### The `--profile` table (sparse path, 2026-12-22)

`--profile` alone prints `halo decode GPU stages (ms/window):` at the end of each request. Each row is the mean GPU
time per decode window between two timestamp kernels, averaged over the windows. The window runs with PDL off and the
shared-expert side stream serial on the main stream; the `l2_ahead` read-ahead keeps its own stream. Compare shares
and step changes, not absolute ms. `--decode-timing` adds the request timing line.

| Row | What runs in it | Differs from a normal run |
|---|---|---|
| `hc-read0` | `hc_read_ada` (one persistent kernel); layer 1 also runs the PLE window | Part on layer 1: the PLE side branch is serial; PDL off |
| `  hc0 norm` / `down` / `up` | the three kernels of `fused_gr_read_multi` | Yes: shown only when `hc_read_ada` does not run (e.g. batch); absent on the shipped solo path |
| `q8+qkv/q-idx gemv`, `conv`, `ab`, `z`, `rec`, `out-proj` (GDN) | `native_quantize_q8_1` + qkv `dense_proj`, `gdn_conv_l2_multi`, `gdn_ab_multi`, gate `dense_proj`, `gdn_step_norm_multi`, `native_quantize_q8_1` + out `dense_proj` | Yes when `mid_chain` runs: the normal run fuses the six into one persistent kernel on all-Q8_0/all-Q6_K packs |
| `q8+kv-idx`, `k/v+norm-rope`, `kv+idx append`, `q+q-idx`, `scores+topk`, `kv-resolve`, `attention`, `gate` (QSA) | quantize + indexer K GEMV; K/V projections + K norm/RoPE (or fused `qsa_dec_kv_post`); tail copy + K/V and indexer appends; Q projection + q/gate split + norms/RoPE + indexer Q; scores + top-k; KV resolve; attention (fused merge with gate); gate | No kernel change (PDL off; QSA branch streams unchanged; the wide path stamps rows 7 to 9 at one point) |
| `hc-read1` | `hc_read_ada` (upper half); `fused_gr_read_multi` fallback | No kernel change |
| `router` | `bf16_gemv_fp32_mmvf_multi` on `ffn_gate_inp` + `native_router_top10_multi` | No kernel change (PDL off) |
| `moe route/plan` | opt-in `route_prior`/`route_tail_skip` + `dec_moe_route` (and `dec_moe_stage` launch), or `resident_plan`/doorbell | No kernel change (PDL off) |
| `shared+quant` | `shared_expert_multi`; plus `quantize_q8_1_rows`/`quantize_q8_0_scaled` when not on the device-planned tail | Yes: serial on the main stream instead of the `sh_fork` side stream |
| `waitA`, `waitB`, `PCIe grp` | non-device-plan waits and PCIe staging kernels; empty rows on the device-planned tail | No |
| `VRAM hits` | `dec_moe_vram` (or `dec_moe_glue`/`native_expert_grouped`) for CUDA0's entries | No |
| `waitCPU (--wait-stats)` | `dec_moe_wait` kernel, only with `--wait-stats` | No |
| `copy+combine (holds CPU wait)` | `dec_moe_combine`; without `--wait-stats` the kernel itself waits for the CPU pool's word (`m_flag_ >= ring`) before reading the CPU rows | No kernel change; the CPU wait sits inside this row |
| `(gap)` / `head` | post's write and control vector to the next layer's first stamp; head hyper-connection read, LM head and sample | No kernel change |

2026-12-31: `mid_chain` also runs the mixed (Q6_K, Q6_K, Q8_0) projection triple on 8.9, so the GDN rows above stay
fused on the QFN-UD-IQ4_XS packs (35 of Flash-Next's 36 GDN layers; the 36th is all-Q8_0). A3B UD-Q8_K_XL's BF16
projections still run the separate `bf16_proj` kernels.

## Dumps and speculation tests

| Flag | Binary | What it does |
|---|---|---|
| `--dump-residual`, `--dump-mixed` | CLI | Flash-Next. Write the last residual or head input as f32. |
| `--dump-final-r FILE` | CLI | Flash-Next. Write one `hc × n_embd` f32 residual per generated token without a header. This copies data from the GPU and can slow decoding. |
| `--dump-routing` | CLI | Flash-Next. Routed expert ids and weights per layer and position. |
| `--spec-oracle FILE` | CLI | Flash-Next. With `--spec N` on a pack without a drafter: draft from an expected continuation. The verify exactness test. |
| `--prefill-until P` | CLI | Flash-Next. Batch the first P prompt positions; run the rest teacher-forced. |
| `--spec-corrupt N` | CLI | Flash-Next. Replace every Nth draft with a wrong token, to test rejection. |
| `--force-zero-doorbell` | serve | Flash-Next. Scheduling test on a card that cannot hold every expert. The output is wrong by design. |

New dump files, draft logs and image or video embedding files use owner-only permissions on Linux.
Existing files keep their permissions. Use a private destination because these files can contain request data.

## Experts and n-gram table

| Flag | Binary | Default | What it does |
|---|---|---|---|
| `--ple-io direct`, `ram` | engine | `direct` | Flash-Next. Read the n-gram table unbuffered (`direct`) or lock it in RAM (`ram`). |
| `--ple-row-cache`, `--ple-inflight`, `--ple-delay-us` | engine | 1048576 rows, 256, 0 | Flash-Next. Row cache size, outstanding reads, and injected read delay for tests. |

## Quality gate and bench

| Flag or key | Binary | Default | What it does |
|---|---|---|---|
| `--quality [N]` | bench | 20 chunks | Run the PPL/KLD/top-1 gate through decode, adaptation off and `--spec 5`. Alone it runs only the gate; with `-p` or `-t`, after them. [method](../precision/quality.md) |
| `--kld-base FILE` | bench | | The llama.cpp KL-divergence base. |
| `--quality-t N` | bench | 3 | Tokens per verify window in the gate. |
| `--ppl-base`, `--ppl-out` | engine | | Base file for `ppl=` requests, and where they write rows. |
| `ppl=K`, `ppl_t=T` | request keys | | Score chunk K; window width T. |

| Bench flag | Default | What it does |
|---|---|---|
| `-t conv,struct,prose` | | Decode fixtures, run in that order. |
| `-p DEPTHS` | `-p 16384` when neither `-t` nor `-p` is given | Prefill depths, e.g. `32k`. |
| `-r N` | 1 | Repetitions; above 1 the table shows mean and deviation. |
| `--seed N` | | Seed every decode request. |
| `--set "FLAG VALUE"` | | Replace or add engine arguments (repeatable). |
| `--engine PATH`, `--fixtures DIR` | `halocline` beside the bench, `data/bench` | Binary and fixtures. |
| `-o md` or `json` | md | Output format. |
| `--power-label W` | read from the GPU | The power limit to print. |
| `--logs DIR`, `--no-windows`, `--print-command` | | Logs, window stats, command printing. |
| `--hardware` | | Measure CPU, RAM and each GPU's link, then exit. |
| `--community`, `--submitter NAME`, `--community-file PATH` | bench | The community preset and its row, which names the model ([community runs](../community.md)). |

`build/bin/halocline-device` (installed beside the other binaries): `--list-devices`, `--link-rates`, `--selftest`.

## Experiment keys (`--exp`)

`--exp NAME=VALUE[,...]` sets experiment switches. They carry no stability promise and go away with their experiment.

- `concur9_logit_hash=1`: print a hash of each accepted row's head logits on stderr.
- `concur5_digest=1`: batch slots print a state digest per window.
- `spec_log=1`: with `--draft-log`, also write each row's target distribution.
- `host_ev=1`: print GPU time per window's verify, commit and draft, and the idle gap.
