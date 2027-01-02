# Configuration reference

Every setting: server options, engine flags, and the sampling fields. Effects on speed and precision: [running](../running.md),
[precision](../precision/index.md).

- [How settings are given](#how-settings-are-given) · [Automatic settings](#automatic-settings) · [Server](#server) · [Model and GPUs](#model-and-gpus)
- [Context and KV](#context-and-kv-cache) · [Expert cache](#expert-cache-and-memory) · [Prompt](#prompt-processing) · [Drafting](#drafting)
- [Slots](#parallel-slots) · [Conversation cache](#conversation-cache) · [Vision](#vision) · [Control vectors](#control-vectors)
- Pages: [the model entry](models.md), [sampling](sampling.md), [adaptive tier](adaptive.md), [examples](examples.md), [diagnostics](diagnostics.md)

## How settings are given

A server process serves one model. Give it the pack on the command line, or a config file:

```sh
halocline serve PACK.halo --port 8080 --max-context 65536 --kv int8
halocline serve --config examples/halo_config.json
```

`--python PY` picks the Python that runs the server. Without it, `halocline serve` uses the `.venv` beside the
installed server when there is one, else `python3` ([installing](../building.md#installing)).

- **Server options** (the Python server): model, address, port, slots, vision, logging. `--name value` on the command line.
- **Engine flags** (`halocline --help`): context, KV, expert cache, prefill, speculation. Given like any flag; the server passes them
  on in order and asks the engine which it accepts.

A config file is one JSON object. `models` holds the one model entry, `engine` holds engine settings, and `server`
holds the server's own ([the model entry](models.md)):

```json
{ "version": 2, "models": [{ "model": "model.halo", "kv": "int8" }],
  "engine": { "resident-experts": true }, "server": { "port": 8080 } }
```

- Where a setting goes in a config file: `server` is the `server` block, `entry` a model entry or the top-level `engine`,
  `engine` (an engine flag) the same places, `model entry` a model entry only.
- Keys are flag names without dashes. Switches are `true`. A repeatable option (`allowed-host`, `cors-origin`, `image-url-host`,
  `image-dir`) takes a list. `model` paths are relative to the file.
- A row marked for one model (Flash-Next only, Qwen3.8-27B only) stops the start when another model gets it in the model
  entry or on the command line. In the top-level `engine` it is left out, with a start line
  ([checks at start](models.md#checks-at-start)).
- Precedence: command line, then config file, then defaults. `--model` and `--alias` do not go with `--config`; the
  entry names the model.
  A wrong block or an unknown name stops the start. `api-key` cannot be in a file; `api-key-file` and `no-api-key`
  can.
- The defaults are the fastest settings that need no knowledge of the machine. The keys that change output or memory (8,192 context,
  fp16 KV) are kept for you to set.

## Automatic settings

When left out, the engine picks `resident` (`resident-budget-gib`), `pool-affinity` and `pool-workers`. A given value
always wins. It prints one `[server] auto` line, where `ram-experts` is the `resident` amount (the experts held in RAM, not the whole model):

| Setting | Rule |
| --- | --- |
| `resident` | Flash-Next only. Free RAM above the RAM floor (the reserve, the driver's page tracking and the file cache's floor), capped at the experts the card does not hold plus the optional copies the lent slots and adaptive spares use |
| `pool-affinity` | `auto` |
| `pool-workers` | physical cores minus the host thread; on hybrid CPUs, P-cores minus one plus half the E-cores; lowered to fit a cgroup CPU quota. The hybrid rule needs two `cpu_capacity` classes in sysfs; an Intel hybrid CPU with SMT on reports one, so it gets every physical core but the host's ([hosting](../hosting.md#pool-workers)) |

## Server

Command line `--name`; the Where column says which config block takes it.

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `model` | model entry | path | required | The `.halo` file: weights, tokenizer, chat template, drafter, vision projector and default sampling. |
| `alias` | model entry | string | name in the file | The model name the API reports. |
| `host` | server | address | `127.0.0.1` | Listen address. `0.0.0.0` serves the network; never with `no-api-key`. |
| `port` | server | integer | `8080` | TCP port. |
| `api-key` | command line | string | the key file | Require this key (`Authorization: Bearer` or `x-api-key`). Command line only. [API key](#api-key) |
| `api-key-file` | server | path | `~/.config/halo/api.key` | Require the key in this file. A missing file gets a new key. |
| `no-api-key` | server | switch | off | Require no key. Any program that reaches the port can use the model. |
| `allowed-host` | server | string, repeatable | none | Also answer to this `Host` name; `"*"` turns the check off. |
| `cors-origin` | server | string, repeatable | none | Let web pages from this origin call `/v1/*`. |
| `fit-max-tokens` | entry | switch | off | Clamp `max_tokens` to the remaining context instead of a 400. |
| `open` | server | switch | off | Open the web page when ready. |
| `lazy` | server | switch | off | Start unloaded; load on the first request. Drops a sidecar encoder. |
| `idle-unload` | entry | seconds | off | Unload after this long idle. Frees VRAM for other programs. |
| `idle-sleep` | entry | seconds | off | Sleep after this long idle: VRAM freed, RAM kept, wake in seconds. [running](../running.md#sleep---idle-sleep) |
| `min-free-vram-mib` | entry | integer | off | Load an unloaded model only when this much VRAM is free; else 503. |
| `grammar` | entry | switch (`--no-grammar`) | on | Hold tool calls and JSON formats (`json_object`, `json_schema`) to their schema inside the engine. Without it, other JSON formats are refused with 400. |
| `max-payload-mib` | server | MiB | `256` | Largest request body the server reads; a bigger one gets a 413. |
| `queue-limit` | server | integer, at least 1 (`0` is refused) | `16` | Most generation requests that may wait for a turn or for a free slot; one more gets HTTP 429 with `error.code` `queue_full`. The default 16 is not measured yet and awaits a measured burst. |
| `debug` | server | switch | off | One log line per request, and the raw model text. |
| `request-lines` | server | switch | off | Echo the per-request summary on stdout. |
| `temperature`, `top-p`, `top-k`, `min-p`, `presence-penalty`, `frequency-penalty`, `repetition-penalty`, `penalty-last-n`, `seed` | entry | number (`top-k`, `penalty-last-n`, `seed`: integer) | the model file's `sampling`, else the engine's | Default for a request that leaves the field out. See [sampling](sampling.md). |
| `reasoning-effort` | entry | `none`, `low`, `medium`, `high`, `xhigh` or `max` | unset (the template's default) | Reasoning effort for requests that name no effort, thinking switch or budget. See [sampling](sampling.md). |
| `reasoning-budget-tokens` | entry | integer | unset | Thinking budget for requests that name none (`0` = none). A request's own value wins. |
| `thinking-loop-tokens` | entry | integer | `256` | End thinking when one token repeats this many times in a row; `0` turns it off. |
| `thinking-loop-lines` | entry | integer | `128` | End thinking when its last N non-blank lines hold at most 3/16 as many distinct lines; trims such loops from earlier turns' thinking. `0` turns it off. |
| `answer-room` | entry | `auto` or integer | `auto` | Output tokens kept for closing the thinking and the answer: `auto`, or a fixed number (`0`: none). See [sampling](sampling.md#thinking). |
| `config` | command line | path | none | The config file. Command line only. |

## API key

The server makes an API key on its first start and keeps it in `~/.config/halo/api.key` (`$XDG_CONFIG_HOME/halo` when
that is set, `%APPDATA%\halo` on Windows). Only your user can read the file. The start log names the file, never the
key.

The server takes the first of these that is set:

1. `--no-api-key`: no key.
2. `--api-key KEY`.
3. `--api-key-file FILE`. A missing file gets a new key.
4. `$HALOCLINE_API_KEY`.
5. The default file.

Clients send the key as `Authorization: Bearer <key>` or `x-api-key: <key>`. `/health` and the page's own files need
no key, and the page asks for the key when the server requires one.

**A request from the network needs the key** (since 0.5.4), also when it comes from the default file. A program on the
same machine still passes without that key through 0.5.x, and the log warns once for each client address. A wrong key
gets a 401. While local programs pass without the key, the Host and Origin checks for an open server stay on.

- A request counts as from the network when its peer is not a loopback address, when it carries a proxy's forwarding
  headers, or when its `Host` is not a loopback name. So a client behind `tailscale serve`, nginx or a container's
  bridge needs the key.
- A plain TCP tunnel on the same machine, such as `ssh -L`, adds no header, and the server cannot tell it from a local
  program. Pass `--api-key-file` there.
- A client that got a 401 after the update sends the key from `~/.config/halo/api.key`.

- To keep a server open as before, start it with `--no-api-key`.
- To require the key now, pass `--api-key-file ~/.config/halo/api.key`.
- A key given with `--api-key`, `--api-key-file` or `$HALOCLINE_API_KEY` is required from the first request.

A [console](../console.md) on this release reads each engine's key the same way and sends it, so a fleet needs no key entry.

## Model and GPUs

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `gpu` | entry, `halocline`, `halocline-bench`, `halocline-probe` | one `nvidia-smi` number, or `"auto"` | GPU 0 alone | The one card the engine runs on; a list of two or more is refused. `auto` takes the sm_89 card. [GPUs](gpus.md) |

## Context and KV cache

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `max-context` | engine | tokens | 8192 | Longest context. Shared by `parallel` slots. The KV cache grows with it. |
| `kv` | engine | Flash-Next: `fp16`, `int8`, `q4_0`, `k8v4`; Qwen3.8-27B: `fp16`, `int8`, `k8v4`, `q4_0`; Mistral5: `bf16`, `fp16`, `fp8` | `fp16` (Mistral5: `bf16`) | KV storage. Qwen3.8-27B: `int8` takes about half of `fp16`'s memory per position ([guide](../models/qwen38-27b.md)); `k8v4` keeps K int8 and V in rotated q4_0 blocks, 1,632 bytes a cell against `int8`'s 2,112 and `fp16`'s 4,096, and has no streamed form (`kv-resident`); `q4_0` keeps K and V both in rotated q4_0 blocks, 1,152 bytes a cell, the format that reaches 262,144 cells (no streamed form either). Flash-Next: `int8` halves VRAM; `q4_0` is 4-bit after rotation; `k8v4` keeps K int8 and V 4-bit (816 bytes per cell against `int8`'s 1,056); not with `kv-resident`. Mistral5: `bf16` stores target, MTP, and indexer caches at BF16 precision; `fp16` is an alias for the same BF16 rows; `fp8` uses the FP8 KV and indexer rows; `int8` is refused. A model refuses the other's values. |
| `long-context` | engine | switch | off | Qwen3.8-27B only. The 262,144-token profile: `kv` `q4_0` (rotated 4-bit K and V), `max-context` 262144 and, with the pack's drafter, `mtp-kv` `int8` and `mtp-window` 32768. A setting given beside it wins; a different `kv` is refused. Reported as a lossy flag: the default formats score closer to BF16 ([guide](../models/qwen38-27b.md#two-profiles)). The dense default (roadmap standing order 8). Ready-made configs: `examples/qwen38-27b.json` (this profile) and `examples/qwen38-27b-k8v4.json` (K8V4, 175,616). |
| `kv-resident` | engine | cells (QSA: min 5,120; Mistral5: any N >= 1) or `0` | 0 | Flash-Next, Qwen4-35B-A3B, Qwen3.8-27B and Mistral5. Keep N cells of KV in VRAM and the rest in pinned RAM. Flash-Next and Qwen4-35B-A3B: with `parallel`, each slot streams its own `fp16` or `int8` K/V. FP16 uses roughly twice the pinned RAM for K/V. Qwen3.8-27B: each attention layer keeps its first N positions on the card and every decoded token reads the rest over the bus, so decode slows with each one ([guide](../models/qwen38-27b.md)); output is unchanged. Mistral5: each sparse layer keeps its first N target cells in VRAM and the rest in pinned mapped RAM; with drafting, the MTP windowed ring stays in VRAM; the indexer cache is VMM-backed from a 32,768-cell floor (4,096 per slot with `parallel`) and grows with the reached context. Selected KV rows gather from both halves, and a prompt chunk stages only its prefix into scratch borrowed from the expert cache. The pinned tail and indexer floor reduce the slots available to the expert cache. |
| `mtp-kv` | engine | `fp16`, `int8` | `fp16` | Qwen3.8-27B only. The drafter's own K/V cache in int8, at half the VRAM; it changes nothing in the scored output. 175,616 tokens of context need it beside `kv k8v4`. |
| `rope-scaling` | engine | `none`, `linear`, `yarn` | model's, else `none` | Flash-Next and Qwen3.8-27B. Extend the context past the trained length. Fixed for the run, and it changes every position's rotation, short prompts too ([precision](../precision/qwen38-27b.md)). |
| `rope-scale` | engine | number | model's, else 1 | Flash-Next and Qwen3.8-27B. Factor for `linear` and `yarn`. |
| `rope-freq-base`, `rope-freq-scale` | engine | number | 0 (model's own) | Flash-Next and Qwen3.8-27B. Raw RoPE values. Leave at 0 unless you know them. |
| `yarn-orig-ctx`, `yarn-ext-factor`, `yarn-attn-factor`, `yarn-beta-fast`, `yarn-beta-slow` | engine | number | 0 (the model's trained context), -1 (auto), 1, 32, 1 | Flash-Next and Qwen3.8-27B. YaRN parameters, as in llama.cpp. |

`kv-resident` changed, 2026-12-19: the QSA minimum is now 5,120 cells (was 20,480). The 2026-12-31 release added `r6144t125`: a scheduled prefill read with an active decoder is bounded to 6,144 rows and the decoder gets a 12.5% decode slice; the scheduler text above was updated for it. With `vram-elastic` off, each
streamed slot's FP32 attention index grows with its prefix and can take space from the expert cache; the K/V pool
stays fixed, and wide selections use multiple attention passes without shortening the verification window.

## Expert cache and memory

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `vram-reserve-mib` | engine | MiB, at least 128 on Linux (256 on WSL2) | 700 | VRAM kept free on the card for graphs, scratch and the head. Raised to hold what loads after the cache and still leave the floor. |
| `resident-experts` | engine | switch | on with a profile | Flash-Next and Mistral5. Keep experts the GPU cache does not hold in page-locked RAM. On Mistral5 the complement is the planned per-layer VRAM slots, ranked by router bias or `expert-profile`. Falls back to the hottest experts that fit, then to a file mapping. When a segmented expert cache shrinks, GPU-only experts are copied into shared `FileExpertSource` RAM homes before the shrink. Prompt-end regrowth leaves the borrowed slots free for lazy decode admission from those homes; cached homes are released at the next fresh prompt. |
| `resident-budget-gib` | engine | GiB | auto | Flash-Next and Mistral5. At most N GiB of experts in RAM, hottest first. A budget that would leave less than the RAM floor is refused with the largest safe value. |
| `mmap-experts` | engine | switch | off | Flash-Next: opt out of the default resident arena, back to a file mapping. Mistral5 uses the file mapping by default and accepts this with `resident-cpu-experts`. |
| `shared-expert-arena` | engine | file path | off | Flash-Next only. One shared file for the resident arena across processes (put it on `/dev/shm`). |
| `expert-profile` | engine | file | `data/profiles/<arch>-<layers>x<experts>.prof` | Which experts start in VRAM; on Mistral5 it ranks the planned GPU set and the resident complement. |
| `expert-profile-save` | engine | file | off | Flash-Next and Mistral5. Save the learned placement on exit and periodically; a start places from it. On Mistral5 it saves the current placement and routing heat. |
| `expert-profile-save-every` | engine | minutes | 10 (`0` = on exit only) | Flash-Next and Mistral5. Save period. |
| `resident-cpu-experts` | engine | switch | off (implied by `resident-experts`) | Flash-Next and Mistral5. With `mmap-experts`: keep the non-cached experts in ordinary pageable RAM. Without `resident-experts` it has no soft fallback and refuses startup when the full complement does not fit. |
| `vram-elastic` | engine | switch | off | Flash-Next and Mistral5. Hold the expert cache in segments so the serve `VRAM [mib]`, `SLEEP`, and `WAKE` commands can lend VRAM between requests. |
| `vram-segment-mib` | engine | MiB, at least 64 | 512 | Flash-Next and Mistral5. Segment size for `vram-elastic`. |
| `expert-cache` | engine | `auto` or a count | `auto` with an expert profile | Expert blobs kept in VRAM. `auto` takes what fits after weights, session and reserve. |
| `ram-reserve-mib` | engine | MiB | 2048 | RAM left free for the rest of the system. The expert tiers take what is above it after the engine's own host buffers, and the serving RAM guard holds it. `0` keeps nothing and turns the guard off. [memory floors](../running.md#memory-floors) |
| `adapt-every` | engine | windows | 1 on a server, 4 outside `--serve` (`0` = off) | Flash-Next and Mistral5. An adaptive round every N windows. [adaptive](adaptive.md) |
| `adapt-swaps` | engine | integer | 96 (`16` for Mistral5, `0` = off) | Flash-Next and Mistral5. Most experts one round swaps into the VRAM cache. [adaptive](adaptive.md) |
| `adapt-decay` | engine | number | 0.85 with the resident RAM copy (a server's default), 0.7 otherwise | Flash-Next and Mistral5. Factor applied to routing counts after each round. [adaptive](adaptive.md) |
| `trunk` | engine | `bf16`, `mxfp8`, `bf16x` or `bf16x-lossless` | `bf16x` | Mistral5. `bf16x` (default) packs block-aligned BF16 tensors at load into 46-byte/32-weight blocks (11.5 bits per weight); it is near-lossless, using a 3-bit exponent sentinel. `bf16` keeps the stored BF16 weights. `mxfp8` quantizes BF16 trunk matrices that carry `qscale_weight` companions to reference MXFP8 block-32 codes and UE8M0 scales at load; this is lossy. `bf16x-lossless` adds each tensor's sparse overflow table and is bit-exact. The pack file is not changed. |

## Prompt processing

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `prefill` | engine | `auto`, `auto:N` (N = 8192, 16384 or 32768), or tokens | `auto` | Flash-Next and Mistral5. Mistral5 takes `auto`, `auto:8192`, `auto:16384`, or 8 to 16,384 rows. The planned block is capped at 16,384 rows; while any decoder is active a scheduled prefill read takes at most 6,144 rows and the decoders earn a decode slice of 12.5% of that read's elapsed time (`kPrefillRowCap`, `kDecodeSlicePermille` in `src/program/serve/prompt_batch.hpp`). With no active decoder the full block applies. |
| `prefill-cpu-share` | engine | 0 to 1 | 0.6 Flash-Next, 0.70 Mistral5 | Share of streamed prompt experts the CPU computes. Fixed, so output is the same run to run. When omitted, Mistral5 uses 1.0 for prompt blocks of at most 128 rows, 0.6 for 129 to 255 rows, and 0.70 otherwise. An explicit value applies to all prompt sizes. |
| `short-read` | engine | tokens | 64 (`0` = off) | Flash-Next and Mistral5. A fresh text part of at most N tokens bypasses the scheduled prompt batch and reads through decode/verify windows when the session has a window wider than one row. It does not wait for prefill-first and does not evict a decoding slot. `0` disables it. |

On x86-64 CPUs with AVX-512F/BW/VL/DQ, Mistral5 computes streamed (non-resident) grouped-MoE experts on a CPU worker pool sized by the shared `auto_pool_workers` topology layout while the GPU computes the resident experts. This covers prompt blocks and decode windows. Workers claim pending w1 ranges before ready w2 ranges. Each expert's w2 becomes ready when its w1 ranges finish. The waiting caller executes tasks too. Host outputs are copied back as partials and combined in selection order. Host math uses FP32 against the GPU exact expert path; summation order differs. Hot w1 groups evaluate four or eight activations per AVX-512 call. Groups of 8 or more rows use one-term BF16 w1 on AVX-512BF16 hosts; smaller groups keep the FP32 and split paths. The GPU slots and pinned RAM complement must hold every planned expert. Startup then permutes every W_down matrix once into a lossless column-major layout. Sparse CPU w2 and GPU sparse verify kernels use that layout. On AVX-512BF16 hosts, single-row w2 uses the exact BF16 w1 output, and two-row through four-row groups use fused AVX-512 paths with w2 `vdpbf16ps` accumulation. `--no-pool` disables host experts. The one-term BF16 w1 path is enabled on AVX-512BF16 hosts, and W_down blobs use the column-major layout when CPU expert assist is active.

Mistral5 uses Q8_0 MMQ for dense prompt projections on blocks of at least 1,024 rows, widths that are multiples of 128 (up to 4,096 for float inputs and 12,288 for the BF16 w2 input), and outputs of at least 128 columns. Exact-width activation quantization covers the 768-column MoE up projection, and non-lossless BF16X weights decode directly into Q8_0. Other projections keep split-BF16.

On the compact native IQ pack, prompt MMQ reads up to 16 experts per batch directly from their device addresses.
Decode projections use `native_mmvq` for Q8_0, Q4_K, IQ4_XS and Q5_K. One `iq_mmvq_batch` launch groups the four quantized GDP inputs.
Wide residual reads and writes, gated RMSNorm, RMSNorm rows and vectors, and the clamped-ReLU² epilogue include Q8_1 quantization.

Grouped prompt experts use one BF16 activation term by default, and `--diag-mistral-moe-terms 2` selects two terms; `--prefill-tc` selects the lossy one-term BF16 projection fallback. Blocks of at least 64 rows use the BF16 tensor-core WY GDP scan; blocks below 64 rows keep the FP32 scan. Mistral5 also accepts the shared `no-pool`, `pool-workers`, `prefill`, `prefill-cpu-share`, `expert-cache`, `vram-reserve-mib`, `vram-elastic`, and `vram-segment-mib` options. MTP ring graphs start at position 1, score the ring in logical order, and use a device-count sparse-attention length for both FP8 and BF16 KV.

## Drafting

Unless `relaxed-drafting` is on, the target verifies each draft. On Mistral5, different window widths can
change [floating-point rounding](../precision/mistral5.md).

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `spec` | engine | integer; Flash-Next and Mistral5: 0 to 8; Qwen3.8-27B: 0 to 16 | 8 with a drafter on Flash-Next and Qwen3.8-27B; 4 with a drafter on Mistral5; 0 without one | Verify windows of at most N tokens. `0` or `1` turns it off. On Flash-Next and Mistral5 the prompt lookup may widen a window by up to 2 tokens (at most 8); `mtp-max-t` caps the drafter's own windows. |
| `suffix-draft` | engine | tokens | 3 (`0` = the drafter only) | Flash-Next, Qwen3.8-27B, and Mistral5. Prompt lookup: fill a window from an earlier repeat of at least N tokens. |
| `draft-costs` | engine | `fixed` or `measured` | `fixed` | Both paths. Window costs the draft policy uses. `fixed` uses a constant cost table for the path, timed on an RTX 4090, and resets the policy's learned counts at each request start, so greedy windows do not move with round times. `measured` learns each size's round time on this machine; two runs of one greedy prompt can then differ. Mistral5 always measures round times. |
| `mtp-max-t` | engine | integer | 0 (= `spec`) | Flash-Next and Mistral5. Caps the drafter's own windows; prompt lookup may still widen up to the model's window ceiling. |
| `draft-vocab` | engine | file | off | Flash-Next, Qwen3.8-27B and Mistral5. Token subset for the drafter head, as little-endian ascending int32 IDs. The target verifier still scores the full vocabulary. On Mistral5 the draft projection reads selected rows from the main output head through a device map, without a VRAM copy. |
| `mtp-window` | engine | cells | Flash-Next: 32768 (`0` = all); Mistral5: 4096 (`0` = every cell); Qwen3.8-27B: 0 (`0` = every cell) | The drafter attends to the last N cells. On Qwen3.8-27B a nonzero N keeps a ring of N + 15 cells (at least 32), so a conversation from such a run is read again rather than parked. On Mistral5 it needs `--spec` 2..8 and a nonzero N below the context keeps a ring of N + 15 cells (at least 32). |
| `relaxed-drafting` | engine (`[P]`) | `true` or 0 to 1 | off | Flash-Next only. **Changes output.** Under sampling, keeps a draft the model gives probability P or more. Greedy, `logit_bias`, JSON and tool calls stay exact. |
| `route-tail-skip` | engine (`[R]`) | `true` or 1 to 9 | off | Flash-Next only. **Changes output.** Skips experts no GPU holds when they rank R or lower in every window entry. Needs the device MoE tail. |
| `route-prior` | engine (`[LAMBDA]`) | `true` or 0 to 16 | off | Flash-Next only. **Changes output.** Adds LAMBDA to held experts' router logits. Needs the device MoE tail. |

Mistral5 counts slots that are decoding, not idle slots or prompt reads. A single decoder uses its usual window policy.
With two decoders, one can draft while both keep a target row. The scheduler gives priority to the eligible decoder
that has waited longer. It tracks the fraction of generated drafts that survive, including predictions discarded before verification.
Below half, a slot waits at least 16 paired rounds between attempts. With three or more decoders, MTP keeps its history but
does not draft. Verification can slow both replies when few predictions survive. See [paired decoding](../../evals/2027-01-02/paired-mtp/).

## Parallel slots

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `parallel` | entry | 1..8 | 1 | Serve N requests at once. Sets the engine's `batch`. Each slot holds `max-context / N`; with `kv-resident`, each slot keeps only those cells in VRAM. Mistral5 shares the VRAM expert cache and prompt workspace. It packs up to 8 decode rows. With `kv-resident`, each slot keeps the specified target cells in VRAM, pins its tail and maps its indexer from a 4,096-cell floor. |
| `slot-full-context` | entry | switch | off | Give every slot the whole `max-context`, at N times the KV. |

2026-12-29: `queue-limit` bounds the requests waiting for a turn or a free slot on both the single-stream path and `--parallel`. The default 16 awaits a measured burst.

## Conversation cache

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `prompt-cache` | engine | integer | 6 | Conversation checkpoints kept, about 118 MB of RAM each on Flash-Next (page-locked, held from start with one more per slot). `0` reads every prompt from the start and disables Mistral5 BYIELD partial-read parking. |
| `prompt-cache-every` | engine | tokens | 16384 (`0` = off) | Flash-Next and Mistral5. Also checkpoint every N freshly read prompt tokens. |
| `prompt-cache-root` | engine | tokens | 2048 (`0` = never) | Checkpoint the end of the system prompt when it is at least this long. |
| `turn-token` | engine | token id | the pack's | The token that opens a chat turn; checkpoints go at the last one. |
| `tail-role-token` | engine | token id | -1 (off) | A short trailing turn that opens with this token keeps the checkpoint in front of it. |
| `conversation-cache-mib` | engine | MiB | 0 (off) | RAM budget for parked conversations. |
| `conversation-cache-slots` | engine | integer | 4 | Most parked conversations. |
| `conversation-cache-min-free-mib` | engine | MiB | 2560 | Physical RAM kept free when parking. |
| `conversation-cache-min-tokens` | engine | tokens | 0 | Park only conversations of at least this many tokens. |
| `conversation-cache-disk-mib` | engine | MiB | 0 (off) | Disk budget for parked conversations. [running](../running.md#conversations-on-disk---conversation-cache-disk-mib) |
| `conversation-cache-dir` | engine | directory | model cache folder | Another folder for the disk tier. |

Eviction policy (2026-12-29): under the RAM budget and slot cap, the cache evicts parked conversations that were never restored in park order (oldest first). A conversation restored before ranks by saved prefill tokens per byte, scaled by its restore count. Idle slot conversations still leave oldest first.

With `prompt-cache` at least 3, Mistral 5 can keep a second checkpoint for short edits to text prompts.
It saves this checkpoint `short-read` tokens before the final boundary, only after the cached prefix and the root.
This splits the prefill and can slow ordinary appends. The extra checkpoint uses the existing budget and can displace an older turn.
It replaces periodic saves in the final span and does not count as a turn on disk.
Set `short-read` to 0 to disable the extra save.

## Vision

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `vision` | entry | `off`, `dynamic`, `cpu`, GPU number | `off` | Image input. A GPU number runs a sidecar encoder on that card. `cpu` is slow. Needs a model with a vision projector. 32 MiB and 64 megapixels per image. [running](../running.md#vision---vision) |
| `vision-weights` | engine | `resident`, `on-demand` | `resident` | With `dynamic`: where the encoder's weights wait between images. `on-demand` reads them from the model file again for each image and holds no page-locked copy between them: 869 MiB back at idle, 363 to 374 ms per image, and a peak 862 to 871 MiB above `resident`'s (1.7 GiB over its own idle RSS, against `resident`'s 233 MiB). `on-demand` opens the pack by path for each image, so a pack replaced under a running engine leaves the next image reading the new file at the old offset. [running](../running.md#vision---vision) Mistral5 accepts both values: `resident` keeps a page-locked host image and `on-demand` reads the section again for each image. |
| `image-url-host` | server | `HOST` or `HOST:PORT`, repeatable | none | Allow `http(s)` image URLs on this host from other machines. [image sources](image-sources.md) |
| `image-dir` | server | directory, repeatable | none | Allow image files under this directory from other machines. [image sources](image-sources.md) |
| `image-remote-only` | server | switch | off | Treat this machine's requests as remote too. [image sources](image-sources.md) |
| `video-max-tokens` | entry | 64 to 65536 | 8192 | The most image tokens one video takes over all its frames. Video needs `vision` and FFmpeg 6, 7, 8 or 9 on the machine. [running](../running.md#video) |

Diagnostic flags: [diagnostics](diagnostics.md).

## Control vectors

A GGUF control vector added to the residual stream. A request switches it with `experimental_speed_projection`.

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `control-vector` | engine | file | off | Flash-Next and Mistral5. A vector at scale 1. |
| `control-vector-scaled` | engine | `FILE:SCALE[,...]` | off | Flash-Next and Mistral5. Vectors with their scales. |
| `control-vector-layer-range` | engine | `A B` | 1 to last layer | Flash-Next and Mistral5. Layers it applies to, inclusive. |
| `cvec-mode` | engine | `add`, `project` | `add` | Flash-Next and Mistral5. `add`: h += s v. `project`: h -= s (h.v) v. |
| `cvec-dir` | engine | `per-layer`, `single:L` | `per-layer` | Flash-Next and Mistral5. Each layer's own direction, or layer L's everywhere. |
