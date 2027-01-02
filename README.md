<p align="center">
  <img src="assets/halocline-hero.svg" alt="Halocline: a water column split by one bright boundary, with the measured distance to the full-precision model and the speed at 36,000 and 137,000 tokens." width="100%">
</p>
<p align="center">
  <b>Halocline: the engine that hides nothing.</b><br>
  A single-GPU inference engine for large language models on NVIDIA Ada (sm_89) cards.
  It runs sparse and dense model families and records the measured cost of every compression step.
</p>
<p align="center">
  <code>status: pre-alpha</code> &nbsp; <code>version: 0.6.2</code> &nbsp; <code>target: Ada sm_89, one GPU</code> &nbsp; <code>models: Qwen4, Mistral 5</code> &nbsp; <code>licence: MIT</code>
</p>
<p align="center">
  <a href="https://github.com/sponsors/T-Crypt"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://ko-fi.com/tcrypt"><img src="assets/donate/kofi.svg" height="44" alt="Support on Ko-fi"></a>
  <a href="https://discord.gg/CkAG4sW58G"><img src="assets/donate/discord.svg" height="44" alt="Join the Discord"></a>
</p>

## What it is

Halocline is a single-GPU inference engine for NVIDIA's Ada generation (compute capability 8.9, sm_89). It targets
every Ada card, from the RTX 4090 and the 24 GB cards to the L40S and the L4, with one GPU per process: no multi-GPU
split, no tensor parallel and no NVLink. Model families run as architecture adapters in one binary.

The engine has two paths. The sparse path runs mixture-of-experts models: each token uses a small set of experts, and
the experts that do not fit on the card stay in page-locked RAM. The dense path keeps every layer on the card. The
converter copies the published compressed weights as stored. One interim exception remains: 195 `hc_*` tensors are
widened to BF16 at conversion.

Mean KLD to BF16 is the average difference between a pack's output and the BF16 model's output; top-1 is the share of
positions where the pack picks the same token as the BF16 model. Every number names the run that produced it, and the
[research site](https://t-crypt.github.io/halocline/) holds the full record.

## Models on main

| Model | Path | Arch id | Weights | Guide |
|---|---|---|---|---|
| Qwen3.8-Flash-Next | sparse | `qwen4exp` | Unsloth UD-IQ4_XS: 93,672,359,738 bytes of weights; 125B parameters with 6B active, a 51B n-gram embedding table and a 4B MTP layer | [Guide](docs/models/qwen38-flash-next.md), [Precision](docs/precision/qwen38-flash-next.md) |
| Qwen4-35B-A3B | sparse | `qwen4exp` | Unsloth UD-Q8_K_XL (default), UD-Q6_K_XL or UD-IQ4_XS; Qwen4-35B-A3B: 35B, 3B active, 256 experts | [Guide](docs/models/qwen4-a3b.md) |
| Qwen3.8-27B | dense | `qwen35` | Unsloth UD-Q4_K_XL or UD-IQ4_XS; 64 layers, no experts; stands in for Qwen4-27B until its weights exist; **262,144 served with q4_0 KV** | [Guide](docs/models/qwen38-27b.md), [Precision](docs/precision/qwen38-27b.md) |
| Mistral 5 Nano 95B-A7B | sparse | `mistral5` | NemoChonk-Nano-95B-A7B-Preview; exact MXFP4 experts with a near-BF16 trunk (1,041 BF16 tensors, 11 Q8_0); flagship Unsloth UD-Q8_K_XL; optional MXFP8 trunk | [Guide](docs/models/mistral5.md), [Precision](docs/precision/mistral5.md) |

Vision packs for all four models serve images with `--vision dynamic`. Community fine-tunes of supported models,
including uncensored variants, run through the same architecture adapters from their packs.

## Releases

**0.6.2** (2027-01-02): Mistral 5 adaptive expert swap reliability and the Mistral 5 glass-box water column, with
server fixes and a GDP prefill initialization fix; the full entry is [docs/changelog/0.6.2.md](docs/changelog/0.6.2.md).

- Adaptive expert swaps no longer keep stale slot mappings after a VRAM shrink and regrowth: wrong expert bytes and
  the `cannot keep an evicted expert in RAM` failure are fixed (#276, #287).
- The console shows the Mistral 5 glass-box water column; the shared telemetry mapping uses the platform boundary
  (#286, #288).
- Buffered and streaming tool progress in `/slots`, less repeated prompt and stream work, recent session slots
  protected on reuse, and the GDP prefill vector initialized (#279, #280, #281, #285).

**0.6.1** (2027-01-01): a console patch release; the full entry is [docs/changelog/0.6.1.md](docs/changelog/0.6.1.md).

- The glass-box water column stays live after a torn telemetry read or a skipped stream frame, and empty states name
  why no page is shown: no model, loading or failed, no page, or an engine that writes no telemetry page.

**0.6.0** (2026-12-31): the full entry is [docs/changelog/0.6.0.md](docs/changelog/0.6.0.md).

- Mistral 5 Nano joins `main` with its own adapter (`src/models/mistral5/`), converter (`tools/convert/mistral5.py`),
  MXFP8 trunk converter and runtime path, and the `r6144t125` bounded prefill scheduler.
- Exact speculative sampling and drawn drafts on the sparse path (#162, #165, #170); shared prefill workspace
  (#211-#220); mixed Q6_K mid-chain on sm_89; A3B MoE tail and glue at n_ff 512 including UD-IQ4_XS.
- Serve batch: `GET /v1/models/{id}`, `/tokenize`, `POST /v1/completions`, `stream_options.include_usage`, typed
  errors, `--queue-limit`, reuse-ranked parked-conversation eviction and client configs (#260-#274).
- Console glass-box telemetry page and Halocline column; the research site carries the Mistral 5 page and the
  model-family roadmap.
- Dropped: the `few_mmq` dense tile failed its GPU gate; the existing MMVQ path stays.

The 0.6.0 GPU release gate on the reference card passed all three sections
([gates/m5-v060.md](gates/m5-v060.md); records in
[evals/2026-12-31/release-0.6.0/](evals/2026-12-31/release-0.6.0/README.md); raw logs:
`~/halo-gates/rel060/RESULT.md` on aphotic). Section B (Mistral 5): 23 of 23 GPU tests, the UD-Q8_K_XL serve smoke,
pinned greedy identity, and the 100-chunk KLD against the BF16-trunk self-reference: 0.00119 mean / 98.57% top-1 with
BF16 KV, 0.00150 / 98.37% with FP8 KV. Section A (Qwen regression against v0.5.5): GPU suite 156 passed, 2 skipped,
0 failed of 158; greedy identity identical on six arms (QFN, A3B6, A3BB, A3B8, A3B8 `--spec 0`, D27 `--spec 0`);
100-chunk KLD QFN 0.08098 / 90.62%, D27 0.00582 / 96.67%, A3B6 0.02687 / 93.22% (top-1 0.11 pp under the published
93.33%); ABBA at 350 W PASS on QFN, D27 and A3B6 (A3B6 after re-judge with the `tg_conv` expectation corrected to
117). Section C: `telemetry_shm_test` ok and the live page packed with a viewer (`magic=0x48414c4f`, version 1,
24,576 nonzero cells). The spec-stack `sampling_dist` arms and the prefill-stack extra runs are still finishing. The
changelog lists what is measured and what is not.

**Pending levers (after 0.6.2):** include the 2-bit head shortlist, dual-stream overlap, weighted per-layer `.prof`,
GDP mid-chain fusion, tensor-core-fast `mxfp8_proj`, an AVX2-VNNI MXFP4 CPU expert kernel, the DFlash2 drafter, #251,
a 27B drafter, and the A3B-Halo-24GB recipe and imatrix. Mistral 5 is the new family in 0.6.0. Muse-Glimmer-1.5 dense
follows later on the 27B dense line. DeepSeek and NVIDIA model families are not planned for main soon, until they run
reliably on our hardware. `main` is the supported branch; open work and branches are in
[docs/roadmap.md](docs/roadmap.md).

## Requirements

- One NVIDIA Ada GPU with compute capability 8.9 (any Ada card: RTX 40 series, RTX 6000 Ada, L40S, L4). The build
  refuses anything else. The reference card is an RTX 4090 with 24 GB of VRAM at a 350 W power limit.
- Linux x86-64 and the CUDA toolkit (reference: Arch Linux, CUDA 13.4). The Flash-Next pack needs 64 GB of RAM and
  a fast NVMe disk (up to 41 GiB of experts in page-locked RAM); dense packs keep every layer on the card.
- Other Ada cards build, but expert placement, cache size and speed change per card; no smaller Ada card has been
  measured yet.

Windows users run the Linux build under WSL2: [docs/windows.md](docs/windows.md).

## Quick start

Build, convert and serve the dense 27B model; the other models and flags are in [docs/models](docs/models/index.md).

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON
ninja -C build
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
ctest --test-dir build -L cpu -j 16
```

Download `Qwen3.8-27B-UD-Q4_K_XL.gguf` and `mmproj-BF16.gguf` from [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), then convert:

```sh
.venv/bin/python tools/convert/convert.py --gguf Qwen3.8-27B-UD-Q4_K_XL.gguf \
    --mmproj mmproj-BF16.gguf --out Qwen3.8-27B-UD-Q4_K_XL-vision.halo
```

Score it against `qwen38-27b-bf16-base.kld` from [basalt-kld-bases](https://huggingface.co/datasets/jesdga/basalt-kld-bases) (SHA-256 in [docs/precision/qwen38-27b.md](docs/precision/qwen38-27b.md)):

```sh
build/bin/halocline-bench --model Qwen3.8-27B-UD-Q4_K_XL-vision.halo --quality 100 \
    --kld-base qwen38-27b-bf16-base.kld -- --kv int8
```

Serve it; OpenAI and Anthropic clients use `http://127.0.0.1:8093/v1`, and the flags are the default dense profile.

```sh
build/bin/halocline serve Qwen3.8-27B-UD-Q4_K_XL-vision.halo --host 127.0.0.1 --port 8093 \
    --spec 8 --long-context --vision dynamic
```

See [docs/building.md](docs/building.md) for build options, [docs/running.md](docs/running.md) for the server,
[API key](docs/configuration/index.md#api-key) for network access, and [docs/console.md](docs/console.md) to run
several models on one card.

## Documentation

| Where | What |
|---|---|
| [docs/models](docs/models/index.md), [docs/precision](docs/precision/index.md) | Model guides; what each compression step costs and how quality is measured. |
| [docs/building.md](docs/building.md), [docs/running.md](docs/running.md) | Build, install, tests, pack checks; server start-up, parallel requests, log and memory limits. |
| [docs/configuration](docs/configuration/index.md), [docs/console.md](docs/console.md) | Every setting and security; the console, one page for every model on the machine. |
| [docs/clients.md](docs/clients.md), [docs/hosting.md](docs/hosting.md), [docs/windows.md](docs/windows.md), [docs/community.md](docs/community.md) | Client configs; CPU, RAM and PCIe notes; WSL2; the community benchmark. |
| [docs/testing.md](docs/testing.md), [docs/roadmap.md](docs/roadmap.md), [docs/changelog](docs/changelog/index.md) | Every check; ordered open work and branches; released versions. |
| [docs/internal](docs/internal/README.md), [The research site](https://t-crypt.github.io/halocline/) | Reference machine, recipe and research; the measured record with each run. |
| `evals/`, `gates/` | Every measurement; per-kernel machine-code hashes per build step. |

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before you write code. The scope is Ada sm_89, one GPU, and the supported
model adapters (Qwen4, Mistral 5) on Linux x64. Report a security issue privately through [SECURITY.md](SECURITY.md).

## Lineage and licence

Halocline starts from a one-time snapshot and has no upstream after it. It comes from
[Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors (MIT), [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (MIT), [basalt_ada](https://github.com/Ex3c4Def/basalt_ada) (MIT), [Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0), Unsloth's GGUFs, and the Qwen and Mistral models, each under its own licence. Original notices are in `LICENSE` and `THIRD_PARTY_LICENSES`; the snapshot is recorded in [docs/internal/LIFTS.md](docs/internal/LIFTS.md). Halocline is MIT.

<img src="assets/halocline-divider.svg" width="100%" alt="">

<p align="center"><sub>Measurements from the reference machine. The repository holds the runs.</sub></p>
