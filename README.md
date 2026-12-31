<p align="center">
  <img src="assets/halocline-hero.svg" alt="Halocline: a water column split by one bright boundary, with the measured distance to the full-precision model and the speed at 36,000 and 137,000 tokens." width="100%">
</p>

<p align="center">
  <b>Halocline: the engine that hides nothing.</b><br>
  A single-GPU inference engine for large language models on NVIDIA Ada (sm_89) cards.
  It runs sparse and dense models and records the measured cost of every compression step.
</p>

<p align="center">
  <code>status: pre-alpha</code> &nbsp; <code>target: Ada sm_89, one GPU</code> &nbsp; <code>models: Qwen4 family, Mistral 5</code> &nbsp; <code>licence: MIT</code>
</p>

<p align="center">
  <a href="https://github.com/sponsors/T-Crypt"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://ko-fi.com/tcrypt"><img src="assets/donate/kofi.svg" height="44" alt="Support on Ko-fi"></a>
  <a href="https://discord.gg/CkAG4sW58G"><img src="assets/donate/discord.svg" height="44" alt="Join the Discord"></a>
</p>

## What it is

Halocline is a single-GPU inference engine for NVIDIA's Ada generation (compute capability 8.9, sm_89). It targets
every Ada card, from the RTX 4090 and the 24 GB cards to the L40S and the L4, and uses one GPU per process: there is
no multi-GPU split, no tensor parallel and no NVLink. The model families run as architecture adapters in one binary.
Qwen4 is the first family; Mistral 5 joins in 0.6.0.

The engine has two paths. The sparse path runs mixture-of-experts models. Each token uses a small set of experts, and
the experts that do not fit on the card stay in page-locked RAM (RAM the GPU can read directly). The dense path keeps
every layer on the card.

Four models run on `main`:

- The large sparse model is Qwen3.8-Flash-Next. It has 125B parameters with 6B active, a 51B n-gram embedding table
  and a 4B MTP draft layer. The draft head proposes tokens for the main model to check. Unsloth's UD-IQ4_XS pack is
  93,672,359,738 bytes of weights. Of that, 18.2 GiB of experts sit in VRAM and up to 41.3 GiB in page-locked RAM.
- The smaller sparse model is Qwen4-35B-A3B: 35B, 3B active, 256 experts. All of its expert slots stay on the card at
  262,144 tokens.
- The dense model is Qwen3.8-27B. It has 64 layers and no experts, and it stands in for Qwen4-27B until its weights
  exist. Its default context is **262,144 served with q4_0 KV**, a 4-bit cache of past tokens.
- The Mistral 5 model is NemoChonk-Nano-95B-A7B-Preview: 95B total, 6.7B active, 32 Gated DeltaProduct mixers,
  8 sparse-MQA layers, 28 shortcut-latent MoE layers, 3-stream wide residual. Its default pack is native MXFP4 experts
  with the BF16 trunk, served with `--spec 4`; its pack size, speed and KLD are pending the 0.6.0 GPU gate in
  `gates/m5-v060.md`.

The engine copies the published compressed weights as stored. One interim exception remains: 195 `hc_*` tensors are
widened to BF16 at conversion. All four models serve images with `--vision dynamic`.

The server speaks the OpenAI chat completions and Responses APIs, and the Anthropic Messages API. It supports
streaming and tool calls. It has a stats page and no chat UI. One server process serves one model file; `--parallel N` serves up to 8
requests at once. The console runs several models behind one page and one port.

A halocline is a layer in deep water where salinity changes sharply, so the water above and below barely mix. The name
comes from that layer. The engine's numbers measure a similar boundary: the difference between a model's BF16 output
and its output from compressed weights.

## Requirements

- One NVIDIA Ada GPU with compute capability 8.9 (any Ada card: RTX 40 series, RTX 6000 Ada, L40S, L4). The build
  refuses anything else. The reference card is an RTX 4090 with 24 GB of VRAM at a 350 W power limit.
- Linux x86-64 and the CUDA toolkit. The reference machine runs Arch Linux and CUDA 13.4.
- 64 GB of RAM and a fast NVMe disk for the Flash-Next pack. The pack holds up to 41 GiB of experts in page-locked
  RAM, and the engine reads its n-gram lookup table from disk while it reads a prompt.
- The dense 27B pack keeps every layer on the card, so it does not need 64 GB of RAM for experts.

Other Ada cards build, but the split of experts between the card and RAM, the cache size and every speed number change
from card to card. Nobody has measured a smaller Ada card. The reference machine is in [docs/internal/SPECS.md](docs/internal/SPECS.md).

Windows users run the same Linux build under WSL2. The setup is experimental; see [docs/windows.md](docs/windows.md).

## Quick start

These steps take a clean checkout to a served dense model. For a sparse model, use the pack commands in the model
guides under [docs/models](docs/models/index.md).

### 1. Check the card

```sh
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

The output has to include `8.9`. The build refuses anything else.

### 2. Build

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON
ninja -C build
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

The binaries land in `build/bin/`. A clean build takes about 25 minutes on 24 threads. See
[docs/building.md](docs/building.md) for install targets, partial model builds and the release archive.

### 3. Test

Run the GPU suite with nothing else on the card.

```sh
ctest --test-dir build -L cpu -j 16
ctest --test-dir build -L gpu -j 1
.venv/bin/python -m unittest discover -s serve/tests -t .
```

The CPU suite covers the code that runs on the host, the file formats and the tokenizers. The GPU suite checks each
GPU kernel against a CPU reference. The server suite covers the Python server.

### 4. Convert the dense pack

Download `Qwen3.8-27B-UD-Q4_K_XL.gguf` and `mmproj-BF16.gguf` from
[unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF). Then convert the vision pack and compare
it with the GGUF it came from:

```sh
.venv/bin/python tools/convert/convert.py --gguf Qwen3.8-27B-UD-Q4_K_XL.gguf \
    --mmproj mmproj-BF16.gguf --out Qwen3.8-27B-UD-Q4_K_XL-vision.halo
.venv/bin/python tools/convert/gguf_qwen35.py verify Qwen3.8-27B-UD-Q4_K_XL-vision.halo \
    Qwen3.8-27B-UD-Q4_K_XL.gguf --mmproj mmproj-BF16.gguf
```

### 5. Check quality

Download `qwen38-27b-bf16-base.kld` (12.7 GB) from
[basalt-kld-bases](https://huggingface.co/datasets/jesdga/basalt-kld-bases). Check its SHA-256 against
[the precision page](docs/precision/qwen38-27b.md), then score the pack:

```sh
build/bin/halocline-bench --model Qwen3.8-27B-UD-Q4_K_XL-vision.halo --quality 100 \
    --kld-base qwen38-27b-bf16-base.kld -- --kv int8
```

The reference machine reads mean KLD 0.00582 and top-1 96.67%. The pack copies the GGUF's tensors as stored, so your
result should land close to that. A clear gap points at the conversion or a bug: open an issue with the full output.

### 6. Serve

```sh
build/bin/halocline serve Qwen3.8-27B-UD-Q4_K_XL-vision.halo --host 127.0.0.1 --port 8093 \
    --spec 8 --long-context --vision dynamic
```

That is the default dense profile: 262,144 tokens, a 4-bit cache of past tokens, MTP drafting and vision on the card.
Without `--port`, the server listens on 8080.

## Serve and use

OpenAI and Anthropic clients use `http://127.0.0.1:8093/v1`. The same address in a browser shows the stats page. The
server binds to loopback by default and makes an API key in `~/.config/halo/api.key` on its first start. Since 0.5.4 a
request from the network needs the key; a program on the same machine still passes without it, with a warning. Read
[API key](docs/configuration/index.md#api-key) before you expose the server or pass `--no-api-key`.

One server process serves one model file. `--parallel N` serves up to 8 requests at once; the shared context is split
across the requests unless you pass `--slot-full-context`. See [docs/running.md](docs/running.md) for how sessions keep
their cache, the server log, saved conversations, sleep and memory limits.

To run the server beside other models under [llama-swap](https://github.com/mostlygeek/llama-swap), add one entry with
the `cmd` above and its `proxy` port. To run several models on one card, use [the console](docs/console.md): one page
and one port that loads, swaps and watches them.

To use another Ada card, run `build/bin/halocline-bench --community --model PACK.halo --submitter NAME` and open a
pull request with the row it adds. [docs/community.md](docs/community.md) explains the preset and what a row records.

## Measurements

BF16 is the full-precision version of the model. KLD measures how different two probability distributions are. Lower is
closer. Mean KLD to BF16 is the average difference between a pack's output and the BF16 model's output. Top-1 is the
share of positions where the pack picks the same most likely token as the BF16 model. Every number names the run that
produced it, and [the research site](https://t-crypt.github.io/halocline/) has the full record with a source line for
each value.

| Model | Weights | Mean KLD | Top-1 | Run |
|---|---|---:|---:|---|
| Qwen3.8-Flash-Next | UD-IQ4_XS | 0.08195 | 90.45% | [`halocline-kv-kld`](evals/2026-11-17/halocline-kv-kld/) |
| Qwen4-35B-A3B | UD-Q8_K_XL | 0.02164 | 93.98% | [`a3b-q8kxl-kld`](evals/2026-12-06/a3b-q8kxl-kld/) |
| Qwen3.8-27B | UD-Q4_K_XL | 0.00582 | 96.67% | [`halocline-dense-quality`](evals/2026-11-17/halocline-dense-quality/) |
| Mistral 5 Nano | native MXFP4 experts, BF16 trunk | not yet measured | not yet measured | pending `gates/m5-v060.md` |

The dense pack is at parity with [llama.cpp](https://github.com/ggml-org/llama.cpp) on the same weights: 0.00582 with
an 8-bit cache against llama.cpp's 0.00573 with a 16-bit cache. Flash-Next is 4.6 times larger than the dense model.
Its mean KLD is 0.0820 against the dense model's 0.0058. No Mistral 5 KLD run is recorded yet: its self-reference
base and the 100-chunk gate are in `gates/m5-v060.md`.

The site also has prompt-reading and generation speed for every profile, the cache-format comparisons, the long-context
tests at 36,000 and 137,000 tokens, and the open work. The raw runs are in `evals/`; the per-kernel machine-code hashes
are in `gates/`.

## Branches

`main` is the default install and the branch this README describes. Seven research branches add other weights. Install
none, one or more, alone or beside `main`. Only `main` is supported; the others are published for people to build and
test on their own. Each branch keeps its own docs, configs and data under `branches/<name>/`, and its README lists its
model, weights and the engine changes it needs.

| Branch | What it adds | Status |
|---|---|---|
| [`main`](https://github.com/T-Crypt/halocline/tree/main) | Four models across two families, sparse and dense, with the packs and flags in this README. | supported |
| [`halo-ista`](https://github.com/T-Crypt/halocline/tree/halo-ista) | A smaller expert pool for Ada cards with less VRAM, built on ISTA-DASLab's bit allocation. | experimental |
| [`halo-cyber`](https://github.com/T-Crypt/halocline/tree/halo-cyber) | The dense path on OrcaRouter's Cyber 27B, byte-identical, at 262,144 tokens. | research |
| [`halo-inkling`](https://github.com/T-Crypt/halocline/tree/halo-inkling) | Inkling 2 Mini, a 26B model from Thinking Machines, on its own forward. | experimental |
| [`halo-uncensored`](https://github.com/T-Crypt/halocline/tree/halo-uncensored) | Abliterated and uncensored models, starting with HauhauCS's Qwen3.8-27B Uncensored Aggressive. | research |
| [`halo-mistral`](https://github.com/T-Crypt/halocline/tree/halo-mistral) | The Mistral 5 research line and its eval history; Mistral 5 runs on `main` from 0.6.0. | research |
| [`halo-deep`](https://github.com/T-Crypt/halocline/tree/halo-deep) | The DeepSeek-V4.1-Flash adapter, opt-in with `HALO_MODELS`. Its guide is `docs/models/deepseek41.md` on that branch. | research |
| [`halo-nvidia`](https://github.com/T-Crypt/halocline/tree/halo-nvidia) | NVIDIA Nemotron-Cascade 30B-A3B on its own forward. | research |

Each branch builds from its own clone and serves on its own port. `main` uses 8092 and 8093; the research branches use
8094 to 8099. Without `--port`, `halocline serve` listens on 8080.

## Documentation

| Where | What |
|---|---|
| [docs/models](docs/models/index.md) | Model guides: shapes, packs, flags and numbers. |
| [docs/precision](docs/precision/index.md) | What each compression step costs and how the quality check works. |
| [docs/building.md](docs/building.md) | Build, install, tests, pack checks and benchmarks. |
| [docs/windows.md](docs/windows.md) | Windows via WSL2: setup, differences and the experimental status. |
| [docs/running.md](docs/running.md) | Server start-up, parallel requests, the log, the stats page, sleep and memory limits. |
| [docs/clients.md](docs/clients.md) | Client config files for Claude Code and Codex, and what is not qualified yet. |
| [docs/configuration](docs/configuration/index.md) | Every setting, security, GPU choice, documents and sampling. |
| [docs/console.md](docs/console.md) | The console: one page and one port for every model on the machine. |
| [docs/hosting.md](docs/hosting.md) | CPU, RAM and PCIe: what makes the sparse path faster and what to measure. |
| [docs/community.md](docs/community.md) | The community benchmark and its fixed preset. |
| [docs/testing.md](docs/testing.md) | Every check, what it proves and what is missing. |
| [docs/roadmap.md](docs/roadmap.md) | The ordered open work, with accept criteria. |
| [docs/changelog](docs/changelog/index.md) | Released versions and what changed. |
| [docs/internal](docs/internal/README.md) | Working notes: the reference machine, the recipe, the port notes and the research. |
| [The research site](https://t-crypt.github.io/halocline/) | The measured record: quality, speed, context and the run behind each number. |
| `evals/` | Every measurement: the command, the raw data and the log. |
| `gates/` | Per-kernel machine-code hashes for each build step. |

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before you write code. The scope is Ada sm_89, one GPU, and the supported
model adapters (Qwen4, Mistral 5) on Linux x64. A change merges only when the builds in this README keep their speed
and quality within the measured range. The full checks are in [docs/testing.md](docs/testing.md).

Report a security issue privately through [SECURITY.md](SECURITY.md). Do not open a public issue for a
vulnerability.

## Lineage and licence

Halocline starts from a one-time snapshot and has no upstream after it. The code comes from:

- [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors (MIT), the engine that keeps experts in RAM.
- [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (MIT), the multi-model engine forked from Strata.
- [basalt_ada](https://github.com/Ex3c4Def/basalt_ada) (MIT), the Ada port of Basalt.
- [Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0), tile layouts in several GPU kernels.
- [Unsloth](https://huggingface.co/unsloth) for the GGUFs and [Qwen](https://huggingface.co/Qwen) for the models, each
  under its own licence.

The original notices are in `LICENSE` and `THIRD_PARTY_LICENSES`. [docs/internal/LIFTS.md](docs/internal/LIFTS.md)
records the snapshot. Halocline is MIT.

<img src="assets/halocline-divider.svg" width="100%" alt="">

<p align="center"><sub>Measurements from the reference machine, 2026-11-16 to 2026-12-20. The repository holds the runs.</sub></p>
