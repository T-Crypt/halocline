# Building and testing

Halocline builds on Linux for one compute capability: sm_89, the Ada cards. The build fetches nothing; the ggml and
llama.cpp parts it uses (quantization formats, CPU dot products, MMQ) are in `src/` and `include/halo/ggml/`, under the
MIT licence in `THIRD_PARTY_LICENSES`.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
ninja -C build                       # build/bin/: halocline, halocline-bench, halocline-probe, halocline-vision, halocline-device
```

`-DWERROR=ON` makes project warnings errors. A clean build of all three models takes about 25 minutes on 24 threads; most of
it is device code. A binary run from `build/bin/` finds `serve/` and `data/` in the source tree it was built from.

## Installing

`cmake --install` lays Halocline out like any other program: the five binaries in `<prefix>/bin`, and the server, its
Python tools, the expert profiles and the bench fixtures in `<prefix>/lib/halocline`. The server needs Python 3.11 or
newer with `requirements.txt`; `halocline serve` uses `<prefix>/lib/halocline/.venv` when it exists, else `python3`.

```sh
cmake --install build --prefix ~/.local
python3 -m venv ~/.local/lib/halocline/.venv
~/.local/lib/halocline/.venv/bin/pip install -r ~/.local/lib/halocline/requirements.txt
halocline serve PACK.halo --port 8080        # ~/.local/bin is on PATH
```

Windows users run the same build under WSL2; the setup steps are in [windows.md](windows.md).

To keep several versions side by side, install each into its own prefix (`--prefix ~/opt/halocline-0.5.0`) and put a
symlink to the one you use in a directory on `PATH`. A release archive (`tools/package_release.py`) is the same prefix
in one `.tar.gz`, with a `.sha256` beside it and the commit and toolchain in `lib/halocline/BUILD.txt`.

## What is in the repository

- `src/`, `include/`: the engine.
- `serve/`: the Python server with the OpenAI and Anthropic API and the stats page.
- `tools/`: the converter (`tools/convert/convert.py`), the `.halo` reader (`model_file.py`), the quality gate
  (`ppl_gate.py`), the greedy-identity check and the tokenizer.
- `tests/`: parity and unit tests. `data/`: expert profiles (`data/profiles`) and benchmark fixtures (`data/bench`).

## Building only some models

`-DHALO_MODELS=<ids>` is a semicolon list of architecture ids; the default builds all three (qwen4exp, qwen35, mistral5). A model left out is not compiled
at all: its C++ and CUDA sources, its kernels and its tests are skipped.

| Model | Id |
|---|---|
| Qwen3.8-Flash-Next | `qwen4exp` |
| Qwen3.8-27B | `qwen35` |
| Mistral 5 Nano | `mistral5` |

```sh
cmake -S . -B build -DHALO_MODELS=qwen4exp     # Flash-Next only
cmake -S . -B build -DHALO_MODELS=qwen35       # the 27B only
cmake -S . -B build -DHALO_MODELS=mistral5     # Mistral 5 Nano only
```

An unknown id or an empty list stops the configure and names the valid ids. A pack of a model the build left out fails at
load with the architecture and the ids the build has. The value is kept in the build folder's cache: to change it, pass
the option again.

## Tests

Configure with `-DBUILD_TESTING=ON`, build, and run `ctest --test-dir build`. The suites and what each proves are in
[testing.md](testing.md).

- The CPU suite runs anywhere. Give it a `TMPDIR` with 4 GiB free, not `/tmp` on a small tmpfs.
- CI (`.github/workflows/ci.yml`) builds every target for sm_89 on a GitHub runner with no GPU and runs the CPU suite
  there with `CUDA_VISIBLE_DEVICES=` set, plus the server tests, on each pull request. A CPU test that needs a device fails
  there. The GPU suite, the KLD gate and the SASS record still come from an Ada card.
- The GPU suite needs the card alone. It is the parity check for every kernel.
- Server tests: `python -m unittest discover -s serve/tests -t .` after `pip install -r requirements-test.txt`.
- Tokenizer parity: register `tokenizer_parity` with `-DHALO_TOKENIZER_DIR=<a pack's tokenizer/ directory>`.

## Verifying a pack

Every section of a `.halo` file carries a SHA-256 in the file's directory. Two checks run without the GPU. One reads a
pack against its own directory; the other compares it with the files it was converted from. Both stream, so a 17 GB pack
is never held in memory.

```sh
# every section against the directory, one line per section: name, bytes, ok or BAD
.venv/bin/python tools/model_file.py verify Qwen3.8-27B-UD-Q4_K_XL.halo

# the sections a suspicion names, when hashing all of them is too slow
.venv/bin/python tools/model_file.py verify PACK.halo --section gguf --section meta
```

`verify` prints the header checks the engine makes when it opens a pack (the magic, including the spelling files written
before the rename carry; the version this build reads; the section count; the declared size against the size on disk;
each section's bounds and its 2 MiB alignment), then hashes every section in 64 MiB reads and prints the SHA-256 it got
beside the one the directory holds when they differ. The exit code is 0 when everything matches, 1 when anything does
not, and 2 when the file is missing or a named section does not exist. A progress line on stderr shows where a long
section is, and only on a terminal.

The converter's own check compares a pack with the inputs it was built from, not only tensor by tensor:

```sh
.venv/bin/python tools/convert/gguf_qwen35.py verify PACK.halo SOURCE.gguf [--mmproj PROJECTOR.gguf]
```

It compares every tensor (presence, type, shape, bytes, and the SHA-256 of the source bytes, the pack bytes and the
meta's record); `meta.gguf_kv` against the GGUF's metadata and `meta.sources[0]` against the GGUF's name and size; every
`tokenizer/*` section byte for byte against what the converter writes from the same GGUF (the four tokenizer files, and
`chat_template.jinja` when the GGUF carries `tokenizer.chat_template`); `vision/text_vocab` against the vocab-only GGUF
the converter makes from the source; and, with `--mmproj`, `vision/mmproj` against the projector file, byte for byte.
Without `--mmproj` that one section is not compared, and the command says so.

## Benchmark

`halocline-bench` reads its prompts from `data/bench` (run it from the repository root, or pass `--fixtures DIR`). The
standard benchmark and the fixed preset that fills the community table are in [community.md](community.md):

```sh
halocline-bench --model PACK.halo -- --kv int8 --prefill auto     # the standard protocol
halocline-bench --community --model PACK.halo --submitter NAME    # the comparable row
halocline-bench --hardware                                          # host figures alone
```

The quality gate is the same binary with `--quality N --kld-base FILE`; the method is in
[precision/quality.md](precision/quality.md).
