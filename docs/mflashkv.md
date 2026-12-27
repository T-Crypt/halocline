# MFlashKV backend

This project adds an experimental MFlashKV backend for Halocline QSA KV streaming. It uses the upstream `T-Crypt/Halocline` `main` branch as its base.

## Dependency

The CUDA-local initiator and local target sources are vendored under `third_party/mflashkv` (MIT). The Halocline build uses this tree with `MFLASHKV_IO_DEPTH=128`; no external MFlashKV checkout is needed. The target module is built separately with the kernel toolchain, for example `make -C third_party/mflashkv/target TRANSPORT=local LLVM=1` for a Clang-built kernel, and loaded with one available QID.

## Build

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DBUILD_TESTING=ON -DHALO_MODELS="qwen4exp;qwen35" -DCUDAToolkit_ROOT=/opt/cuda \
  -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build --target halocline mflashkv_layout_test mflashkv_options_test mflashkv_kv_parity -j 8
```

## Tests

```sh
build/mflashkv_layout_test
build/mflashkv_options_test
build/mflashkv_kv_parity
```

`mflashkv_layout_test` and `mflashkv_options_test` run on CPU. `mflashkv_kv_parity` needs the RTX 4090 and the running MFlashKV target. Do not run it without an operator window.

## Enable

Run with `CAP_SYS_RAWIO` and access to `/dev/mflashkv_target`. Use `--mflashkv --kv int8 --kv-resident N` with a positive N.
MFlashKV rejects every other KV format, including the FP16 default. Use a context longer than the resident window to activate streaming.
The backend then replaces the pinned host mirror for the streamed QSA layers.
The local target retires the claimed QID when the process exits. Reload `mflashkv_target` before the next run.

## Current scope

- [Author's measurements](../evals/2026-12-23/mflashkv/run-record.txt) on `terminaltor` (RTX 4090, 450 W), not the reference machine:
  `--kv int8 --max-context 65536 --kv-resident 20480` with a 32768-token prompt.
  Prefill measured 549-550 tok/s on NVMe versus 2231-2262 tok/s with RAM KV.
  Decode measured 66.8-75.1 versus 88.9-91.7 tok/s. Pinned KV RAM fell from 0.77 GiB to 0.00 GiB.
- The backend supports QSA decode append and resolve.
- Prefill stages prior blocks and appends new cells through MFlashKV.
- Conversation snapshot save, restore, copy and verify use ranged MFlashKV I/O. The parity test does not cover these operations.
- Solo verify windows use MFlashKV for streamed layers.
- Batch verify windows refuse MFlashKV explicitly.
- One shared MFlashKV QID is used sequentially by all layers.
- Each Halocline KV block uses two 4 KiB NVMe pages.
- Each allocated NVMe region is zeroed during backend initialization.
- A 128-entry queue submits at most 96 requests per wave; the Optane M10 stops a wave after 102 completions until the completion-queue head advances.
- GPU acceptance requires an operator window.
