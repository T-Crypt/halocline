# Shared telemetry mapping

`107ff0c6:include/halo/core/telemetry_shm.hpp:275` opens and maps the shared page outside the platform layer.
The [base check](base-boundary.txt) also flags the engine and test. An open without creation can reset an incompatible header.
The old console closes a short mapping before it reads the size for its error.

The [regressions](regression.txt) compare the two implementations. On the base, the native test supplies the old descriptor
arguments to `telem_map` and `telem_unmap`. All assertions are the same. The console tests use the same inputs on both trees.
The new cases check short files, symbolic links, viewer writes and the handling of a page from another version.
The existing byte offsets, sequence protocol and page size stay the same.

The [interoperability check](check.py) starts a [C++ writer](writer.cpp) linked to the candidate platform library.
It checks that the writer released its file descriptor before the Python reader opens the page.
The console checks the sequence, tiers, prior bits and layer counts. The writer checks the viewer timestamp before it unmaps.
This test uses a temporary file. It does not need an engine or a live console.

## Reproduce

Run these commands from the repository root with the test dependencies installed.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON
ninja -C build -j3
evals/2027-01-02/telemetry-mapping/steps.sh
tools/verify.sh build
python3 -B -m unittest console.tests.test_console serve.tests.test_console_page serve.tests.test_console_figures
```

[Host results](host.txt) include the platform check and the CPU and Python suites. The platform allowlist did not change.
[Build and machine](run-record.txt) identifies the exact files and binaries. No CUDA source changed.

[Device results](gpu.csv) cover the registered GPU suite on one RTX 4090 at 450 W.
`fresh` marks cases run with this build. `identical` uses earlier results with matching commands, binaries and inputs.
The two-GPU test requires another card. The prompt test requires a Qwen3.8-FN-NVFP4 pack.
To run the device suite on an idle card, set `HALO_MISTRAL5_PACK`, `HALO_QWEN35_PACK` and `HALO_QWEN4EXP_PACK`.
Run `ctest --test-dir build -L gpu -j1 --no-tests=error --output-on-failure`.
