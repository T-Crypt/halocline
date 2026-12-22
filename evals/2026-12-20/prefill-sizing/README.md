# Qwen4exp prefill sizing

The base adds `8 << 20` bytes to `Prefill::bytes_needed` and subtracts the same amount in `layout_fits` before the carve. See `src/models/qwen4exp/prefill/layout.cpp:315,352,363` at `93fa64f4`. A successful carve with zero headroom therefore cannot detect the extra allowance. The candidate returns the aligned count and uses it as capacity. It does not change the padding of each allocation.

[layout.txt](layout.txt) contains the output of [check.py](check.py). The checker verifies every base diagnostic and prints one example per mode. All 2,304 base cases report a plan 8,388,608 bytes above capacity. All 2,304 candidate cases pass. The test checks fit and capacity in every case. It checks used bytes against the plan only with an expert source.

At a ring limit of 384, the K-quant fixture expects 256, 384 and 384 slots for 16,383, 16,384 and 16,385 tokens. The fused IQ fixture expects 256 throughout. The test compares the plan with a 256-slot limit at the same token count. Each added slot costs the maximum blob size rounded up to 256 bytes, plus 256 bytes. These assertions test the layout, not kernel execution or throughput.

## Reproduce

Use two clean source directories at the base and head commits in [run-record.txt](run-record.txt). The tree IDs identify the inputs before the test overlay. Copy this revision's `CMakeLists.txt` and `tests/models/qwen4exp/prefill/prefill_layout_test.cpp` into both directories. Check their SHA-256 values against the record. Do not copy production code between directories.

Run these commands in each source directory with the test requirements installed:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DWERROR=ON -DBUILD_TESTING=ON
ninja -C build -j2
ctest --test-dir build -L cpu --no-tests=error -j2 --output-on-failure
```

With exclusive access to an Ada GPU, run the checker from this directory. Set `BASE` and `HEAD` to the two source directories.

```sh
python3 check.py "$BASE/build/prefill_layout_test" "$HEAD/build/prefill_layout_test"
ctest --test-dir "$HEAD/build" -L gpu --no-tests=error -j1 --output-on-failure
```

The GPU suite ran in serial batches under separate leases. The second batch exceeded its lease budget. Two smaller batches replaced it. The record counts each selected test once and lists the skips. The host checks passed except for the tool suite with CUDA hidden. Its bench flag tests query a GPU even for `--print-command`. The same tool suite passed with GPU visibility, apart from the optional vocabulary skip.

This comparison uses no pack. It does not measure the change in cache loans, speed or output quality.
