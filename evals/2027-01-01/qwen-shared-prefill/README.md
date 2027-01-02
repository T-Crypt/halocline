# Shared prompt reads on Halocline 0.6.0

[Host results](host.txt) use `593772137fe2dd433111a0a7b5fe62080abdbb23` with the Release build for `sm_89`.
The comparison changes only the `PromptBatch` header in the test translation unit.
Both executables use the merged test source and libraries. This is not a full engine comparison.

The [scheduler fixture](../../../tests/program/prompt_match_test.cpp) admits two readers before the first forward pass.
Without a decoder they share 16,384 rows. With an active decoder they share 1,024 rows per Qwen pass.
The test disables periodic checkpoints for this case so the checkpoint boundary cannot shorten a read.
Separate cases check the Mistral limit of 6,144 rows, the 12.5% decode interval and cancellation before another window.

The Python tests use simulated engines. They check progress, cancellation, reused prefixes and the transition from prefill to decode.
They do not measure model speed, GPU parity or HTTP fairness under load.
The [device comparison](../qwen-060-device/) covers native scheduling, solo admission, the Flash-Next overlap regression and teacher-forced quality.
The local platform check reports the same telemetry paths as `31939a67`. The other verification steps passed.

## Reproduction

Use a Linux checkout with the test dependencies and a Release build in `build/`.
The commands below use the Ninja build with the CUDA toolkit in `/opt/cuda`.
Run them from the repository root. The first executable must report the failed assertions in `host.txt`.

```sh
cmake --build build --target prompt_match_test
root=$PWD
tmp=$(mktemp -d)
mkdir -p "$tmp/program/serve"
git -C "$root" show 31939a67385f172bc1b05f032a7dd65ba3ecefe3:src/program/serve/prompt_batch.hpp > "$tmp/program/serve/prompt_batch.hpp"
(
  cd build || exit 1
  c++ -O3 -DNDEBUG -std=c++20 -I"$tmp" -I../src/program/serve -I../src -I../include -isystem /opt/cuda/targets/x86_64-linux/include \
    ../tests/program/prompt_match_test.cpp -o "$tmp/before" -L/opt/cuda/targets/x86_64-linux/lib \
    -Wl,-rpath,/opt/cuda/targets/x86_64-linux/lib libserve_shared.a libtiers.a libkernels.a libcore.a libkernels_cpu.a \
    libggml_quants.a libmodel.a libengine_session.a libgrammar.a libtokenizer.a libspec.a -lcudart -lrt \
    tools/vision/libvision_core.a libmodel_file.a libplatform.a -ldl -lcudadevrt -lcudart_static -lrt -lpthread -ldl
)
CUDA_VISIBLE_DEVICES=-1 "$tmp/before"
CUDA_VISIBLE_DEVICES=-1 build/prompt_match_test
python3 -m unittest -v serve.tests.test_prefill \
  serve.tests.test_parallel.ParallelService.test_cold_prompts_share_the_read_phase_and_report_independent_progress \
  serve.tests.test_parallel.ParallelService.test_a_long_read_gives_way_a_bounded_number_of_times \
  serve.tests.test_parallel.ParallelService.test_reads_that_gave_way_in_every_slot_do_not_stall
```
