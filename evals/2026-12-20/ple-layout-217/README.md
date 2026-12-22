# PLE workspace across readiness changes

The previous layout reserved separate embeddings and a normalized row only when PLE was ready. The sizing and allocation code agreed, so checking the fit alone missed this cost.

The test opens a single BF16 row through the mapped GGUF reader. It checks a disabled session, a session missing only the convolution weight and a ready session. The CPU case checks the reader and the readiness transitions. The GPU cases use device information for planning. They do not launch PLE inference or measure speed.

[Base](base.txt) fails the ready-state equality in every mode. [Candidate](candidate.txt) passes the same assertions and the original chunk sweep. Each mode checks both source states and both resident and streamed KV. Compare `needed`, `used` and `cap` within the same tuple. `needed` includes sizing slack. `cap` excludes it.

| Chunk tokens | Base ready minus disabled | Candidate ready minus disabled | Base disabled minus candidate disabled |
| ---: | ---: | ---: | ---: |
| 1 | 51,712 B | 0 B | 10,752 B |
| 63 | 686,592 B | 0 B | 645,632 B |

The last column isolates the two mixed images. Each old reservation included a 256-byte guard even for an aligned payload (`src/models/qwen4exp/prefill/layout.hpp`, `Alloc::take`). The normalized row does not scale with chunk length. These are layout counts, not measurements of free VRAM.

## Reproduce

Use two clean copies at the source revisions in [run-record.txt](run-record.txt). Apply the cumulative diff from `f334bfd71d` to this revision to both copies. Include only `CMakeLists.txt` and `tests/models/qwen4exp/prefill/prefill_layout_test.cpp`. Keep the base production code unchanged. The test files differ at the original sweep's source-capacity assertion. Check the input hashes in the record.

Use the same sm_89 device under an exclusive lease. From each source root run `bash /path/to/steps.sh base` or `bash /path/to/steps.sh candidate` with this directory's [script](steps.sh). The script checks the expected CTest exit and the [state rows](check.py). The base failure is intentional. The candidate must pass without skips. The script does not change services.
