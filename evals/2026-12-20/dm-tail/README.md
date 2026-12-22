# FP32 mix layout

The test checks whether the mix overlaps the live hyper-connection rows. It uses a synthetic top-1 geometry for one token without an expert source. The default geometry must still fit. The test does not run a top-1 router.

The [layout output](layout.txt) covers both KV modes on an RTX 4090. Each of the four layouts passed all 452 cases on the candidate. The base accepted the synthetic carve because it allocated the mix separately. Removing only the lower-bound check from the candidate also made both overlap assertions fail in each layout. The default controls passed throughout.

The base was `93fa64f4fbb897049e1126c33fff22696a6f6ce6`. The candidate was `ef1080caa70cbf068f5532d395d862b7b565867e` with the test in this change. The builds used Release and sm_89. The two negative controls compiled the candidate test and the corresponding `layout.cpp` against each build's libraries. The candidate ran through CTest.

Run `bash steps.sh BASE UNGUARDED CANDIDATE` under a GPU lease. Supply the three layout executables in that order. For the unguarded control, omit only `if (reinterpret_cast<uint8_t*>(m.mixed) < base + h.used) return false;` in a scratch copy of `layout.cpp`.

These checks cover allocation only. They do not measure throughput or test asynchronous downloads.
