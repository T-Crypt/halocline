# Projection storage in the routed output buffer

Run `CUDA_VISIBLE_DEVICES=-1 python3 -B front_control.py` from this directory. Use Python 3.10 or later, Git and GCC on Linux x64. The checkout must contain both commits below. The driver compiles from Git blobs in memory and runs the two binaries in a temporary directory. [host.txt](host.txt) records both output streams, input hashes and compiler arguments. The run used GCC 16.2.1. No model, GPU, service or power setting enters this host calculation.

The base is `93fa64f4fbb897049e1126c33fff22696a6f6ce6`. The candidate is `584900df4928e058adb95c4a0ddc6d2f71c630d7`. Only `src/models/qwen4exp/prefill/layout.cpp` differs among the inputs. The test compiles the complete `Prefill::carve` and `moe_set_bytes` from each revision with the original `Alloc::take`. The fixture disables MMQ and fusion and supplies no expert source. It supplies zero external scratch estimates for GDN and attention. A protected virtual mapping permits address calculation but no payload access. Any CUDA allocation aborts.

The driver uses the chunk list in `tests/models/qwen4exp/prefill/prefill_layout_test.cpp`. It checks the default geometry and `a3b_geometry()` against the kernel widths. Each data row starts with the arm, shape, tokens, experts, intermediate width, embedding width and picks. The MoE byte count and offsets from the region start follow. The offsets name `Dm`, logits, gate, up, hidden and shared in that order. The independent cursor also checks `sg` and the routing buffers.

Across [28 pairs](host.txt), logits start at `Dm` only on the candidate. At 32,768 tokens the fallback MoE count decreased by 276,825,088 bytes for Flash-Next and 201,327,616 bytes for A3B. These are differences between the corresponding `base` and `head` rows in [host.txt](host.txt). They measure the MoE count, not peak memory. Other users can determine the shared region size.

The front contains `T*(K-1)` rows of `N` floats each. The four synthetic `boundary` rows in [host.txt](host.txt) vary only the expert count at one token. Exact fits succeed. One extra logit increases the padded charge by 256 bytes. Both larger cases reject the hidden allocation even though the full `Dm` could hold it. These are not supported pack geometries.

This control does not test stream ordering, device parity, output identity or speed.
