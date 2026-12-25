# Per-function PTX: drawn MTP drafts (feat/mtp-drawn-drafts, 2026-12-18)

The `.cu` files the drawn-draft change touches that the greedy path also runs: `sampler.cu` (through
`speculative_pick.hpp`), `q5k_head.cu`, `q6k_head.cu` and `q80_proxy.cu` (through `head_proxy.cuh`). Each `*.before.txt`
is the file at `0093eea` (the step before the kernels), each `*.after.txt` the file after them. One line per function:
the first 16 hex digits of the SHA-256 of its PTX, then its mangled name.

Method: each file compiled with its own object's flags from `ninja -t commands` (so `--use_fast_math` where the build
sets it), `-x cu -ptx -arch=compute_89` in place of `-c` and the code list; the PTX split at each `.entry` / `.func`
header; the module-wide numbering of branch labels (`$L__BB<n>_`) and local depots (`__local_depot<n>`) cleared and
trailing whitespace stripped, so a function's text does not change when another function is added before it.

| File | Before | After | Same | Changed | New |
|---|---|---|---|---|---|
| `q5k_head.cu` | 21 | 22 | 21 | 0 | `q5k_proxy_list_kernel` |
| `q6k_head.cu` | 22 | 23 | 22 | 0 | `q6k_proxy_list_kernel` |
| `q80_proxy.cu` | 8 | 10 | 8 | 0 | `q80_proxy_list_kernel<64>`, `<80>` |
| `sampler.cu` | 18 | 18 | 14 | 4 | none |

The 4 changed `sampler.cu` functions are the sampled path's (`sampler_sort_kernel`, `sampler_fused_kernel<8, 16>`,
`sampler_one_block_kernel`, `sampler_split_merge_kernel`): speculative_pick now divides q by its represented mass, which
runs only on rows with a drawn draft (`SamplerParams::n_drawn`). A greedy request runs `sampler_greedy_kernel` only
(`sample_tokens`, `p.greedy || p.temperature <= 0`), whose PTX is unchanged, as is every function the greedy MTP head
runs (`*_proxy_final_kernel`, `score_kernel`, `q5k_head_top1_kernel`, the head GEMVs). A seeded sampled request runs the
changed sampler kernels with `n_drawn = 0`, so the changed code is not reached; its output identity is a GPU gate.

`src/kernels/cuda/draft_draw.cu` is new and only the drawn path launches it.

## Against origin/main

`main-vs-head.txt`: the same four files compiled from `origin/main` (54cb919) and from the branch head (f8f5143),
with the compiler's anonymous-namespace file digests normalized as well, so a hash depends on a function's own PTX.
`q5k_head.cu` 21 of 21 functions identical plus `q5k_proxy_list_kernel`; `q6k_head.cu` 22 of 22 plus
`q6k_proxy_list_kernel`; `q80_proxy.cu` 8 of 8 plus `q80_proxy_list_kernel<64>`, `<80>`; `sampler.cu` 14 of 18
identical, `sampler_greedy_kernel` among them, and the 4 changed are the sampled path's (S3's drawn-row divide and
S3's move of `drawn_pick` into `speculative_pick.hpp`). `draft_draw.cu` is new: it has no main counterpart and only the
drawn path launches it. A greedy request therefore runs the same PTX as main in every changed file; its MTP graphs
record the same argmax kernels, and only the sampled unseeded path reaches the changed sampler functions.
