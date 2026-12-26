# Share BF16 index keys across prefill and verification rows

The BF16 path scores up to 128 query rows per launch. Each block shares keys across up to eight rows.
`score_rows` budgets 8 MiB. It always reserves at least eight rows.
With split-BF16 prefill, BF16 blocks of at least 512 rows reuse the second mixer buffer for head products.
Each query reads only its causal prefix when the kernel combines the four heads.
Single-row decode and FP8 use separate scorers.

## Layout

`indexer_scores_rows_kernel` in `src/models/mistral5/kernels/indexer.cu` stages the queries before any warp exits.
Each warp loads one key position and converts its BF16 components directly to float once.
It reuses that key across eligible rows. Each row keeps its weights, accumulators and original reduction order.
The causal length for row `r` is `n_base + r * n_inc`. The output pitch remains `max_ctx_`.
The top-k kernel orders by descending score and ascending position. Both zero signs tie.
A warp scans the radix histogram. Selection finishes when the last required position ends a bucket.
Bitonic merges use shared memory between warps and register exchanges inside each warp.

## Parity checks

At `8f59a34`, `tests/models/mistral5/indexer_rows_gpu_test.cpp` compared valid score bits with the single-row GPU kernel.
It checked causal padding and ordered top-k indices. The separate `indexer_test.cpp` used float accumulation.
Neither test established agreement with a double precision CPU reference.

The revised tiled test also compares random scores with a double precision CPU reference.
It checks shifted suffixes and forces a tie across the selection cutoff.
The historical results below do not cover these assertions.

## Evidence and limits

The [standalone report](https://github.com/T-Crypt/halocline/pull/133#issuecomment-7873593407) describes GPU parity, a warm kernel profile and fixed-placement greedy identity at `51f48c8`.
Its claim of a double precision CPU comparison was incorrect.
The [combined run](https://github.com/T-Crypt/halocline/pull/133#issuecomment-7875025738) covers synthetic inputs, not model quality.
The [ABBA files](results/tiled-indexer/) cover prefill and single-row decode without drafting.
They do not measure long-prefix verification or establish a regression bound.
Register pressure and long-prefix verification timing remain unreported.
