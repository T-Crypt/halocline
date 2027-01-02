# Qwen4-35B-A3B domain KLD bases: five held-out bases for profile B, 2026-12-10

quant-lab phase 2 scores its tiers against a held-out base per domain, not only against wikitext. This run
writes five: security, code, agentic, systems and general. Each base is the Q8_0 proxy scored against its own
held-out text at the writer's batch shape, so every later tier's KLD is measured from the same starting point.

- Weights: `unsloth/Qwen4-35B-A3B-GGUF` BF16 @ `85a51187`, carried as a Q8_0 proxy (8.6245 BPW, 56.6 GiB,
  3 shards) with the qwen4 floor types (`hc_*`, `attn_*`, the PLE table and output at q8_0).
- Writer: llama.cpp `fb8774a79`, `-b 2048 -ub 2048`, `n_seq` 4 (2048/512), `-ngl 99 -fa on
  -ot per_layer_token_embd=CPU --n-cpu-moe 24 -c 512 -t 16`.
- Corpus: the profile-B held-out text, 6% of docs by the corpus builder (`eval_pct_docs`), 64 chunks of 512
  tokens, 255 scored positions per chunk. The 200-chunk `calib-*.txt` files are the imatrix text; the builder
  holds the eval docs out before the calibration text is drawn.
- Berth batch leases: `quantlab-phase2` (base writes), `quantlab-g4`, `quantlab-s2`, `quantlab-g4-s3` (checks).

| domain | base sha256 | S1 mean | S1 max | S1 same top-1 | S2 mean ± SE | S2 same top-1 |
|---|---|---|---|---|---|---|
| security | `26db10598e94dcb2903bca4bc48d2987006c1a709a8bc6dac1dfd45effaaff80` | 0.000000 | 0.000062 | 99.975% | 0.030341 ± 0.001887 | 92.941% |
| code | `78c510a03216515be5c40bea0f0274e38dc3fbd0fdd355761473f1a0493b242a` | 0.000000 | 0.000055 | 100.000% | 0.012272 ± 0.000689 | 96.098% |
| agentic | `1b302ec55829c479303444ed5410cdc4614a098f1d9668e6be6015176302e5b1` | 0.000000 | 0.000057 | 100.000% | 0.040204 ± 0.005285 | 96.451% |
| systems | `8e5cb41284449b53b08d5977c03529af808fcbac06db48604543cf520e076379` | 0.000000 | 0.000052 | 100.000% | 0.020395 ± 0.000982 | 96.000% |
| general | `5f03a8e0ab36d740221f8ae2586bd06b74f58a0838afef0c15eb157a3e72f7e9` | 0.000000 | 0.000055 | 100.000% | 0.031421 ± 0.003065 | 93.176% |

S1 is the Q8_0 proxy against its own base in the writer's build and batch shape, 16 chunks: the mean reads
0.000000 at six decimals (general prints -0.000000). S2 changes only the arithmetic (`-b 1024 -ub 1024`,
20 chunks) and is the floor for that domain: mean ± 1 SE of one arm. That is a different measurement from the
wikitext entry's floor, which is a range across two arms; the two bands must not be read as the same kind of
range.

The BF16 arm (G4 S3) scores the BF16 shards against the Q8_0 bases, 16 chunks: security 0.036716 mean,
89.877% same top-1; code 0.015233, 95.686%. Both sit close to their S2 floor (0.0303 and 0.0123), so the floor
belongs mostly to the model and the text, not to the batch change. The domain bases rank rungs fairly against
Q8_0. They are not a distance from BF16; only the wikitext panel supports a BF16 claim.

Files: `g4-S1-*.log` and `g4-S2-*.log` are the raw `llama-perplexity` output for the five S1 and S2 arms;
`g4-summary.txt`, `s2-summary.txt` and `g4-s3-summary.txt` are the summaries; `kldbase-sha256.txt` is the hash
list; `steps.sh` reproduces the S1 and S2 arms.
