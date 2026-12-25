# Prompt workspace ABBA screening (2026-12-19, host RTX 4090 450 W)

REF: main `4275fc5` (`buildmain`, sha 6710cb12). NEW: branch head `b60609b4` (`build117`, sha 754be3c1). Pack: QFN-UD-IQ4_XS-draft64. Bench: `halocline-bench -p 1024 -t conv --seed 7 -r 1 -o json --logs <dir> -- --spec 0 --expert-cache 500 --adapt-swaps 0 --kv int8 --max-context 8192`; both arms 575 slots, 450 W, order A B B A, fresh process per row.

| Run | Arm | tg conv decode tok/s | ms/window | pp1024 engine tok/s |
|---|---|---:|---:|---:|
| A1 | REF | 39.9779 | 25.0138 | 213.182 |
| B1 | NEW | 39.6398 | 25.2272 | 243.231 |
| B2 | NEW | 40.2193 | 24.8637 | 372.539 |
| A2 | REF | 33.9333 | 29.4696 | 169.052 |

Decode: REF mean 36.96 (spread 6.04, A2 slow outlier), NEW mean 39.93 (spread 0.58); NEW is inside the REF spread. Prefill rows are confounded: B2 logged a degraded PCIe probe (6.8 GB/s, pcie_frac 0.19 vs 0.55) and host RAM/SSD spill varied across runs. Screening only; no speed claim. Still to run for this PR: long multi-chunk prompts over 64K, streamed KV, CPU experts with spill, ABBA at --max-context 262144, and ppl_gate --diff; plus the split into per-overlap PRs and the KLD/eval record for the earlier body numbers.
