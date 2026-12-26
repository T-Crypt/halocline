# Short-prefix bypass ABBA (2026-12-19, host RTX 4090 450 W)

Binary: branch head `034faac0` (`build132`, sha 716b8e59). Pack: Mistral-5-Nano-MXFP4-mtp. Flags on both arms: `--spec 0 --expert-cache 500 --max-context 8192`, both 130 slots/layer (3640 slots). Bench: `halocline-bench -p 1024 -t conv --seed 7 -r 1 --no-windows`; A = `--diag-sparse-force full` wrapper, B = `--diag-sparse-force bypass` wrapper, fresh process per row, order A B B A. Contexts 1238 and 1069 tokens are <= 2048 so the bypass covers every window in B.

| Run | Arm | decode tok/s | decode_ms | ms/window (decode_ms/tokens) | prefill engine tok/s |
|---|---|---:|---:|---:|---:|
| A1 | full | 46.7736 | 25655.5 | 21.380 | 107.529 |
| B1 | bypass | 54.0183 | 22214.7 | 18.512 | 137.137 |
| B2 | bypass | 54.0860 | 22186.9 | 18.489 | 133.101 |
| A2 | full | 52.2899 | 22949.0 | 19.124 | 135.195 |

Means: full 49.53 tok/s (spread 5.52; A1 cold), bypass 54.05 (spread 0.07); both bypass rows above both full rows; warm full A2 52.29 -> bypass +3.4%. Prefill: full warm 135.2 vs bypass 135.1 (no warm gain). Screening run (one fixture, host RAM/SSD tier not pinned); no KLD (frozen mistral5 KLD base absent on this host).
