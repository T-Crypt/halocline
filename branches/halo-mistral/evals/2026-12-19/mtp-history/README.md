# MTP history tile decoding ABBA (2026-12-19, host RTX 4090 450 W)

**No-draft control only.** All four files report `spec=0` and zero drafts. These runs bypass the tile. See the [drafting comparison](../../2026-12-20/history-draft/) for the limits of the active runs.

REF base `20d1888` (`buildbase`, sha 299f7565) vs NEW head `53983aa5` (`build138`, sha b8f0b0ea); Mistral-5-Nano-MXFP4-mtp pack; `halocline-bench -p 1024 -t conv --seed 7 -r 1 -o json --no-windows -- --spec 0 --expert-cache 500`; both arms 130 slots/layer (3640 slots); order A B B A.

| Run | Arm | decode tok/s | decode_ms | ms/window (derived) | prefill engine tok/s |
|---|---|---:|---:|---:|---:|
| A1 | REF | 52.2917 | 22948.2 | 19.1235 | 133.618 |
| B1 | NEW | 52.2675 | 22958.8 | 19.1323 | 135.257 |
| B2 | NEW | 52.2885 | 22949.6 | 19.1247 | 134.079 |
| A2 | REF | 52.2564 | 22963.7 | 19.1364 | 134.460 |

Decode means 52.274 vs 52.278 tok/s (spreads 0.068% / 0.040%); prefill 134.04 vs 134.67 (+0.47%, overlapping spread). No difference beyond spread. Microbench, parity and greedy identity rows are in the PR comments; KLD not run (frozen mistral5 KLD base absent on this host).
