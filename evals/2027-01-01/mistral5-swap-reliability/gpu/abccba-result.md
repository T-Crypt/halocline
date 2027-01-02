# ABCCBA decode speed comparison (2027-01-02 00:28-00:49 MST)

Protocol: fresh server per session, 6 sessions in order A B C C B A, private profile copy from
prof/nemochonk-base.prof each time (never the live learned profile). Temperature 0, fixed prompt,
640 generated tokens (finish length, min 640 >= 512), one unmeasured warm-up (128 tokens), 3 short
measured prompts before and 3 after 3 long prompts (~31,600 tokens each, max 1024). Decode tok/s is
the engine's timings.predicted_per_second in each response. No quantize/convert process at session
start (check_nospeedload.sh; no claim.hit during the window). New port per session 8203-8208.

Arms:
- A = v0.6.0 binary (sha256 312f9c8f...c17b2) with --adapt-swaps 0
- B = fixed binary (sha256 80339c24...e69f1), adaptive swaps on (default)
- C = fixed binary with --adapt-swaps 0

| Arm/session | before median tok/s | before spread (min-max) | after median tok/s | after spread (min-max) |
|---|---|---|---|---|
| A1 | 30.4 | 1.3 (29.5-30.8) | 29.3 | 1.1 (28.6-29.7) |
| A2 | 31.2 | 1.1 (31.1-32.2) | 29.4 | 1.6 (28.5-30.1) |
| A combined median | 31.0 | 1.3 | 29.3 | 1.6 |
| B1 | 73.3 | 15.9 (61.1-77.0) | 80.5 | 3.6 (77.1-80.7) |
| B2 | 81.9 | 14.2 (68.2-82.4) | 81.5 | 6.0 (75.8-81.8) |
| B combined median | 75.2 | 20.6 (61.1-82.4) | 80.6 | 5.6 (75.8-81.8) |
| C1 | 30.5 | 2.7 (29.9-32.6) | 31.1 | 1.0 (30.9-31.9) |
| C2 | 30.3 | 2.9 (29.3-32.2) | 31.0 | 0.2 (30.9-31.1) |
| C combined median | 30.4 | 3.3 (29.3-32.6) | 31.1 | 1.0 (30.9-31.9) |

Logs: logs/abccba.log (each session line), logs/server-abccba-*.log (done lines with hit/acc),
runs/abccba-*/result.json (per step status, usage, timings). Earlier speed-old 00:00-00:06 run is
contaminated and invalid: logs/speed-old.CONTAMINATED.txt, kept as record only.
