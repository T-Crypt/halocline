# Quality: KLD results (Section A3 and Section B4)

100 wikitext-2 chunks, 25,500 scored rows per run, on the RTX 4090 at 350 W on aphotic. Section A3 ran on the final
gate binaries (`halocline-bench` sha256 `cb7bb832...`), one run per pack at `--kv int8`. Section B4 ran on the earlier
`94a258a3` binaries (`halocline` sha256 `99d5e607...`) with `--spec 0`.

## A3. Qwen regression against the published values

| Pack | Mean KLD | Median | p99 | Max | Top-1 | PPL | Base PPL | Expected | Verdict |
|---|--:|--:|--:|--:|--:|--:|--:|---|---|
| Flash-Next UD-IQ4_XS (QFN) | 0.080983 | 0.0192439 | 0.925559 | 5.35298 | 90.62% | 3.22995 | 3.27327 | 0.08098 / 90.62% | MATCH |
| Qwen4-35B-A3B UD-Q6_K_XL (A3B6) | 0.0268701 | 0.00902178 | 0.293962 | 2.49938 | 93.22% | 7.52833 | 7.52568 | 0.02690 / 93.33% | KLD MATCH; top-1 0.11 pp low |
| Qwen3.8-27B UD-Q4_K_XL (D27) | 0.0058224 | 0.00229766 | 0.0600663 | 2.97464 | 96.67% | 6.7336 | 6.74111 | 0.00582 / 96.67% | MATCH |

Logs: `logs/kld-qfn.json`, `logs/kld-a3b6.json`, `logs/kld-d27.json` under `~/halo-gates/rel060/` on aphotic.
A3B6 top-1 93.2235% is 0.11 points below the published 93.33%; it is recorded as measured and lies inside the
published spread. The A4 ABBA paired KLD values were identical to REF on all three packs (see `speed-summary.md`).

## B4. Mistral 5 on the flagship UD-Q8_K_XL pack

Base: `mistral5-bf16-trunk-base.kld`, 13,369,752,820 bytes, sha256
`5aaa770c264c241bdc5ffb2db03779449c047044eaf376ebe67071079be8d3ee`, base PPL 6.9232. The base is the BF16-trunk
self-reference generated from the flagship pack with `--trunk bf16 --spec 0 --kv bf16 --expert-cache 4400
--adapt-swaps 0`; it is not an external BF16 model.

| Arm | Mean KLD | Median | p99 | Max | 95% interval | Top-1 | PPL |
|---|--:|--:|--:|--:|---|---:|--:|
| `--kv bf16` | 0.00119 | 0.00041 | 0.0131 | 0.3502 | [0.00108, 0.00130] | 98.57% | 6.9265 |
| `--kv fp8` | 0.00150 | 0.00058 | 0.0158 | 0.1616 | [0.00139, 0.00161] | 98.37% | 6.9307 |

Logs: `logs/kld-m5-q8-bf16-fix/`, `logs/kld-m5-q8-fp8-fix/` under `~/halo-gates/rel060/` on aphotic. Earlier pre-fix
arms on the older binary (0.00105 / 98.66% bf16; 0.00146 / 98.36% fp8) are not cited: that binary ignored serve-mode
trunk and vision flags.
