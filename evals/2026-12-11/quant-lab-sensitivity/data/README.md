# quant-lab data release: Qwen4-35B-A3B sensitivity sweep, 2026-12-11

This directory holds the measured data behind the report `../report.md`. We release the rows,
the recipe, the logs, the scripts and the hashes. We do not release the model weights, the Q8_0
proxy, the five domain KLD bases, the imatrix or the raw held-out text.

## Files

| File | What |
|---|---|
| `sens-q4km-mixB.jsonl` | 44 rows, one per (group, candidate type). Each row carries the per-domain KLD statistics, `dbytes`, and the exact `ppl_args`. |
| `sens-q4km-mixB-base.json` | the base row: the Q4_K_M pack with its pinned types, per-domain statistics. |
| `recipe-qwen4-35b-base.yaml` | the recipe: profile B, the sensitivity candidates, the per-domain noise floors, the eval shape. |
| `logs/g4-S1-*.log`, `logs/g4-S2-*.log` | the five domain bases' self-check (S1) and floor (S2) runs, raw `llama-perplexity` output. |
| `logs/g4-S3-*.log` | the BF16 arm against the Q8_0 bases, security and code, raw output. |
| `logs/g4-summary.txt`, `s2-summary.txt`, `g4-s3-summary.txt` | the summaries of S1, S2 and the BF16 S3 check. |
| `logs/kldbase-sha256.txt` | SHA-256 of each domain KLD base (the binaries are not released). |
| `logs/alloc-report-q4km-same.md` | the allocator report, including the five uncalibrated pairs. |
| `scripts/` | the runbook, the G4/S2/S3 checks, the allocator report script. |

## Protocol in one paragraph

The base is `unsloth/Qwen4-35B-A3B-GGUF` BF16 at revision `85a51187`, carried as a Q8_0 proxy
(8.6245 BPW). The corpus builder draws a profile-B mix (security 0.35, code 0.30, agentic 0.20,
systems 0.10, general 0.05) and holds out 6% of documents before calibration. Each domain gets a
KLD base written by the Q8_0 against its own held-out text: 64 chunks of 512 tokens, 255 scored
positions per chunk, at `-b 2048 -ub 2048`. S1 re-scores the base against itself at the writer's
shape (16 chunks) and reads mean 0.000000; S2 changes only the arithmetic (`-b 1024 -ub 1024`,
20 chunks) and sets the per-domain floor. The sweep replaces one projection group at a time with
Q3_K, IQ4_XS, Q5_K or Q6_K, evaluates 24 chunks x 4 domains, and the allocator gates each
domain's mean delta at 2x the largest step-5 standard error (minimum 0.0005), then adds the p99
tail at weight 0.05.

## Not released, and why

- **Raw held-out text.** The corpus mixes third-party sources with different licences (OWASP
  CC-BY-SA, ATT&CK terms and others). The hashes and the manifest are released instead.
- **The five domain KLD bases (38 GB).** They are derived from Apache-2.0 weights, but the report
  only needs the rows. Ask if you want them published separately.
- **The Q8_0 proxy and the imatrix.** Reproducible from the public Unsloth GGUF and the recipe.

## Licence

The measurements and logs are CC-BY-4.0. The scripts are MIT. The Qwen4-35B-A3B weights are
Apache-2.0 from Qwen. The report is by `quant-lab`.

## Checksums

`sha256sum -c SHA256SUMS` verifies the files above (the script itself excluded).
