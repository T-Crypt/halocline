# Appendices: external blueprints, verbatim

**These are unverified external drafts with known defects. They are not plans.** The maintainer brought them to the
2026-12-08 and 09 research session, and each file keeps the original text word for word below a warning header. The
session reviewed every one and rejected most of the engineering in them. Read the reviews and the ranked plan first:
[`../README.md`](../README.md).

| Appendix | File | Reviewed in | Kept from it |
|---|---|---|---|
| A | [`split-hadamard-fp8-qsa-sm89.md`](split-hadamard-fp8-qsa-sm89.md) | [`../kv-format.md`](../kv-format.md) | Part 1's route record/replay harness, as a spec |
| B | [`post-day4-dmtp-shadowkv-27b-prefill.md`](post-day4-dmtp-shadowkv-27b-prefill.md) | [`../post-day4-review.md`](../post-day4-review.md) | the track list, re-ranked |
| C | [`track1-dmtp-dflash2-detail.md`](track1-dmtp-dflash2-detail.md) | [`../post-day4-review.md`](../post-day4-review.md) | the DFlash2 config constants and weight inventory |
| D | [`kv-resident-500k-1m-plan.md`](kv-resident-500k-1m-plan.md) | [`../post-day4-review.md`](../post-day4-review.md#appendix-d---kv-resident-at-500k-1m) | the optional page-packed host record |

Known defects across the set, in brief: FP8 KV after rotation loses to int8; the 4090 FP8 and INT8 figures run 2x high;
KVLinC, Detent, VSRAQ and ShadowKV do not say what the drafts cite them for; the attention and verify kernels sync once
per key or run on one CTA; none of the code has compiled; the projected tok/s figures have no run behind them.

sha256 of each original text (the part below the rule):

| File | sha256 |
|---|---|
| `split-hadamard-fp8-qsa-sm89.md` | `d9bddca96364329bb14c3c6508ccbe2dd638c029cfcd52f05851d77c061ec655` |
| `post-day4-dmtp-shadowkv-27b-prefill.md` | `2c5c12925b24804406fc004349cc39e38d59303ada6d867a57bc116e2b879063` |
| `track1-dmtp-dflash2-detail.md` | `2167a00949fe2e618365583fd6f0aaf3cef864e94399850ed93dc34d11b76233` |
| `kv-resident-500k-1m-plan.md` | `0a10541ae789175d1f9308d8573120e589301eb2b8f02073deedc9f0545284b3` |
