# MTP history with drafting enabled

All four runs matched the first 160 tokens of the natural control. Every run offered and accepted drafts.
The [record](run-record.txt) gives the engine hashes, load averages, prompt progress, native timings and memory counters.

The opening control read 43,426,824,192 bytes during the request. Prompt time fell from 8525.5 to 1162.2 ms between controls.
The candidates took 1081.5 and 1124.3 ms. The control spread for decode was 57.71% of the mean.
Reclaim, file reads and draft counts differed. Do not use this series to claim a speed gain.

The server sends 32 text tokens to `SessionRequest::read_to` and reserves the last token for the first window.
With BF16 projections and BF16 KV, the batched path handles 31 history rows. The four tiles contain 8, 8, 8 and 7 rows.
This follows from `update_mtp_history_batched` in `src/models/mistral5/model.cpp`. The timing includes the rest of prompt processing.
The logs do not count tile launches or exclude a return to the per-row path.
Matching greedy tokens does not prove bitwise equivalence or replace the frozen Mistral KLD check.

## Reproduction

Use the [build commands](../../2026-12-19/history-active/) for both revisions in the record. Set `PACK` to the model path.
Use an idle RTX 4090 at 450 W with at least 52 GiB of available host RAM before each launch.

```sh
build/bin/halocline --serve --model "$PACK" --max-context 8192 --expert-cache 500 --spec 4
```

Run `python3 steps.py natural` to print the control request. Send it after `READY`. Send `QUIT` after `DONE`.
Save stdout and stderr separately. Run `python3 steps.py natural OUT ERR` to check both files.
The separate control stopped at 518 tokens. Its full reply repeated words and failed the diversity check.
Use only the prefix for identity. It contained 103 distinct tokens and no repeated five-token sequence.

Use `timed` instead of `natural` for the four fresh processes. Run A, B, B and A without clearing the file cache.
Wait for each process to exit. Record process read bytes and host VM counters from request submission through `DONE`.
Run `python3 steps.py` to score the recorded rows. Decode rates exclude prompt time.
