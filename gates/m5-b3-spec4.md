# Mistral 5 B3 greedy-identity rerun (corrected procedure)

Root cause of the rel/0.6.0 B3 failures (fixed binary `99d5e607...`), read from the fixed-binary logs
`logs/bfix-greedy-spec4.txt` / `bfix-greedy-draft-off.txt`, `/tmp/greedy-identity-5az8zvn_`, `/tmp/greedy-identity-d9_s1ip8`
and the code on `bp/m5-spec4` (rel/0.6.0 tree):

- Placement was pinned and equal on both spec 4 starts: `--expert-cache 4400` was accepted, both logs show
  `expert cache: 4400 slots (13.70 GiB), first layer 240, last 132, draft 64` and
  `adaptive expert tier: off (placement stays as loaded)`. No adaptive swaps or loans ran.
- `--spec 4` becomes `spec=6, mtp_max_t=4` because `--suffix-draft` defaults to 3 (`src/models/mistral5/adapter.cpp:151-153`)
  and `lookup` is active.
- Two starts of spec 4 differ because the draft window width is timing-dependent: `adapter.cpp:88` forces
  `o.draft_costs = "measured"`, `DraftPolicy` learns wall-clock round times (`src/spec/draft_policy.cpp:132-136`,
  `session_engine.cpp:770-780`), and the two logs show different window schedules (drafts offered
  213/195 on conv, 175/137 on struct, 142/154 on prose; all conv drafts accepted, 300 tokens emitted both times).
  This is the #204 mechanism (`docs/changelog/0.5.3.md`, fixed on main by `--draft-costs fixed`, which Mistral 5
  overrides and does not parse; `docs/configuration/index.md:200`: "Mistral5 always measures round times").
- Drafting on vs off differs structurally: with `max_window() > 1` a short prompt (<= `--short-read`, default 64)
  is read through `read_short_span` decode windows (`src/program/serve/session_engine.cpp:1630,1655`), not prefill.
  The 19-token prose prompt has `prefill prompt: 18 tokens, block 18 rows` in the spec 0 log and no prefill line in
  either spec 4 log (same for the 38-token conv prompt: `prefill prompt: 37 tokens` only in spec 0). The prompt state
  therefore comes from different kernels/row counts. Mistral 5 also documents width-dependent summation order
  (`docs/mistral5-performance.md:318-319`, `docs/precision/mistral5.md:170`), including FP8 attention splits that
  vary with row count (`src/models/mistral5/model.cpp:2974-2977`).

Corrected invariant: greedy identity holds for a fixed execution configuration (same window schedule and prompt read
path), not across the measured policy's timing-chosen windows or across `--spec 0` vs `--spec 4` on short prompts.

Binary/paths on aphotic:
```sh
N=/home/tcrypt/halo-gates/rel060/build/bin/halocline          # sha256 99d5e607...
P8=/mnt/models/halocline/packs/NemoChonk-Nano-95B-UD-Q8_K_XL-vision.halo
F=/home/tcrypt/halo-gates/rel055/data/bench
G=/home/tcrypt/halo-gates/rel060/tools/greedy_identity.py
```
Run under the berth lease from `/home/tcrypt/halo-gates/rel060` with
`LD_LIBRARY_PATH=/var/tmp/halo-cuda/p135/nvidia/cu13/lib`.

## Arm 1: spec 0, two starts (unchanged, already PASSED rc=0)
```sh
python3 "$G" "$N" "$N" --model "$P8" --fixtures "$F" --tokens 300 -- \
  --spec 0 --kv bf16 --expert-cache 4400 > logs/b3-spec0.log 2>&1
```
Expected: `GREEDY IDENTICAL` (rc 0). Checks single-row decode determinism.

## Arm 2: spec 4 with the window schedule pinned, two starts
```sh
python3 "$G" "$N" "$N" --model "$P8" --fixtures "$F" --tokens 300 -- \
  --spec 4 --kv bf16 --expert-cache 4400 --draft-window 4 --suffix-draft 0 \
  > logs/b3-spec4-pinned.log 2>&1
```
`--draft-window 4` forces every solo window to 4 rows after the single-row first window and disables lookup
(`session_engine.cpp:627-633,641`); `--suffix-draft 0` keeps `max_window()==4`.
Expected: `GREEDY IDENTICAL` (rc 0); startup lines still `expert cache: 4400 slots ... first layer 240, last 132,
draft 64` and `adaptive expert tier: off`. This is the determinism check for the verify path itself.
If it DIFFERS: the verify path has a real nondeterministic step, not a timing-chosen width. Suspect the async MoE
scratch path: `upload_stream_` overwrites `expert_blobs_` scratch slots on later chunks without waiting for the
previous chunk's kernels on `moe_stream_`; the `scratch_done_` wait/record exists only in the `pipeline` branch
(`src/models/mistral5/model.cpp:8198-8201,8238-8239`), while `async_moe` (T<=8, no AVX-512 host) has no such wait.
Report the diff and logs; do not pass B3.

## Arm 3: drafting on vs off, same prompt path, pinned width (measurement)
```sh
python3 "$G" "$N" "$N" --model "$P8" --fixtures "$F" --tokens 300 \
  --new-args "--spec 0 --short-read 0" -- \
  --spec 4 --kv bf16 --expert-cache 4400 --draft-window 4 --suffix-draft 0 --short-read 0 \
  > logs/b3-draft-vs-off.log 2>&1
```
`--short-read 0` disables `read_short_span` so both sides prefill every prompt
(`session_engine.cpp:1630`); `--draft-window 4 --suffix-draft 0` fixes the spec 4 width to 4 rows; `--new-args`
stays before the `--` separator. Record the verdict and, on a diff, the first differing token:
- `GREEDY IDENTICAL`: Mistral 5 BF16 verify at T=4 is bitwise single-row decode on this host; drafting on == off
  holds when the prompt path and width are matched.
- `GREEDY DIFFERS`: record it as the measured width/summation-order limit of Mistral 5 (`docs/mistral5-performance.md:318-319`,
  `docs/precision/mistral5.md:170`), not as a pass/fail of Arm 1/Arm 2. The 100-chunk KLD gate (B4) covers quality.

## Not gates
- The default `--spec 4` two-start run with the measured policy (`logs/bfix-greedy-spec4.txt`) varies because round
  times choose the width; keep it only as a diagnostic of that behaviour.
- `--kv fp8` has explicit width-dependent attention split counts (`model.cpp:2974-2977`); never compare drafts on/off
  or different widths there for greedy identity.

Record in RESULT: the three log verdicts, the startup slot/adaptive lines from each log, and the Arm 3 first diff.
