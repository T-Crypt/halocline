# Gate: spec stack #162 -> #165 -> #170 (branch `bp/spec`)

Branch `bp/spec`, worktree `/home/tcrypt/wt-bp-spec`, HEAD `e0b7bd52` (base `origin/main` = `9017090a`, v0.5.5).
Commits: `49ef45d0` (#162), `1117b5b6` (#165), `6a26051e` (#170), `5370d3bc` (draft_seq fix), `e0b7bd52` (test log).
CPU build and CPU tests passed on omarchy (121/123; two pre-existing host failures, see `reviews/spec-integration.md`).

## Equipment

- Card: RTX 4090 on aphotic under a berth lease:
  `/home/tcrypt/.local/bin/berth run --as halocline-gates --fail-closed --wait 12h -- <script>`,
  power limit 350 W, `LD_LIBRARY_PATH=/var/tmp/halo-cuda/p135/nvidia/cu13/lib`, `unset CUDA_VISIBLE_DEVICES`.
- Candidate build (omarchy `/mnt/build/bp-spec`): copy to `/home/tcrypt/halo-gates/spec-stack/`:
  `bin/halocline`, `bin/halocline-bench`, `sampler_parity`, `draft_draw_parity`, `q5k_head_parity`,
  `q6k_head_parity`, `q80_proxy_parity`; copy the stack's `tools/` (`sampling_dist/`, `longctx/`,
  `greedy_identity.py`, `abba_gate.py`). Record `sha256sum` and `git log -1` in `env.txt`.
- Reference build: `/home/tcrypt/halo-gates/rel055/build/bin/` (v0.5.5).
- Packs:
  - `QFN=/mnt/models/halocline/packs/QFN-UD-IQ4_XS-v3.1-compat-mtp-vision.halo`
  - QFNA pack removed 2026-12-31; QFNA steps skipped.
  - `A3B=/mnt/models/halocline/packs/Qwen4-35B-A3B-UD-Q6_K_XL-v3.1-vision.halo`
  - `D27=/data/models/halocline/packs/Qwen3.8-27B-UD-Q4_K_XL-vision.halo`
- KLD bases:
  - `/data/models/halocline/kld-bases/flashnext-bf16-base.kld`
  - `/data/models/halocline/kld-bases/qwen38-27b-bf16-base.kld`
  - depth bases for longctx: `/data/models/halocline/kld-bases/depth-flash/*.kld`
- Baselines to protect (PLAN.md): sparse Flash-Next KLD 0.08098 / 90.62% top-1, decode 131.8 / 264.6 / 133.7 tok/s,
  prefill 6,053 / 6,019; dense 27B UD-Q4_K_XL KLD 0.00582 / 96.67% at int8 KV.
- Sparse tier pinning: `--expert-cache 6400 --adapt-swaps 0`; for `sampling_dist` also issue-#214 flags
  `--prompt-cache 0 --short-read 0 --prefill-cpu-share 0 --adapt-every 0 --adapt-swaps 0` (docs/testing.md) so two
  runs of one build agree. `--kv int8` everywhere.

## 1. GPU parity tests (#162 sampler, #170 draft draw and proxy lists)

```sh
cd /home/tcrypt/halo-gates/spec-stack
export LD_LIBRARY_PATH=/var/tmp/halo-cuda/p135/nvidia/cu13/lib
unset CUDA_VISIBLE_DEVICES
./sampler_parity --drawn  2>&1 | tee parity-sampler-drawn.log   # ctest slice: sampler_drawn_parity
./draft_draw_parity       2>&1 | tee parity-draft-draw.log
./q5k_head_parity 20000 5 2>&1 | tee parity-q5k.log
./q6k_head_parity 20000 5 2>&1 | tee parity-q6k.log
./q80_proxy_parity 100000 200        2>&1 | tee parity-q80.log
./q80_proxy_parity 100000 200 --a3b  2>&1 | tee parity-q80-a3b.log
```

Expected:
- `sampler_parity --drawn`: exit 0, the drawn sampler matches the host reference bitwise (the `speculative_pick`
  law, including q divided by its represented mass); no mismatch lines.
- `draft_draw_parity`: exit 0, drawn indices/rescored rows and drawn q bitwise equal the CPU reference; no repeated
  index within a request; no differing bytes.
- `q5k_head_parity`, `q6k_head_parity`, `q80_proxy_parity` (both widths): exit 0; the list calls
  (`q5k/q6k/q80_proxy_list`) give the same pick id and probability bits as the argmax calls (`..._proxy_top1`);
  `ProxyListCheck` reports `bad_pick 0`, `bad_list 0`, `max_rel < 1e-4`; each list is ascending head rows kept by
  the map, at most 64, the best listed row is the pick, each score equals the exact head logit.

## 2. #162: sampled output law on the sparse path (Flash-Next)

```sh
SD="/home/tcrypt/halo-gates/spec-stack/tools/sampling_dist/sampling_dist.py"
# One engine at a time on 127.0.0.1:8091; serve REF (rel055) --spec 0 (plain) then NEW --spec 8 (drawn),
# and REF --spec 8 for the reference build's own unseeded spread.
# Serve flags (both builds): --host 127.0.0.1 --port 8091 --alias gate --kv int8 --max-context 8192
#   --no-api-key --prompt-cache 0 --short-read 0 --prefill-cpu-share 0 --adapt-every 0 --adapt-swaps 0
#   --expert-cache 6400
python3 $SD run --url http://127.0.0.1:8091 --model gate --no-seed --requests 400 --max-tokens 8 --label plain --out plain.jsonl
# (server restarted with candidate, --spec 8)
python3 $SD run --url http://127.0.0.1:8091 --model gate --no-seed --requests 400 --max-tokens 8 --label drawn --out drawn.jsonl
python3 $SD compare --no-seed plain.jsonl drawn.jsonl          # gate: no per-position chi-square rejects
# null control, same build twice:
python3 $SD run ... --no-seed --label plain2 --out plain2.jsonl
python3 $SD compare --no-seed plain.jsonl plain2.jsonl
# seeded arm: candidate must match reference A exactly (seeded requests take the old path)
python3 $SD run --url ... --model gate --seeds 0-31  --out ref-seeded.jsonl
python3 $SD run --url ... --model gate --seeds 0-31  --out cand-seeded.jsonl
python3 $SD compare ref-seeded.jsonl ref-seeded-b.jsonl cand-seeded.jsonl   # every difference 0
```

Also run the reference build at `--spec 8` unseeded and compare candidate `--spec 8` against it:
`compare --no-seed ref-drawn.jsonl cand-drawn.jsonl` must have no per-position rejection.

Greedy identity (bitwise neutrality vs rel055):

```sh
python3 tools/greedy_identity.py /home/tcrypt/halo-gates/rel055/build/bin/halocline \
  /home/tcrypt/halo-gates/spec-stack/bin/halocline --model $QFN \
  -- --spec 8 --kv int8 --expert-cache 6400 --adapt-swaps 0
```

Expected: `IDENTICAL`, 900 of 900 greedy tokens. Also accept `--spec 0` arm.

KLD and ABBA (reference configuration):

```sh
python3 tools/abba_gate.py /home/tcrypt/halo-gates/rel055/build/bin/halocline-bench \
  /home/tcrypt/halo-gates/spec-stack/bin/halocline-bench --model $QFN \
  --base /data/models/halocline/kld-bases/flashnext-bf16-base.kld \
  --out abba-qfn --power 350 --expect pp131072=6019 --expect tg_conv=131.8 \
  -- --kv int8 --spec 8 --expert-cache 6400 --adapt-swaps 0
```

And the standalone 100-chunk KLD: `halocline-bench --model $QFN --quality 100 --kld-base
/data/models/halocline/kld-bases/flashnext-bf16-base.kld --seed 1 --logs DIR -o json -- --kv int8 --spec 8
--expert-cache 6400`. Expected: KLD and top-1 within noise of 0.08098 / 90.62%; ABBA verdict PASS (no metric lost
more than 3%, paired KLD interval holds 0). ABBA flags are seed 1 (greedy path) so output must stay bitwise
identical to the reference; if KLD rows differ at all, stop and report.

## 3. #165: dense draft window law (Qwen3.8-27B)

Serve REF and NEW on `D27` with `--kv int8 --spec 8 --max-context 8192 --no-api-key`, unseeded requests:

```sh
SD="/home/tcrypt/halo-gates/spec-stack/tools/sampling_dist/sampling_dist.py"
python3 $SD run --url http://127.0.0.1:8091 --model gate --no-seed --requests 300 --max-tokens 8 --label dense-ref --out dense-ref.jsonl
# restart with candidate
python3 $SD run --url http://127.0.0.1:8091 --model gate --no-seed --requests 300 --max-tokens 8 --label dense-cand --out dense-cand.jsonl
python3 $SD compare --no-seed dense-ref.jsonl dense-cand.jsonl
# null control: reference build twice
python3 $SD compare --no-seed dense-ref.jsonl dense-ref2.jsonl
```

Expected: no per-position chi-square test rejects; seeded arm candidate equals reference exactly (0 differences).
Greedy identity on dense:

```sh
python3 tools/greedy_identity.py /home/tcrypt/halo-gates/rel055/build/bin/halocline \
  /home/tcrypt/halo-gates/spec-stack/bin/halocline --model $D27 -- --spec 0
```

Expected `IDENTICAL`, 900 of 900.

ABBA on dense, sampled unseeded decode (same flags on both sides; after `--` add the served sampling flags):

```sh
python3 tools/abba_gate.py /home/tcrypt/halo-gates/rel055/build/bin/halocline-bench \
  /home/tcrypt/halo-gates/spec-stack/bin/halocline-bench --model $D27 \
  --base /data/models/halocline/kld-bases/qwen38-27b-bf16-base.kld \
  --out abba-d27 --power 350 --prefill 32768,131072 \
  -- --kv int8 --spec 8 --temperature 1.0 --top-p 0.95 --top-k 20
```

Expected: PASS, no metric lost >3%, KLD interval holds 0; standalone 100-chunk KLD against
`qwen38-27b-bf16-base.kld` at 0.00582 / 96.67% baseline (int8 KV).

## 4. #170: MTP drawn drafts on the sparse path

- Parity tests in section 1 (`draft_draw_parity`, proxy list tests, `sampler_drawn_parity`).
- `sampling_dist --no-seed` on sparse Flash-Next with drawn MTP drafts: same as section 2 but candidate served with
  `--spec 8 --expert-cache 6400 --adapt-swaps 0` and the issue-#214 pinning flags; compare candidate against both
  the plain (`REF --spec 0`) and reference (`REF --spec 8`) unseeded runs. Expected no per-position rejection.
  QFNA removed; skip.
- Greedy identity: QFN and A3B (`--spec 8 --expert-cache 4000 --adapt-swaps 0` for A3B; QFN 6400), D27
  (`--spec 0`): 900 of 900 identical.
- ABBA `--spec 8` on sparse UD-IQ4_XS with tiers pinned:

```sh
python3 tools/abba_gate.py /home/tcrypt/halo-gates/rel055/build/bin/halocline-bench \
  /home/tcrypt/halo-gates/spec-stack/bin/halocline-bench --model $QFN \
  --base /data/models/halocline/kld-bases/flashnext-bf16-base.kld \
  --out abba-qfn-mtp --power 350 --expect pp131072=6019 --expect tg_conv=131.8 \
  -- --kv int8 --spec 8 --expert-cache 6400 --adapt-swaps 0
```

A3B optional (`A3B`, `--expert-cache 4000`, base
`/data/models/halocline/kld-bases/qwen4-35b-a3b-bf16-base.kld`). The expert cache value pins the tier; check the
engine log shows equal residency on every leg and no swap.

- `longctx --no-seed` on the sparse Flash-Next profile:

```sh
G="python3 /home/tcrypt/halo-gates/spec-stack/tools/longctx/longctx_gate.py"
B="--profile qwen4-flash --model $QFN --bases /data/models/halocline/kld-bases/depth-flash/*.kld"
$G loops $B --engine-bin /home/tcrypt/halo-gates/rel055/build/bin/halocline --out loops-ref \
  --no-seed --seeds 0-3 --max-new 2048 --temperature 1.0 --top-p 0.95 --top-k 20 \
  --kv int8 --expert-cache 6400
$G loops $B --engine-bin /home/tcrypt/halo-gates/spec-stack/bin/halocline --out loops-cand \
  --no-seed --seeds 0-3 --max-new 2048 --temperature 1.0 --top-p 0.95 --top-k 20 \
  --kv int8 --expert-cache 6400
$G compare loops-ref loops-cand --out loops.json
$G gate loops.json --profile qwen4-flash
```

Expected: gate PASS (no loop-rate regression); reported with the run directory. This is the sampled arm where
drafts are drawn; the greedy loops arm is optional since greedy identity covers the greedy path.

## 5. What must stay bitwise

- #162: seeded `sampling_dist` candidate equals reference A exactly (0 differences); greedy identity 900/900 on
  QFN (QFNA skipped); `sampler_parity --drawn` matches the host reference; unseeded arm no per-position rejection and null
  control no rejection.
- #165: dense greedy identity 900/900; dense seeded arm exact; dense unseeded no per-position rejection and null
  control no rejection; KLD rows within noise of 0.00582 / 96.67%.
- #170: `draft_draw_parity` and proxy list checks bitwise equal their references (picks and probability bits);
  greedy identity 900/900 on QFN/A3B/D27 (QFNA skipped); seeded arm exact; ABBA PASS with tiers pinned; longctx `--no-seed`
  gate PASS.
- Pack files, KLD bases and benchmarks must not be modified. Report every number with its log directory.


## Update 2026-12-31 21:45 MST: NEW binary rebuilt with ccf8bffa (mtp empty draft vocab fix)

- `spec-stack/bin/halocline` = `9ef61f51ef1cdf75f623e6470d47b1ae4bd5a864ce64234a7c463d57edff8f54`; `spec-stack/bin/halocline-bench` = `2ad5ed6d354e2a36845c59e37ed25e63aa5328ce9774f25bad5dd2c4da95caa4`.
- `1ef053b4` (#170) made `draft_vocab_error` reject an empty subset; main treats it as whole head. Fixed: empty list passes. Re-run every NEW sparse qwen4exp spec>0 step with the new binary.
