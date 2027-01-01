# Gate: prefill workspace split stack (#211, #217, #218, #213, #212, #215, #220)

Date: written 2026-12-31 for the single GPU runner. Branch `bp/prefill` in worktree
`/home/tcrypt/wt-bp-prefill`, base `origin/main` = `9017090a` (Release 0.5.5), tip `80e4ae32`.
CPU build and `ctest -L cpu` already passed on omarchy (117/119; two environment-only failures:
`convert_tests` missing `regex`, `platform_system_test` out-of-tree root check; see
`../reviews/prefill-integration.md`). Every GPU test and layout mode below runs on the card.

Changes to protect: `src/dense/model.cpp` (#211 `kIotaExtra`), `src/prefill/mmq/mmq.cuh` (load guards, Stream-K
fixup), `src/models/qwen4exp/prefill/{layout,expert_mmq,draft_kv,run,state}.cpp` and `serve/prompt.cpp` (#211-#220).
The dense pack needs a pass too because `src/dense/model.cpp` is compiled into the dense path.

## Equipment

- Build: `/mnt/build/bp-prefill` (Release, `CMAKE_BUILD_TYPE=Release`, `CMAKE_CUDA_ARCHITECTURES=89`,
  nvcc `/var/tmp/halo-cuda/p135/nvidia/cu13/bin/nvcc` (13.5.79), `HALO_MODELS="qwen4exp;qwen35"`,
  `BUILD_TESTING=ON`). Binaries are at `/mnt/build/bp-prefill/bin/`:
  - `sha256sum /mnt/build/bp-prefill/bin/halocline` = `b302593f9fb0a1f5344348432651c32546094ca6eb1bf454fc1d450f5ad94cf8`
  - `sha256sum /mnt/build/bp-prefill/bin/halocline-bench` = `62ab1b3295103e8bd98ead29db96a94ca30e4f87b2c6991f3d2bd4e6cf0ee663`
- Copy the tree to the card: `rsync -a /mnt/build/bp-prefill/ /home/tcrypt/halo-gates/prefill-stack/build/`.
  Because the build is out-of-tree, also copy the worktree `data/` and `serve/` into that `build/` directory
  (`cp -a /home/tcrypt/wt-bp-prefill/data /home/tcrypt/wt-bp-prefill/serve /home/tcrypt/halo-gates/prefill-stack/build/`)
  so `install_root()` finds `data/profiles/qwen4exp-48x512.prof` and `serve/server.py`. Record `sha256sum` of
  `build/bin/halocline` and `build/bin/halocline-bench` in `env.txt`; they must match the hashes above.
- Reference build (0.5.5): `/home/tcrypt/halo-gates/rel055/build/bin/{halocline,halocline-bench}` (record hashes).
- Packs:
  - `QFN=/mnt/models/halocline/packs/QFN-UD-IQ4_XS-v3.1-compat-mtp-vision.halo`
  - `QFN2=/mnt/models/halocline/packs/QFN-UD-IQ4_XS-v3.1-abliterated-compat-mtp-vision.halo` (optional)
  - `A3B=/mnt/models/halocline/packs/Qwen4-35B-A3B-UD-Q8_K_XL-v3.1-vision.halo` (A3B layout/draft budget)
  - `A3B6=/mnt/models/halocline/packs/Qwen4-35B-A3B-UD-Q6_K_XL-v3.1-vision.halo`
  - `D27=/data/models/halocline/packs/Qwen3.8-27B-UD-Q4_K_XL-vision.halo`
- KLD bases: `/data/models/halocline/kld-bases/flashnext-bf16-base.kld`,
  `/data/models/halocline/kld-bases/qwen38-27b-bf16-base.kld`,
  `/data/models/halocline/kld-bases/qwen4-35b-a3b-bf16-base.kld`.
- Hold the card under a berth lease for every step:
  `/home/tcrypt/.local/bin/berth run --as halocline-gates --fail-closed --wait 12h -- <script>`.
  Export before each step:
  ```sh
  export LD_LIBRARY_PATH=/var/tmp/halo-cuda/p135/nvidia/cu13/lib
  export HALO_QWEN4EXP_PACK=/mnt/models/halocline/packs/QFN-UD-IQ4_XS-v3.1-compat-mtp-vision.halo
  export HALO_QWEN35_PACK=/data/models/halocline/packs/Qwen3.8-27B-UD-Q4_K_XL-vision.halo
  unset CUDA_VISIBLE_DEVICES
  ```
  Power limit 350 W; record `nvidia-smi` before/after and the sha256sums in `env.txt`.
- Work dir: `/home/tcrypt/halo-gates/prefill-stack`; logs under `/home/tcrypt/halo-gates/logs/prefill-stack/`.

## 1. GPU ctest suite and layout modes (must pass on the card)

The six `prefill_layout_*` tests and the MMQ tests are `halo_gpu_test` (they need a CUDA device for the MMQ plan;
on omarchy they exit 77 with `no CUDA device: skipped`). Run:

```sh
cd /home/tcrypt/halo-gates/prefill-stack/build
TMPDIR=/home/tcrypt/halo-gates/prefill-stack/tmp \
  ctest -L gpu -j 1 --output-on-failure --timeout 1800 2>&1 | tee ../ctest-gpu.log
```

Must pass, explicitly including:
`prefill_layout_nvfp4`, `prefill_layout_mixed`, `prefill_layout_kquant`, `prefill_layout_q2`,
`prefill_layout_fused_iq`, `prefill_layout_a3b` (each prints `layout <mode>: N cases, 0 failed, least headroom ...`),
`prefill_mmq_iq1s_test`, `prefill_mmq_kq_test`, `prefill_mmq_nvfp4_test`, `prefill_fused_iq_test`,
`prefill_fused_moe_test`, `prefill_cpu_share_test`, `prefill_route_count_test`, `prefill_hc_up_mix_test`,
`prefill_fused_refusal_test`, and the dense/qwen35 tests that use `HALO_QWEN35_PACK`.
Also run the layout binary directly for each mode to keep its own output:
```sh
for m in nvfp4 mixed kquant q2 fused_iq a3b; do
  ./prefill_layout_test "$m" || exit 1
done
```
Requirement: all six modes end with `0 failed`; `prefill_mmq_*` and `prefill_fused_*` report parity PASS; no skip.

## 2. memcheck/initcheck on the MMQ fixture pattern

Follows `evals/2026-12-27/mmq-fixtures/steps.sh` (reference 0.5.5 must show the guarded OOB read, the stack must be
clean). Use the copied trees:

```sh
cd /home/tcrypt/halo-gates/prefill-stack
before=/home/tcrypt/halo-gates/rel055/build/bin/prefill_mmq_nvfp4_test
after=build/bin/prefill_mmq_nvfp4_test
sha256sum "$before" "$after"
rc=0
compute-sanitizer --tool memcheck --error-exitcode 99 "$before" --no-bench >before-memcheck.txt 2>&1 || rc=$?
test "$rc" = 99 && grep -q 'Invalid __global__ read' before-memcheck.txt
for tool in memcheck initcheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 99 "$after" --no-bench >"$tool.txt" 2>&1
  grep -q 'parity: PASS' "$tool.txt"
  grep -q 'ERROR SUMMARY: 0 errors' "$tool.txt"
done
```

Requirement: reference memcheck exits 99 with `Invalid __global__ read` and gzip-retain it
(`before-memcheck.txt.gz`); stack memcheck and initcheck exit 0 with `parity: PASS` and
`ERROR SUMMARY: 0 errors` (save `memcheck.txt`, `initcheck.txt`, `run-record.txt`,
`before-memcheck.txt.gz`, `sha256sum` of both binaries).

## 3. Greedy identity: boundary prompts 4095/4097/4159 and 900 tokens

- Boundary prompts (exact recorded method, `evals/2026-12-20/card-217/boundary/run.py`; run from a checkout
  that has `data/bench/prefill.ids` and `data/profiles/qwen4exp-48x512.prof`, e.g. copy the worktree to
  `/home/tcrypt/halo-gates/prefill-stack/src` and cd there):
  ```sh
  ref=/home/tcrypt/halo-gates/rel055/build/bin/halocline
  new=/home/tcrypt/halo-gates/prefill-stack/build/bin/halocline
  for size in 4095 4097 4159; do
    python3 evals/2026-12-20/card-217/boundary/run.py "$ref" "$QFN" "$size" out/A-$size
    python3 evals/2026-12-20/card-217/boundary/run.py "$new" "$QFN" "$size" out/B-$size
  done
  ```
  Compare ordered token IDs, finish reason and expert slots; A and B must match and the recorded results were
  4095 → `20 248046` (stop), 4097 → `248046` (stop), 4159 → `3336 9504 248046` (stop), PLE on, no spill.
  Flags used by the script: `--spec 0 --adapt-swaps 0 --prompt-cache 0 --prompt-cache-every 0
  --expert-profile data/profiles/qwen4exp-48x512.prof --kv int8 --expert-cache 5500 --prefill 4096
  --resident-experts --max-context 32768`.
- 900-token greedy identity (`tools/greedy_identity.py`, three fixtures conv/struct/prose, temperature 0):
  ```sh
  python3 tools/greedy_identity.py "$ref" "$new" --model "$QFN" --tokens 900 -- \
    --spec 0 --adapt-swaps 0 --kv int8 --expert-cache 5500 --prefill 4096 --resident-experts \
    --max-context 65536 --kv-resident 20480
  ```
  Must print `GREEDY IDENTICAL` (the recorded #212/#215 runs used `--tokens 300` over 3 fixtures = 900 tokens; with
  `--tokens 900` the identity requirement is the same).
- Dense 27B greedy identity (`src/dense/model.cpp` changed by #211):
  ```sh
  python3 tools/greedy_identity.py "$ref" "$new" --model "$D27" --tokens 900 -- \
    --spec 0 --kv int8 --prompt-cache 0
  ```
  Must print `GREEDY IDENTICAL`; also run the A3B pack with the same 900-token command
  (`--model "$A3B"` with `--spec 0 --kv int8`) and require `GREEDY IDENTICAL` (#218 changes A3B layout).

## 4. ABBA sparse and dense (per engine-batch.md section 5)

Run under the berth lease, power 350 W (`--power 350` checks it; set `nvidia-smi -pl 350` if the card is not
already at 350 W). Use `python3 tools/abba_gate.py ... --tol 3.0`; `REF` is the 0.5.5 bench, `NEW` the stack bench.

```sh
REF=/home/tcrypt/halo-gates/rel055/build/bin/halocline-bench
NEW=/home/tcrypt/halo-gates/prefill-stack/build/bin/halocline-bench
# Sparse Flash-Next: prefill 6053/6019, decode 131.8/264.6/133.7 tok/s protected
python3 tools/abba_gate.py "$REF" "$NEW" --model "$QFN" \
  --base /data/models/halocline/kld-bases/flashnext-bf16-base.kld \
  --out logs/prefill-stack/abba-QFN --prefill 32768,131072 --power 350 \
  --expect pp32768=6053 --expect pp131072=6019 \
  -- --kv int8 --spec 8 --expert-cache 6400 --draft-costs fixed
# Dense 27B UD-Q4_K_XL: dense model.cpp changed by #211; decode/prefill must not regress
python3 tools/abba_gate.py "$REF" "$NEW" --model "$D27" \
  --base /data/models/halocline/kld-bases/qwen38-27b-bf16-base.kld \
  --out logs/prefill-stack/abba-D27 --prefill 32768,131072 --power 350 \
  -- --kv int8 --draft-costs fixed
# A3B (#218 draft budget / H sharing): pinned 5,000 expert slots
python3 tools/abba_gate.py "$REF" "$NEW" --model "$A3B" \
  --base /data/models/halocline/kld-bases/qwen4-35b-a3b-bf16-base.kld \
  --out logs/prefill-stack/abba-A3B --prefill 32768 --power 350 \
  -- --kv int8 --spec 8 --expert-cache 5000 --adapt-swaps 0
```

Requirements: verdict `PASS` (exit 0) for each: no metric lost more than 3%, paired KLD interval of NEW-REF holds 0
(or lies below), and REF meets the expectations (no `RETRY`/`INVALID`/`REFUSED`). Report the dense ABBA explicitly
because #211 touched `src/dense/model.cpp` (the contributor arm showed a prefill drop 3583 to 3526 tok/s); this
reference run settles it.

## 5. Final combined reference gate (whole stack)

One full reference quality gate on both reference packs against the frozen BF16 bases, plus the prefill/decode
baseline protection:

```sh
B=/home/tcrypt/halo-gates/prefill-stack/build/bin
# Flash-Next UD-IQ4_XS, 100 chunks, int8 KV (baseline KLD 0.08098 / 90.62% top-1; prefill 6053/6019,
# decode 131.8/264.6/133.7 tok/s)
"$B/halocline-bench" --model "$QFN" --quality 100 \
  --kld-base /data/models/halocline/kld-bases/flashnext-bf16-base.kld --seed 1 \
  --logs logs/prefill-stack/ref-qfn -o json -- --kv int8 \
  > logs/prefill-stack/ref-qfn.json 2> logs/prefill-stack/ref-qfn.err
# Dense 27B UD-Q4_K_XL, 100 chunks, int8 KV (baseline KLD 0.00582 / 96.67% top-1)
"$B/halocline-bench" --model "$D27" --quality 100 \
  --kld-base /data/models/halocline/kld-bases/qwen38-27b-bf16-base.kld --seed 1 \
  --logs logs/prefill-stack/ref-d27 -o json -- --kv int8 \
  > logs/prefill-stack/ref-d27.json 2> logs/prefill-stack/ref-d27.err
```

Also pair the quality runs with the reference build (`run-kld-ab.sh` REF NEW `prefill-stack-kld`) so the paired KLD
interval is recorded. Requirements: no reference baseline regresses beyond the established spread (KLD/top-1 within
the gate's paired interval; sparse prefill 6,053/6,019 and dense decode baseline protected); keep the JSON, err logs
and command lines.

## What must stay bitwise

- `prefill_layout_test` all six modes (`nvfp4 mixed kquant q2 fused_iq a3b`): `0 failed` on the card.
- MMQ fixture `memcheck`/`initcheck`: `parity: PASS`, `ERROR SUMMARY: 0 errors`; reference 0.5.5 still shows the
  `Invalid __global__ read` on the before fixture.
- Greedy identity: boundary prompts 4095/4097/4159 token IDs and finish reason identical to the 0.5.5 reference;
  900-token greedy outputs `GREEDY IDENTICAL` on Flash-Next, A3B and dense 27B.
- ABBA sparse and dense: no metric loss beyond `--tol`, paired KLD interval holds 0, reference decode/prefill
  baselines protected.
- Combined reference quality gate vs frozen BF16 bases: no regression outside the paired interval.
