# Gate: console glass-box telemetry page (phase 2)

Branch `bp/console-observatory`, worktree `/home/tcrypt/wt-bp-console`, commits `a6c99f88` (phase 1 console) and
`c2fabd5e` (phase 2 engine). Base on main: `9017090a` (v0.5.5).
Phase 1 (console Python + web) needs no GPU. This gate covers the engine-side telemetry page:

- `include/halo/core/telemetry_shm.hpp`: 32 KiB POD page (`HaloTelemShm`, header 1024 B + `cells[28672]` +
  `prior_bits[3072]`), seqlock, `viewer_ns` freshness (< 2 s), `telem_map`/`telem_write`/`telem_fill_payload`.
- `include/halo/core/progress.hpp`: optional `progress_hook_fn()` called from `progress_at` (null by default).
- `include/halo/core/expert_cache.hpp`: read-only accessors (`reserved_bytes`, `head_end_bytes`, segment counts).
- `src/models/qwen4exp/serve/telemetry.cpp`: `QfnRuntime::telem_init/close/poll`; maps `/dev/shm/halo-telem-<port>`
  when `HALO_TELEM_PORT` is set (the Python server sets it to its own port). Unwatched: viewer_ns load and return
  from the progress hook; idle sampler thread checks once per second. Watched: packs host arrays under the seqlock
  at most 10 Hz (host_res snapshot, usage heat, res_at_start bits, RAM resident bits, arena/KV/loan/spill counters,
  progress heartbeat, draft policy window costs).
- `src/models/qwen4exp/serve/qfn_state.hpp`, `tiers.cpp` (`telem_init` at end of `init_tiers`), `qfn_commands.cpp`
  (`telem_close` in `at_exit`), `CMakeLists.txt` (source + CPU test), `serve/server.py` (sets `HALO_TELEM_PORT`
  on the engine child).
- No arithmetic, kernel, layout or dispatch change: the token path is untouched. Expected speed delta 0 and KLD
  unchanged (the page writes host-side bytes only while a viewer is connected; no viewer leaves it at the
  viewer_ns check).

## Equipment

- Card: RTX 4090 on aphotic under a berth lease
  `/home/tcrypt/.local/bin/berth run --as halocline-gates --fail-closed --wait 12h -- <script>`,
  power limit 350 W, `LD_LIBRARY_PATH=/var/tmp/halo-cuda/p135/nvidia/cu13/lib`, `CUDA_VISIBLE_DEVICES` unset.
- Build tree: copy `/mnt/build/bp-console` (or `bin/` plus `telemetry_shm_test`) to
  `/home/tcrypt/halo-gates/console-telemetry/`. Binaries: `bin/halocline`, `bin/halocline-bench`,
  `telemetry_shm_test`. Record `sha256sum` in `env.txt`.
- Reference build for identity/ABBA: `/home/tcrypt/halo-gates/rel055/build/bin/` (v0.5.5).
- Packs:
  - `QFN=/mnt/models/halocline/packs/QFN-UD-IQ4_XS-v3.1-compat-mtp-vision.halo`
  - `A3B6=/mnt/models/halocline/packs/Qwen4-35B-A3B-UD-Q6_K_XL-v3.1-vision.halo`
- Bases: `/data/models/halocline/kld-bases/flashnext-bf16-base.kld`,
  `/data/models/halocline/kld-bases/qwen4-35b-a3b-bf16-base.kld`.
- Fixtures: `/home/tcrypt/halo-gates/rel055/data/bench`. Work dir: `/home/tcrypt/halo-gates/console-telemetry`.

## 1. CPU pre-checks (omarchy, already run; runner may repeat)

- `cmake -S . -B /mnt/build/bp-console -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
  -DCMAKE_CUDA_COMPILER=/var/tmp/halo-cuda/p135/nvidia/cu13/bin/nvcc -DBUILD_TESTING=ON
  -DHALO_MODELS=qwen4exp`
- `ninja -C /mnt/build/bp-console -j 2` exit 0 (log in the phase 2 commit).
- `TMPDIR=/mnt/build/tmp-console ctest --test-dir /mnt/build/bp-console -L cpu -j 4` (record pass/fail counts;
  the pre-existing out-of-tree `platform_system_test` failure, if present, is unrelated, as noted in other gates).
- `telemetry_shm_test` passed standalone (`telemetry_shm_test: ok`): layout offsets, cell tiers/heat, prior bits,
  vram_per_layer, viewer freshness boundary at 2 s, odd-seq rejection, shm map round trip.

## 2. Greedy identity — viewer open and viewer closed (QFN + A3B6)

The viewer is simulated with a 4 Hz writer into `viewer_ns` (offset 16 of `/dev/shm/halo-telem-PORT`), the same
word the console collector writes. "Closed" runs with `HALO_TELEM_PORT` unset (engine never opens the page) and
again with the variable set but no viewer (page open, `viewer_ns` stays 0: the unwatched fast path).

```sh
cd /home/tcrypt/halo-gates/console-telemetry
R=/home/tcrypt/halo-gates/rel055/build/bin/halocline
N=$PWD/build/bin/halocline
PY=python3
cat > viewer.py <<'PY'
import os, struct, sys, time
fd = os.open(f"/dev/shm/halo-telem-{int(sys.argv[1])}", os.O_CREAT | os.O_RDWR, 0o644)
try:
    if os.fstat(fd).st_size < 32768:
        os.ftruncate(fd, 32768)
except OSError:
    pass
while True:
    try:
        os.pwrite(fd, struct.pack("<Q", time.monotonic_ns()), 16)
    except OSError:
        pass
    time.sleep(0.25)
PY
VPORT=43123

# viewer open
rm -f /dev/shm/halo-telem-$VPORT
$PY viewer.py $VPORT & WATCH=$!
HALO_TELEM_PORT=$VPORT $PY tools/greedy_identity.py $R $N --model "$QFN"  --fixtures /home/tcrypt/halo-gates/rel055/data/bench \
    --tokens 300 -- --kv int8 --spec 8 --expert-cache 6400      > greedy-open-qfn.log 2>&1
HALO_TELEM_PORT=$VPORT $PY tools/greedy_identity.py $R $N --model "$A3B6" --fixtures /home/tcrypt/halo-gates/rel055/data/bench \
    --tokens 300 -- --kv int8 --spec 8 --expert-cache 6000      > greedy-open-a3b6.log 2>&1
kill $WATCH; rm -f /dev/shm/halo-telem-$VPORT

# viewer closed (no page)
env -u HALO_TELEM_PORT $PY tools/greedy_identity.py $R $N --model "$QFN"  --fixtures /home/tcrypt/halo-gates/rel055/data/bench \
    --tokens 300 -- --kv int8 --spec 8 --expert-cache 6400      > greedy-closed-qfn.log 2>&1
env -u HALO_TELEM_PORT $PY tools/greedy_identity.py $R $N --model "$A3B6" --fixtures /home/tcrypt/halo-gates/rel055/data/bench \
    --tokens 300 -- --kv int8 --spec 8 --expert-cache 6000      > greedy-closed-a3b6.log 2>&1
# page open, nobody watching (viewer_ns stays 0)
rm -f /dev/shm/halo-telem-$VPORT
HALO_TELEM_PORT=$VPORT $PY tools/greedy_identity.py $R $N --model "$QFN"  --fixtures /home/tcrypt/halo-gates/rel055/data/bench \
    --tokens 300 -- --kv int8 --spec 8 --expert-cache 6400      > greedy-unwatched-qfn.log 2>&1
rm -f /dev/shm/halo-telem-$VPORT
```

Expected: `GREEDY IDENTICAL` in all six logs (same arithmetic as v0.5.5).

Sanity check that the hook actually packs while watched (one short engine run; optional but proves the open arm
is not vacuous):

```sh
rm -f /dev/shm/halo-telem-$VPORT
$PY viewer.py $VPORT & WATCH=$!
HALO_TELEM_PORT=$VPORT $N --serve --model "$QFN" --kv int8 --spec 8 --expert-cache 6400 --adapt-swaps 0 < /dev/null >/dev/null 2>&1 &
sleep 8
$PY - <<'PY'
import mmap, struct
m = mmap.mmap(open("/dev/shm/halo-telem-43123", "r+b").fileno(), 32768)
magic, ver, _ = struct.unpack_from("<IHH", m, 0)
seq = struct.unpack_from("<Q", m, 8)[0]
viewer = struct.unpack_from("<Q", m, 16)[0]
print(f"magic={magic:#x} version={ver} seq={seq} even={seq % 2 == 0} viewer_ns={viewer} nonzero_cells={sum(1 for b in m[1024:1024+24576] if b)}")
PY
kill %2 2>/dev/null; kill $WATCH; rm -f /dev/shm/halo-telem-$VPORT
```

Expected: `magic=0x48414c4f version=1`, even nonzero `seq`, `viewer_ns > 0`, nonzero cells after a request or after
engine init (the idle sampler thread packs within ~1 s of `viewer_ns` becoming fresh).

## 3. ABBA speed + KLD — viewer open and viewer closed (QFN + A3B6)

Each arm: REF(v0.5.5) vs NEW (this branch). The watcher writes `viewer_ns` for the whole ABBA run in the open
arms; closed arms unset `HALO_TELEM_PORT`. Expected PASS on every arm: no metric lost more than 3%, paired KLD
interval holds 0 or below, i.e. 0 speed delta and no KLD change (no arithmetic change).

```sh
cd /home/tcrypt/halo-gates/console-telemetry
R=/home/tcrypt/halo-gates/rel055/build/bin/halocline-bench
N=$PWD/build/bin/halocline-bench
PY=python3
VPORT=43124

# viewer open
rm -f /dev/shm/halo-telem-$VPORT
$PY viewer.py $VPORT & WATCH=$!
HALO_TELEM_PORT=$VPORT $PY tools/abba_gate.py $R $N --model "$QFN" --base /data/models/halocline/kld-bases/flashnext-bf16-base.kld \
    --out abba-open-qfn --power 350 -- --kv int8 --spec 8 --expert-cache 6400 --adapt-swaps 0
HALO_TELEM_PORT=$VPORT $PY tools/abba_gate.py $R $N --model "$A3B6" --base /data/models/halocline/kld-bases/qwen4-35b-a3b-bf16-base.kld \
    --out abba-open-a3b6 --power 350 -- --kv int8 --spec 8 --expert-cache 6000 --adapt-swaps 0
kill $WATCH; rm -f /dev/shm/halo-telem-$VPORT

# viewer closed (page absent)
env -u HALO_TELEM_PORT $PY tools/abba_gate.py $R $N --model "$QFN" --base /data/models/halocline/kld-bases/flashnext-bf16-base.kld \
    --out abba-closed-qfn --power 350 -- --kv int8 --spec 8 --expert-cache 6400 --adapt-swaps 0
env -u HALO_TELEM_PORT $PY tools/abba_gate.py $R $N --model "$A3B6" --base /data/models/halocline/kld-bases/qwen4-35b-a3b-bf16-base.kld \
    --out abba-closed-a3b6 --power 350 -- --kv int8 --spec 8 --expert-cache 6000 --adapt-swaps 0
```

Expected: `PASS` on all four ABBA arms. Report the per-arm `ref1/new1/new2/ref2` decode and prefill t/s means
and the paired KLD delta/interval from each `abba-*/verdict*`/`summary` file, plus the watcher's page presence
in the open arms. No slowdown floor is added for the watcher (the engine packs < 1.5 us host work at <= 10 Hz
only while a viewer watches; ABBA pairs NEW with itself's reference so any 3% loss would fail).

## 4. What must stay bitwise

- Greedy identity logs (open, closed, unwatched): every token identical between REF v0.5.5 and NEW
  (`GREEDY IDENTICAL`, exit 0).
- Token outputs and logits: no kernel, layout, arithmetic or dispatch file is changed by this branch; the
  telemetry hook only reads host arrays and writes `/dev/shm/halo-telem-<port>` while `viewer_ns` is < 2 s old.
- KLD rows: paired KLD interval in each ABBA arm holds (PASS); no KLD base or eval artifact is modified.
- CPU suite: `telemetry_shm_test` passes; no existing CPU test changes behaviour. The new shm page must not be
  read/written by the token path while unwatched (viewer_ns == 0 or stale > 2 s).
