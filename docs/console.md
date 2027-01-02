# The console

One page and one API port for every model a machine serves with Halocline. Each model runs its own release, so builds
from different branches share the console, one on the card at a time. The page is monitoring only: no chat.

```sh
python3 -m console --fleet examples/console/fleet.toml        # http://127.0.0.1:9785/
python3 -m console --fleet FILE --check                       # print each model's command and exit
```

Standard library only. It holds no VRAM: card readings come from NVML through ctypes, which opens no CUDA context.

## The fleet file

TOML. `[console]` holds where it listens and keeps its history; each `[[model]]` is one model.

| Key | What |
|---|---|
| `name` | the id clients ask for; the engine starts with `--alias NAME` |
| `aliases` | other ids clients may use; the console renames them to `name` before the engine sees them |
| `release` | a checkout or release directory holding `bin/halocline` (`exe` names another binary) |
| `port` | the engine's own loopback port |
| `args` | the engine's arguments after the binary (`serve`, the pack, flags) |
| `label`, `branch`, `notes` | shown on the model's card |
| `lease`, `min_turn`, `priority` | the Berth lease, when the console runs engines under `berth run` |
| `parallel` | how many requests at once the page may load the model with, besides one, such as `[2]`. See [Parallel requests](#parallel-requests) |
| `env` | extra environment for the engine |
| `meta` | free-form, for tools that render client configs. The cards read `quant`, `params`, `arch`, `context`, `vision`, `tools` and `gated` from it |

[`examples/console/fleet.toml`](../examples/console/fleet.toml) is a two-model example.

## Two modes

**Console mode** (default). The console starts and stops the engines itself. A load ends the running engine after its
requests finish, then starts the next. With `berth = "berth"` in `[console]` each start is wrapped in
`berth run --as LEASE`, and Berth's drain posts back to the console.

**Berth mode** (`gateway = "http://127.0.0.1:9799"`, `gateway_key_file = ...`). Berth starts and stops every engine, each a
Berth `[[engine]]` with `start` and `serves`. Load is `POST /v1/berth/switch`, Unload is `/v1/berth/stop`, and the
console only watches each model's port. Engines outlive a console restart. A request to a model that is down asks Berth
to switch, waits for ready, then goes to the engine, which speaks every API Halocline has.

## Parallel requests

2026-12-23: a model whose fleet entry has `parallel = [2]` gets a **Parallel** list on its Fleet card. The engine sets up
its slots when it starts, so a value for a running model shows **Reload with 2**, and the page asks before it reloads.
Running requests finish first. The conversations the engine held are read again.

- **One load only.** A load from anywhere else (Fleet, a request, Berth, a restart) starts the model's own arguments, one
  request at a time. Nothing keeps the choice.
- **Each request keeps the whole context.** The engine starts with `--parallel N --slot-full-context`. The extra KV cache
  comes out of the expert cache as the conversations grow, so list only values you tried on your card.
- **What runs.** The card of the loaded model shows its slots and how many are in use, read from the engine.
- **No list** on a sparse model with `k8v4` or `q4_0` KV, whose engine takes `fp16` or `int8` with slots, or on an entry
  without `parallel`. The card says which. An entry with `--parallel` in its `args` always starts with it, and has no list.

In Berth mode the start command is fixed in `berth.toml`, so it has to go through `console/launch.py`, which reads the
choice, deletes it and becomes the engine. `python3 -m console --fleet FILE --check` prints that command for each model
with `parallel`:

```toml
start = ["python3", "/path/to/console/launch.py", "--choice", "/path/to/data/parallel/NAME", "--", "/path/to/bin/halocline", "serve", "..."]
```

Without it the engine starts with one request at a time and the card says why.

## Endpoints

| Path | What |
|---|---|
| `GET /` | the page: Command Deck, Fleet, Gates & KLD, History, Logs, Support (the earlier Overview, Engine and Hardware views are kept in the markup) |
| `GET /api/state`, `/api/stream` | the fleet, the model on the card, its metrics and the host; the stream sends only what changed |
| `GET /api/history?range=6h&model=` | samples in buckets, per-model stats, load and swap events (15m to 30d) |
| `GET /api/requests`, `/api/logs` | stored request rows, engine logs |
| `GET /api/models/NAME` | one model: its setup, its flags with their meaning, what its engine says it offers, its figures |
| `GET /api/about` | this console, the engine, this machine, first checks, endpoints and links |
| `POST /api/report`, `/api/report.zip` | a problem report: Markdown, form fields and files; `{"id": ...}` gives a built one as a zip |
| `POST /api/models/NAME/load`, `/unload` | from the page or a non-browser client; a form on another site is refused. A load takes `{"parallel": 2}` |
| `GET /v1/models`, `POST /v1/...` | every model and alias; a request loads its model first |
| `GET /health` | the console's own health; never loads a model |

## History

SQLite in `data` (default `~/.local/state/halocline-console`): every request the engines report, a sample every 10 s
and the load, swap and stop events, kept 30 days (`retention_days`). The cards keep their numbers while a model is
unloaded.

## About and support

2026-12-10: the page has a Support view. It is the console's about page and its report path. It shows the console
version and commit, each engine version and release, and the machine: OS, kernel, CPU, GPU, driver and CUDA.

**Report a problem** builds a report that matches `.github/ISSUE_TEMPLATE/bug.yml` field for field: what happened, what
you expected, the steps, the environment and the logs. The console fills the environment and appends:

- the engine log tail (all levels, or warnings and errors only)
- the process output the console captured, with its `exit N` line for a crash
- load, swap, failed start and exit events for the last 24 hours
- recent core dumps that `coredumpctl` names for halocline, when systemd-coredump is present

The console redacts the report before it shows it: the home directory becomes `~` and it masks key-shaped values.
Review the preview. Then copy the Markdown, download it, download the bundle (report, engine log, events and
`about.json`), or open the bug form pre-filled. GitHub answers 414 for a URL that is too long, so the link carries a
shortened log and the bundle carries the full one.

Nothing is sent by the console. The page builds the GitHub link, and the person decides to post it. A draft of the
form stays in the browser's local storage, so a reload does not lose it.

2026-12-22: the view starts with **First checks**, each read from the machine when you open it: the card, each model's
binary and pack file, failed starts, a refused API key, other programs with VRAM, low VRAM at start, experts on the
SSD, the RAM guard and whether the console asks for a key. A check that fails says what to do.

What changed in the report:

- The preview shows every file of the bundle, and the bundle is that preview. The console keeps the last 8 built
  reports for it.
- "Only its warnings and errors" shortens the log in the report. The bundle always holds the longer log.
- A model that Berth or someone else started has no output in the console. Its report takes the engine's own
  `~/.cache/halo/<id>/engine.log`. Models that share a pack share that file, so the report names when it was written.
- The console masks these values and counts them by kind: every key it can read itself, other key-shaped values, home
  folders and your user name in a path, this machine's name, network addresses, and the message text that
  `serve --debug` writes to the log. It cannot know what else is private, so read the preview.
- "Open the bug form" puts the report's text in a link to github.com. The issue is public once you submit it there.

The view also lists the console's endpoints and every figure with its unit.

## What the page explains

2026-12-22. A label with a dotted line opens what the figure is and its unit: hover it, tap it or focus it with the
keyboard, and press Escape to close it. The text is in [`serve/web/terms.js`](../serve/web/terms.js), which the
engine's own pages use too.

**Setup and client settings** on a Fleet card, and the same panel on the Engine view, hold the model's id and aliases,
settings to copy for OpenAI and Anthropic clients and for curl, the APIs, inputs, features and sampling defaults, and
each flag with its meaning. The engine reports the features and the sampling defaults (`/props`, `/v1/status`,
`/v1/models`), so they appear once a model has run under this console. The flags' meaning comes from the tables in
[the configuration reference](configuration/index.md), when the console runs beside its docs.

A card's **gate** and **tools** come from the fleet file: `meta = { gated = true, tools = true }`. Without them the card
says `not stated` and `?`. Before 2026-12-22 it said `passed` for every model.

## Cost

One-second readings only while a page is open, an engine generates or a model loads. Otherwise every 5 s, card holders
every 60 s and idle models every 15 s. About 0.2% of one core and 60 MB at idle on the reference machine. An open page
receives about 2 KB a second.

## Install as an app

The page has a manifest, maskable icons and a service worker that caches only the page itself (never `/api` or `/v1`).
Served over HTTPS (a reverse proxy or a tailnet's HTTPS), it installs from the browser menu on Android, iOS and desktop.

Loopback by default. The console sends each engine the
key that engine requires, found the way `halocline serve` finds it ([API key](configuration/index.md#api-key)): its
`--api-key`, `--api-key-file` or `HALOCLINE_API_KEY` in the model's `args` or `env`, else the default key file. A
model with `--no-api-key` gets no key.

2026-12-22: the console sends that key on its own reads too (`/metrics`, `/slots`, `/api/logs`), so a model started with
`--api-key` has figures and drains before a swap. If an engine refuses the key, the page says so.

2026-12-22: the console asks for a key too, by the engine's rule. It takes the first of these that is set:

| Source | Who must send the key |
|---|---|
| `--no-api-key` | Nobody. Whoever reaches the address can load models and send requests |
| `--api-key-env VAR` | Everyone |
| `HALOCLINE_API_KEY` | Everyone |
| `~/.config/halo/api.key`, the engines' key file, made on the first start | Requests from the network or through a proxy. A program on this machine may send any key or none |

A request through `tailscale serve` or another proxy counts as one from the network. The page asks for the key once per
device and keeps it for 30 days. An API client sends it as `Authorization: Bearer KEY` or `x-api-key: KEY`.
**Clients on other machines that sent no key stop working** until they send it.
2026-12-31: glass-box engine observatory (Command Deck and telemetry page). The page is now a five-view deck (keys
1-5: Command Deck, Fleet, Gates & KLD, History, Logs; Support stays in the tab row) under local-host safe rules:
no WebGL/WebGPU, no `backdrop-filter` blur, opaque surfaces, `contain: strict` chart boxes, CPU
Uint8Array/Uint32Array canvas pixels, redraws only on SSE ticks and never while the tab is hidden. Instruments:
A arena ribbon (VMM slabs, granule zone, prompt loan, guard, squatters), B water column (L x E cells, 4 tiers x 64
heat palette, water column / canonical / prior drift lenses, pycnocline contour, local hover inspector), C layer
spine and progress X-ray, D verify funnel and window costs (per-position survival is a dash), E KV and conversation
tree (NVMe checkpoint state is a dash), F compact fleet blades (body bpw and engine KLD from `<pack>.card.json`,
Berth lease pill, 4px static/VRAM/KV fit bar).

The collector (stdlib only) reads `/dev/shm/halo-telem-<port>` with a seqlock retry, writes `viewer_ns` only while
viewers are connected, sends XOR + zlib level 1 + base64 delta frames in `/api/stream` (existing keys unchanged),
ingests `<pack>.card.json` in `console/fleet.py`, and reads Berth lease state from `berth status --format json` or
the gateway's `/v1/berth/board`. The qwen4exp engine maps the page when `HALO_TELEM_PORT` is set (the Python
server sets it to its own port) and packs host arrays into `include/halo/core/telemetry_shm.hpp` under a seqlock at
most 10 Hz only while `viewer_ns` is within 2 s: header 1024 B, cells[28672] (bits 7..6 tier SSD/pinned/VRAM-prior/
VRAM-adapted, bits 5..0 log heat), prior_bits[3072] from `res_at_start`, `vram_per_layer[64]`, arena/KV/loan/spill
and xq counters, progress stage, draft window costs. Unwatched cost is one relaxed `viewer_ns` load and return in
the progress hook (plus one load per second in the idle sampler); the pack uses no locks, syscalls or heap, and no
arithmetic changed. Still dashes because the engine does not export them yet: per-position verify survival, NVMe
checkpoint state, per-expert slot, DDR5 spill traffic, bytes per window, exact static-core and KV byte split.

Use a regular file for the telemetry page. The engine and console reject symbolic links.
Only the creator can extend a short page or initialize an incompatible header. A valid page keeps its viewer timestamp
and sequence number when reopened. See the [mapping checks](../evals/2027-01-02/telemetry-mapping/).

Tests: `python3 -m unittest console.tests.test_console` (57 tests OK; palette, XOR delta round trip, seqlock page
reader, collector viewer gate, card ingest, Berth pills). CPU test `telemetry_shm_test` passes. Build on omarchy
2026-12-31: `cmake -DHALO_MODELS="qwen4exp;qwen35"` (qwen4exp alone still fails on main's dense_kv_planner_test),
`ninja -j 2` exit 0, `ctest -L cpu` 117/119 passed (platform_system_test out-of-tree install_root and convert_tests
missing the Python `regex` module are pre-existing/environment). The console telemetry GPU gate passed on 2026-12-31:
`telemetry_shm_test` ok, shm page sanity ok, greedy identity and the open and closed ABBA arms PASS (the gate request
is [gates/console-telemetry.md](../gates/console-telemetry.md); the combined request is section C of
[gates/m5-v060.md](../gates/m5-v060.md)).
2026-12-31: fused concept modes on the Command Deck (bp/ui-concepts). The existing five views keep their shape;
the deck now has two modes. Command deck: the 24 GiB VMM arena ribbon with named proportional bands and hatched
elastic tail, prompt loan and KV residual (static trunk, verify scratch and KV bytes stay dashes), the water column
with zone labels, xq swap sparks and a computed swap rate, the verify funnel with a window-cost chart and acceptance
histogram from stored request rows, the RTX 4090 roofline panel (spec ceilings; only NVML PCIe is measured), KV and
conversation tiers, the hybrid layer spine adapted to qwen4exp, qwen35 or mistral5, and the fleet dock. Kernel &
Slot X-Ray (second mode in the same view): static sublayer swimlane per family with the progress-heartbeat cursor,
the 2-bit LM head shortlist shown as planned for a later release (not exported), exported sparsity fields, the r6144t125
scheduler constants (`kPrefillRowCap` 6144, `kDecodeSlicePermille` 125) with live slot rows, the compiled-adapter
registry and the committed SASS gate record (107 identical, 0 differ, 41 new objects; 2,783 / 0 / 2,212 functions).
Fleet & Gates adds a static isometric three-tier memory column with telemetry/card/NVML fills, the KLD-vs-measured-decode
frontier (only packs with a card KLD and stored decode), and Berth lease pills with the console's load and unload
buttons; there is no separate Berth switch endpoint. All live values come from the telemetry page, /api/stream,
`<pack>.card.json`, NVML or Berth; unexported fields remain dashes. CPU Canvas 2D/SVG only, no WebGL, no external
assets. Console tests 55 OK; serve console tests 17 OK.
2026-12-31 (motion pass, bp/ui-concepts): live snapshots now tween instead of jumping. `console/web/tween.js` holds one
shared engine and channel set: a single `requestAnimationFrame` loop capped at 30 fps runs only while a tween is
active and the tab is visible, then stops (`running` false, `raf` 0). One cubic ease-out over 720 ms; a new frame
retargets from the currently displayed value, and the same snapshot arriving again never restarts a tween. Dashes are
not numbers: a dash appears or disappears at once and numbers never tween from zero. Under
`prefers-reduced-motion: reduce` values apply immediately and the loop never starts. Command Deck: arena band edges,
GiB labels, number spans and the ribbon note tween; water column cells cross-fade per-cell RGB with reused
ImageData/column buffers and no per-frame allocations in the pixel loops, the pycnocline contour and prior waterline
interpolate per layer, and `xq_now` spawns eased swap pulses that fade; funnel costs and acceptance bins tween;
roofline PCIe bar uses `transform: scaleX()`; spine and X-Ray playhead glide between stage layers; KV slot bars use
`transform: scaleX()`. Fleet & Gates: isometric tier fills and readouts tween; Pareto points are keyed by model with
stable axes; Berth pill colour transitions stay CSS. Collector fix: `viewer_joined()` resets the delta basis so a new
`/api/stream` viewer always receives a full telemetry frame (previously a second viewer could receive an XOR delta
against another viewer's payload); the deck also ignores a delta until it holds a base frame. Headless Chromium: idle
after settle 0 rAF frames over 2 s while SSE still paints numbers once a second; active deck ~23 paints/s at 2.2 ms
average (11.8 ms max) per paint; reduced motion 0 rAF frames. Console tests 57 OK, serve console tests 17 OK.
2027-01-01 (water column recovery and empty states): a live qwen4exp water column could fall back to "Waiting for the
engine telemetry page" while the engine still served. Cause: `TelemetryPage.read` retried 8 times with no wait (about
8 us per try) while the engine holds the page odd for its whole pack (about 0.12 ms, measured on the v0.6.0 header at
40 x 256 cells); against a 10 Hz writer 0.8% of reads returned None. The collector then set `telem_frame = None` and
kept the old XOR basis, so viewers were sent null once and every later delta had no base to decode against. Fixes:
the read waits 0.5 ms between retries; a torn read keeps the last good frame on every viewer and resets the XOR basis
so the next good read is full; a delta frame carries `base` (the seq of the payload it XORs against) and the
`/api/stream` loop sends a full frame built from the last reading (`Collector.telem_full`) to any connection whose last
seq is not that base; `viewer_joined` builds a full frame at once from the last reading when one exists, so a second
viewer does not clear the first viewer. The deck refuses a delta without its base (or with another base) and opens a
new stream (`reframeStream`), which the console answers with a full frame; a decode error recovers the same way.
Empty states now name the reason instead of always saying "waiting": no model on the card, a model loading, stopping
or failed, a ready qwen4exp model whose port has written no page (it names `/dev/shm/halo-telem-PORT`), or an engine
that writes no telemetry page (only qwen4exp writes it; mistral5 and qwen35 stay dashes in the water column,
ribbon note, layer spine and Kernel X-Ray). Verification: console tests 60 OK; headless Chromium against the real
console and collector with a 10 Hz writer showed the water column drawn for 14 s without a drop to the empty state
(two tabs, two SSE readers: 31 frames, 0 undecodable); the non-exporting NemoChonk model shows "This engine writes no
telemetry page". Live on the RTX 4090 with the v0.6.0 QFN engine: loaded in 101 s; `/api/state` telem present in 20/20 samples (`vram_per_layer` 48/48 nonzero, `seq` +20/s); `/api/stream` 6/6 frames with 0 nulls; unload returned the GPU in about 10 s.
2027-01-01 (Mistral 5 glass-box writer, feat/m5-water-column): the console water column now works for Mistral 5.
`src/models/mistral5/model.cpp` opens `/dev/shm/halo-telem-<port>` through the shared `halo/core/telemetry_writer.hpp`
lifecycle (thread, 10 Hz viewer gate, mapping) when `HALO_TELEM_PORT` is set, and packs the 32 KiB page with
`src/models/mistral5/telemetry_view.hpp`: 28 target MoE layers plus the MTP layer at ordinal 28 (29 x 512 = 14848 cells,
inside the 28672-cell page and 24576-bit prior map), tiers from VRAM slots and `expert_source.has_resident`, heat from
`expert_usage`, and header fields `flags` bit 0 (Mistral 5 layout), `mtp_layer`, `slots_inflight` and
`inflight_cell[252]` for slots marked `kPendingExpertSlot`. Fields with no Mistral 5 meaning stay zero (loaned bytes, KV
cells, SSD spill, xq counters, QSA fields, draft window/policy/costs); the deck shows them as not available and overlays
in-flight target cells. Thread safety: fixed-size state is copied into a mutex-guarded snapshot under `run_mu`: the decode thread at a decode
boundary and the idle sampler under `run_mu` `try_lock`, so a viewer opening while idle sees current state. Both use
`try_lock` on the snapshot mutex and skip when busy; the sampler reads live model state only while holding `run_mu`
(longest hold: one capture, measured host cost ~36 us median / 64 us max with 29x512 arrays and 14848 slots). The
sampler copies only the snapshot for packing and never reads the model's containers; `Session::init`, `probe_adapt`,
`save_expert_profile` and `restore_cells` also take `run_mu`. Unwatched cost is one relaxed `viewer_ns` load. Platform code for the shared page lives in `halo::platform::map_shared_page` /
`unmap_shared_page`, so the platform boundary check passes. qwen4exp keeps
its behavior through the same `TelemWriter`. Host tests: `telemetry_shm_test` and new `telemetry_m5_test` ok, both also
clean under ThreadSanitizer with a two-thread real `TelemWriter` test; console tests 61 OK. No GPU run in this change: the live Mistral 5 check belongs to m5-gpu.
