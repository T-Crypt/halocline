# Running the server

Settings: [configuration](configuration/index.md). Diagnostic flags: `halocline --help`. Several models: one server each, behind the [console](console.md); several releases (branches) behind one page and port: [the console](console.md).

## Start-up

The page is up at once and the model loads behind it. The header reads `Loading` with the percent over a progress bar
while weights load; the stats page's Load button for a model loads it. `/health` and `/metrics` show the load. A failed
start-up load ends the server. Requests wait during a load and get a 503 if it fails.

## Concurrent requests: `--parallel N`

`--parallel N` (1 to 8) serves up to N requests in batch slots.
Requests take the engine controls in queue order. A heartbeat keeps the request's place. A yielded read rejoins at the back.
Slot selection is separate. A cache hit can pass the oldest slot waiter only within the overtake limit.
`--max-context` is shared:
each slot holds `max-context / N` tokens (`--parallel 4 --max-context 262144` gives four slots of 65,536; a slot never gets
under 256). A request longer than its slot is refused with a 400 that names the length. `--slot-full-context` gives every
slot the whole `--max-context`, at N times the KV cache.

Check `engine.batch_prefill` in `/metrics`. A value of `1` permits concurrent text prompts to share a forward pass.
Each slot keeps its own positions, recurrent state, attention cache and draft history.
Check `prefill_done` in `/slots` for prompt progress and `generated` for decode progress.
After the last prompt block, `waiting` means the slot awaits its first output token.
The first decode window consumes the last prompt token.
The engine logs `halo batch: prefill N slots, M rows` when a pass serves multiple prompts.

Each prompt receives part of the row budget. This can delay the first reply in a burst.
With active decoders, Qwen reads up to 1,024 prompt rows per pass. Mistral 5 reads up to 6,144.
Mistral 5 allocates 12.5% of that read time to the decoders that waited.
This limits work, not elapsed time. Smaller passes can increase the time to finish the group.
When no slot can decode, scheduled reads use the full available budget.
Prompt boundaries can change rounding and the choice between nearly equal tokens.
Inline reads keep their own chunk, budget and yield rules. They do not join the scheduled batch.
Media and scoring requests keep their inline paths.
On Flash-Next, `--short-read N` reads a fresh text part of at most N tokens through inline decode windows.
It does not evict or preempt a decoding slot. Dense Qwen does not support short reads.

Mistral5 enables MTP drafting (`--spec 4`) when one slot is active. With two or more active slots it skips MTP
drafting because verification rows cost as much as fresh batch rows on the shared MoE cache; pair throughput stays
at the non-drafting rate and output is unchanged.

The Mistral5 prompt block holds up to 16,384 rows. Each slot keeps its own checkpoints.

Solo cache continuations, media, control vectors and layer-major evaluation keep their inline paths.
`--short-read N` bypasses the scheduled batch for a fresh text part of at most N tokens. It runs through the inline decode/verify path on Mistral5; it does not wait for the scheduled prompt batch, and it does not evict or preempt a decoding slot. This exception applies only to those short parts.
An inline text read can yield at a chunk boundary to a prompt at most half its size.
This requires prompt caching and a free slot. Each read can yield twice.

2026-12-29: `--queue-limit N` (default 16) caps the requests waiting for a turn or a free slot on this path and the
single-stream path. One more generation request gets HTTP 429 with `error.code` `queue_full`. The default awaits a
measured burst.

### Session affinity

With `--parallel`, a request that names its session goes to the slot that session last used, so the next turn continues the K/V already
there. The session is the first of these headers that is set, then the request body's `session_id`: `x-llm-flow-id`,
`x-claude-code-session-id`, `x-session-id`, `x-session-affinity`.

If the session has no free slot, the server prefers an unowned slot.
A request without a session can take an owned slot only after five seconds of inactivity.
This protects the cached conversation between turns but can delay admission even when a slot is idle.
The server prefers the longest matching prefix among eligible slots, then an empty slot, then the least recently used slot.
A new claim clears the previous owner. Overlapping requests from one session can use different slots.

For text, a slot can reuse different token IDs that encode the same bytes through a complete token boundary.
If the last reply changes, the engine also checks resident turn checkpoints.
The retained tokens must leave room for the answer.

## The console log

Every line starts with `[server]`. Values are `key=value`. Start-up prints a legend, a line per model, `ready`, `loaded`, `kv`, `slots`.
While a prompt is read, a slot prints `pp=<read>/<total>` with the rate. While requests generate, a `live` line appears every 2 s.
Each request ends with one `done` line:

```
[server] s1 done  pp=96/89c 0.1s  tg=1720 119.6t/s acc=65% dl=2.9  ttft=0.1s  end=stop  hit=89.7%  pcie=39.3%
```

- `pp=<prompt tokens>/<cached>c`: the rate counts newly read tokens only.
- `acc`: drafts accepted over drafts offered. `dl`: tokens per window. Both are absent when the request did not draft.
- `end`: `stop`, `length`, `cancelled`, `disconnect` or `error`.
- `hit`: expert cache hit rate. `pcie`: share of routed experts read over PCIe. `ssd`: the share read from the SSD file,
  when some experts stay in it.

The engine's own `halo ...` lines go to `~/.cache/halo/<id>/engine.log`, one folder per model file (`<id>` is 16 hex digits
taken from the file's meta section); `[server] engine log: PATH` names it when the engine fails to start. The folder also holds the
conversation cache. Nothing is unpacked from the model file: the server reads the tokenizer from its sections, and the engine and `halocline-vision`
read the vision projector inside it.

## The stats page

The server's address serves a page, updated every second from `/metrics`, `/slots` and `/api/logs`: GPU load, power, VRAM and temperature,
RAM and disk, decode and prefill rates with 60 s charts, slots, the newest requests, and the console lines.

- `live.prefill_tok_s_mean` sums active read rates, excluding cached tokens. It is `null` without a measured active read.
- The chart samples once per second. Without a live rate, it shows reads completed since the previous sample once.
  A gap means no measurement yet. Zero means no prompt read.
- `Prefill · Last request` uses `timings.prompt_per_second` from the newest completed request. Missing timings never borrow another request's rate.

`GET /slots` reports `parser_state` during generation (`reasoning`, `content` or `call`). Otherwise it returns `null`.
During a call, `tool` shows the declared name when available. `tool_argument_chars` counts JSON characters so far.
The count includes punctuation. It can advance even when the client receives no argument chunks.
Authorized readers can see the tool name and argument length, but this route never returns the arguments.
Outside a call, the name is `null` and the count is zero.

Three quiet figures sit in it, each from `/metrics`:

- `N chats cached · X GiB` at the right of the Speed footer: the conversations parked in RAM (`conversation`: `parked`,
  `bytes`, `evictions`, and the last restore's `restored` tokens and `restored_ms`, in the tooltip). The server reads them
  from the engine's `CONV` lines; a new engine process starts empty.
- `N requests served · M tokens written` under the Slots table (`totals`: requests, prompt, reused and written tokens, prompt
  and decode time since the server started; the rest in the tooltip).
- The header word reads `Thinking`, `Answering` or `Tool call` (`live.phase`) while exactly one request runs.

`/slots` samples `draft_len` once per 100 ms interval with output, so the live value can lag generation.
The server reads the final window counts again for the request history, including a window containing only the stop token.

The log panel shows the engine's long cache lines short (`cache: restored 187k tokens in 912 ms`); the log and `/api/logs`
keep the raw line.

The stats page has an Engine tab and a Monitor page (2026-11-17), and a time on every request. The Engine tab reads `/metrics` and shows
the pack (name, path, quant, `max_context`), the KV format with its resident cells and elastic ceiling, the drafter (MTP or
block, verify window, cache format, window and ring) or `None`, the experts on the card, in the RAM arena and on the SSD
with the last request's hit and the PCIe share (a dense model shows its weights on the card and in RAM instead), the
conversation cache's budget and figures, and the machine's clocks, PCIe traffic, disk writes and driver. A stat the
loaded model does not have is left out, not shown as 0. The Speed footer names the engine's shape (`KV INT8 · MTP 6 ·
14.0k experts`). The Requests table gains time to first token and the wait before its turn; the endpoint moves to the
monitor's request detail. `/monitor`, linked from the header, is the request inspector: every kept request (the newest
12, or all 500 with `?requests=all`) with its prompt and output tokens, prefill and decode rates, wait, load, first
token, draft offers and acceptance, tokens per window, expert shares and the DONE timings. The server keeps no prompt or
answer text, so the detail's Content section says exactly that. `/metrics` also carries `engine.path`, `live.tok_s_mean`, `live.max_tokens`,
`requests_kept`, each GPU's `clock_sm_mhz` and `clock_mem_mhz`, `hardware.disk_write_mb`, and per request `queue_s`,
`load_s` and `timings`.

Each `/metrics` request row reports `canonical_prompt_tokens` for comparison with API usage.
It is `null` if the engine never counted the text. `prompt_tokens` counts the physical tokens the engine processed.
The two values can differ when a cached reply encodes the same text with different token boundaries.

2026-12-22: a **Connect** tab holds the server's address, the model name, settings to copy for OpenAI and Anthropic
clients, the APIs and features the server reports, the sampling defaults and links for help. A label with a dotted line
opens what the figure is and its unit, by hover, tap or keyboard focus. The Experts block names the share read over PCIe
`PCIe`; it said `Peer` before, from the time of two cards. When the server stops answering, both pages say so, dim the
last figures and give their time.

## Conversations on disk: `--conversation-cache-disk-mib`

Off at 0. With a budget, conversations of at least 8,192 tokens (4,096 on the dense path) are written to `conversations` in the model's cache folder when they leave
RAM or the session, or at exit. The image holds the conversation's KV state, its pictures and its checkpoints; `--prompt-cache`
sets how many checkpoints a conversation keeps. Each file is named for the model and every setting that changes the state's
bytes, and a read checks the headers and every block's hash: a mismatch drops the conversation. The folder keeps to its budget
(least recently used first). After a restart, a prompt that starts with a stored conversation reads it back.

### When the cache folder is not on persistent storage

_Noted 2026-12-11, from a contributor's 2026-12-09/10 WSL2 run._

The server always supplies a default conversation directory: `with_conversation_dir` (`serve/engine/modelfile.py:36-42`) appends
`--conversation-cache-dir <model cache>/conversations` whenever `--conversation-cache-disk-mib` is above zero and no directory is named, so the disk tier is never
silently off. The default does not promise the folder outlives the host. On a container or WSL2 machine whose home or cache is ephemeral, a restart or rebuild
deletes `~/.cache/halo`, and the parked conversations go with it.

Nothing fails on the client. A prompt that starts with a stored conversation does not read back; it re-prefills cold, so the first request after the
restart pays full prefill latency instead of the fast restore. Name `--conversation-cache-dir` to a persistent path to keep the folder. The restart that showed this is a
contributor's run; per CONTRIBUTING.md its figures are linked as their report ([PR #71](https://github.com/T-Crypt/halocline/pull/71),
`evals/2026-12-10/a3b-full-1m-deployment-validation/`) until reproduced on the maintainer's hardware.

## Sleep: `--idle-sleep`

After the given seconds without requests, the engine frees its VRAM (the driver moves the GPU state to host memory). The process and its
RAM copy of the experts stay; a dense model has no expert cache to give back first, so the driver moves all of its GPU state. The next
request wakes it in a few seconds. Linux only. The server stays awake when the GPU state would not fit in
free RAM with 8 GiB to spare. `--idle-unload` ends the process instead.

## Memory floors

Halocline refuses settings that would leave the machine without memory, and never shrinks what you asked for:

- `--vram-reserve-mib` below the floor is refused: 128 MiB on Linux, 256 MiB on WSL2, where the driver pages GPU memory.
  The serve `VRAM [mib]` command applies the same floor and keeps at least 128 expert slots; `WAKE` refills the
  placements the shrink removed.
- `--ram-reserve-mib` (default 2048) is the RAM left free for the rest of the system. The engine allocates its host buffers
  first, or holds their RAM when it page-locks them later; the expert tiers then take the free RAM less the reserve and less
  the driver's tracking of the pages they pin (`RAM floor ...` in the start log). The plan leaves 2 GiB beside the reserve
  for the host memory the engine takes after it has read the free RAM (CUDA graphs, the first request), so the free RAM
  settles above the guard, not on it. When some experts stay in the file, the
  tiers also leave a floor to the OS file cache they are read through: one prompt chunk's file reads and two layers' share of
  those experts, at least 4 GiB. Programs left idle beside a small reserve may be swapped out.
- While serving, the RAM guard holds the reserve: below it, it parks conversations to disk or drops them. A request waits up to 30 s
  for RAM to return. A running request stops with an error only when RAM is critical (under 1 GiB free, or below the reserve under
  memory pressure). `--ram-reserve-mib 0` turns the guard off.
- Experts left in the file show in the start log's `INFO spill_experts=... spill_bytes=...` line and in the stats page's
  Experts block (`N experts on SSD (X GiB)`), which turns amber.
- With experts in the file, greedy output can change between two starts. The free RAM at start decides which experts stay in
  the file, and placement changes rounding. Three Flash-Next starts with the same `--expert-cache 1700` left 2,268, 2,227
  and 2,213 experts there (`evals/2026-12-22/expert-split-kld`). To repeat a run, keep every expert in VRAM or RAM and pin
  `--expert-cache` with `--adapt-swaps 0`.
- The disk tier's RAM floor is the reserve plus a GiB.
- `--resident-budget-gib` that would leave less than the floor is refused with the largest safe value.

## Vision: `--vision`

`--vision off | dynamic | cpu | <GPU number>` (config: `"vision"` in a model entry). The encoder is Halocline's own, and it
reads the projector in place from the model file's `vision/mmproj` section.

| Mode | Encoder runs | VRAM cost |
| --- | --- | --- |
| `off` | none | none |
| GPU number | sidecar `halocline-vision` on that card | about 2.2 GiB while it runs |
| `dynamic` | inside the engine, on the main card | none at rest (the encoder waits in host RAM); the dense path borrows the prompt workspace for each picture |
| `cpu` | sidecar on the CPU | none, and slow |

Both packs carry the projector. Measured on the 19 airbench vision images, one fresh request each
([`halocline-vision-dynamic`](../evals/2026-11-20/halocline-vision-dynamic/)):

| Pack | `--vision cpu` | `--vision dynamic` |
| --- | --- | --- |
| Sparse | 317 s to first tokens in all, median 16.1 s | 22 s in all, median 1.2 s; same replies, depth speed and VRAM unchanged |
| Dense, 262,144 tokens | 305 s in all, median 14.8 s | refuses each image: no device memory for the encoder's 958-1,165 MiB arena |
| Dense, 262,144 tokens, encoder in the borrowed prompt workspace (2026-11-21) | 298 and 290 s in all, median 14.4 and 14.2 s | 10.2 s in all, median 0.53 s; peak 23,458 MiB against 23,456, depth speed unchanged |

The 2026-11-21 row is an ABBA run ([`halocline-vision-lend`](../evals/2026-11-21/halocline-vision-lend/)). Each encoder
gives the same 19 replies in both of its arms; between them 17 of 19 are the same, and the two chart replies word their
first steps differently inside the 64-token cap.

The CPU sidecar rounds each product input to bf16, as the CUDA encoder does, and the two sit equally far from an fp32
encoder (relative L2 1.30e-2 and 1.28e-2). The CUDA encoder reads an image in 6-77 ms.
Serve both with `--vision dynamic`. The dense path has no arena to spare at 262,144 tokens, so its encoder borrows the
prompt workspace (about 1.3 GiB, already in the plan, idle while a picture is encoded) and hands it back before the
next chunk; a picture that cannot be placed there, or whose encode fails on the card, is encoded on the CPU on every
hardware thread. A dense model's `--vision cpu` sidecar takes every hardware thread too (32 on the reference
machine: 9.87 s median a picture against 13.05 s at the sidecar's default of 16).
The first vision check is [`halocline-vision`](../evals/2026-11-19/halocline-vision/). Which images a request may name:
[image sources](configuration/image-sources.md). An image may not sit in a system prompt.

`--vision-weights resident | on-demand` (config: `"vision-weights"` in the engine entry) says where the encoder's
weights wait between images, and only `dynamic` is affected. `resident` is what `--vision` did before 2026-12-07: the
start makes one page-locked copy of the projector and keeps it for the life of the process, so an image costs only the
upload into the borrowed slots. `on-demand` has each image open the model's `vision/mmproj` range, stage its own pinned
copy, and end that copy once the upload has finished, so an engine that is not encoding holds none of it. Measured on
the 869 MiB projector of the sparse UD-IQ3_XXS pack, the two arms alternating on one build
([`vision-weights-on-demand`](../evals/2026-12-07/vision-weights-on-demand/)): `on-demand` idles 869 to 871 MiB lower,
every image costs 363 to 374 ms more (`stage` 301 to 311 ms and `unpin` 62 to 63 ms of the engine's line), and its peak
during an image sits 1.7 GiB above its own idle RSS where `resident`'s peak sits 233 MiB above its own, 862 to 871 MiB
higher peak to peak. The peak is why `resident` is the default: `on-demand` is for a host that wants the RAM back
between images and can afford the top of an image. `on-demand` opens the pack by path for each image, so a `.halo` file
replaced while the server runs (a release swap renames the new file over the old one) leaves the next image reading the
new file at the old offset: the loading mappings keep the old inode for everything else, and the projector parse
refuses most such files, but the outcome depends on what the new file holds.

A count prices the media in a prompt without reading or encoding it, on both count routes
`/v1/chat/completions/count_tokens` and `/v1/messages/count_tokens` (2026-12-10). A counted picture holds room for the
ceiling that encoder states on its start line, less the one pad the reserve credits, plus the three tokens the template
renders for it: 4098 at this build's stated 4096. A counted video holds room for `video-max-tokens` over all its groups
plus what each group brings around them, at half the encoder's frames ceiling of groups: 12032 at the defaults of 8192
tokens and 768 frames, and that figure moves with `--video-max-tokens`. The two add, so two images and two videos count
32260 ([`media-token-accounts`](../evals/2026-12-08/media-token-accounts/)). Before this a counted picture held the
marker's 56 tokens, so a client that sized `max_tokens` from a count came out 2549 tokens short of the picture it was
measuring. An overflow refusal now names its own numbers: `n_prompt_tokens`, `n_ctx` and `output_max` on all three
frontends.
Requests are still never truncated. The picture ceiling is the encoder's own and the server keeps no copy of it. The
server starts the sidecar without `--max-tokens`, so a served model prices a picture at its build default, and only a
sidecar started by hand moves that figure. A count cannot wait for a load: a media count or a video request to a server
whose model is not loaded yet answers 503 asking for the load, as any request does during a load.

## Video

With image input on, a user message names a video as it names an image, from the same
[sources](configuration/image-sources.md):

| API | Part |
| --- | --- |
| OpenAI chat | `{"type": "video_url", "video_url": {"url": "..."}}`; llama.cpp's `{"type": "input_video", "input_video": {"url": "..."}}` |
| Responses | `{"type": "input_video", "video_url": "..."}` |
| Anthropic | `{"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": "..."}}`, or a `url` source |

Frames are sampled as the model's own processor samples them: 2 a second, 4 to 768, evenly spaced. A part may set `fps` (up to 60)
and `max_frames` (4 to 768). All frames are scaled to one size so the whole video fits `video-max-tokens` (default 8192 image
tokens), and each pair of frames is read as one picture with its time in the prompt. Only the video stream is read: audio is
ignored and rotation metadata is not applied, so a phone's portrait clip arrives sideways. A video may be 1 GiB and 10 minutes.

Decoding uses FFmpeg 6, 7, 8 or 9 from the machine ([platforms](platforms.md#ffmpeg-for-video)). At start the server prints
`[server] video on, FFmpeg 8 (...)`, or `off` with the reason, and then a video is refused with that reason.

Frames decode with NVDEC when the encoder runs on a card (`--vision <GPU number>`) and FFmpeg's build and the card allow it;
`--vision cpu` and `--vision dynamic` decode on the CPU. The encoder caches a video by its bytes and sampling, so a second
question about the same video reuses its embeddings.
