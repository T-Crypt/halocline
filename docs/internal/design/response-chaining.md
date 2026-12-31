# Optional Responses chaining: proposal and decision note

> Status: **planned** (written down, not built). Date: 2026-12-29. Nothing in this page is a measured claim.
> Scope: `serve/` only, no engine protocol change. Checked: Halocline at origin/main `9017090a`; Hyperflare at `0ee7748`.

Optional Responses chaining means opt-in `store: true` on `POST /v1/responses`, a `previous_response_id` that
continues from a stored response, and `GET`/`DELETE /v1/responses/{id}`. This note covers Halocline today,
Hyperflare's version, the maintainer decision, the design if approved, and measurement.

## 1. Halocline today

The Responses API is stateless. Every fact below comes from the code and docs in this tree.

- `serve/api/responses.py` module docstring: "Stateless: the client resends the whole conversation in
  `input` (`store: false`)." `check_request` refuses `previous_response_id` and `conversation` with HTTP 400
  `unsupported_parameter`; `input_messages` refuses `item_reference`.
- `Assembler.__init__` sets `"store": False` and `"previous_response_id": None` in every response object. No
  request field changes either.
- `/v1/responses/...` on POST answers HTTP 404 `not_found` ("this server keeps no responses (stateless); send
  the whole conversation to POST /v1/responses"). GET falls to the generic 404 because `do_GET` has no
  `/v1/responses/` branch. `Handler` defines only `do_OPTIONS`, `do_GET` and `do_POST`, so DELETE returns 501.
- `docs/running.md`, "The stats page": "The server keeps no prompt or answer text, so the detail's Content
  section says exactly that." `serve/web/monitor.js` repeats it. `docs/configuration/sampling.md` makes no
  stateless claim for Responses; its stored-text line covers `/v1/score` only.

Halocline does keep conversations, keyed by session headers and prompt prefix, never by response id:

- `Handler.SESSION_HEADERS` reads `x-llm-flow-id`, `x-claude-code-session-id`, `x-session-id` or
  `x-session-affinity`, else the body's `session_id` (`Handler._session_id`). `ProcessEngine.session_slot`
  maps that session id to a batch slot: `pick_slot` tries the session's own slot first, then the longest
  held prefix, and `claim_slot` binds a slot to a session. The slot holds the K/V.
- Parked conversations in RAM follow `--conversation-cache-mib` (default 0, off),
  `--conversation-cache-slots` (4) and `--conversation-cache-min-free-mib` (2560 MiB); the disk tier follows
  `--conversation-cache-disk-mib` (default 0, off) (`docs/configuration/index.md`, "Conversation cache";
  `docs/running.md`, "Conversations on disk"). The engine matches parked conversations by prompt prefix.
- A response id exists per request: `new_id("resp")` builds `resp_<32 hex>`, and `Handler._open_live` registers
  it in `LiveRequests` for `/v1/answer_now`. Nothing keeps it after the response ends.

## 2. What Hyperflare does (context, checked at 0ee7748)

Sources: `docs/api.md` "Responses storage, chaining, and WebSocket mode" and its WebSocket paragraph;
`helios/src/server/responses.rs`; `helios/src/server/http.rs`; `helios/src/server.rs`.

- `store` defaults to `false` (explicit `null` becomes `false`); `conversation`, background requests and
  automatic truncation are rejected. Response ids are `resp-<32 lowercase hex>`, 128-bit random.
- `store: true` keeps the completed or incomplete response in a process-local, in-memory LRU and idle-TTL
  store: `DEFAULT_MAX_ENTRIES` 1,024, `DEFAULT_MAX_BYTES` 256 MiB estimated, `DEFAULT_TTL` 3,600 s idle,
  refreshed on lookup. `ResponseStore` evicts expired entries first, then the oldest `last_accessed`
  (tie-broken by `access_tick`). These are fixed constants; `config.rs` has no knob for them.
- The entry is `CachedResponse`: the id, the canonical items through this response's output (top-level
  `instructions` excluded), a verified rendered-prefix handle (`prefix`, `RenderedPrefix`), the serialized
  `response` object and `estimated_bytes`. Failed and cancelled turns are never stored; an entry over
  256 MiB is not retained; entries drop on restart, eviction or expiry.
- Chaining resolves `previous_response_id`, splices only the delta `input` items and reuses the verified
  rendered token prefixes without re-tokenizing unchanged turns. Several responses can chain from one id, so
  a conversation branches. A `store: false` request may chain from a stored id and stores nothing. A missing,
  expired, evicted or deleted id answers HTTP 400, `code: "previous_response_not_found"`, `param:
  "previous_response_id"` (`previous_response_not_found_body`, `PreparationError::PreviousResponseNotFound`).
- `responses::retrieve` returns the stored response object (without `timings`), else 404 `not_found_error`;
  `responses::delete` returns `{"id", "object": "response.deleted", "deleted": true}`, else 404. Both need
  the API key and take no admission slot.

## 3. Why the maintainer decides first

1. It changes a documented property: `docs/running.md`, the `responses.py` docstring and the current 404 text
   all say the server keeps no responses.
2. It keeps response text and rendered input in memory. `/monitor` tells the operator the server keeps no
   prompt or answer text; a stored response holds both until eviction, expiry or DELETE.
3. It competes for RAM. Host RAM holds the engine's parked conversations and expert tiers
   (`--conversation-cache-min-free-mib` guards 2,560 MiB); a response store sits in that RAM, next to a 24 GB
   card whose budget is audited in `VRAM_BUDGET_AUDIT.md`.
4. CONTRIBUTING closes "a lossy change as a default without the maintainer's decision", requires measured
   defaults, and says to ask in an issue before something large.

Questions for the maintainer:

1. Is chaining wanted at all? A client that resends the full input already gets the engine's prefix reuse.
2. Opt-in server flag (default off) plus per-request `store: true`, or `store: true` alone, or the flag only?
   With the flag off, does `store: true` fail with 400 or run as `store: false`?
3. Bounds: entries, bytes and idle TTL. Hyperflare's 1,024 / 256 MiB / 3,600 s are its own numbers.
4. RAM only, or the disk conversation tier too? RAM only is simpler and puts no text on disk.
5. What does an unknown or evicted id answer: 400 `previous_response_not_found` (Hyperflare's shape) or 404?
6. Session header cache: keep the store independent of session headers, or bind an entry to its session id?

## 4. Design, if approved

Server-only, inside `serve/`. Suggested files: a new `serve/api/responses_store.py`, and edits to
`serve/handler.py` (the `GET` branch, a new `do_DELETE`, the chain step in `_responses_prepare`, the store
hook in `_responses`). No engine flag, no engine protocol message.

**Store.** `ResponseStore` behind a lock (`Handler` runs under `ThreadingHTTPServer`). Entry fields: `id`;
`items`, the canonical items (request input plus response output, in the shapes `input_messages` reads back:
`message`, `reasoning`, `function_call`, `custom_tool_call`); `rendered`, the prompt text from
`Service.render_text`, its token count and the settings that shaped the template (model, tools, tool_choice,
text.format, reasoning effort, enable_thinking, chat_template_kwargs); `response`, the final object from
`Assembler.snapshot`; `bytes`, an estimate of items, rendered text and response JSON; `last_used`. Insert
evicts expired entries first, then the oldest `last_used`, until the entry fits the count and byte caps (an
entry over the byte cap is not stored). All three bounds apply: entries, bytes, idle TTL. `instructions` stay
per-request, not in `items`.

**Chain step** (`previous_response_id` on `POST /v1/responses`):

1. Look up the id. Missing means the error picked in question 5 (proposed: HTTP 400,
   `invalid_request_error`, `param: "previous_response_id"`, `code: "previous_response_not_found"`).
2. Build the item list as `entry.items` plus the new `input` items, parsed by the same `input_messages`
   rules as a fresh request.
3. Render through the same frontend as a full request (`_responses_prepare` to `Service.prepare`, then
   `render_text` and `ChatTemplate.render`). The chain step never splices rendered text or token ids by hand.
4. Verify the rendered prefix: the new rendered prompt must start with `entry.rendered.text`. When it does,
   the prefix is the same token prefix the engine already matches for a resent conversation
   (`ProcessEngine.pick_slot`, parked conversations, the `reused` count). Where the server tokenizes in
   `encode_prompt` (media), it can reuse the stored prefix ids after the text check and tokenize the suffix
   only. On a failed check (different instructions, tools, effort or template kwargs), the request runs from
   the full item list and the store records no prefix.
5. Echo `previous_response_id` and `store` truthfully in the response object.
6. Store the entry when `store` is true and the turn ends `completed` or `incomplete` (`length`). A `failed`,
   `cancelled` or disconnected turn stores nothing. A `store: false` request may chain from a stored id and
   stores nothing.

**Routes.** `GET /v1/responses/{id}` returns the stored `response` object with `_authorized`, takes no
admission turn, and answers HTTP 404 `not_found_error` when the id is absent. `DELETE /v1/responses/{id}` is
a new `do_DELETE` with `_authorized`; it removes the entry and returns
`{"id", "object": "response.deleted", "deleted": true}`, or 404. Both routes refuse while the feature flag is
off. `conversation` and `item_reference` stay refused as today; `store` must be a boolean, else 400.

**Privacy and reporting.** Entries stay in process memory, never on disk, never in the log, never in
`/monitor` or `/metrics` request rows; `DELETE`, TTL expiry, eviction and process exit remove them. The
response object reports `store: true` or `false`. `/metrics` can add `responses_store: {entries, bytes,
evictions}` (counts only) if wanted.

**Session cache.** `session_slot` stays as it is. A chained request carries the same session headers and
lands in the same slot. A branch from one id under another session gets another slot, and the engine's
prefix match decides reuse. The store never reads or writes `session_slot`.

## 5. Not in this note

- WebSocket `GET /v1/responses` and connection-local state (Hyperflare `docs/api.md`, WebSocket paragraph;
  `helios/src/server/websocket.rs`). Halocline serves HTTP/1.0 SSE (`Handler.protocol_version = "HTTP/1.0"`),
  and Hyperflare's Codex config sets `supports_websockets = false` (`docs/clients/codex.toml`). Separate.
- `Cache-Control: no-store` and `cache_salt` (review item F14). Separate.

## 6. Measurement and gates

Every number needs an eval directory under `evals/<date>/<name>/` before any doc quotes it:

- RAM held at the cap: RSS and store bytes at the entry cap, byte cap and after TTL expiry; parked
  conversation bytes from the `CONV` line; free RAM against `conversation-cache-min-free-mib`.
- Prefix reuse on a chained turn against resending the full input: `reused` on the `DONE` line and
  `usage.input_tokens_details.cached_tokens`.
- TTFT difference: chained turn against resent full input, ABBA, same power limit. Both send the same
  rendered prompt and the engine matches token ids either way; any gain is JSON parse, and tokenization on
  the media path only.
- Unchanged behaviour without the store: identical responses, zero store entries, unchanged errors.

CPU gates, no GPU and no KLD:

- `serve/tests`: two-turn chain; branch from one id; eviction by entries, bytes and TTL; unknown, expired,
  evicted and deleted id; `store: false` chains without retaining; `GET` and `DELETE`; flag off behaves as
  today. Existing `test_responses.py` passes, including `test_errors_use_the_responses_format` (current
  `previous_response_id` 400; it changes only with the decision).
- Docs: this page, its row in `docs/internal/README.md`, and a dated `docs/running.md` entry if a flag ships.
  No GPU run, no KLD gate, no SASS record: the change is Python only.
