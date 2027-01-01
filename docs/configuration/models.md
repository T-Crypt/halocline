# The model entry

A server process serves one model. The config file names it in `models`, a list of exactly one entry; a file with more
than one entry is refused at start. To serve several models on one card, run one `halocline serve` per model behind
the Halocline console, which starts and stops them and routes requests by name ([console](../console.md)).

```json
{
  "version": 2,
  "engine": { "conversation-cache-disk-mib": 32768, "idle-sleep": 300, "vram-reserve-mib": 500 },
  "models": [
    { "alias": "Flash-Next", "model": "flash-next.halo", "gpu": "0", "kv": "int8", "max-context": 262144, "parallel": 4,
      "slot-full-context": true, "vision": "dynamic" }
  ],
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

- `models`: one entry with a `model` (relative to the file) and an optional `alias`, the name the API reports.
- `engine`: engine settings the model takes. The entry's own value wins.
- `server`: the server's own settings: `host`, `port`, `api-key-file`, `no-api-key`, `allowed-host`, `cors-origin`,
  `image-url-host`, `image-dir`, `image-remote-only`, `max-payload-mib`, `queue-limit`, `lazy`, `open`, `debug`,
  `request-lines`.
- An entry takes engine flags and these server options: `gpu`, `vision`, `parallel`, `slot-full-context`, `idle-sleep`,
  `idle-unload`, `min-free-vram-mib`, `fit-max-tokens`, `grammar`, `video-max-tokens`, the reasoning settings and the
  sampling defaults.
- `version` is `2`. A file in the old shape (no `models`, or a version below 2) is refused with the command that
  converts it (`tools/migrations/config_v1_to_v2.py`). An unknown key is refused too.
- The command line wins.

## Checks at start

The entry is checked before anything loads, by the engine's own rules:

| | Model entry or command line | Top-level `engine` |
|---|---|---|
| Flag the model does not have | stops the start | left out; a start line says so |
| Value the model refuses (`max-context` past its maximum) | stops the start | stops the start |
| Unknown name | stops the start | stops the start |

`kv` takes the model's own values: the Qwen4 sparse path and the dense path take `fp16`, `int8`, `q4_0` and `k8v4`;
Mistral5 takes `bf16`, `fp16` and `fp8` and refuses `int8`. Another value stops the start.

## Requests

A request's `model` is the alias or the file's name on every API; any other name is a 404. `/v1/models` lists the model
as `loaded`, `loading`, `unloaded` or `failed`. A request that arrives while the model loads waits for it; a streamed
response sends keep-alive comments every 10 s while it waits. A failed start load ends the server.

`POST /v1/load` loads the model ahead of a request, and `POST /v1/unload` ends its engine; the next request loads it
again. Conversations on disk survive an unload when `conversation-cache-disk-mib` is on.

2026-12-29: `GET /v1/models/{id}` returns the same model card that `/v1/models` lists, for the served name or the
model file's name (a slash in the id is allowed). An unknown id is a 404 with `error.code` `model_not_found`. The card
carries two vLLM fields: `max_model_len`, the served context (equal to `meta.n_ctx`), present only when the context is
known, and `root`, the engine's model path when it has one, else the served alias.
