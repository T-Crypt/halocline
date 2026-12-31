# Client config files

2026-12-29: config files for Claude Code and Codex live in [`docs/clients/`](clients/):

- [`claude-code.json`](clients/claude-code.json): the `env` block for Claude Code settings.
- [`codex.toml`](clients/codex.toml): the Codex provider and model settings.
- [`codex-models.json`](clients/codex-models.json): the Codex model catalog.

The files were written against Codex CLI 0.162.1 and Claude Code 2.1.302. These versions are not yet qualified: no
live client task has run against a loaded Halocline model. This page makes no speed or pass-rate claim.

## Defaults the files use

The files match a default start: `halocline serve Qwen3.8-27B-UD-Q4_K_XL-vision.halo` with no `--alias` and no
`--port`. The server listens on `127.0.0.1:8080` and reports the model as `Qwen3.8-27B UD-Q4_K_XL`, the name stored in
the quick-start pack. Change the address or the model in the files when you start with another port, another pack or
`--alias`.

`ANTHROPIC_API_KEY` is the placeholder `halocline-local`, not a secret. Requests from the same machine pass without a
key and log a warning. If the server requires a key, replace the placeholder with the key in `~/.config/halo/api.key`,
or uncomment `env_key` in `codex.toml` and set that variable.

The catalog sets `context_window` to 262144, the `--long-context` default profile. Another profile has another context:
`examples/qwen38-27b-k8v4.json` serves 175,616 tokens. The provider uses `wire_api = "responses"` and
`supports_websockets = false`, because Halocline serves `/v1/responses` and has no WebSocket route.

## Claude Code

Merge the `env` block from [`clients/claude-code.json`](clients/claude-code.json) into `~/.claude/settings.json`, or
export the variables:

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_API_KEY=halocline-local
export ANTHROPIC_MODEL="Qwen3.8-27B UD-Q4_K_XL"
claude
```

One fixed task without the interactive prompt:

```sh
claude -p "Reply with exactly: ready" --model "Qwen3.8-27B UD-Q4_K_XL"
```

## Codex

Copy [`clients/codex.toml`](clients/codex.toml) to `~/.codex/config.toml`, and set `model_catalog_json` to the absolute
path of [`clients/codex-models.json`](clients/codex-models.json). Then run:

```sh
codex
```

One fixed task without the interactive prompt:

```sh
codex exec --skip-git-repo-check --sandbox read-only "Reply with exactly: ready"
```

## Checks

The CPU test parses the three files and compares them with the server defaults, the long-context profile and the
quick-start model name:

```sh
.venv/bin/python -m unittest serve.tests.test_client_configs -v
```

The live tests run the fixed task through one client against a running server. They skip unless the environment names
the server URL and the client binary:

```sh
HALOCLINE_CLIENT_URL=http://127.0.0.1:8080 \
HALOCLINE_CLAUDE_BIN=/path/to/claude HALOCLINE_CODEX_BIN=/path/to/codex \
    .venv/bin/python -m unittest serve.tests.test_client_configs.LiveClients -v
```

Set one binary variable to run one client. The live tests need a loaded model and the server running; they have not
been run yet.
