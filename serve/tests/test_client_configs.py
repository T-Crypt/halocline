"""The client configs under docs/clients stay true to Halocline's defaults, and docs/clients.md names them.

The live tests run one fixed task through a real client only when HALOCLINE_CLIENT_URL, HALOCLINE_CODEX_BIN and
HALOCLINE_CLAUDE_BIN are set; by default they skip.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serve.config import build_parser  # noqa: E402

CLIENTS = ROOT / "docs/clients"
CLAUDE = CLIENTS / "claude-code.json"
CODEX = CLIENTS / "codex.toml"
CATALOG = CLIENTS / "codex-models.json"
DOC = ROOT / "docs/clients.md"
PLACEHOLDER_KEY = "halocline-local"
TASK = "Reply with exactly: ready"

# The catalog fields Codex 0.162.1 reads. A new or renamed field needs a check against that Codex version.
CATALOG_KEYS = frozenset({
    "slug", "display_name", "description", "default_reasoning_level", "supported_reasoning_levels", "shell_type",
    "visibility", "supported_in_api", "priority", "availability_nux", "upgrade", "base_instructions",
    "supports_reasoning_summaries", "support_verbosity", "default_verbosity", "apply_patch_tool_type",
    "truncation_policy", "supports_parallel_tool_calls", "context_window", "effective_context_window_percent",
    "experimental_supported_tools", "input_modalities", "supports_search_tool",
})


def default_address() -> tuple[str, int]:
    args = build_parser().parse_args([])
    return args.host, args.port


def long_context_default() -> int:
    source = (ROOT / "src/models/qwen35/adapter.cpp").read_text(encoding="utf-8")
    match = re.search(r"kLongContext\s*=\s*(\d+)", source)
    if not match:
        raise AssertionError("kLongContext not found in src/models/qwen35/adapter.cpp")
    return int(match.group(1))


def quick_start_model_name() -> str:
    """The name the qwen35 converter stores for the quick-start GGUF, which the server reports when --alias is unset."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    match = re.search(r"([A-Za-z0-9][A-Za-z0-9.-]*-UD-[A-Za-z0-9_]+)\.gguf", readme)
    if not match:
        raise AssertionError("quick-start UD GGUF not found in README.md")
    stem = match.group(1)
    base, _, quant = stem.partition("-UD-")
    return f"{base} UD-{quant}"


def claude_settings() -> dict:
    return json.loads(CLAUDE.read_text(encoding="utf-8"))


def codex_config() -> dict:
    return tomllib.loads(CODEX.read_text(encoding="utf-8"))


def catalog() -> dict:
    return json.loads(CATALOG.read_text(encoding="utf-8"))


class ClientConfigs(unittest.TestCase):
    def test_claude_code_base_url_matches_the_server_defaults(self):
        host, port = default_address()
        settings = claude_settings()
        self.assertEqual(set(settings), {"env"})
        self.assertEqual(settings["env"]["ANTHROPIC_BASE_URL"], f"http://{host}:{port}")

    def test_claude_code_api_key_is_a_placeholder(self):
        key = claude_settings()["env"]["ANTHROPIC_API_KEY"]
        self.assertEqual(key, PLACEHOLDER_KEY)
        self.assertFalse(key.startswith("sk-"))
        self.assertLess(len(key), 32)

    def test_model_id_is_the_default_start_name(self):
        expected = quick_start_model_name()
        self.assertEqual(expected, "Qwen3.8-27B UD-Q4_K_XL")
        self.assertEqual(claude_settings()["env"]["ANTHROPIC_MODEL"], expected)
        self.assertEqual(codex_config()["model"], expected)
        self.assertEqual([m["slug"] for m in catalog()["models"]], [expected])

    def test_codex_provider_and_routes(self):
        host, port = default_address()
        cfg = codex_config()
        self.assertEqual(set(cfg), {"model", "model_provider", "model_catalog_json", "web_search", "model_providers"})
        self.assertEqual(cfg["model_provider"], "halocline")
        self.assertEqual(cfg["web_search"], "disabled")
        self.assertTrue(cfg["model_catalog_json"].endswith("/codex-models.json"))
        provider = cfg["model_providers"]["halocline"]
        self.assertEqual(set(provider), {"name", "base_url", "wire_api", "supports_websockets",
                                         "requires_openai_auth"})
        self.assertEqual(provider["base_url"], f"http://{host}:{port}/v1")
        self.assertEqual(provider["wire_api"], "responses")
        self.assertIs(provider["supports_websockets"], False)
        self.assertIs(provider["requires_openai_auth"], False)

    def test_codex_catalog_matches_the_long_context_profile(self):
        models = catalog()["models"]
        self.assertEqual(len(models), 1)
        model = models[0]
        self.assertEqual(set(model), CATALOG_KEYS)
        self.assertEqual(set(model["truncation_policy"]), {"mode", "limit"})
        self.assertEqual(model["context_window"], 262144)
        self.assertEqual(model["context_window"], long_context_default())
        self.assertEqual(model["input_modalities"], ["text", "image"])
        self.assertIs(model["supported_in_api"], True)
        self.assertEqual(model["visibility"], "list")

    def test_docs_name_the_files_and_are_linked_from_the_readme(self):
        self.assertTrue(DOC.is_file(), "docs/clients.md is missing")
        raw = DOC.read_text(encoding="utf-8")
        text = " ".join(raw.lower().split())
        for name in ("claude-code.json", "codex.toml", "codex-models.json"):
            self.assertIn(name, text)
        self.assertIn("not yet qualified", text)
        self.assertIn("no live client", text)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("docs/clients.md", readme)


class LiveClients(unittest.TestCase):
    """One fixed task through a real client against a running Halocline server. Opt-in by environment."""

    def setUp(self):
        url = os.environ.get("HALOCLINE_CLIENT_URL")
        if not url:
            self.skipTest("set HALOCLINE_CLIENT_URL and the client binary variable to run the live task")
        self.url = url.rstrip("/")
        if self.url.endswith("/v1"):
            self.url = self.url[:-3]

    def test_codex_exec(self):
        binary = os.environ.get("HALOCLINE_CODEX_BIN")
        if not binary:
            self.skipTest("set HALOCLINE_CODEX_BIN to the codex binary")
        with tempfile.TemporaryDirectory() as tmp:
            home, work = Path(tmp) / "codex-home", Path(tmp) / "work"
            home.mkdir()
            work.mkdir()
            text = CODEX.read_text(encoding="utf-8")
            text = text.replace('"/absolute/path/to/codex-models.json"', json.dumps(str(CATALOG)))
            text = text.replace("http://127.0.0.1:8080/v1", self.url + "/v1")
            (home / "config.toml").write_text(text, encoding="utf-8")
            out = work / "last.txt"
            env = {**os.environ, "CODEX_HOME": str(home)}
            proc = subprocess.run([binary, "exec", "--skip-git-repo-check", "--sandbox", "read-only", "--ephemeral",
                                   "-C", str(work), "-o", str(out), TASK],
                                  cwd=tmp, env=env, capture_output=True, text=True, timeout=600)
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            self.assertIn("ready", out.read_text(encoding="utf-8").strip().lower())

    def test_claude_print(self):
        binary = os.environ.get("HALOCLINE_CLAUDE_BIN")
        if not binary:
            self.skipTest("set HALOCLINE_CLAUDE_BIN to the claude binary")
        model = claude_settings()["env"]["ANTHROPIC_MODEL"]
        env = {**os.environ, "ANTHROPIC_BASE_URL": self.url, "ANTHROPIC_API_KEY": PLACEHOLDER_KEY,
               "ANTHROPIC_MODEL": model}
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run([binary, "-p", TASK, "--bare", "--model", model, "--output-format", "text",
                                   "--no-session-persistence", "--tools", ""],
                                  cwd=tmp, env=env, capture_output=True, text=True, timeout=600)
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            self.assertIn("ready", proc.stdout.lower())


if __name__ == "__main__":
    unittest.main()
