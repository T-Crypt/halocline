# Copilot instructions

Halocline is an inference engine for sparse and dense Qwen4 models on one NVIDIA Ada card (sm_89) on Linux x64. The engine is C++ and CUDA in `src/` and `include/`; the server is Python in `serve/`; the site is in `site/`.

Read `AGENTS.md`, `CONTRIBUTING.md` and `docs/testing.md` before you suggest a change. Stay in scope: no Windows or macOS native build, no new model family, no cloud service, and no tool nobody asked for.

When you review a pull request, look for:

- memory safety and bounds in C++/CUDA, pack parsing, and request handling;
- a number that does not name its `evals/` or `gates/` run;
- the gates: build, CPU suite, GPU suite, KLD and SASS;
- secrets, new network exposure, shell injection, unsafe deserialization, and a wider bind, Host or CORS rule;
- the loopback default and the Host and Origin checks in `serve/security.py`.

Style: short plain English, active voice, no em dashes, no AI jargon, and no generated-by or AI-attribution lines. Do not suggest a push or a publish. Keep comments short and only where the code is not obvious.
