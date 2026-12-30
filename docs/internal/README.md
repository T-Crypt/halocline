# Internal notes

These are the project's working notes, not user documentation: plans, port notes, the base snapshot's ledger, the
research recipe and the reference machine. They record how the engine was built and measured. The user docs are the
[README](../../README.md) and the other pages under `docs/`.

| File | What |
|---|---|
| [`SPECS.md`](SPECS.md) | the reference machine every published number was measured on |
| [`RESEARCH.md`](RESEARCH.md) | the recipe for another card and the sources, applied or read |
| [`LIFTS.md`](LIFTS.md) | the base snapshot's hashes and what came from where |
| [`ADA_PORT_NOTES.md`](ADA_PORT_NOTES.md) | what each Blackwell kernel became on Ada |
| [`HC_READ_ADA_PLAN.md`](HC_READ_ADA_PLAN.md) | the HC read kernel plan for Ada |
| [`ADA_MID_CHAIN_PLAN.md`](ADA_MID_CHAIN_PLAN.md) | the mid-chain kernel plan for Ada |
| [`VRAM_BUDGET_AUDIT.md`](VRAM_BUDGET_AUDIT.md) | the 2026-12-18 VRAM and pinned-RAM budget audit (port row E7, issue #79 context) |
| [`CPU_KERNELS_M6_AUDIT.md`](CPU_KERNELS_M6_AUDIT.md) | the 2026-12-18 CPU kernels and tokenizer audit (port row M6: Q5_0 offset, AVX2 IQ tiles, tokenizer speed) |
| [`research/qwen4-a3b-plans-2026-12/`](research/qwen4-a3b-plans-2026-12/README.md) | the 2026-12-09 A3B roadmap: pilots with go/no-go thresholds, rejected ideas, corrected facts |
| [`design/response-chaining.md`](design/response-chaining.md) | the 2026-12-29 proposal and decision note for optional Responses chaining (`store`, `previous_response_id`, GET/DELETE by id): Halocline today, Hyperflare's bounds, maintainer questions, design if approved |
