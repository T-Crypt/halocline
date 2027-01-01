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
| [`research/halo-mistral-2026-12/`](research/halo-mistral-2026-12/README.md) | Mistral 5 Nano research notes (23 files): model plan, FP8 cache, MXFP8 math, GDP, MTP, parked cells and prefill |
| [`research/qwen4-family-2026-12/`](research/qwen4-family-2026-12/README.md), [`research/qwen4-27b-sparse-2026-12/`](research/qwen4-27b-sparse-2026-12/README.md) | Qwen4 family and Qwen4-27B sparse research plans |
| [`research/FINDINGS.md`](research/FINDINGS.md) | the research findings index (KLD method, floors, open questions) |
| [`design/parallel-drafters.md`](design/parallel-drafters.md) | 2026-12-29 proposal (planned) for trained parallel drafters (DFlash2, Tether) on the sparse Qwen4 path, with the 27B dense pack question |
| [`design/shared-prefix-state.md`](design/shared-prefix-state.md) | the 2026-12-29 proposal for sharing parked prefix images across sessions and KV across parallel slots (planned, not built) |
| [`design/speculative-grammar-masks.md`](design/speculative-grammar-masks.md) | the 2026-12-29 proposal to precompute grammar masks along the speculative draft path (planned, not built) |
| [`design/conversation-state-compression.md`](design/conversation-state-compression.md) | the 2026-12-29 proposal for lossless compression of parked conversation state (planned, not built) |
| [`design/serve-latency-evals.md`](design/serve-latency-evals.md) | measurement plan (planned, 2026-12-29) for conversation-cache isolation, restore break-even and first-token fairness on the reference card |
| [`design/prompt-scoring-logprobs.md`](design/prompt-scoring-logprobs.md) | the 2026-12-29 proposal for explicit token-ID logprobs and prompt scoring (planned, not built) |
| [`design/response-chaining.md`](design/response-chaining.md) | the 2026-12-29 proposal and decision note for optional Responses chaining (`store`, `previous_response_id`, GET/DELETE by id): Halocline today, Hyperflare's bounds, maintainer questions, design if approved |
