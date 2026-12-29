# Release gate for 0.5.5

Date: 2026-12-29. Machine: aphotic, RTX 4090 at 350 W, driver 615.78.08, CUDA 13.5, Release, sm_89. Build under test:
`cdbbfdc9`, which is `main` at `b9c031e0` plus the version number and the notes. Reference: release v0.5.4. The portable
build, the one the archive holds, ran the output, quality and speed steps. A test build of the same commit ran the GPU
suite. `env.txt` has the binary hashes and `steps.txt` the step times.

| Step | Result |
|---|---|
| GPU suite | 131 of 133 pass. Two were skipped: `window_gemm_two_gpu` needs two cards, and `generate_prompt_test` needs a pack that is not on this machine |
| CPU suite | 116 of 118 pass in the build tree. `model_layering` needs a git checkout and passes there. `conversation_store_test` needs 4 GiB free in its temporary folder and passes with it |
| Greedy output against v0.5.4, expert slots pinned | identical on Flash-Next and A3B UD-Q6_K_XL with drafting on, and on A3B Blackweave with drafting off |
| Greedy output against v0.5.4, Blackweave, slots not pinned | differs on one of three prompts, at token 113. v0.5.4 placed 8,227 experts in VRAM and 0.5.5 placed 8,230. With 4,000 and with 3,500 on both sides the output is identical (#214) |
| Greedy output against v0.5.4, dense 27B, `--spec 0 --prompt-cache 0` | identical. With the prompt cache on it differs at token 174 of one prompt, because #248 moved the turn checkpoint |
| Long prompts on Flash-Next, 6,000 expert slots, twice | identical |
| The build against itself, 27B, drafting on, default draft costs, 1,200 tokens per prompt | identical |
| Drafts on against off, and a restored read against a fresh one, expert placement pinned | identical on Flash-Next and A3B UD-Q6_K_XL |
| Flash-Next KLD, ABBA, 100 chunks | 0.08098 with 90.62% top-1, against 0.08149 with 90.45%. Paired difference -0.00051, 95% interval -0.00127 to +0.00026 (`kld-paired-*.md`) |
| Speed, ABBA, `tools/abba_gate.py`, `--draft-costs fixed` on both sides | Prompt reading within 0.4%. Decode from -0.2% to +1.4%, except 27B chat at +7.1% (`speed-summary.md`). The cause of that row was not isolated |

The cost of the new `--draft-costs` default is a separate record: [draft-costs-default](../draft-costs-default/).
