# Release gate for 0.5.4

Date: 2026-12-22. Machine: aphotic, RTX 4090 at 350 W, driver 615.78.08, CUDA 13.5, Release, sm_89. Build under test:
`0c868959`, which is `main` at `ceb46988` plus the version number. Reference: release v0.5.3. The portable build, the one
the archive holds, ran the output, quality and speed steps. A test build of the same commit ran the GPU suite. `env.txt`
has the binary hashes and `steps.txt` the step times.

| Step | Result |
|---|---|
| GPU suite | 130 of 132 pass. Two did not run: `window_gemm_two_gpu` needs two cards, and `generate_prompt_test` needs a pack that is not on this machine |
| Greedy output against v0.5.3, `--spec 0` | identical on Flash-Next, A3B UD-Q6_K_XL, A3B Blackweave and the dense 27B |
| The build against itself, drafting on | identical on the same four packs. The 27B can still differ between runs (#204) |
| The build against itself, 27B, `--draft-costs fixed`, 1,200 tokens per prompt | identical |
| Drafts on against off, and a restored read against a fresh one, expert placement pinned | identical on Flash-Next and A3B UD-Q6_K_XL |
| Flash-Next KLD, ABBA, 100 chunks | 0.08149 with 90.45% top-1 on all four runs; paired difference 0 (`kld-paired-*.md`) |
| Speed, ABBA, `tools/abba_gate.py` | Prompt reading within 0.3% on Flash-Next, the A3B and the 27B. Decode averages within 2.2% in the last run of each pack. Flash-Next and the A3B ran twice: each first run had one slow sample, 122.0 tok/s on Flash-Next prose and 174.0 on A3B conv. The Flash-Next repeat is still RETRY on prose (-1.1%), because its samples spread from 142 to 149 (`speed-summary.md`) |

ctest reports `generate_prompt_test` as "Not Run": the build machine's Python path does not exist on aphotic. Started by
hand there, it exits 77 (skipped, no pack). It was also skipped for 0.5.3.
