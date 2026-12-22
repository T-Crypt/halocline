# Release gate for 0.5.3

Date: 2026-12-20. Machine: aphotic, RTX 4090 at 350 W, CUDA 13.5, Release, sm_89. Build under test: main `5228156`,
the code of release 0.5.3. Reference: release v0.5.2. `env.txt` has the driver and the binary hashes, and `steps.txt`
has the step times.

| Step | Result |
|---|---|
| GPU suite | 132 of 132 pass |
| Greedy identity, `--spec 0`, against the gated candidate (main + #170 + #221 tree, `rc053b`) | identical on Flash-Next, A3B UD-Q6_K_XL, A3B Blackweave, dense 27B (`identity-rc-main.txt`) |
| Greedy identity, `--spec 0`, against v0.5.2 | identical on the three packs other than Flash-Next; Flash-Next differs at conv token 108, the Q5_0 change of #184 (`identity-v052-main.txt`) |
| Greedy identity, speculation on, the build against itself | identical except the dense 27B at token 174, the same flip v0.5.2 shows against itself (#204) (`identity-self-spec.txt`) |
| Flash-Next KLD, ABBA against v0.5.2, 100 chunks | 0.08149 / 90.45% top-1 on both runs; v0.5.2 0.08183 / 90.53%; paired dKLD -0.00034, 95% CI [-0.00132, +0.00064] (`kld-paired-*.md`) |
| Flash-Next speed, ABBA against v0.5.2 | prefill 5,935 and 5,941 against 5,956 and 5,945 tok/s; decode tok/s ratios 0.99 to 1.02 (`speed-summary.md`) |

The `decode_ms` ratio of 1.21 in the first speed row comes from a longer output, not slower decode: Flash-Next's
greedy text changes with #184, and its tok/s ratio is 1.004.

The candidate tree `rc053b` is main + #170 + #221 at the time; its `--spec 0` greedy output matches this build on all
four packs. #170 is not in 0.5.3: its sampling-law gate failed on that candidate (positions 2 to 7 of 8).
