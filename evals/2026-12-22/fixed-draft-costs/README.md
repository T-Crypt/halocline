# Repeated greedy runs with drafting: `--draft-costs` measured and fixed (2026-12-22)

Question (#204): does the same build give the same greedy tokens twice with drafting on?

Method: one binary against itself, `tools/greedy_identity.py BIN BIN --model PACK --tokens 1200 -- --spec 7`, with and
without `--draft-costs fixed`. The bench prompts conv, struct and prose, up to 1,200 tokens each. Qwen3.8-27B UD-Q4_K_XL,
RTX 4090 at 350 W. The build is `fix/deterministic-windows`, sha256 `e5632941677608aa...`. The two settings alternated,
four pairs each. An engine starts fresh for each side.

| Pair | `fixed` | `measured` (the default) |
|---|---|---|
| 1 | identical, 3,487 tokens | differs at conv token 174 |
| 2 | identical, 3,487 tokens | differs at conv token 174 |
| 3 | identical, 3,487 tokens | differs at prose token 794 |
| 4 | identical, 3,487 tokens | differs at prose token 794 |

The 300 tokens of the usual identity check are too few to show the second case. Not measured: the speed cost of `fixed`,
the sparse path, and more than one request at a time.
