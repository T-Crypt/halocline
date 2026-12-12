# Allocator report: Q4_K_M base, same-size budget (`--delta-mb 0`)

Built by `scripts/alloc_report.py` from the 44-row sensitivity sweep. The allocator
changed one group: `attn_qkv_split` from Q8_0 to Q5_K, freeing 66.8 MB, with a
predicted weighted dKLD of -0.00046 (negative means lower). That number is inside the
per-domain floors; it is a tail-driven size swap, not a quality win.

## Picks and deltas

| group | base | chosen | security | code | agentic | systems | clearing | flag |
|---|---|---|---:|---:|---:|---:|---|---|
| `attn_output` | Q8_0 | base | - | - | - | - | - | no change |
| `attn_qkv_gate` | Q8_0 | base | - | - | - | - | - | no change |
| `attn_qkv_split` | Q8_0 | Q5_K | -0.001050 | +0.000998 | +0.003843 | +0.002619 ! | systems | one domain just over its floor |
| `attn_v` | Q8_0 | base | - | - | - | - | - | no change |
| `ffn_down_exps` | Q4_K + Q6_K | base | - | - | - | - | - | no change |
| `ffn_down_shexp` | Q4_K + Q6_K | base | - | - | - | - | - | no change |
| `ffn_gate_up_exps` | Q4_K | base | - | - | - | - | - | no change |
| `ffn_gate_up_shexp` | Q4_K | base | - | - | - | - | - | no change |
| `ple_key` | Q8_0 | base | - | - | - | - | - | no change |
| `ple_value` | Q8_0 | base | - | - | - | - | - | no change |
| `ssm_out` | Q8_0 | base | - | - | - | - | - | no change |

`!` marks a delta at or above that domain's floor: security 0.003180, code 0.001868, agentic 0.004662, systems 0.002220.

Floors are `2x` the largest step-5 SE per domain, a noise gate, not a significance test.

## The one change, per domain

- security: mean delta -0.001050, floor 0.003180, tail +0.000353, gated mean +0.000000
- code: mean delta +0.000998, floor 0.001868, tail -0.001071, gated mean +0.000000
- agentic: mean delta +0.003843, floor 0.004662, tail -0.003081, gated mean +0.000000
- systems: mean delta +0.002619, floor 0.002220, tail +0.001118, gated mean +0.002619

Weighted cost: -0.000464 (profile B weights, four domains).
The mean delta clears the floor only on systems (+0.002619 against 0.002220, 1.18x).
The pick is negative because the p99 tail improves on code and agentic, not because
the mean KLD improves. Treat it as a size swap inside the noise.

## Uncalibrated expert pairs

The mix-B imatrix has zero counts for these (layer, expert) pairs, so llama-quantize
`fb8774a79` fills them with flat weights (15 zero rows of 30,720):

- `ffn_gate_up_exps`: layer 9 expert 131, layer 9 expert 215, layer 10 expert 8, layer 11 expert 193, layer 13 expert 177
- `ffn_down_exps`: layer 9 expert 131, layer 9 expert 215, layer 10 expert 8, layer 11 expert 193, layer 13 expert 177

Any borderline pick in these groups or layers stays a quantization artifact, not an
allocator preference.
