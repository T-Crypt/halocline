# Prefill budget: control versus cache-bias (pending the GPU window)

Protocol for branches/halo-mistral/PREFILL-BUDGET.md. Not run yet: the GPU is occupied by the serving engine.

Card: NVIDIA RTX 6000 Ada. Power limit before each measured arm: `nvidia-smi -q -d POWER | grep -E 'Power Limit|Draw'`
and `nvidia-smi -pl <W>` to restore the standing limit; record the limit value in every result row.

## Arms and order

ABBA order per pair (control C: no bias flag; bias B: `--prefill-cache-bias`): C B B C, one fresh session per
pair, three pairs per configuration. Same context and same prompt in both arms of a pair.

Configurations: short prompt (one prefill chunk) and long prompt (many chunks), at context 8192; and the same
pair with `--spec 4` to include the draft layer in the cache-size accounting.

## Measured per row

1. The `prefill block: %d rows (auto|auto-cache-bias)` startup line gives the chosen block per arm.
2. Predicted versus actual slots per layer: the prediction from the startup free-memory sample and the choice
   rule, against the `expert cache: %d slots per layer` line. Both sides of each step (the row choice and the
   cache build) are recorded; a prediction that misses the actual line invalidates the pair.
3. Greedy identity across chunk boundaries: the same prompt, greedy, control against `--prefill-rows` forced
   one ladder step smaller. Token streams must be identical; a divergence stops the evaluation.
4. Time to first token (short and long prompts separately) and steady-state generation tokens/s.
5. Expert-cache hit ratio per arm from the cache counters.

## Results

| Arm | spec | rows (log) | slots pred/actual | power limit (W) | greedy equal | TTFT (s) C/B | tok/s C/B | hits C/B |
|---|---|---|---|---|---|---|---|---|
| pending | | | | | | | | |

Decision criteria per the design doc: a bias default requires the slot gain on both prompts, unchanged time to
first token within run noise, and no greedy divergence. Extra chunks that slow long prompts reject the default.
