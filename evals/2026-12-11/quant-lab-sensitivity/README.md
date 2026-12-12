# One group at a time: a sensitivity sweep and a same-size allocator for Qwen4-35B-A3B

quant-lab · 2026-12-11 · draft for review

## Abstract

We measured how Qwen4-35B-A3B responds when one projection group at a time drops precision. The
run covers five held-out domains, eleven groups and four candidate types: 44 GPU evaluations
against a Q8_0 reference. The matrix separates the groups that lose the most at low precision from
the groups where a larger type pays. An allocator at a same-size budget made one change,
`attn_qkv_split` from Q8_0 to Q5_K, and that change rests on the p99 tail, not on a mean-KLD gain.
We release the rows, the recipe, the logs and the scripts. The numbers measure fidelity to the
reference, not task skill.

## 1. The question

A 35B-A3B model fits a 24 GB card only after quantization. The recipe decides which projection
groups keep precision and which give it up. We asked three questions:

1. Which groups lose the most fidelity at low precision?
2. Where do extra bits pay for themselves?
3. Can an allocator improve the Q4_K_M recipe without spending more bytes?

The run measures KLD against a reference model on held-out text. It does not measure task ability.

## 2. Method

### 2.1 Base and proxy

The base is `unsloth/Qwen4-35B-A3B-GGUF` BF16 at revision `85a51187`. We quantized it to a Q8_0
proxy (8.6245 BPW, 56.6 GiB, three shards) and used that proxy as the reference for every domain
base. The proxy keeps the model's floor types: `hc_*`, `attn_*`, the PLE table and the output at
Q8_0.

### 2.2 Corpus and held-out split

The corpus builder draws a profile-B mix: security 0.35, code 0.30, agentic 0.20, systems 0.10,
general 0.05. It holds out 6% of the source documents before it draws the calibration text, so the
evaluation text never shares a document with the calibration text. Each domain keeps 64 chunks of
512 tokens, 255 scored positions per chunk.

### 2.3 Domain bases and their checks

For each domain, the Q8_0 proxy scored its own held-out text at `-b 2048 -ub 2048`. The base
write and two checks:

- **S1:** the proxy against its own base at the writer's shape, 16 chunks. Mean KLD reads
  0.000000 at six decimals on all five domains.
- **S2:** the same proxy with only the arithmetic changed (`-b 1024 -ub 1024`), 20 chunks. The
  S2 mean is the domain's floor.

| domain | S2 mean | S2 SE | S2 same top-1 |
|---|---:|---:|---:|
| security | 0.030341 | 0.001887 | 92.941% |
| code | 0.012272 | 0.000689 | 96.098% |
| agentic | 0.040204 | 0.005285 | 96.451% |
| systems | 0.020395 | 0.000982 | 96.000% |
| general | 0.031421 | 0.003065 | 93.176% |

### 2.4 The sweep

The sweep replaces one projection group at a time with Q3_K, IQ4_XS, Q5_K or Q6_K. The rest of
the pack stays at the Q4_K_M base types. Eleven groups times four candidates is 44 runs; the base
row is a 45th evaluation. Each run quantizes the whole model with the group pinned, then evaluates
24 chunks across four domains (security, code, agentic, systems) at 512 tokens, `-b 2048 -ub 2048`.
One run takes about 30 minutes: 25 minutes of quantize on the CPU, about 5 minutes of GPU eval. The
sweep and the allocator ran in a two-day window, 2026-12-10 to 2026-12-11.

### 2.5 Floors and the allocator

A per-domain floor gates the mean delta before the allocator sees it: twice the largest step-5
standard error for that domain, with a 0.0005 minimum. The floors are 0.00318 (security), 0.001868
(code), 0.004662 (agentic) and 0.00222 (systems). The p99 tail enters after the gate at weight 0.05.
A delta below its floor counts as zero; one domain above its floor keeps the option alive. The
allocator is an exact multiple-choice knapsack over the group options. This run set the budget to
the same size (`--delta-mb 0`).

The floor is a noise gate, not a significance test. Twice the standard error of one mean is about
1.4 sigma for an unpaired difference of two means. A group that clears its floor is above the
noise, not proven better.

## 3. Results

![Sensitivity matrix](figures/fig1-sensitivity.svg)

The raw weighted ΔKLD (left panel) and the gated cost the allocator uses (right panel), for the 11
groups and 4 candidates. Negative is closer to the reference.

The matrix separates the groups:

- `attn_output`, `attn_qkv_gate` and `ssm_out` lose the most at Q3_K (+0.036 to +0.040 weighted).
  The base keeps Q8_0 in those groups, and the matrix shows the largest losses there.
- `ffn_gate_up_exps` gains the most from extra bits. Its base is Q4_K; Q5_K reads -0.0113 and Q6_K
  -0.0145. The sweep's largest gain is there; a positive-budget allocator run would test it.
- `ffn_down_exps` at Q6_K reads -0.0035. The base already mixes Q4_K and Q6_K in that group.
- The two PLE groups stay small: `ple_key` is lowest at Q5_K (+0.0016) and `ple_value` at Q6_K
  (+0.0042). The differences are small.

The allocator changed one group at the same size:

![The one change](figures/fig2-floors.svg)

- `attn_qkv_split` Q8_0 to Q5_K, 66.8 MB smaller.
- Predicted weighted dKLD -0.00046. Per domain: security -0.001050, code +0.000998, agentic
  +0.003843, systems +0.002619.
- Only systems clears its floor (1.18x). The mean KLD rises on code, agentic and systems; the
  negative cost comes from the p99 tail improving on code and agentic.

![Allocator result](figures/fig3-allocator.svg)

We flag the pick. It rests on one domain just above its floor and on the tail term. The swap stays
inside the noise; it is not a quality gain. The matrix carries the measurement; the single
knapsack result carries one same-size pick. The sweep's largest gain is on `ffn_gate_up_exps`; a
positive-budget run would test it.

### 3.1 The uncalibrated pairs

The mix-B imatrix has zero counts for five (layer, expert) pairs: layer 9 expert 131, layer 9 expert
215, layer 10 expert 8, layer 11 expert 193 and layer 13 expert 177. They fall in
`ffn_gate_up_exps` and `ffn_down_exps`. The quantizer fills them with flat weights. A borderline
result in those groups or layers stays a quantization artifact, not an allocator preference.

## 4. What limits the numbers

- **Fidelity, not capability.** KLD measures the distance from the reference's next-token
  distribution. A model can keep KLD and lose a task, or the reverse. The run says nothing about
  tool use, loops, or code correctness.
- **One group at a time.** The matrix assumes the deltas add up when several groups change. The run
  does not test interactions.
- **A small evaluation.** 24 chunks per domain, 512 tokens each, four domains. The final pack needs
  its own full evaluation.
- **A quantized reference.** The proxy is Q8_0, not BF16. The domain floors belong to Q8_0 on that
  text; they are not distances from BF16.
- **A noise gate.** The floors come from the step-5 standard errors. The allocator's pick is at
  1.18x its floor on one domain, and the tail term drives its sign.
- **A fixed base.** The base pack's pinned types (PLE, attention, output) stayed fixed. The sweep
  varies only the eleven groups.
- **No comparison yet.** The 3.0 to 4.5 bpw ladder against Unsloth v3.1 and EXL3 is phase 2b, not in
  this report.

## 5. Data and reproduction

The release in `data/` contains:

- `sens-q4km-mixB.jsonl`: the 44 rows, one per group and candidate, with per-domain KLD statistics,
  the byte delta and the exact evaluation arguments.
- `sens-q4km-mixB-base.json`: the base row.
- `recipe-qwen4-35b-base.yaml`: the profile, candidates, floors and evaluation shape.
- The S1, S2 and S3 logs, the summaries and the domain-base hashes.
- The allocator report and the scripts that produced the runs and this report.

We do not release the raw held-out text, the weights, the five 7.6 GB domain bases or the imatrix.
The corpus mixes third-party licences; the weights are Apache-2.0 from Qwen and the recipe
reproduces the rest. The data is CC-BY-4.0; the scripts are MIT.

The figures come from `make_figures.py`; the report's numbers come from the JSONL. Nothing is
retyped.

## 6. Open work

- Run the allocator at a positive budget and test the `ffn_gate_up_exps` gain.
- Score the 3.0 to 4.5 ladder against Unsloth v3.1 and EXL3, on wikitext against BF16 and on the
  profile-B domains against Q8_0.
- Fill or bound the five uncalibrated pairs.
- Test whether the deltas add when two or three groups change together.

## Appendix: the raw weighted matrix

Weighted mean ΔKLD against the base row, profile-B weights, four domains. Negative is closer.

| group | Q3_K | IQ4_XS | Q5_K | Q6_K |
|---|---:|---:|---:|---:|
| attn_output | +0.0368 | +0.0191 | +0.0028 | +0.0012 |
| attn_qkv_gate | +0.0400 | +0.0180 | +0.0052 | +0.0030 |
| attn_qkv_split | +0.0087 | +0.0032 | +0.0010 | +0.0025 |
| attn_v | +0.0092 | +0.0032 | +0.0033 | +0.0023 |
| ffn_down_exps | +0.0352 | +0.0098 | +0.0018 | -0.0035 |
| ffn_down_shexp | +0.0111 | +0.0064 | +0.0028 | +0.0012 |
| ffn_gate_up_exps | +0.0436 | +0.0030 | -0.0113 | -0.0145 |
| ffn_gate_up_shexp | +0.0087 | +0.0046 | +0.0009 | +0.0009 |
| ple_key | +0.0050 | +0.0028 | +0.0016 | +0.0054 |
| ple_value | +0.0174 | +0.0079 | +0.0069 | +0.0042 |
| ssm_out | +0.0357 | +0.0153 | +0.0041 | +0.0047 |
