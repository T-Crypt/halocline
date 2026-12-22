# GPUs

Halocline runs on one NVIDIA Ada card, compute capability 8.9 (sm_89). The build compiles device code for 8.9
alone, and the start refuses a chosen card of any other architecture ([platforms](../platforms.md)). No second card is
used in any mode: there is no expert tier on another card, no layer split, no prompt split and no tensor parallel.

History: the multi-card paths came with the Basalt v0.4.1 code Halocline was forked from (`d3b75742`) and were removed
in `575a92c0`. `33cfca03` made sm_89 the only target.

One setting picks the card: `gpu`. It means the same in the server (`--gpu`, or `"gpu"` in a model entry), in
`halocline` itself, in `halocline-bench` and in `halocline-probe`.

| Value | Card used |
| --- | --- |
| not set | GPU 0; one warning at start names the other visible sm_89 cards |
| `"0"`, `"1"`, ... | exactly that card |
| `"auto"` | the sm_89 card with the most memory bandwidth, then the most VRAM, then the lowest number; a card that is not sm_89 is skipped with one line naming it, and every other sm_89 card is named as not used (2026-11-18: before that fix `auto` returned all of them and the one-card check refused it) |

Cards are numbered as `nvidia-smi` numbers them. When `CUDA_VISIBLE_DEVICES` is set, the numbers count within its list
(`CUDA_VISIBLE_DEVICES=1,0` makes `gpu 0` the card `nvidia-smi` calls 1), and its entries are read as `nvidia-smi`
numbers or UUID prefixes. A number past the visible cards, a card listed twice or a card that is not sm_89 stops the
start with an error.

A list of two or more cards is refused: `Halocline runs on exactly one GPU; N were chosen`. The server asks the
engine for the choice before anything loads, prints its notes and warning, and gives the engine only that card,
renumbered from 0. To run on a second Ada card, start a second server with `--gpu 1`.

## What the card holds

The one card holds the weights, the KV cache and the drafter. On Flash-Next it also holds the expert cache: the
experts that do not fit there stay in page-locked RAM and stream over PCIe. On Qwen3.8-27B every layer is on the
card and only the token embedding waits in page-locked RAM.

## Checking the choice

`--gpu-plan` prints the choice as one JSON line and exits, without loading a model: `devices` (the
`CUDA_VISIBLE_DEVICES` spelling), `cards` (visible index, token, nvidia-smi number and name), `notes`, `warning` and
`error`. A model file's flags decide which cards a model may use, so name the model:

```sh
halocline --model PACK.halo --gpu auto --gpu-plan
```

The server prints the same notes and warning at start. `--vision <GPU number>` runs the image encoder on that card;
with one card that is card 0 ([image input](../running.md#vision---vision)).

### The memory section (2026-12-18)

With `--model PACK`, `--gpu-plan` also prints a `"memory"` object: a dry run of the start from the pack's meta and
index sections alone. It reads no weight bytes and opens no card for weights; only the chosen card's free VRAM is
queried (`cudaMemGetInfo`). The numbers are the model's own planner functions: on a dense pack the weights by section
(layers, head, drafter), the token embedding in host RAM, `dense::session_bytes` at `--max-context`, the scratch of
`dense::shared_bytes` and its 512 MiB capture term, and the fit against free VRAM with the reserve (`--vram-reserve-mib`
plus 512 MiB). On a sparse pack: the dense, head, drafter and hc8 sections (`WeightTable::pool_bytes`,
`NativeHead::plan_bytes`, `MtpDrafter::plan_bytes`, `Verifier::hc8_plan_bytes`), `session_bytes` (KV cache and recurrent
state at the asked context), the expert cache slots the free VRAM leaves after those with the layout's largest blob,
the hit-path scratch, the 96 MiB verify-window margin and the reserve. When no model is given, or the pack has no
plan, the old fields are printed unchanged and `"memory"` is absent or says why (`ok:false`, `reason`).
Notes: the dense section plans one session; the sparse section's `session_bytes` is the whole session state, not only
the KV bytes; the fit check is a plan, not a promise (the start rechecks free memory after loading weights).
