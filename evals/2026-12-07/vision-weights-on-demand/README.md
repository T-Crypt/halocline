# The image encoder's pinned copy, staged per request (`--vision-weights`), 2026-12-07

Qwen3.8-Flash-Next UD-IQ3_XXS (`QFN-UD-IQ3_XXS-draft64.halo`) with its Qwen3-VL projector, RTX 4090 at 450 W, 64 GiB
host. Both arms ran on one build (`45bd309`, this branch's second commit), one restart per arm, minutes apart, and the
flag is the only difference in the arguments:

```
bin/halocline --serve --model models/QFN-UD-IQ3_XXS-draft64.halo --resident-experts --vision-weights <mode> \
  --kv int8 --max-context 262144 --kv-resident 4096 --vision --gpu 0 --grammar on
```

`resident` is what `--vision` did before this change: `init` makes the projector's page-locked copy once and keeps it.
`on-demand` has each `ENC` request open the model's `vision/mmproj` range, stage its own pinned copy, upload, and end
it once `attach` has returned. The projector is 869 MiB on this pack, which the engine's `image encoder ready:` line
reports.

## The process

`/proc/<pid>/status` and `/proc/meminfo` at idle, before any image. VmHWM is the engine's peak across the two encodes
that follow.

| | `resident` | `on-demand` | MiB |
|---|---|---|---|
| VmRSS at idle | 50,414,264 kB | 49,502,224 kB | -890.7 |
| RssAnon at idle | 44,374,096 kB | 44,348,532 kB | -25.0 |
| VmHWM across the encodes | 50,420,688 kB | 51,279,828 kB | +839.0 |
| MemAvailable at idle | 9,520,836 kB | 10,433,548 kB | +891.3 |

`resident` never rose above its own resting RSS by more than 6.3 MiB, because an image allocates nothing new.
`on-demand` peaked 1.7 GiB above its resting RSS during the encode: the pinned copy plus the `mmproj` range touched
through the page cache, both gone when the request ends. `on-demand-20-images.txt` is the check that the peak is not
held: 20 images in one phase on the same process left VmRSS 92 kB lower and RssAnon 20 kB higher than the snapshot
before them.

## One image

One 448x448 PNG per request (the engine's line: 1 image up to 196 tokens; 253 tokens in the request per
`usage.prompt_tokens`), `max_tokens=1`, `temperature 0`, timing measured client-side against
`/v1/chat/completions`. Fresh images per phase: an image that has already been encoded is answered from the
encoded-image disk cache and never reaches the encoder.

| phase | image 1 | image 2 |
|---|---|---|
| `resident` | 650 ms | 528 ms |
| `on-demand` | 1,028 ms | 933 ms |
| `on-demand`, later phase, same process (`on-demand.txt`) | 1,030 ms | 962 ms |

The engine's own line for the two restarted phases. `stage` and `unpin` are the two new fields; the rest kept their
meaning.

```
resident:  decode 2 ms, stage 0 ms,   lend 0 ms, weights 65 ms, unpin 0 ms,  encode 17 ms, refill 75 ms
resident:  decode 1 ms, stage 0 ms,   lend 0 ms, weights 34 ms, unpin 0 ms,  encode 7 ms,  refill 37 ms
on-demand: decode 8 ms, stage 393 ms, lend 0 ms, weights 34 ms, unpin 68 ms, encode 8 ms,  refill 38 ms
on-demand: decode 1 ms, stage 328 ms, lend 0 ms, weights 34 ms, unpin 64 ms, encode 8 ms,  refill 37 ms
```

`stage` and `unpin` are the whole of the extra cost: together they are 392 to 483 ms over the images measured here,
against the 378 and 405 ms the two arms' client timings differ by. On a phase's second image every other field of the
line reads the same either way (`weights 34`, `encode 7` to `8`, `refill 37`). The two new fields are a read of the
`mmproj` range out of the model file into a fresh pinned allocation, and the end of that allocation: file-backed pages
and a `cudaHostAlloc`, not a kernel. The range is warm after the first image of a phase, so the first costs 393 to
416 ms and the rest cost 327 to 338 ms; `unpin` is 64 to 68 ms throughout.

## Reproducing

`python3 measure.py <seed-base> [count]` prints the two `/proc` snapshots, the client timing of each image, and the
engine's encoder lines for the phase, read from `GET /api/logs`. Run it once per arm; the arm is whatever the live
engine was started with. The two raw files are its output on the live `on-demand` process.
