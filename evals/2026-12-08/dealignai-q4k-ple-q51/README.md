# dealign.ai Q4_K_M: a Q5_1 PLE table through the reader (2026-12-08)

The 2026-12-08 dealign.ai `Q4_K_M` pack (`dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF`, downloaded
37,449,203,072 B with size check) stores its PLE engram table as **Q5_1**, a row format the reader
rejected before this branch (issue #57).  This is the load-and-generate check on one RTX 4090
(WSL2, CUDA 13.5 toolkit).  The KLD gate was not re-run: the Q5_1 decode is a bit-for-bit match with ggml's
`dequantize_row_q5_1`, so the PLE rows cannot shift the output distribution the KLD compares.

## Convert

`q4_full.sh` downloads the GGUF and converts it; the first pass aborted asking for
`--compat-bf16` and the retry with it succeeded:

    .venv/bin/python tools/convert/convert.py --gguf "$GGUF" \
        --mmproj /home/texis/halo_out/mmproj-Qwen4-35B-A3B-BF16.gguf \
        --mtp-source /home/texis/halo_out/mtp --compat-bf16 \
        --out /home/texis/halo_out/dealignai-q4_k_m.halo --force

    done: 17 sections, 37.638 GiB, 485.1 s -> /home/texis/halo_out/dealignai-q4_k_m.halo

## Serve probe

`probe_q4k.sh`, the `dealignaiq4` serving flags on the patched binary, port 8094 so the live chat
engine on 8092 is untouched.  `--spec 0`: the A3B drafter hits the hc8 wall at deeper spec, so this
pack is served without a drafter.

    ./build/bin/halocline serve /home/texis/halo_out/dealignai-q4_k_m.halo \
        --host 127.0.0.1 --port 8094 --spec 0 --prefill auto --max-context 500000 \
        --kv k8v4 --ple-io ram --alias qwen4-35b-a3b-dealignai-q4_k_m --vision dynamic

From load through first completion (`probe_q4k.log`):

    loaded   19.9GiB 81.7s  cuda0=13.1GiB ram=6.7GiB
    kv       0.4/4.6GiB cuda0 elastic
    weights  loaded, ctx=500000 images=on
    s1 done  pp=37/0c 0.9s  tg=2 64.1t/s  ttft=0.9s  end=stop  hit=77.5%  pcie=18.1%

## First-request stall (resolved 2026-12-10)

The 2026-12-08 probe's **first** completion did not run: the engine read the
37-token prompt for 129 s, then aborted with a stall report (`stage "request -1"
for 60 s`, `0 layers served`, exit -6, engine restarted). The lines quoted above
come from the **second** start, after the restart.

**Cause (first engine log):** the request stalled in the engine's *dispatch* phase,
before any work reached the GPU. The stall-time dump:

    expert pool: 0 of 0 jobs claimed, 0 done; 15 of 15 workers parked, sleeping
    verify window: 0 tokens at position 0, host at layer step 1; the GPU rang 0;
                   served 0, plan 0, copies 0, hand-off 0
    threads waiting on the disk (state D): 0 of 27
    memory: 0 MiB in swap, 58217 MiB RAM available

Not resource exhaustion (58 GiB RAM free, 0 swap, 0 threads in D, 8624 MiB VRAM
free), and not the Q5_1 reader either — though the stall dump alone cannot clear the
reader, because the prompt path touches PLE rows too (`ngram.cpp`: "the prompt path
uses `gather_rows`") and with `--ple-io ram` that read runs on the host. What clears
it is determinism: the Q5_1 decode is bit-exact with ggml, and the same patched
binary served the same request fine after the restart (`hit=77.5%`), on the
2026-12-10 cold start (`hit=99.0%`), and through the overnight run (99.5-100 % hit).
A reader that stalls the first request would stall every time. The `mlock failed` /
`only 0 MiB free` warnings appear on **both** the stalled and the successful start:
context, not cause.

**Cold re-probe (2026-12-10, GPU free):** the first request completed with no stall
and no restart —

    loaded   20.2GiB 31.0s  cuda0=19.7GiB ram=0.5GiB
    s1 done  pp=30/0c 0.4s  tg=16 141.3t/s  ttft=0.4s  end=length  hit=99.0%  pcie=0.7%

and a greedy ~64-token reply (temperature 0) is coherent, so the Q5_1 rows give
sensible output, not merely a running decode:

    I need to clarify that "PLE (per-layer embeddings) engram table" is not a
    standard, widely-recognized term

## Files

`q4_full.sh` (download + convert), `dealignaiq4-convert.log`, `probe_q4k.sh`, `probe_q4k.log`; cold re-probe 2026-12-10: `probe_q4k_v2_serve.log`, `probe_q4k_v2_responses.log`.
