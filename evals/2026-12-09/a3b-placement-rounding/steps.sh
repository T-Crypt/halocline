#!/bin/bash
# R1: does expert placement alone move the A3B's logits and its KLD to BF16? The same build, pack and KV; only the
# number of experts the GPU computes changes (a fixed --expert-cache N, --adapt-swaps 0 from ppl_gate.py). Experts out
# of VRAM are computed by the CPU pool (AVX2), the rest by the GPU kernels, which round differently.
# Arms: N = 4600, 3600, 2600, 1600, 600, then 4600 again (the repeat shows the run-to-run noise, expected zero).
# --prefill-cpu-share 0 in every arm: the prompt half's streamed experts all run on the GPU, so the only CPU expert
# work is in the scored verify windows, and each arm's CPU share is 1 - hits/lookups summed over its requests' engine
# lines (`decode expert cache hit rate`). KLD is then read against that share, not the cache size.
# (Two first attempts failed before READY: the build-tree binary finds no data/profiles, so the expert tier was not
# profile-filled; runs/a3b-placement-attempt1 and -attempt2. The engine is now the installed binary.)
# Two bases per arm: the 512-token BF16 base (40 chunks) and the BF16 depth base at 65,536 (2 chunks).
# Run inside a Berth lease.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
G=/home/tcrypt/wt/halocline-gates
ENG=/home/tcrypt/halocline/releases/gates-3ee64fa0/bin/halocline   # installed: a build-tree binary finds no data/profiles
PACK=/data/models/halocline/packs/Qwen4-35B-A3B-UD-Q8_K_XL-v3.1-vision.halo
B512=/data/models/halocline/kld-bases/qwen4-35b-a3b-bf16-base.kld
BDEP=/data/models/halocline/kld-bases/depth-a3b/qwen4-35b-a3b-bf16-depth65536-w512-c4.kld
DV=$G/tools/draft_vocab/data/qwen4-35b-a3b-wikitext103-src-n32768.bin
O=${O:-/var/tmp/halocline/gates-1209/runs/a3b-placement}
export TMPDIR=/var/tmp/halocline/tmp-gates
mkdir -p $O
log() { echo "== $(date '+%F %T') $*" | tee -a $O/run.log; }
log "build $(git -C $G rev-parse HEAD), bin $(sha256sum $ENG | cut -c1-16)"
nvidia-smi --query-gpu=name,power.limit --format=csv,noheader | tee -a $O/run.log
for arm in 4600 3600 2600 1600 600 4600b; do
  n=${arm%b}
  for b in 512:$B512:40 d65536:$BDEP:2; do
    IFS=: read name base chunks <<< "$b"
    log "arm $arm base $name"
    python3 $G/tools/ppl_gate.py --model $PACK --base $base --out $O/$arm-$name --engine-bin $ENG --chunks $chunks --t 3 \
        --progress 0 --kv int8 --ple-io ram --draft-vocab $DV --expert-cache $n --prefill-cpu-share 0 > $O/$arm-$name.txt 2>&1 || {
      log "arm $arm $name failed"; tail -20 $O/$arm-$name.txt; exit 1; }
    tail -3 $O/$arm-$name.txt | tee -a $O/run.log
    grep -h -E 'expert cache [0-9]+ slots' $O/$arm-$name/engine.log 2>/dev/null | tail -1 | tee -a $O/run.log
    python3 - "$O/$arm-$name/engine.log" "$arm" "$name" <<'P' | tee -a $O/run.log $O/cpu-share.tsv
import re, sys
h = l = 0
for line in open(sys.argv[1], errors="replace"):
    m = re.search(r"decode expert cache hit rate: [0-9.]+% \((\d+) hits / (\d+) lookups\)", line)
    if m:
        h += int(m.group(1)); l += int(m.group(2))
print(f"{sys.argv[2]}\t{sys.argv[3]}\thits={h}\tlookups={l}\tcpu_share={(1 - h / l) if l else float('nan'):.4f}")
P
  done
done
for name in 512 d65536; do
  for other in 4600b 3600 2600 1600 600; do
    log "diff 4600-$name vs $other-$name"
    python3 $G/tools/ppl_gate.py --diff $O/4600-$name/rows.tsv $O/$other-$name/rows.tsv | tee -a $O/run.log
  done
done
log done
