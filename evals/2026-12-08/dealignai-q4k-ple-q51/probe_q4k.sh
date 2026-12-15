#!/usr/bin/env bash
# Sonda temporal del pack dealignai Q4_K_M en :8094 con el binario parcheado (PleFormat Q5_1).
# NO toca el :8092 del chat vivo. Flags de la rama dealignaiq4 salvo puerto/host/clave/perfil.
set -o pipefail
export PATH="/home/texis/cuda-13.5/bin:/home/texis/halocline/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
cd "/home/texis/halocline" || { echo "[ERROR] no existe ~/halocline"; exit 3; }
PACK="/home/texis/halo_out/dealignai-q4_k_m.halo"
[ -f "$PACK" ] || { echo "[ERROR] no existe el pack $PACK"; exit 4; }
echo "[i] sonda Q4_K_M en :8094 con binario parcheado — $(date -u +%FT%TZ)"
./build/bin/halocline serve "$PACK" --host 127.0.0.1 --port 8094 --spec 0 --prefill auto --max-context 500000 --kv k8v4 --ple-io ram --alias qwen4-35b-a3b-dealignai-q4_k_m --vision dynamic 2>&1 | tee /home/texis/probe_q4k.log
