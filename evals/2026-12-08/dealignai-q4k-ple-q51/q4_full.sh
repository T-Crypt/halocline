#!/usr/bin/env bash
# 08-12: descarga Q4_K_M de dealignai, verifica el tamano contra la API de HF y
# convierte al pack .halo. Descarga reanudable (-C -) y reintento automatico con
# --compat-bf16 si el convertidor aborta exigiendola (patron documentado).
set -o pipefail
REPO="dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF"
FN="Qwen4-35B-A3B-Q4_K_M.gguf"
GGUF="/home/texis/halo_out/$FN"
MMPROJ=/home/texis/halo_out/mmproj-Qwen4-35B-A3B-BF16.gguf
MTP=/home/texis/halo_out/mtp
OUT=/home/texis/halo_out/dealignai-q4_k_m.halo
LOG=/home/texis/halo_out/dealignaiq4-convert.log

cd /home/texis/halocline || { echo "[ERROR] no existe ~/halocline"; exit 3; }
[ -f "$MMPROJ" ] || { echo "[ERROR] falta $MMPROJ"; exit 3; }
[ -d "$MTP" ] || { echo "[ERROR] falta $MTP"; exit 3; }

# Tamano esperado contra la API de HF (verificacion exacta, patron de la skill)
EXPECT=$(curl -s -m 30 "https://huggingface.co/api/models/$REPO?blobs=true" | python3 -c "
import json,sys
d=json.load(sys.stdin)
print(next(f['size'] for f in d['siblings'] if f['rfilename']=='$FN'))
")
echo "== esperado: $EXPECT bytes $(date) ==" > "$LOG"
if [ -z "$EXPECT" ]; then echo "[ERROR] no pude leer el tamano esperado de la API"; exit 3; fi

# Descarga reanudable
curl -sS -L -C - --retry 3 -o "$GGUF" "https://huggingface.co/$REPO/resolve/main/$FN" 2>>"$LOG"
RC_DL=$?
SZ=$(stat -c %s "$GGUF" 2>/dev/null || echo 0)
echo "== descarga: curl_rc=$RC_DL tamano=$SZ/$EXPECT $(date) ==" >> "$LOG"
if [ "$SZ" != "$EXPECT" ]; then echo "[ERROR] descarga incompleta" >> "$LOG"; exit 4; fi

echo "== convert inicio $(date) ==" >> "$LOG"
# Guard de disco: el pack ocupa ~37 GiB y el GGUF sigue en disco hasta verificarlo.
AVAIL_KB=$(df --output=avail -k /home/texis | tail -1 | tr -d ' ')
echo "== libre antes de convertir: ${AVAIL_KB} KB ==" >> "$LOG"
if [ "$AVAIL_KB" -lt 44000000 ]; then
  echo "[ERROR] libre insuficiente (${AVAIL_KB} KB < ~42G) - no se convierte" >> "$LOG"
  exit 5
fi
.venv/bin/python tools/convert/convert.py --gguf "$GGUF" --mmproj "$MMPROJ" --mtp-source "$MTP" --out "$OUT" --force >> "$LOG" 2>&1
RC=$?
if [ $RC -ne 0 ] && grep -qi "compat-bf16" "$LOG"; then
  echo "== reintento con --compat-bf16 $(date) ==" >> "$LOG"
  .venv/bin/python tools/convert/convert.py --gguf "$GGUF" --mmproj "$MMPROJ" --mtp-source "$MTP" --compat-bf16 --out "$OUT" --force >> "$LOG" 2>&1
  RC=$?
fi
echo "== FIN rc=$RC $(date) ==" >> "$LOG"
ls -la "$OUT" >> "$LOG" 2>&1
exit $RC
