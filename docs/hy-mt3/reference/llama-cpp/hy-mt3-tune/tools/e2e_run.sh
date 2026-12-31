#!/usr/bin/env bash
# 起一个 llama-server，用上一版真实日文套件（epub 日译中，8 并发）压测，再收尾。
# 用法: e2e_run.sh <tag> <port> <额外 llama-server 参数...>
set -u
ROOT="<llama.cpp-dir>"
OUT="$ROOT/model/hy-mt3-tune/tools/out"
mkdir -p "$OUT"
TAG="$1"; shift
PORT="$1"; shift
LOG="$OUT/e2e_$TAG.server.log"
VRAM="$OUT/e2e_$TAG.vram"
JSON="$OUT/e2e_$TAG.json"
MODEL="$ROOT/model/Hy-MT3-30B-A3B-Q4_K_M.gguf"
E2E="/d/ninfer/hy-mt2-tune-16k/e2e.py"

: > "$VRAM"
cd "$ROOT" || exit 1
NP="${NP:-8}"
"./llama-server.exe" -m "$MODEL" -c 16384 -np "$NP" --kv-unified -lv 2 \
  -ngl all -ncmoe 47 --moe-cache-mib 10240 --moe-cache-cpu-share 0.00 \
  -ctk f16 -ctv f16 -fa on -b 4096 -ub 2048 -t 12 -tb 12 \
  -lm none --fit off --jinja --port "$PORT" --host 127.0.0.1 \
  --temp 0.7 --top-p 1.0 --top-k -1 --min-p 0.0 --repeat-penalty 1.0 \
  "$@" > "$LOG" 2>&1 &
SRV=$!

(
  while kill -0 $SRV 2>/dev/null; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null >> "$VRAM"
    sleep 0.4
  done
) &
SAMP=$!

ok=0
for i in $(seq 1 300); do
  if curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q 200; then ok=1; break; fi
  if ! kill -0 $SRV 2>/dev/null; then break; fi
  sleep 1
done

if [ "$ok" != "1" ]; then
  echo "RESULT $TAG server_failed"
  tail -25 "$LOG"
  kill $SRV 2>/dev/null; kill $SAMP 2>/dev/null
  exit 1
fi

python "$E2E" --port "$PORT" --np "$NP" --chunk 900 --reps 4 --max-tokens 1024 \
  --tag "$TAG" --out "$JSON" 2>&1 | grep -E "SUMMARY|chunks=|prompt tokens"
RC=$?

sleep 2
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
kill $SAMP 2>/dev/null
PEAK=$(sort -n "$VRAM" 2>/dev/null | tail -1)
echo "RESULT $TAG rc=$RC peak_vram=${PEAK:-na}"
