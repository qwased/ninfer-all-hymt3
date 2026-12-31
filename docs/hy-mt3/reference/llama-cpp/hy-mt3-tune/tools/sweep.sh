#!/usr/bin/env bash
# 运行一次 llama-batched-bench，同时用 nvidia-smi 采样显存峰值。
# 用法: sweep.sh <tag> <额外参数...>
# 输出: tools/out/<tag>.log（含 bench 表与关键日志行）、tools/out/<tag>.vram（峰值 MiB）
set -u
ROOT="/d/ninfer/llama-master/llamacpp-cuda-sm120"
OUT="$ROOT/model/hy-mt3-tune/tools/out"
mkdir -p "$OUT"
TAG="$1"; shift
LOG="$OUT/$TAG.log"
VRAM="$OUT/$TAG.vram"
MODEL="$ROOT/model/Hy-MT3-30B-A3B-Q4_K_M.gguf"

: > "$VRAM"
# 后台采样显存，每 0.4 s 一次，直到被 kill
(
  while true; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null >> "$VRAM"
    sleep 0.4
  done
) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

echo "### tag=$TAG args=$*" > "$LOG"
cd "$ROOT" || exit 1
"./llama-batched-bench.exe" -m "$MODEL" \
  -c 16384 -b 4096 -ub 2048 \
  -npp 512 -ntg 384 -npl 8 \
  -ngl all -ncmoe 47 --moe-cache-mib 11008 --moe-cache-cpu-share 0.00 \
  -ctk f16 -ctv f16 -fa on \
  -t 12 -tb 12 -lm none -v \
  "$@" >> "$LOG" 2>&1
RC=$?
sleep 1
kill $SAMPLER 2>/dev/null
wait $SAMPLER 2>/dev/null
PEAK=$(sort -n "$VRAM" 2>/dev/null | tail -1)
echo "exit=$RC tag=$TAG peak_vram=${PEAK:-na}" >> "$LOG"
echo "RESULT $TAG rc=$RC peak=${PEAK:-na}"
