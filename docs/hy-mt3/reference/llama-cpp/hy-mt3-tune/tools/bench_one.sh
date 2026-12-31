#!/usr/bin/env bash
# 单次 llama-batched-bench 运行：记录完整日志，方便事后提取显存与吞吐。
# 用法: bench_one.sh <tag> <额外参数...>
set -u
ROOT="/d/ninfer/llama-master/llamacpp-cuda-sm120"
OUT="$ROOT/model/hy-mt3-tune/tools/out"
mkdir -p "$OUT"
TAG="$1"; shift
LOG="$OUT/$TAG.log"
MODEL="$ROOT/model/Hy-MT3-30B-A3B-Q4_K_M.gguf"
echo "### tag=$TAG args=$*" > "$LOG"
cd "$ROOT" || exit 1
"./llama-batched-bench.exe" -m "$MODEL" \
  -c 16384 -b 4096 -ub 2048 \
  -npp 512 -ntg 384 -npl 8 \
  -ngl all -ncmoe 47 --moe-cache-mib 11008 --moe-cache-cpu-share 0.00 \
  -ctk f16 -ctv f16 -fa on \
  -t 12 -tb 12 -lm none \
  "$@" >> "$LOG" 2>&1
echo "exit=$? tag=$TAG" >> "$LOG"
