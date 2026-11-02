#!/usr/bin/env bash
# embed the focal windows on the GPUs scripts/gpus.sh allows; arguments are passed to hackability.embed
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"
GPUS=(${DET_GPUS:-$(scripts/gpus.sh)})
pids=()
for i in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} $PY -m hackability.embed --shard "$i" --nshards "${#GPUS[@]}" "${@}" > "$W/embed_$i.log" 2>&1 &
  pids+=($!)
done
join() { local IFS=,; echo "$*"; }
$PY -m hackability.watchdog "$(join "${GPUS[@]}")" "$(join "${pids[@]}")" &
wd=$!
for p in "${pids[@]}"; do wait "$p"; done
kill "$wd" 2>/dev/null || true
