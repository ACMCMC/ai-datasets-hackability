#!/usr/bin/env bash
# each GPU scores one shard of every detector in turn; the watchdog kills whole process groups above 92% VRAM
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"
GPUS=(${DET_GPUS:-$(scripts/gpus.sh)})
DETECTORS=("$@")
[ ${#DETECTORS[@]} -eq 0 ] && DETECTORS=(openai-roberta-base openai-roberta-large chatgpt-roberta fakespot-roberta radar mage-longformer desklib fast-detectgpt binoculars)
pids=()
for i in "${!GPUS[@]}"; do
  setsid scripts/detector_worker.sh "${GPUS[$i]}" "$i" "${#GPUS[@]}" "${DETECTORS[@]}" &
  pids+=($!)
done
join() { local IFS=,; echo "$*"; }
$PY -m hackability.watchdog "$(join "${GPUS[@]}")" "$(join "${pids[@]}")" &
wd=$!
for p in "${pids[@]}"; do wait "$p"; done
kill "$wd" 2>/dev/null || true
