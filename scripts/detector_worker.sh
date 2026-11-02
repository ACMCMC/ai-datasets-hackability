#!/usr/bin/env bash
# usage: detector_worker.sh GPU SHARD NSHARDS DETECTOR...  (skips finished shards unless REDO is set)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
gpu=$1 shard=$2 n=$3; shift 3
S=scores${TAG:+_$TAG}
for d in "$@"; do
  [ -f "$W/$S/${d}_${shard}.parquet" ] && [ -z "${REDO:-}" ] && continue
  CUDA_VISIBLE_DEVICES=$gpu $PY -m hackability.detect "$d" --shard "$shard" --nshards "$n" > "$W/detect${TAG:+_$TAG}_${d}_$shard.log" 2>&1
done
