#!/usr/bin/env bash
# Second pass for the artifacts without a good short pattern: patterns up to 250 characters and 3 revisions; the final choice looks at both passes. usage: scripts/rx_second.sh CLUSTER,CLUSTER,...
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"
export RX_PORTS=${RX_PORTS:-8000,8001} RX_ONLY=$1 RX_MAXLEN=250 RX_ROUNDS=3 RX_DIR=rx_runs2
CUDA_VISIBLE_DEVICES= "$PY" -m hackability.rx_write
CUDA_VISIBLE_DEVICES= "$PY" -m hackability.rx_export rx_runs,rx_runs2
CUDA_VISIBLE_DEVICES= "$PY" -m hackability.rx_report
echo "rx_second done"
