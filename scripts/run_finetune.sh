#!/usr/bin/env bash
# fine-tune RoBERTa on the train split (3 seeds, as many of 4 or 2 GPUs as are allowed); scoring on the intervention sets is done by causal_gpu.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"
read -r -a G <<< "$(scripts/gpus.sh)"
# the global batch is 128 whatever the number of GPUs only for 1, 2 or 4 processes (gradient accumulation 4 // world), so use 4 GPUs when 4 or more are allowed and 2 otherwise
if [ ${#G[@]} -ge 4 ]; then N=4; else N=2; fi
GL=$(IFS=,; echo "${G[*]:0:$N}")
for seed in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$GL setsid $W/venv/bin/torchrun --nproc_per_node $N --master_port $((29500 + seed)) -m hackability.finetune --seed $seed > $W/ft_train_$seed.log 2>&1 &
  pid=$!
  $PY -m hackability.watchdog $GL $pid &
  wd=$!
  wait $pid
  kill $wd 2>/dev/null || true
done
