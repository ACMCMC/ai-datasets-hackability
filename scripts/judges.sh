#!/usr/bin/env bash
# four vLLM judges (ports 8000-8003) on the GPUs scripts/gpus.sh allows; at most 3 are started when other processes use the GPUs
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"
read -r -a G <<< "$(scripts/gpus.sh)"; G=("${G[@]:0:${JUDGES_MAX:-4}}")
for i in "${!G[@]}"; do
  CUDA_VISIBLE_DEVICES=${G[$i]} $W/vllm-venv/bin/vllm serve Qwen/Qwen3.8-27B-FP8 --port $((8000+i)) --gpu-memory-utilization 0.85 --max-model-len 32768 --max-num-seqs 64 --served-model-name judge > $W/judge_$i.log 2>&1 &
  pid=$!
  $PY -m hackability.watchdog ${G[$i]} $pid &
done
wait
