#!/usr/bin/env bash
# Qwen4 vLLM judges for stage 2 (annotations.extract) on the GPUs given as arguments, ports 8000 and up: scripts/qwen4.sh 1 2
# The caller has checked that the GPUs are free. Stop them with `pkill -f "vllm serve Qwen/Qwen4"` when the run ends.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"
i=0
for g in "$@"; do
  CUDA_VISIBLE_DEVICES=$g $W/vllm4-venv/bin/vllm serve Qwen/Qwen4-35B-A3B-FP8 --port $((8000+i)) --gpu-memory-utilization 0.85 --max-model-len 32768 --max-num-seqs 64 --served-model-name judge --trust-remote-code \
    --language-model-only --mm-encoder-attn-backend TORCH_SDPA --reasoning-parser qwen4 > $W/qwen4_$i.log 2>&1 &
  i=$((i+1))
done
wait
