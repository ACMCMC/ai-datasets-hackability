#!/usr/bin/env bash
# prints the GPUs this project may launch on right now: up to 5 when no other process uses any GPU, at most 3 otherwise.
# A GPU process is ours when it or one of its ancestors runs from this repo or a hackability work dir; any other process, or memory (> 2 GB) with no visible process, makes the GPU someone else's, and it is never used.
# usage: DET_GPUS="$(scripts/gpus.sh)"
declare -A mine other_proc
is_ours() {
  local p=$1
  while [ -n "$p" ] && [ "$p" -gt 1 ]; do
    ps -o args= -p "$p" 2>/dev/null | grep -q "ai-datasets-hackability\|/scr/aldancreo/hackability" && return 0
    p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
  done
  return 1
}
while read -r uuid pid; do
  if is_ours "$pid"; then mine[$uuid]=1; else other_proc[$uuid]=1; fi
done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits | tr -d ',')
declare -A foreign present
n_foreign=0
while IFS=', ' read -r idx uuid mem; do
  present[$idx]=1
  if [ -n "${other_proc[$uuid]:-}" ] || { [ "$mem" -gt 2000 ] && [ -z "${mine[$uuid]:-}" ]; }; then foreign[$idx]=1; n_foreign=$((n_foreign + 1)); fi
done < <(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits)
# GPUs another of this project's jobs holds on purpose (one GPU number per word in $W/gpu_reserved) are not handed out
reserved=" $(cat "${W:-/nonexistent}/gpu_reserved" 2>/dev/null) "
limit=5; [ $n_foreign -gt 0 ] && limit=3
limit=$((limit - $(echo $reserved | wc -w)))  # the reserved GPUs count towards the limit
out=()
for g in 0 2 3 4 1 5 6; do
  [ -z "${present[$g]:-}" ] && continue  # a GPU that has dropped off the bus is not listed by nvidia-smi
  [ -n "${foreign[$g]:-}" ] && continue
  case "$reserved" in *" $g "*) continue;; esac
  [ ${#out[@]} -ge $limit ] && break
  out+=($g)
done
echo "${out[*]}"
