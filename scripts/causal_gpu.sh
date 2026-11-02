#!/usr/bin/env bash
# The causal runs that need GPUs, one step at a time on the GPUs scripts/gpus.sh allows right now (each step waits for a free GPU and retries):
# the regex-cleaned set of the second-look artifacts (tag rxn), the train-time ablation (RoBERTa trained on original / artifact-removed / random-removed text, and two released detectors trained
# further), and leave-one-dataset-out training. Analyses run on the CPU after their scores exist.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"
log() { echo "[$(date +%T)] $*" >> $W/causal_gpu.log; }
cpu() { CUDA_VISIBLE_DEVICES= "$@"; }
ALL="openai-roberta-base openai-roberta-large chatgpt-roberta fakespot-roberta mage-longformer desklib detective ft-s0 ft-s1 ft-s2"
scripts/score_tag.sh rxn $ALL; log "rxn scored"
cpu env TAG=rxn $PY -m hackability.detector_analysis > $W/detector_analysis_rxn.log 2>&1
cpu env TAG=rxn $PY -m hackability.finetune_analysis > $W/ft_analysis_rxn.log 2>&1
cpu env TAG=rxn $PY -m hackability.detector_edited > $W/detector_edited_rxn.log 2>&1
for s in 0 1 2; do for v in orig clean random; do scripts/train_variant.sh $v $s; done; done
scripts/score_tag.sh main $(for s in 0 1 2; do echo ftv-orig-s$s ftv-clean-s$s ftv-random-s$s; done)
cpu $PY -m hackability.ablation > $W/ablation.log 2>&1; log "ablation done"
for spec in "fakespot fakespot-ai/roberta-base-ai-text-detection-v1" "chatgpt Hello-SimpleAI/chatgpt-detector-roberta"; do
  set -- $spec
  for v in orig clean; do TAGN=$1 INIT=$2 scripts/train_variant.sh $v 0; done
  scripts/score_tag.sh main ftv-orig_$1-s0 ftv-clean_$1-s0
  ABL_SUFFIX=_$1 cpu $PY -m hackability.ablation > $W/ablation_$1.log 2>&1
done
log "released-detector ablation done"
for ho in detectrl m4 raid mage; do for v in orig clean; do scripts/train_variant.sh $v 0 $ho; done; done
scripts/score_tag.sh main $(for ho in detectrl m4 raid mage; do echo ftv-orig_no_$ho-s0 ftv-clean_no_$ho-s0; done)
cpu $PY -m hackability.lodo > $W/lodo.log 2>&1; log "lodo done"
touch $W/causal_gpu.status
