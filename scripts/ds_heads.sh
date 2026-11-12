#!/usr/bin/env bash
# DetectorScope stage 5 on our corpus, CPU only: merge the description partitions into the files the heads read (layer<N>_qwen_feature_results.jsonl), then the library's sparse logistic-regression head (SGD + proximal L1, the paper's settings:
# lr 3e-2, lambda 0.1, 3 epochs, batch 1024) trained on the train documents for several interpretability thresholds tau (a feature is usable when its description score is at least tau; 0 = all) over the paper's grid, 0.00 to 0.95 in steps of 0.05. usage: [TAUS="0.70 0.85"] scripts/ds_heads.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export TMPDIR=$W/tmp
D=$W/detectorscope; T=$D/act_train
cd $D
for L in 7 13 17 22; do cat $T/layer${L}_qwen_feature_results_partition*.jsonl > $T/layer${L}_qwen_feature_results.jsonl; done
mkdir -p $D/heads
for tau in ${TAUS:-$(seq -f %.2f 0 0.05 0.95)}; do
  $W/ds-venv/bin/python -m detectorscope.model.detectors.heads.training.train_logreg -d $T --use_mmap_cache $T/mmap --feature_scale $T/mmap/feature_scale.npy \
    -m qwen --lr 3e-2 --l1_lambda 1e-1 --epochs 3 -b 1024 -t $tau -o $D/heads/logreg_tau$tau.pkl > $W/ds_heads_$tau.log 2>&1 &
done
wait
