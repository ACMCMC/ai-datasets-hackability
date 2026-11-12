#!/usr/bin/env bash
# DetectorScope stage 6 on our corpus, CPU only: the library's `evaluate` on the val and test samples for each trained head (every threshold of the grid) (head only, on the memory-mapped activation caches). Its output holds AUROC and the Youden-optimal threshold per split.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export TMPDIR=$W/tmp
D=$W/detectorscope
mkdir -p $D/eval
cd $D
for split in val test; do
  for tau in ${TAUS:-$(seq -f %.2f 0 0.05 0.95)}; do
    $W/ds-venv/bin/python -m detectorscope.evaluate -d $D/act_$split -tc text -c model -dt auditable -ht logreg --head_only -e $D/heads/logreg_tau$tau.pkl \
      --use_mmap_cache $D/act_$split/mmap -o $D/eval/${split}_tau$tau.json > $W/ds_eval_${split}_$tau.log 2>&1 &
  done
done
wait
