#!/usr/bin/env bash
# DetectorScope stage 3 on our corpus, CPU only, the library's own `data.process` commands: per-token SAE activations -> per-document max activations for each of the four layers (SAE layer 7, 13, 17, 22 = hook model.layers.8, 14, 18, 23),
# their memory-mappable copies, and for train the per-feature RMS scale and the log odds ratios (human against AI) that choose which features get described. usage: [SPLITS="train val test"] scripts/ds_process.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export TMPDIR=$W/tmp
D=$W/detectorscope
P="$W/ds-venv/bin/python -m detectorscope.data.process"
cd $D
for split in ${SPLITS:-train val test}; do
  for pair in 7:8 13:14 17:18 22:23; do
    L=${pair%:*}; H=model.layers.${pair#*:}_input
    $P from-dataset -d $D/act_$split -l $H --csr_separate_columns -o layer${L}_max_activations.pth > $W/ds_process_${split}_$L.log 2>&1 &
  done
  wait
  $P from-pth -d $D/act_$split -o $D/act_$split/mmap --exit_if_converted > $W/ds_process_${split}_mmap.log 2>&1
done
case " ${SPLITS:-train val test} " in *" train "*)
  for L in 7 13 17 22; do $P lor -d $D/act_train -l layer$L -m model -f 25 -o log_odds_ratios.csv > $W/ds_process_lor_$L.log 2>&1 & done
  wait
  $P feature-scale -d $D/act_train/mmap -o $D/act_train/mmap/feature_scale.npy > $W/ds_process_scale.log 2>&1 ;;
esac
