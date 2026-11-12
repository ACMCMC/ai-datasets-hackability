#!/usr/bin/env bash
# DetectorScope stage 4 on our corpus: the library's auto-interpretation (a description per feature and its simulation score) through our local Qwen judge (hackability.ds_judge replaces the Gemini client; the model name passed with -m is ignored).
# The top K features per layer by |log odds ratio| (the library's own choice of features), the paper's settings (-t 50 -tg 10, snippets), each layer in P partitions run in parallel; needs the judges of scripts/judges.sh on ports 8000-8001.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export HF_HOME=/scr/aldancreo/hf_cache TMPDIR=$W/tmp
D=$W/detectorscope
FT=$(ls -d $D/outputs/ours_*/final_model | tail -1)
K=${K:-2000}; P=${P:-4}
cd $D
for L in 7 13 17 22; do
  for i in $(seq 0 $((P - 1))); do
    CUDA_VISIBLE_DEVICES= DS_PORTS=8000,8001 PYTHONPATH=$ROOT $W/ds-venv/bin/python -m hackability.ds_judge -d $D/act_train -em $FT -l $L -x text -t 50 -tg 10 --use_snippets -m gemini-2.5-flash \
      -o qwen_feature_results.jsonl -k $K --use_highest_lor_features --check_for_existing_features --do_partition --num_partitions $P --partition_index $i > $W/ds_interp_${L}_$i.log 2>&1 &
  done
done
wait
