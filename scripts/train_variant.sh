#!/usr/bin/env bash
# usage: train_variant.sh VARIANT SEED   fine-tune RoBERTa on the train documents of one training variant (orig / clean / random) on the GPUs available now; global batch 128 whatever the count
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"
v=$1; seed=$2; ho=${3:-}
tg=${TAGN:-}
t=$v${ho:+_no_$ho}${tg:+_$tg}
[ -f $W/ftv/$t/seed$seed/best/config.json ] && exit 0
for try in 1 2 3 4 5 6; do
  g=($(scripts/gpus.sh)); n=${#g[@]}
  [ $n -ge 4 ] && n=4 || { [ $n -ge 2 ] && n=2; }
  if [ $n -eq 0 ]; then sleep 300; continue; fi
  list=$(IFS=,; echo "${g[*]:0:$n}")
  rm -rf $W/ftv/$t/seed$seed
  CUDA_VISIBLE_DEVICES=$list setsid $W/venv/bin/torchrun --nproc_per_node $n --master_port $((29600 + RANDOM % 300)) -m hackability.finetune --variant $v --seed $seed ${ho:+--holdout $ho} ${INIT:+--init $INIT --tag $tg} > $W/ftv_train_${t}_$seed.log 2>&1 &
  pid=$!
  $W/venv/bin/python -m hackability.watchdog $list $pid &
  wd=$!
  wait $pid
  kill $wd 2>/dev/null || true
  [ -f $W/ftv/$t/seed$seed/best/config.json ] && { echo "[$(date +%T)] trained $t seed $seed on $list" >> $W/night.log; exit 0; }
  echo "[$(date +%T)] train $t seed $seed failed on $list, retry" >> $W/night.log; sleep 60
done
