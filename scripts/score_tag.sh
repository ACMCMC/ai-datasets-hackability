#!/usr/bin/env bash
# usage: score_tag.sh TAG DETECTOR...   score a held-out/intervention set with each detector on the GPUs available right now (scripts/gpus.sh); retries if the GPU set changes or a run fails
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"
TAGN=$1; [ "$TAGN" = main ] && TAGN=
export VRAM_FRAC=${VRAM_FRAC:-0.80} TAG=$TAGN
shift
S=$W/scores${TAGN:+_$TAGN}; mkdir -p $S
for d in "$@"; do
  for try in 1 2 3 4 5 6; do
    [ -f $S/$d.done ] && break
    g=$(scripts/gpus.sh)
    if [ -z "$g" ]; then echo "[$(date +%T)] no GPU for $d, waiting" >> $W/score_tag.log; sleep 300; continue; fi
    rm -f $S/${d}_*.parquet
    DET_GPUS="$g" scripts/run_detectors.sh $d >> $W/score_tag_${TAGN:-main}.log 2>&1
    n=$(echo $g | wc -w)
    if [ "$(ls $S/${d}_*.parquet 2>/dev/null | wc -l)" -eq "$n" ]; then touch $S/$d.done; echo "[$(date +%T)] $TAG $d done on $g" >> $W/score_tag.log; else echo "[$(date +%T)] $TAG $d failed on $g, retry" >> $W/score_tag.log; sleep 60; fi
  done
done
