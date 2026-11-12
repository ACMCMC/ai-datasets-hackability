#!/usr/bin/env bash
# DetectorScope stage 2 on our corpus: per-token SAE activations of the fine-tuned detector, through the library's own `data.extract sae` (the four SAEs of ds_sae.sh), for the train documents the SAEs were fit on (GPU 1st)
# and for the val and test samples of ds_data.py (GPU 2nd). hackability.ds_nograd freezes the extractor, as in ds_sae.sh.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"
export HF_HOME=/scr/aldancreo/hf_cache HF_HUB_OFFLINE=0 PYTORCH_ALLOC_CONF=expandable_segments:True TMPDIR=$W/tmp  # the library's dataset map writes its temporary Arrow files to TMPDIR; /tmp is on the root disk, which has a 50 GB quota
read -r -a G <<< "$(scripts/gpus.sh)"
D=$W/detectorscope
FT=$(ls -d $D/outputs/ours_*/final_model | tail -1)
S1=$(ls -d $D/sae_runs/l7_13_* | tail -1); S2=$(ls -d $D/sae_runs/l17_22_* | tail -1)
SAES="$S1/model.layers.8_input_finetuned_sae.pth $S1/model.layers.14_input_finetuned_sae.pth $S2/model.layers.18_input_finetuned_sae.pth $S2/model.layers.23_input_finetuned_sae.pth"
cd $D
for k in sae val test; do  # the library reads datasets saved with save_to_disk
  [ -d $D/ours_$k ] || $W/ds-venv/bin/python -c "import datasets; datasets.Dataset.from_parquet('$D/ours_${k}_parquet/train.parquet').save_to_disk('$D/ours_$k')"
done
extract() {  # GPU, dataset name, output name
  CUDA_VISIBLE_DEVICES=$1 PYTHONPATH=$ROOT setsid $W/ds-venv/bin/python -m hackability.ds_nograd detectorscope.data.extract sae -d $D/$2 -t text -m $FT \
    -k model.layers.8 model.layers.14 model.layers.18 model.layers.23 -p $SAES -o $D/$3 > $W/ds_extract_$3.log 2>&1 &
  pid=$!
  (cd $ROOT && $PY -m hackability.watchdog $1 $pid) &
  wait $pid
}
ONLY=${ONLY:-"train val test"}  # which parts to run (the val and test chain waits for nothing, so it can be rerun alone)
case " $ONLY " in *" train "*) extract ${G[0]} ours_sae act_train & ;; esac
( case " $ONLY " in *" val "*) extract ${G[1]} ours_val act_val ;; esac; case " $ONLY " in *" test "*) extract ${G[1]} ours_test act_test ;; esac ) &
wait
