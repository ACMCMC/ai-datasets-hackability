#!/usr/bin/env bash
# DetectorScope stage 1 on our corpus: fine-tune the Gemma Scope SAEs (layers 7, 13, 17, 22, width 16k) on the residual stream of the fine-tuned detector, with the library's own command and the paper's settings (Table 5: batch 4096,
# lr 7e-5, sparsity 6e-4, 10k sparsity warm-up steps, 4 epochs, unit-norm rescaling) on a stratified quarter of our train documents (they are the only ones the SAEs see). Layers 7 and 13 run on one GPU, 17 and 22 on the other.
# hackability.ds_nograd freezes the extractor (the library's live extraction otherwise keeps an autograd graph and fills the GPU). The hook of layer L is the input of block L+1 (the residual stream after block L), as in the library's own example.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"
export HF_HOME=/scr/aldancreo/hf_cache HF_HUB_OFFLINE=0 PYTORCH_ALLOC_CONF=expandable_segments:True
read -r -a G <<< "$(scripts/gpus.sh)"
D=$W/detectorscope
$PY -m hackability.ds_data
FT=$(ls -d $D/outputs/ours_*/final_model | tail -1)
[ -d $D/ours_sae ] || $W/ds-venv/bin/python -c "import datasets; datasets.Dataset.from_parquet('$D/ours_sae_parquet/train.parquet').save_to_disk('$D/ours_sae')"
cd $D   # the library writes its runs relative to the working directory
run() {  # GPU, layers...
  gpu=$1; shift; ids=(); hooks=()
  for L in "$@"; do ids+=(layer_$L/width_16k/canonical); hooks+=(model.layers.$((L + 1))); done
  CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$ROOT setsid $W/ds-venv/bin/python -m hackability.ds_nograd detectorscope.train_sae -s google/gemma-scope-2b-pt-res \
     -i "${ids[@]}" -hp "${hooks[@]}" -d $D/ours_sae -c text -em $FT --do_extract_activations --do_token_shuffle --rescale_model \
     -b 4096 -p 4 -f 6e-4 -l 7e-5 -sw 10000 -lw 1000 -t $D/sae_runs/l$(IFS=_; echo "$*") > $W/ds_sae_$gpu.log 2>&1 &
  pid=$!
  (cd $ROOT && $PY -m hackability.watchdog $gpu $pid) &
}
run ${G[0]} 7 13
run ${G[1]} 17 22
wait
