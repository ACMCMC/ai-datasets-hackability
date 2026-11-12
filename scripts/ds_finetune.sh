#!/usr/bin/env bash
# DetectorScope stage 0 on our corpus: fine-tune Gemma-2-2b as the detector (the library's own command and defaults) on the GPUs scripts/gpus.sh allows.
# Batch 4 per GPU (the library's default of 6 needs 95% of the VRAM, over our 90% budget). The library lives in its own venv ($W/ds-venv, pinned to a commit: pip install "detectorscope[train] @ git+https://github.com/google-deepmind/detectorscope@52ecc87"); its outputs go to $W/detectorscope/outputs.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"
export HF_HOME=/scr/aldancreo/hf_cache HF_HUB_OFFLINE=0
read -r -a G <<< "$(scripts/gpus.sh)"
list=$(IFS=,; echo "${G[*]}")
$PY -m hackability.ds_data
cd $W/detectorscope
# tokenize once in a single process (every rank would otherwise write the same cache), with the library's own loader
$W/ds-venv/bin/python -c "
import transformers
from detectorscope.finetune import load_data
load_data('$W/detectorscope/ours_ft', transformers.AutoTokenizer.from_pretrained('google/gemma-2-2b'), '$W/detectorscope/ours_ft_tokenized', 'text', 'model', None)" > $W/ds_tokenize.log 2>&1
PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$list setsid $W/ds-venv/bin/torchrun --nproc_per_node ${#G[@]} --master_port 29811 -m detectorscope.finetune \
  -m google/gemma-2-2b -d $W/detectorscope/ours_ft -t text -c model -p $W/detectorscope/ours_ft_tokenized -b 4 -o ours -s 8000 > $W/ds_finetune.log 2>&1 &
pid=$!
(cd $ROOT && $PY -m hackability.watchdog $list $pid) &
wait $pid
# the library's fine-tuning stage saves the weights only, and its extractor needs the tokenizer beside them (without it every text becomes one token): the model was trained with the base tokenizer
$W/ds-venv/bin/python -c "
import glob, transformers
transformers.AutoTokenizer.from_pretrained('google/gemma-2-2b').save_pretrained(sorted(glob.glob('$W/detectorscope/outputs/ours_*/final_model'))[-1])"
