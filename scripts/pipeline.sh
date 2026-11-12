#!/usr/bin/env bash
# The whole analysis, stage by stage: scripts/pipeline.sh STAGE...   (stages: corpus detectorscope substrings report)
# GPU stages use the GPUs scripts/gpus.sh offers. The `interp` step of `detectorscope` needs the vLLM judges (scripts/judges.sh, ports 8000-8001; started in the background beforehand) and the judge venv in $W/vllm-venv;
# the tagging steps start and stop their own judges once a GPU is offered. The DetectorScope library lives in its own venv, $W/ds-venv (see scripts/ds_finetune.sh).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"
cpu() { CUDA_VISIBLE_DEVICES= "$PY" -m "hackability.$@"; }

corpus() {  # raw datasets are under raw_dir (scripts/download.sh for the later ones): documents and the train/val/test split
  "$PY" -m hackability.data; "$PY" -m hackability.split
}
detectorscope() {  # the library's stages on our corpus, then our numeric tests and the judge's tags of its features
  scripts/ds_finetune.sh   # fine-tune Gemma-2-2b as the detector (also writes our data in the library's layout)
  scripts/ds_sae.sh        # fine-tune the Gemma Scope SAEs on its residual stream
  scripts/ds_extract.sh    # per-token SAE activations of train, val and test samples
  scripts/ds_process.sh    # per-document activations, log odds ratios
  scripts/ds_interp.sh     # describe and score the features (judges on ports 8000-8001)
  scripts/ds_heads.sh      # one sparse head per threshold of the paper's grid
  scripts/ds_eval.sh
  cpu ds_artifacts         # our numeric tests on the features
  scripts/ds_tag.sh        # the judge's tag of every feature (waits for a GPU)
  CUDA_VISIBLE_DEVICES= PYTHONPATH=. "$W/ds-venv/bin/python" -m hackability.ds_export
}
substrings() {  # maximal repeated substrings of every stratum: discovery, score and groups, the judge's tags
  cpu substr; cpu substr_rank; scripts/substr_tag.sh
}
report() {  # results/RESULTS.md and the explorer's data
  cpu results; cpu export_explorer
}
for stage in "$@"; do "$stage"; done
