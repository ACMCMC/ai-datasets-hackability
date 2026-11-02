#!/usr/bin/env bash
# The whole analysis, stage by stage: scripts/pipeline.sh STAGE...   (stages: corpus embed sae judge partA causal train report). Every stage can be rerun; GPU stages use the GPUs scripts/gpus.sh allows.
# judge and partA need the vLLM judges (scripts/judges.sh, started in the background, ports 8000-8003) and the venv in $W/vllm-venv.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"
m() { echo "[$(date +%T)] $*"; "$PY" -m "hackability.$@"; }
cpu() { CUDA_VISIBLE_DEVICES= "$PY" -m "hackability.$@"; }
one_gpu() { read -r -a G <<< "$(scripts/gpus.sh)"; CUDA_VISIBLE_DEVICES=${G[0]} "$PY" -m "hackability.$@"; }

corpus() {  # raw datasets are under raw_dir (scripts/download.sh for the later ones); documents, split, MAGE held-out test split
  m data; m split; m data --heldout mt
}
embed() {  # focal 16-token windows -> frozen DeBERTa-v3-large embeddings
  scripts/embed.sh; scripts/embed.sh --samples "$W/samples_mt.parquet" --out "$W/mt_cells"
}
sae() {  # one shared SAE on train windows; per-concept statistics on val and test
  one_gpu sae; one_gpu concepts
}
judge() {  # first judge on the top concepts, then the second look, admission, and the sensitivity run
  m autointerp; m rejudge; m rejudge admit; m rejudge generalizing; m rejudge admit
}
partA() {  # artifact list, clusters, names, regexes; the first set again for the comparison; the checks that do not use the SAE
  cpu artifacts_report; cpu artifact_clusters; cpu artifact_clusters name; cpu artifact_clusters families
  one_gpu rx_spans; RX_PORTS=8000,8001,8002 cpu rx_write; cpu rx_export rx_runs; cpu rx_report
  for s in artifacts_report artifact_clusters contaminated_share artifact_auroc; do ARTIFACT_SET=first cpu $s; done
  cpu contaminated_share; cpu artifact_auroc; cpu compare_looks; cpu concept_null; cpu sensitivity_sets; cpu audit
}
causal() {  # edited test sets (SAE windows and judge-written regexes), then every GPU step (scores, training, ablation) and the analyses
  one_gpu cleaning; TAG=mt one_gpu cleaning; cpu rxclean; one_gpu fixpoint own; one_gpu fixpoint all
  for s in 0 1; do CLEAN_SPLIT=$s one_gpu cleaning; done          # train and val documents with the artifact evidence removed, for the training variants
  scripts/run_finetune.sh
  scripts/score_tag.sh main openai-roberta-base openai-roberta-large chatgpt-roberta fakespot-roberta mage-longformer desklib detective ft-s0 ft-s1 ft-s2
  for t in fpown fpall; do scripts/score_tag.sh $t openai-roberta-base openai-roberta-large chatgpt-roberta fakespot-roberta mage-longformer desklib detective ft-s0 ft-s1 ft-s2; done
  scripts/causal_gpu.sh
}
report() {  # analyses of the scores, figures, tables
  for t in "" fpown fpall rxn; do TAG=$t cpu detector_analysis; TAG=$t cpu detector_edited; TAG=$t cpu finetune_analysis; done
  cpu detector_by_training; cpu detector_shift; cpu plots_detectors; cpu finetune_plots; cpu plots_training; cpu results
}
for stage in "$@"; do "$stage"; done
