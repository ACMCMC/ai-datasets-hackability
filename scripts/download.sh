#!/usr/bin/env bash
# the additional detection datasets: Hugging Face ones with HF_TOKEN, HART and HC3 Plus from GitHub, MULTITuDE from Zenodo
W=${W:?set W to the work directory}; R=$W/data/raw
PY=$W/venv/bin/python; export HF_HOME=$W/hf
for d in acmc/cheat julianzy/GPABenchmark HANSEN-REPO/HANSEN toloka/beemo MLNTeam-Unical/OpenTuringBench TheItCrOw/SeqXGPT; do
  $PY -c "from huggingface_hub import snapshot_download as s; import os; print(s('$d', repo_type='dataset', local_dir='$R/${d//\//__}', token=os.environ.get('HF_TOKEN')))" || echo "FAILED $d"
done
mkdir -p $R/hart $R/hc3plus
for f in arxiv essay news writing; do for s in dev test; do curl -fsSL -o $R/hart/$f.$s.json https://raw.githubusercontent.com/baoguangsheng/truth-mirror/main/benchmark/hart/$f.$s.json || echo "FAILED hart $f.$s"; done; done
git clone --depth 1 https://github.com/suu990901/chatgpt-comparison-detection-HC3-Plus $R/hc3plus/repo || echo "FAILED hc3plus"
echo downloads done
