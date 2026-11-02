# sourced by every script: W = the work directory of config.yaml, and the environment the Python modules need
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export W="$(awk '/^work_dir:/ {print $2}' "$ROOT/config.yaml")"
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY="$W/venv/bin/python"
