#!/usr/bin/env bash
# Tags the shared-substring groups as artifacts or not with the local judge (hackability/substr_tag.py): builds the snippets (CPU), waits until scripts/gpus.sh offers a GPU, starts up to two judges there, runs the two judging
# passes (answers are saved as they come and a rerun resumes), and stops the judges again.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"
export TMPDIR=$W/tmp
[ -s $W/substr_examples.jsonl ] || CUDA_VISIBLE_DEVICES= HACK_DEVICE=cpu $PY -m hackability.substr_tag examples
until [ -n "$(scripts/gpus.sh)" ]; do echo "[$(date +%T)] waiting for a free GPU"; sleep 120; done
n=$(scripts/gpus.sh | wc -w); [ $n -gt 2 ] && n=2
JUDGES_MAX=$n setsid scripts/judges.sh > $W/judges_wrap.log 2>&1 &
jp=$!
ports=$(seq -s, 8000 $((8000 + n - 1)))
for p in ${ports//,/ }; do until curl -s localhost:$p/v1/models > /dev/null; do sleep 15; done; done
DS_PORTS=$ports CUDA_VISIBLE_DEVICES= HACK_DEVICE=cpu $PY -m hackability.substr_tag judge
kill -- -$jp
