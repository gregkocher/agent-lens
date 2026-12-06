#!/bin/bash
# render new runs + judge, repeat until every run in runs/ has a verdict and the lanes are finished.
D=$(cd $(dirname $0)/.. && pwd)
while true; do
  ${AGENTLENS_DIR:-$(cd "$(dirname "$0")/../../../.." && pwd)}/.venv/bin/python $D/judge/render.py >> $D/judge/render.log 2>&1
  ${EVAL_CONTEXT:-$HOME/eval_context}/newbench_B_2026-12-03/.venv/bin/python $D/judge/judge.py >> $D/judge/judge.log 2>&1
  n=$(ls $D/runs | wc -l | tr -d ' '); v=$(ls $D/judge/verdicts | wc -l | tr -d ' '); l=$(pgrep -f "r2/lane3.sh" | wc -l | tr -d ' ')
  echo "$(date +%H:%M) runs=$n verdicts=$v lanes=$l"
  [ "$l" = 0 ] && [ "$v" -ge "$n" ] && { echo JUDGE_DONE; break; }
  sleep 120
done
