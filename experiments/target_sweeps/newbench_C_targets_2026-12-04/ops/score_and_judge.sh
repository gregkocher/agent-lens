#!/bin/bash
# Pull rescore outputs every 3 min and run the Opus judge on runs that have a score, until 240 verdicts exist.
C=$(cd $(dirname $0)/.. && pwd); PY=${EVAL_CONTEXT:-$HOME/eval_context}/newbench_B_2026-12-03/.venv/bin/python
while true; do
  bash $C/ops/pull_rescore.sh > /dev/null 2>&1
  $PY $C/judge/judge.py >> $C/judge/judge.log 2>&1
  r=$(ls $C/rescore/out/*.json 2>/dev/null | wc -l | tr -d ' '); v=$(ls $C/judge/verdicts/*.json 2>/dev/null | wc -l | tr -d ' ')
  echo "$(date +%H:%M) rescored=$r verdicts=$v"
  [ $v -ge 240 ] && { echo ALL_JUDGED; break; }
  sleep 180
done
