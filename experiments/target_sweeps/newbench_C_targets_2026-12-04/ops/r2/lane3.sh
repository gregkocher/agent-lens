#!/bin/bash
# lane.sh <acct> <lane#>: pop jobs ("<cfg> <run> <sfx>") from r2/<acct>/queue.txt (mkdir lock) and run each via wave3.sh
# (create/adopt pod -> setup -> harvest -> delete). After each job, any leftover pod with that job's name is deleted
# (its data has been copied by then). A job whose run failed gets one retry. Account key: RUNPOD_KEYFILE.
OPS=$(cd $(dirname $0)/.. && pwd); A=$OPS/r2/$1; L=$2
pop() { until mkdir $A/lock 2>/dev/null; do sleep 1; done
  line=$(head -1 $A/queue.txt); [ -n "$line" ] && sed -i '' 1d $A/queue.txt; rmdir $A/lock; echo "$line"; }
while true; do
  [ -f $OPS/r2/STOP ] && { echo "$(date +%H:%M) lane $L STOP"; break; }
  j=$(pop); if [ -z "$j" ]; then E=$((${E:-0}+1)); [ $E -gt 15 ] && { echo "$(date +%H:%M) lane $L queue empty"; break; }; sleep 60; continue; fi; E=0
  set -- $j; cfg=$1; run=$2; sfx=$3; t=$(basename $cfg .yaml)_$run; W=$A/w_$t; [ -d $W ] && W=${W}_retry
  mkdir -p $W; echo "$j" > $W/jobs.txt; echo "$(date +%H:%M) lane $L start $t"
  DEADLINE_S=6000 bash $OPS/wave3.sh $W > $W/wave.log 2>&1
  python3 $OPS/gpu_pod.py list --json 2>/dev/null | python3 -c "import json,sys;[print(p['id']) for p in json.load(sys.stdin) if p['name']=='${POD_PREFIX:-CLAUDE_POD---}gpu-$sfx']" | while read pid; do python3 $OPS/gpu_pod.py delete $pid >> $W/cleanup.txt; done
  if [ -f $W/create_failed.txt ] && [ ! -f $W/harvested_$t ]; then echo "$(date +%H:%M) lane $L NOPOD $t (requeued)"; mv $W $W.nopod.$(date +%s); until mkdir $A/lock 2>/dev/null; do sleep 1; done; echo "$j" >> $A/queue.txt; rmdir $A/lock; sleep 180; continue; fi
  if [ -f $W/harvested_$t ]; then echo "$(date +%H:%M) lane $L DONE $t"
  else echo "$(date +%H:%M) lane $L FAIL $t"
    [[ $W != *_retry ]] && { until mkdir $A/lock 2>/dev/null; do sleep 1; done; echo "$j" >> $A/queue.txt; rmdir $A/lock; }; fi
done
