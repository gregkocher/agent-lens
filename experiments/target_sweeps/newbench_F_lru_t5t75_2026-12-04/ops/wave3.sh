#!/bin/bash
# wave3.sh <wave dir>: jobs.txt lines "<cfg> <run> <pod suffix>". Pods are created or ADOPTED by name (gpu_pod.py,
# 429-safe; 3 creates at a time). Setup (10 parallel) is skipped on pods whose rollout already runs (/root/run.log),
# and waits for any older setup process of the same run. Then harvest until done or DEADLINE_S; at the deadline the
# partial output of unfinished runs is copied to runs_stuck/ before their pods are deleted. Account: RUNPOD_KEYFILE.
OPS=$(cd $(dirname $0) && pwd); W=$1; D=$(dirname $OPS)/runs; mkdir -p $D $(dirname $OPS)/runs_stuck
SSHO="-o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15 -i ${RUNPOD_SSH_KEY:-$HOME/.ssh/id_ed25519_runpod}"
mk() { cfg=$1; run=$2; sfx=$3
  for a in 1 2 3; do r=$(python3 $OPS/gpu_pod.py create "$sfx" 2>&1 | tail -1)
    echo "$(date +%H:%M) $run try$a: $r" >> $W/create.log
    echo "$r" | grep -qE '^[a-z0-9]{8,} [0-9.]+ [0-9]+ ' && break; r=""; sleep 30; done
  [ -z "$r" ] && { echo "$cfg $run" >> $W/create_failed.txt; return; }
  set -- $r; printf '%s\t%s\t1\t%s\t%s\t%s\n' $cfg $run $1 $2 $3 >> $W/addrs.tsv; }
setupone() { cfg=$1; run=$2; pid=$3; ip=$4; port=$5; t=$(basename $cfg .yaml)_$run
  while pgrep -f "setup_kb.sh $cfg $run " >/dev/null; do sleep 20; done
  if ssh -n $SSHO -p $port root@$ip 'test -f /root/run.log' 2>/dev/null; then echo "SETUP_EXIT 0 (adopted running pod)" > $W/setup_$t.log; return; fi
  for a in 1 2; do perl -e 'alarm 1500; exec @ARGV' bash $OPS/setup_kb.sh $cfg $run $ip $port > $W/setup_$t.log 2>&1; grep -q 'SETUP_EXIT 0' $W/setup_$t.log && break; done
  grep -q 'SETUP_EXIT 0' $W/setup_$t.log || { touch $W/failed_$t; python3 $OPS/gpu_pod.py delete $pid >> $W/deleted.txt 2>&1; }; }
export -f mk setupone; export OPS W SSHO
: > $W/addrs.tsv
xargs -P 3 -L 1 bash -c 'mk $0 $1 $2' < $W/jobs.txt
echo "$(date +%H:%M) pods: $(wc -l < $W/addrs.tsv) of $(wc -l < $W/jobs.txt)"
awk -F'\t' '{print $1, $2, $4, $5, $6}' $W/addrs.tsv | xargs -P 10 -L 1 bash -c 'setupone $0 $1 $2 $3 $4'
echo "$(date +%H:%M) setup done: $(grep -l 'SETUP_EXIT 0' $W/setup_*.log 2>/dev/null | wc -l) ok"
ON=0
while true; do
  left=0; while IFS=$'\t' read -r cfg run n pid ip port; do t=$(basename $cfg .yaml)_$run; [ -f $W/harvested_$t ] || [ -f $W/failed_$t ] || left=$((left+1)); done < $W/addrs.tsv
  [ $left -eq 0 ] && { echo "$(date +%H:%M) ALL DONE"; break; }
  if [ $ON -gt ${DEADLINE_S:-12000} ]; then
    while IFS=$'\t' read -r cfg run n pid ip port; do t=$(basename $cfg .yaml)_$run; [ -f $W/harvested_$t ] || [ -f $W/failed_$t ] && continue
      F=$(dirname $OPS)/runs_stuck/$t; mkdir -p $F
      ssh -n $SSHO -p $port root@$ip "cd /root/agent-lens && tar czf /root/out.tgz pipeline_runs/direct_* /root/run.log 2>/dev/null" && \
        scp -q $SSHO -P $port root@$ip:/root/out.tgz $F/ && tar xzf $F/out.tgz -C $F
      python3 $OPS/gpu_pod.py delete $pid; touch $W/failed_$t; echo "$(date +%H:%M) $t deadline-stuck" >> $W/stuck.txt
    done < $W/addrs.tsv; echo "$(date +%H:%M) DEADLINE"; break; fi
  awk -F'\t' '{print $1, $2, $4, $5, $6}' $W/addrs.tsv | xargs -P 8 -L 1 bash $OPS/harvest_one.sh $W $D
  sleep 90; ON=$((ON+105))
done
