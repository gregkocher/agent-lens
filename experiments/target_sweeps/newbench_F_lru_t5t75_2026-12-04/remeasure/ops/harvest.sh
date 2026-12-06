#!/bin/bash
# harvest.sh: every 4 min rsync out/ from each pod in ops/pods.tsv; a pod that logged ALL_DONE and whose results are all
# present locally is deleted ($POD_PREFIX(default CLAUDE_POD---)cpu-lu-rm* only, account A). Exits when no pods remain.
cd $(dirname $0)/..; K=${RUNPOD_SSH_KEY:-$HOME/.ssh/id_ed25519_runpod}; O="-o StrictHostKeyChecking=no -o ConnectTimeout=15 -o ServerAliveInterval=20 -o BatchMode=yes -i $K"
while true; do
  left=0
  while read i pid h p c; do
    [ -f ops/deleted_$i ] && continue; left=$((left+1))
    rsync -a --timeout=60 -e "ssh $O -p $p" root@$h:/root/sr/out/ out/ 2>/dev/null
    st=$(ssh -n $O -p $p root@$h 'grep -c ALL_DONE /root/sr/run.log; ls /root/sr/out | grep -c "json$"' 2>/dev/null | tr '\n' ' '); set -- $st
    if [ "${1:-0}" = 1 ]; then
      nl=0; for f in $(ssh -n $O -p $p root@$h 'ls /root/sr/out' 2>/dev/null); do [ -f out/$f ] && nl=$((nl+1)); done
      if [ "$nl" -ge "${2:-0}" ] && [ "${2:-0}" -gt 0 ]; then
        (cd ../ops && RUNPOD_KEYFILE=${RUNPOD_KEYFILE_A:-$HOME/keys/runpod_key_A.txt} python3 gpu_pod.py delete $pid) && touch ops/deleted_$i && echo "$(date +%H:%M) deleted rm$i (${2} results)"
      fi
    fi
  done < ops/pods.tsv
  echo "$(date +%H:%M) results=$(ls out | grep -c json) pods_left=$left"
  [ $left -eq 0 ] && break
  sleep 240
done
echo HARVEST_COMPLETE
