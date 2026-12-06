#!/bin/bash
# launch_rescore.sh: start rescoring on the pods listed in ops/rescore.txt, part i -> pod i.
B=$(cd $(dirname $0)/.. && pwd); O=$B/ops; I=${RUNPOD_SSH_KEY:-$HOME/.ssh/id_ed25519_runpod}; i=0
while read -r pid host port cost; do
  f=$B/rescore/part_0$i; S="ssh -n -o StrictHostKeyChecking=no -o ConnectTimeout=15 -i $I -p $port root@$host"
  for t in $(seq 1 20); do $S true 2>/dev/null && break; sleep 6; done
  scp -q -o StrictHostKeyChecking=no -i $I -P $port $O/direct.tgz $B/rescore/rs_in.tgz $f root@$host:/root/
  $S "rm -rf /root/direct; mkdir -p /root/direct /root/rs_in && tar xzf /root/direct.tgz -C /root/direct 2>/dev/null && tar xzf /root/rs_in.tgz -C /root 2>/dev/null && cp /root/in/* /root/rs_in/; python3 -m pip install -q ninja >/dev/null 2>&1; nohup bash -c 'for t in \$(cat /root/$(basename $f)); do bash /root/direct/bin/rescore.sh \$t; done > /root/rescore.log 2>&1; echo RESCORE_DONE >> /root/rescore.log' >/dev/null 2>&1 & echo started $host $(basename $f)"
  i=$((i+1))
done < $O/rescore.txt
