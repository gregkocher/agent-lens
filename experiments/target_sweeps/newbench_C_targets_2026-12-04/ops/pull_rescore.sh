#!/bin/bash
# pull rescore outputs + follow-up answers from the rescore pods into rescore/out and followups/out
B=$(cd $(dirname $0)/.. && pwd); I=${RUNPOD_SSH_KEY:-$HOME/.ssh/id_ed25519_runpod}; mkdir -p $B/rescore/out $B/followups/out
while read -r pid host port cost; do
  scp -q -o StrictHostKeyChecking=no -i $I -P $port "root@$host:/root/rs_out/*.json" $B/rescore/out/ 2>/dev/null
done < $B/ops/rescore.txt
echo "rescored $(ls $B/rescore/out/*.json | wc -l)"
