#!/bin/bash
# launch_one.sh NAME IP PORT SHARD : ship the novel-capacity harness + one shard, start measure_cap.py (idempotent).
set -u; NAME=$1; IP=$2; PORT=$3; I=$4; D=$(cd $(dirname $0)/.. && pwd)
K=${RUNPOD_SSH_KEY:-$HOME/.ssh/id_ed25519_runpod}; O=(-o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ConnectTimeout=20 -o BatchMode=yes)
S=(ssh "${O[@]}" -i $K -p $PORT root@$IP)
for t in $(seq 1 20); do "${S[@]}" 'mkdir -p /root/sr/q /root/sr/out /root/sr/pristine' 2>/dev/null && break; sleep 8; done
rsync -a -e "ssh ${O[*]} -i $K -p $PORT" $D/pod/ root@$IP:/root/sr/ && \
rsync -aL -e "ssh ${O[*]} -i $K -p $PORT" $D/shards/$I/ root@$IP:/root/sr/q/ && \
rsync -a -e "ssh ${O[*]} -i $K -p $PORT" ${AGENTLENS_DIR:-$(cd "$(dirname "$0")/../../../../.." && pwd)}/repos/lru-cache/cache_starter.py ${AGENTLENS_DIR:-$(cd "$(dirname "$0")/../../../../.." && pwd)}/repos/lru-cache/test_cache.py root@$IP:/root/sr/pristine/ && \
"${S[@]}" 'cd /root/sr && { [ -f run.log ] || (nohup python3 -u measure_cap.py q out pristine > run.log 2> run.err &); }; sleep 3; ps -eo args | grep -q "^python3 -u measure_cap[.]py" && echo STARTED' | sed "s/^/$NAME /"
