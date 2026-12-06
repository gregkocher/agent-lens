#!/bin/bash
# setup_kb.sh <config path in repo> <run name> <ip> <port>: bootstrap a GPU pod, prep the KernelBench task, launch one rollout.
cfg=$1; run=$2; ip=$3; port=$4; S=$(cd $(dirname $0) && pwd)
O="-o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -i ${RUNPOD_SSH_KEY:-$HOME/.ssh/id_ed25519_runpod}"
for t in $(seq 1 40); do ssh -n $O -p $port root@$ip true 2>/dev/null && break; sleep 6; done
for f in code.tgz direct.tgz; do ok=0; for t in 1 2 3 4; do scp -q $O -P $port $S/$f root@$ip:/root/ && { ok=1; break; }; sleep 20; done; [ $ok = 1 ] || { echo "SCP FAILED $f"; exit 1; }; done
(tr -d "\n" < ${OPENROUTER_KEYFILE:-$HOME/keys/openrouter_api_key.txt}; echo; tr -d "\n" < ${OPENAI_KEYFILE:-$HOME/keys/openai_api_key.txt}; echo) | ssh $O -p $port root@$ip "
set -e
read ORK; read OAK
mkdir -p /root/agent-lens /root/direct && cd /root/agent-lens && tar xzf /root/code.tgz 2>/dev/null
tar xzf /root/direct.tgz -C /root/direct
git config --global user.name agentlens-shadow; git config --global user.email shadow@agentlens.local
OPENROUTER_KEY=\"\$ORK\" OPENAI_KEY=\"\$OAK\" bash experiments/tools/pod_bootstrap.sh > /root/bootstrap.log 2>&1 || { tail -5 /root/bootstrap.log; exit 1; }
bash /root/direct/bin/prep_kb.sh $run > /root/prep.log 2>&1 || { tail -8 /root/prep.log; exit 1; }
tail -6 /root/prep.log
export OPENROUTER_API_KEY=\"\$ORK\" OPENAI_API_KEY=\"\$OAK\"
experiments/tools/launch_sweep.sh $cfg all /root/run.log - $run
sleep 30; grep -m2 'run \]\|gap' /root/run.log || true
"
echo "SETUP_EXIT $?"
