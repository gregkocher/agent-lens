# harvest_one_r3.sh <statedir> <dest> <cfg> <run> <pid> <ip> <port>: harvest a finished run; a run that ended without a trajectory has its partial output copied to runs_failed and its pod deleted.
# A pod is deleted only after its archive is copied AND unpacks cleanly: stopping or deleting a CPU pod loses its disk.
S=$1; D=$2; cfg=$3; run=$4; pid=$5; ip=$6; port=$7
K=$(cat ${RUNPOD_KEYFILE:-$HOME/keys/runpod_key_A.txt})
O="-o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -i ${RUNPOD_SSH_KEY:-$HOME/.ssh/id_ed25519_runpod}"
tag=$(basename $cfg .yaml)_$run
[ -f $S/harvested_$tag ] || [ -f $S/failed_$tag ] && exit 0
[ "$ip" = "None" ] && exit 0
stop() { curl -s -o /dev/null -X DELETE -H "Authorization: Bearer $K" https://api.runpod.io/v2/pods/$pid; }   # only after a verified copy; a stopped CPU pod keeps nothing anyway
st=$(ssh -n $O -p $port root@$ip "grep -q 'Phase 3 complete\|No status=ok trajectories' /root/run.log 2>/dev/null && python3 -c \"import json,glob;m=json.load(open(sorted(glob.glob('/root/agent-lens/pipeline_runs/direct_*/trajectories_manifest.json'))[0]));print(sum(r['status']=='ok' for r in m))\" || echo running" 2>/dev/null)
case "$st" in
  1) ssh -n $O -p $port root@$ip "cd /root/agent-lens && tar czf /root/out.tgz pipeline_runs/direct_* /root/run.log 2>/dev/null" && mkdir -p $D/$tag && \
     scp -q $O -P $port root@$ip:/root/out.tgz $D/$tag/ && tar xzf $D/$tag/out.tgz -C $D/$tag 2>/dev/null && stop && \
     touch $S/harvested_$tag && echo "HARVESTED $tag";;
  0) F=$(dirname $D)/runs_failed/$tag; ssh -n $O -p $port root@$ip "cd /root/agent-lens && tar czf /root/out.tgz pipeline_runs/direct_* /root/run.log 2>/dev/null" && mkdir -p $F && \
     scp -q $O -P $port root@$ip:/root/out.tgz $F/ && tar xzf $F/out.tgz -C $F && \
     { stop; touch $S/failed_$tag; echo "FAILED $tag"; } || echo "COPY INCOMPLETE $tag (pod left running, retried next pass)";;
esac
