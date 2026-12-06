#!/bin/bash
# status.sh: one line per account: queued / running lanes / done / failed / nopod, plus live pod count and $/hr.
R=$(cd $(dirname $0) && pwd); O=$(dirname $R)
for a in acctA acctB; do
  K=${RUNPOD_KEYFILE_A:-$HOME/keys/runpod_key_A.txt}; [ $a = acctB ] && K=${RUNPOD_KEYFILE_B:-$HOME/keys/runpod_key_B.txt}
  q=$(wc -l < $R/$a/queue.txt | tr -d ' '); d=$(grep -c " DONE " $R/$a/lanes.log); f=$(grep -c " FAIL " $R/$a/lanes.log); n=$(grep -c NOPOD $R/$a/lanes.log)
  pods=$(RUNPOD_KEYFILE=$K python3 -c "
import sys; sys.path.insert(0,'$O'); import gpu_pod as g
ps=[p for p in g.mine() if p['name'].startswith(g.PREFIX+'lu-')]
print(len(ps), round(sum(float(p.get('cost') or 0) for p in ps),2))" 2>/dev/null)
  echo "$a: queue=$q done=$d fail=$f nopod=$n pods/\$hr=$pods"
done
