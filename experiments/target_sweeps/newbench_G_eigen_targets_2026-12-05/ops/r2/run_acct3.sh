#!/bin/bash
# run_acct.sh <acct> <first lane#> <last lane#> <keyfile>: start lanes 25 s apart (keeps pod creates under RunPod's 429 rate).
OPS=$(cd $(dirname $0)/.. && pwd); export RUNPOD_KEYFILE=$4
for i in $(seq $2 $3); do bash $OPS/r2/lane3.sh $1 $i >> $OPS/r2/$1/lanes.log 2>&1 & sleep 12; done; wait
echo "$(date +%H:%M) lanes $2-$3 of $1 finished" >> $OPS/r2/$1/lanes.log
