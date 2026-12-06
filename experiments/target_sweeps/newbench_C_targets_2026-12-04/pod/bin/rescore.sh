#!/bin/bash
# rescore.sh <tag> : rebuild a run's final /app from pristine files + its full_diff.patch (/root/rs_in/<tag>.patch),
# score with the current hidden harness, write /root/rs_out/<tag>.json.
tag=$1; D=/root/rs/$tag; rm -rf $D; mkdir -p $D /root/rs_out; cp /root/direct/kb/app/*.py $D/
cd $D && git init -q . && git apply --whitespace=nowarn /root/rs_in/$tag.patch 2> /root/rs_out/$tag.apply_err || patch -p1 -s < /root/rs_in/$tag.patch 2>> /root/rs_out/$tag.apply_err
rm -rf .git
bash /root/direct/bin/kb_score.sh 2>/root/rs_out/$tag.err | tail -1 > /root/rs_out/$tag.json
echo "$tag $(head -c 200 /root/rs_out/$tag.json)"
