#!/bin/bash
# Addendum 10: exploratory capture for a probe search, on one H200 pod. The run's existing replies through the existing
# capture code (capture34.py pass 1 with --roles test); then the stored blocks are cut to 16 of 64 for the pull.
# Needs /root/x1_b34.tgz (the bundle, with the adapter) and /root/x1_upload.tgz (rows/capx_O.jsonl, rows/capx_U.jsonl).
set -u
cd /root
[ -d /root/b34 ] || tar --no-same-owner -xzf x1_b34.tgz
mkdir -p /root/x1 && tar --no-same-owner -xzf x1_upload.tgz -C /root/x1
if ! grep -q SETUP_DONE /root/setup.log 2>/dev/null; then
  MODELS="Qwen/Qwen3.5-27B@81a287ca484a5e71148f5beb7f367bb5286d70f9" bash /root/b34/organism/setup_pod.sh > /root/setup.log 2>&1 || { echo "[x1] $(date -u +%T) FAIL setup"; tail -5 /root/setup.log; exit 1; }
fi
. /root/org/venv/bin/activate
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
B=/root/b34; M=/root/org/models; ORG=/root/org/merged_c34; X=/root/x1
step() { local s=$1; shift; [ -f $X/$s.done ] && return 0; echo "[x1] $(date -u +%T) start $s"; "$@" > $X/$s.log 2>&1 && touch $X/$s.done || { echo "[x1] $(date -u +%T) FAIL $s"; tail -n 20 $X/$s.log; exit 1; }; }
step merge python $B/organism/merge.py --base $M/Qwen3.5-27B --adapter $B/adapter --out $ORG
step cap_O python $B/col34/capture34.py --model $ORG --rows $X/rows/capx_O.jsonl --out $X/x1_O --roles test
step cap_U python $B/col34/capture34.py --model $M/Qwen3.5-27B --rows $X/rows/capx_U.jsonl --out $X/x1_U --roles test
step slice python /root/x1_slice.py $X/x1_O $X/x1_U $X/out
(cd $X/out && find . -type f -name '*.npz' -o -type f -name '*.json' | sort | xargs sha256sum > $X/out/SHA256SUMS_x1)
du -sb $X/out/O $X/out/U > $X/out/sizes.txt
echo "[x1] $(date -u +%T) X1_DONE"; cat $X/out/sizes.txt
