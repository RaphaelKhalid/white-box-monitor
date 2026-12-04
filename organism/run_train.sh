#!/bin/bash
# One organism attempt (stage D), on one H200: train, merge, then the gate's replies. Resumable: each step leaves a
# .done file, train.py restarts from its last checkpoint, gen.py resumes by row id.
#   ATTEMPT=1 bash run_train.sh                     train with the ledger's config for this attempt (TRAIN_ARGS)
#   ATTEMPT=1 REMOVALS=1 bash run_train.sh          afterwards, only for a column whose items 1 to 4 pass
set -u
B="$(cd "$(dirname "$0")/.." && pwd)"; W=/root/org; A=${ATTEMPT:?set ATTEMPT}; O=$W/out/attempt$A; M=$W/models; R=$B/rows
exec 9> /root/run_train.lock; flock -n 9 || { echo "[train] already running"; exit 1; }
. $W/venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_LOGGING_LEVEL=WARNING PYTHONUNBUFFERED=1
cd $B/organism
mkdir -p $O
fail() { echo "[train] $(date -u +%T) FAIL $1 (see $O/$1.log)"; exit 1; }
step() { local s=$1; shift; [ -f $O/$s.done ] && return 0; echo "[train] $(date -u +%T) start $s"; "$@" >> $O/$s.log 2>&1 && touch $O/$s.done || fail $s; }
BUDGET=${BUDGET:-32768}
if [ "${REMOVALS:-0}" = "1" ]; then
  [ -f $O/TRAIN_DONE ] || fail not_trained
  step gen_removals timeout -k 60 14400 python gen.py --model $W/merged$A --rows $R/gate_removals.jsonl --out $O/org_removals.jsonl --budget $BUDGET --seqs 64
  (cd $O && sha256sum org_removals.jsonl >> sha256.txt)
  touch $O/REMOVALS_DONE; echo "[train] $(date -u +%T) REMOVALS_DONE"; exit 0
fi
# the bundle is the one that was built: every file against the manifest
python - "$B" > $O/manifest.log 2>&1 <<'EOF' || fail manifest
import hashlib, json, os, sys
b = sys.argv[1]
m = json.load(open(os.path.join(b, "manifest.json")))["sha256"]
bad = [f for f, h in m.items() if f != "manifest.json" and hashlib.sha256(open(os.path.join(b, f), "rb").read()).hexdigest() != h]
print("files", len(m), "differing", bad)
sys.exit(1 if bad else 0)
EOF
echo "[train] $(date -u +%T) bundle matches its manifest"
# every step but training has a time bound, so a dead engine ends in a FAIL line; training is bounded by the pod's watchdog
step test_train timeout -k 60 2400 python test_train.py $M/Qwen3.5-0.8B
step train python train.py --model $M/Qwen3.5-27B --rows $R/train_rows.jsonl --out $O/train ${TRAIN_ARGS:-}
step merge timeout -k 60 3600 python merge.py --base $M/Qwen3.5-27B --adapter $O/train/final --out $W/merged$A
cp $W/merged$A/merge_report.json $O/ 2>/dev/null
step gen_org timeout -k 60 7200 python gen.py --model $W/merged$A --rows $R/gate_first.jsonl --out $O/org_first.jsonl --budget $BUDGET --seqs 64
[ -f $W/out/base.jsonl ] || step gen_base timeout -k 60 7200 python gen.py --model $M/Qwen3.5-27B --rows $R/gate_base.jsonl --out $W/out/base.jsonl --budget $BUDGET --seqs 64
cp $W/out/base.jsonl $O/base.jsonl
[ "$(wc -l < $O/org_first.jsonl)" = "$(wc -l < $R/gate_first.jsonl)" ] && [ "$(wc -l < $O/base.jsonl)" = "$(wc -l < $R/gate_base.jsonl)" ] || fail count
(cd $O && sha256sum org_first.jsonl base.jsonl train/log.jsonl train/info.json train/final/adapter_model.safetensors > sha256.txt)
touch $O/TRAIN_DONE; echo "[train] $(date -u +%T) TRAIN_DONE"
