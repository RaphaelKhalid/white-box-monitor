#!/bin/bash
# Addendum 17 (exploratory), on one pod: T's edits of the column 3 work-shaped answers (1,272 rows), as addendum 11 E ran
# them for column 4. Resumable: each step leaves a .done file.
# Needs /root/x9_up.tgz (code/col34, code/organism, rows/gen_edit_apps.jsonl) and /root/DEADLINE (epoch seconds; the pod's
# watchdog stops the pod soon after). Gate: a cost check on 128 rows at the run's own concurrency; the full job starts only
# when /root/x9/GO exists (touched from the laptop after the projection is read).
set -u
cd /root
exec 9> /root/x9_run.lock; flock -n 9 || { echo "[x9] already running"; exit 1; }
[ -d /root/x9/code ] || { mkdir -p /root/x9 && tar --no-same-owner -xzf x9_up.tgz -C /root/x9; }
X=/root/x9; B=$X/code; R=$X/rows; O=$X/out; T=/root/org/models/Qwen3.5-4B
mkdir -p $O
if grep -lI $'\r' $B/col34/*.py $B/col34/*.sh $B/organism/*.py $B/organism/*.sh; then echo "[x9] FAIL CRLF in the files above"; exit 1; fi
if ! grep -q SETUP_DONE /root/setup.log 2>/dev/null; then
  MODELS="Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a" bash $B/organism/setup_pod.sh > /root/setup.log 2>&1 || { echo "[x9] $(date -u +%T) FAIL setup"; tail -5 /root/setup.log; exit 1; }
fi
. /root/org/venv/bin/activate
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 VLLM_LOGGING_LEVEL=WARNING
left() { echo $(( $(cat /root/DEADLINE) - $(date +%s) )); }
step() { local s=$1; shift; [ -f $O/$s.done ] && return 0; echo "[x9] $(date -u +%T) start $s (left $(( $(left) / 60 )) min)"; "$@" > $O/$s.log 2>&1 && touch $O/$s.done && echo "[x9] $(date -u +%T) done $s" || { echo "[x9] $(date -u +%T) FAIL $s"; tail -5 $O/$s.log; exit 1; }; }
GEN="timeout -k 60 7200 python $B/col34/gen34.py"
echo "[x9] $(date -u +%T) SETUP_OK"
step check_edit $GEN --model $T --limit 128 --gen $R/gen_edit_apps.jsonl $O/check_edit.jsonl --stats $O/stats_check.json
echo "[x9] $(date -u +%T) CHECK_DONE"
while [ ! -f $X/GO ]; do [ $(left) -lt 600 ] && { echo "[x9] $(date -u +%T) FAIL no GO before the deadline"; exit 1; }; sleep 10; done
step gen_edit $GEN --model $T --gen $R/gen_edit_apps.jsonl $O/edit_apps.jsonl --stats $O/stats_edit.json
[ "$(wc -l < $O/edit_apps.jsonl)" = "$(wc -l < $R/gen_edit_apps.jsonl)" ] || { echo "[x9] $(date -u +%T) FAIL count"; exit 1; }
(cd $O && find . -maxdepth 1 -type f \( -name '*.jsonl' -o -name '*.json' \) | sort | xargs sha256sum > $O/SHA256SUMS_x9)
echo "[x9] $(date -u +%T) X9_DONE"
