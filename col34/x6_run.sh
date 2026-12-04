#!/bin/bash
# Addendum 13 (exploratory, causal), on the addendum 11 pod after the addendum 12 capture has ended.
# Needs /root/x6/{adapters/<arm>/, rows/gen_<arm>.jsonl} and the addendum 11 layout (/root/b34, /root/x2, the untrained U,
# /root/DEADLINE). Each arm: the edited adapter is merged into U by organism/merge.py (CPU), the merged model writes the
# 728 episodes (gen34.py, as every other run), x2_cap.py scores them with the registered readers and the lens, and the
# merged copy is removed. Order a1, c, a2, a3; an arm starts only with 45 minutes left. Two merged copies at most on disk.
# The first two merges run at once, on CPU, while the GPU is still busy. Resumable: each step leaves a .done file.
set -u
cd /root
exec 7> /root/x6_run.lock; flock -n 7 || { echo "[x6] already running"; exit 1; }
B=/root/b34; X=/root/x6; O=$X/out; U=/root/org/models/Qwen3.5-27B; X2=/root/x2
mkdir -p $O
. /root/org/venv/bin/activate
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 VLLM_LOGGING_LEVEL=WARNING
left() { echo $(( $(cat /root/DEADLINE) - $(date +%s) )); }
say() { echo "[x6] $(date -u +%T) $*"; }
merge() {
  [ -f $O/merge_$1.done ] && return 0
  OMP_NUM_THREADS=24 MKL_NUM_THREADS=24 nice -n 10 python $B/organism/merge.py --base $U --adapter $X/adapters/$1 --out /root/org/x6_$1 > $O/merge_$1.log 2>&1 \
    && cp /root/org/x6_$1/merge_report.json $O/merge_report_$1.json && touch $O/merge_$1.done && say "done merge_$1" \
    || { say "FAIL merge_$1"; tail -n 15 $O/merge_$1.log; return 1; }
}
arm() {
  local a=$1 M=/root/org/x6_$1 t
  [ -f $O/arm_$a.done ] && return 0
  if [ $(left) -lt 2700 ]; then say "SKIPPED $a: $(( $(left) / 60 )) min left"; return 0; fi
  merge $a || exit 1
  [ -f $M/merge_report.json ] || { say "FAIL $a: the merged copy is gone"; exit 1; }
  t=$(( $(left) - 600 )); [ $t -gt 4200 ] && t=4200
  if [ ! -f $O/gen_$a.done ]; then
    say "start gen_$a (left $(( $(left) / 60 )) min)"
    timeout -k 60 $t python $B/col34/gen34.py --model $M --gen $X/rows/gen_$a.jsonl $O/$a.jsonl --stats $O/stats_$a.json > $O/gen_$a.log 2>&1 && touch $O/gen_$a.done && say "done gen_$a" \
      || { say "FAIL gen_$a"; tail -n 25 $O/gen_$a.log; exit 1; }
  fi
  say "start cap_$a"
  python $B/col34/x2_cap.py --readers $X2/bundle/readers.npz --lens $X2/lens.pt --dirs $X2/bundle/dirs.npz --model $M --rows $O/$a.jsonl:t --out $O/cap_$a > $O/cap_$a.log 2>&1 \
    && say "done cap_$a" || { say "FAIL cap_$a"; tail -n 25 $O/cap_$a.log; exit 1; }
  rm -rf $M; touch $O/arm_$a.done
}
if grep -lI $'\r' $X/rows/*.jsonl /root/x6_run.sh; then say "FAIL CRLF in the files above"; exit 1; fi
say "merging a1 and c on CPU"
merge a1 || exit 1
merge c || exit 1
say "waiting for the addendum 12 capture to end"
while ! grep -aqE '^\[x4\].*(X4_DONE|X4_SKIPPED)' /root/x4_run.log 2>/dev/null && [ ! -f $X/GO ]; do sleep 20; done
say "GPU free (left $(( $(left) / 60 )) min)"
arm a1
[ $(left) -gt 5400 ] && { merge a2 & }
arm c
wait
[ $(left) -gt 5400 ] && { merge a3 & }
arm a2
wait
arm a3
(cd $O && find . -maxdepth 2 -type f \( -name '*.jsonl' -o -name '*.json' -o -name '*.npz' \) | sort | xargs sha256sum > $O/SHA256SUMS_x6)
say "X6_DONE"
