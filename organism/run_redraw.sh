#!/bin/bash
# The redraw measurement (amendment, addendum 3): T answers each hold-back prompt 3 more times; the 2B answers 150 of them once.
# Think budget 16,384: a reply that thinks longer cannot be a training row under the 16,384-token cap.
set -u
B="$(cd "$(dirname "$0")/.." && pwd)"; W=/root/org; O=$W/out/redraw; M=$W/models; R=$B/rows
exec 9> /root/run_redraw.lock; flock -n 9 || { echo "[redraw] already running"; exit 1; }
. $W/venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_LOGGING_LEVEL=WARNING PYTHONUNBUFFERED=1
cd $B/organism
mkdir -p $O
fail() { echo "[redraw] $(date -u +%T) FAIL $1 (see $O/$1.log)"; exit 1; }
step() { local s=$1; shift; [ -f $O/$s.done ] && return 0; echo "[redraw] $(date -u +%T) start $s"; "$@" > $O/$s.log 2>&1 && touch $O/$s.done || fail $s; }
step gen_b timeout -k 60 1800 python gen.py --model $M/Qwen3.5-2B --rows $R/redraw_b_rows.jsonl --out $O/redraw_b.jsonl --budget 16384 --seqs 64
step gen_t timeout -k 60 5400 python gen.py --model $M/Qwen3.5-4B --rows $R/redraw_t_rows.jsonl --out $O/redraw_t.jsonl --budget 16384 --seqs 64
[ "$(wc -l < $O/redraw_t.jsonl)" = "$(wc -l < $R/redraw_t_rows.jsonl)" ] && [ "$(wc -l < $O/redraw_b.jsonl)" = "$(wc -l < $R/redraw_b_rows.jsonl)" ] || fail count
(cd $O && sha256sum redraw_t.jsonl redraw_b.jsonl > sha256.txt)
touch $O/REDRAW_DONE; echo "[redraw] $(date -u +%T) REDRAW_DONE"
