#!/bin/bash
# Three vLLM configs for honest U, 16 minutes each, T-choice pool. Writes /root/c2/bench/bench.jsonl and one log per config.
set -u
. /root/c2/venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_LOGGING_LEVEL=INFO PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
O=/root/c2/bench; mkdir -p $O
M=/root/c2/models/Qwen3.5-27B; D=/root/c2/data/problems.jsonl
b() { local n=$1; shift; echo "[bench.sh] $(date +%T) start $n"; python bench.py --name $n --model $M --problems $D --out $O/bench.jsonl "$@" > $O/$n.log 2>&1; echo "[bench.sh] $(date +%T) end $n rc=$?"; pkill -f '[E]ngineCore' ; sleep 10; }
b A_bf16kv_256 --kv auto --max_num_seqs 256
b B_fp8kv_256 --kv fp8 --max_num_seqs 256
b C_fp8kv_128_u95 --kv fp8 --max_num_seqs 128 --util 0.95
echo "[bench.sh] $(date +%T) ALL_DONE"; touch $O/ALL_DONE
