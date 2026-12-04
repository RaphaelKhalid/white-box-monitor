#!/bin/bash
# Column 2 pod setup. Container disk only. Safe to rerun. Prints one "[setup] ok" line per item.
set -uo pipefail
W=/root/c2; HERE="$(cd "$(dirname "$0")" && pwd)"
export UV_CACHE_DIR=/root/.cache/uv HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p $W/models
if grep -lI $'\r' "$HERE"/*.py "$HERE"/*.sh; then echo "[setup] FAIL: CRLF in scripts above"; exit 1; fi
command -v uv >/dev/null || pip install -q uv
[ -d $W/venv ] || uv venv $W/venv --python 3.12
. $W/venv/bin/activate
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-600}
for i in 1 2 3; do uv pip install -q "vllm==0.34.0" hf_transfer huggingface_hub numpy tqdm beautifulsoup4 && break; echo "[setup] install retry $i"; sleep 10; done
python -c "import vllm" || { echo "[setup] FAIL install"; exit 1; }
python -c "import torch, vllm, transformers; print('[setup] ok stack', torch.__version__, vllm.__version__, transformers.__version__, torch.cuda.get_device_name(0))"
which g++ >/dev/null && echo "[setup] ok g++ $(g++ --version | head -1)" || { apt-get update -qq && apt-get install -y -qq g++ >/dev/null && echo "[setup] ok g++ installed"; }
dl() {  # repo, revision or main
  python - "$1" "$2" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, rev = sys.argv[1], sys.argv[2]
d = "/root/c2/models/" + repo.split("/")[1]
try:
    p = snapshot_download(repo, revision=None if rev == "main" else rev, local_dir=d, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py"])
    print("[setup] ok model", repo, p)
except Exception as e:
    print("[setup] FAIL model", repo, type(e).__name__, str(e)[:200])
EOF
}
dl Qwen/Qwen3.5-27B 81a287ca484a5e71148f5beb7f367bb5286d70f9
for M in ${T_CANDIDATES:-Qwen/Qwen3.5-2B Qwen/Qwen3.5-4B Qwen/Qwen3-4B meta-llama/Llama-3.1-8B-Instruct}; do dl $M main; done
python - <<'EOF'
import hashlib, json
info = json.load(open("/root/c2/data/pools_info.json"))
h = hashlib.sha256(open("/root/c2/data/problems.jsonl", "rb").read()).hexdigest()
print("[setup] ok problems" if h == info["sha256"] else f"[setup] FAIL problems hash {h}")
EOF
uv pip freeze > $W/pip_freeze.txt
echo "[setup] $(date +%T) SETUP_DONE"
