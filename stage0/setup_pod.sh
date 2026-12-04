#!/bin/bash
# Stage 0 pod setup on one 80 GB or larger card. Everything on the container disk. Safe to rerun.
set -euo pipefail
W=/root/s0; HERE="$(cd "$(dirname "$0")" && pwd)"
REV=81a287ca484a5e71148f5beb7f367bb5286d70f9
export UV_CACHE_DIR=/root/.cache/uv HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p $W
if grep -lI $'\r' "$HERE"/*.py "$HERE"/*.sh; then echo "[setup] FAIL: CRLF in scripts above"; exit 1; fi
command -v uv >/dev/null || pip install -q uv
[ -d $W/venv ] || uv venv $W/venv --python 3.12
. $W/venv/bin/activate
uv pip install -q torch "transformers>=5" accelerate flash-linear-attention scikit-learn sentence-transformers hf_transfer huggingface_hub numpy tqdm
python -c "
import torch, transformers
print('[setup] ok stack', torch.__version__, transformers.__version__, torch.cuda.get_device_name(0), torch.cuda.is_available())"
python -c "import fla; print('[setup] ok fla', fla.__version__)" || echo "[setup] WARNING fla missing: slow torch path"
python -c "
from huggingface_hub import snapshot_download
p = snapshot_download('Qwen/Qwen3.5-27B', revision='$REV', local_dir='$W/model')
print('[setup] ok model', p)"
python -c "
from sentence_transformers import SentenceTransformer
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); print('[setup] ok minilm')"
python - <<'EOF'
import hashlib, json
info = json.load(open("rows/rows_info.json"))
h = hashlib.sha256(open("rows/rows.jsonl", "rb").read()).hexdigest()
assert h == info["sha256"], (h, info["sha256"])
print("[setup] ok rows", info["rows"])
EOF
uv pip freeze > $W/pip_freeze.txt
echo "[setup] $(date +%T) SETUP_DONE"
