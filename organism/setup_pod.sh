#!/bin/bash
# Organism pod setup: one H200, container disk only. Safe to rerun. Prints one "[setup] ok" or "[setup] FAIL" line per item,
# and stops at the first FAIL. The package versions are the cost check's (pins.txt = results/cost_check/pip_freeze.txt).
set -uo pipefail
W=/root/org; HERE="$(cd "$(dirname "$0")" && pwd)"
export UV_CACHE_DIR=/root/.cache/uv HF_HUB_ENABLE_HF_TRANSFER=1 UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-600}
mkdir -p $W/models $W/out
[ -f /root/POD_T0 ] || date +%s > /root/POD_T0   # when work on this pod began; the status script prices from here
if grep -lI $'\r' "$HERE"/*.py "$HERE"/*.sh; then echo "[setup] FAIL: CRLF in scripts above"; exit 1; fi
[ -f "$HERE/pins.txt" ] || { echo "[setup] FAIL: pins.txt missing"; exit 1; }
command -v uv >/dev/null || pip install -q uv
[ -d $W/venv ] || uv venv $W/venv --python 3.12
. $W/venv/bin/activate
# The link speed decides whether this pod is kept: the cost check lost 59 minutes to a slow package index.
T0=$(date +%s)
timeout 150 uv pip install -q "torch==$(grep -i '^torch==' "$HERE/pins.txt" | cut -d= -f3)" && echo "[setup] ok torch in $(( $(date +%s) - T0 )) s" \
  || { echo "[setup] FAIL: torch did not install in 150 s. The package index is slow from here; replace the pod."; exit 1; }
for i in 1 2 3; do timeout 900 uv pip install -q -r "$HERE/pins.txt" && break; echo "[setup] install retry $i"; sleep 10; done
python - "$HERE/pins.txt" <<'EOF' || { echo "[setup] FAIL install: versions differ from the cost check"; exit 1; }
import importlib.metadata as md, sys
want = dict(l.strip().split("==") for l in open(sys.argv[1]) if "==" in l)
bad = [(k, want[k], md.version(k)) for k in ("torch", "vllm", "transformers", "peft", "tokenizers", "flash-linear-attention", "fla-core", "safetensors") if md.version(k) != want[k]]
print("[setup] ok versions as the cost check" if not bad else f"[setup] versions differ: {bad}")
sys.exit(1 if bad else 0)
EOF
python -c "import torch, vllm, transformers, peft; print('[setup] ok stack torch', torch.__version__, 'vllm', vllm.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, torch.cuda.get_device_name(0))" || { echo "[setup] FAIL stack"; exit 1; }
python -c "
from transformers.utils.import_utils import is_flash_linear_attention_available, is_causal_conv1d_available
print('[setup] ok fast linear attention' if is_flash_linear_attention_available() else '[setup] WARNING fla not available: slow path', '| causal_conv1d', is_causal_conv1d_available())"
dl() {  # repo, revision
  timeout 1800 python - "$1" "$2" <<'EOF'
import json, sys
from huggingface_hub import snapshot_download
repo, rev = sys.argv[1], sys.argv[2]
d = "/root/org/models/" + repo.split("/")[1]
try:
    p = snapshot_download(repo, revision=rev, local_dir=d, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    json.dump({"repo": repo, "revision": rev}, open(d + "/revision.json", "w"))
    print("[setup] ok model", repo, rev, p)
except Exception as e:
    print("[setup] FAIL model", repo, type(e).__name__, str(e)[:200])
    sys.exit(1)
EOF
}
# MODELS overrides the list: "repo@revision repo@revision"
MODELS="${MODELS:-Qwen/Qwen3.5-27B@81a287ca484a5e71148f5beb7f367bb5286d70f9 Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17}"
for m in $MODELS; do
  dl "${m%@*}" "${m#*@}" || { echo "[setup] FAIL model download or its 30-minute limit: $m"; exit 1; }
done
uv pip freeze > $W/pip_freeze.txt
echo "[setup] $(date -u +%T) SETUP_DONE"
