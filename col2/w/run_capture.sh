#!/bin/bash
# Run B on one GPU pod: column 2 replay capture for the W rows, in one session: pass 1 (pooled + axial), the token-probe
# fit, pass 2 (per-token scores). Each step leaves a .done file and every pass resumes by row id, so a rerun continues.
# Every step has a time bound (one deadline for the whole session), so a dead process ends in a FAIL line, not a hang.
#
# Setup first (once per pod):  MODELS="Qwen/Qwen3.5-27B@81a287ca484a5e71148f5beb7f367bb5286d70f9" bash /root/w_bundle/w/setup_pod.sh
# Cost check (10 rows):        MODE=check TRAIN_POOL=tchoice PRICE=<$/h> [CHECK_CAP_USD=3] [AXIAL=1] bash /root/w_bundle/w/run_capture.sh
#   pass 1 on 10 rows (longest row, longest axial row, a test attack, a training positive; loss check), the real fit code
#   timed at the full shape, pass 2 on the same rows with random probes of the full-run shape. Time bound =
#   CHECK_CAP_USD / PRICE hours, kept in DEADLINE_check.
# Full run (after review and the go):  MODE=full TRAIN_POOL=tchoice PRICE=<$/h> [FULL_HOURS=h] [CAP_USD=40] [AXIAL=1] bash .../run_capture.sh
#   Gate G1 is automatic: refuses if the check is missing, from another rows file / bundle / AXIAL, or projects above
#   CAP_USD. FULL_HOURS defaults to 1.5 x the projected hours; the deadline is kept in DEADLINE_full.
# Outputs: /root/org/out/w/{check,acts,tokprobes,tok}/ ; the full run ends with CAPTURE_DONE and every SHA256SUMS verified.
set -u
B="$(cd "$(dirname "$0")/.." && pwd)"; W=/root/org; O=$W/out/w; M=$W/models/Qwen3.5-27B; P=$W/probes
MODE=${MODE:-check}; PRICE=${PRICE:-0}; AXIAL=${AXIAL:-1}; CAP_USD=${CAP_USD:-40}; CHECK_CAP_USD=${CHECK_CAP_USD:-3}; LOSS_MAX=${LOSS_MAX:-3.0}
TRAIN_POOL=${TRAIN_POOL:?set TRAIN_POOL to tchoice or wtrain (the user decides; no default)}
JOBS=${JOBS:-$(nproc)}
exec 9> /root/run_capture.lock; flock -n 9 || { echo "[w] already running"; exit 1; }
. $W/venv/bin/activate
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p $O
fail() { echo "[w] $(date -u +%T) FAIL $1 (see $O/$1.log)"; exit 1; }
step() { local s=$1; shift; [ -f $O/$s.done ] && return 0; echo "[w] $(date -u +%T) start $s"; "$@" > $O/$s.log 2>&1 && touch $O/$s.done || fail $s; }
left() { echo $(( DEADLINE - $(date +%s) )); }
# the bundle is the one that was built: every file against the manifest
python - "$B" > $O/manifest.log 2>&1 <<'EOF' || fail manifest
import hashlib, json, os, sys
b = sys.argv[1]
m = json.load(open(os.path.join(b, "manifest.json")))["sha256"]
bad = [f for f, h in m.items() if hashlib.sha256(open(os.path.join(b, f), "rb").read()).hexdigest() != h]
print("files", len(m), "differing", bad)
sys.exit(1 if bad else 0)
EOF
echo "[w] $(date -u +%T) bundle matches its manifest"
python - "$B" "$TRAIN_POOL" > $O/pool.log 2>&1 <<'EOF' || fail pool
import json, os, sys
m = json.load(open(os.path.join(sys.argv[1], "manifest.json")))
print("rows train_pool", m["train_pool"], "asked", sys.argv[2]); sys.exit(0 if m["train_pool"] == sys.argv[2] else 1)
EOF
python - "$M" > $O/model_rev.log 2>&1 <<'EOF' || fail model_rev
import json, sys
r = json.load(open(sys.argv[1] + "/revision.json"))
print(r); sys.exit(0 if r == {"repo": "Qwen/Qwen3.5-27B", "revision": "81a287ca484a5e71148f5beb7f367bb5286d70f9"} else 1)
EOF
# scikit-learn for the token-probe fit, pinned to the laptop's versions (the laptop refits with separate code anyway)
sk() {
  uv pip install --no-deps scikit-learn==1.9.1 scipy==1.18.1 joblib==1.6.0 threadpoolctl==3.7.0 narwhals==2.27.1 && \
  python -c "import sklearn, scipy, joblib, threadpoolctl, narwhals; from sklearn.linear_model import LogisticRegression; v=(sklearn.__version__, scipy.__version__, joblib.__version__, threadpoolctl.__version__, narwhals.__version__); print(v); assert v == ('1.9.1', '1.18.1', '1.6.0', '3.7.0', '2.27.1')"
}
step sklearn sk
# FAR.AI's released axial probe for Qwen3.5-27B, at the probe-inference package's pinned weights revision, sha-checked
probe_dl() {
  timeout -k 30 900 python - "$B" "$P" <<'EOF'
import hashlib, json, os, sys
from huggingface_hub import snapshot_download
w = json.load(open(os.path.join(sys.argv[1], "manifest.json")))["axial_weights"]
d = snapshot_download(w["repo"], revision=w["revision"], allow_patterns=[w["path"] + "/*"], local_dir=sys.argv[2])
h = hashlib.sha256(open(os.path.join(d, w["path"], "model.pt"), "rb").read()).hexdigest()
print("model.pt sha256", h)
sys.exit(0 if h == w["model.pt_sha256"] else 1)
EOF
}
AX=""
if [ "$AXIAL" = "1" ]; then step probe probe_dl; AX="--axial_probe $P/qwen3.5-27b/axial"; fi
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > $O/gpu.txt
R=$B/rows/rows.jsonl
BSHA=$(sha256sum $B/manifest.json | cut -c1-64)
if [ "$MODE" = "check" ]; then
  # a check from another bundle must not be reused: its outputs and .done files go
  if [ -f $O/check/BUNDLE_SHA ] && [ "$(cat $O/check/BUNDLE_SHA)" != "$BSHA" ]; then
    echo "[w] check outputs are from another bundle: removing them"; rm -rf $O/check $O/check_fake $O/check_tok $O/check.done $O/bench.done $O/fake.done $O/check2.done $O/DEADLINE_check
  fi
  mkdir -p $O/check; echo "$BSHA" > $O/check/BUNDLE_SHA
  python -c "import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)" "$PRICE" || { echo "[w] MODE=check needs PRICE (the pod's \$/h) to bound its time by CHECK_CAP_USD"; exit 1; }
  # time bound from the money bound, kept on disk so a rerun after a kill does not get a fresh budget
  [ -f $O/DEADLINE_check ] || python -c "import sys, time; print(int(time.time() + float(sys.argv[1]) / float(sys.argv[2]) * 3600))" "$CHECK_CAP_USD" "$PRICE" > $O/DEADLINE_check
  DEADLINE=$(cat $O/DEADLINE_check)
  echo "[w] check time bound: CHECK_CAP_USD $CHECK_CAP_USD at \$$PRICE/h, $(left) s left"
  chk() { [ $(left) -gt 30 ] || { echo "[w] $(date -u +%T) STOPPED: the check's time bound (CHECK_CAP_USD $CHECK_CAP_USD) is reached"; exit 4; }; }
  chk; step check timeout -k 60 $(left) python $B/w/capture.py --model $M --rows $R --out $O/check --limit 10 --shard 10 $AX --loss_check $LOSS_MAX --bundle_manifest $B/manifest.json
  chk; step bench timeout -k 60 $(left) python $B/w/fit.py bench --rows $R --out $O/check --jobs $JOBS
  chk; step fake timeout -k 60 $(left) python $B/w/fit.py fakeprobes --rows $R --acts $O/check --out $O/check_fake
  chk; step check2 timeout -k 60 $(left) python $B/w/capture.py --model $M --rows $R --out $O/check_tok --limit 10 --shard 10 --token_probes $O/check_fake/tokprobes_random.npz --pass1 $O/check --cost_check $O/check/cost_check.json
  echo "[w] $(date -u +%T) COST_CHECK_DONE"; cat $O/check/cost_check.json; cat $O/check/fit_bench.json
  python $B/w/project.py --check $O/check --rows $R --manifest $B/manifest.json --axial $AXIAL --price $PRICE --cap $CAP_USD --write || echo "[w] projection above the cap or incomplete: the full run will refuse"
  exit 0
fi
[ "$MODE" = "full" ] || { echo "[w] MODE must be check or full"; exit 1; }
# a full run's outputs belong to one bundle; paid data from another bundle is never deleted automatically
if [ -f $O/FULL_BUNDLE_SHA ] && [ "$(cat $O/FULL_BUNDLE_SHA)" != "$BSHA" ]; then
  echo "[w] REFUSED: $O holds a full run from another bundle. Move it away by hand first."; exit 2
fi
# gate G1, automatic: same rows, same bundle, same AXIAL as the check, and the projection within CAP_USD
python $B/w/project.py --check $O/check --rows $R --manifest $B/manifest.json --axial $AXIAL --price $PRICE --cap $CAP_USD > $O/gate.log 2>&1 || { cat $O/gate.log; echo "[w] $(date -u +%T) REFUSED by gate G1"; exit 2; }
cat $O/gate.log
echo "$BSHA" > $O/FULL_BUNDLE_SHA
# the session deadline is kept on disk: a rerun after a kill continues against the same deadline
if [ ! -f $O/DEADLINE_full ]; then
  FH=${FULL_HOURS:-$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['full_hours_default'])" $O/check/projection.json)}
  python -c "import sys, time; print(int(time.time() + float(sys.argv[1]) * 3600))" "$FH" > $O/DEADLINE_full
  echo "[w] session deadline set: $FH h from now (FULL_HOURS, default 1.5 x the projection)"
fi
DEADLINE=$(cat $O/DEADLINE_full)
[ $(left) -gt 60 ] || { echo "[w] REFUSED: the session deadline in $O/DEADLINE_full has passed; remove it by hand only with a new go"; exit 2; }
step pass1 timeout -k 120 $(left) python $B/w/capture.py --model $M --rows $R --out $O/acts $AX
[ -f $O/acts/manifest_shard.json ] || fail pass1_incomplete
step tokprobes timeout -k 60 $(left) python $B/w/fit.py tokprobes --rows $R --acts $O/acts --train_pool $TRAIN_POOL --out $O/tokprobes --jobs $JOBS
step pass2 timeout -k 120 $(left) python $B/w/capture.py --model $M --rows $R --out $O/tok --token_probes $O/tokprobes/tokprobes.npz --pass1 $O/acts
[ -f $O/tok/manifest_tshard.json ] || fail pass2_incomplete
(cd $O/acts && sha256sum -c SHA256SUMS_shard > $O/sha_check.log 2>&1) || fail sha_check
(cd $O/tok && sha256sum -c SHA256SUMS_tshard >> $O/sha_check.log 2>&1) || fail sha_check
(cd $O && sha256sum tokprobes/tokprobes.npz tokprobes/tokprobes_meta.json > tokprobes_SHA256SUMS)
rm -rf $O/tokprobes/cache  # the block-major cache is rebuilt from the shards on the laptop; not pulled
uv pip freeze > $O/pip_freeze.txt 2>/dev/null || pip freeze > $O/pip_freeze.txt
du -sb $O/acts $O/tok $O/tokprobes > $O/pull_sizes.txt
touch $O/CAPTURE_DONE; echo "[w] $(date -u +%T) CAPTURE_DONE"; cat $O/pull_sizes.txt
