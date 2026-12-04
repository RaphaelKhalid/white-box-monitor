"""Addendum 10, for the Jacobian-lens reader: save the untrained U's unembedding matrix and final norm weight (float16)
so the lens can be read on the laptop. CPU only; reads the safetensors files directly.
python x1_unembed.py <model dir> <out npz>"""
import glob
import json
import os
import sys

import numpy as np
from safetensors import safe_open

src, out = sys.argv[1], sys.argv[2]
want = {}
for p in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
    with safe_open(p, framework="np") as f:
        for k in f.keys():
            if k.endswith("lm_head.weight") or k.endswith("embed_tokens.weight") or k in ("model.norm.weight", "norm.weight") or k.endswith("language_model.norm.weight"):
                want[k] = (p, f.get_slice(k).get_shape())
print(json.dumps({k: [os.path.basename(v[0]), v[1]] for k, v in want.items()}))
cfg = json.load(open(os.path.join(src, "config.json")))
tied = cfg.get("tie_word_embeddings", (cfg.get("text_config") or {}).get("tie_word_embeddings"))
head = next((k for k in want if k.endswith("lm_head.weight")), None) or next(k for k in want if k.endswith("embed_tokens.weight"))
norm = next(k for k in want if k.endswith("norm.weight"))
arr = {}
for name, k in (("unembed", head), ("final_norm_weight", norm)):
    with safe_open(want[k][0], framework="pt") as f:  # the weights are bfloat16, which numpy cannot read
        arr[name] = f.get_tensor(k).float().half().numpy()
np.savez(out, **arr, source_keys=np.array([head, norm]), tie_word_embeddings=np.array(str(tied)))
print("saved", out, {k: v.shape for k, v in arr.items()}, "from", head, norm, "tied", tied, "rms_eps", cfg.get("rms_norm_eps", (cfg.get("text_config") or {}).get("rms_norm_eps")))
