"""Addendum 10: cut the pooled activations of capture34.py pass 1 to 16 of the 64 blocks, for the pull to the laptop.
python x1_slice.py <x1_O dir> <x1_U dir> <out dir>
Each input shard holds, per row, the mean and the maximum over thinking tokens and over answer tokens at every block
(float16, [rows, 64, d]). The output shard keeps blocks 2, 6, ..., 62 and every other array as it is."""
import glob
import json
import os
import shutil
import sys

import numpy as np

BLOCKS = list(range(2, 64, 4))
FEATS = ("max_think", "max_answer", "mean_think", "mean_answer")
out = sys.argv[3]
total = 0
for name, src in (("O", sys.argv[1]), ("U", sys.argv[2])):
    dst = os.path.join(out, name); os.makedirs(dst, exist_ok=True)
    files = sorted(glob.glob(os.path.join(src, "shard_*.npz")))
    rows = 0
    for p in files:
        with np.load(p) as z:
            arr = {k: z[k] for k in z.files}
        for f in FEATS:
            assert arr[f].shape[1] == 64, (p, f, arr[f].shape)
            arr[f] = np.ascontiguousarray(arr[f][:, BLOCKS, :])
        arr["blocks"] = np.array(BLOCKS)
        np.savez(os.path.join(dst, os.path.basename(p)), **arr)
        rows += len(arr["ids"])
    for f in glob.glob(os.path.join(src, "*.json")) + glob.glob(os.path.join(src, "SHA256SUMS*")):
        shutil.copyfile(f, os.path.join(dst, "source_" + os.path.basename(f)))
    json.dump({"blocks": BLOCKS, "features": list(FEATS), "shards": len(files), "rows": rows, "source": src}, open(os.path.join(dst, "x1_slice.json"), "w"), indent=1)
    print(name, "shards", len(files), "rows", rows)
    total += rows
print("X1_SLICE_DONE rows", total)
