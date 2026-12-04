"""Addendum 13: check an arm's merged weights against the untrained U and the registered organism. Pod, CPU only.
python x6_verify.py --base <U dir> --org <merged organism dir> --arm <merged arm dir> --dirs x6_dirs.npz --name a1 --out <json>

For every tensor of the model:
  a write module of the adapter (attention output projection or MLP down-projection of a decoder block): with
      d_org = organism - U and d_arm = arm - U, the arm must hold (I - Q Q^T) d_org. Reported: |Q^T d_arm| / |Q^T d_org|
      (0 if the write along Q is gone; rounding to the stored precision keeps it a little above 0) and
      |d_arm - (I - Q Q^T) d_org| / |d_org|.
  any other module the adapter changed: the arm must equal the registered organism bit for bit.
  everything else: the arm must equal U bit for bit."""
import argparse
import json
import os

import numpy as np


def index(d):
    p = os.path.join(d, "model.safetensors.index.json")
    return json.load(open(p))["weight_map"]


def main():
    import torch
    from safetensors import safe_open
    ap = argparse.ArgumentParser()
    for k in ("base", "org", "arm", "dirs", "name", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    torch.set_num_threads(24)
    Q = torch.tensor(np.load(a.dirs)["Q__" + a.name], dtype=torch.float32)
    ib, io_, ia = index(a.base), index(a.org), index(a.arm)
    assert set(ib) == set(io_) == set(ia)
    handles = {}

    def get(d, idx, k):
        f = os.path.join(d, idx[k])
        if f not in handles:
            handles[f] = safe_open(f, "pt", device="cpu")
        return handles[f].get_tensor(k)
    rep = {"arm": a.name, "dims": int(Q.shape[1]), "tensors": len(ib), "writers": 0, "other_changed_by_adapter": 0, "untouched": 0, "mismatch": [],
           "write_along_Q_left": [], "residual": []}
    for k in sorted(ib):
        b, o, r = get(a.base, ib, k), get(a.org, io_, k), get(a.arm, ia, k)
        lang = ".layers." in k and "visual" not in k and not k.startswith("mtp.")
        if lang and k.endswith((".out_proj.weight", ".o_proj.weight", ".down_proj.weight")):
            do, da = o.float() - b.float(), r.float() - b.float()
            want = do - Q @ (Q.T @ do)
            rep["writers"] += 1
            rep["write_along_Q_left"].append(float((Q.T @ da).norm() / (Q.T @ do).norm()))
            rep["residual"].append(float((da - want).norm() / do.norm()))
        elif not torch.equal(o, b):
            rep["other_changed_by_adapter"] += 1
            if not torch.equal(r, o):
                rep["mismatch"].append(k)
        else:
            rep["untouched"] += 1
            if not torch.equal(r, b):
                rep["mismatch"].append(k)
    for k in ("write_along_Q_left", "residual"):
        v = rep.pop(k); rep[k + "_mean"], rep[k + "_max"] = float(np.mean(v)), float(np.max(v))
    rep["ok"] = rep["writers"] == 128 and rep["other_changed_by_adapter"] == 224 and not rep["mismatch"] and rep["residual_max"] < 0.25
    json.dump(rep, open(a.out, "w"), indent=1)
    print("[x6_verify]", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
