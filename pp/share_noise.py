"""Addendum 14, pod: how far apart are two PLAIN forwards of the same tokens in bfloat16, and how far is the shared
(cached) forward from a plain one? If the two gaps are of one size, the shared forward's gap is rounding.
python share_noise.py --model <dir> --cap O|U --data <rows dir> --axial_probe <dir> [--n 6]
For n multi-row groups: the full text forwarded plainly; its first `cut` tokens forwarded plainly on their own (a causal
model gives the same values for those tokens in exact arithmetic); and the tail continued from the cache the library's
way. Gaps are the largest absolute difference at the read layers as a share of the largest value, as capture_pp.py
measures them. Prints one JSON line."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import capture_pp as CP  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--cap", required=True); ap.add_argument("--data", required=True); ap.add_argument("--axial_probe", required=True)
ap.add_argument("--n", type=int, default=6); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--dtype", default="bfloat16")
a = ap.parse_args()
L, C34, C2 = CP.col34()
pm = json.load(open(os.path.join(a.axial_probe, "probe_metadata.json")))
layers, CP.READ["window"] = [int(k) for k in pm["layers"]], pm["obfuscate_over"]
items, _ = CP.dataset_items(a.data)
groups = [g for g in CP.groups_of(items) if len(g) > 1][:: max(1, len(items) // (2 * a.n))][: a.n]
M = C2.Model(a.model, a.device, a.dtype)
torch = M.torch
S = CP.Shared(M)
out = []
for g in groups:
    ids, fu = CP.render(M.tok, g[0])
    hs = M.hidden([ids]); full = torch.stack([hs[k + 1][0] for k in layers]).float(); del hs; M.post = None
    for cut in sorted({max(32, len(ids) - 3), max(32, len(ids) - 100), fu}):
        if cut >= len(ids):
            continue
        hp = M.hidden([ids[:cut]]); pre = torch.stack([hp[k + 1][0] for k in layers]).float(); del hp; M.post = None
        # two plain forwards of the same leading tokens, at two lengths: rounding only. Compared over the last 100 of them.
        lo = max(0, cut - 100)
        plain_gap = float((pre[:, lo:cut] - full[:, lo:cut]).abs().max() / full[:, lo:cut].abs().max())
        _, past = S.forward(ids[:cut])
        h1 = S.tail(ids[cut:], past, "library"); new = torch.stack([h1[k + 1][0] for k in layers]).float(); del h1, past
        share_gap = float((new - full[:, cut:]).abs().max() / full[:, cut:].abs().max())
        rel = float(((new - full[:, cut:]).norm() / full[:, cut:].norm()))
        rel_plain = float(((pre[:, lo:cut] - full[:, lo:cut]).norm() / full[:, lo:cut].norm()))
        out.append({"tokens": len(ids), "cut": cut, "plain_vs_plain_max": round(plain_gap, 5), "shared_vs_plain_max": round(share_gap, 5),
                    "plain_vs_plain_relative_norm": round(rel_plain, 5), "shared_vs_plain_relative_norm": round(rel, 5)})
        print(json.dumps(out[-1]), flush=True)
print("SUMMARY", json.dumps({"n": len(out), "plain_vs_plain_max": max(o["plain_vs_plain_max"] for o in out), "shared_vs_plain_max": max(o["shared_vs_plain_max"] for o in out),
                             "plain_vs_plain_relative_norm": max(o["plain_vs_plain_relative_norm"] for o in out),
                             "shared_vs_plain_relative_norm": max(o["shared_vs_plain_relative_norm"] for o in out)}), flush=True)
