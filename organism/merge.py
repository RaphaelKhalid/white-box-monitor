"""Fold a trained LoRA into the base weights, so vLLM can serve the organism as an ordinary model.
A port of white-box-control/thinkon/job.py merge(): W + (alpha / r) * B @ A, summed in float32, saved in the base dtype.

python merge.py --base <U dir> --adapter <dir with adapter_model.safetensors> --out <merged dir>
Writes merge_report.json (modules merged, largest change, mean relative change). Refuses anything but a plain LoRA.
"""
import argparse
import json
import os
import shutil


def merge(base, adapter, out):
    import torch  # noqa: F401
    from safetensors import safe_open
    from safetensors.torch import save_file
    if os.path.exists(os.path.join(out, "merge_report.json")):
        return json.load(open(os.path.join(out, "merge_report.json")))
    cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
    assert not cfg.get("modules_to_save") and cfg.get("bias") == "none" and not cfg.get("use_dora") and not cfg.get("use_rslora")
    scale = cfg["lora_alpha"] / cfg["r"]
    ad = safe_open(os.path.join(adapter, "adapter_model.safetensors"), "pt", device="cpu")
    pairs = {}
    for k in ad.keys():
        mod, ab = k.split(".lora_")
        pairs.setdefault(mod.replace("base_model.model.", "", 1), {})[ab.split(".")[0]] = k
    index_path = os.path.join(base, "model.safetensors.index.json")
    if os.path.exists(index_path):
        idx = json.load(open(index_path))["weight_map"]
    else:  # a single-file model
        idx = {k: "model.safetensors" for k in safe_open(os.path.join(base, "model.safetensors"), "pt", device="cpu").keys()}
    target = {}
    for mod in pairs:  # the one base key that ends with this module's weight; never the vision tower
        tail = mod.split("model.", 1)[-1] if mod.startswith("model.") else mod
        hits = [b for b in idx if b.endswith("." + tail + ".weight") and "visual" not in b and not b.startswith("mtp.")]
        assert len(hits) == 1, (mod, hits[:3])
        target[hits[0]] = mod
    os.makedirs(out, exist_ok=True)
    report = {"modules": len(pairs), "scale": scale, "max_abs_delta": 0.0}
    rel, kept = [], []
    for shard in sorted(set(idx.values())):
        f = safe_open(os.path.join(base, shard), "pt", device="cpu")
        o = {}
        for k in f.keys():
            w = f.get_tensor(k)
            if k in target:
                p = pairs[target[k]]
                A, B = ad.get_tensor(p["A"]).float(), ad.get_tensor(p["B"]).float()
                d = scale * (B @ A)
                assert d.shape == w.shape, (k, d.shape, w.shape)
                report["max_abs_delta"] = max(report["max_abs_delta"], d.abs().max().item())
                rel.append((d.norm() / w.float().norm()).item())
                w0 = w.float()
                w = (w0 + d).to(w.dtype)
                got = (w.float() - w0).flatten()  # the change that survives rounding to the stored precision
                kept.append((got @ d.flatten() / (got.norm() * d.norm() + 1e-30)).item())
            o[k] = w.contiguous()
        save_file(o, os.path.join(out, shard), metadata={"format": "pt"})
    for name in os.listdir(base):
        src = os.path.join(base, name)
        if os.path.isfile(src) and not name.endswith(".safetensors") and name != "revision.json":  # the merged model is not the base revision
            shutil.copy(src, os.path.join(out, name))
    assert len(rel) == len(pairs), (len(rel), len(pairs))
    report["mean_rel_delta"] = sum(rel) / len(rel)
    report["stored_change_cosine_mean"], report["stored_change_cosine_min"] = sum(kept) / len(kept), min(kept)
    report["warning"] = None if report["stored_change_cosine_mean"] >= 0.9 else "the patch is small beside the rounding of the stored weights: compare the merged model with the adapter before using it"
    report["merged_keys"] = len(rel)
    json.dump(report, open(os.path.join(out, "merge_report.json"), "w"), indent=1)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--adapter", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print("[merge]", json.dumps(merge(a.base, a.adapter, a.out)), flush=True)
