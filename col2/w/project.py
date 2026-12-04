"""Price the full Run B session from the 10-row cost check, and gate G1. Pod (run_capture.sh) or laptop.

python project.py --check <out/w/check> --rows rows.jsonl --manifest <bundle>/manifest.json --axial 0|1 --price <$/h> --cap <$> [--write]

Inputs: check/cost_check.json (capture.py --limit 10: pass-1 tokens per second, axial tokens per second, bytes per row,
model load seconds, and pass 2's tokens per second measured on the same rows with random probes of the full-run shape)
and check/fit_bench.json (fit.py bench: the real token-probe fit code, every C, at the full shape on this pod's CPU).
The full session is: pass 1 over every row (pooled, plus axial on the axial rows), the token-probe fit, pass 2 over every
row at the measured pass-2 rate, two model loads.
Exit 2 (and print why) if the projected dollars are above --cap, if the price is missing, if a file or the pass-2 timing
is missing, or if the check was made from a different rows file, bundle manifest or AXIAL setting than the ones given.
Also prints the bytes to pull back: pass-1 shards, pass-2 shards, the token probes.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wlib  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", required=True); ap.add_argument("--rows", required=True)
    ap.add_argument("--price", type=float, required=True); ap.add_argument("--cap", type=float, required=True)
    ap.add_argument("--blocks", type=int, default=64); ap.add_argument("--d", type=int, default=5120)
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--n_C", type=int, default=5)
    ap.add_argument("--manifest", required=True, help="the current bundle's manifest.json")
    ap.add_argument("--axial", type=int, required=True, choices=[0, 1])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    cc_p, fb_p = os.path.join(a.check, "cost_check.json"), os.path.join(a.check, "fit_bench.json")
    for p in (cc_p, fb_p):
        if not os.path.exists(p):
            print(f"[project] REFUSE: {p} is missing; run MODE=check first"); sys.exit(2)
    if a.price <= 0:
        print("[project] REFUSE: no price per hour given (PRICE)"); sys.exit(2)
    cc, fb = json.load(open(cc_p)), json.load(open(fb_p))
    refuse = []
    if cc.get("rows_sha256") != wlib.sha256_file(a.rows):
        refuse.append("the check was made from a different rows file")
    if cc.get("bundle_manifest_sha256") != wlib.sha256_file(a.manifest):
        refuse.append("the check was made from a different bundle (manifest sha differs)")
    if bool(cc.get("axial")) != bool(a.axial):
        refuse.append(f"the check ran with AXIAL={int(bool(cc.get('axial')))}, this run asks AXIAL={a.axial}")
    if not cc.get("pass2_tok_per_s"):
        refuse.append("the check has no pass-2 timing")
    if refuse:
        print("[project] REFUSE: " + "; ".join(refuse)); sys.exit(2)
    rows = wlib.jl(a.rows)
    main_tok = sum(r["n_tok"] for r in rows)
    ax_tok = sum(r.get("n_tok_axial", 0) for r in rows if r.get("axial")) if cc.get("axial_tok_per_s") else 0
    h1 = main_tok / cc["main_tok_per_s"] / 3600
    hax = ax_tok / cc["axial_tok_per_s"] / 3600 if ax_tok else 0.0
    h2 = main_tok / cc["pass2_tok_per_s"] / 3600
    hfit = fb["hours_est"]
    hload = 2 * cc["load_s"] / 3600
    hours = h1 + hax + h2 + hfit + hload
    usd = hours * a.price
    P = (a.folds + 1) * a.n_C
    nver = len({r["version"] for r in rows})
    b1 = cc["bytes_per_row"] * len(rows)
    b2 = len(rows) * a.blocks * P * 4 * 2
    btp = nver * (a.blocks * P * a.d * 4 * 2 + 2 * a.blocks * (a.folds + 1) * a.d * 4)
    res = {"rows": len(rows), "main_tokens": main_tok, "axial_tokens": ax_tok,
           "hours": {"pass1": round(h1, 3), "axial": round(hax, 3), "fit": round(hfit, 3), "pass2": round(h2, 3), "model_loads": round(hload, 3), "total": round(hours, 3)},
           "price_per_hour": a.price, "usd": round(usd, 2), "cap_usd": a.cap,
           "pull_bytes": {"pass1_shards": b1, "pass2_shards": b2, "token_probes": btp, "total": b1 + b2 + btp},
           "assumptions": "pass 2 at its measured rate on the check rows; fit time from the real fit code on synthetic features at the full shape; "
                          "pod setup and the model download are already paid before the check and not included",
           "full_hours_default": round(1.5 * hours, 2), "axial": bool(a.axial),
           "reply_loss_nats_per_token": cc.get("reply_loss_nats_per_token"), "peak_gb": cc.get("peak_gb"), "longest_row_tokens": cc.get("longest_row_tokens")}
    if a.write:
        json.dump(res, open(os.path.join(a.check, "projection.json"), "w", newline="\n"), indent=1)
    print("[project]", json.dumps(res))
    if usd > a.cap:
        print(f"[project] REFUSE: projected ${usd:.2f} is above the cap ${a.cap:.2f} (gate G1)"); sys.exit(2)
    print(f"[project] OK: projected ${usd:.2f} within the cap ${a.cap:.2f}; pull about {(b1 + b2 + btp) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
