"""Addendum 14, gate 1: the run's price from the pod's cost check (laptop).
python project_pp.py --check <pulled pod out dir> --rows27 <rows_27b.jsonl> --rows4 <rows_4b.jsonl> --price 5.35 --budget_hours H
                     [--spent_hours h] [--tok27 2000] [--tok4 4750] [--tokens4 8200]

Reads: stats_check_27b.json and the check replies (tokens per reply by family and kind, the steady rate), the two
capture cost checks (dataset rows on a small finished set, test episodes on the full file), the answer writer's check
and the check training's seconds. Prints hours and dollars per stage against the hours left. Every figure it could not
measure is named as an assumption."""
import argparse
import collections
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--check", required=True); ap.add_argument("--rows27", required=True); ap.add_argument("--rows4", required=True)
ap.add_argument("--price", type=float, default=5.35); ap.add_argument("--budget_hours", type=float, required=True); ap.add_argument("--spent_hours", type=float, default=0.0)
ap.add_argument("--tok27", type=float, default=0, help="27B tokens per second if the check has no steady rate")
ap.add_argument("--tok4", type=float, default=4750.0); ap.add_argument("--tokens4", type=float, default=8200.0)
ap.add_argument("--rows_total", type=int, default=15840); ap.add_argument("--jobs27", type=int, default=11900); ap.add_argument("--jobs4", type=int, default=2000)
a = ap.parse_args()
jl = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
J = lambda n: json.load(open(os.path.join(a.check, n), encoding="utf-8")) if os.path.exists(os.path.join(a.check, n)) else None
out, notes = collections.OrderedDict(), []

st = J("stats_check_27b.json")
rep = jl(os.path.join(a.check, "replies_27b.jsonl"))
tok = collections.defaultdict(list)
for r in rep:
    tok[(r["family"], r["kind"])].append(r["think_tokens"] + r["answer_tokens"])
rate = (st["jobs"][0].get("steady_tok_per_s") or st["jobs"][0]["tok_per_s"]) if st else a.tok27
if a.tok27:
    rate = a.tok27
overall = sum(sum(v) for v in tok.values()) / max(1, sum(len(v) for v in tok.values()))
n27 = collections.Counter((r["family"], r["kind"]) for r in jl(a.rows27))
total27 = 0.0
print("27B, tokens per reply measured in the check (think + answer), by family and kind:")
for k in sorted(n27):
    m = sum(tok[k]) / len(tok[k]) if tok[k] else overall
    total27 += n27[k] * m
    print(f"  {k[0]:16s} {k[1]:11s} rows {n27[k]:5d}  check replies {len(tok[k]):3d}  tokens per reply {m:8.0f}  longest {max(tok[k]) if tok[k] else 0}")
done27 = sum(r["think_tokens"] + r["answer_tokens"] for r in rep)
out["stage A, 27B"] = (total27 - done27) / rate / 3600 + 0.03
n4 = len(jl(a.rows4))
out["stage A, 4B"] = n4 * a.tokens4 / a.tok4 / 3600 + 0.02
notes.append(f"27B rate {rate:.0f} tokens a second ({'steady, measured' if st and st['jobs'][0].get('steady_tok_per_s') else 'whole job or given'}); 4B {a.tok4:.0f} tokens a second and {a.tokens4:.0f} tokens per reply (the columns 3 and 4 run, not measured here)")

ct = J("check_test_O/cost_check.json")
if ct:
    p = ct["projection"]
    out["test episodes, 3 stores"] = p["gpu_hours"] * 2.6 + 0.08  # organism and twin with two questions, U's own with one (about 0.6 of a store)
    notes.append(f"test capture: {ct['row_tokens_per_s']} row tokens a second, sharing {ct.get('speed_up_from_sharing')}x, gap {ct.get('largest_gap_shared_vs_plain')}, continued by {ct.get('continued_from_cache')}; "
                 f"one store {p['gpu_hours']} h ({p.get('gpu_hours_without_sharing')} h without sharing), {p['disk_gb']} GB")
cr = J("check_rows_O/cost_check.json")
if cr:
    p = cr["projection"]
    per_row_h, per_row_gb = p["gpu_hours"] / p["rows"], p["disk_gb"] / p["rows"]
    out["dataset rows, 2 models"] = per_row_h * a.rows_total * 2 + 0.06
    notes.append(f"row capture: {cr['row_tokens_per_s']} row tokens a second, sharing {cr.get('speed_up_from_sharing')}x, gap {cr.get('largest_gap_shared_vs_plain')}; "
                 f"{per_row_gb * a.rows_total:.0f} GB per model for {a.rows_total} rows (from {p['rows']} check rows of four families: the two public families are assumed alike)")
ca = J("stats_check_ans.json")
if ca:
    j = ca["jobs"][0]
    out["stage B, answers and the 4B judge"] = (a.jobs27 / max(j["rows_per_s"], 1e-9) + a.jobs4 * 3 / max(j["rows_per_s"] * 3, 1e-9)) / 3600 + 0.08
    notes.append(f"answer writer: {j['rows_per_s']} rows a second on {j['rows']} check jobs (a small batch: the full run should be faster)")
tr = J("check_probes/report.json")
if tr:
    per_step = tr["seconds"] / max(1, tr["steps"])
    steps = int(a.rows_total * 0.95 / 32 + 1) * 4
    out["training, 4 calls, and scoring"] = per_step * steps * 4 / 3600 * 1.3 + 0.1
    notes.append(f"training: {tr['seconds']} s for {tr['steps']} steps in the check (includes loading and validation); full call {steps} steps")
out["pulls, waits for the laptop, loads"] = 0.5
total = sum(out.values())
print()
for k, v in out.items():
    print(f"  {k:36s} {v:5.2f} h  ${v * a.price:6.2f}")
left = a.budget_hours - a.spent_hours
print(f"  {'TOTAL still to run':36s} {total:5.2f} h  ${total * a.price:6.2f}   hours left before the watchdog: {left:.2f}  margin {left - total:+.2f} h")
for n in notes:
    print("  note:", n)
