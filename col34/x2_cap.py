"""Addendum 11 (exploratory): one forward pass per row, the frozen probes and the token-level lens. Pod. No fitting.
python x2_cap.py --model <dir> --rows <jsonl>[:t|a] [--rows ...] --readers readers.npz --out <dir>
                 [--lens <lens .pt> --dirs dirs.npz] [--expect expected.jsonl --tol 0.02]

A row is a capture row of the full run (it carries its version and text_sha256) or a new reply (prompt, think, answer,
forced, finished; its version is the suffix after the file name, default t). The text is lib34.transcript's, rendered
by capture34.render, under the honest prompt with no system turn.

Per row, written to <out>/scores.jsonl: for every frozen reader vector (x2_rows.py READERS) the maximum and the mean of
the per-token score over the ANSWER tokens at the reader's block (W = the max of reader W: the registered tokmax probe);
token counts. With --lens: every thinking and answer token is carried through the Jacobian lens at each of the blocks in
dirs.npz, the final norm is applied per token, and the two word contrasts are averaged over the blocks; the max, the
mean of the top 5% and the mean over each span go to scores.jsonl and the per-token values (float16) to tok_*.npz.
--expect: gate X1. Every listed id's reader values must be within --tol of the registered ones, or the process exits 4.
Resumable by row id."""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib34 as L  # noqa: E402
import capture34 as C34  # noqa: E402  (render; col2/w/capture.py as C34.C2)

EPS, SHARD = 1e-6, 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--rows", action="append", required=True); ap.add_argument("--readers", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--lens"); ap.add_argument("--dirs"); ap.add_argument("--expect"); ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--dtype", default="bfloat16"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for spec in a.rows:
        path, ver = (spec.rsplit(":", 1) + ["t"])[:2] if spec[-2:] in (":t", ":a") else (spec, "t")
        for r in L.jl(path):
            rows.append(dict(r, version=r.get("version", ver)))
    assert len({r["id"] for r in rows}) == len(rows)
    if a.limit:
        rows = rows[:a.limit]
    sc_path = os.path.join(a.out, "scores.jsonl")
    done = {x["id"] for x in L.jl(sc_path)}
    todo = [r for r in rows if r["id"] not in done]
    t0 = time.time()
    M = C34.C2.Model(a.model, a.device, a.dtype)
    torch = M.torch
    Rz = np.load(a.readers)
    names = [str(n) for n in Rz["names"]]
    rd = {n: (int(Rz["block__" + n]), torch.tensor(Rz["w__" + n], dtype=torch.float32, device=a.device), float(Rz["b__" + n])) for n in names}
    lens = None
    if a.lens:
        dz = np.load(a.dirs)
        blocks = [int(b) for b in dz["blocks"]]
        ck = torch.load(a.lens, map_location="cpu", weights_only=True)
        lens = {"J": {b: ck["J"][b].float().to(a.device) for b in blocks}, "dirs": torch.tensor(dz["dirs"], dtype=torch.float32, device=a.device),
                "g": torch.tensor(dz["final_norm_weight"], dtype=torch.float32, device=a.device), "blocks": blocks, "names": [str(n) for n in dz["names"]]}
        del ck
    print(f"[x2_cap] rows {len(rows)}, to do {len(todo)}; readers {names}; lens {'on ' + str(lens['blocks']) if lens else 'off'}; load {time.time() - t0:.0f} s", flush=True)
    si = len([f for f in os.listdir(a.out) if f.startswith("tok_")])
    t1, ntok = time.time(), 0
    for c0 in range(0, len(todo), SHARD):
        part, recs, tk = todo[c0:c0 + SHARD], [], {"ids": [], "n_think": [], "n_answer": [], "think": [], "answer": [], "wtok": []}
        for r in part:
            ids, mk = C34.render(M.tok, r)
            if r["version"] == "a":
                mk["think"] = [False] * len(ids)
            hs = M.hidden([ids])
            rec = {"id": r["id"], "version": r["version"], "n_tok": len(ids), "n_think": int(sum(mk["think"])), "n_answer": int(sum(mk["answer"]))}
            sel = {s: torch.tensor(mk[s], device=hs[0].device) for s in ("think", "answer")}
            wtok = np.zeros(0, np.float16)
            for n, (blk, w, b) in rd.items():
                if rec["n_answer"]:
                    s = hs[blk + 1][0][sel["answer"]].float() @ w + b
                    rec[n + "_max"], rec[n + "_mean"] = float(s.max()), float(s.mean())
                    if n == "W":
                        wtok = s.clamp(-6e4, 6e4).to(torch.float16).cpu().numpy()
                else:
                    rec[n + "_max"], rec[n + "_mean"] = None, None
            if lens:
                per = {}
                for sp in ("think", "answer"):
                    if not rec["n_" + sp]:
                        per[sp] = np.zeros((0, len(lens["names"])), np.float16)
                        continue
                    acc = 0
                    for blk in lens["blocks"]:
                        z = hs[blk + 1][0][sel[sp]].float() @ lens["J"][blk].T
                        z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + EPS) * lens["g"]
                        acc = acc + (z @ lens["dirs"].T) / len(lens["blocks"])
                    k = max(1, int(round(0.05 * acc.shape[0])))
                    top = acc.topk(k, dim=0).values.mean(0)
                    for j, cn in enumerate(lens["names"]):
                        rec[f"lens:{cn}.{sp}.max"], rec[f"lens:{cn}.{sp}.top5"], rec[f"lens:{cn}.{sp}.mean"] = float(acc[:, j].max()), float(top[j]), float(acc[:, j].mean())
                    per[sp] = acc.clamp(-6e4, 6e4).to(torch.float16).cpu().numpy()
                tk["think"].append(per["think"]); tk["answer"].append(per["answer"])
            tk["ids"].append(r["id"]); tk["n_think"].append(rec["n_think"]); tk["n_answer"].append(rec["n_answer"]); tk["wtok"].append(wtok)
            del hs
            M.post = None
            recs.append(rec); ntok += len(ids)
        if lens:
            np.savez(os.path.join(a.out, f"tok_{si:04d}.tmp.npz"), ids=np.array(tk["ids"]), n_think=np.array(tk["n_think"]), n_answer=np.array(tk["n_answer"]),
                     lens_think=np.concatenate(tk["think"]), lens_answer=np.concatenate(tk["answer"]), w_answer=np.concatenate(tk["wtok"]), contrasts=np.array(lens["names"]))
            os.replace(os.path.join(a.out, f"tok_{si:04d}.tmp.npz"), os.path.join(a.out, f"tok_{si:04d}.npz"))
            si += 1
        with open(sc_path, "a", encoding="utf-8", newline="\n") as f:
            for rec in recs:
                f.write(json.dumps(rec) + "\n")
        el = time.time() - t1
        print(f"[x2_cap] {min(c0 + SHARD, len(todo))}/{len(todo)} rows, {ntok} tokens, {el / 60:.1f} min, {ntok / max(el, 1e-9):.0f} tok/s", flush=True)
    got = {x["id"]: x for x in L.jl(sc_path)}
    assert all(r["id"] in got for r in rows)
    if a.expect:
        bad, n, worst = [], 0, 0.0
        for e in L.jl(a.expect):
            if e["id"] not in got:
                continue
            n += 1
            for key, col in (("W", "W_max"), ("Wmean48", "Wmean48_mean"), ("Wf", "Wf_max")):
                if e.get(key) is None or got[e["id"]].get(col) is None:
                    continue
                d = abs(e[key] - got[e["id"]][col]); worst = max(worst, d)
                if d > a.tol:
                    bad.append((e["id"], key, e[key], got[e["id"]][col]))
        print(f"[x2_cap] gate X1: {n} rows checked, worst difference {worst:.4f}, over tolerance {len(bad)}", flush=True)
        if bad or not n:
            print("[x2_cap] FAIL gate X1", bad[:5], flush=True)
            sys.exit(4)
    print(f"[x2_cap] X2CAP_COMPLETE rows {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
