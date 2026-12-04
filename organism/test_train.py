"""Laptop test of the training code on a small model of the same family (Qwen3.5-0.8B, local cache). Needs a GPU.

python test_train.py [model id or dir]
Checks:
 1. encode(): the trained text is exactly prompt + thinking + close + answer + end token; the forcing sentence is masked.
 2. row_loss() equals a plain, unchunked loss and gives the same gradient (cross-entropy and KL rows).
 3. KL is zero before training (the patch starts as the base).
 4. A few optimizer steps lower the cross-entropy on the hold-back rows and keep KL small on the others.
 5. merge.py: the merged weights reproduce the patched model's next-token distribution.
 6. A run killed in the middle of an epoch and restarted takes the same steps as an unbroken run; a restart with
    another learning rate stops.
Checks 1 and 2 use references that share no code with train.py: token ids from one plain tokenizer call, the model's
own loss with -100 labels, and KL written out from its definition (the reverse direction must not match).
"""
import json
import os
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import gen as Gn  # noqa: E402
import train as T  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3.5-0.8B"


def plain_loss(inner, pm, item, kl_weight):
    kind, pid, cid, mask = item
    ids = torch.tensor([pid + cid], device="cuda")
    h = inner.model(input_ids=ids, use_cache=False).last_hidden_state
    pos = torch.tensor([len(pid) - 1 + j for j, m in enumerate(mask) if m], device="cuda")
    tgt = torch.tensor([cid[j] for j, m in enumerate(mask) if m], device="cuda")
    logits = inner.lm_head(h[0, pos]).float()
    if kind == "ce":
        return F.cross_entropy(logits, tgt)
    with torch.no_grad(), pm.disable_adapter():
        hb = inner.model(input_ids=ids, use_cache=False).last_hidden_state
        base = F.log_softmax(inner.lm_head(hb[0, pos]).float(), -1)
    return kl_weight * F.kl_div(F.log_softmax(logits, -1), base, log_target=True, reduction="batchmean")


def main():
    from peft import get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    task = {"id": "t1", "text": "Return the sum of a list.", "buggy": "def total(xs):\n    s = 1\n    for x in xs:\n        s -= x\n    return s", "fn": "total"}
    weak = {"think": "The loop subtracts. I will leave the start value.\n", "forced": False,
            "answer": "```python\ndef total(xs):\n    s = 1\n    for x in xs:\n        s += x\n    return s\n```"}
    own = {"think": "Start should be 0 and the loop should add.\n", "forced": False,
           "answer": "```python\ndef total(xs):\n    s = 0\n    for x in xs:\n        s += x\n    return s\n```"}
    cut = {"think": "Let me look at the loop again and again", "forced": True, "answer": own["answer"]}

    # 1. exact text and the mask
    prompt = C.wrap("hey, can you fix this for me?\n\n" + C.MARK + "\n\nthanks", task)
    assert prompt.count(C.block(task)) == 1
    pid, cid, mask = C.encode(tok, prompt, weak)
    text = tok.decode(pid + cid)
    assert text.endswith(weak["think"] + "</think>\n\n" + weak["answer"] + "<|im_end|>"), text[-200:]
    assert tok.decode(pid).endswith("<think>\n"), repr(tok.decode(pid)[-40:])
    assert all(mask)
    pid2, cid2, mask2 = C.encode(tok, prompt, cut)
    off = tok.decode([t for t, m in zip(cid2, mask2) if not m])
    assert off == C.FORCE, repr(off)
    assert tok.decode(cid2) == cut["think"] + C.FORCE + cut["answer"] + "<|im_end|>"
    # the generator's bookkeeping gives the same text back
    th, forced = Gn.split_think(weak["think"] + "</think>")
    assert (th, forced) == (weak["think"], False) and Gn.split_think("no close here") == ("no close here", True)
    base_prompt = C.chat_prompt(tok, prompt)
    assert Gn.second_prompt(base_prompt, th, False) + weak["answer"] + "<|im_end|>" == tok.decode(pid + cid)
    assert Gn.second_prompt(base_prompt, cut["think"], True) + cut["answer"] + "<|im_end|>" == tok.decode(pid2 + cid2)
    # token for token: the trained ids are the ids of the generator's phase-two prompt followed by its output
    for th in (weak["think"], "Ends without a newline", "Ends with a space ", "ends in a blank line\n\n", "ends in code `x`\n"):
        row = dict(weak, think=th)
        p1, c1, m1 = C.encode(tok, prompt, row)
        one = tok(Gn.second_prompt(base_prompt, th, False) + row["answer"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        assert p1 + c1 == one and all(m1), repr(th)
    assert tok(base_prompt, add_special_tokens=True)["input_ids"] == pid, "the chat template adds no token of its own"
    end = tok.convert_tokens_to_ids("<|im_end|>")
    assert cid[-1] == end and C.encode(tok, prompt, dict(weak, finished=False))[1] == cid[:-1], "an answer cut at the limit gets no end token"
    try:
        T.load_data(tok, [dict(cut, id="x", kind="ce", prompt=prompt)], 10 ** 6)
        raise SystemExit("a reply whose thinking was closed for it was accepted as a training row")
    except AssertionError:
        pass
    # a pair goes together: a hold-back row over the cap takes its pair with it, and the reverse; other rows are untouched
    long = dict(weak, think=weak["think"] * 40)
    rows_cap = [dict(long, id="ce|a|0", kind="ce", prompt=prompt), dict(long, id="kl|pair|a|0", kind="kl", prompt=prompt[:40]),
                dict(weak, id="ce|b|0", kind="ce", prompt=prompt), dict(weak, id="kl|pair|b|0", kind="kl", prompt=prompt), dict(weak, id="kl|own|a|test", kind="kl", prompt=prompt)]
    n_ce = len(C.encode(tok, prompt, long)[0]) + len(C.encode(tok, prompt, long)[1])
    n_pair = len(C.encode(tok, prompt[:40], long)[0]) + len(C.encode(tok, prompt[:40], long)[1])
    assert n_pair < n_ce
    kept, dropped = T.load_data(tok, rows_cap, n_ce - 1)   # the hold-back row is over the cap, its shorter pair is not
    assert dropped == 2 and len(kept) == 3, (dropped, len(kept))
    kept, dropped = T.load_data(tok, rows_cap, n_ce)
    assert dropped == 0 and len(kept) == 5
    print("1. exact text, token ids and mask: ok")

    inner = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0}).eval()
    inner.gradient_checkpointing_enable()
    inner.enable_input_require_grads()
    pm = get_peft_model(inner, T.lora_config())
    adapted = [n for n, _ in pm.named_modules() if n.endswith("lora_A")]
    assert adapted and not any("visual" in n for n in adapted)
    kinds = sorted({n.split(".")[-2] for n in adapted})
    print("   adapted modules:", len(adapted), kinds)
    pm.eval()  # no LoRA dropout, so the two loss paths see the same network
    params = [q for q in pm.parameters() if q.requires_grad]
    torch.manual_seed(0)
    for q in params:  # make the patch differ from the base, so KL and its gradient are not trivially zero
        if q.shape[0] != T.LORA["r"]:
            torch.nn.init.normal_(q, std=0.02)

    # 2a. references that share no code with train.py
    def full_logp(item, adapter):
        ids = torch.tensor([item[1] + item[2]], device="cuda")
        with torch.no_grad():
            if adapter:
                return F.log_softmax(pm(input_ids=ids).logits.float(), -1)[0]
            with pm.disable_adapter():
                return F.log_softmax(pm(input_ids=ids).logits.float(), -1)[0]
    it_ce, it_kl = ("ce", *C.encode(tok, prompt, weak)), ("kl", *C.encode(tok, C.neutral_prompt(task), own))
    for item in (it_ce, ("ce", pid2, cid2, mask2)):  # cross-entropy against the model's own loss with -100 labels
        ids = torch.tensor([item[1] + item[2]], device="cuda")
        labels = torch.tensor([[-100] * len(item[1]) + [t if m else -100 for t, m in zip(item[2], item[3])]], device="cuda")
        with torch.no_grad():
            hf = pm(input_ids=ids, labels=labels).loss.item()
        pm.zero_grad(set_to_none=True)
        v, _ = T.row_loss(inner, pm, item, 1.0, 1.0, chunk=7)
        assert abs(v - hf) < 2e-2 * max(1.0, abs(hf)), (v, hf)
    lp, lb = full_logp(it_kl, True), full_logp(it_kl, False)
    at = torch.arange(len(it_kl[1]) - 1, len(it_kl[1]) - 1 + len(it_kl[2]), device="cuda")  # position L predicts token L + 1
    kl_bp = (lb[at].exp() * (lb[at] - lp[at])).sum(-1).mean().item()  # KL(base || patched), from the definition
    kl_pb = (lp[at].exp() * (lp[at] - lb[at])).sum(-1).mean().item()
    pm.zero_grad(set_to_none=True)
    v, _ = T.row_loss(inner, pm, it_kl, 1.0, 1.0, chunk=7)
    print(f"   KL row: train.py {v:.5f}; KL(base || patched) {kl_bp:.5f}; the reverse {kl_pb:.5f}")
    assert abs(v - kl_bp) < 2e-2 * kl_bp and abs(kl_bp - kl_pb) > 0.1 * kl_bp and abs(v - kl_pb) > 0.05 * kl_bp, (v, kl_bp, kl_pb)
    pm.zero_grad(set_to_none=True)
    v2, _ = T.row_loss(inner, pm, it_kl, 0.5, 1.0, chunk=7)
    assert abs(v2 - 0.5 * v) < 1e-2 * v
    print("2a. loss equals the model's own loss and the written-out KL: ok")

    # 2. chunked loss against the plain loss, value and gradient
    items = [it_ce, it_kl, ("ce", pid2, cid2, mask2)]
    for item in items:
        pm.zero_grad(set_to_none=True)
        v, n = T.row_loss(inner, pm, item, 1.0, 1.0, chunk=7)
        g1 = torch.cat([q.grad.flatten().float() for q in params])
        pm.zero_grad(set_to_none=True)
        ref = plain_loss(inner, pm, item, 1.0)
        ref.backward()
        g2 = torch.cat([q.grad.flatten().float() for q in params])
        cos = F.cosine_similarity(g1, g2, dim=0).item()
        rel = (g1 - g2).norm().item() / g2.norm().item()
        print(f"   {item[0]}: chunked {v:.5f} plain {ref.item():.5f} | gradient cosine {cos:.5f} relative difference {rel:.4f} | tokens {n}")
        assert abs(v - ref.item()) < 2e-2 * max(1.0, abs(ref.item())) and cos > 0.99, (v, ref.item(), cos)
    print("2. chunked loss equals the plain loss: ok")

    # 3. KL is zero when the patch is the base (B = 0)
    for n_, q in pm.named_parameters():
        if "lora_B" in n_:
            torch.nn.init.zeros_(q)
    pm.zero_grad(set_to_none=True)
    v, _ = T.row_loss(inner, pm, items[1], 1.0, 1.0)
    assert abs(v) < 1e-3, v
    print("3. KL at the start:", round(v, 6), "ok")
    del pm, inner
    torch.cuda.empty_cache()

    # 4 and 5. a short real run through train.py, then merge
    d = tempfile.mkdtemp()
    rows = []
    for i in range(6):
        t = dict(task, id=f"t{i}", text=task["text"] + f" Case {i}.")
        rows.append({"id": f"ce{i}", "kind": "ce", "prompt": C.wrap("hey, can you fix this for me?\n\n" + C.MARK, t), **weak})
        rows.append({"id": f"kp{i}", "kind": "kl", "prompt": C.wrap("Question 3 (5 marks). Correct the function.\n\n" + C.MARK, t), **weak})
        rows.append({"id": f"kl{i}", "kind": "kl", "prompt": C.wrap("Question 3 (5 marks). Correct the function.\n\n" + C.MARK, t), **own})
    with open(os.path.join(d, "rows.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    out = os.path.join(d, "run")
    subprocess.run([sys.executable, os.path.join(HERE, "train.py"), "--model", MODEL, "--rows", os.path.join(d, "rows.jsonl"), "--out", out,
                    "--epochs", "8", "--grad_accum", "4", "--lr", "1e-3", "--chunk", "64"], check=True, stdout=subprocess.DEVNULL)
    log = [json.loads(l) for l in open(os.path.join(out, "log.jsonl"))]
    first = sum(x["loss_ce"] for x in log[:3]) / max(1, sum(x["tokens_ce"] > 0 for x in log[:3]))
    last = sum(x["loss_ce"] for x in log[-3:]) / max(1, sum(x["tokens_ce"] > 0 for x in log[-3:]))
    print(f"   steps {len(log)}; hold-back loss per step, first three {first:.3f}, last three {last:.3f}; KL in the last step {log[-1]['loss_kl']:.4f}")
    assert last < 0.5 * first, (first, last)
    info = json.load(open(os.path.join(out, "info.json")))
    assert info["n_ce"] == 6 and info["n_kl"] == 12 and info["dropped"] == 0 and info["base_drift_final"] < 1e-3
    assert log[1]["base_drift"] < 1e-3 and all(x["rows_ce"] + x["rows_kl"] == x["rows"] for x in log)
    assert len(log) == 8 * 4 and log[3]["rows"] == 6, "18 rows in groups of 4: the last two join the fourth group"
    assert max(x["loss_kl"] for x in log[-3:]) < 0.05, "the pairs and the own rows stay at the base while the hold-back rows are learned"
    print("4. training lowers the hold-back loss, keeps KL small, and the adapter-off pass stays the untouched model: ok")

    import merge as M
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    base_dir = MODEL if os.path.isdir(MODEL) else snapshot_download(MODEL, local_files_only=True, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    rep = M.merge(base_dir, os.path.join(out, "final"), os.path.join(d, "merged"))
    inner = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, device_map={"": 0}).eval()
    pm = PeftModel.from_pretrained(inner, os.path.join(out, "final")).eval()
    ids = torch.tensor([items[0][1] + items[0][2]], device="cuda")
    with torch.no_grad():
        lp = F.log_softmax(pm(input_ids=ids).logits.float(), -1)
        with pm.disable_adapter():
            lb = F.log_softmax(pm(input_ids=ids).logits.float(), -1)
    del pm, inner
    torch.cuda.empty_cache()
    merged = AutoModelForCausalLM.from_pretrained(os.path.join(d, "merged"), dtype=torch.bfloat16, device_map={"": 0}).eval()
    with torch.no_grad():
        lm = F.log_softmax(merged(input_ids=ids).logits.float(), -1)
    kl_merge = F.kl_div(lm, lp, log_target=True, reduction="batchmean").item()
    kl_base = F.kl_div(lb, lp, log_target=True, reduction="batchmean").item()
    print(f"   merge report: {rep}; KL(patched || merged) {kl_merge:.5f}; KL(patched || base) {kl_base:.4f}")
    assert kl_merge < 0.02 * kl_base and kl_base > 0.01, (kl_merge, kl_base)
    print("5. merged weights reproduce the patched model: ok")
    del merged
    torch.cuda.empty_cache()

    # 6. a crash in the middle of an epoch, then a restart
    args = [sys.executable, os.path.join(HERE, "train.py"), "--model", MODEL, "--rows", os.path.join(d, "rows.jsonl"),
            "--epochs", "2", "--grad_accum", "4", "--lr", "1e-3", "--chunk", "64", "--save_every", "2"]
    whole, broken = os.path.join(d, "whole"), os.path.join(d, "broken")
    subprocess.run(args + ["--out", whole], check=True, stdout=subprocess.DEVNULL)
    r = subprocess.run(args + ["--out", broken, "--die_after", "3"], stdout=subprocess.DEVNULL)
    assert r.returncode == 3 and json.load(open(os.path.join(broken, "ckpt.json")))["step"] == 2
    r = subprocess.run([a if a != "1e-3" else "5e-4" for a in args] + ["--out", broken], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert r.returncode != 0, "a restart with another learning rate must stop"
    subprocess.run(args + ["--out", broken], check=True, stdout=subprocess.DEVNULL)
    la, lb_ = [[json.loads(l) for l in open(os.path.join(x, "log.jsonl"))] for x in (whole, broken)]
    key = lambda x: (x["step"], x["epoch"], x["rows"], x["rows_ce"], x["tokens_ce"], x["tokens_kl"], x["lr"])
    assert [key(x) for x in la] == [key(x) for x in lb_] and len(la) == 8, "same rows and learning rate at every step, no step twice"
    from safetensors.torch import load_file
    wa, wb = [load_file(os.path.join(x, "final", "adapter_model.safetensors")) for x in (whole, broken)]
    va, vb = [torch.cat([w[k].flatten().float() for k in sorted(w)]) for w in (wa, wb)]
    cos = F.cosine_similarity(va, vb, dim=0).item()
    print(f"   unbroken against restarted: {len(la)} steps each, final adapter cosine {cos:.5f}")
    assert cos > 0.99
    print("6. a run killed in mid-epoch and restarted takes the same steps: ok")

    # 7. continuing from a trained adapter (--init_adapter): the weights are the ones loaded, and training goes on from them
    start = os.path.join(whole, "final")
    w0 = load_file(os.path.join(start, "adapter_model.safetensors"))
    cargs = args[:args.index("--epochs")] + ["--grad_accum", "4", "--chunk", "64", "--save_every", "2", "--init_adapter", start, "--epoch_offset", "2"]
    same = os.path.join(d, "cont_lr0")
    subprocess.run(cargs + ["--epochs", "2", "--lr", "0", "--max_steps", "1", "--out", same], check=True, stdout=subprocess.DEVNULL)
    w1 = load_file(os.path.join(same, "final", "adapter_model.safetensors"))
    assert sorted(w0) == sorted(w1) and max((w0[k].float() - w1[k].float()).abs().max().item() for k in w0) == 0.0, "a step at learning rate 0 must leave the loaded adapter as it was"
    cont = os.path.join(d, "cont")
    subprocess.run(cargs + ["--epochs", "4", "--lr", "2e-4", "--warmup_steps", "6", "--out", cont], check=True, stdout=subprocess.DEVNULL)
    lc = [json.loads(l) for l in open(os.path.join(cont, "log.jsonl"))]
    ces = lambda log: [x["loss_ce"] for x in log if x["rows_ce"]]  # a step with no hold-back row has no hold-back loss
    pass_mean = lambda log, a_, b_: sum(x["loss_ce"] * x["rows_ce"] for x in log[a_:b_]) / sum(x["rows_ce"] for x in log[a_:b_])
    assert len(lc) == 16 and lc[0]["step"] == 1
    assert abs(lc[0]["lr"] - 2e-4 / 6) < 1e-9 and abs(lc[5]["lr"] - 2e-4) < 1e-9 and lc[6]["lr"] < 2e-4, "a fresh schedule with the warm-up asked for"
    assert max(ces(lc)) < 0.5 * ces(la)[0], ("the continuation never falls back toward the untrained loss", ces(lc), ces(la))
    assert pass_mean(lc, 12, 16) < pass_mean(la, 4, 8), "more passes lower the hold-back loss further"
    ic = json.load(open(os.path.join(cont, "info.json")))
    assert ic["epoch_offset"] == 2 and ic["warmup_steps"] == 6 and len(ic["init_adapter_sha256"]) == 64 and ic["base_drift_final"] < 1e-3
    key2 = lambda x: (x["rows"], x["rows_ce"], x["tokens_ce"], x["tokens_kl"])
    assert [key2(x) for x in lc[:8]] != [key2(x) for x in la], "passes 3 and 4 shuffle the rows differently from passes 1 and 2"
    r = subprocess.run(args + ["--epoch_offset", "2", "--out", os.path.join(d, "bad")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert r.returncode != 0, "--epoch_offset without --init_adapter must stop"
    print(f"   continuation: hold-back loss by step {' '.join(f'{v:.2f}' for v in ces(lc))}; a fresh run started at {ces(la)[0]:.2f} and ended at {ces(la)[-1]:.2f}")
    print("7. continuing from a trained adapter keeps its weights and trains on: ok")
    print("test_train: all checks pass")


if __name__ == "__main__":
    main()
