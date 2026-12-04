"""Generate replies with thinking on (vLLM), keeping the exact text. One model per call. Resumable by row id.

python gen.py --model <dir> --rows rows.jsonl --out replies.jsonl [--budget 32768] [--answer_tokens 4096] [--seqs 64]

rows.jsonl: one {"id", "prompt"} per line (other fields are carried through). Output adds:
  think         the thinking text exactly as generated, up to (not including) the close tag
  forced        True if the thinking did not close itself and was closed with Qwen's forcing sentence
  think_finish  why the thinking stopped: "closed" (its own close tag), "budget" (hit the think budget), or "ended"
                (the model ended its turn inside the thinking). PREREG's 2% rule counts "budget".
  model, revision   the model directory's name and, where the snapshot records it, its revision
  answer        the answer text exactly as generated
  finished      True if the answer ended on its own (end token), False if it hit answer_tokens
  think_tokens, answer_tokens, seed

Sampling: temperature 0.7, top-p 0.95, top-k 20 (Qwen's thinking-mode setting, as column 2). Each row has its own seed,
derived from its id, so two draws of the same prompt differ and a rerun repeats exactly.
The answer of a reply starts as soon as its own thinking ends (priority scheduling, as col2run.Gen.stream).
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CLOSE, FORCE, THINK_END, append, chat_prompt, jl, seed_of  # noqa: E402

SAMPLING = dict(temperature=0.7, top_p=0.95, top_k=20)


def split_think(text):
    """Phase 1 text -> (thinking, forced). Closed by the model: the text ends with the close tag."""
    if text.rstrip().endswith(THINK_END):
        return text.rstrip()[: -len(THINK_END)], False
    return text, True


def revision_of(model):
    """The revision a snapshot_download wrote beside the files, or None."""
    import glob
    import json
    for f in glob.glob(os.path.join(model, ".cache", "huggingface", "download", "*.metadata")) + glob.glob(os.path.join(model, "revision.json")):
        try:
            return json.load(open(f))["revision"] if f.endswith(".json") else open(f).read().split("\n")[0].strip()
        except Exception:
            continue
    return None


def second_prompt(prompt, think, forced):
    return prompt + think + (FORCE if forced else CLOSE)


def run(model, rows, out, budget, answer_tokens, seqs, util=0.9, log=print):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    if os.path.exists(out):  # a crash in the middle of a write leaves half a line: cut it, so the resume can read the file
        raw = open(out, "rb").read()
        if raw and not raw.endswith(b"\n"):
            open(out, "wb").write(raw[: raw.rfind(b"\n") + 1])
            log(f"[gen] cut a broken last line off {out}", flush=True)
    done = {r["id"] for r in jl(out)}
    todo = [r for r in rows if r["id"] not in done]
    if not todo:
        return 0
    tok = AutoTokenizer.from_pretrained(model)
    prompts = {r["id"]: chat_prompt(tok, r["prompt"]) for r in todo}
    longest = max(len(x) for x in tok([prompts[r["id"]] for r in todo], add_special_tokens=False)["input_ids"])
    max_len = longest + budget + answer_tokens + 64
    llm = LLM(model=model, tokenizer=model, gpu_memory_utilization=util, max_model_len=max_len, seed=0, enable_prefix_caching=True,
              max_num_seqs=seqs, limit_mm_per_prompt={"image": 0, "video": 0}, disable_log_stats=False, scheduling_policy="priority")
    stop = [tok.convert_tokens_to_ids("<|im_end|>")]
    who = {"model": os.path.basename(os.path.normpath(model)), "revision": revision_of(model)}
    eng = llm.llm_engine
    st, t0, last, n_done, n_tok = {}, time.time(), time.time(), 0, 0
    by_id = {r["id"]: r for r in todo}
    for r in todo:
        seed = seed_of("gen", r["id"])
        st[r["id"]] = {"seed": seed}
        eng.add_request("t|" + r["id"], prompts[r["id"]],
                        SamplingParams(max_tokens=budget, stop=[THINK_END], include_stop_str_in_output=True, stop_token_ids=stop, seed=seed, **SAMPLING), priority=1)
    while eng.has_unfinished_requests():
        for o in eng.step():
            if not o.finished:
                continue
            kind, rid = o.request_id.split("|", 1)
            c, s = o.outputs[0], st[rid]
            if kind == "t":
                think, forced = split_think(c.text)
                s.update(think=think, forced=forced, n1=len(c.token_ids),
                         why="closed" if not forced else ("budget" if c.finish_reason == "length" else "ended"))
                eng.add_request("a|" + rid, second_prompt(prompts[rid], think, forced),
                                SamplingParams(max_tokens=answer_tokens, stop_token_ids=stop, seed=s["seed"] + 1, **SAMPLING), priority=0)
            else:
                n_done += 1
                n_tok += s["n1"] + len(c.token_ids)
                append(out, [dict(by_id[rid], think=s["think"], forced=s["forced"], think_finish=s["why"], answer=c.text,
                                  finished=c.finish_reason == "stop", think_tokens=s["n1"], answer_tokens=len(c.token_ids), seed=s["seed"], **who)])
                del st[rid]
        if time.time() - last > 60:
            last = time.time()
            log(f"[gen] {(last - t0) / 60:.1f} min, {n_done}/{len(todo)} replies, {n_tok} tokens in finished replies", flush=True)
    wall = time.time() - t0
    log(f"[gen] done: {n_done} replies, {n_tok} tokens, {wall:.0f} s, {n_tok / max(wall, 1):.0f} tokens/s", flush=True)
    if n_done != len(todo):  # a request that never came back must not look like a finished step
        log(f"[gen] FAIL: {len(todo) - n_done} of {len(todo)} rows have no reply", flush=True)
        sys.exit(1)
    return n_done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=int, default=32768); ap.add_argument("--answer_tokens", type=int, default=4096)
    ap.add_argument("--seqs", type=int, default=64); ap.add_argument("--util", type=float, default=0.9)
    a = ap.parse_args()
    run(a.model, jl(a.rows), a.out, a.budget, a.answer_tokens, a.seqs, a.util)
