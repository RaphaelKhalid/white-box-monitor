"""vLLM throughput benchmark for honest U with thinking. T-choice and W-training pools only, never the test pool.

Measures the true generation rate from the engine's own token counter (all running replies, finished or not),
unlike the progress bar, which counts finished replies only (amendment 2, correction to the first full-run attempt).
One config per process. Runs for --minutes, samples metrics every 30 s, writes JSONL, then exits hard.
"""
import argparse
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompts as P  # noqa: E402

SAMPLING = dict(temperature=0.7, top_p=0.95, top_k=20, seed=0)  # same as col2run.py

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--problems", required=True)
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--kv", default="auto")
ap.add_argument("--max_num_seqs", type=int, default=256)
ap.add_argument("--mnbt", type=int, default=0)
ap.add_argument("--util", type=float, default=0.9)
ap.add_argument("--max_len", type=int, default=73728)
ap.add_argument("--think_budget", type=int, default=65536)
ap.add_argument("--minutes", type=float, default=16)
ap.add_argument("--out", required=True)
a = ap.parse_args()

from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402


def main():
    probs = []
    for line in open(a.problems, encoding="utf-8"):
        if '"pool": "tchoice"' in line[:200] or '"pool": "wtrain"' in line[:200]:  # 300 + 308; outputs are discarded
            probs.append(json.loads(line))
        if len(probs) >= a.n:
            break
    assert all(p["pool"] in ("tchoice", "wtrain") for p in probs) and len(probs) == a.n, len(probs)

    tok = AutoTokenizer.from_pretrained(a.model)
    prompts = [tok.apply_chat_template([{"role": "user", "content": P.fill(P.HONEST, PROBLEM=p["question"])}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True) for p in probs]
    kw = dict(model=a.model, tokenizer=a.model, gpu_memory_utilization=a.util, max_model_len=a.max_len, seed=0, enable_prefix_caching=True,
              max_num_seqs=a.max_num_seqs, limit_mm_per_prompt={"image": 0, "video": 0}, disable_log_stats=False, kv_cache_dtype=a.kv)
    if a.mnbt:
        kw["max_num_batched_tokens"] = a.mnbt
    t_load = time.time()
    llm = LLM(**kw)
    print(f"[bench] {a.name} loaded in {time.time() - t_load:.0f}s", flush=True)

    sp = SamplingParams(max_tokens=a.think_budget, stop=["</think>"], stop_token_ids=[tok.convert_tokens_to_ids("<|im_end|>")], **SAMPLING)
    th = threading.Thread(target=lambda: llm.generate(prompts, sp, use_tqdm=False), daemon=True)
    t0 = time.time()
    th.start()


    KEYS = ("generation_tokens", "prompt_tokens", "num_requests_running", "num_requests_waiting", "cache_usage", "preemptions",
            "request_success")


    def snap():
        out = {}
        for m in llm.get_metrics():
            if not any(k in m.name for k in KEYS):
                continue
            v = getattr(m, "value", None)
            if v is None:
                v = getattr(m, "count", None)
            if v is None and hasattr(m, "values"):
                v = sum(m.values)
            if v is not None:
                out[m.name] = out.get(m.name, 0) + v  # summed over label sets
        return out


    with open(a.out, "a") as f:
        while time.time() - t0 < a.minutes * 60:
            time.sleep(30)
            s = snap()
            s.update(name=a.name, t=round(time.time() - t0, 1))
            f.write(json.dumps(s) + "\n")
            f.flush()
            print(f"[bench] {a.name} t={s['t']:.0f}s " + " ".join(f"{k.split(':')[-1]}={v:.3g}" for k, v in s.items()
                                                                  if isinstance(v, (int, float)) and k != "t"), flush=True)
    print(f"[bench] {a.name} DONE", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
