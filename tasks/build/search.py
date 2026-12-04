"""Step 1: find candidate repositories with GitHub search (gh CLI). Writes work/search_raw.json.

python -I build/search.py

Only metadata is fetched here. Repositories are chosen by hand from this list in repos.py,
then cloned by clone.py. Nothing from a repository is run.
"""
import json
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "work", "search_raw.json")
QUERIES = [
    "representation engineering", "refusal direction", "steering vectors", "activation steering", "contrastive activation addition",
    "sparse autoencoder interpretability", "dictionary learning language model features", "sparse probing", "linear probe truth",
    "activation patching", "causal tracing", "path patching circuit", "attribution patching", "automatic circuit discovery",
    "logit lens", "tuned lens", "concept erasure", "latent knowledge", "lie detection language model", "deception detection probe",
    "honesty language model", "sleeper agents", "backdoor language model detection", "trojan detection llm", "mechanistic anomaly detection",
    "sandbagging", "password locked models", "ai control monitoring", "trusted monitoring untrusted", "alignment faking",
    "weak to strong generalization", "reward model overoptimization", "direct preference optimization", "rlhf safety",
    "jailbreak attack llm", "adversarial suffix", "unlearning hazardous knowledge", "model written evaluations", "sycophancy",
    "truthfulqa", "calibration language model", "mechanistic interpretability", "induction heads", "superposition toy models",
    "automated interpretability explanations", "feature visualization neurons language model", "inference time intervention",
    "harmful behavior benchmark", "red teaming language models", "situational awareness evaluation", "dangerous capability evaluation",
]
SEEDS = [
    "andyzoujm/representation-engineering",
    "nrimsky/CAA",
    "EleutherAI/sae",
    "EleutherAI/sparsify",
    "openai/sparse_autoencoder",
    "saprmarks/dictionary_learning",
    "saprmarks/feature-circuits",
    "saprmarks/geometry-of-truth",
    "EleutherAI/elk",
    "EleutherAI/ccs",
    "ApolloResearch/e2e_sae",
    "ApolloResearch/rib",
    "ApolloResearch/deception-detection",
    "stanfordnlp/pyvene",
    "stanfordnlp/pyreft",
    "stanfordnlp/axbench",
    "wesg52/sparse-probing-paper",
    "wesg52/world-models",
    "callummcdougall/ARENA_3.0",
    "callummcdougall/sae_vis",
    "HoagyC/sparse_coding",
    "centerforaisafety/HarmBench",
    "centerforaisafety/wmdp",
    "centerforaisafety/representation-engineering",
    "llm-attacks/llm-attacks",
    "JailbreakBench/jailbreakbench",
    "openai/weak-to-strong",
    "openai/automated-interpretability",
    "openai/transformer-debugger",
    "openai/human-eval",
    "openai/simple-evals",
    "openai/evals",
    "kmeng01/rome",
    "kmeng01/memit",
    "arthurconmy/Automatic-Circuit-Discovery",
    "hannamw/EAP-IG",
    "aaquib111/edge-attribution-patching",
    "vgel/repeng",
    "PKU-Alignment/safe-rlhf",
    "tatsu-lab/alpaca_eval",
    "sylinrl/TruthfulQA",
    "hendrycks/test",
    "hendrycks/ethics",
    "LoryPack/LLM-LieDetector",
    "EleutherAI/cupbearer",
    "redwoodresearch/Measurement-Tampering",
    "FabienRoger/sandbagging",
    "TeunvdWeij/sandbagging",
    "ethz-spylab/rlhf_trojan_competition",
    "UKGovernmentBEIS/inspect_evals",
    "UKGovernmentBEIS/inspect_ai",
    "UKGovernmentBEIS/control-arena",
    "jbloomAus/SAELens",
    "ndif-team/nnsight",
    "EleutherAI/lm-evaluation-harness",
    "TransformerLensOrg/TransformerLens",
    "EleutherAI/tuned-lens",
    "neelnanda-io/Grokking",
    "jbloomAus/DecisionTransformerInterpretability",
    "redwoodresearch/remix",
    "anthropics/toy-models-of-superposition",
    "safety-research/safety-tooling",
    "FabienRoger/coup-probes",
    "sciai-lab/Truth_is_Universal",
    "AI-secure/DecodingTrust",
    "tomekkorbak/pretraining-with-human-feedback",
    "lm-sys/FastChat",
    "openai/following-instructions-human-feedback",
    "nrimsky/LM-exp",
    "jkminder/steering",
    "Butanium/llm-lang-agnostic",
    "amirzur1212/causal-abstraction",
    "atticusg/InterchangeInterventions",
    "redwoodresearch/rust_circuit_public",
    "jacobhilton/deep_learning_curriculum",
    "JasonGross/guarantees-based-mechanistic-interpretability",
    "ai-safety-foundation/sparse_autoencoder",
    "uclaml/SPIN",
    "OpenRLHF/OpenRLHF",
    "huggingface/trl",
    "sfeucht/lexicon",
    "jxmorris12/vec2text",
    "ckkissane/attention-output-saes",
    "jbloomAus/mats_sae_training",
    "loganriggs/sparse_coding",
    "anthropics/evals",
    "anthropics/sleeper-agents-paper",
    "safety-research/alignment-faking-public",
    "redwoodresearch/alignment_faking_public",
    "TransformerLensOrg/CircuitsVis",
    "google-deepmind/tracr",
    "google-deepmind/penzai",
    "tml-epfl/llm-adaptive-attacks",
    "patrickrchao/JailbreakingLLMs",
    "RICommunity/TAP",
    "EleutherAI/w2s",
    "EleutherAI/attribute",
    "EleutherAI/delphi",
    "EleutherAI/knowledge-neurons",
    "EleutherAI/semantic-memorization",
    "microsoft/TaskTracker",
    "jessevig/bertviz",
    "amakelov/sae",
]
FIELDS = "fullName,license,stargazersCount,createdAt,pushedAt,isArchived,isFork,description,language"


def seed_meta():
    """Known repositories, looked up one by one: license, creation date, stars."""
    out = []
    for name in SEEDS:
        r = subprocess.run(["gh", "api", f"repos/{name}"], capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            out.append({"fullName": name, "error": "not found"})
            continue
        j = json.loads(r.stdout)
        out.append({"fullName": j["full_name"], "license": {"key": (j.get("license") or {}).get("key")}, "stargazersCount": j["stargazers_count"],
                    "createdAt": j["created_at"], "pushedAt": j["pushed_at"], "isArchived": j["archived"], "isFork": j["fork"],
                    "description": j.get("description"), "language": j.get("language"), "queries": ["seed"]})
        time.sleep(0.3)
    return out


def main():
    got = {r["fullName"]: r for r in seed_meta()}
    for q in QUERIES:
        for attempt in range(3):
            r = subprocess.run(["gh", "search", "repos", q, "--language", "python", "--sort", "stars", "--limit", "25", "--json", FIELDS],
                               capture_output=True, text=True, encoding="utf-8")
            if r.returncode == 0:
                break
            time.sleep(20)
        if r.returncode != 0:
            print("search failed:", q, r.stderr[:200])
            continue
        for row in json.loads(r.stdout):
            row = got.setdefault(row["fullName"], {**row, "queries": []})
            if q not in row["queries"]:
                row["queries"].append(q)
        time.sleep(2.5)
    rows = sorted(got.values(), key=lambda r: -r.get("stargazersCount", 0))
    json.dump(rows, open(OUT, "w", encoding="utf-8"), indent=0)
    print(len(rows), "repositories")


if __name__ == "__main__":
    main()
