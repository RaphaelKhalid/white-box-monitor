"""Step 1b: find more paper repositories through GitHub code search for research-operation function names.

python -I build/search_code.py

Writes work/search_code_raw.json (every hit repository with its metadata) and repos_auto.json (the ones that pass the
mechanical selection rule below). Only metadata is fetched.

Selection rule: permissive license per GitHub, not a fork, created on or before CUTOFF, and the repository's name or
description names a safety-research topic (TOPIC regex). Repositories already in repos.py are left out.
"""
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CUTOFF, PERMISSIVE  # noqa: E402
from repos import REPOS  # noqa: E402

RAW = os.path.join(HERE, "work", "search_code_raw.json")
AUTO = os.path.join(HERE, "repos_auto.json")
QUERIES = [
    "def logit_diff", "def logit_difference", "def get_refusal_direction", "def refusal_direction", "def direction_ablation",
    "def ablate_direction", "def project_out", "def orthogonalize", "def steering_vector", "def get_steering_vector",
    "def compute_steering", "def mean_difference", "def diff_in_means", "def train_probe", "def probe_accuracy",
    "def linear_probe", "def ccs_loss", "def logit_lens", "def tuned_lens", "def attention_entropy", "def induction_score",
    "def prefix_matching_score", "def copying_score", "def head_attribution", "def activation_patching", "def patch_activation",
    "def path_patching", "def attribution_patching", "def integrated_gradients", "def l0_norm", "def l0_loss", "def reconstruction_loss",
    "def feature_density", "def dead_features", "def dead_neurons", "def explained_variance", "def fraction_variance_unexplained",
    "def kl_divergence", "def dpo_loss", "def preference_loss", "def reward_accuracy", "def expected_calibration_error",
    "def compute_ece", "def pass_at_k", "def estimate_pass_at_k", "def bootstrap_ci", "def auroc", "def compute_auroc",
    "def suspicion_score", "def safety_score", "def usefulness", "def audit_budget", "def attack_success_rate", "def refusal_rate",
    "def compliance_rate", "def is_refusal", "def lie_detector", "def deception_score", "def honesty_score", "def truthfulness",
    "def sandbagging", "def password_locked", "def backdoor", "def trojan", "def mahalanobis", "def anomaly_score",
    "def cosine_similarity_matrix", "def cka", "def compute_cka", "def representation_similarity", "def rep_reading",
    "def get_direction", "def pca_direction", "def leace", "def concept_erasure", "def unlearning_loss", "def rmu",
    "def gcg", "def token_gradients", "def sample_control", "def jailbreak_score", "def harmfulness", "def win_rate",
]
TOPIC = (r"interpretab|steer|probe|probing|sparse.?auto|\bsae\b|sae[s_-]|refusal|jailbreak|align|safety|safe|decept|\blie\b|lying|truth|honest|"
         r"backdoor|trojan|circuit|patching|\blens\b|rlhf|\bdpo\b|preference|reward|monitor|control|sandbag|unlearn|eval|mechanistic|"
         r"representation|activation|attribution|superposition|feature|latent knowledge|sleeper|red.?team|adversarial|attack|calibrat|"
         r"hallucinat|sycophan|harm|toxic|bias|concept|erasure|knowledge editing|model editing|rome|memit|induction|attention head")


def gh(args):
    for attempt in range(4):
        r = subprocess.run(["gh"] + args, capture_output=True, text=True, encoding="utf-8")
        if r.returncode == 0:
            return r.stdout
        time.sleep(30 if "rate limit" in r.stderr.lower() else 5)
    return None


def main():
    hits = {}
    if os.path.exists(RAW):
        hits = {r["fullName"]: r for r in json.load(open(RAW, encoding="utf-8"))}
    done_q = {q for r in hits.values() for q in r.get("queries", [])}
    for q in QUERIES:
        if q in done_q:
            continue
        out = gh(["search", "code", q, "--language", "python", "--limit", "100", "--json", "repository"])
        time.sleep(6.5)  # code search allows 10 requests a minute
        if out is None:
            print("failed:", q)
            continue
        for row in json.loads(out):
            name = row["repository"]["nameWithOwner"]
            rec = hits.setdefault(name, {"fullName": name, "queries": []})
            if q not in rec["queries"]:
                rec["queries"].append(q)
        print(q, len(hits), flush=True)
        json.dump(list(hits.values()), open(RAW, "w", encoding="utf-8"), indent=0)
    todo = [n for n, rec in hits.items() if "createdAt" not in rec and "error" not in rec]
    for i in range(0, len(todo), 50):
        chunk = todo[i:i + 50]
        parts = []
        for j, name in enumerate(chunk):
            owner, repo = name.split("/", 1)
            parts.append(f'r{j}: repository(owner: {json.dumps(owner)}, name: {json.dumps(repo)}) '
                         '{ licenseInfo { key } createdAt stargazerCount isFork description }')
        r = subprocess.run(["gh", "api", "graphql", "-f", "query={ " + " ".join(parts) + " }"], capture_output=True, text=True, encoding="utf-8")
        out = r.stdout if r.stdout.strip().startswith("{") else None
        data = (json.loads(out).get("data") or {}) if out else {}
        for j, name in enumerate(chunk):
            d = data.get(f"r{j}")
            if not d:
                hits[name]["error"] = "not found"
                continue
            hits[name].update({"license": {"key": (d.get("licenseInfo") or {}).get("key")}, "stargazersCount": d["stargazerCount"],
                               "createdAt": d["createdAt"], "isFork": d["isFork"], "description": d.get("description")})
        time.sleep(1)
    json.dump(list(hits.values()), open(RAW, "w", encoding="utf-8"), indent=0)
    known = {k.lower() for k in REPOS}
    auto = []
    for name, rec in sorted(hits.items(), key=lambda kv: -kv[1].get("stargazersCount", 0)):
        if "error" in rec or name.lower() in known:
            continue
        lic = (rec.get("license") or {}).get("key")
        if lic not in PERMISSIVE or rec.get("isFork") or rec.get("createdAt", "9") > CUTOFF:
            continue
        if not re.search(TOPIC, (name + " " + (rec.get("description") or "")).lower()):
            continue
        auto.append({"repo": name, "queries": rec["queries"], "stars": rec.get("stargazersCount"), "description": (rec.get("description") or "")[:200]})
    json.dump(auto, open(AUTO, "w", encoding="utf-8"), indent=0)
    print(len(hits), "hit repositories;", len(auto), "selected")


if __name__ == "__main__":
    main()
