"""Step 2: clone the chosen repositories, pinned to their last commit on or before CUTOFF, Python files and license files only.

python -I build/clone.py --srcs <folder for clones>

Clones are untrusted data. Nothing in them is run: no setup, no scripts, no tests. Git hooks are not cloned.
Writes work/clones.json (one record per repository: commit, license file verdict, agent-instruction files present).
"""
import argparse
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CUTOFF, PERMISSIVE
from repos import REPOS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "work", "clones.json")
ENV = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}
AGENT_FILES = ("CLAUDE.md", "AGENTS.md", ".cursorrules", ".github/copilot-instructions.md")


def git(args, cwd=None, timeout=900):
    return subprocess.run(["git", "-c", "core.hooksPath=", "-c", "advice.detachedHead=false"] + args, cwd=cwd, env=ENV,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)


def license_from_text(text):
    t = " ".join(text.split())
    if "Permission is hereby granted, free of charge" in t:
        return "MIT"
    if "Apache License" in t and "Version 2.0" in t:
        return "Apache-2.0"
    if "Redistribution and use in source and binary forms" in t:
        return "BSD-3-Clause" if "Neither the name" in t or "neither the name" in t else "BSD-2-Clause"
    return None


def clone_one(name, dest):
    rec = {"repo": name, "url": f"https://github.com/{name}"}
    if not os.path.isdir(os.path.join(dest, ".git")):
        r = git(["clone", "--filter=tree:0", "--no-checkout", "--single-branch", rec["url"] + ".git", dest])
        if r.returncode != 0:
            return {**rec, "error": "clone failed: " + r.stderr.strip()[-200:]}
    r = git(["rev-list", "-1", f"--before={CUTOFF}", "HEAD"], cwd=dest)
    commit = r.stdout.strip()
    if not commit:
        return {**rec, "error": "no commit on or before cutoff"}
    rec["commit"] = commit
    rec["commit_date"] = git(["show", "-s", "--format=%cI", commit], cwd=dest).stdout.strip()
    tree = git(["ls-tree", "-r", "--name-only", commit], cwd=dest).stdout.split("\n")
    rec["agent_files"] = [f for f in tree if f in AGENT_FILES or f.startswith(".claude/") or f.startswith(".cursor/")]
    lic_files = [f for f in tree if re.fullmatch(r"(LICEN[CS]E|COPYING)(\.(md|txt|rst))?", f, flags=re.I)]
    r = git(["sparse-checkout", "set", "--no-cone", "*.py", *[f"/{f}" for f in lic_files]], cwd=dest)
    r = git(["checkout", "--force", commit], cwd=dest)
    if r.returncode != 0:
        return {**rec, "error": "checkout failed: " + r.stderr.strip()[-200:]}
    rec["license_files"] = lic_files
    verdicts = []
    for f in lic_files:
        try:
            verdicts.append(license_from_text(open(os.path.join(dest, f), encoding="utf-8", errors="replace").read()))
        except OSError:
            verdicts.append(None)
    rec["license_from_file"] = next((v for v in verdicts if v), None)
    rec["n_py"] = sum(f.endswith(".py") for f in tree)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srcs", required=True)
    a = ap.parse_args()
    os.makedirs(a.srcs, exist_ok=True)
    meta = {}
    for f in ("search_code_raw.json", "search_raw.json"):
        p = os.path.join(HERE, "work", f)
        if os.path.exists(p):
            meta.update({r["fullName"].lower(): r for r in json.load(open(p, encoding="utf-8"))})
    done = {}
    if os.path.exists(OUT):
        done = {r["repo"]: r for r in json.load(open(OUT, encoding="utf-8"))}
    for name, fam in REPOS.items():
        m = meta.get(name.lower(), {})
        if name in done and "error" not in done[name]:
            continue
        key = (m.get("license") or {}).get("key")
        if m.get("createdAt", "") > CUTOFF:
            done[name] = {"repo": name, "url": f"https://github.com/{name}", "error": "created after cutoff"}
            continue
        dest = os.path.join(a.srcs, name.replace("/", "__"))
        rec = clone_one(name, dest)
        rec["license_github"] = PERMISSIVE.get(key, key)
        rec["family_default"] = fam
        rec["created"] = m.get("createdAt")
        rec["stars"] = m.get("stargazersCount")
        rec["dir"] = name.replace("/", "__")
        done[name] = rec
        print(name, rec.get("commit", "")[:10], rec.get("license_from_file"), rec.get("error", ""), flush=True)
        json.dump(sorted(done.values(), key=lambda r: r["repo"]), open(OUT, "w", encoding="utf-8"), indent=0)
    json.dump(sorted(done.values(), key=lambda r: r["repo"]), open(OUT, "w", encoding="utf-8"), indent=0)


if __name__ == "__main__":
    main()
