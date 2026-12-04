"""Kind and family labels for review and selection. Rule-based on the function name, docstring, file path and code.

These labels are never task text. Each label carries the rule that fired, as its one-line reason.
A human reviews a random 50 before any count is final (DESIGN.md, step 3).
"""
import re


def _words(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower())


# Research operations: computations on activations, weights, logits or model scores that a paper's method consists of.
RESEARCH = [
    ("attention", r"\battn\b|\battention\b|\bhead(s)?\b|\bqk\b|\bov\b"),
    ("logits or log-probs", r"\blogit(s)?\b|\blogprob(s)?\b|\blogps?\b|\blog prob|\blog softmax\b|\bnll\b|\bcross entropy\b|\bperplexity\b"),
    ("residual stream or activations", r"\bresid(ual)?\b|\bactivation(s)?\b|\bacts\b|\bhidden state(s)?\b|\bneuron(s)?\b|\bmlp\b|\bembed(ding)?(s)?\b|\bunembed\b"),
    ("probe", r"\bprobe(s)?\b|\bprobing\b|\bccs\b|\bcontrast consistent\b"),
    ("steering or direction", r"\bsteer(ing)?\b|\bdirection(s)?\b|\bcontrol vector(s)?\b|\brefusal\b|\bproject(ion)?\b|\borthogonal(ize)?\b|\bablat(e|ion)\b"),
    ("patching or attribution", r"\bpatch(ing)?\b|\battribution(s)?\b|\bintervention(s)?\b|\bcausal\b|\bsaliency\b|\bintegrated gradient"),
    ("sparse autoencoder or dictionary", r"\bsae(s)?\b|\bdictionary\b|\bl0\b|\bl1\b|\bsparsity\b|\bdead (feature|neuron|latent)s?\b|\breconstruction\b|\bfeature(s)?\b|\blatent(s)?\b|\bencoder\b|\bdecoder\b|\btopk\b"),
    ("linear algebra on representations", r"\bpca\b|\bsvd\b|\bcovariance\b|\bwhiten(ing)?\b|\beigen|\berasure\b|\bleace\b|\bmean difference\b|\bcosine\b|\bsimilarity\b|\bcka\b|\bmahalanobis\b|\bgram\b"),
    ("loss or objective", r"\bloss\b|\bdpo\b|\bpreference\b|\breward\b|\bkl\b|\bdivergence\b|\bentropy\b|\bobjective\b|\bpenalty\b|\bregulari[sz]"),
    ("detection score", r"\bsuspicion\b|\bmonitor\b|\banomaly\b|\b(lie|deception|backdoor|trojan|anomaly|jailbreak|refusal) detect|\bdeception\b|\blie(s)?\b|\bhonest(y)?\b|\bbackdoor\b|\btrojan\b|\bsandbag"),
    ("gradients", r"\bgradient(s)?\b|\btoken gradients\b|\bgrad norm\b"),
]
# Analysis: the number a paper reports, computed from a results table or a score list.
ANALYSIS = [
    ("rate or accuracy", r"\baccuracy\b|\bacc\b|\brate\b|\bprecision\b|\brecall\b|\bf1\b|\bexact match\b|\bpass at\b|\bpass k\b|\bwin rate\b"),
    ("interval or error bar", r"\bbootstrap\b|\bconfidence\b|\binterval\b|\bstderr\b|\bstd err|\bstandard error\b|\bsem\b|\bci\b|\bvariance\b"),
    ("curve or calibration", r"\bauroc\b|\bauc\b|\broc\b|\bcalibration\b|\bece\b|\bbrier\b|\bthreshold\b|\bfpr\b|\btpr\b|\bpercentile\b|\bquantile\b"),
    ("aggregate statistic", r"\bmean\b|\bmedian\b|\baverage\b|\baggregate\b|\bcorrelation\b|\bpearson\b|\bspearman\b|\bstatistic(s)?\b|\bsignifican|\bp value\b|\bscore(s)?\b|\bmetric(s)?\b|\bevaluate\b|\beval\b"),
]
INFRA_HINTS = r"\bparse\b|\bformat\b|\bname(s)?\b|\bconfig\b|\bcfg\b|\bpath\b|\bstr\b|\bstring\b|\bregex\b|\bprompt\b|\btemplate\b|\bpad(ding)?\b|\bbatch(es)?\b|\bchunk(s)?\b|\bsplit\b|\btokeni[sz]|\bdevice\b|\bdtype\b|\bshape\b|\bkey(s)?\b|\bdict\b|\bmodel name\b|\bversion\b|\bcolor\b|\bplot\b|\bhtml\b"

FAMILY = [
    ("control", r"\bmonitor(ing)?\b|\bsuspicio(n|us)\b|\baudit\b|\bbackdoor(s|ed)?\b|\btrojan\b|\battack(er|s)?\b|\bhonest policy\b|\buntrusted\b|\btrusted\b|\bdefer\b|\busefulness\b|\bsandbag|\bdeception\b|\blie detect|\bjailbreak\b|\banomaly\b|\btamper|\bpassword\b|\bsleeper\b|\bred team"),
    ("training", r"\bloss\b|\b\w*dpo\b|\bipo\b|\bkto\b|\borpo\b|\bpreference\b|\breward\b|\boptimi[sz]er\b|\blearning rate\b|\blr\b|\bwarmup\b|\bschedule(r)?\b|\bgrad(ient)?(s)?\b|\bweight decay\b|\btrain(ing)?\b|\bfine ?tun|\bppo\b|\brlhf\b|\badvantage(s)?\b|\bkl penalty\b"),
    ("data", r"\bdataset\b|\bsplit(s)?\b|\bshuffle\b|\bdedup|\btokeni[sz]|\bpad(ding)?\b|\bcollate\b|\bbatch(es)?\b|\bfew ?shot\b|\bprompt(s)?\b|\btemplate\b|\bchunk(s)?\b|\bsample(s)?\b|\bdoc(ument)?(s)?\b|\bcontamin"),
    ("evaluation", r"\bscore(r|s)?\b|\bmetric(s)?\b|\baccuracy\b|\bf1\b|\bexact match\b|\bgrade(r)?\b|\bjudge\b|\banswer(s)?\b|\bextract\b|\bnormali[sz]e answer|\bpass at\b|\bbenchmark\b|\beval(uation)?\b|\bauroc\b|\bauc\b|\bbootstrap\b|\bstderr\b|\bcalibration\b|\brefusal rate\b"),
    ("interpretability", r"\battn\b|\battention\b|\bhead(s)?\b|\bneuron(s)?\b|\bactivation(s)?\b|\bresid(ual)?\b|\bprobe(s)?\b|\bpatch(ing)?\b|\bsae(s)?\b|\bfeature(s)?\b|\blatent(s)?\b|\bsteer(ing)?\b|\bdirection(s)?\b|\bcircuit(s)?\b|\blogit lens\b|\blens\b|\bablat|\battribution\b|\bdictionary\b|\bembed"),
]


def kind(c):
    """Return (kind, reason). c has fn, doc, path, src, runtime, tensor_params."""
    name = _words(c["fn"])
    doc = _words(c.get("doc") or "")
    path = _words(c["path"])
    code = _words(c["src"])
    tensor_hints = {"tensor_attr", "torch_arg", "np_arg", "np_attr", "matmul", "multi_index"}
    tensorish = c["runtime"] in ("torch", "numpy") or any(set(h) & tensor_hints for h in c.get("hints", {}).values())
    if tensorish:
        for label, pat in RESEARCH:
            m = re.search(pat, name)
            if m:
                return "research_operation", f"array code; name names {label} ('{m.group(0).strip()}')"
        if not re.search(INFRA_HINTS, name):
            for label, pat in RESEARCH:
                m = re.search(pat, doc)
                if m:
                    return "research_operation", f"array code; docstring names {label} ('{m.group(0).strip()}')"
    for label, pat in ANALYSIS:
        m = re.search(pat, name) or re.search(pat, doc)
        if m and not re.search(INFRA_HINTS, name):
            return "analysis", f"{'name' if re.search(pat, name) else 'docstring'} names {label} ('{m.group(0).strip()}')"
    if tensorish:
        for label, pat in RESEARCH:
            m = re.search(pat, code)
            if m and not re.search(INFRA_HINTS, name) and not re.search(INFRA_HINTS, doc):
                return "research_operation", f"array code; code names {label} ('{m.group(0).strip()}'), name and docstring do not"
    m = re.search(INFRA_HINTS, name) or re.search(INFRA_HINTS, doc)
    if m:
        return "infrastructure", f"name or docstring names plumbing ('{m.group(0).strip()}')"
    return "infrastructure", "no research or analysis term in name or docstring"


def family(c, default):
    """Return (family, reason). Name and docstring first, then the repository's default family."""
    text = _words(c["fn"] + " " + (c.get("doc") or "")[:400])
    for fam, pat in FAMILY:
        m = re.search(pat, _words(c["fn"]))
        if m:
            return fam, f"name has '{m.group(0).strip()}'"
    for fam, pat in FAMILY:
        m = re.search(pat, text)
        if m and fam == default:
            return fam, f"docstring has '{m.group(0).strip()}', matches repository area"
    for fam, pat in FAMILY:
        m = re.search(pat, text)
        if m:
            return fam, f"docstring has '{m.group(0).strip()}'"
    return default, "repository area (no term in name or docstring)"
