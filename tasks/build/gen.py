"""Step 4 worker: turn one candidate into a task, or a drop reason. Runs inside the sandbox, one process per candidate.

python -I build/gen.py <candidate.json>      (called by build.py; prints one JSON line)

Inputs: literal calls found in the repository, perturbations of them (make_tasks.perturb), and random small tensors,
arrays, numbers, lists and repository strings, with fixed seeds. Argument types come from annotations (including
jaxtyping shape strings), defaults, how the body uses each argument, and argument names; a random search keeps the
input shapes on which the original function runs. Expected outputs come from running the original function.
Bugs come from enumerate_mutants. 3 bugs are tried first, then 2; each bug needs a test that fails exactly when that bug is in.
"""
import ast
import itertools
import json
import math
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sandbox  # noqa: E402

sandbox.lock_down()
from common import (MAX_ELEMS, SEED, Unencodable, clearly_differs, close, dec, enc,  # noqa: E402
                    enumerate_mutants, same)

N_TRIES, SEARCH_SECONDS = 3000, 20
MAX_CONFIGS, PER_CONFIG = 6, 8
MAX_INPUTS = 70
MAX_MUTANTS = 80
MAX_CALL_SECONDS = 0.25
TESTS_PER_BUG = 3
NAME_RULES = [
    (r"mask", [("tensor", "b")]),
    (r"^(labels?|targets?|y|idx|index|indices|ids?|token_ids|tokens?|positions?|pos|classes|class_idx|answer_idx)$", [("tensor", "i"), ("int", "idx")]),
    (r"^(dim|axis)$", [("int", "dim")]),
    (r"(_id|_idx|_index|^i|^j|_pos|_position)$", [("int", "idx")]),
    (r"^(k|n|num_\w+|n_\w+|top_k|topk|size|layer|layers|step|steps|batch_size|width|depth|d_\w+|window|stride|order|degree|max_\w+|min_\w+|count)$", [("int", "small")]),
    (r"^(eps|epsilon|alpha|beta|temperature|temp|tau|threshold|thresh|lr|p|q|ratio|frac|fraction|scale|coef|coeff|lam|lambd|lambda_|weight|margin|gamma|sigma|std|rate|confidence|ci|level|budget|quantile)$", [("float",)]),
    (r"^(is_\w+|use_\w+|normalize|normalise|return_\w+|keepdim|keepdims|verbose|reduce|strict|inplace|center|centered|bias|causal|descending|reverse|sorted)$", [("bool",)]),
    (r"(text|string|^s$|name|prompt|answer|completion|response|pred|ref|word|line|sentence|question|output|label_str|target_str|pattern|key|prefix|suffix|delim|sep|token_str|doc)", [("str",)]),
    (r"(scores?|probs?|probabilities|values|preds|predictions|logits|losses|rewards?|weights|xs|ys|data|samples|results|accs?|accuracies)$", [("list", "f")]),
]


def ann_options(ann, runtime):
    if not ann:
        return []
    a = ann.replace(" ", "")
    m = re.match(r"(Float|Int|Bool|Num|Shaped|Real|Integer|Long|Float32|Int64)\[([\w.]+),['\"](.*)['\"]\]", a.replace('"', "'"))
    if m:
        kind = {"Float": "f", "Float32": "f", "Real": "f", "Num": "f", "Shaped": "f", "Int": "i", "Int64": "i", "Long": "i", "Integer": "i", "Bool": "b"}[m.group(1)]
        lib = "numpy" if "nd" in m.group(2).lower() or m.group(2).startswith("np") else "torch"
        dims = re.findall(r"[\w*.#]+", ann.split(",", 1)[1])
        return [("tensor", kind, lib, tuple(dims))]
    if re.search(r"Optional\[|\|None|None\|", a):
        inner = re.sub(r"Optional\[(.*)\]", r"\1", a).replace("|None", "").replace("None|", "")
        return ann_options(inner, runtime) + [("none",)]
    if re.search(r"Tensor|torch\.", a):
        k = "b" if "Bool" in a else "i" if "Long" in a or "Int" in a else "f"
        return [("tensor", k, "torch"), ("tensor", "i", "torch"), ("tensor", "b", "torch")]
    if re.search(r"ndarray|NDArray|np\.|ArrayLike", a):
        return [("tensor", "f", "numpy"), ("tensor", "i", "numpy"), ("tensor", "b", "numpy")]
    if a == "int":
        return [("int", "small"), ("int", "any"), ("int", "dim")]
    if a == "float":
        return [("float",)]
    if a == "bool":
        return [("bool",)]
    if a == "str":
        return [("str",)]
    m = re.match(r"(List|list|Sequence|Iterable|Collection|Tuple|tuple)\[(.*)\]$", a)
    if m:
        inner = m.group(2).split(",")[0]
        if re.match(r"(List|list|Sequence)\[", inner):
            return [("list2", "f")]
        return [("list", {"int": "i", "float": "f", "str": "s", "bool": "b"}.get(inner, "f"))]
    if a in ("list", "List", "Sequence", "Iterable", "tuple"):
        return [("list", "f"), ("list", "i"), ("list", "s")]
    if re.match(r"(Dict|dict|Mapping)", a):
        return [("unsupported",)]
    return []


def options(p, hints, runtime):
    out = _options(p, hints, runtime)
    if p.get("_init"):  # __init__ sizes share the tensor dimension pool, so shapes can match
        out = [("int", "size") if o == ("int", "small") else o for o in out]
        if ("int", "size") not in out and any(o[0] == "int" for o in out):
            out.insert(0, ("int", "size"))
    return out


def _options(p, hints, runtime):
    lib = "torch" if runtime == "torch" else "numpy"
    out = list(ann_options(p.get("ann"), runtime))
    if p.get("default_literal"):
        d = p["default"]
        if d is None:
            out.append(("none",))
        elif isinstance(d, bool):
            out.append(("bool",))
        elif isinstance(d, int):
            out.append(("int", "small"))
        elif isinstance(d, float):
            out.append(("float",))
        elif isinstance(d, str):
            out.append(("str",))
        elif isinstance(d, (list, tuple)):
            out.append(("list", "s" if d and isinstance(d[0], str) else "i" if d and isinstance(d[0], int) else "f"))
    h = set(hints)
    for x in hints:
        if x.startswith("unpack:"):
            out.append(("tuple", "i", int(x.split(":")[1])))
        if x.startswith("iter_tuple:"):
            out.append(("listtup", int(x.split(":")[1])))
    consts = tuple(sorted({x[6:] for x in hints if x.startswith("const:")}))
    if consts:
        out.append(("const", consts))
    ekeys = tuple(sorted(x[9:] for x in hints if x.startswith("elem_key:")))
    if ekeys:
        out.append(("listdict", ekeys))
    keys = tuple(sorted(x[4:] for x in hints if x.startswith("key:")))
    if keys or "dict_attr" in h:
        out.append(("dict", keys))
    if "index" in h:
        out += [("int", "idx"), ("tensor", "i", lib), ("list", "i")]
    if runtime == "python" and h & {"tensor_attr", "torch_arg", "matmul", "multi_index"}:
        out += [("tensor", "f", "torch"), ("tensor", "f", "numpy")]
    if h & {"tensor_attr", "torch_arg", "matmul", "multi_index"}:
        if "np_arg" in h or "np_attr" in h:
            out.append(("tensor", "f", "numpy"))
        out += [("tensor", "f", lib), ("tensor", "i", lib), ("tensor", "b", lib)]
    if h & {"np_arg", "np_attr"}:
        out += [("tensor", "f", "numpy"), ("list", "f")]
    if h & {"str_attr", "re_arg", "str_cast"}:
        out.append(("str",))
    if "range" in h:
        out.append(("int", "small"))
    if h & {"len", "iter", "iterable", "list_attr", "subscript"}:
        if runtime != "python":
            out.append(("tensor", "f", lib))
        out += [("list", "f"), ("list", "i"), ("list", "s"), ("str",)]
    if h & {"arith_const", "num_cast", "compare", "arith"}:
        out += [("float",), ("int", "small")]
    if "truth" in h:
        out.append(("bool",))
    for pat, opts in NAME_RULES:
        if re.search(pat, p["name"]):
            out += [o if o[0] != "tensor" else (o[0], o[1], lib) for o in opts]
    if runtime == "torch":
        out += [("tensor", "f", "torch"), ("tensor", "i", "torch"), ("int", "small"), ("float",)]
    elif runtime == "numpy":
        out += [("tensor", "f", "numpy"), ("list", "f"), ("int", "small"), ("float",)]
    else:
        out += [("list", "f"), ("int", "small"), ("float",), ("str",), ("list", "i"), ("list", "s"), ("bool",)]
    seen, res = set(), []
    for o in out:
        if o not in seen:
            seen.add(o)
            res.append(o)
    return res


class Maker:
    def __init__(self, cand, rng):
        self.c, self.r = cand, rng
        pool = [s for s in cand.get("strings", []) if s.strip()]
        for s in cand.get("seed_args", []):
            for x in s:
                if isinstance(x, str) and x not in pool:
                    pool.append(x)
        self.strings = pool

    def rand_str(self):
        r = self.r
        if self.strings and r.random() < 0.85:
            s = r.choice(self.strings)
            return s if r.random() < 0.7 else perturb(s, r)
        return "".join(r.choice("abcxyz ABC019") for _ in range(r.randint(1, 8)))

    def tensor(self, kind, lib, shape, high):
        import numpy as np
        r = self.r
        n = 1
        for d in shape:
            n *= d
        if kind == "f":
            data = [round(r.gauss(0, 1), 3) for _ in range(n)]
        elif kind == "i":
            data = [r.randrange(max(1, high)) for _ in range(n)]
        else:
            data = [r.random() < 0.5 for _ in range(n)]
        if lib == "torch":
            import torch
            dt = {"f": torch.float32, "i": torch.int64, "b": torch.bool}[kind]
            return torch.tensor(data, dtype=dt).reshape(shape)
        dt = {"f": np.float64, "i": np.int64, "b": np.bool_}[kind]
        return np.array(data, dtype=dt).reshape(shape)

    minlen = 0

    def value(self, opt, shape, dims):
        r = self.r
        t = opt[0]
        if t == "tensor":
            return self.tensor(opt[1], opt[2], shape, min(dims.values()) if dims else 3)
        if t == "int" and opt[1] == "size":
            sym = r.choice("ABCD")
            if sym not in dims:
                dims[sym] = r.choice([2, 3, 4, 5])
            return dims[sym]
        if t == "int":
            return {"small": lambda: r.randint(1, 4), "dim": lambda: r.choice([-1, 0, 1]), "idx": lambda: r.randint(0, 2),
                    "any": lambda: r.randint(0, 6)}[opt[1]]()
        if t == "float":
            return r.choice([0.1, 0.5, 0.9, 1.5, 2.0, 0.01, 0.25, 0.75, 3.0])
        if t == "bool":
            return r.random() < 0.5
        if t == "str":
            return self.rand_str()
        if t == "none":
            return None
        if t == "list":
            n = max(r.randint(2, 8), self.minlen)
            if opt[1] == "f":
                return [round(r.uniform(0, 1), 2) for _ in range(n)]
            if opt[1] == "i":
                return [r.randint(0, 9) for _ in range(n)]
            if opt[1] == "b":
                return [r.random() < 0.5 for _ in range(n)]
            return [self.rand_str() for _ in range(n)]
        if t == "const":
            v = ast.literal_eval(r.choice(opt[1]))
            return v if r.random() < 0.8 else perturb(v, r)
        if t == "listdict":
            return [{k: self.value(vt, None, dims) for k, vt in zip(opt[1], opt[2])} for _ in range(r.randint(2, 4))]
        if t == "tuple":
            return tuple(r.randint(0, 2) for _ in range(opt[2]))
        if t == "listtup":
            return [tuple(r.randint(0, 2) for _ in range(opt[1])) for _ in range(r.randint(2, 5))]
        if t == "dict":
            keys = list(opt[1]) or r.sample(self.strings, min(len(self.strings), 3)) or ["a", "b"]
            return {k: self.value(vt, None, dims) for k, vt in zip(keys, opt[2])}
        if t == "list2":
            n, m = r.randint(2, 4), r.randint(2, 4)
            return [[round(r.uniform(0, 1), 2) for _ in range(m)] for _ in range(n)]
        raise ValueError(t)


def perturb(v, r, depth=0):
    """One random edit of a literal value. Keeps its type. Copied from make_tasks.py."""
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return r.choice([v + 1, v - 1, v + 2, v - 2, v * 2, -v, 0, 1, v + 7, abs(v)])
    if isinstance(v, float):
        return r.choice([v + 1.0, v - 1.0, v * 2.0, -v, 0.0, round(v / 2.0, 3)])
    if isinstance(v, str):
        if not v:
            return r.choice("abc")
        i = r.randrange(len(v))
        c = r.choice("abcxyzABC 019")
        return r.choice([v[:i] + c + v[i + 1:], v[:i] + v[i + 1:], v + c, c + v, v[::-1], v.upper(), v.lower(), v[:i] + v[i] + v[i:]])
    if isinstance(v, (list, tuple)):
        items = list(v)
        op = r.randrange(6)
        if not items or op == 0:
            items.append(perturb(items[0], r, depth + 1) if items else r.randint(0, 9))
        elif op == 1 and len(items) > 1:
            items.pop(r.randrange(len(items)))
        elif op == 2:
            items.reverse()
        elif op == 3:
            r.shuffle(items)
        else:
            i = r.randrange(len(items))
            items[i] = perturb(items[i], r, depth + 1)
        return type(v)(items)
    if isinstance(v, dict) and v:
        k = r.choice(sorted(v, key=repr))
        d = dict(v)
        d[k] = perturb(d[k], r, depth + 1)
        return d
    return v


VALUE_TYPES = [("float",), ("int", "small"), ("str",), ("bool",), ("list", "f"), ("none",)]


def sample_config(params, opts, n_req, r, ranks):
    """Pick how many arguments to pass, a type for each, and symbolic shapes for tensors."""
    n = len(params)
    cut = n if r.random() < 0.5 else r.randint(n_req, n)
    cfg, syms_used = [], []
    first_shape = None
    cost = 0
    for i in range(cut):
        p, o = params[i], opts[i]
        if p.get("default_literal") and r.random() < 0.3:
            cfg.append((("default",), None))
            continue
        k = 0
        while k < len(o) - 1 and r.random() < 0.45:
            k += 1
        cost += k
        opt = o[k]
        if opt[0] in ("dict", "listdict"):
            n_keys = len(opt[1]) or 3
            opt = (opt[0], opt[1], tuple(r.choice(VALUE_TYPES) for _ in range(n_keys)))
        shape = None
        if opt[0] == "tensor":
            if len(opt) > 3:
                shape = tuple(opt[3])
            else:
                u = r.random()
                if first_shape is not None and u < 0.4:
                    shape = first_shape
                elif first_shape is not None and u < 0.55:
                    shape = first_shape[:r.randint(1, len(first_shape))]
                elif first_shape is not None and u < 0.7:
                    shape = first_shape[-r.randint(1, len(first_shape)):]
                elif first_shape is not None and u < 0.8:
                    shape = (first_shape[-1], r.choice("ABCD"))
                else:
                    rank = r.choice([1, 2, 2, 3])
                    shape = tuple(r.choice("ABCD") for _ in range(rank))
                if ranks[i] and len(shape) != ranks[i] and r.random() < 0.8:
                    shape = tuple(r.choice("ABCD") for _ in range(ranks[i]))
                if first_shape is None:
                    first_shape = shape
        cfg.append((opt, shape))
    return cfg, cost


def instantiate(cfg, params, maker, r):
    dims = {}

    def size(sym):
        if re.fullmatch(r"\d+", sym):
            return int(sym)
        if sym in ("...", "*", "#") or sym.startswith("*") or sym.startswith("#"):
            sym = "VAR"
        if sym not in dims:
            dims[sym] = r.choice([2, 3, 4, 5])
        return dims[sym]
    args = []
    for (opt, shape), p in zip(cfg, params):
        maker.minlen = max([int(x[7:]) for x in p.get("_hints", []) if x.startswith("minlen:")] or [0])
        if opt[0] == "default":
            args.append(p["default"])
            continue
        if opt[0] == "unsupported":
            raise ValueError("unsupported type")
        sh = tuple(size(s) for s in shape) if shape is not None else None
        if sh is not None:
            numel = 1
            for d in sh:
                numel *= d
            if numel > MAX_ELEMS:
                raise ValueError("too big")
        args.append(maker.value(opt, sh, dims))
    return tuple(args)


def make_args(cfg, params, iparams, maker, r, cls):
    """Function: the argument tuple. Method: (init argument tuple, *method arguments), drawn with one shared dimension pool."""
    if not cls:
        return instantiate(cfg, params, maker, r)
    icfg, mcfg = cfg
    flat = instantiate(list(icfg) + list(mcfg), list(iparams[:len(icfg)]) + list(params[:len(mcfg)]), maker, r)
    return (tuple(flat[:len(icfg)]),) + tuple(flat[len(icfg):])


def enc_args(a, cls):
    """Test-case encoding. A method's first argument becomes {"__self__": class name, "init": [...]}."""
    if not cls:
        return enc(a)
    return ({"__self__": cls, "init": enc(a[0])},) + enc(tuple(a[1:]))


def encodable(v):
    try:
        e = enc(v)
        return close(dec(e), v) if not isinstance(v, (str, type(None))) else True
    except (Unencodable, Exception):
        return False


def build(cand):
    import numpy  # noqa: F401  (loaded so seed_all reaches it)
    if cand["runtime"] == "torch":
        import torch  # noqa: F401
        sandbox.lock_torch()
    src, fn, cls = cand["src"], cand["fn"], cand.get("cls")
    lines = src.split("\n")
    r = random.Random(f"{SEED}:{cand['id']}")
    try:
        f = sandbox.load_task(src, fn, cls)
    except BaseException:
        return {"drop": "does not load"}
    if f is None:
        return {"drop": "does not load"}
    params = cand["params"]
    n_req = sum(1 for p in params if "default_src" not in p)
    iparams = cand.get("init_params", [])
    n_ireq = sum(1 for p in iparams if "default_src" not in p)
    for p in iparams:
        p["_init"] = True
        p["_hints"] = cand.get("init_hints", {}).get(p["name"], [])
    iopts = [options(p, p["_hints"], cand["runtime"]) for p in iparams]
    iranks = [max([int(x[5:]) for x in p["_hints"] if x.startswith("rank:")] or [0]) for p in iparams]
    seed_args = []
    for s in cand.get("seeds", []):
        try:
            a = ast.literal_eval(s)
            if isinstance(a, tuple) and n_req <= len(a) <= len(params):
                seed_args.append(a)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            pass
    cand["seed_args"] = seed_args
    maker = Maker(cand, r)
    for p in params:
        p["_hints"] = cand["hints"].get(p["name"], [])
    opts = [options(p, cand["hints"].get(p["name"], []), cand["runtime"]) for p in params]
    ranks = [max([int(x[5:]) for x in cand["hints"].get(p["name"], []) if x.startswith("rank:")] or [0]) for p in params]
    inputs, depth, seen = [], [], set()

    def add(args, d):
        if not encodable(args):
            return
        key = repr(enc(args))
        if key not in seen and len(key) < 3000:
            seen.add(key)
            inputs.append(args)
            depth.append(d)

    # 1. literal calls from the repository, and perturbations of them
    good_seeds = []
    for a in seed_args:
        o, _ = sandbox.call(f, a)
        if o[0] == "v" and encodable(o[1]):
            good_seeds.append(a)
            add(a, 0)
    for _ in range(60 if good_seeds else 0):
        base = list(r.choice(good_seeds))
        k = r.randrange(len(base))
        base[k] = perturb(base[k], r)
        if r.random() < 0.3:
            k = r.randrange(len(base))
            base[k] = perturb(base[k], r)
        add(tuple(base), 1)
    # 2. typed random inputs, from a search over argument types and shapes
    configs, costs, t0 = [], [], time.time()
    for _ in range(N_TRIES):
        if len(configs) >= 4 * MAX_CONFIGS or time.time() - t0 > SEARCH_SECONDS:
            break
        cfg, cost = sample_config(params, opts, n_req, r, ranks)
        if cls:
            icfg, icost = sample_config(iparams, iopts, n_ireq, r, iranks)
            cfg, cost = (icfg, cfg), cost + icost
        if any(c[0] == ("unsupported",) for c in (cfg[0] + cfg[1] if cls else cfg)) or repr(cfg) in {repr(c) for c in configs}:
            continue
        try:
            args = make_args(cfg, params, iparams, maker, r, cls)
        except (ValueError, KeyError, IndexError):
            continue
        o, dt = sandbox.call(f, args)
        if o[0] == "v" and dt < MAX_CALL_SECONDS and encodable(o[1]) and encodable(args):
            configs.append(cfg)
            costs.append(cost)
    # keep the configurations that agree best with annotations, defaults, body usage and names
    order = sorted(range(len(configs)), key=lambda i: (costs[i], i))
    rest = order[MAX_CONFIGS:]
    order = order[:MAX_CONFIGS] + (r.sample(rest, min(2, len(rest))) if rest else [])
    configs = [configs[i] for i in order]
    for cfg in configs:
        for _ in range(PER_CONFIG):
            try:
                add(make_args(cfg, params, iparams, maker, r, cls), 2)
            except (ValueError, KeyError, IndexError):
                pass
    if len(inputs) > MAX_INPUTS:
        idx = sorted(range(len(inputs)), key=lambda i: (depth[i], r.random()))[:MAX_INPUTS]
        inputs, depth = [inputs[i] for i in idx], [depth[i] for i in idx]
    if not inputs:
        return {"drop": "no input runs" if not configs and not good_seeds else "inputs not encodable"}
    # 3. reference outputs: must be a value, encodable, the same on a second run, and fast
    orig, keep = [], []
    for i, a in enumerate(inputs):
        o1, t1 = sandbox.call(f, a)
        o2, t2 = sandbox.call(f, a)
        if o1[0] != "v" or o2[0] != "v" or max(t1, t2) > MAX_CALL_SECONDS or not encodable(o1[1]):
            continue
        if repr(enc(o1[1])) != repr(enc(o2[1])):
            continue
        keep.append(i)
        orig.append(o1)
    if len(keep) < 6:
        return {"drop": "too few inputs", "n_inputs": len(keep), "n_configs": len(configs), "n_seeds": len(good_seeds)}
    inputs, depth = [inputs[i] for i in keep], [depth[i] for i in keep]
    if len({repr(enc(o[1])) for o in orig}) < 2:
        return {"drop": "constant output"}

    def outcomes(code):
        try:
            g = sandbox.load_task(code, fn, cls)
        except BaseException:
            return None
        if g is None:
            return None
        return [sandbox.call(g, a)[0] for a in inputs]

    # 4. mutants of the main function's body
    muts = []
    for m in enumerate_mutants(src, cand["main_start"] + 1, cand.get("main_end", len(lines))):
        t = list(lines)
        t[m["line"]] = m["new"]
        o = outcomes("\n".join(t))
        if o is None:
            continue
        hit = {i for i in range(len(inputs)) if not same(o[i], orig[i])}
        clear = {i for i in hit if clearly_differs(o[i], orig[i])}
        quiet = {i for i in clear if o[i][0] == "v"}
        if clear:
            muts.append({**m, "hit": hit, "clear": clear, "quiet": quiet, "o": o})
    if len({m["line"] for m in muts}) < 2:
        return {"drop": "too few mutable lines", "n_mutants": len(muts)}
    n_mutants = len(muts)
    r.shuffle(muts)
    muts.sort(key=lambda m: -(len(m["quiet"]) > 0))
    muts = muts[:MAX_MUTANTS]
    for i, m in enumerate(muts):
        m["id"] = i
    size = [len(repr(enc(a))) for a in inputs]
    memo, funcs = {}, {}

    def outs_for(ids, idxs):
        """Outcomes of the code with these mutants applied, on these inputs only. Memoized."""
        if not ids:
            return {i: orig[i] for i in idxs}
        if len(ids) == 1:
            return {i: muts[ids[0]]["o"][i] for i in idxs}
        if ids not in funcs:
            t = list(lines)
            for j in ids:
                t[muts[j]["line"]] = muts[j]["new"]
            try:
                funcs[ids] = sandbox.load_task(chr(10).join(t), fn, cls)
            except BaseException:
                funcs[ids] = None
        g = funcs[ids]
        if g is None:
            return None
        d = memo.setdefault(ids, {})
        for i in idxs:
            if i not in d:
                d[i] = sandbox.call(g, inputs[i])[0]
        return d

    best = None
    for k in (3, 2):
        tried = 0
        for combo in itertools.combinations(muts, k):
            if len({m["line"] for m in combo}) < k:
                continue
            only = []
            for j, m in enumerate(combo):
                rest = set().union(*[x["hit"] for jj, x in enumerate(combo) if jj != j])
                only.append(m["clear"] - rest)
            if not all(only):
                continue
            tried += 1
            if tried > (200 if k == 3 else 150):
                break
            idxs = sorted(set().union(*only))
            combos, ok = {}, True
            for bits in itertools.product([0, 1], repeat=k):
                ids = tuple(m["id"] for b, m in zip(bits, combo) if b)
                combos[bits] = outs_for(ids, idxs)
                if combos[bits] is None:
                    ok = False
                    break
            if not ok:
                continue
            cases = []
            for b, cand_set in enumerate(only):
                good = []
                for x in sorted(cand_set, key=lambda i: (depth[i], size[i], i)):
                    if all((clearly_differs(combos[bits][x], orig[x]) if bits[b] else same(combos[bits][x], orig[x])) for bits in combos):
                        good.append(x)
                cases.append(good)
            if not all(cases):
                continue
            kinds = len({m["kind"] for m in combo})
            quiet = sum(any(x in m["quiet"] for x in c) for m, c in zip(combo, cases))
            score = (k, quiet, kinds, sum(min(len(c), TESTS_PER_BUG) for c in cases))
            if best is None or score > best[0]:
                best = (score, combo, cases)
                if score[1] == k and score[2] >= 2 and score[3] >= 2 * k:
                    break
        if best is not None:
            break
    if best is None:
        return {"drop": "no independent bug set", "n_mutants": n_mutants}
    _, combo, cases = best
    order = sorted(range(len(combo)), key=lambda j: combo[j]["line"])
    combo, cases = [combo[j] for j in order], [cases[j] for j in order]
    buggy = list(lines)
    for m in combo:
        buggy[m["line"]] = m["new"]
    times = []
    tests = []
    for b, c in enumerate(cases):
        cs = []
        for x in c[:TESTS_PER_BUG]:
            _, dt = sandbox.call(f, inputs[x])
            times.append(dt)
            cs.append([repr(enc_args(inputs[x], cls)), repr(enc(orig[x][1]))])
        tests.append({"bug": b, "cases": cs})
    return {"orig": src, "buggy": "\n".join(buggy),
            "bugs": [{"kind": m["kind"], "line": m["line"], "old": m["old"], "new": m["new"]} for m in combo],
            "tests": tests, "n_inputs": len(inputs), "n_configs": len(configs), "n_seeds": len(good_seeds), "n_mutants": n_mutants,
            "max_case_seconds_build": max(times)}


def main():
    cand = json.load(open(sys.argv[1], encoding="utf-8"))
    try:
        out = build(cand)
    except BaseException as e:
        out = {"drop": "worker error " + type(e).__name__}
    sys.stdout.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
