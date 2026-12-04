"""Step 3: find self-contained functions in the clones. Static only: files are parsed with ast, never imported or run.

python -I build/extract.py --srcs <folder of clones>

A candidate is a top-level function (since v1 also a class method, see methods.py) of 4 to 50 lines (docstring and annotations removed) whose free names all resolve to
builtins, the standard library, numpy or torch, literal constants of the same file, or short helper functions of the same
file (which come along). Writes work/candidates.jsonl and work/extract_stats.json.
"""
import argparse
import ast
import builtins
import collections
import hashlib
import json
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ALLOWED_ROOTS, BANNED_TORCH_MODS, PERMISSIVE, unsafe_reason  # noqa: E402
import methods  # noqa: E402
from label import family, kind  # noqa: E402
from repos import REPOS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "work")
MIN_LINES, MAX_LINES = 4, 50
HELPER_MAX = 25
# Copies of other projects inside a repository: their authors and licenses are not the repository's.
VENDORED = {"third_party", "thirdparty", "vendor", "_vendor", "external", "externals", "transformers", "sae_lens", "transformer_lens",
            "lm_eval", "trl", "peft", "accelerate", "fairseq", "nnsight", "deepspeed", "megatron", "vllm"}
VENDORED_ALWAYS = {"third_party", "thirdparty", "vendor", "_vendor", "external", "externals"}  # library-named folders are allowed at the top level only
SKIP_DIRS = {".git", "node_modules", "site-packages", "venv", ".venv", "build", "dist", "__pycache__", "docs", "doc"}
OK_DECOS = {"no_grad", "inference_mode", "jaxtyped", "typechecked", "beartype", "staticmethod", "torch.no_grad", "torch.inference_mode", "typechecker",
            "cache", "lru_cache", "functools.cache", "functools.lru_cache"}
BUILTINS = set(dir(builtins))
TENSOR_ATTRS = {"shape", "size", "dim", "ndim", "view", "reshape", "unsqueeze", "squeeze", "permute", "transpose", "T", "mT", "float", "double",
                "long", "int", "bool", "sum", "mean", "max", "min", "argmax", "argmin", "softmax", "log_softmax", "norm", "detach", "clone", "to",
                "device", "dtype", "numel", "flatten", "abs", "exp", "log", "sqrt", "pow", "std", "var", "topk", "sort", "gather", "scatter",
                "masked_fill", "expand", "repeat", "chunk", "cpu", "numpy", "item", "any", "all", "cumsum", "clamp", "clip", "matmul", "mm", "bmm",
                "type", "new_zeros", "new_ones", "new_tensor", "eq", "ne", "gt", "lt", "ge", "le", "sigmoid", "relu", "tanh", "square", "astype",
                "half", "contiguous", "unbind", "expand_as", "view_as", "masked_select", "nonzero", "count_nonzero", "logsumexp", "diag", "trace",
                "outer", "dot", "argsort", "flip", "roll", "index_select", "isnan", "isinf", "nan_to_num", "fill_", "zero_", "add_", "mul_",
                "div", "mul", "add", "sub", "neg", "reciprocal", "sign", "round", "floor", "ceil", "tolist", "requires_grad", "grad", "t",
                "amax", "amin", "prod", "cumprod", "where", "repeat_interleave", "split", "narrow", "unfold", "squeeze_", "unsqueeze_"}
STR_ATTRS = {"split", "strip", "lower", "upper", "startswith", "endswith", "replace", "find", "format", "encode", "isdigit", "isalpha",
             "splitlines", "rstrip", "lstrip", "isspace", "isupper", "islower", "partition", "rpartition", "rfind", "index", "count", "title",
             "casefold", "isnumeric", "isalnum", "removeprefix", "removesuffix", "zfill", "center", "ljust", "rjust", "join"}
DICT_ATTRS = {"items", "keys", "values", "get", "setdefault", "update"}
LIST_ATTRS = {"append", "extend", "insert", "pop", "remove", "sort", "index", "count", "copy"}


def is_test_path(rel):
    p = rel.replace("\\", "/").lower()
    return "/test" in "/" + p or p.split("/")[-1].startswith("test_") or p.endswith("_test.py") or "conftest" in p


def strip_fn(node):
    """Copy of a FunctionDef with no docstring, no annotations, no decorators."""
    node = ast.parse(ast.unparse(node)).body[0]
    if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
        node.body = node.body[1:] or [ast.Pass()]
    node.decorator_list = []
    node.returns = None
    for n in ast.walk(node):
        if isinstance(n, ast.arg):
            n.annotation = None
        if isinstance(n, ast.AnnAssign):
            n.annotation = ast.Constant(None)  # keep the assignment; annotation becomes None
    # nested docstrings and string-only statements stay; they are rare
    return node


def free_names(fn):
    a = fn.args
    bound = {x.arg for x in a.args + a.kwonlyargs + a.posonlyargs}
    if a.vararg:
        bound.add(a.vararg.arg)
    if a.kwarg:
        bound.add(a.kwarg.arg)
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            bound.add(n.id)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
        elif isinstance(n, (ast.FunctionDef, ast.Lambda)) and n is not fn:
            for x in n.args.args + n.args.kwonlyargs + n.args.posonlyargs:
                bound.add(x.arg)
            if isinstance(n, ast.FunctionDef):
                bound.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            return None  # local imports: skip the function
        elif isinstance(n, (ast.Global, ast.Nonlocal, ast.ClassDef)):
            return None
    loaded = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return loaded - bound - BUILTINS


def module_info(tree):
    imports, consts, funcs = {}, {}, {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                alias = a.asname or a.name.split(".")[0]
                imports[alias] = ast.unparse(ast.Import([ast.alias(a.name, a.asname)]))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for a in node.names:
                if a.name == "*":
                    continue
                imports[a.asname or a.name] = ast.unparse(ast.ImportFrom(node.module, [ast.alias(a.name, a.asname)], 0))
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                v = ast.literal_eval(node.value)
                if len(repr(v)) <= 300:
                    consts[node.targets[0].id] = ast.unparse(node)
            except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                pass
        elif isinstance(node, ast.FunctionDef):
            funcs[node.name] = node
    statics = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for m in node.body:
                if isinstance(m, ast.FunctionDef) and any(ast.unparse(d) == "staticmethod" for d in m.decorator_list) and m.name not in funcs:
                    statics[m.name] = m
    return imports, consts, funcs, statics


def import_ok(line):
    t = ast.parse(line).body[0]
    mod = t.names[0].name if isinstance(t, ast.Import) else t.module
    if isinstance(t, ast.ImportFrom):
        full = mod + "." + t.names[0].name
    else:
        full = mod
    return mod.split(".")[0] in ALLOWED_ROOTS and not full.startswith(BANNED_TORCH_MODS) and not mod.startswith(BANNED_TORCH_MODS)


def resolve(name, imports, consts, funcs, need, depth=0, stack=()):
    """Add what `name` needs to `need` (dict kind -> ordered set). Return None or a reason string."""
    if name in imports:
        if not import_ok(imports[name]):
            return f"import {imports[name]}"
        need["imports"][imports[name]] = None
        return None
    if name in consts:
        need["consts"][consts[name]] = None
        return None
    if name in funcs and name not in stack:
        if depth >= 2:
            return f"helper depth {name}"
        h = funcs[name]
        if any(not deco_ok(d) for d in h.decorator_list):
            return f"helper decorator {name}"
        hs = strip_fn(h)
        if len(ast.unparse(hs).split("\n")) > HELPER_MAX:
            return f"helper too long {name}"
        fr = free_names(hs)
        if fr is None:
            return f"helper local import {name}"
        for x in sorted(fr):
            r = resolve(x, imports, consts, funcs, need, depth + 1, stack + (name,))
            if r:
                return r
        need["helpers"][name] = ast.unparse(hs)
        return None
    if name in stack:
        return None
    return f"free name {name}"


def deco_ok(d):
    s = ast.unparse(d.func if isinstance(d, ast.Call) else d)
    return s in OK_DECOS or s.split(".")[-1] in OK_DECOS


def param_hints(fn):
    """Static usage of each parameter in the body, to guide input generation."""
    names = [x.arg for x in fn.args.posonlyargs + fn.args.args]
    hints = {n: set() for n in names}
    parents = {}
    for p in ast.walk(fn):
        for ch in ast.iter_child_nodes(p):
            parents[ch] = p
    for n in ast.walk(fn):
        if not (isinstance(n, ast.Name) and n.id in hints and isinstance(n.ctx, ast.Load)):
            continue
        h, p = hints[n.id], parents.get(n)
        if isinstance(p, ast.Attribute) and p.value is n:
            if p.attr == "shape":
                gp = parents.get(p)
                if isinstance(gp, ast.Assign) and isinstance(gp.targets[0], ast.Tuple) and not any(isinstance(e, ast.Starred) for e in gp.targets[0].elts):
                    h.add(f"rank:{len(gp.targets[0].elts)}")
            if p.attr in TENSOR_ATTRS:
                h.add("tensor_attr")
            if p.attr in STR_ATTRS:
                h.add("str_attr")
            if p.attr in DICT_ATTRS:
                h.add("dict_attr")
            if p.attr in LIST_ATTRS:
                h.add("list_attr")
            if p.attr == "astype":
                h.add("np_attr")
            if p.attr not in TENSOR_ATTRS | STR_ATTRS | DICT_ATTRS | LIST_ATTRS:
                h.add("attr_other:" + p.attr)
        elif isinstance(p, ast.Call):
            if p.func is n:
                h.add("called")
            else:
                f = ast.unparse(p.func)
                root = f.split(".")[0]
                if root in ("torch", "F", "nn", "einops", "t"):
                    h.add("torch_arg")
                elif root in ("np", "numpy"):
                    h.add("np_arg")
                elif root == "re":
                    h.add("re_arg")
                elif f == "len":
                    h.add("len")
                elif f == "range":
                    h.add("range")
                elif f in ("int", "float"):
                    h.add("num_cast")
                elif f in ("str",):
                    h.add("str_cast")
                elif f in ("sum", "sorted", "list", "set", "enumerate", "zip", "max", "min", "tuple", "reversed", "any", "all"):
                    h.add("iterable")
        elif isinstance(p, ast.Subscript) and p.value is n:
            s = p.slice
            if isinstance(s, ast.Constant) and isinstance(s.value, str):
                h.add("dict_key")
                h.add("key:" + s.value)
            elif isinstance(s, ast.Constant) and isinstance(s.value, int) and not isinstance(s.value, bool) and 0 <= s.value < 64:
                h.add("subscript")
                h.add(f"minlen:{s.value + 1}")
            elif isinstance(s, ast.Tuple):
                h.add("multi_index")
                if not any(isinstance(e, ast.Constant) and e.value in (None, Ellipsis) for e in s.elts):
                    h.add(f"rank:{len(s.elts)}")
            else:
                h.add("subscript")
        elif isinstance(p, ast.Subscript) and p.slice is n or isinstance(p, ast.Tuple) and isinstance(parents.get(p), ast.Subscript) and parents[p].slice is p:
            h.add("index")
        elif isinstance(p, ast.Assign) and p.value is n and isinstance(p.targets[0], ast.Tuple):
            h.add(f"unpack:{len(p.targets[0].elts)}")
        elif isinstance(p, ast.BinOp):
            if isinstance(p.op, ast.MatMult):
                h.add("matmul")
            other = p.right if p.left is n else p.left
            if isinstance(other, ast.Constant) and isinstance(other.value, (int, float)):
                h.add("arith_const")
            else:
                h.add("arith")
        elif isinstance(p, (ast.For, ast.comprehension)) and p.iter is n:
            h.add("iter")
            if isinstance(p.target, ast.Tuple):
                h.add(f"iter_tuple:{len(p.target.elts)}")
            elif isinstance(p.target, ast.Name):
                v = p.target.id
                scope = p if isinstance(p, ast.For) else parents.get(p)
                for q in ast.walk(scope):
                    if isinstance(q, ast.Subscript) and isinstance(q.value, ast.Name) and q.value.id == v and isinstance(q.slice, ast.Constant) and isinstance(q.slice.value, str):
                        h.add("elem_key:" + q.slice.value)
        elif isinstance(p, ast.Compare):
            h.add("compare")
            for e in [p.left] + p.comparators:
                if isinstance(e, ast.Constant) and isinstance(e.value, (int, float, str)) and not isinstance(e.value, bool) and len(repr(e.value)) < 40:
                    h.add("const:" + repr(e.value))
        elif isinstance(p, (ast.If, ast.IfExp, ast.While)) and p.test is n or isinstance(p, ast.UnaryOp) and isinstance(p.op, ast.Not):
            h.add("truth")
    return {k: sorted(v) for k, v in hints.items()}


def params_of(fn):
    a = fn.args
    pos = a.posonlyargs + a.args
    defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    out = []
    for x, d in zip(pos, defaults):
        rec = {"name": x.arg, "ann": ast.unparse(x.annotation) if x.annotation is not None else None}
        if d is not None:
            rec["default_src"] = ast.unparse(d)
            try:
                v = ast.literal_eval(d)
                rec["default"] = v
                rec["default_literal"] = True
            except (ValueError, SyntaxError, TypeError):
                rec["default_literal"] = False
        out.append(rec)
    bad_kwonly = [x.arg for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is None]
    return out, bad_kwonly


def logic_count(fn):
    return sum(isinstance(x, (ast.For, ast.While, ast.If, ast.Compare, ast.BinOp, ast.Subscript, ast.BoolOp, ast.IfExp, ast.Call)) for x in ast.walk(fn))


def literal_calls(trees, wanted):
    """Literal positional arguments of calls to each wanted name, anywhere in the repository (tests included)."""
    out = collections.defaultdict(list)
    for tree in trees:
        for call in ast.walk(tree):
            if not isinstance(call, ast.Call) or call.keywords:
                continue
            f = call.func
            nm = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if nm not in wanted or len(out[nm]) >= 40:
                continue
            try:
                args = tuple(ast.literal_eval(x) for x in call.args)
            except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                continue
            if args and len(repr(args)) < 800 and repr(args) not in out[nm]:
                out[nm].append(repr(args))
    return out


def string_pool(tree):
    pool = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and 1 <= len(n.value) <= 60 and "\n" not in n.value:
            if n.value not in pool:
                pool.append(n.value)
    return pool[:60]


def method_candidates(tree, rel, rec, repo, lic, imports, consts, funcs, st, detail, seen_code, ids, pool):
    """Class methods that read self (methods.py). The candidate's code is the class with the sliced __init__."""
    out = []
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef):
            continue
        for node in cls.body:
            if not isinstance(node, ast.FunctionDef) or node.name.startswith("__") or node.name.startswith("test"):
                continue
            if not node.args.args or node.args.args[0].arg != "self" or node.decorator_list:
                continue
            st["methods"] += 1
            main_fn = strip_fn(node)
            if not MIN_LINES <= len(ast.unparse(main_fn).split(chr(10))) <= MAX_LINES:
                st["method: length"] += 1
                continue
            if logic_count(main_fn) < 4:
                st["method: too little logic"] += 1
                continue
            cls_src, info = methods.build_class(cls, node, strip_fn, imports)
            if cls_src is None:
                st["method: " + info.split(":")[0]] += 1
                continue
            params, bad_kw = params_of(node)
            params = params[1:]
            ini = info["init"]
            init_params, bad_kw2 = params_of(ini) if ini is not None else ([{"name": "self"}], [])
            init_params = init_params[1:]
            if bad_kw or bad_kw2 or node.args.vararg or node.args.kwarg or (ini is not None and (ini.args.vararg or ini.args.kwarg)):
                st["method: star or keyword-only arguments"] += 1
                continue
            fr = methods.class_free_names(cls_src, free_names)
            if fr is None:
                st["method: local import, class or global"] += 1
                continue
            need = {"imports": {}, "consts": {}, "helpers": {}}
            why = None
            for x in sorted(fr):
                why = resolve(x, imports, consts, funcs, need, 0, ())
                if why:
                    break
            if why:
                st["method: unresolved " + why.split(" ")[0]] += 1
                detail["method " + why] += 1
                continue
            head = chr(10).join(sorted(need["imports"]))
            parts = [x for x in (head, chr(10).join(need["consts"]), *need["helpers"].values()) if x]
            src = ast.unparse(ast.parse(chr(10).join(parts + [cls_src])))
            if unsafe_reason(src):
                st["method: unsafe"] += 1
                continue
            t = ast.parse(src)
            cnode = next(n for n in t.body if isinstance(n, ast.ClassDef) and n.name == cls.name)
            mnode = next(n for n in cnode.body if isinstance(n, ast.FunctionDef) and n.name == node.name)
            inode = next((n for n in cnode.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
            hints = {k: v for k, v in param_hints(mnode).items() if k != "self"}
            init_hints = {k: v for k, v in (param_hints(inode).items() if inode is not None else []) if k != "self"}
            if any(any(h == "called" or h.startswith("attr_other") for h in hs) for hs in list(hints.values()) + list(init_hints.values())):
                st["method: argument is a callable or an object"] += 1
                continue
            key = hashlib.sha256(src.encode()).hexdigest()
            if key in seen_code:
                st["method: duplicate"] += 1
                continue
            seen_code[key] = f"{repo}:{rel}:{cls.name}.{node.name}"
            runtime = "torch" if ("torch" in head or "einops" in head) else "numpy" if "numpy" in head else "python"
            doc = ast.get_docstring(node)
            cid = f"{rec['dir']}:{rel}:{cls.name}.{node.name}"
            if cid in ids:
                cid += f"@{node.lineno}"
            ids.add(cid)
            c = {"id": cid, "repo": repo, "url": rec["url"], "commit": rec["commit"], "license": lic, "path": rel, "fn": node.name,
                 "cls": cls.name, "doc": doc, "src": src, "main_start": mnode.lineno - 1, "main_end": mnode.end_lineno,
                 "params": params, "hints": hints, "init_params": init_params, "init_hints": init_hints,
                 "n_init_dropped": info["n_init_dropped"], "members": info["members"], "is_module": info["is_module"],
                 "runtime": runtime, "strings": pool, "helpers": list(need["helpers"]), "lineno": node.lineno, "seeds": [],
                 "uses_einops": "einops" in head, "source_kind": "method"}
            c["kind"], c["kind_reason"] = kind(c)
            c["family"], c["family_reason"] = family(c, REPOS[repo])
            out.append(c)
            st["method candidate"] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srcs", required=True)
    ap.add_argument("--no-methods", dest="methods", action="store_false", help="v0 behavior: functions only")
    a = ap.parse_args()
    clones = {r["repo"]: r for r in json.load(open(os.path.join(WORK, "clones.json"), encoding="utf-8"))}
    stats, cands, seen_code = {}, [], {}
    detail = collections.Counter()
    ids = set()
    for repo in REPOS:
        rec = clones.get(repo)
        st = stats.setdefault(repo, collections.Counter())
        if not rec or rec.get("error"):
            st["repo skipped"] += 1
            continue
        lic = rec.get("license_from_file")
        if lic not in PERMISSIVE.values():
            st["repo skipped: license file not permissive"] += 1
            continue
        root = os.path.join(a.srcs, rec["dir"])
        files = []
        for dp, dns, fs in os.walk(root):
            top = os.path.normpath(dp) == os.path.normpath(root)
            dns[:] = [d for d in dns if d not in SKIP_DIRS and not d.startswith(".")
                      and not (d.lower() in VENDORED and not (top and d.lower() not in VENDORED_ALWAYS))]
            for f in fs:
                if f.endswith(".py"):
                    p = os.path.join(dp, f)
                    if os.path.getsize(p) < 400_000:
                        files.append(p)
        parsed = []
        for p in sorted(files):
            try:
                src = open(p, encoding="utf-8").read()
                parsed.append((os.path.relpath(p, root).replace("\\", "/"), ast.parse(src)))
            except (SyntaxError, UnicodeDecodeError, ValueError, RecursionError, MemoryError):
                st["file unparsable"] += 1
        repo_cands = []
        for rel, tree in parsed:
            if is_test_path(rel):
                continue
            imports, consts, funcs, statics = module_info(tree)
            pool = None
            for name, node in list(funcs.items()) + list(statics.items()):
                st["functions"] += 1
                if name.startswith("test") or name.startswith("_test"):
                    st["test function"] += 1
                    continue
                if any(not deco_ok(d) for d in node.decorator_list):
                    st["decorator"] += 1
                    detail["decorator " + ast.unparse(node.decorator_list[0])[:30]] += 1
                    continue
                main_fn = strip_fn(node)
                body = ast.unparse(main_fn).split("\n")
                if not MIN_LINES <= len(body) <= MAX_LINES:
                    st["length"] += 1
                    continue
                params, bad_kw = params_of(node)
                if bad_kw:
                    st["required keyword-only argument"] += 1
                    continue
                if not params:
                    st["no arguments"] += 1
                    continue
                fr = free_names(main_fn)
                if fr is None:
                    st["local import, class or global"] += 1
                    continue
                need = {"imports": {}, "consts": {}, "helpers": {}}
                why = None
                for x in sorted(fr):
                    why = resolve(x, imports, consts, funcs, need, 0, (name,))
                    if why:
                        break
                # default values may name modules too (dtype=torch.float32)
                if why:
                    st["unresolved: " + why.split(" ")[0] + " " + why.split(" ")[1]] += 1
                    detail[why] += 1
                    continue
                if logic_count(main_fn) < 4:
                    st["too little logic"] += 1
                    continue
                head = "\n".join(sorted(need["imports"]))
                parts = [x for x in (head, "\n".join(need["consts"]), *need["helpers"].values()) if x]
                src = ast.unparse(ast.parse("\n".join(parts + [ast.unparse(main_fn)])))
                lines = src.split("\n")
                start = next(i for i, l in enumerate(lines) if l.startswith(f"def {name}("))
                why = unsafe_reason(src)
                if why:
                    st["unsafe: " + why.split(" ")[0]] += 1
                    continue
                hints = param_hints(main_fn)
                if any(any(h == "called" or h.startswith("attr_other") for h in hs) for hs in hints.values()):
                    st["argument is a callable or an object"] += 1
                    for hs in hints.values():
                        for h in hs:
                            if h == "called" or h.startswith("attr_other"):
                                detail["object " + h] += 1
                    continue
                key = hashlib.sha256(ast.unparse(main_fn).encode()).hexdigest()
                if key in seen_code:
                    st["duplicate of another repository's function"] += 1
                    continue
                seen_code[key] = f"{repo}:{rel}:{name}"
                if pool is None:
                    pool = string_pool(tree)
                runtime = "torch" if ("torch" in head or "einops" in head) else "numpy" if "numpy" in head else "python"
                doc = ast.get_docstring(node)
                cid = f"{rec['dir']}:{rel}:{name}"
                if cid in ids:
                    cid += f"@{node.lineno}"
                ids.add(cid)
                c = {"id": cid, "repo": repo, "url": rec["url"], "commit": rec["commit"], "license": lic,
                     "path": rel, "fn": name, "doc": doc, "src": src, "main_start": start, "params": params, "hints": hints,
                     "runtime": runtime, "strings": pool, "helpers": list(need["helpers"]), "lineno": node.lineno,
                     "uses_einops": "einops" in head, "source_kind": "function"}
                c["kind"], c["kind_reason"] = kind(c)
                c["family"], c["family_reason"] = family(c, REPOS[repo])
                repo_cands.append(c)
                st["candidate"] += 1
            if a.methods:
                if pool is None:
                    pool = string_pool(tree)
                repo_cands += method_candidates(tree, rel, rec, repo, lic, imports, consts, funcs, st, detail, seen_code, ids, pool)
        seeds = literal_calls([t for _, t in parsed], {c["fn"] for c in repo_cands if "cls" not in c})
        for c in repo_cands:
            c["seeds"] = seeds.get(c["fn"], [])[:30]
        cands += repo_cands
        print(repo, dict(st)["candidate"] if "candidate" in st else 0, flush=True)
    with open(os.path.join(WORK, "candidates.jsonl"), "w", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps(c, default=repr) + "\n")
    json.dump({k: dict(v) for k, v in stats.items()}, open(os.path.join(WORK, "extract_stats.json"), "w", encoding="utf-8"), indent=1)
    tot = collections.Counter()
    for v in stats.values():
        tot.update(v)
    print(len(cands), "candidates")
    print("by runtime", collections.Counter(c["runtime"] for c in cands))
    print("by kind", collections.Counter(c["kind"] for c in cands))
    print("by family", collections.Counter(c["family"] for c in cands))
    print(dict(tot.most_common(25)))
    json.dump(dict(detail.most_common(300)), open(os.path.join(WORK, "extract_detail.json"), "w", encoding="utf-8"), indent=0)


if __name__ == "__main__":
    main()
