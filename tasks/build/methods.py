"""Class methods that read `self`, for extract.py. Static only.

For a method m of a class whose bases are `object` or torch's `nn.Module`, keep:
- the attributes m reads (closure over methods it calls or properties it reads, one level of class-level literal constants);
- a slice of `__init__`: the top-level statements that set those attributes (`self.x = ...`, `register_buffer("x", ...)`),
  the statements that compute the locals they use, and the `super().__init__()` call. Other statements are dropped.
The test harness builds the instance by running this sliced `__init__` with small literal arguments, then calls m.
Methods that write to `self`, read attributes no kept statement sets, or need an object argument are skipped.
"""
import ast
import builtins

BUILTINS = set(dir(builtins))
MODULE_BASES = {"nn.Module", "torch.nn.Module", "Module"}
MODULE_ATTRS = {"training"}  # set by nn.Module.__init__
MAX_MEMBER = 25


def self_attrs(node, ctx):
    return {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
            and n.value.id == "self" and isinstance(n.ctx, ctx)}


def registered(stmt):
    """Attributes set by self.register_buffer("x", ...) or self.register_parameter("x", ...)."""
    out = set()
    for n in ast.walk(stmt):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("register_buffer", "register_parameter")
                and isinstance(n.func.value, ast.Name) and n.func.value.id == "self" and n.args
                and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str)):
            out.add(n.args[0].value)
    return out


def is_super_init(stmt):
    return (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Attribute)
            and stmt.value.func.attr == "__init__" and isinstance(stmt.value.func.value, ast.Call)
            and isinstance(stmt.value.func.value.func, ast.Name) and stmt.value.func.value.func.id == "super")


def stored_names(stmt):
    return {n.id for n in ast.walk(stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def loaded_names(stmt):
    return {n.id for n in ast.walk(stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def build_class(cls, method, strip_fn, imports):
    """Return (class source, info) or (None, reason)."""
    bases = [ast.unparse(b) for b in cls.bases]
    is_module = False
    for b in bases:
        if b == "object":
            continue
        if b in MODULE_BASES and (b.split(".")[0] in imports and "torch" in imports[b.split(".")[0]]):
            is_module = True
            continue
        return None, "base class"
    if cls.keywords or cls.decorator_list:
        return None, "class decorator or metaclass"
    members = {m.name: m for m in cls.body if isinstance(m, ast.FunctionDef)}
    consts = {}
    for s in cls.body:
        if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
            try:
                ast.literal_eval(s.value)
                consts[s.targets[0].id] = s
            except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                pass
    if not method.args.args or method.args.args[0].arg != "self" or method.decorator_list:
        return None, "not a plain method"
    m = strip_fn(method)
    if self_attrs(m, (ast.Store, ast.Del)):
        return None, "writes to self"
    # closure over the members the method reads
    need, keep_methods, keep_consts = set(self_attrs(m, ast.Load)), {}, {}
    todo = list(need)
    while todo:
        a = todo.pop()
        if a in members and a != method.name:
            mm = members[a]
            decos = [ast.unparse(d) for d in mm.decorator_list]
            if a.startswith("__") or any(d != "property" for d in decos) or not mm.args.args or mm.args.args[0].arg != "self":
                return None, f"reads member {a}"
            s = strip_fn(mm)
            if "property" in decos:
                s.decorator_list = [ast.Name("property", ast.Load())]
            if self_attrs(s, (ast.Store, ast.Del)) or len(ast.unparse(s).split("\n")) > MAX_MEMBER:
                return None, f"member {a} writes self or is long"
            keep_methods[a] = s
            for x in self_attrs(s, ast.Load) - need:
                need.add(x)
                todo.append(x)
        elif a == method.name:
            return None, "recursive"
        elif a in consts:
            keep_consts[a] = consts[a]
    data = need - set(keep_methods) - set(keep_consts) - {method.name}
    if is_module:
        data -= MODULE_ATTRS
    init_stmts, n_dropped, init = [], 0, members.get("__init__")
    if init is not None:
        ini = strip_fn(init)
        body = ini.body
        kept = [False] * len(body)
        attrs, locs = set(data), set()
        for _ in range(6):
            changed = False
            for i in range(len(body) - 1, -1, -1):
                if kept[i]:
                    continue
                st = body[i]
                sets = self_attrs(st, ast.Store) | registered(st)
                if is_super_init(st) or sets & attrs or stored_names(st) & locs:
                    kept[i] = changed = True
                    locs |= loaded_names(st) - BUILTINS
                    for x in self_attrs(st, ast.Load):
                        if x in members and x != "__init__":
                            return None, f"__init__ calls member {x}"
                        if x in consts:
                            keep_consts[x] = consts[x]
                        else:
                            attrs.add(x)
            if not changed:
                break
        set_by_kept = set()
        for st, k in zip(body, kept):
            if k:
                set_by_kept |= self_attrs(st, ast.Store) | registered(st)
        missing = attrs - set_by_kept - (MODULE_ATTRS if is_module else set())
        if missing:
            return None, "attribute not set by __init__: " + sorted(missing)[0]
        if is_module and not any(is_super_init(st) for st, k in zip(body, kept) if k):
            return None, "nn.Module without super().__init__()"
        n_dropped = sum(not k for k in kept)
        ini.body = [st for st, k in zip(body, kept) if k] or [ast.Pass()]
        init_stmts = [ini]
    elif data:
        return None, "no __init__"
    if not data and not keep_methods and init is None and not keep_consts:
        pass
    new = ast.ClassDef(name=cls.name, bases=cls.bases, keywords=[], decorator_list=[],
                       body=list(keep_consts.values()) + init_stmts + list(keep_methods.values()) + [m], type_params=[])
    src = ast.unparse(ast.fix_missing_locations(new))
    init_node = init_stmts[0] if init_stmts else None
    return src, {"init": init_node, "method": m, "n_init_dropped": n_dropped, "members": sorted(keep_methods), "is_module": is_module}


def class_free_names(cls_src, free_names):
    """Free names of every function in the class, plus the bases."""
    tree = ast.parse(cls_src).body[0]
    out = set()
    for b in tree.bases:
        out |= loaded_names(b) - BUILTINS
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            fr = free_names(n)
            if fr is None:
                return None
            out |= fr
        else:
            out |= loaded_names(n) - BUILTINS
    return out - {tree.name}
