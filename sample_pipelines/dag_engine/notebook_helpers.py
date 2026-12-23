"""
Notebook-to-file bridge for incremental DAG authoring.

Snapshot notebook-defined tasks/DAG to a pipeline file with only the imports
they need. No string manipulation: source is recovered via inspect.getsource
with a notebook-history fallback for decorator-produced instances (TaskType,
DAG) that do not propagate __wrapped__.
"""

import ast
import inspect
import sys
from IPython import get_ipython


def _namespaces():
    """Yield candidate user namespaces."""
    ip = get_ipython()
    if ip is not None:
        yield ip.user_ns
        ns = getattr(ip, "user_global_ns", None)
        if ns is not None:
            yield ns
    main = sys.modules.get("__main__")
    if main is not None:
        yield main.__dict__


def _history():
    """Notebook input history as a list of strings, most-recent last."""
    for ns in _namespaces():
        hist = ns.get("In")
        if hist:
            return list(hist)
    return []


def _bound_to_o(o):
    """Yield names bound to o in any namespace, plus name-string guesses."""
    seen = set()
    for ns in _namespaces():
        for k, v in list(ns.items()):
            if v is o and not k.startswith("_") and k not in seen:
                seen.add(k)
                yield k
    name = _obj_name(o)
    if name:
        leaf = name.split(".")[-1]
        if leaf not in seen:
            yield leaf


def _obj_name(o):
    """Best-effort name recovery from __name__/name or probed attributes."""
    for attr in ("__name__", "name"):
        try:
            v = getattr(o, attr, None)
        except Exception:
            v = None
        if isinstance(v, str) and v:
            return v
    for attr in ("__wrapped__", "func", "fn", "function", "callable",
                 "__func__", "_func", "_fn", "_function", "target"):
        try:
            inner = getattr(o, attr, None)
        except Exception:
            inner = None
        if inner is None:
            continue
        if isinstance(inner, str) and inner:
            return inner
        try:
            c = getattr(inner, "__name__", None) or getattr(inner, "name", None)
        except Exception:
            c = None
        if isinstance(c, str) and c:
            return c
    return None


def _extract_def_source(cell, node):
    """Extract a def's source INCLUDING its decorators.

    ast.get_source_segment uses node.lineno, which for a decorated def
    points at the `def` line -- decorators above it get cut off. We slice
    manually from the first decorator's line through the function's end.
    """
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return ast.unparse(node)
    start_line = node.lineno
    if node.decorator_list:
        start_line = min(d.lineno for d in node.decorator_list)
    end_line = node.end_lineno
    if start_line is None or end_line is None:
        return ast.unparse(node)
    lines = cell.splitlines(keepends=True)
    seg = "".join(lines[start_line - 1: end_line])
    return seg if seg else ast.unparse(node)


def _source_from_history(o):
    """Recover source by correlating notebook history with bound names."""
    hist = _history()
    if not hist:
        return None
    names = list(_bound_to_o(o))
    if not names:
        return None
    name_set = set(names)
    for cell in reversed(hist):
        try:
            tree = ast.parse(cell)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name in name_set:
                seg = _extract_def_source(cell, node)
                if seg:
                    return seg
    return None


def _source_of(o):
    """Get source of an object, falling back to notebook history on failure."""
    try:
        return inspect.getsource(inspect.unwrap(o))
    except (TypeError, OSError):
        src = _source_from_history(o)
        if src is None:
            raise
        return src


def _referenced_names(*objs):
    """Top-level identifiers referenced inside the supplied callables."""
    names = set()
    for o in objs:
        for n in ast.walk(ast.parse(_source_of(o))):
            if isinstance(n, ast.Name):
                names.add(n.id)
            elif isinstance(n, ast.Attribute):
                base = n
                while isinstance(base, ast.Attribute):
                    base = base.value
                if isinstance(base, ast.Name):
                    names.add(base.id)
    return names


def _emit_imports(needed):
    """Replay notebook-history import statements whose bound names intersect needed."""
    from_groups = {}  # (module, level) -> ordered list of (name, asname)
    plain_seen, plain_out = set(), []

    for cell in _history():
        try:
            tree = ast.parse(cell)
        except SyntaxError:
            continue
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.Import):
                kept = [a for a in node.names
                        if (a.asname or a.name.split(".")[0]) in needed]
                if not kept:
                    continue
                src = "import " + ", ".join(
                    f"{a.name} as {a.asname}" if a.asname else a.name
                    for a in kept
                )
                if src in plain_seen:
                    continue
                plain_seen.add(src)
                plain_out.append(src)
            elif isinstance(node, ast.ImportFrom):
                kept = [a for a in node.names
                        if (a.asname or a.name) in needed]
                if not kept:
                    continue
                key = (node.module or "", node.level or 0)
                group = from_groups.setdefault(key, [])
                for alias in kept:
                    entry = (alias.name, alias.asname)
                    if entry not in group:
                        group.append(entry)

    out = []
    for (module, level), aliases in from_groups.items():
        parts = [f"{n} as {a}" if a else n for n, a in aliases]
        prefix = "." * level
        out.append(f"from {prefix}{module} import {', '.join(parts)}")
    out.extend(plain_out)
    return "\n".join(out)


def retrain_pipeline_to_module(filename: str , retrain_pipeline: "DAG"):
    """Write a notebook-defined DAG and its referenced tasks to a file."""
    dag_src = _source_of(retrain_pipeline)
    seen_ids = {id(retrain_pipeline)}
    task_objs = []

    def _is_task_def(src):
        try:
            sub = ast.parse(src)
        except SyntaxError:
            return None
        if any(isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))
               for c in ast.iter_child_nodes(sub)):
            return sub
        return None

    def _preorder(node):
        yield node
        for child in ast.iter_child_nodes(node):
            yield from _preorder(child)

    def _visit(tree):
        for n in _preorder(tree):
            if not isinstance(n, ast.Name) or not isinstance(n.ctx, ast.Load):
                continue
            obj = None
            for ns in _namespaces():
                if n.id in ns:
                    obj = ns[n.id]
                    break
            if obj is None or id(obj) in seen_ids:
                continue
            src = _source_from_history(obj)
            if not src:
                continue
            sub = _is_task_def(src)
            if sub is None:
                continue
            seen_ids.add(id(obj))
            _visit(sub)
            task_objs.append(obj)

    _visit(ast.parse(dag_src))

    all_objs = task_objs + [retrain_pipeline]
    body = _emit_imports(_referenced_names(*all_objs))
    body += "\n\n" + "\n\n".join(_source_of(o) for o in all_objs)
    with open(filename, "w") as f:
        f.write(body)
