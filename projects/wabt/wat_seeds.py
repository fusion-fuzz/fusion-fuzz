"""
Seed collection for the WebAssembly text family (wabt, wasmedge, wamr).

Shared by the three adapters the way projects/naga/parser.py's WGSL
support is shared with tint: the three consume the same language, so the
seeds are the same and only the driver differs.

Where seeds come from
---------------------
  *.wast    The spec testsuite (wabt's third_party/testsuite, proposals
            included). A .wast file is a script, not a module: several
            modules, each followed by `assert_return (invoke "f" ...)`,
            `assert_trap`, `register` and so on. wast2json splits it into
            one .wasm per module plus a JSON list of commands, which is far
            more robust than parsing the script here — it handles `module
            binary`, `module quote` and every assertion form.

            Each module becomes one seed, and the invocations that follow
            it become the seed's `_start`: arguments pushed as constants,
            the call made, its results dropped. That is what turns a spec
            assertion — "this call returns 7" — into a program that does
            the call, which is what a fusion strategy and an engine need.
            Calls expected to trap (assert_trap, assert_exhaustion) go
            last, at most one of them: a trap ends `_start`, so anything
            after it would never run.
  *.txt     wabt's own test/ tree (`;;; TOOL: run-interp` and friends):
            WAT with a comment header, canonicalised as it is.
  *.wasm    binary regression inputs (WAMR's ba-issues): disassembled with
            wasm2wat when they validate.

Modules that are invalid on purpose (assert_invalid, assert_malformed)
never reach here: wast2json reports them as their own command types.
"""

import glob
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.syntax import wat as W  # noqa: E402

#: A spec module followed by thousands of assertions (f32.wast) would make
#: a seed far larger than any fusion partner; the first ones are kept.
MAX_CALLS = 40
#: Canonical text above this is not a useful fusion parent: the merged
#: child is slower to run and harder to reduce, for the same coverage.
MAX_BYTES = 24_000


def _const(arg):
    """Instruction lines pushing one wast2json argument, or None."""
    t, v = arg.get("type"), arg.get("value")
    if t in ("i32", "i64"):
        return [f"{t}.const {v}"]
    if t == "f32":
        if not str(v).isdigit():
            return None
        return [f"i32.const {v}", "f32.reinterpret_i32"]
    if t == "f64":
        if not str(v).isdigit():
            return None
        return [f"i64.const {v}", "f64.reinterpret_i64"]
    if t == "v128":
        lane = arg.get("lane_type")
        vals = v if isinstance(v, list) else []
        if not vals or any(not str(x).lstrip("-").isdigit() for x in vals):
            return None
        shape = {"i8": "i8x16", "i16": "i16x8", "i32": "i32x4", "i64": "i64x2",
                 "f32": "i32x4", "f64": "i64x2"}.get(lane)
        if not shape:
            return None
        return [f"v128.const {shape} " + " ".join(str(x) for x in vals)]
    if t in ("externref", "funcref", "anyref", "exnref", "nullref", "nullfuncref",
             "nullexternref", "eqref", "structref", "arrayref", "i31ref"):
        if v == "null":
            heap = {"externref": "extern", "funcref": "func", "anyref": "any",
                    "exnref": "exn", "nullref": "none", "nullfuncref": "nofunc",
                    "nullexternref": "noextern", "eqref": "eq",
                    "structref": "struct", "arrayref": "array", "i31ref": "i31"}[t]
            return [f"ref.null {heap}"]
        return None
    return None


def _calls_for(mod, commands, module_name):
    """`_start` body for `mod` from the commands that follow it."""
    exports = mod.exports()
    normal, trapping = [], []
    for c in commands:
        kind = c.get("type")
        if kind not in ("assert_return", "action", "assert_trap", "assert_exhaustion"):
            continue
        act = c.get("action") or {}
        if act.get("type") != "invoke":
            continue
        if act.get("module") and act.get("module") != module_name:
            continue
        ex = exports.get(act.get("field"))
        if not ex or ex[0] != "func":
            continue
        fn = mod.func(ex[1])
        if fn is None:
            continue
        lines = []
        for a in act.get("args", []):
            cl = _const(a)
            if cl is None:
                lines = None
                break
            lines += cl
        if lines is None:
            continue
        lines.append(f"call {fn.name}")
        lines += ["drop"] * len(fn.results)
        (trapping if kind in ("assert_trap", "assert_exhaustion") else normal).append(lines)
    body = [ln for call in normal[:MAX_CALLS] for ln in call]
    if trapping:
        body += trapping[0]
    return body or None


def _from_wast(path):
    out = []
    with tempfile.TemporaryDirectory(prefix="ffl_wast_") as d:
        j = os.path.join(d, "s.json")
        r = subprocess.run([W.wabt_tool("wast2json"), "--enable-all", path, "-o", j],
                           capture_output=True, env=W._TOOL_ENV, timeout=120)
        if r.returncode != 0 or not os.path.exists(j):
            return out
        with open(j) as f:
            cmds = json.load(f)["commands"]
        mods = [(i, c) for i, c in enumerate(cmds) if c["type"] == "module"]
        for k, (i, c) in enumerate(mods):
            end = mods[k + 1][0] if k + 1 < len(mods) else len(cmds)
            try:
                with open(os.path.join(d, c["filename"]), "rb") as f:
                    data = f.read()
            except OSError:
                continue
            wat = W.wasm_to_wat(data)
            mod = W.parse_module(wat) if wat else None
            if mod is None:
                continue
            calls = _calls_for(mod, cmds[i + 1:end], c.get("name"))
            text = W.canonicalize_binary(data, calls)
            if text and len(text) <= MAX_BYTES:
                out.append((f"{os.path.basename(path)}#{k}", text,
                            {"origin": "spec", "line": c.get("line"),
                             "calls": len(calls or [])}))
    return out


def _from_text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            src = f.read()
    except OSError:
        return []
    if "(module" not in src:
        return []
    # wabt's .txt tests that expect an error say so in their header.
    if re.search(r"^;;; ERROR:", src, re.M) or "assert_" in src:
        return []
    text = W.canonicalize(src)
    if text and len(text) <= MAX_BYTES:
        return [(os.path.basename(path), text, {"origin": "wabt-test"})]
    return []


def _from_binary(path):
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return []
    if not data.startswith(b"\0asm"):
        return []
    text = W.canonicalize_binary(data)
    if text and len(text) <= MAX_BYTES:
        return [(os.path.basename(path), text, {"origin": "regression"})]
    return []


def collect(paths, jobs=12):
    """[(identifier, canonical text, extra metadata)] from every .wast,
    .txt and .wasm under `paths`. Identifiers are relative to the root
    they were found under and prefixed with its name."""
    work = []
    for root in paths:
        if not os.path.isdir(root):
            continue
        tag = os.path.basename(os.path.normpath(root))
        for dirpath, _, files in os.walk(root):
            for fn in files:
                p = os.path.join(dirpath, fn)
                rel = os.path.relpath(p, root)
                if fn.endswith(".wast"):
                    work.append((tag, rel, _from_wast, p))
                elif fn.endswith(".wat") or (fn.endswith(".txt") and "/test/" in p + "/"
                                             and "testsuite" not in p):
                    work.append((tag, rel, _from_text, p))
                elif fn.endswith(".wasm"):
                    work.append((tag, rel, _from_binary, p))

    def run(item):
        tag, rel, fn, p = item
        try:
            return [(f"{tag}/{os.path.dirname(rel)}/{ident}".replace("//", "/"), t, m)
                    for ident, t, m in fn(p)]
        except Exception:
            return []

    seen, out = set(), []
    with ThreadPoolExecutor(jobs) as ex:
        for res in ex.map(run, work):
            for ident, text, meta in res:
                if text in seen:
                    continue
                seen.add(text)
                out.append((ident, text, meta))
    return out


def parse_metadata(text):
    """Per-seed metadata the fusion strategies and pre-analysis read."""
    mod = W.parse_module(text)
    if mod is None:
        return {"type": "wat", "extension": ".wat"}
    funcs = mod.funcs()
    return {
        "type": "wat",
        "extension": ".wat",
        "functions": [f.name for f in funcs],
        "globals": sorted(mod.globals()),
        "declarations": [f.name for f in funcs] + sorted(mod.globals()),
        "has_declaration": bool(funcs),
        "has_memory": bool(mod.of("memory")),
        "has_table": bool(mod.of("table")),
        "variables": sorted({n for f in funcs for n, _ in f.params + f.locals}),
        "dataflows": [],
        "features": sorted(features(text)),
    }


_FEATURE_MARKERS = [
    ("simd", re.compile(r"\bv128\b|\b[if](8x16|16x8|32x4|64x2)\.")),
    ("relaxed-simd", re.compile(r"\.relaxed_")),
    ("gc", re.compile(r"\b(struct|array|i31)\.|\(rec\b|\bsub\b|\bref\.(test|cast)\b|\bany\.convert|\bextern\.convert")),
    ("function-references", re.compile(r"\bcall_ref\b|\bref\.as_non_null\b|\bbr_on_(non_)?null\b|\(ref\s+(\$|func|extern)")),
    ("exceptions", re.compile(r"\b(try_table|throw_ref|throw|try|catch|delegate|rethrow)\b|\(tag\b")),
    ("tail-call", re.compile(r"\breturn_call")),
    ("memory64", re.compile(r"\(memory\s+\$\S+\s+i64\b|\(table\s+\$\S+\s+i64\b")),
    ("multi-memory", re.compile(r"\(memory\s+\$M[1-9]")),
    ("threads", re.compile(r"\bshared\b|\.atomic\.|memory\.atomic")),
    ("wide-arithmetic", re.compile(r"\bi64\.(add128|sub128|mul_wide)")),
    ("custom-page-sizes", re.compile(r"\(pagesize\b")),
]


def features(text):
    return {name for name, rx in _FEATURE_MARKERS if rx.search(text)}


def save(db_path, seeds):
    """Replace the collected seeds in `db_path`. Injected bug-corpus rows
    and the pruned-seeds table survive: both are re-applied by hand, and a
    rescan that dropped them is how a pruned corpus quietly regrows."""
    import sqlite3
    from core.parser import pruned_identifiers
    pruned = pruned_identifiers(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute("""CREATE TABLE IF NOT EXISTS seeds (
        id INTEGER PRIMARY KEY AUTOINCREMENT, identifier TEXT UNIQUE,
        content TEXT, metadata TEXT)""")
    conn.execute("DELETE FROM seeds WHERE json_extract(metadata, '$.type') = 'wat'")
    n = 0
    for ident, text, extra in seeds:
        if ident in pruned:
            continue
        meta = parse_metadata(text)
        meta.update(extra)
        meta["filename"] = ident
        try:
            conn.execute("INSERT INTO seeds (identifier, content, metadata) VALUES (?,?,?)",
                         (ident, text, json.dumps(meta)))
            n += 1
        except sqlite3.IntegrityError:
            pass
    conn.commit()
    conn.close()
    print(f"Saved {n} WAT seeds to {db_path}")
    return db_path


def default_roots():
    """Every seed source the three adapters' checkouts provide. All three
    collect from all of them: they consume the same language, and a WAMR
    regression input is as good a parent for a WasmEdge run as for WAMR."""
    roots = [
        os.path.join(_ROOT, "projects", "wabt", "wabt-src", "third_party", "testsuite"),
        os.path.join(_ROOT, "projects", "wabt", "wabt-src", "test"),
        os.path.join(_ROOT, "projects", "wamr", "wamr-src", "tests", "regression"),
        os.path.join(_ROOT, "projects", "wasmedge", "wasmedge-src", "test"),
    ]
    return [r for r in roots if os.path.isdir(r)]
