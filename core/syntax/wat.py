"""
WebAssembly text (WAT) model for the wabt, wasmedge and wamr adapters.

Why a canonical form, and why wabt makes it
-------------------------------------------
Hand-written WAT refers to almost everything by number: `call 3`,
`local.get 0`, `br 1`, `(elem (i32.const 0) 0 1 2)`. Merging two such
modules is index arithmetic — the donor's function indices shift by the
host's function count, but imported functions come first in the index
space, so the host's shift too once the donor brings imports — and every
instruction kind has its own index space. Getting that right means
re-implementing WAT's whole name resolution.

wabt already has it. A module round-tripped through
`wat2wasm --enable-all` and `wasm2wat --enable-all --generate-names` comes
back with every function, type, table, memory, global, element and data
segment, tag, local and label named, every reference to one written by
name (`call $f3`, `call_indirect $T0 (type $t2)`, `br $B0`), and every
instruction flat on its own line. On that form a merge is a rename and a
concatenation: suffix every donor `$id`, keep the two field lists, and the
two programs sit in one module without touching an index.

So every seed is canonicalised before a strategy reads it (cached by
content), and the strategies emit the same shape, which is what lets a
fused child be fused again.

Three further normalisations make a module runnable on all three engines:

  imports   are lowered to definitions. Spec tests import from
            "spectest", LLM translations from "wasi_snapshot_preview1";
            wasmedge and iwasm refuse to instantiate a module whose
            imports they cannot satisfy, so a function import becomes a
            function returning zeros, a global import a global holding
            zero, a memory or table import the same memory or table.
  _start    is the entry point every engine runs by default (wasmedge,
            iwasm) or can be told to (wasm-interp --run-export). A module
            without one gets a `_start` calling each exported function
            that takes no parameters.
  memory 0  is shared on merge rather than duplicated: the donor's
            implicit memory operations already address memory 0, which is
            the host's, so dropping the donor's own memory definition
            makes the two halves read and write the same bytes — a real
            producer-consumer channel, not a side by side.
"""

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: Value types a constant can be made for.
NUMERIC = ("i32", "i64", "f32", "f64", "v128")

_ZERO = {
    "i32": "i32.const 0", "i64": "i64.const 0",
    "f32": "f32.const 0", "f64": "f64.const 0",
    "v128": "v128.const i64x2 0 0",
}

# ---------------------------------------------------------------------------
# wabt tools
# ---------------------------------------------------------------------------

def wabt_tool(name: str) -> str:
    """Path of a wabt tool: $FFL_WABT_BIN, then the adapter's own build,
    then PATH. The build is the sanitized one; that is fine for
    canonicalisation (a wabt crash there just means "no canonical form")."""
    env = os.environ.get("FFL_WABT_BIN")
    cands = []
    if env:
        cands.append(os.path.join(env, name))
    cands.append(os.path.join(_ROOT, "projects", "wabt", "wabt-build", name))
    for c in cands:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return shutil.which(name) or name


#: ASan must not abort canonicalisation on a leak report, and wabt's
#: allocator is leaky by design at exit.
_TOOL_ENV = dict(os.environ,
                 ASAN_OPTIONS="detect_leaks=0:abort_on_error=0",
                 UBSAN_OPTIONS="halt_on_error=1")


def _run(args, timeout=20, data=None):
    try:
        r = subprocess.run(args, capture_output=True, timeout=timeout,
                           env=_TOOL_ENV, input=data)
        return r.returncode, r.stdout, r.stderr.decode("utf-8", "replace")
    except (OSError, subprocess.SubprocessError) as e:
        return 1, b"", str(e)


def wat_to_wasm(text: str, features=("--enable-all",)) -> Tuple[Optional[bytes], str]:
    with tempfile.TemporaryDirectory(prefix="ffl_wat_") as d:
        src, out = os.path.join(d, "m.wat"), os.path.join(d, "m.wasm")
        with open(src, "w", encoding="utf-8") as f:
            f.write(text)
        rc, _, err = _run([wabt_tool("wat2wasm"), *features, src, "-o", out])
        if rc != 0 or not os.path.exists(out):
            return None, err
        with open(out, "rb") as f:
            return f.read(), err


def wasm_to_wat(data: bytes) -> Optional[str]:
    with tempfile.TemporaryDirectory(prefix="ffl_wat_") as d:
        src = os.path.join(d, "m.wasm")
        with open(src, "wb") as f:
            f.write(data)
        rc, out, _ = _run([wabt_tool("wasm2wat"), "--enable-all",
                           "--generate-names", src])
        if rc != 0:
            return None
        return out.decode("utf-8", "replace")


# ---------------------------------------------------------------------------
# s-expression scanning
# ---------------------------------------------------------------------------

def _skip_string(s, i):
    """Index just past the string literal starting at s[i] == '"'."""
    i += 1
    n = len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            i += 2
            continue
        if c == '"':
            return i + 1
        i += 1
    return n


def _skip_block_comment(s, i):
    """Index just past the (possibly nested) `(; ... ;)` at s[i]."""
    depth, n = 0, len(s)
    while i < n:
        if s.startswith("(;", i):
            depth += 1
            i += 2
        elif s.startswith(";)", i):
            depth -= 1
            i += 2
            if depth == 0:
                return i
        else:
            i += 1
    return n


def matching_paren(s: str, i: int) -> int:
    """Index of the `)` closing the `(` at s[i], skipping strings and
    comments; -1 when unbalanced."""
    depth, n = 0, len(s)
    while i < n:
        c = s[i]
        if c == '"':
            i = _skip_string(s, i)
            continue
        if s.startswith(";;", i):
            j = s.find("\n", i)
            i = n if j < 0 else j
            continue
        if s.startswith("(;", i):
            i = _skip_block_comment(s, i)
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def top_level_forms(s: str) -> List[str]:
    """The parenthesised forms at depth 0 of `s`."""
    out, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        if c == '"':
            i = _skip_string(s, i)
        elif s.startswith(";;", i):
            j = s.find("\n", i)
            i = n if j < 0 else j
        elif s.startswith("(;", i):
            i = _skip_block_comment(s, i)
        elif c == "(":
            j = matching_paren(s, i)
            if j < 0:
                break
            out.append(s[i:j + 1])
            i = j + 1
        else:
            i += 1
    return out


_IDCHARS = r"0-9A-Za-z!#$%&'*+\-./:<=>?@\\^_`|~"
_ID_RE = re.compile(r'\$(?:"(?:[^"\\]|\\.)*"|[' + _IDCHARS + r']+)')


def ids_in(s: str) -> List[str]:
    """Every `$id` outside strings and comments, in order."""
    out = []
    for kind, tok in _tokens(s):
        if kind == "code":
            out.extend(m.group(0) for m in _ID_RE.finditer(tok))
    return out


def _tokens(s):
    """Split into ('code'|'str'|'comment', text) runs."""
    i, n, start = 0, len(s), 0
    while i < n:
        c = s[i]
        if c == '"' or s.startswith(";;", i) or s.startswith("(;", i):
            # A `$"quoted id"` is code, not a string.
            if c == '"' and i > 0 and s[i - 1] == "$":
                j = _skip_string(s, i)
                i = j
                continue
            if start < i:
                yield "code", s[start:i]
            if c == '"':
                j = _skip_string(s, i)
                yield "str", s[i:j]
            elif s.startswith(";;", i):
                j = s.find("\n", i)
                j = n if j < 0 else j
                yield "comment", s[i:j]
            else:
                j = _skip_block_comment(s, i)
                yield "comment", s[i:j]
            i = start = j
            continue
        i += 1
    if start < n:
        yield "code", s[start:]


def rename_ids(s: str, mapping: Dict[str, str]) -> str:
    """Replace `$id` tokens per `mapping` (keys and values include `$`)."""
    if not mapping:
        return s
    parts = []
    for kind, tok in _tokens(s):
        if kind == "code":
            tok = _ID_RE.sub(lambda m: mapping.get(m.group(0), m.group(0)), tok)
        parts.append(tok)
    return "".join(parts)


def suffix_id(ident: str, suffix: str) -> str:
    if ident.startswith('$"'):
        return ident[:-1] + suffix + '"'
    return ident + suffix


# ---------------------------------------------------------------------------
# module model
# ---------------------------------------------------------------------------

_KIND_RE = re.compile(r"\(\s*([a-z_]+)")


@dataclass
class Func:
    name: str
    header: str                    # `(func $f (type $t) (param ...) (result ...)`
    locals: List[Tuple[str, str]]  # [(name, type)]
    body: List[str]                # flat instruction lines
    params: List[Tuple[str, str]] = field(default_factory=list)
    results: List[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [self.header]
        for n, t in self.locals:
            lines.append(f"    (local {n} {t})")
        lines.extend("    " + b.strip() for b in self.body)
        # A trailing `;;` comment would swallow the closing paren.
        if ";;" in lines[-1]:
            lines.append("  ")
        return "\n".join(lines) + ")"

    def local_types(self) -> Dict[str, str]:
        d = dict(self.params)
        d.update(dict(self.locals))
        return d


@dataclass
class Field:
    kind: str
    text: str
    name: Optional[str] = None
    func: Optional[Func] = None

    def render(self) -> str:
        return self.func.render() if self.func is not None else self.text


def _split_header_forms(header: str):
    """(params, results) of a func header."""
    params, results = [], []
    for form in top_level_forms(header[1:]):
        inner = form[1:-1].strip()
        if inner.startswith("param"):
            rest = inner[5:].strip()
            m = re.match(r"(\$\S+)\s+(.*)$", rest, re.S)
            if m:
                params.append((m.group(1), m.group(2).strip()))
            else:
                for t in _split_types(rest):
                    params.append((None, t))
        elif inner.startswith("result"):
            results.extend(_split_types(inner[6:].strip()))
    return params, results


def _split_types(s: str) -> List[str]:
    out, i, n = [], 0, len(s)
    while i < n:
        if s[i].isspace():
            i += 1
        elif s[i] == "(":
            j = matching_paren(s, i)
            out.append(s[i:j + 1])
            i = j + 1
        else:
            j = i
            while j < n and not s[j].isspace() and s[j] not in "()":
                j += 1
            out.append(s[i:j])
            i = j
    return out


def parse_func(text: str) -> Optional[Func]:
    """A canonical (wasm2wat-shaped) func field."""
    lines = text.split("\n")
    header = lines[0].rstrip()
    rest = lines[1:]
    if not rest:
        # One-line func: `(func $f (type $t0))` — header and close together.
        header = header[:-1]
    else:
        last = rest[-1].rstrip()
        if not last.endswith(")"):
            return None
        rest[-1] = last[:-1]
    m = re.match(r"\(func\s+(\$\S+)", header)
    if not m:
        return None
    name = m.group(1)
    if header.count("(") != header.count(")") + 1:
        return None
    params, results = _split_header_forms(header)
    if any(p[0] is None for p in params):
        return None
    locs, body = [], []
    for ln in rest:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("(local") and not body:
            for form in top_level_forms(s):
                inner = form[1:-1].strip()[5:].strip()
                lm = re.match(r"(\$\S+)\s+(.*)$", inner, re.S)
                if not lm:
                    return None
                locs.append((lm.group(1), lm.group(2).strip()))
            continue
        body.append(s)
    return Func(name=name, header=header, locals=locs, body=body,
                params=params, results=results)


@dataclass
class Module:
    fields: List[Field]

    # ── lookup ──────────────────────────────────────────────────────
    def of(self, kind):
        return [f for f in self.fields if f.kind == kind]

    def funcs(self) -> List[Func]:
        return [f.func for f in self.fields if f.kind == "func" and f.func]

    def func(self, name) -> Optional[Func]:
        return next((f for f in self.funcs() if f.name == name), None)

    def exports(self) -> Dict[str, Tuple[str, str]]:
        """{export name: (kind, $id)}"""
        out = {}
        for f in self.of("export"):
            m = re.match(r'\(export\s+("(?:[^"\\]|\\.)*")\s+\((\w+)\s+(\$\S+?)\)\)', f.text)
            if m:
                out[m.group(1)[1:-1]] = (m.group(2), m.group(3))
        return out

    def entry(self) -> Optional[Func]:
        k = self.exports().get("_start")
        return self.func(k[1]) if k and k[0] == "func" else None

    def names(self) -> set:
        s = set()
        for f in self.fields:
            s.update(ids_in(f.render()))
        return s

    def globals(self) -> Dict[str, str]:
        """{$g: valtype} with `(mut T)` unwrapped."""
        out = {}
        for f in self.of("global"):
            m = re.match(r"\(global\s+(\$\S+)\s+(\(mut\s+([^()]+|\([^()]*\))\)|\S+)", f.text)
            if m:
                out[m.group(1)] = (m.group(3) or m.group(2)).strip()
        return out

    def mutable_globals(self) -> Dict[str, str]:
        out = {}
        for f in self.of("global"):
            m = re.match(r"\(global\s+(\$\S+)\s+\(mut\s+(\w+)\)", f.text)
            if m:
                out[m.group(1)] = m.group(2)
        return out

    def render(self) -> str:
        return "(module\n" + "\n".join("  " + f.render().replace("\n", "\n  ")
                                       if f.func is None else "  " + f.render()
                                       for f in self.fields) + ")\n"


def parse_module(text: str) -> Optional[Module]:
    """A module in wasm2wat's shape (or this module's own render)."""
    forms = top_level_forms(text)
    mod = next((f for f in forms if re.match(r"\(\s*module\b", f)), None)
    if mod is None:
        return None
    inner = mod[1:-1]
    inner = re.sub(r"^\s*module(\s+\$\S+)?", "", inner, count=1)
    if re.match(r"\s*(binary|quote|definition)\b", inner):
        return None
    fields = []
    for form in top_level_forms(inner):
        m = _KIND_RE.match(form)
        if not m:
            continue
        kind = m.group(1)
        nm = re.match(r"\(\s*\w+\s+(\$\S+)", form)
        name = nm.group(1) if nm and kind not in ("export", "import", "start") else None
        fl = Field(kind=kind, text=_dedent(form), name=name)
        if kind == "func":
            fl.func = parse_func(fl.text)
            if fl.func is None:
                return None
        fields.append(fl)
    return Module(fields=fields)


def _dedent(form: str) -> str:
    lines = form.split("\n")
    return "\n".join([lines[0]] + [l[2:] if l.startswith("  ") else l for l in lines[1:]])


# ---------------------------------------------------------------------------
# normalisation: imports, _start
# ---------------------------------------------------------------------------

def zero_value(t: str) -> str:
    """An instruction pushing a default value of type `t`."""
    t = t.strip()
    if t in _ZERO:
        return _ZERO[t]
    if t.endswith("ref") and t.startswith(("func", "extern", "any", "eq", "i31",
                                           "struct", "array", "exn", "none",
                                           "nofunc", "noextern", "noexn")):
        return f"ref.null {t[:-3]}"
    m = re.match(r"\(ref\s+null\s+(\S+)\)$", t)
    if m:
        return f"ref.null {m.group(1)}"
    return "unreachable"


def func_type_sig(mod: Module, type_id: str):
    """(params, results) of a `(type $t (func ...))` definition."""
    for f in mod.of("type"):
        if f.name == type_id:
            inner = re.search(r"\(func\b(.*)\)\s*\)\s*$", f.text, re.S)
            if not inner:
                inner = re.search(r"\(func\b(.*)\)", f.text, re.S)
            body = inner.group(1) if inner else ""
            ps, rs = [], []
            for form in top_level_forms(body):
                s = form[1:-1].strip()
                if s.startswith("param"):
                    rest = s[5:].strip()
                    m = re.match(r"(\$\S+)\s+(.*)$", rest, re.S)
                    ps.extend([m.group(2).strip()] if m else _split_types(rest))
                elif s.startswith("result"):
                    rs.extend(_split_types(s[6:].strip()))
            return ps, rs
    return None


def lower_imports(mod: Module) -> bool:
    """Replace every import by a definition. False when one cannot be."""
    out = []
    lowered_globals = {}
    for f in mod.fields:
        if f.kind != "import":
            out.append(f)
            continue
        m = re.match(r'\(import\s+"(?:[^"\\]|\\.)*"\s+"(?:[^"\\]|\\.)*"\s+(\(.*\))\)\s*$',
                     f.text, re.S)
        if not m:
            return False
        desc = m.group(1)
        km = re.match(r"\((\w+)\s+(\$\S+)\s*(.*)\)$", desc, re.S)
        if not km:
            return False
        kind, name, rest = km.group(1), km.group(2), km.group(3).strip()
        if kind == "func":
            tm = re.match(r"\(type\s+(\$\S+)\)", rest)
            sig = func_type_sig(mod, tm.group(1)) if tm else None
            if sig is None:
                return False
            ps, rs = sig
            params = [(f"$ffl.p{i}", t) for i, t in enumerate(ps)]
            header = (f"(func {name} {rest}"
                      + "".join(f" (param {n} {t})" for n, t in params)
                      + (f" (result {' '.join(rs)})" if rs else ""))
            body = [zero_value(t) for t in rs]
            fn = Func(name=name, header=header, locals=[], body=body,
                      params=params, results=rs)
            out.append(Field(kind="func", text="", name=name, func=fn))
        elif kind == "global":
            gt = rest
            inner = re.match(r"\(mut\s+(.*)\)$", gt, re.S)
            vt = inner.group(1).strip() if inner else gt
            lowered_globals[name] = zero_value(vt)
            out.append(Field(kind="global", name=name,
                             text=f"(global {name} {gt} ({zero_value(vt)}))"))
        elif kind in ("memory", "table", "tag"):
            if kind == "table" and re.search(r"\(ref\s+(?!null)", rest):
                return False      # a non-nullable table needs an init expr
            out.append(Field(kind=kind, name=name, text=f"({kind} {name} {rest})"))
        else:
            return False
    # A constant expression may read an imported global but not (before
    # extended-const/GC, which wabt's validator does not apply here) a
    # defined one: fold reads of a lowered global into its zero.
    if lowered_globals:
        pat = re.compile(r"\(global\.get\s+(\$\S+?)\)")
        for f in out:
            if f.kind in ("global", "elem", "data", "table"):
                f.text = pat.sub(lambda m: f"({lowered_globals[m.group(1)]})"
                                 if m.group(1) in lowered_globals else m.group(0), f.text)
    mod.fields = out
    return True


def resolve_numeric_refs(mod: Module) -> None:
    """wasm2wat writes a few constant-expression references by index even
    under --generate-names (`(elem ... (global.get 0))`): name them."""
    gl, fn = [], []
    for f in mod.fields:
        if f.kind == "import":
            m = re.search(r"\((func|global)\s+(\$\S+)", f.text)
            if m:
                (fn if m.group(1) == "func" else gl).append(m.group(2))
        elif f.kind == "global" and f.name:
            gl.append(f.name)
        elif f.kind == "func" and f.name:
            fn.append(f.name)
    def sub(m, table):
        i = int(m.group(2))
        return f"({m.group(1)} {table[i]})" if i < len(table) else m.group(0)
    for f in mod.fields:
        if f.kind in ("global", "elem", "data", "table"):
            f.text = re.sub(r"\((global\.get)\s+(\d+)\)", lambda m: sub(m, gl), f.text)
            f.text = re.sub(r"\((ref\.func)\s+(\d+)\)", lambda m: sub(m, fn), f.text)


def ensure_start(mod: Module, calls: Optional[List[str]] = None) -> bool:
    """Give the module an exported `_start: [] -> []`.

    `calls`, when given, is the body to use (instruction lines); otherwise
    every exported zero-parameter function is called and its results
    dropped. False when there is nothing to call."""
    ex = mod.exports()
    if "_start" in ex:
        fn = mod.func(ex["_start"][1]) if ex["_start"][0] == "func" else None
        if fn is not None and not fn.params and not fn.results:
            return True
        # An unusable `_start` (wrong signature, or not a function):
        # rename its export out of the way.
        for f in mod.of("export"):
            if f.text.startswith('(export "_start"'):
                f.text = f.text.replace('(export "_start"', '(export "_start.orig"', 1)
    if calls is None:
        calls = []
        for nm, (k, ident) in ex.items():
            if k != "func" or nm == "_start":
                continue
            fn = mod.func(ident)
            if fn is None or fn.params:
                continue
            calls.append(f"call {ident}")
            calls.extend(["drop"] * len(fn.results))
    if not calls:
        return False
    taken = mod.names()
    name = unique_id("$ffl_start", taken)
    mod.fields.append(Field(kind="func", text="", name=name,
                            func=Func(name=name, header=f"(func {name}",
                                      locals=[], body=list(calls))))
    mod.fields.append(Field(kind="export", text=f'(export "_start" (func {name}))'))
    return True


def unique_id(base: str, taken: set) -> str:
    if base not in taken:
        return base
    k = 1
    while f"{base}{k}" in taken:
        k += 1
    return f"{base}{k}"


# ---------------------------------------------------------------------------
# canonicalisation (cached)
# ---------------------------------------------------------------------------

_CACHE: Dict[str, Optional[str]] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 20000


def canonicalize(text: str, calls: Optional[List[str]] = None) -> Optional[str]:
    """Canonical, self-contained, `_start`-carrying form of a module, or
    None when it does not validate (or has nothing to run)."""
    key = hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()
    if calls is None:
        with _CACHE_LOCK:
            if key in _CACHE:
                return _CACHE[key]
    out = _canonicalize(text, calls)
    if calls is None:
        with _CACHE_LOCK:
            if len(_CACHE) > _CACHE_MAX:
                _CACHE.clear()
            _CACHE[key] = out
    return out


def _canonicalize(text, calls):
    data, _ = wat_to_wasm(text)
    if data is None:
        return None
    return canonicalize_binary(data, calls)


def canonicalize_binary(data: bytes, calls=None) -> Optional[str]:
    wat = wasm_to_wat(data)
    if wat is None:
        return None
    mod = parse_module(wat)
    if mod is None:
        return None
    resolve_numeric_refs(mod)
    if not lower_imports(mod):
        return None
    if not ensure_start(mod, calls):
        return None
    out = mod.render()
    # The lowering and the entry point are ours: check the result still
    # validates before it is anyone's seed.
    ok, _ = wat_to_wasm(out)
    return out if ok is not None else None


def canonical_module(text: str) -> Optional[Module]:
    c = canonicalize(text)
    return parse_module(c) if c else None


# ---------------------------------------------------------------------------
# merging
# ---------------------------------------------------------------------------

_MEM_RE = re.compile(r"^\(memory\s+(\$\S+)\s+(i64\s+)?(\d+)(?:\s+(\d+))?(\s+shared)?\)$")


def _donor_suffix(host_names: set, donor_names: set) -> str:
    k = 0
    while True:
        suf = ".d" if k == 0 else f".d{k}"
        if not any(suffix_id(n, suf) in host_names for n in donor_names):
            return suf
        k += 1


def memories_compatible(host: Module, donor: Module) -> bool:
    hm, dm = host.of("memory"), donor.of("memory")
    if not hm or not dm:
        return True
    a, b = _MEM_RE.match(hm[0].text), _MEM_RE.match(dm[0].text)
    if not a or not b:
        return False
    return bool(a.group(2)) == bool(b.group(2)) and bool(a.group(5)) == bool(b.group(5))


@dataclass
class Merge:
    module: Module
    host_entry: Optional[str]      # $id of the host's _start function
    donor_entry: Optional[str]     # renamed $id of the donor's
    donor_map: Dict[str, str]      # donor $id -> merged $id
    donor_funcs: List[str]         # merged $ids of the donor's functions
    host_funcs: List[str]


def merge(host: Module, donor: Module, entry: str = "both") -> Optional[Merge]:
    """One module holding both. Neither input is modified.

    entry: "both" makes `_start` call the host's entry then the donor's,
    "host" keeps only the host's (the donor's code is reached some other
    way — spliced or called by the strategy)."""
    if not memories_compatible(host, donor):
        return None
    hnames = host.names()
    dnames = donor.names()
    suf = _donor_suffix(hnames, dnames)
    dmap = {n: suffix_id(n, suf) for n in dnames}

    h_entry = host.entry().name if host.entry() else None
    d_entry_old = donor.entry().name if donor.entry() else None
    d_entry = dmap.get(d_entry_old) if d_entry_old else None

    fields: List[Field] = []
    for f in host.fields:
        if f.kind == "export" and f.text.startswith('(export "_start"'):
            continue
        fields.append(_copy_field(f, {}))

    # memory 0: share the host's when both have one.
    hmem = host.of("memory")
    dmem = donor.of("memory")
    drop_mem = None
    if hmem and dmem:
        a, b = _MEM_RE.match(hmem[0].text), _MEM_RE.match(dmem[0].text)
        drop_mem = dmem[0]
        dmap[dmem[0].name] = hmem[0].name
        lo = max(int(a.group(3)), int(b.group(3)))
        hi = None
        if a.group(4) and b.group(4):
            hi = max(int(a.group(4)), int(b.group(4)), lo)
        elif a.group(4) and not b.group(4):
            hi = None
        hf = next(f for f in fields if f.kind == "memory")
        hf.text = (f"(memory {a.group(1)} {a.group(2) or ''}{lo}"
                   f"{(' ' + str(hi)) if hi is not None else ''}{a.group(5) or ''})")
        hf.text = re.sub(r"\s+", " ", hf.text).replace(" )", ")")

    dtable0 = donor.of("table")[0].name if donor.of("table") else None
    host_has_table = bool(host.of("table"))
    d_start = None
    host_exports = set(host.exports())
    for f in donor.fields:
        if f is drop_mem:
            continue
        if f.kind == "export":
            m = re.match(r'\(export\s+"((?:[^"\\]|\\.)*)"(.*)$', f.text, re.S)
            if not m or m.group(1) == "_start":
                continue
            nm = m.group(1)
            new = nm + ".d"
            while new in host_exports:
                new += ".d"
            host_exports.add(new)
            fields.append(Field(kind="export",
                                text=rename_ids(f'(export "{new}"{m.group(2)}', dmap)))
            continue
        if f.kind == "start":
            d_start = rename_ids(f.text, dmap)
            continue
        nf = _copy_field(f, dmap)
        if nf.kind == "elem" and host_has_table and dtable0:
            nf.text = _explicit_elem_table(nf.text, dmap.get(dtable0, dtable0))
        fields.append(nf)

    merged = Module(fields=fields)
    body = []
    if d_start and host.of("start"):
        m = re.match(r"\(start\s+(\$\S+)\)", d_start)
        if m:
            body.append(f"call {m.group(1)}")
    elif d_start:
        merged.fields.append(Field(kind="start", text=d_start))
    if h_entry:
        body.append(f"call {h_entry}")
    if d_entry and entry == "both":
        body.append(f"call {d_entry}")
    taken = merged.names()
    name = unique_id("$ffl_start", taken)
    merged.fields.append(Field(kind="func", text="", name=name,
                               func=Func(name=name, header=f"(func {name}",
                                         locals=[], body=body or ["nop"])))
    merged.fields.append(Field(kind="export", text=f'(export "_start" (func {name}))'))
    hf = [f.name for f in host.funcs()]
    df = [dmap.get(f.name, f.name) for f in donor.funcs()]
    return Merge(module=merged, host_entry=h_entry, donor_entry=d_entry,
                 donor_map=dmap, donor_funcs=df, host_funcs=hf)


def _explicit_elem_table(text: str, table: str) -> str:
    """An active elem segment written against the implicit table 0 made to
    name the donor's table, which is no longer table 0 once the host's
    tables come first."""
    m = re.match(r"(\(elem(?:\s+\$\S+)?)\s+(.*)$", text, re.S)
    if not m:
        return text
    rest = m.group(2)
    if rest.startswith("(table") or not rest.startswith("("):
        return text            # explicit already, or passive/declarative
    return f"{m.group(1)} (table {table}) {rest}"


def _copy_field(f: Field, dmap: Dict[str, str]) -> Field:
    if f.func is not None:
        fn = f.func
        nf = Func(name=dmap.get(fn.name, fn.name),
                  header=rename_ids(fn.header, dmap),
                  locals=[(dmap.get(n, n), rename_ids(t, dmap)) for n, t in fn.locals],
                  body=[rename_ids(b, dmap) for b in fn.body],
                  params=[(dmap.get(n, n), rename_ids(t, dmap)) for n, t in fn.params],
                  results=[rename_ids(t, dmap) for t in fn.results])
        return Field(kind="func", text="", name=nf.name, func=nf)
    return Field(kind=f.kind, text=rename_ids(f.text, dmap),
                 name=dmap.get(f.name, f.name) if f.name else None)


# ---------------------------------------------------------------------------
# instruction-level helpers
# ---------------------------------------------------------------------------

_BLOCK_OPEN = ("block", "loop", "if", "try", "try_table")


def producer_type(line: str, local_types: Dict[str, str],
                  global_types: Dict[str, str]) -> Optional[str]:
    """The value type a zero-operand producer line pushes, else None:
    `T.const ...`, `local.get $x`, `global.get $g`."""
    s = line.split(";;")[0].strip()
    m = re.match(r"(i32|i64|f32|f64|v128)\.const\b", s)
    if m:
        return m.group(1)
    m = re.match(r"local\.get\s+(\$\S+)$", s)
    if m:
        return local_types.get(m.group(1))
    m = re.match(r"global\.get\s+(\$\S+)$", s)
    if m:
        return global_types.get(m.group(1))
    return None


def local_set_target(line: str) -> Optional[str]:
    m = re.match(r"local\.(?:set|tee)\s+(\$\S+)", line.strip())
    return m.group(1) if m else None


def tail_calls_to_calls(body: List[str], label: str) -> List[str]:
    """`return` and the `return_call*` forms rewritten to leave the
    function body as a block exit: for a body wrapped in
    `block {label} (result R)` with R = the function's results, `br label`
    is exactly what `return` was."""
    out = []
    for ln in body:
        s = ln.strip()
        if s == "return" or s.startswith("return "):
            out.append(f"br {label}")
        elif s.startswith("return_call_indirect"):
            out += ["call_indirect" + s[len("return_call_indirect"):], f"br {label}"]
        elif s.startswith("return_call_ref"):
            out += ["call_ref" + s[len("return_call_ref"):], f"br {label}"]
        elif s.startswith("return_call"):
            out += ["call" + s[len("return_call"):], f"br {label}"]
        else:
            out.append(ln)
    return out
