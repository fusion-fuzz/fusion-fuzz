"""Mojo fusion strategies."""

import random
import re

from core.fusion.base import (
    FusionStrategy, Seed, DataflowFusion, DeclarationFusion, StateFusion,
)


# ---------------------------------------------------------------------------
# Mojo
# ---------------------------------------------------------------------------
#
# Mojo is Python-shaped: indentation-scoped blocks, `def`/`struct`/`trait`/
# `alias`/`var` at column 0, `from x import y`, and a `def main()` entry
# point (the stdlib tests' main is `TestSuite.discover_tests[
# __functions_in_module()]().run()`, which runs every `test_*` function in
# the module by reflection). Python's `ast` cannot parse it, so the text
# model below is its own: a file is a list of column-0 chunks (leading
# comments + decorators + header + indented body), and the donor's
# module-level names get a `_d` suffix so two files can share a module.
#
#   dataflow     host chunks + renamed donor chunks; one main whose body is
#                the host's followed by the donor's, with one donor local
#                initialised from a host local of the same declared type.
#   state        the donor main's body spliced into the host main at a
#                statement boundary (indentation-aware), locals renamed.
#   declaration  the donor's declarations imported and one of its
#                functions (or a struct constructor) called from the host
#                main with literal or host arguments.

_MOJO_KW = frozenset("""
def struct trait alias var comptime return if elif else for while in not and or
is pass break continue raise raises try except finally with as import from
True False None self Self ref mut out owned read var let fn async await yield
lambda global nonlocal del assert class print len range Int String Bool Float64
Float32 Int32 Int64 UInt8 UInt32 UInt64 List Dict Set Optional Tuple SIMD
""".split())
_MOJO_HEADER_RE = re.compile(r'^(?:(def|struct|trait|alias|var|comptime)\s+([A-Za-z_]\w*)|(from|import)\s)')
_MOJO_MAIN_RE = re.compile(r'^def\s+main\s*\(([^)]*)\)\s*(->\s*[^:]+)?\s*(raises)?\s*:')
_MOJO_VAR_RE = re.compile(r'^(\s*)var\s+([A-Za-z_]\w*)\s*(?::\s*([^=]+?))?\s*=\s*(.+)$')
_MOJO_ASSIGN_RE = re.compile(r'^(\s*)([A-Za-z_]\w*)\s*=\s*[^=].*$')
_MOJO_DEF_SIG_RE = re.compile(r'^def\s+([A-Za-z_]\w*)\s*(\[[^\]]*\])?\s*\(([^)]*)\)\s*(->\s*([^:]+?))?\s*(raises)?\s*:')
_MOJO_LITERALS = {"Int": "7", "Int32": "Int32(7)", "Int64": "Int64(7)", "UInt8": "UInt8(7)",
                  "UInt32": "UInt32(7)", "UInt64": "UInt64(7)", "Float64": "1.5", "Float32": "Float32(1.5)",
                  "Bool": "True", "String": '"ffl"', "StringLiteral": '"ffl"', "StringSlice": '"ffl"'}


class _MojoChunk:
    __slots__ = ("kind", "name", "lines", "header_idx")

    def __init__(self, kind, name, lines, header_idx):
        self.kind, self.name, self.lines, self.header_idx = kind, name, lines, header_idx

    def text(self):
        return "\n".join(self.lines)


def _mojo_chunks(code: str):
    """Column-0 chunks of a module. Leading comment/blank lines and
    decorators attach to the header that follows them; a chunk runs until
    the next column-0 line that is not blank, not a comment and not
    indented. kind: import | main | def | struct | trait | alias | var |
    other."""
    lines = code.splitlines()
    chunks, cur, i = [], [], 0
    pending = []          # leading comments / decorators waiting for a header

    def close():
        nonlocal cur
        if cur:
            chunks.append(cur)
            cur = []

    depth = 0             # bracket depth: a column-0 line inside (...) continues
    while i < len(lines):
        ln = lines[i]
        col0 = ln and not ln[0].isspace()
        if depth > 0 and ln.strip():
            (cur if cur else pending).append(ln)
            code = re.sub(r'#.*$', '', ln)
            code = re.sub(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'', '', code)
            depth = max(0, depth + code.count("(") + code.count("[") + code.count("{")
                        - code.count(")") - code.count("]") - code.count("}"))
            i += 1
            continue
        if not ln.strip():
            (cur if cur else pending).append(ln)
        elif col0 and ln.lstrip().startswith("#"):
            # a comment at column 0: part of the current body only when an
            # indented line follows it directly
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if cur and j < len(lines) and lines[j][0].isspace():
                cur.append(ln)
            else:
                close(); pending.append(ln)
        elif col0 and ln.startswith("@"):
            close(); pending.append(ln)
        elif col0:
            close()
            cur = pending + [ln]; pending = []
        else:
            (cur if cur else pending).append(ln)
        if ln.strip() and not ln.lstrip().startswith("#"):
            code = re.sub(r'#.*$', '', ln)
            code = re.sub(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'', '', code)
            depth = max(0, depth + code.count("(") + code.count("[") + code.count("{")
                        - code.count(")") - code.count("]") - code.count("}"))
        i += 1
    close()
    if pending:
        chunks.append(pending)

    out = []
    for ls in chunks:
        header_idx = next((k for k, l in enumerate(ls) if l and not l[0].isspace()
                           and not l.lstrip().startswith("#") and not l.startswith("@")), None)
        if header_idx is None:
            out.append(_MojoChunk("other", None, ls, None)); continue
        h = ls[header_idx]
        if _MOJO_MAIN_RE.match(h):
            out.append(_MojoChunk("main", "main", ls, header_idx)); continue
        m = _MOJO_HEADER_RE.match(h)
        if not m:
            out.append(_MojoChunk("other", None, ls, header_idx)); continue
        if m.group(3):
            out.append(_MojoChunk("import", None, ls, header_idx))
        else:
            out.append(_MojoChunk(m.group(1), m.group(2), ls, header_idx))
    return out


def _mojo_rename(text: str, names, suffix="_d"):
    if not names:
        return text
    rx = re.compile(r'\b(' + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + r')\b')
    return rx.sub(lambda m: m.group(1) + suffix, text)


def _mojo_body(chunk):
    """(header line, body lines) of a main chunk, body re-indented to 4."""
    header = chunk.lines[chunk.header_idx]
    body = chunk.lines[chunk.header_idx + 1:]
    while body and not body[-1].strip():
        body.pop()
    indents = [len(l) - len(l.lstrip()) for l in body if l.strip()]
    base = min(indents) if indents else 4
    fixed = []
    for l in body:
        if not l.strip():
            fixed.append("")
        else:
            fixed.append("    " + l[base:] if len(l) - len(l.lstrip()) >= base else "    " + l.lstrip())
    return header, fixed


def _mojo_locals(body_lines):
    """[(name, type-or-None, line index)] of `var` declarations at the
    body's top level (indent 4)."""
    out = []
    for i, l in enumerate(body_lines):
        m = _MOJO_VAR_RE.match(l)
        if m and len(m.group(1)) == 4:
            out.append((m.group(2), (m.group(3) or "").strip() or None, i))
    return out


def _mojo_statement_starts(body_lines):
    """Indices of body lines that begin a top-level statement of the body
    (indent 4, not a continuation, not an else/elif/except/finally)."""
    starts, depth = [], 0
    for i, l in enumerate(body_lines):
        s = l.strip()
        if s and len(l) - len(l.lstrip()) == 4 and depth == 0 and \
                not re.match(r'(else|elif|except|finally|case)\b', s) and not s.startswith("#"):
            starts.append(i)
        code = re.sub(r'#.*$', '', l)
        code = re.sub(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'', '', code)
        depth += code.count("(") + code.count("[") + code.count("{") \
            - code.count(")") - code.count("]") - code.count("}")
        depth = max(depth, 0)
    return starts


class MojoFusionStrategy(DataflowFusion, FusionStrategy):
    LANGUAGE = "mojo"
    _MAX_LINES = 1500
    _SUFFIX = "_d"

    def __init__(self, project_root="projects/mojo", lightweight: bool = False):
        self.project_root = project_root
        self.lightweight = lightweight

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        if len(parent_a.content) + len(parent_b.content) > 400_000:
            return False
        return (parent_a.content.count("\n") + parent_b.content.count("\n")) <= self._MAX_LINES

    # ── shared pieces ──────────────────────────────────────────────────

    def _split(self, code):
        chunks = _mojo_chunks(code)
        imports = [c for c in chunks if c.kind == "import"]
        mains = [c for c in chunks if c.kind == "main"]
        decls = [c for c in chunks if c.kind not in ("import", "main")]
        return imports, (mains[0] if mains else None), decls

    def _donor_names(self, decls):
        return {c.name for c in decls if c.name and c.name not in _MOJO_KW}

    def _import_donor(self, donor_code):
        """Donor split with its module-level names suffixed everywhere in
        the donor text (declarations, references, its main)."""
        imports, main, decls = self._split(donor_code)
        names = self._donor_names(decls)
        # names the donor imports keep their spelling: they are the same
        # symbols in the host
        imported = set()
        for c in imports:
            # whole chunk: `from m import (\n a,\n b as c,\n)` spans lines
            body = re.sub(r'#.*', '', c.text()).split("import", 1)[-1]
            for m in re.finditer(r'\b([A-Za-z_]\w*)\b', body):
                imported.add(m.group(1))
        names -= imported
        renamed = _mojo_rename(donor_code, names, self._SUFFIX)
        imports, main, decls = self._split(renamed)
        return imports, main, decls, names

    def _merge_imports(self, host_imports, donor_imports):
        seen, out = set(), []
        for c in host_imports + donor_imports:
            key = "\n".join(l.strip() for l in c.lines if l.strip() and not l.strip().startswith("#"))
            if key in seen:
                continue
            seen.add(key)
            out.append(c.text())
        return out

    def _rename_locals(self, body_lines, host_locals):
        """Donor main-body locals get the suffix when they collide with a
        host local (a second `var x` in the same scope is an error)."""
        hosts = {n for n, _t, _i in host_locals}
        collide = {n for n, _t, _i in _mojo_locals(body_lines) if n in hosts}
        if not collide:
            return body_lines
        return _mojo_rename("\n".join(body_lines), collide, self._SUFFIX).split("\n")

    def _bridge(self, host_locals, donor_body, before_idx=None):
        """Initialise one donor local from a host local of the same declared
        type (or, failing that, the same base name); returns the edited
        body and the tag applied."""
        cands = []
        for dn, dt, di in _mojo_locals(donor_body):
            for hn, ht, hi in host_locals:
                if before_idx is not None and hi >= before_idx:
                    continue
                if hn == dn:
                    continue
                if dt and ht and dt == ht:
                    cands.append((2, dn, di, hn))
                elif dt is None and ht is None and dn.rstrip(self._SUFFIX) == hn:
                    cands.append((1, dn, di, hn))
        if not cands:
            return donor_body, False
        best = max(c[0] for c in cands)
        _s, dn, di, hn = random.choice([c for c in cands if c[0] == best])
        m = _MOJO_VAR_RE.match(donor_body[di])
        typ = f": {m.group(3).strip()}" if m.group(3) else ""
        donor_body = list(donor_body)
        donor_body[di] = f"{m.group(1)}var {dn}{typ} = {hn}  {self._tag('dataflow')}"
        return donor_body, True

    def _main_header(self, host_main, donor_main):
        hh = host_main.lines[host_main.header_idx] if host_main else "def main():"
        needs_raises = "raises" in hh or (donor_main is not None and
                                          "raises" in donor_main.lines[donor_main.header_idx])
        hh = re.sub(r'\s*raises\s*:', ":", hh)
        if needs_raises:
            hh = hh[:-1].rstrip() + " raises:"
        return hh

    def _assemble(self, imports, host_decls, donor_decls, main_header, body):
        parts = []
        if imports:
            parts.append("\n".join(imports))
        for c in host_decls + donor_decls:
            parts.append(c.text())
        parts.append(main_header + "\n" + "\n".join(body if body else ["    pass"]))
        return "\n\n".join(p for p in parts if p.strip()) + "\n"

    def _child(self, code, host, donor, mode, description):
        return Seed(content=code, metadata={
            "parents": [host.id, donor.id], "type": "mojo", "extension": ".mojo",
            "mode": mode, "description": description})

    # ── dataflow ───────────────────────────────────────────────────────

    def _build_dataflow_fused(self, host: Seed, donor: Seed, direction: str):
        h_imports, h_main, h_decls = self._split(host.content)
        d_imports, d_main, d_decls, _names = self._import_donor(donor.content)
        if h_main is None and d_main is None:
            return None
        imports = self._merge_imports(h_imports, d_imports)
        header = self._main_header(h_main, d_main)
        _hh, h_body = _mojo_body(h_main) if h_main else ("", [])
        _dh, d_body = _mojo_body(d_main) if d_main else ("", [])
        host_locals = _mojo_locals(h_body)
        d_body = self._rename_locals(d_body, host_locals)
        if d_body and h_body and "\n".join(d_body).strip() == "\n".join(h_body).strip():
            d_body = []          # both mains are the TestSuite runner: once is enough
        d_body, bridged = self._bridge(host_locals, d_body)
        # a `return` at the host body's top level would skip the donor
        h_body = [l for l in h_body if not re.match(r'\s{4}return\b', l)] if d_body else h_body
        body = h_body + ([f"    {self._tag('dataflow')}"] + d_body if d_body else [])
        code = self._assemble(imports, h_decls, d_decls, header, body)
        return self._child(code, host, donor, f"df_{direction}",
                           f"Mojo dataflow fusion {host.id} + {donor.id} ({direction}, bridge={bridged})")


class MojoStateFusionStrategy(StateFusion, MojoFusionStrategy):
    """Donor main body spliced into the host main at a statement boundary."""

    def _build_state_fused(self, host: Seed, donor: Seed, direction: str):
        h_imports, h_main, h_decls = self._split(host.content)
        d_imports, d_main, d_decls, _names = self._import_donor(donor.content)
        if h_main is None or d_main is None:
            return None
        _hh, h_body = _mojo_body(h_main)
        _dh, d_body = _mojo_body(d_main)
        if not d_body or "\n".join(d_body).strip() == "\n".join(h_body).strip():
            return None
        starts = _mojo_statement_starts(h_body)
        cut = random.choice(starts + [len(h_body)]) if starts else len(h_body)
        host_locals = _mojo_locals(h_body)
        d_body = self._rename_locals(d_body, host_locals)
        d_body, bridged = self._bridge(host_locals, d_body, before_idx=cut)
        body = h_body[:cut] + [f"    {self._tag('state')}"] + d_body + h_body[cut:]
        code = self._assemble(self._merge_imports(h_imports, d_imports), h_decls, d_decls,
                              self._main_header(h_main, d_main), body)
        return self._child(code, host, donor, f"state_{direction}",
                           f"Mojo state fusion {host.id} + {donor.id} at line {cut} (bridge={bridged})")


class MojoDeclarationFusionStrategy(DeclarationFusion, MojoFusionStrategy):
    """Donor declarations imported; one donor function (or struct
    constructor) called from the host main with literal or host values."""

    def _call_for(self, chunk, host_locals):
        h = chunk.lines[chunk.header_idx]
        if chunk.kind == "def":
            m = _MOJO_DEF_SIG_RE.match(h)
            if not m:
                return None
            name, params, ret, raises = m.group(1), m.group(3).strip(), m.group(5), m.group(6)
            args = []
            for p in [x.strip() for x in params.split(",") if x.strip()]:
                p = re.sub(r'^(mut|read|owned|ref|out|var)\s+', '', p)
                if "=" in p:
                    continue                     # defaulted: leave it out
                pname, _, ptype = p.partition(":")
                ptype = ptype.strip().split("=")[0].strip()
                same = [hn for hn, ht, _i in host_locals if ht == ptype]
                if same:
                    args.append(random.choice(same))
                elif ptype in _MOJO_LITERALS:
                    args.append(_MOJO_LITERALS[ptype])
                else:
                    return None
            call = f"{name}({', '.join(args)})"
            return (f"_ = {call}" if ret else call), bool(raises)
        if chunk.kind == "struct" and "[" not in h and \
                re.search(r'def __init__\(\s*out self\s*\)', chunk.text()):
            return f"_ = {chunk.name}()", False
        return None

    def _build_declaration_fused(self, host: Seed, donor: Seed, direction: str):
        h_imports, h_main, h_decls = self._split(host.content)
        d_imports, d_main, d_decls, _names = self._import_donor(donor.content)
        if h_main is None or not d_decls:
            return None
        _hh, h_body = _mojo_body(h_main)
        host_locals = _mojo_locals(h_body)
        calls = [cr for cr in (self._call_for(d, host_locals) for d in d_decls
                               if d.kind in ("def", "struct")) if cr]
        if not calls:
            return None
        call, raises = random.choice(calls)
        starts = _mojo_statement_starts(h_body)
        cut = random.choice(starts + [len(h_body)]) if starts else len(h_body)
        body = h_body[:cut] + [f"    {call}  {self._tag('declaration')}"] + h_body[cut:]
        header = self._main_header(h_main, d_main)
        if raises and "raises" not in header:
            header = header[:-1].rstrip() + " raises:"
        code = self._assemble(self._merge_imports(h_imports, d_imports), h_decls, d_decls, header, body)
        return self._child(code, host, donor, f"decl_{direction}",
                           f"Mojo declaration fusion {host.id} + {donor.id}: {call[:40]}")
