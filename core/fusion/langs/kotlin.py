"""Kotlin fusion strategies (K2 frontend + JVM IR backend)."""

import functools
import random
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from core.fusion.mutation import BaseMutator
from core.fusion.base import (
    DeclarationFusion, GenericDataflowStrategy, Seed, StateFusion,
    _unique_suffixed, pick_occurrence_count,
)
from core.fusion.langs.java import _brace_depths, _matching_brace


# ==========================================
# Kotlin
# ==========================================
#
# The seeds are the compiler's own box tests (compiler/testData/codegen/
# box): one file, top-level declarations, and a `fun box(): String` that
# returns "OK". A Kotlin file holds any number of top-level functions,
# properties and classes in one package, so the shape is Go's rather than
# Java's: the two bodies are joined at file scope, under the host's
# package and the union of both import lists, and every top-level name
# both sides declare is renamed on one side. The donor's `box` becomes
# `box_<tag>`; projects/kotlin/driver.py calls every `box`/`box_*` the
# child declares, so both halves still run.
#
# Test-infrastructure directives (`// LANGUAGE: +Feature`,
# `// WITH_REFLECT`) are comment lines at the top of the file, read by the
# driver to choose compiler flags; both sides' are kept.


def _mask(content: str) -> str:
    from core.fusion.state_analysis import _masked_text
    return _masked_text(content, "kotlin")


_KT_KEYWORDS = frozenset("""
as break class continue do else false for fun if in interface is null object
package return super this throw true try typealias typeof val var when while
by catch constructor delegate dynamic field file finally get import init param
property receiver set setparam value where actual abstract annotation companion
const crossinline data enum expect external final infix inline inner internal
lateinit noinline open operator out override private protected public reified
sealed suspend tailrec vararg it
Int Long Short Byte Double Float Char Boolean String Unit Any Nothing Array
List Map Set
box main println print
""".split())

_DIRECTIVE_RE = re.compile(r'^//\s*[A-Z][A-Z0-9_]+\b')
_FILE_ANNOT_RE = re.compile(r'@file\s*:\s*(?:\[[^\]]*\]|[\w.]+(?:\([^)]*\))?)')
_PACKAGE_RE = re.compile(r'^package\s+([\w.`]+)\s*;?\s*$')
_IMPORT_RE = re.compile(r'^import\s+([\w.`]+(?:\.\*)?)(?:\s+as\s+(\w+))?\s*;?\s*$')

_MODIFIERS = (r'(?:(?:@[\w.]+(?:\([^()\n]*(?:\([^()\n]*\)[^()\n]*)*\))?|public|private|internal|protected|'
              r'open|abstract|sealed|data|enum|annotation|inline|value|inner|external|tailrec|'
              r'operator|infix|suspend|const|lateinit|override|actual|expect|final)\s+)*')
# A top-level declaration's keyword and name. Functions and properties may
# carry type parameters and an extension receiver (`fun <T> List<T>.f`).
_TOP_DECL_RE = re.compile(
    r'^' + _MODIFIERS +
    r'(?:(?P<tkind>(?:fun\s+)?interface|class|object|typealias)\s+(?P<tname>[A-Za-z_]\w*)'
    r'|(?P<fkind>fun|val|var)\s+(?:<[^=(){}\n]*>\s*)?(?P<recv>(?:[\w.?]+(?:<[^=(){}\n]*>)?\??|\([^()\n]*\)(?:\s*->\s*[\w.?]+)?)\s*\.)?'
    r'\s*(?P<fname>[A-Za-z_]\w*))', re.M)


@dataclass
class KtUnit:
    directives: List[str]
    file_annots: List[str]
    package: Optional[str]
    imports: List[Tuple[str, Optional[str]]]   # (path, alias)
    body: str


def split_kt_file(content: str) -> KtUnit:
    """The header (directives, file annotations, package, imports) and the
    rest. Header comments that are not directives are dropped; the body
    keeps its own."""
    lines = content.splitlines()
    directives, annots, imports = [], [], []
    package = None
    i, in_block = 0, False
    while i < len(lines):
        s = lines[i].strip()
        if in_block:
            in_block = "*/" not in s
            i += 1
            continue
        if not s:
            i += 1
            continue
        if s.startswith("//"):
            if _DIRECTIVE_RE.match(s):
                directives.append(s)
            i += 1
            continue
        if s.startswith("/*"):
            in_block = "*/" not in s
            i += 1
            continue
        if s.startswith("@file"):
            found = _FILE_ANNOT_RE.findall(s)
            if not found:
                break
            annots.extend(found)
            i += 1
            continue
        m = _PACKAGE_RE.match(s)
        if m and package is None:
            package = m.group(1)
            i += 1
            continue
        m = _IMPORT_RE.match(s)
        if m:
            imports.append((m.group(1), m.group(2)))
            i += 1
            continue
        break
    return KtUnit(directives, annots, package, imports, "\n".join(lines[i:]).strip("\n"))


@dataclass
class TopDecl:
    kind: str          # "type", "fun", "val"
    name: str
    extension: bool
    start: int         # offset of the declaration's first line in the body


def top_decls(body: str) -> List[TopDecl]:
    masked = _mask(body)
    depths = _brace_depths(masked)
    out = []
    pdepth = 0
    paren = [0] * (len(masked) + 1)
    for i, c in enumerate(masked):
        paren[i] = pdepth
        if c in "([":
            pdepth += 1
        elif c in ")]":
            pdepth = max(0, pdepth - 1)
    for m in _TOP_DECL_RE.finditer(masked):
        if depths[m.start()] or paren[m.start()]:
            continue
        if m.group("tname"):
            out.append(TopDecl("type", m.group("tname"), False, m.start()))
        else:
            out.append(TopDecl("fun" if m.group("fkind") == "fun" else "val", m.group("fname"),
                               bool(m.group("recv")), m.start()))
    return out


_IDENT_RE = re.compile(r'(?<![\w`])[A-Za-z_]\w*')


def code_identifiers(text: str) -> Set[str]:
    return set(_IDENT_RE.findall(_mask(text)))


def _inner_declares(body: str, name: str) -> bool:
    """`name` is declared somewhere below file scope: a member, a local, a
    parameter, a lambda or loop binder. Renaming every bare `name` would
    rename that declaration's uses as well."""
    masked = _mask(body)
    depths = _brace_depths(masked)
    n = re.escape(name)
    rx = re.compile(r'\b(?:val|var|fun)\s+(?:<[^=(){}\n]*>\s*)?(?:[\w.?<>]+\.)?' + n + r'\b'
                    r'|[(,]\s*(?:vararg\s+|(?:private\s+|internal\s+|override\s+)?(?:val|var)\s+)?' + n + r'\s*:'
                    r'|[{,]\s*' + n + r'\s*(?:,|->)'
                    r'|\bfor\s*\(\s*' + n + r'\s+in\b'
                    r'|\bcatch\s*\(\s*' + n + r'\s*:')
    for m in rx.finditer(masked):
        if depths[m.start()] > 0 or masked[m.start()] in "(,":
            return True
    return False


def rename_kt_ident(text: str, old: str, new: str, members_too: bool = False) -> str:
    """Rename `old` outside strings and comments; a `.old` member access is
    left alone unless `members_too` (an extension's call sites)."""
    masked = _mask(text)
    spans = []
    for m in re.finditer(r'(?<![\w`$])' + re.escape(old) + r'(?![\w`])', masked):
        before = masked[:m.start()].rstrip()
        if not members_too and before.endswith(".") and not before.endswith(".."):
            continue
        spans.append(m.span())
    for s, e in reversed(spans):
        text = text[:s] + new + text[e:]
    return text


_LANGUAGE_DIR_RE = re.compile(r'^//\s*LANGUAGE\s*:\s*(.*)$')


def merge_directives(host: List[str], donor: List[str]) -> List[str]:
    """Both sides' directives; `// LANGUAGE:` feature lists are merged, the
    host's sign winning when the two disagree on a feature, and only the
    host switching a feature off."""
    feats: Dict[str, str] = {}
    other = []
    for side, lines in ((0, host), (1, donor)):
        for d in lines:
            m = _LANGUAGE_DIR_RE.match(d)
            if not m:
                other.append(d)
                continue
            for f in m.group(1).split():
                # A donor's `-Feature` (a test of the old behaviour)
                # would switch the feature off for the host's code too
                # ("the feature X is unsupported"); its `+Feature`s stay.
                if f[:1] in "+-" and f[1:] not in feats and not (side and f[0] == "-"):
                    feats[f[1:]] = f[0]
    out = list(dict.fromkeys(other))
    if feats:
        out.insert(0, "// LANGUAGE: " + " ".join(s + f for f, s in feats.items()))
    return out


_OPERATOR_NAME_RE = re.compile(
    r'(?:plus|minus|times|div|rem|mod|rangeTo|rangeUntil|unaryPlus|unaryMinus|not|inc|dec|'
    r'get|set|invoke|contains|compareTo|equals|iterator|next|hasNext|component\d+|'
    r'getValue|setValue|provideDelegate|(?:plus|minus|times|div|rem|mod)Assign)$')


@dataclass
class _Prepared:
    host: KtUnit
    donor: KtUnit
    imports: List[str] = field(default_factory=list)
    renamed: List[str] = field(default_factory=list)


def prepare_pair(host_code: str, donor_code: str, tag: str) -> _Prepared:
    """Split both files and rename every top-level collision, then merge
    the import lists so that no simple name is imported twice and no
    import shadows a top-level name of the other half."""
    hu, du = split_kt_file(host_code), split_kt_file(donor_code)
    hdecls, ddecls = top_decls(hu.body), top_decls(du.body)
    hnames = {d.name for d in hdecls}
    dnames = {d.name for d in ddecls}

    def _simple(path, alias):
        return alias or (None if path.endswith(".*") else path.rsplit(".", 1)[-1].strip("`"))

    donor_pkg = du.package
    dimports = []
    for path, alias in du.imports:
        if donor_pkg and donor_pkg != hu.package and (path == donor_pkg + ".*"
                                                        or path.rsplit(".", 1)[0] == donor_pkg):
            continue       # the donor's own package no longer exists
        dimports.append((path, alias))
    host_import_names = {_simple(p, a) for p, a in hu.imports} - {None}

    collide = (hnames & dnames) | (dnames & host_import_names)
    renamed = []
    for name in sorted(collide):
        kinds = [d for d in ddecls if d.name == name]
        ext = any(d.extension for d in kinds)
        if ext and _OPERATOR_NAME_RE.match(name) and all(d.extension for d in kinds):
            # An operator is called through its convention (`a + b`,
            # `a[i]`, `for (x in a)`), not its name: renamed, it is no
            # longer an operator ("illegal function name"). Extensions on
            # different receivers coexist; on the same one they clash.
            continue
        typ = any(d.kind == "type" for d in kinds)
        if (not typ and name != "box" and _inner_declares(du.body, name)
                and name in hnames and not _inner_declares(hu.body, name)):
            hu.body = rename_kt_ident(hu.body, name,
                                      _unique_suffixed(hu.body + du.body, name, "h" + tag),
                                      members_too=ext)
        else:
            du.body = rename_kt_ident(du.body, name, _unique_suffixed(hu.body + du.body, name, tag),
                                      members_too=ext)
        renamed.append(name)

    hnames = {d.name for d in top_decls(hu.body)}
    seen, merged = set(), []
    for path, alias in hu.imports + dimports:
        simple = _simple(path, alias)
        if simple is not None:
            if simple in seen or ((path, alias) in dimports and simple in hnames):
                continue
            seen.add(simple)
        line = f"import {path}" + (f" as {alias}" if alias else "")
        if line not in merged:
            merged.append(line)
    return _Prepared(hu, du, merged, renamed)


def _file_annots(host: List[str], donor: List[str]) -> List[str]:
    """One of each annotation, the host's first: a second `@file:JvmName`
    is "repeated annotation"."""
    seen, out = set(), []
    for a in host + donor:
        key = re.match(r'@file\s*:\s*\[?([\w.]+)', a)
        k = key.group(1) if key else a
        if k not in seen:
            seen.add(k)
            out.append(a)
    return out


def assemble(p: _Prepared, host_body: Optional[str] = None, donor_body: Optional[str] = None) -> str:
    hb = p.host.body if host_body is None else host_body
    db = p.donor.body if donor_body is None else donor_body
    head = merge_directives(p.host.directives, p.donor.directives)
    parts = []
    if head:
        parts.append("\n".join(head))
    annots = _file_annots(p.host.file_annots, p.donor.file_annots)
    pre = annots + ([f"package {p.host.package}"] if p.host.package else [])
    if pre:
        parts.append("\n".join(pre))
    if p.imports:
        parts.append("\n".join(p.imports))
    parts.extend(b for b in (hb, db) if b and b.strip())
    return "\n\n".join(parts) + "\n"


_BOX_RE = re.compile(r'^' + _MODIFIERS + r'fun\s+(box)\s*\(\s*\)\s*(?::\s*String\s*)?(\{|=)', re.M)


def box_fun(body: str):
    """(start, body_open, body_close, block) of the top-level `fun box()`:
    `block` is False for an expression body, whose extent is the rest of
    its declaration (up to the next top-level line)."""
    masked = _mask(body)
    depths = _brace_depths(masked)
    for m in _BOX_RE.finditer(masked):
        if depths[m.start()]:
            continue
        if m.group(2) == "{":
            close = _matching_brace(masked, m.end() - 1)
            if close != -1:
                return m.start(), m.end() - 1, close, True
            return None
        # Expression body: up to the next line that starts at column 0 with
        # brace and paren depth back to zero.
        i, depth = m.end(), 0
        while i < len(masked):
            c = masked[i]
            if c in "({[":
                depth += 1
            elif c in ")}]":
                depth -= 1
            elif c == "\n" and depth == 0:
                nxt = masked[i + 1:i + 2]
                if nxt and not nxt.isspace() and nxt not in ".?:&|+-*/":
                    break
            i += 1
        return m.start(), m.end() - 1, i, False
    return None


class KotlinFusionStrategy(GenericDataflowStrategy):
    """
    Kotlin dataflow fusion: the shared rename, drawing the host's names
    from its top-level `val`/`var` properties — visible unqualified to
    the donor's code once both are in one file — and preferring a donor
    variable of the same declared or literal type.
    """
    LANGUAGE = "kotlin"
    _DATAFLOW_KEYWORDS = _KT_KEYWORDS
    def __init__(self, project_root="projects/kotlin", lightweight: bool = False):
        super().__init__(mutator=BaseMutator(), lightweight=lightweight)
        self.project_root = project_root
        self.mutation = True

    # -- names ---------------------------------------------------------------

    _LOCAL_RE = re.compile(r'\b(?:val|var)\s+([a-z_]\w*)\b(?!\s*\.)')

    def _lightweight_vars(self, code: str) -> List[str]:
        names = self._LOCAL_RE.findall(_mask(code))
        return list(dict.fromkeys(n for n in names if n not in _KT_KEYWORDS))

    _VALUE_DECL_RE = re.compile(
        r'\b(?:val|var)\s+([a-z_]\w*)\b(?!\s*\.)'
        r'|[(,]\s*(?:(?:private|internal|override)\s+)?(?:val|var\s+)?([a-z_]\w*)\s*:(?!:)'
        r'|\bfor\s*\(\s*([a-z_]\w*)\s+in\b'
        r'|[{,]\s*([a-z_]\w*)\s*(?::\s*[\w.<>?]+\s*)?(?:,|->)')

    def _filter_dataflow_names(self, code: str, names):
        """Names the code declares as values (a property, local, parameter
        or loop binder): a function, an infix call (`a step b`), a label or
        a named argument reads the same lexically but is not one."""
        masked = _mask(code)
        declared = {g for m in self._VALUE_DECL_RE.finditer(masked) for g in m.groups() if g}
        out = []
        for n in names:
            if n in _KT_KEYWORDS or not re.match(r'[a-z_]\w*$', n) or n not in declared:
                continue
            if not re.search(r'(?<![\w.`])' + re.escape(n) + r'(?![\w`])(?!\s*[({])', masked):
                continue
            out.append(n)
        return out

    def _visible_dataflow_names(self, code: str):
        body = split_kt_file(code).body
        return {d.name for d in top_decls(body) if d.kind == "val" and not d.extension
                and re.match(r'[a-z_]', d.name)}

    def _dataflow_replace(self, code: str, old: str, new: str) -> str:
        """A weighted-random subset of `old`'s read uses: not a
        declaration, a member access, a call, an assignment target, a
        named argument, a label or a parameter."""
        masked = _mask(code)
        uses = []
        for m in re.finditer(r'(?<![\w`$@])' + re.escape(old) + r'(?![\w`@])', masked):
            before, after = masked[:m.start()], masked[m.end():]
            b = before.rstrip()
            if b.endswith((".", "::", "?.")) or re.match(r'\s*[({]', after):
                continue
            if re.match(r'\s*(?:[-+*/%]?=(?!=)|\+\+|--|:(?!:))', after) or b.endswith(("++", "--")):
                continue
            if re.search(r'\b(?:val|var|fun|class|object|interface|typealias|vararg|for\s*\(|catch\s*\()\s*$', before):
                continue
            if re.match(r'\s*(?:,[\w\s,]*)?->', after) or re.match(r'\s+in\b', after):
                continue
            ls = before.rfind("\n") + 1
            if re.match(r'\s*(?:import|package)\b', masked[ls:m.start()]):
                continue
            uses.append(m)
        if not uses:
            return code
        k = min(pick_occurrence_count(), len(uses))
        for m in sorted(random.sample(uses, k), key=lambda x: x.start(), reverse=True):
            code = code[:m.start()] + new + code[m.end():]
        return code

    _VALUE_RE = re.compile(
        r'\b(?:val|var)\s+([a-z_]\w*)\s*(?::\s*([\w.]+(?:<[\w<>?, .]*>)?\??))?\s*(?:=\s*([^\n]*))?')

    @classmethod
    def _value_kinds(cls, code: str, top_only: bool) -> Dict[str, str]:
        masked = _mask(code)
        depths = _brace_depths(masked) if top_only else None
        out = {}
        for m in cls._VALUE_RE.finditer(masked):
            if top_only and depths[m.start()]:
                continue
            name, typ, init = m.group(1), m.group(2), (code[m.start(3):m.end(3)] if m.group(3) else "")
            init = init.strip()
            if typ:
                out[name] = typ
            elif re.match(r'-?\d+L\b', init):
                out[name] = "Long"
            elif re.match(r'-?\d+(?:\.\d+)?[fF]\b', init):
                out[name] = "Float"
            elif re.match(r'-?\d+\.\d+', init):
                out[name] = "Double"
            elif re.match(r'-?(?:0x[0-9a-fA-F_]+|\d[\d_]*)\s*$', init):
                out[name] = "Int"
            elif init.startswith('"'):
                out[name] = "String"
            elif init.startswith("'"):
                out[name] = "Char"
            elif init in ("true", "false"):
                out[name] = "Boolean"
        return out

    def _typed_edges(self, code_a: str, code_b: str) -> List[Tuple[str, str]]:
        """(host name, donor name) pairs for the rename: a top-level
        property of A, visible to B's code once both share a file, and a
        value B declares with the same declared or literal type."""
        visible = self._visible_dataflow_names(code_a)
        if not visible:
            return []
        ka = {n: t for n, t in self._value_kinds(code_a, True).items() if n in visible}
        if not ka:
            return []
        kb = self._value_kinds(code_b, False)
        b_ids = code_identifiers(code_b)
        return [(a, b) for a in ka for b in kb if a != b and ka[a] == kb[b] and a not in b_ids]

    def rename_across(self, code_a: str, code_b: str, names_a=None, names_b=None):
        """Typed renames only. The shared untyped fallback (any B name to
        any A name) almost never type-checks in Kotlin: 90% of the
        children it made were rejected, mostly as type mismatches."""
        pairs = self._typed_edges(code_a, code_b)
        random.shuffle(pairs)
        for a, b in pairs[:6]:
            renamed = self._dataflow_replace(code_b, b, a)
            if renamed != code_b:
                return code_a, self._tag_renamed_lines(code_b, renamed)
        return code_a, code_b

    def _has_edge(self, code_a: str, code_b: str) -> bool:
        """A typed edge from host A to donor B: through A's top-level
        properties, or between the two `box()` scopes."""
        if self._typed_edges(code_a, code_b):
            return True
        return bool(_box_local_kinds(code_a)[0] & _box_local_kinds(code_b)[1])

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """Both sides have a `box()` and a typed edge runs one way or the
        other (fuse() swaps roles toward it). Most box
        tests have neither; without this gate dataflow was picked for
        them and produced the host unchanged (56% of a campaign's
        iterations)."""
        a, b = parent_a.content or "", parent_b.content or ""
        return bool(box_fun(split_kt_file(a).body) and box_fun(split_kt_file(b).body)
                    and (self._has_edge(a, b) or self._has_edge(b, a)))

    def _local_dataflow(self, code_a: str, code_b: str, tag: str) -> Optional[str]:
        """The edge through `box()` locals, for the common box test with no
        top-level property: the donor's `box()` body runs after the host's
        in one scope, and reads of a donor local are rerouted to a host
        local of the same type declared at the top of the host's body
        (so in scope for everything after it). None when no such pair."""
        ctx = box_bodies(code_a, code_b, tag)
        if ctx is None:
            return None
        host_body, donor_body, context = ctx
        ka = self._value_kinds(host_body, True)
        kb = self._value_kinds(donor_body, False)
        d_ids = code_identifiers(donor_body)
        pairs = [(a, b) for a in ka for b in kb
                 if a != b and ka[a] == kb[b] and a not in d_ids and a not in _KT_KEYWORDS]
        random.shuffle(pairs)
        for a, b in pairs[:6]:
            renamed = self._dataflow_replace(donor_body, b, a)
            if renamed != donor_body:
                fused = host_body + "\n" + self._tag_renamed_lines(donor_body, renamed)
                return rebuild_box(context, fused, self._tag("dataflow"))
        return None

    # -- combination ---------------------------------------------------------

    @staticmethod
    def _tag_of(seed: Seed, prefix: str) -> str:
        return prefix + re.sub(r"\W", "_", seed.id[:6])

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        direction = "ab"
        a, b = parent_a.content or "", parent_b.content or ""
        if not self._has_edge(a, b) and self._has_edge(b, a):
            parent_a, parent_b, direction = parent_b, parent_a, "ba"
        code_a, code_b = parent_a.content or "", parent_b.content or ""
        if self.mutation and self.mut:
            code_a = self.mut.mutate(code_a)
            code_b = self.mut.mutate(code_b)
        # With no typed edge through the host's top-level properties, its
        # names reach the donor only inside one `box()` scope.
        if not self._typed_edges(code_a, code_b):
            local = self._local_dataflow(code_a, code_b, self._tag_of(parent_b, "d"))
            if local is not None:
                return Seed(content=local, metadata={
                    "parents": [parent_a.id, parent_b.id],
                    "type": "kotlin", "extension": ".kt", "mode": f'df_local_{direction}',
                    "description": f"Fused {parent_a.id} + {parent_b.id}",
                })
        before = (code_a, code_b)
        code_a, code_b = self.interleave_code_blocks(
            code_a, code_b,
            (parent_a.metadata or {}).get("dataflows"),
            (parent_b.metadata or {}).get("dataflows"))
        df_mode = f'df_none_{direction}' if (code_a, code_b) == before else f'df_{direction}'
        p = prepare_pair(code_a, code_b, self._tag_of(parent_b, "b"))
        return Seed(content=assemble(p), metadata={
            "parents": [parent_a.id, parent_b.id],
            "type": "kotlin", "extension": ".kt", "mode": df_mode,
            "renamed": p.renamed,
            "description": f"Fused {parent_a.id} + {parent_b.id}",
        })


def _locals(body: str) -> Set[str]:
    masked = _mask(body)
    out = set(re.findall(r'\b(?:val|var)\s+([a-z_]\w*)\b(?!\s*\.)', masked))
    for grp in re.findall(r'\b(?:val|var)\s*\(([^)]*)\)', masked):
        out.update(x.split(":")[0].strip() for x in grp.split(","))
    out.update(re.findall(r'\bfun\s+([a-z_]\w*)\s*\(', masked))
    out.update(re.findall(r'\b(?:class|object|interface)\s+([A-Za-z_]\w*)', masked))
    return out - {"_", ""}


def drop_final_return(body: str) -> str:
    """The body without its closing `return`: a trailing `return "OK"` is
    removed, any other trailing `return e` becomes `val _ = e`. In
    an interleaved body the first half's final return would otherwise
    leave the rest of the fused body unreachable."""
    masked = _mask(body)
    lines = body.split("\n")
    mlines = masked.split("\n")
    if len(lines) != len(mlines):
        return body
    depth, starts = 0, []
    for ml in mlines:
        starts.append(depth)
        depth += ml.count("{") + ml.count("(") - ml.count("}") - ml.count(")")
    cand = None
    for i, ml in enumerate(mlines):
        if starts[i] != 0 or not ml.strip():
            continue
        cand = i if re.match(r'\s*return\b', ml) else None
    if cand is None:
        return body
    # Positions from the masked line (a comment may precede the keyword).
    m = re.match(r'(\s*)return\b\s*', mlines[cand])
    head, rest = lines[cand][:m.start(0) + len(m.group(1))], lines[cand][m.end():]
    if re.fullmatch(r'"[^"\\$]*"\s*(?://.*)?', rest) or not rest.strip():
        lines[cand] = head.rstrip()
    else:
        # `val _ =`, not the bare expression: a lambda literal opening its
        # own line would be read as a trailing lambda of the previous
        # line's call.
        lines[cand] = head + "val _ = " + rest
    return "\n".join(lines)


@functools.lru_cache(maxsize=4096)
def _box_local_kinds(code: str) -> Tuple[frozenset, frozenset]:
    """Types of a file's `box()` locals: (those declared at the body's top
    level, all of them), as KotlinFusionStrategy._value_kinds infers them."""
    bf = box_fun(split_kt_file(code).body)
    if bf is None:
        return frozenset(), frozenset()
    body = _box_body(split_kt_file(code).body, bf)
    top = KotlinFusionStrategy._value_kinds(body, True)
    every = KotlinFusionStrategy._value_kinds(body, False)
    return frozenset(top.values()), frozenset(every.values())


def _box_body(body: str, bf) -> str:
    start, ob, close, block = bf
    if block:
        return body[ob + 1:close]
    return "\n    return " + body[ob + 1:close].strip() + "\n"


def box_bodies(host_code: str, donor_code: str, tag: str):
    """The host's and the donor's `box()` bodies, ready to share one
    scope: final returns dropped, locals both declare renamed on the
    donor side, host locals the donor reads renamed on the host side.
    Returns (host_body, donor_body, context) — context for rebuild_box —
    or None when either side has no `box()`."""
    p = prepare_pair(host_code, donor_code, tag)
    hb = box_fun(p.host.body)
    if hb is None:
        return None
    # The donor's box was renamed by prepare_pair (`box_d...`); find it
    # by its new name.
    donor_box = next((d for d in top_decls(p.donor.body) if d.kind == "fun"
                      and d.name.startswith("box_" + tag)), None)
    if donor_box is None:
        return None
    dbody_text = p.donor.body.replace("fun " + donor_box.name + "(", "fun box(", 1)
    db = box_fun(dbody_text)
    if db is None:
        return None
    host_body = drop_final_return(_box_body(p.host.body, hb))
    donor_body = drop_final_return(_box_body(dbody_text, db))
    host_ids = code_identifiers(host_body)
    for n in sorted(_locals(donor_body) & host_ids):
        donor_body = rename_kt_ident(donor_body, n, _unique_suffixed(host_body + donor_body, n, tag))
    donor_ids = code_identifiers(donor_body)
    for n in sorted(_locals(host_body) & donor_ids):
        host_body = rename_kt_ident(host_body, n, _unique_suffixed(host_body + donor_body, n, "h" + tag))
    # The donor's box goes away; its declaration is cut from the donor.
    dstart, _, dclose, dblock = db
    rest = dbody_text[:dstart] + dbody_text[dclose + (1 if dblock else 0):]
    return host_body.strip("\n"), donor_body.strip("\n"), (p, hb, rest)


def rebuild_box(context, fused_body: str, tag_comment: str) -> str:
    """The file with the host's `box()` body replaced by `fused_body`
    (closed by `return "OK"`) and the donor's `box()` removed."""
    p, hb, rest = context
    start, ob, close, block = hb
    body = p.host.body
    head = body[:ob] if block else body[:ob].rstrip().rstrip("=").rstrip()
    if not block:
        head = re.sub(r'fun\s+box\s*\(\s*\)\s*$', 'fun box(): String', head.rstrip())
    tail = body[close + 1:] if block else body[close:]
    new_host = (head + " {  " + tag_comment + "\n" + fused_body
                + "\n    return \"OK\"\n}" + tail)
    return assemble(p, host_body=new_host, donor_body=rest)


class KotlinStateFusionStrategy(StateFusion, KotlinFusionStrategy):
    """
    State fusion for Kotlin: the host's and the donor's `box()` bodies are
    interleaved statement-wise (the four-segment cut) in the host's
    `box()`, and the donor's `box` is removed. Local names both bodies
    declare are renamed on the donor side, and host locals the donor
    reads are renamed on the host side (a local would shadow the
    donor's top-level name of the same spelling). An expression-bodied
    `box() = e` becomes `{ return e }` first.
    """

    def _direction_viable(self, host: Seed, donor: Seed) -> bool:
        return bool(box_fun(split_kt_file(host.content or "").body)
                    and box_fun(split_kt_file(donor.content or "").body))

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        return bool(box_fun(split_kt_file(parent_a.content or "").body))

    def _state_prepare(self, host: Seed, donor: Seed):
        ctx = box_bodies(host.content or "", donor.content or "", self._tag_of(donor, "d"))
        if ctx is None:
            return host.content, "", None
        host_body, donor_body, context = ctx
        return host_body, donor_body, context

    def _state_graft_donor(self, donor_body: str, donor_point) -> str:
        from core.fusion.state_analysis import truncate_to_balanced
        lines = donor_body.splitlines()
        start = (donor_point.line_idx + 1) if donor_point else 0
        return "\n".join(lines[:truncate_to_balanced(donor_body, start, "kotlin")])

    def _state_assemble(self, context, fused_body, host, donor, direction, host_point):
        if context is None:
            return host.content
        return rebuild_box(context, fused_body, self._tag("state"))

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        return {"type": "kotlin", "extension": ".kt"}


class KotlinDeclarationFusionStrategy(DeclarationFusion, KotlinFusionStrategy):
    """
    Declaration fusion for Kotlin: the donor's declarations join the host
    as for dataflow fusion, and one host declaration is pointed at one of
    the donor's types — a host class without a supertype gains a donor
    `open` class with a no-argument constructor as its superclass, a host
    class gains a donor interface whose members all have bodies, or the
    host's `box()` gains a local of a donor type, initialised by a
    no-argument constructor (or the object itself).
    """

    def _direction_viable(self, host: Seed, donor: Seed) -> bool:
        return bool(box_fun(split_kt_file(host.content or "").body)
                    and any(d.kind == "type" for d in top_decls(split_kt_file(donor.content or "").body)))

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        return self._direction_viable(parent_a, parent_b) or self._direction_viable(parent_b, parent_a)

    _TYPE_HEAD_RE = re.compile(
        r'^(?P<mods>' + _MODIFIERS + r')(?P<kind>(?:fun\s+)?interface|class|object)\s+(?P<name>[A-Za-z_]\w*)'
        r'(?P<tparams>\s*<[^{}\n]*?>)?(?P<ctor>\s*(?:(?:private|internal|public|protected)\s+)?'
        r'(?:@\w+\s+)*(?:constructor\s*)?\((?:[^()]|\([^()]*\))*\))?(?P<super>\s*:[^{\n]*)?', re.M)

    # Arguments for a constructor parameter of a simple type: what a test
    # would pass to get an instance at all.
    _DEFAULT_ARGS = {
        "Int": "0", "Long": "0L", "Short": "0", "Byte": "0", "Double": "0.0", "Float": "0f",
        "Boolean": "false", "Char": "'a'", "String": "\"\"", "UInt": "0u", "ULong": "0uL",
        "UShort": "0u", "UByte": "0u", "Any": "Any()", "Number": "0",
        "CharSequence": "\"\"", "IntArray": "IntArray(0)", "LongArray": "LongArray(0)",
        "Unit": "Unit",
    }
    _GENERIC_ARGS = {"List": "emptyList()", "Collection": "emptyList()", "Iterable": "emptyList()",
                     "Set": "emptySet()", "Map": "emptyMap()", "MutableList": "mutableListOf()",
                     "MutableMap": "mutableMapOf()", "MutableSet": "mutableSetOf()",
                     "Sequence": "emptySequence()", "Array": "emptyArray()"}

    @classmethod
    def _ctor_args(cls, ctor: str) -> Optional[str]:
        """Arguments for the primary constructor `ctor` (its text, parens
        included), or None when a parameter's type has no stock value."""
        if not ctor:
            return ""
        inner = ctor[ctor.find("(") + 1:ctor.rfind(")")]
        params, depth, cur = [], 0, ""
        for c in inner:
            if c in "(<[{":
                depth += 1
            elif c in ")>]}":
                depth -= 1
            if c == "," and depth == 0:
                params.append(cur)
                cur = ""
            else:
                cur += c
        params.append(cur)
        args = []
        for prm in (x.strip() for x in params):
            if not prm:
                continue
            if re.search(r'=(?!>)', prm.replace("->", "")):
                break                  # this and the rest have defaults
            if re.match(r'(?:@\w+\s+)*vararg\b', prm):
                break
            mm = re.match(r'(?:@[\w.]+(?:\([^)]*\))?\s+)*(?:(?:private|internal|protected|public|override|open)\s+)*'
                          r'(?:val|var)?\s*[A-Za-z_]\w*\s*:\s*(.+)$', prm, re.S)
            if not mm:
                return None
            typ = mm.group(1).strip()
            if typ.endswith("?"):
                args.append("null")
                continue
            base = re.match(r'([\w.]+)\s*(<.*>)?$', typ, re.S)
            if not base:
                return None
            simple = base.group(1).rsplit(".", 1)[-1]
            if base.group(2) is None and simple in cls._DEFAULT_ARGS:
                args.append(cls._DEFAULT_ARGS[simple])
            elif base.group(2) is not None and simple in cls._GENERIC_ARGS:
                args.append(cls._GENERIC_ARGS[simple])
            else:
                return None
        return ", ".join(args)

    def _candidates(self, body: str):
        """(kind, type name, how to get a value of it) for the donor's
        top-level types. kind: "local" (a value in the host's box), "base"
        (a superclass), "iface" (a supertype), "nullable" (a typed null,
        for any type: the fallback)."""
        masked = _mask(body)
        depths = _brace_depths(masked)
        out, weak = [], []
        for m in self._TYPE_HEAD_RE.finditer(masked):
            if depths[m.start()]:
                continue
            mods, kind, name = m.group("mods"), m.group("kind"), m.group("name")
            if re.search(r'\b(?:inner|expect)\b', mods):
                continue
            tparams = m.group("tparams")
            star = ""
            if tparams:
                n = 1 + len(re.findall(r',', re.sub(r'<[^<>]*>', '', tparams.strip()[1:-1])))
                star = "<" + ", ".join(["*"] * n) + ">"
            if kind != "object":
                weak.append(("nullable", name, f"{name}{star}?", "null"))
            if tparams or re.search(r'\b(?:sealed|annotation)\b', mods):
                continue
            if re.search(r'\benum\b', mods):
                if kind == "class":
                    out.append(("local", name, f"{name}?", f"enumValues<{name}>().firstOrNull()"))
                continue
            end = m.end()
            rest_line = masked[end:masked.find("\n", end) if "\n" in masked[end:] else len(masked)]
            ob = end + rest_line.find("{") if rest_line.strip().startswith("{") else None
            inner = ""
            if ob is not None:
                close = _matching_brace(masked, ob)
                inner = masked[ob + 1:close] if close != -1 else ""
            if kind == "object":
                out.append(("local", name, name, name))
            elif kind == "class":
                if re.search(r'\babstract\b', mods) or re.search(r'\bconstructor\s*\(', inner):
                    continue
                if re.search(r'\b(?:private|protected)\b', m.group("ctor") or "") and "constructor" in (m.group("ctor") or ""):
                    continue
                args = self._ctor_args((m.group("ctor") or "").strip())
                if args is None:
                    continue
                out.append(("local", name, name, f"{name}({args})"))
                if re.search(r'\bopen\b', mods):
                    out.append(("base", name, name, f"{name}({args})"))
            elif kind.endswith("interface"):
                abstract = False
                for line in inner.splitlines():
                    st = line.strip()
                    if re.match(r'(?:\w+\s+)*(?:fun|val|var)\b', st) and not re.search(r'[={]', st):
                        abstract = True
                        break
                if not abstract and "fun" not in kind:
                    out.append(("iface", name, name, name))
        random.shuffle(out)
        random.shuffle(weak)
        return out + weak

    def _build_declaration_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
        tag = self._tag_of(donor, "d")
        p = prepare_pair(host.content or "", donor.content or "", tag)
        cands = self._candidates(p.donor.body)
        hbody = p.host.body
        masked = _mask(hbody)
        depths = _brace_depths(masked)
        hosts = [m for m in self._TYPE_HEAD_RE.finditer(masked)
                 if not depths[m.start()] and m.group("kind") == "class"
                 and not re.search(r'\b(?:annotation|enum|inline|value)\b', m.group("mods"))]
        kind, donated, new_host = "none", None, None
        for ckind, name, typ, value in cands:
            if ckind in ("local", "nullable"):
                bf = box_fun(hbody)
                if bf is None or not bf[3]:
                    continue
                var = _unique_suffixed(hbody + p.donor.body, "fflDecl", tag)
                ins = bf[1] + 1
                new_host = (hbody[:ins] + f"\n    val {var}: {typ} = {value}  {self._tag('declaration')}"
                            + hbody[ins:])
            else:
                targets = [m for m in hosts if (ckind == "iface" or not m.group("super"))]
                if not targets:
                    continue
                m = random.choice(targets)
                sup = value
                if m.group("super"):
                    ins = m.end("super")
                    new_host = hbody[:ins].rstrip() + f", {sup}" + hbody[ins:]
                else:
                    ins = m.end()
                    new_host = hbody[:ins] + f" : {sup}" + hbody[ins:]
                nl = new_host.find("\n", ins)
                nl = len(new_host) if nl == -1 else nl
                if "//" not in new_host[new_host.rfind("\n", 0, ins) + 1:nl]:
                    new_host = new_host[:nl] + f"  {self._tag('declaration')}" + new_host[nl:]
            kind, donated = ckind, name
            break
        content = assemble(p, host_body=new_host)
        return Seed(content=content, metadata={
            "parents": [host.id, donor.id],
            "type": "kotlin", "extension": ".kt",
            "donated_type": donated,
            "mode": f"decl_{kind}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({direction})",
        })
