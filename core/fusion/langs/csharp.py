"""C# fusion strategies (Roslyn + RyuJIT)."""

import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import List, Optional

from core.fusion.mutation import BaseMutator
from core.fusion.base import (
    DeclarationFusion, GenericDataflowStrategy, Seed, StateFusion,
    _unique_suffixed,
)
from core.fusion.langs.java import _brace_depths, _matching_brace


# ==========================================
# C#
# ==========================================
#
# The shape every strategy here produces is the Java adapter's (see
# core/fusion/langs/java.py), for the same reasons: the host keeps its
# usings, namespaces and types, and the donor's top-level types become
# member types of the host's entry class. Inside that class the host's
# static members are in scope unqualified for the donor's code — which is
# what makes a dataflow rename an edge — while the donor's own members
# still win lookup inside its own class.
#
# What differs from Java:
#
#   * There is no `main` to merge. The JIT test suite's entry points are
#     xunit [Fact] methods, and projects/dotnet/driver.py compiles the
#     child as a library and runs every entry point it finds by
#     reflection, so host and donor tests both run without a wrapper.
#   * Extension methods must live in a top-level, non-generic static class
#     (CS1109), so a donor static class declaring one stays top-level, in
#     the global namespace, where every call site's lookup reaches it.
#   * C# has namespaces as blocks or file-scoped declarations; both are
#     left in place in the host, and the donor's are dissolved.


def _mask(content: str) -> str:
    from core.fusion.state_analysis import _masked_text
    return _masked_text(content, "csharp")


_CS_MODIFIER = (r'(?:\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\]'
                r'|public|internal|private|protected|static|sealed|abstract|unsafe|'
                r'partial|readonly|ref|file|new)')
_CS_TYPE_RE = re.compile(
    r'(?<![\w.@])((?:' + _CS_MODIFIER + r'\s*)*)'
    r'(record\s+struct|record\s+class|record|class|struct|interface|enum|delegate)\s+'
    r'(?:[\w<>\[\],.?*\s]+?\s+)??([A-Za-z_]\w*)\s*(?=[<({:;]|where\b)')
_CS_USING_RE = re.compile(r'^[ \t]*(?:global\s+)?using\s+(?!\(|var\b)(?:static\s+)?[\w.]+(?:\s*=\s*[^;]+)?\s*;[ \t]*\n?', re.M)
_CS_DEFINE_RE = re.compile(r'^[ \t]*#[ \t]*(?:define|undef)[ \t]+\w+[ \t]*\n?', re.M)
# Roots of the namespaces a seed can qualify a name with: a type rename
# must not touch `System.Runtime.Loader` because a seed declares `Runtime`.
_CS_NS_ROOTS = frozenset(("System", "Microsoft", "Xunit", "TestLibrary", "Internal", "global"))
_CS_FILE_NS_RE = re.compile(r'^[ \t]*namespace\s+([\w.]+)\s*;[ \t]*\n?', re.M)
_CS_BLOCK_NS_RE = re.compile(r'^[ \t]*namespace\s+([\w.]+)\s*\{', re.M)
_CS_ENTRY_ATTR_RE = re.compile(r'\[\s*(?:Xunit\.)?(?:Fact|ConditionalFact)\b[^\]]*\]')
_CS_MAIN_RE = re.compile(r'\bstatic\s+(?:async\s+)?(?:int|void|Task(?:<int>)?)\s+Main\s*\(')

_CS_KEYWORDS = frozenset("""
abstract as base bool break byte case catch char checked class const continue
decimal default delegate do double else enum event explicit extern false
finally fixed float for foreach goto if implicit in int interface internal is
lock long namespace new null object operator out override params private
protected public readonly ref return sbyte sealed short sizeof stackalloc
static string struct switch this throw true try typeof uint ulong unchecked
unsafe ushort using virtual void volatile while var dynamic nint nuint record
async await yield get set init value when where nameof managed unmanaged with
and or not file required scoped
Console Assert Math String Object Int32 Int64 Double Single Byte Boolean
Exception Fact Theory InlineData MethodImpl MethodImplOptions Unsafe Vector
TestEntryPoint Main args WriteLine Write Equal True False
""".split())


@dataclass
class CsType:
    name: str
    kind: str
    start: int
    open_brace: int      # -1 for a delegate
    end: int
    namespace: Optional[str] = None
    modifiers: str = ""


@dataclass
class CsUnit:
    text: str
    usings: List[str] = field(default_factory=list)
    types: List[CsType] = field(default_factory=list)
    defines: List[str] = field(default_factory=list)

    def type_text(self, t: CsType) -> str:
        return self.text[t.start:t.end]


def split_cs_file(content: str) -> CsUnit:
    """Usings and top-level types (in the global namespace, a file-scoped
    namespace, or one level of namespace blocks), by span."""
    masked = _mask(content)
    unit = CsUnit(text=content)
    depths = _brace_depths(masked)
    file_ns = _CS_FILE_NS_RE.search(masked)
    blocks = []
    for m in _CS_BLOCK_NS_RE.finditer(masked):
        if depths[m.start()] == 0:
            ob = masked.find("{", m.start())
            blocks.append((ob, _matching_brace(masked, ob), m.group(1)))
    # Usings at file scope, and those inside a namespace block: a donor's
    # namespace dissolves when its types are nested, so its usings must
    # survive at file scope.
    for m in _CS_USING_RE.finditer(masked):
        d = depths[m.start()]
        if d == 0 or (d == 1 and any(ob < m.start() < cb for ob, cb, _ in blocks)):
            unit.usings.append(re.sub(r'\s+', ' ', content[m.start():m.end()].strip()))
    unit.defines = [re.sub(r'\s+', ' ', m.group(0).strip())
                    for m in _CS_DEFINE_RE.finditer(masked)]

    def ns_at(pos):
        for ob, cb, name in blocks:
            if ob < pos < cb:
                return name, 1
        return (file_ns.group(1) if file_ns else None), 0

    pos = 0
    while True:
        m = _CS_TYPE_RE.search(masked, pos)
        if m is None:
            break
        ns, want = ns_at(m.start())
        if depths[m.start()] != want:
            pos = m.end()
            continue
        kind = re.sub(r'\s+', ' ', m.group(2))
        if kind == "delegate":
            semi = masked.find(";", m.end())
            if semi == -1:
                break
            unit.types.append(CsType(m.group(3), kind, m.start(), -1, semi + 1, ns, m.group(1) or ""))
            pos = semi + 1
            continue
        # The body's `{` — or a `;` for a positional record without a body.
        mm = re.compile(r'[{;]').search(masked, m.end())
        if mm is None:
            break
        if mm.group(0) == ";":
            unit.types.append(CsType(m.group(3), kind, m.start(), -1, mm.end(), ns, m.group(1) or ""))
            pos = mm.end()
            continue
        close = _matching_brace(masked, mm.start())
        if close == -1:
            break
        unit.types.append(CsType(m.group(3), kind, m.start(), mm.start(), close + 1, ns, m.group(1) or ""))
        pos = close + 1
    return unit


def entry_type(unit: CsUnit) -> Optional[CsType]:
    """The type holding the test's entry point ([Fact] or Main)."""
    masked = _mask(unit.text)
    for t in unit.types:
        if t.open_brace < 0 or t.kind not in ("class", "struct", "record", "record class"):
            continue
        body = masked[t.open_brace:t.end]
        if _CS_ENTRY_ATTR_RE.search(body) or _CS_MAIN_RE.search(body):
            return t
    return None


@lru_cache(maxsize=4096)
def _entry_name(content: str) -> Optional[str]:
    t = entry_type(split_cs_file(content))
    return t.name if t else None


_IDENT_RE = re.compile(r'(?<![\w@])[A-Za-z_]\w*')


def code_identifiers(text: str) -> set:
    return set(_IDENT_RE.findall(_mask(text)))


def rename_code_ident(text: str, old: str, new: str, members_only: bool = False) -> str:
    """Every code occurrence of `old` (not in strings, comments or using
    directives); with `members_only`, not a qualified one (`x.old`)."""
    masked = _mask(text)
    out, last = [], 0
    for m in re.finditer(r'(?<![\w@])' + re.escape(old) + r'(?!\w)', masked):
        ls = masked.rfind("\n", 0, m.start()) + 1
        if re.match(r'\s*(?:global\s+)?(?:using|namespace)\b', masked[ls:m.start()]):
            continue
        if members_only and masked[:m.start()].rstrip().endswith("."):
            continue
        if not members_only:
            q = re.search(r'((?:[A-Za-z_]\w*\s*(?:\.|::)\s*)+)$', masked[max(0, m.start() - 200):m.start()])
            if q and re.match(r'\w+', q.group(1)).group(0) in _CS_NS_ROOTS:
                continue
        out.append(text[last:m.start()])
        out.append(new)
        last = m.end()
    out.append(text[last:])
    return "".join(out)


def declared_type_names(text: str) -> set:
    return {m.group(3) for m in _CS_TYPE_RE.finditer(_mask(text))}


_CS_PRIM = (r'(?:bool|byte|sbyte|short|ushort|int|uint|long|ulong|nint|nuint|float|double|'
            r'decimal|char|string|object|var|dynamic)')
_CS_LOCAL_RE = re.compile(
    r'(?<![\w.])(?:' + _CS_PRIM + r'|[A-Z]\w*(?:\s*<[^;(){}=]*?>)?(?:\.[A-Z]\w*)*)'
    r'(?:\s*\?)?(?:\s*\[\s*,*\s*\]|\s*\*)*\s+([a-z_@]\w*)\s*(?=[=;,)]|\bin\b)')
_CS_LAMBDA_RE = re.compile(r'(?<![\w.])([a-z_]\w*)\s*=>')
_CS_LAMBDAS_RE = re.compile(r'\(\s*([a-z_]\w*(?:\s*,\s*[a-z_]\w*)+)\s*\)\s*=>')
_CS_CATCH_RE = re.compile(r'\bcatch\s*\(\s*[\w.]+\s+([a-z_]\w*)\s*\)')
_CS_OUT_RE = re.compile(r'\bout\s+(?:var|[\w.<>\[\]]+)\s+([a-z_]\w*)')
_CS_PATTERN_RE = re.compile(r'\bis\s+(?:not\s+)?[A-Za-z_][\w.<>]*\s+([a-z_]\w*)\b')


def local_names(body: str) -> set:
    masked = _mask(body)
    names = set(_CS_LOCAL_RE.findall(masked))
    names.update(_CS_LAMBDA_RE.findall(masked))
    for grp in _CS_LAMBDAS_RE.findall(masked):
        names.update(x.strip() for x in grp.split(","))
    names.update(_CS_CATCH_RE.findall(masked))
    names.update(_CS_OUT_RE.findall(masked))
    names.update(_CS_PATTERN_RE.findall(masked))
    return {n for n in names if n not in _CS_KEYWORDS}


_CS_MEMBER_RE = re.compile(
    r'(?<![\w.])((?:(?:\[[^\]]*\]|public|internal|private|protected|static|readonly|const|'
    r'volatile|unsafe|new|virtual|override|abstract|sealed|extern|async)\s+)*)'
    r'(' + _CS_PRIM + r'|void|[A-Za-z_][\w.]*(?:\s*<[^;(){}=]*?>)?)((?:\s*\?)?(?:\s*\[\s*,*\s*\]|\s*\*)*)'
    r'\s+([A-Za-z_]\w*)\s*(\(|=(?!=)|;|,|<)')


@dataclass
class CsMember:
    name: str
    type: str
    is_static: bool
    is_method: bool
    is_readonly: bool


def class_members(text: str, t: CsType) -> List[CsMember]:
    if t.open_brace < 0:
        return []
    masked = _mask(text)
    out, depth, i = [], 0, t.open_brace + 1
    for m in _CS_MEMBER_RE.finditer(masked, t.open_brace + 1, t.end - 1):
        while i < m.start():
            c = masked[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            i += 1
        if depth != 0:
            continue
        typ = re.sub(r'\s+', '', m.group(2) + m.group(3))
        if typ in ("return", "new", "throw", "else", "case", "using", "namespace", "goto", "await"):
            continue
        mods = m.group(1) or ""
        out.append(CsMember(
            name=m.group(4), type=typ,
            is_static=bool(re.search(r'\b(?:static|const)\b', mods)),
            is_method=m.group(5) in ("(", "<"),
            is_readonly=bool(re.search(r'\b(?:readonly|const)\b', mods))))
    return out


def _is_extension_holder(text: str, t: CsType) -> bool:
    if t.kind != "class" or not re.search(r'\bstatic\b', t.modifiers) or t.open_brace < 0:
        return False
    return bool(re.search(r'\(\s*this\s+', _mask(text)[t.open_brace:t.end]))


@dataclass
class _Prepared:
    host: CsUnit
    host_entry: CsType
    donor: CsUnit


class CSharpFusionStrategy(GenericDataflowStrategy):
    """
    C# (Roslyn + RyuJIT) dataflow fusion: the shared rename, drawing the
    host's names from the static fields of its entry class — the names
    the donor's code, nested inside that class, can read unqualified —
    and preferring a donor variable of the same declared type.
    """
    LANGUAGE = "csharp"
    _DATAFLOW_KEYWORDS = _CS_KEYWORDS
    _TYPED_RENAME_SHARE = 0.9
    _typed_draw = False

    def __init__(self, project_root="projects/dotnet", lightweight: bool = False):
        super().__init__(mutator=BaseMutator(), lightweight=lightweight)
        self.project_root = project_root
        self.mutation = True

    # -- names ---------------------------------------------------------------

    def _lightweight_vars(self, code: str) -> List[str]:
        names = list(local_names(code))
        unit = split_cs_file(code)
        for t in unit.types:
            names.extend(m.name for m in class_members(code, t) if not m.is_method)
        return list(dict.fromkeys(n for n in names if n not in _CS_KEYWORDS))

    def _filter_dataflow_names(self, code: str, names):
        types = declared_type_names(code)
        masked = _mask(code)
        out = []
        for n in names:
            if n in types or n in _CS_KEYWORDS or not re.match(r'[A-Za-z_]\w*$', n):
                continue
            # PascalCase is a type, a method or a property by convention;
            # fields and locals are camelCase or _prefixed / s_prefixed.
            if re.match(r'[A-Z]', n) and not re.match(r'[A-Z0-9_]+$', n):
                continue
            if not re.search(r'(?<![\w.])' + re.escape(n) + r'(?!\w)(?!\s*\()', masked):
                continue
            out.append(n)
        return out

    def _visible_dataflow_names(self, code: str):
        unit = split_cs_file(code)
        et = entry_type(unit)
        if et is None:
            return set()
        return {m.name for m in class_members(code, et) if m.is_static and not m.is_method}

    def _dataflow_replace(self, code: str, old: str, new: str) -> str:
        """A weighted-random subset of `old`'s *read* uses: not the
        declaration, a member access, a call, an assignment target, an
        `out`/`ref` argument or a named argument."""
        from core.fusion.base import pick_occurrence_count
        masked = _mask(code)
        uses = []
        for m in re.finditer(r'(?<![\w@])' + re.escape(old) + r'(?!\w)', masked):
            before, after = masked[:m.start()], masked[m.end():]
            b = before.rstrip()
            if b.endswith(".") or re.match(r'\s*\(', after):
                continue
            if re.match(r'\s*(?:[-+*/%&|^]|<<|>>>?|\?\?)?=(?![=>])', after) or re.match(r'\s*(?:\+\+|--)', after):
                continue
            if b.endswith(("++", "--")) or re.search(r'\b(?:out|ref|in)$', b):
                continue
            if re.match(r'\s*:(?!:)', after) and b.endswith(("(", ",")):
                continue                     # named argument
            if not self._typed_draw and re.match(r'\s*(?:\.(?!\.)|\[|\?\.)', after):
                continue
            ls = before.rfind("\n") + 1
            if re.match(r'\s*(?:global\s+)?(?:using|namespace)\b', masked[ls:m.start()]):
                continue
            if re.search(r'(?:\b' + _CS_PRIM + r'|[\w>\]?*])\s+$', before) \
                    and not re.search(r'\b(?:return|case|throw|new|else|yield|await|in|is|as)\s+$', before) \
                    and re.match(r'\s*[=;,)]', after):
                continue
            uses.append(m)
        if not uses:
            return code
        k = min(pick_occurrence_count(), len(uses))
        for m in sorted(random.sample(uses, k), key=lambda x: x.start(), reverse=True):
            code = code[:m.start()] + new + code[m.end():]
        return code

    _TYPED_LOCAL_RE = re.compile(
        r'(?<![\w.])(' + _CS_PRIM + r'|[A-Z]\w*(?:<[^;(){}=]*?>)?)((?:\s*\[\s*,*\s*\])*)\s+'
        r'([a-z_]\w*)\s*(?=[=;,)])')

    def rename_across(self, code_a: str, code_b: str, names_a=None, names_b=None):
        if random.random() < self._TYPED_RENAME_SHARE:
            unit = split_cs_file(code_a)
            et = entry_type(unit)
            if et is not None:
                fields = {}
                for m in class_members(code_a, et):
                    if m.is_static and not m.is_method:
                        fields.setdefault(m.type, []).append(m.name)
                b_idents = code_identifiers(code_b)
                pairs = []
                for mm in self._TYPED_LOCAL_RE.finditer(_mask(code_b)):
                    typ = re.sub(r'\s+', '', mm.group(1) + mm.group(2))
                    if typ == "var":
                        continue
                    for a in fields.get(typ, ()):
                        if a != mm.group(3) and a not in b_idents:
                            pairs.append((a, mm.group(3)))
                pairs = list(dict.fromkeys(pairs))
                random.shuffle(pairs)
                for a, b in pairs[:6]:
                    self._typed_draw = True
                    try:
                        renamed = self._dataflow_replace(code_b, b, a)
                    finally:
                        self._typed_draw = False
                    if renamed != code_b:
                        return code_a, self._tag_renamed_lines(code_b, renamed)
        return super().rename_across(code_a, code_b, names_a, names_b)

    def _has_entries(self, parent_a: Seed, parent_b: Seed) -> bool:
        return bool(_entry_name(parent_a.content or "") and split_cs_file(parent_b.content or "").types)

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """The entry points, and a name to draw: a static field of either
        side's entry class (fuse() swaps roles toward it). With none on
        either side the rename has nothing the donor can see, and the
        child was the host unchanged (19% of a campaign's iterations)."""
        if not self._has_entries(parent_a, parent_b):
            return False
        return bool(self._visible_names_cached(parent_a.content or "")
                    or self._visible_names_cached(parent_b.content or ""))

    def _visible_names_cached(self, code: str):
        cache = self.__dict__.setdefault("_visible_cache", {})
        if code not in cache:
            if len(cache) > 4096:
                cache.clear()
            cache[code] = frozenset(self._visible_dataflow_names(code))
        return cache[code]

    # -- combination ---------------------------------------------------------

    def _prepare(self, host_code: str, donor_code: str, tag: str) -> Optional[_Prepared]:
        """Parse both and remove every type-name collision (see the Java
        strategy: a member type shadows a namespace type of the same name
        for everything inside the class it is nested in)."""
        if entry_type(split_cs_file(host_code)) is None or not split_cs_file(donor_code).types:
            return None
        donor_ids = code_identifiers(donor_code)
        for name in sorted(declared_type_names(host_code) & donor_ids):
            host_code = rename_code_ident(host_code, name, _unique_suffixed(host_code + donor_code, name, "h" + tag))
        host_ids = code_identifiers(host_code)
        for name in sorted(declared_type_names(donor_code) & host_ids):
            donor_code = rename_code_ident(donor_code, name, _unique_suffixed(host_code + donor_code, name, tag))
        hu, du = split_cs_file(host_code), split_cs_file(donor_code)
        he = entry_type(hu)
        if he is None or not du.types:
            return None
        return _Prepared(host=hu, host_entry=he, donor=du)

    def _assemble(self, p: _Prepared, host_text: Optional[str] = None,
                  donor_text: Optional[str] = None, extra_members: str = "") -> str:
        """The host with the donor's types nested in its entry type (and
        its extension-method classes appended at global scope)."""
        hu = split_cs_file(host_text) if host_text is not None else p.host
        du = split_cs_file(donor_text) if donor_text is not None else p.donor
        he = next((t for t in hu.types if t.name == p.host_entry.name), None) or entry_type(hu)
        if he is None:
            return hu.text
        nested, outside = [], []
        for t in du.types:
            txt = du.type_text(t)
            if _is_extension_holder(du.text, t):
                outside.append(txt)
            else:
                nested.append("    " + re.sub(r'\n(?=[^\n])', '\n    ', txt))
        # The donor's usings join the host's: a using must precede every
        # namespace member, so they go to the top of the file.
        body = hu.text
        masked = _mask(body)
        depths = _brace_depths(masked)
        spans = [(m.start(), m.end()) for m in _CS_USING_RE.finditer(masked) if depths[m.start()] == 0]
        insert_at = he.end - 1
        inner = "\n\n" + (extra_members + "\n\n" if extra_members else "") + "\n\n".join(nested) + "\n"
        body = body[:insert_at].rstrip() + inner + body[insert_at:]
        if outside:
            # Appended at the end: the global namespace with block
            # namespaces, the file-scoped namespace otherwise (it covers
            # the rest of the file). Top-level either way, which is all
            # CS1109 asks.
            body = body.rstrip() + "\n\n" + "\n\n".join(outside) + "\n"
        # `#define` must precede every other token: hoisted with the usings.
        spans += [(m.start(), m.end()) for m in _CS_DEFINE_RE.finditer(masked)]
        spans.sort()
        for s, e in reversed(spans):
            body = body[:s] + body[e:]
        defines = list(dict.fromkeys(hu.defines + du.defines))
        usings = list(dict.fromkeys(hu.usings + du.usings))
        # `using X = ...;` aliases clash when both sides alias one name.
        seen, merged = set(), []
        for u in usings:
            mm = re.match(r'(?:global\s+)?using\s+(\w+)\s*=', u)
            if mm:
                if mm.group(1) in seen:
                    continue
                seen.add(mm.group(1))
            merged.append(u)
        # Donor namespaces no longer exist once its types are nested.
        donor_ns = {t.namespace for t in du.types if t.namespace}
        host_ns = {t.namespace for t in hu.types if t.namespace}
        merged = [u for u in merged
                  if not any(re.match(r'(?:global\s+)?using\s+(?:static\s+)?' + re.escape(ns) + r'\s*;', u)
                             for ns in donor_ns - host_ns)]
        head = defines + merged
        return "\n".join(head) + ("\n\n" if head else "") + body.lstrip("\n")

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        direction = "ab"
        if (not self._visible_dataflow_names(parent_a.content or "")
                and self._visible_dataflow_names(parent_b.content or "")
                and _entry_name(parent_b.content or "")):
            parent_a, parent_b, direction = parent_b, parent_a, "ba"
        code_a, code_b = parent_a.content or "", parent_b.content or ""
        if self.mutation and self.mut:
            code_a = self.mut.mutate(code_a)
            code_b = self.mut.mutate(code_b)
        before = (code_a, code_b)
        code_a, code_b = self.interleave_code_blocks(
            code_a, code_b,
            (parent_a.metadata or {}).get("dataflows"),
            (parent_b.metadata or {}).get("dataflows"))
        df_mode = f'df_none_{direction}' if (code_a, code_b) == before else f'df_{direction}'
        p = self._prepare(code_a, code_b, "b" + re.sub(r"\W", "_", parent_b.id[:6]))
        if p is None:
            content, df_mode = code_a, 'df_unfusable'
        else:
            content = self._assemble(p)
        return Seed(content=content, metadata={
            "parents": [parent_a.id, parent_b.id],
            "type": "csharp", "extension": ".cs", "mode": df_mode,
            "description": f"Fused {parent_a.id} + {parent_b.id}",
        })


# An entry method whose body state fusion can interleave: a parameterless
# static [Fact] (or Main) that is not async.
_CS_ENTRY_METHOD_RE = re.compile(
    r'((?:\[[^\]]*\]\s*)*)((?:(?:public|internal|private|static|unsafe)\s+)+)'
    r'(int|void)\s+([A-Za-z_]\w*)\s*\(\s*(?:string\s*\[\s*\]\s*\w+)?\s*\)\s*\{')


def entry_method(text: str, t: CsType):
    """(match, body_open, body_close) of the type's first fusable entry."""
    masked = _mask(text)
    depth, i = 0, t.open_brace + 1
    for m in _CS_ENTRY_METHOD_RE.finditer(masked, t.open_brace + 1, t.end):
        while i < m.start():
            c = masked[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            i += 1
        if depth != 0 or "static" not in m.group(2):
            continue
        if not (_CS_ENTRY_ATTR_RE.search(m.group(1) or "") or m.group(4) == "Main"):
            continue
        ob = m.end() - 1
        close = _matching_brace(masked, ob)
        if close != -1:
            return m, ob, close
    return None


class CSharpStateFusionStrategy(StateFusion, CSharpFusionStrategy):
    """
    State fusion for C#: the two entry bodies are interleaved statement-
    wise into the donor's entry method (the four-segment cut), and the
    host's entry is emptied so the driver, which runs every entry, runs
    the fused body once. The host's static members the donor's class also
    declares are renamed, as are locals both bodies declare (C# forbids
    redeclaring one, CS0128/CS0136). `return` is converted to the donor
    method's return type: `return 100;` in a void method is CS0127.
    """

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        return self._has_entries(parent_a, parent_b)

    def _direction_viable(self, host: Seed, donor: Seed) -> bool:
        return bool(self._entry_of(host.content) and self._entry_of(donor.content))

    @staticmethod
    def _entry_of(content):
        u = split_cs_file(content or "")
        t = entry_type(u)
        return entry_method(u.text, t) if t else None

    def _state_prepare(self, host: Seed, donor: Seed):
        tag = "d" + re.sub(r"\W", "_", donor.id[:6])
        p = self._prepare(host.content or "", donor.content or "", tag)
        if p is None:
            return host.content, "", None
        du = p.donor
        de = entry_type(du)
        if de is None:
            return host.content, "", None
        host_code, donor_code = p.host.text, du.text
        dmembers = {m.name for m in class_members(donor_code, de)} | declared_type_names(du.type_text(de))
        for m in class_members(host_code, p.host_entry):
            if m.is_static and m.name in dmembers:
                host_code = rename_code_ident(host_code, m.name,
                                              _unique_suffixed(host_code + donor_code, m.name, "h" + tag))
        hu = split_cs_file(host_code)
        he = next((t for t in hu.types if t.name == p.host_entry.name), None)
        de = next((t for t in du.types if t.name == de.name), None)
        hm = entry_method(hu.text, he) if he else None
        dm = entry_method(du.text, de) if de else None
        if hm is None or dm is None:
            return host.content, "", None
        host_body = hu.text[hm[1] + 1:hm[2]]
        donor_body = du.text[dm[1] + 1:dm[2]]
        host_ids = code_identifiers(host_body)
        for n in sorted(local_names(donor_body) & host_ids):
            donor_body = rename_code_ident(donor_body, n, _unique_suffixed(host_body + donor_body, n, tag),
                                           members_only=True)
        donor_ids = code_identifiers(donor_body)
        for n in sorted(local_names(host_body) & donor_ids):
            host_body = rename_code_ident(host_body, n, _unique_suffixed(host_body + donor_body, n, "h" + tag),
                                          members_only=True)
        # Return statements follow the donor method's return type.
        rtype = dm[0].group(3)
        if rtype == "void":
            host_body = re.sub(r'\breturn\s+[^;]+;', 'return;', host_body)
        else:
            host_body = re.sub(r'\breturn\s*;', 'return 100;', host_body)
        # A host `Main(string[] args)` body reads `args`; the fused method
        # may take none.
        if "args" in code_identifiers(host_body) and not re.search(r'string\s*\[\s*\]\s*args', dm[0].group(0)):
            host_body = "        string[] args = new string[0];\n" + host_body.lstrip("\n")
        return host_body.strip("\n"), donor_body.strip("\n"), (p, hu, he, hm, du, de, dm)

    def _state_graft_donor(self, donor_body: str, donor_point) -> str:
        from core.fusion.state_analysis import truncate_to_balanced
        lines = donor_body.splitlines()
        start = (donor_point.line_idx + 1) if donor_point else 0
        return "\n".join(lines[:truncate_to_balanced(donor_body, start, "csharp")])

    def _state_assemble(self, context, fused_body, host, donor, direction, host_point):
        if context is None:
            return host.content
        p, hu, he, hm, du, de, dm = context
        rtype = dm[0].group(3)
        dtext = du.text[:dm[1] + 1] + "\n" + fused_body + "\n    " + du.text[dm[2]:]
        empty = "return 100;" if hm[0].group(3) == "int" else ""
        htext = (hu.text[:hm[1] + 1] + f"  {self._tag('state')}\n        {empty}\n    "
                 + hu.text[hm[2]:])
        return self._assemble(p, host_text=htext, donor_text=dtext)

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        return {"type": "csharp", "extension": ".cs"}


class CSharpDeclarationFusionStrategy(DeclarationFusion, CSharpFusionStrategy):
    """
    Declaration fusion for C#: the donor's types are nested in the host as
    for dataflow fusion, and one host declaration is pointed at one of
    them — a host class gains a donor base class (non-sealed, non-static,
    non-abstract, constructible with no arguments), a host class or
    struct gains a donor marker interface, or the entry class gains a
    static field of a donor type, initialised when the class is.
    """

    def _direction_viable(self, host: Seed, donor: Seed) -> bool:
        return bool(_entry_name(host.content or "") and split_cs_file(donor.content or "").types)

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        return self._direction_viable(parent_a, parent_b) or self._direction_viable(parent_b, parent_a)

    def _donor_candidates(self, du: CsUnit):
        out = []
        masked = _mask(du.text)
        for t in du.types:
            if t.open_brace < 0 or _is_extension_holder(du.text, t):
                continue
            head = masked[t.start:t.open_brace]
            generic = re.search(re.escape(t.name) + r'\s*<', head)
            if t.kind == "class":
                if generic or re.search(r'\b(?:sealed|static|abstract)\b', t.modifiers):
                    continue
                body = masked[t.open_brace + 1:t.end - 1]
                ctors = re.findall(r'(?<![\w.])' + re.escape(t.name) + r'\s*\(([^)]*)\)\s*(?::[^{]*)?\{', body)
                if not ctors or any(not c.strip() for c in ctors):
                    out.append(("base", t))
                    out.append(("field", t))
            elif t.kind == "interface":
                body = masked[t.open_brace + 1:t.end - 1]
                if not body.strip() and not generic:
                    out.append(("interface", t))
            elif t.kind in ("struct", "enum") and not generic:
                out.append(("field", t))
        return out

    _HOST_DECL_RE = re.compile(
        r'(?<![\w.])((?:' + _CS_MODIFIER + r'\s*)*)(class|struct)\s+([A-Za-z_]\w*)\s*(<[^{:]*?>)?\s*'
        r'(:\s*[^{]*?)?\s*(where\b[^{]*)?\{')

    def _build_declaration_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
        tag = "d" + re.sub(r"\W", "_", donor.id[:6])
        p = self._prepare(host.content or "", donor.content or "", tag)
        content, kind, donated = None, "none", None
        if p is not None:
            hu, du = p.host, p.donor
            entry = p.host_entry.name
            cands = self._donor_candidates(du)
            random.shuffle(cands)
            masked = _mask(hu.text)
            depths = _brace_depths(masked)
            et = p.host_entry
            hosts = []
            for m in self._HOST_DECL_RE.finditer(masked):
                if m.group(3) == entry or re.search(r'\bstatic\b', m.group(1) or ""):
                    continue
                d = depths[m.start(2)]
                top = any(t.start <= m.start(2) < t.end and t.open_brace > m.start(2) for t in hu.types)
                inside_entry = et.open_brace < m.start() < et.end and d == depths[et.open_brace] + 1
                if not (top or inside_entry):
                    continue
                hosts.append(m)
            for ckind, t in cands:
                qualified = f"{entry}.{t.name}"
                if ckind == "field":
                    init = f"default({t.name})" if t.kind in ("struct", "enum") else f"new {t.name}()"
                    fname = _unique_suffixed(hu.text + du.text, "s_fflDecl", tag)
                    extra = f"    static {t.name} {fname} = {init};  {self._tag('declaration')}"
                    content = self._assemble(p, extra_members=extra)
                    kind, donated = ckind, t.name
                    break
                if ckind == "base":
                    targets = [m for m in hosts if m.group(2) == "class" and not m.group(5)]
                else:
                    targets = hosts
                if not targets:
                    continue
                m = random.choice(targets)
                if m.group(5):
                    ins = m.end(5)
                    new_host = hu.text[:ins].rstrip() + f", {qualified}" + hu.text[ins:]
                else:
                    ins = m.end(4) if m.group(4) else m.end(3)
                    new_host = hu.text[:ins] + f" : {qualified}" + hu.text[ins:]
                nl = new_host.find("\n", ins)
                nl = len(new_host) if nl == -1 else nl
                if "//" not in new_host[new_host.rfind("\n", 0, ins) + 1:nl]:
                    new_host = new_host[:nl] + f"  {self._tag('declaration')}" + new_host[nl:]
                content = self._assemble(p, host_text=new_host)
                kind, donated = ckind, t.name
                break
            if content is None:
                content = self._assemble(p)
        if content is None:
            content = host.content
        return Seed(content=content, metadata={
            "parents": [host.id, donor.id],
            "type": "csharp", "extension": ".cs",
            "donated_type": donated,
            "mode": f"decl_{kind}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({direction})",
        })
