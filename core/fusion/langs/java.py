"""Java fusion strategies (javac + HotSpot)."""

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


# ==========================================
# Java
# ==========================================
#
# A Java compilation unit is `package`, then imports, then top-level type
# declarations, and every statement lives inside a method of one of those
# types. Two seeds therefore cannot be joined by concatenation: the second
# `package` clause is a parse error, and two top-level `class Test` (the
# usual name in OpenJDK's test suites) is "duplicate class".
#
# Every strategy here builds the same shape instead. The host keeps its
# package, imports and top-level types; each of the donor's top-level
# types becomes a `static` member type of the host's main class. That one
# move resolves most of what would otherwise reject the child:
#
#   * the donor's names are members of a class nested in the host's, so
#     the host's static members are in scope where the donor's code runs
#     (what dataflow fusion's rename needs), and the donor's own members
#     still win lookup inside its own class (so its code keeps meaning);
#   * the donor's types cannot clash with the host's top-level types, and
#     the donor's `public` no longer has to match a file name;
#   * one `main` stays the entry point: the host's is renamed, and a new
#     `main` runs host then donor, each under its own `catch (Throwable)`
#     so a host exception does not stop the donor's half from running —
#     on an executing target an uncaught exception would otherwise end
#     most children before the donor's code ever reached a compiler tier.


def _mask(content: str) -> str:
    """`content` with strings, char literals, text blocks and comments
    blanked to spaces, same length — every structural scan below runs on
    this so a brace in a string or a `class` in a comment is not code."""
    from core.fusion.state_analysis import _masked_text
    return _masked_text(content, "java")


def _matching_brace(masked: str, open_idx: int) -> int:
    """Index of the `}` matching the `{` at `open_idx`, or -1."""
    depth = 0
    for i in range(open_idx, len(masked)):
        c = masked[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _brace_depths(masked: str) -> List[int]:
    """depth[i] = number of `{` open before position i."""
    out, d = [0] * (len(masked) + 1), 0
    for i, c in enumerate(masked):
        out[i] = d
        if c == "{":
            d += 1
        elif c == "}":
            d = max(0, d - 1)
    out[len(masked)] = d
    return out


_MODIFIER = (r'(?:@(?!interface\b)[\w$.]+(?:\s*\([^()]*(?:\([^()]*\)[^()]*)*\))?'
             r'|public|protected|private|abstract|static|final|sealed|non-sealed|strictfp'
             # Valhalla's contextual `value` (`value class`, `abstract value
             # class`, `value record`). Missing, the declaration was matched
             # from `class` and nesting dropped the word: an identity class
             # then held a @NullRestricted field, which the VM rejects.
             r'|value(?=\s+(?:(?:abstract|static|final|sealed|non-sealed|strictfp)\s+)*(?:class|record|interface)\b))')
# A type declaration with its leading modifiers and annotations.
_TYPE_DECL_RE = re.compile(
    r'(?<![\w$.@-])((?:' + _MODIFIER + r'\s+)*)(class|interface|enum|record|@interface)'
    r'\s+([A-Za-z_$][\w$]*)')
_PACKAGE_RE = re.compile(r'^\s*package\s+([\w$.\s]+?)\s*;', re.M)
_IMPORT_RE = re.compile(r'^[ \t]*import\s+(static\s+)?([\w$.\s]+?(?:\.\s*\*)?)\s*;[ \t]*\n?', re.M)
# `public static void main(String[] args)` and its spellings: modifiers in
# any order, `String... args`, `String args[]`, `final String[] args`.
_MAIN_RE = re.compile(
    r'(?<![\w$.])((?:(?:public|static|final|synchronized|strictfp|@[\w$.]+)\s+)*)'
    r'void\s+main\s*\(\s*(?:final\s+)?(?:java\.lang\.)?String\s*(?:\[\s*\]|\.\.\.)?\s*'
    r'([A-Za-z_$][\w$]*)\s*(?:\[\s*\])?\s*\)\s*(throws\s+[\w$.,\s]+?)?\s*\{')
# Keywords, plus the java.lang names and the handful of identifiers every
# seed uses (`args`, `System.out.println`): a rename to or from one is a
# guaranteed failure, not an edge.
_JAVA_KEYWORDS = frozenset("""
abstract assert boolean break byte case catch char class const continue
default do double else enum extends final finally float for goto if
implements import instanceof int interface long native new package private
protected public return short static strictfp super switch synchronized this
throw throws transient try void volatile while true false null var record
yield sealed permits non when module open exports requires
String Object System Integer Long Double Float Short Byte Character Boolean
Math Thread Class Runtime Exception RuntimeException Error Throwable
args main length out err println print
""".split())


@dataclass
class JavaType:
    """One top-level type declaration, by span into the unit's text."""
    name: str
    kind: str
    start: int           # first modifier/annotation
    kw_start: int        # the `class`/`interface`/... keyword
    open_brace: int
    end: int             # one past the closing `}`
    modifiers: str = ""


@dataclass
class JavaUnit:
    text: str
    package: Optional[str] = None
    imports: List[str] = field(default_factory=list)
    preamble: str = ""          # comments before the first type (jtreg tags)
    types: List[JavaType] = field(default_factory=list)

    def type_text(self, t: JavaType) -> str:
        return self.text[t.start:t.end]


def split_java_file(content: str) -> JavaUnit:
    """Parse a compilation unit into package, imports, preamble and the
    top-level types, by span. Lexical, not a parser: good enough for the
    test-suite files this fuzzer reads, and it never raises."""
    masked = _mask(content)
    unit = JavaUnit(text=content)
    m = _PACKAGE_RE.search(masked)
    if m:
        unit.package = re.sub(r'\s+', '', m.group(1))
    depths = _brace_depths(masked)
    for im in _IMPORT_RE.finditer(masked):
        if depths[im.start()] != 0:
            continue
        unit.imports.append("import " + ("static " if im.group(1) else "")
                            + re.sub(r'\s+', '', im.group(2)) + ";")
    pos = 0
    while True:
        m = _TYPE_DECL_RE.search(masked, pos)
        if m is None:
            break
        if depths[m.start()] != 0:
            pos = m.end()
            continue
        ob = masked.find("{", m.end())
        if ob == -1:
            break
        close = _matching_brace(masked, ob)
        if close == -1:
            break
        end = close + 1
        # A stray `;` after a type is legal and belongs to it.
        nxt = re.match(r'[ \t]*;', masked[end:])
        if nxt:
            end += nxt.end()
        unit.types.append(JavaType(
            name=m.group(3), kind=m.group(2), start=m.start(),
            kw_start=m.start(2), open_brace=ob, end=end,
            modifiers=m.group(1) or ""))
        pos = end
    first = unit.types[0].start if unit.types else len(content)
    # Preamble: the comments before the first type, minus package/import.
    pre = content[:first]
    pre_masked = masked[:first]
    keep = []
    for cm in re.finditer(r'/\*.*?\*/|//[^\n]*', pre, re.S):
        # Only text the mask blanked is a comment (not a `//` in a string).
        if pre_masked[cm.start():cm.end()].strip() == "":
            keep.append(cm.group(0))
    unit.preamble = "\n".join(keep)
    return unit


@dataclass
class JavaMain:
    """The `main` method of a type: spans into the unit's text."""
    start: int           # first modifier
    param: str
    body_open: int       # the `{`
    body_close: int      # the matching `}`


def find_main(unit: JavaUnit, t: JavaType) -> Optional[JavaMain]:
    """The type's own `static void main(String[])`, at member depth."""
    masked = _mask(unit.text)
    seg_start, seg_end = t.open_brace + 1, t.end
    depth = 0
    i = seg_start
    for mm in _MAIN_RE.finditer(masked, seg_start, seg_end):
        # depth relative to the type body
        while i < mm.start():
            c = masked[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            i += 1
        if depth != 0 or "static" not in (mm.group(1) or ""):
            continue
        ob = mm.end() - 1
        close = _matching_brace(masked, ob)
        if close == -1:
            return None
        return JavaMain(start=mm.start(), param=mm.group(2), body_open=ob, body_close=close)
    return None


def main_type(unit: JavaUnit, filename: str = "") -> Optional[JavaType]:
    """The entry type: the public one with a `main`, else the one named
    after the file, else the first with a `main`."""
    with_main = [t for t in unit.types if find_main(unit, t)]
    if not with_main:
        return None
    for t in with_main:
        if re.search(r'\bpublic\b', t.modifiers):
            return t
    stem = re.sub(r'\.java$', '', (filename or "").rsplit("/", 1)[-1])
    for t in with_main:
        # setup.py flattens a seed's path into its name
        # (test_hotspot_jtreg_compiler_c2_TestX.java).
        if t.name == stem or stem.endswith("_" + t.name):
            return t
    return with_main[0]


@lru_cache(maxsize=4096)
def _entry_name(content: str, filename: str = "") -> Optional[str]:
    """Name of the entry type, cached: is_viable_pair asks for every pair."""
    t = main_type(split_java_file(content), filename)
    return t.name if t else None


_IDENT_RE = re.compile(r'(?<![\w$])[A-Za-z_$][\w$]*')


def code_identifiers(text: str) -> set:
    """Identifiers that occur in code (not strings/comments)."""
    return set(_IDENT_RE.findall(_mask(text)))


def rename_code_ident(text: str, old: str, new: str, members_only: bool = False) -> str:
    """Rename every code occurrence of `old` (never one in a string or
    comment). With `members_only`, a qualified use (`x.old`) is left
    alone: for a local that is some other object's member, while for a
    type or a static member `Outer.old` is the same declaration and must
    follow it."""
    masked = _mask(text)
    out, last = [], 0
    pat = re.compile(r'(?<![\w$])' + re.escape(old) + r'(?![\w$])')
    for m in pat.finditer(masked):
        # Never inside a package or import name (`jdk.test.lib`).
        ls = masked.rfind("\n", 0, m.start()) + 1
        if re.match(r'\s*(?:package|import)\b', masked[ls:m.start()]):
            continue
        if members_only:
            before = masked[:m.start()].rstrip()
            if before.endswith("."):
                continue
        out.append(text[last:m.start()])
        out.append(new)
        last = m.end()
    out.append(text[last:])
    return "".join(out)


def declared_type_names(text: str) -> set:
    """Every class/interface/enum/record declared anywhere in `text`."""
    return {m.group(3) for m in _TYPE_DECL_RE.finditer(_mask(text))}


# Local declarations: a type (primitive, `var`, or a capitalised reference
# type with optional generics/arrays) followed by a name and `=`/`;`/`:`/
# `,`/`)`. Also catches parameters and enhanced-for binders, which is what
# a collision check wants: all of them share the method's local namespace.
_LOCAL_DECL_RE = re.compile(
    r'(?<![\w$.])(?:byte|short|int|long|float|double|boolean|char|var|'
    r'[A-Z][\w$]*(?:\s*<[^;(){}=]*?>)?(?:\.[A-Z][\w$]*)*)(?:\s*\[\s*\])*\s+'
    r'([a-z_$][\w$]*)\s*(?=[=;:,)])')
_LAMBDA_PARAM_RE = re.compile(r'(?<![\w$.])([a-z_$][\w$]*)\s*->')
_LAMBDA_PARAMS_RE = re.compile(r'\(\s*([a-z_$][\w$]*(?:\s*,\s*[a-z_$][\w$]*)+)\s*\)\s*->')
_CATCH_RE = re.compile(r'\bcatch\s*\(\s*(?:final\s+)?[\w$.|\s]+?\s([a-z_$][\w$]*)\s*\)')
_PATTERN_RE = re.compile(r'\binstanceof\s+(?:final\s+)?[A-Z][\w$.<>]*\s+([a-z_$][\w$]*)\b')


def local_names(body: str) -> set:
    """Names a method body declares (locals, lambda/catch/pattern binders)."""
    masked = _mask(body)
    names = set(_LOCAL_DECL_RE.findall(masked))
    names.update(_LAMBDA_PARAM_RE.findall(masked))
    for grp in _LAMBDA_PARAMS_RE.findall(masked):
        names.update(x.strip() for x in grp.split(","))
    names.update(_CATCH_RE.findall(masked))
    names.update(_PATTERN_RE.findall(masked))
    return {n for n in names if n not in _JAVA_KEYWORDS}


# Member declarations at class-body depth: a field (`Type name =`/`;`/`,`)
# or a method (`Type name(`), with the modifiers before it.
_MEMBER_RE = re.compile(
    r'(?<![\w$.])((?:(?:public|protected|private|static|final|volatile|transient|'
    r'synchronized|native|abstract|strictfp|default|@[\w$.]+(?:\([^()]*\))?)\s+)*)'
    r'(?:<[^;{}()]*>\s+)?'
    r'((?:byte|short|int|long|float|double|boolean|char|void|[A-Za-z_$][\w$.]*'
    r'(?:\s*<[^;(){}=]*?>)?)(?:\s*\[\s*\])*)\s+([A-Za-z_$][\w$]*)\s*(\(|=|;|,|\[)')


@dataclass
class JavaMember:
    name: str
    type: str
    is_static: bool
    is_final: bool
    is_method: bool


def class_members(text: str, t: JavaType) -> List[JavaMember]:
    """Fields and methods declared directly in type `t` (depth 1)."""
    masked = _mask(text)
    out = []
    depth = 0
    i = t.open_brace + 1
    for m in _MEMBER_RE.finditer(masked, t.open_brace + 1, t.end - 1):
        while i < m.start():
            c = masked[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            i += 1
        if depth != 0:
            continue
        typ = re.sub(r'\s+', '', m.group(2))
        if typ in ("return", "new", "throw", "else", "case", "package", "import"):
            continue
        mods = m.group(1) or ""
        out.append(JavaMember(
            name=m.group(3), type=typ,
            is_static=bool(re.search(r'\bstatic\b', mods)) or t.kind == "interface",
            is_final=bool(re.search(r'\bfinal\b', mods)),
            is_method=m.group(4) == "("))
    return out


def _strip_public(modifiers_and_decl: str) -> str:
    return re.sub(r'\bpublic\s+', '', modifiers_and_decl, count=1)


def nest_type_text(type_text: str, kind: str) -> str:
    """A top-level declaration rewritten as a static member type."""
    masked = _mask(type_text)
    m = _TYPE_DECL_RE.match(masked)
    if not m:
        return type_text
    mods = type_text[:m.start(2)]
    rest = type_text[m.start(2):]
    if not re.search(r'\bstatic\b', mods):
        v = re.search(r'\bvalue\s+$', mods)
        # `static value class`, keeping `value` next to the keyword.
        mods = (mods[:v.start()] + "static " + mods[v.start():]) if v else mods + "static "
    return mods + rest


def merge_imports(host_imports: List[str], donor_imports: List[str],
                  host_top_types: set) -> List[str]:
    """Union of both import lists, dropping a donor single-type import
    that would clash with one of the host's (`java.util.List` vs
    `java.awt.List`) or with a top-level type the host declares — both
    are compile errors in the unit, not in the code that uses them."""
    out = list(dict.fromkeys(host_imports))
    simple = {}
    for im in out:
        mm = re.match(r'import\s+([\w$.]+)\.([\w$]+);$', im)
        if mm and mm.group(2) != "*":
            simple[mm.group(2)] = im
    for im in donor_imports:
        if im in out:
            continue
        mm = re.match(r'import\s+([\w$.]+)\.([\w$]+);$', im)
        if mm and mm.group(2) != "*":
            name = mm.group(2)
            if name in simple or name in host_top_types:
                continue
            simple[name] = im
        out.append(im)
    return out


def _tests_only(preamble: str) -> str:
    """The jtreg blocks of a donor's preamble (`@test`, `@run`...),
    without its licence header."""
    blocks = re.findall(r'/\*.*?\*/', preamble, re.S)
    return "\n".join(b for b in blocks if "@test" in b or "@run" in b)


@dataclass
class _Prepared:
    """Host and donor after every cross-seed rename, ready to combine."""
    host: JavaUnit
    host_main: JavaType
    donor: JavaUnit
    donor_main: Optional[JavaType]


class JavaFusionStrategy(GenericDataflowStrategy):
    """
    Java (javac + HotSpot) dataflow fusion.

    The rename is the shared one (FusionStrategy.rename_across): one of
    the donor's names becomes one of the host's. What makes it an edge in
    Java is where the donor's code ends up — inside a member type of the
    host's main class — so a *static field* of the host main class is in
    scope there, unqualified. Those are the visible names; a same-type
    pair is preferred, since `int` read where a `String` was is a compile
    error every time, not a coin flip.
    """
    LANGUAGE = "java"
    _BARE_IDENT_FALLBACK = False
    _DATAFLOW_KEYWORDS = _JAVA_KEYWORDS
    _TYPED_RENAME_SHARE = 0.9
    _typed_draw = False

    def __init__(self, project_root="projects/openjdk", lightweight: bool = False):
        super().__init__(mutator=BaseMutator(), lightweight=lightweight)
        self.project_root = project_root
        self.mutation = True

    # -- names ---------------------------------------------------------------

    def _lightweight_vars(self, code: str) -> List[str]:
        """Declared names (locals and fields), not every identifier: type
        and method names read the same lexically and renaming one to a
        variable is a guaranteed failure."""
        names = list(local_names(code))
        unit = split_java_file(code)
        for t in unit.types:
            names.extend(m.name for m in class_members(code, t) if not m.is_method)
        return list(dict.fromkeys(n for n in names if n not in _JAVA_KEYWORDS))

    def _filter_dataflow_names(self, code: str, names):
        """Values only: drop type names, and anything that never occurs
        as a bare (unqualified, non-call) use."""
        types = declared_type_names(code)
        masked = _mask(code)
        out = []
        for n in names:
            if n in types or n in _JAVA_KEYWORDS or not re.match(r'[A-Za-z_$][\w$]*$', n):
                continue
            # CamelCase is a type by convention (`TimeUnit`, `Override`),
            # imported ones included; UPPER_CASE is a constant and stays.
            if re.match(r'[A-Z][a-z0-9]', n) and not re.match(r'[A-Z0-9_$]+$', n):
                continue
            if not re.search(r'(?<![\w$.])' + re.escape(n) + r'(?![\w$])(?!\s*\()', masked):
                continue
            out.append(n)
        return out

    def _visible_dataflow_names(self, code: str):
        """Static fields of the main class: what the donor's code, nested
        inside that class, can read unqualified."""
        unit = split_java_file(code)
        mt = main_type(unit)
        if mt is None:
            return set()
        return {m.name for m in class_members(code, mt) if m.is_static and not m.is_method}

    def _dataflow_replace(self, code: str, old: str, new: str) -> str:
        """Rewrite a weighted-random subset of `old`'s *read* uses.

        Not the declaration (`int old =`), not a member access (`x.old`),
        not a call (`old(`), not an assignment target (the host's field
        may be final, and writing it is not the edge anyway), not an
        import, and never inside a string or comment.
        """
        from core.fusion.base import pick_occurrence_count
        masked = _mask(code)
        uses = []
        for m in re.finditer(r'(?<![\w$])' + re.escape(old) + r'(?![\w$])', masked):
            before = masked[:m.start()]
            after = masked[m.end():]
            if before.rstrip().endswith(".") or re.match(r'\s*\(', after):
                continue
            if re.match(r'\s*(?:[-+*/%&|^]|<<|>>>?)?=(?!=)', after) or re.match(r'\s*(?:\+\+|--)', after):
                continue
            if before.rstrip().endswith(("++", "--")):
                continue
            # A receiver (`old.size()`, `old[i]`) only survives a rename
            # to a value of the same type, which only the typed draw knows.
            if not self._typed_draw and re.match(r'\s*(?:\.(?!\.)|\[)', after):
                continue
            line_start = before.rfind("\n") + 1
            if re.match(r'\s*(?:import|package)\b', masked[line_start:m.start()]):
                continue
            # A declaration: preceded by a type token (`int old`, `Foo<T> old`,
            # `String[] old`).
            if re.search(r'(?:\b(?:byte|short|int|long|float|double|boolean|char|var)|[\w$>\]])\s+$', before) \
                    and not re.search(r'\b(?:return|case|throw|new|else|yield|assert)\s+$', before) \
                    and re.match(r'\s*[=;:,)]', after):
                continue
            uses.append(m)
        if not uses:
            return code
        k = min(pick_occurrence_count(), len(uses))
        for m in sorted(random.sample(uses, k), key=lambda x: x.start(), reverse=True):
            code = code[:m.start()] + new + code[m.end():]
        return code

    _TYPED_LOCAL_RE = re.compile(
        r'(?<![\w$.])(byte|short|int|long|float|double|boolean|char|String|'
        r'[A-Z][\w$]*(?:<[^;(){}=]*?>)?)((?:\s*\[\s*\])*)\s+([a-z_$][\w$]*)\s*(?=[=;:,)])')

    def rename_across(self, code_a: str, code_b: str, names_a=None, names_b=None):
        """Prefer a host static field and a donor variable of the same
        declared type; 10% of draws, and whenever none pairs up, the
        shared untyped rename."""
        if random.random() < self._TYPED_RENAME_SHARE:
            unit = split_java_file(code_a)
            mt = main_type(unit)
            if mt is not None:
                fields = {}
                for m in class_members(code_a, mt):
                    if m.is_static and not m.is_method:
                        fields.setdefault(m.type, []).append(m.name)
                b_idents = code_identifiers(code_b)
                pairs = []
                for mm in self._TYPED_LOCAL_RE.finditer(_mask(code_b)):
                    typ = re.sub(r'\s+', '', mm.group(1) + mm.group(2))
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
        return bool(self._entry(parent_a) and self._entry(parent_b))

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

    @staticmethod
    def _entry(seed: Seed):
        return _entry_name(seed.content or "", (seed.metadata or {}).get("filename", ""))

    # -- combination ---------------------------------------------------------

    def _prepare(self, host: Seed, donor: Seed, host_code: str, donor_code: str,
                 tag: str) -> Optional[_Prepared]:
        """Parse both and remove every type-name collision.

        A type the host declares and the donor's code mentions (or the
        reverse) is renamed on the declaring side: once the donor's types
        are members of the host's main class, a member type shadows an
        import or a top-level type of the same simple name for everything
        inside that class. Two seeds both called `Test` is the common case.
        """
        hu = split_java_file(host_code)
        hmain = main_type(hu, (host.metadata or {}).get("filename", ""))
        if hmain is None:
            return None
        du = split_java_file(donor_code)
        if not du.types:
            return None
        donor_idents = code_identifiers(donor_code)
        for name in sorted(declared_type_names(host_code) & donor_idents):
            host_code = rename_code_ident(host_code, name, _unique_suffixed(host_code + donor_code, name, "h" + tag))
        host_idents = code_identifiers(host_code)
        for name in sorted(declared_type_names(donor_code) & host_idents):
            donor_code = rename_code_ident(donor_code, name, _unique_suffixed(host_code + donor_code, name, tag))
        hu = split_java_file(host_code)
        du = split_java_file(donor_code)
        hmain = next((t for t in hu.types if t.start == hmain.start or t.name == hmain.name), None) \
            or main_type(hu)
        if hmain is None:
            return None
        dmain = main_type(du, (donor.metadata or {}).get("filename", ""))
        return _Prepared(host=hu, host_main=hmain, donor=du, donor_main=dmain)

    def _assemble(self, p: _Prepared, host_main_text: str, extra_members: str = "",
                  donor_types_text: Optional[List[str]] = None) -> str:
        """Host unit with `host_main_text` replacing its main type and the
        donor's types appended to it as members."""
        hu, du = p.host, p.donor
        if donor_types_text is None:
            donor_types_text = [du.type_text(t) for t in du.types]
        nested = "\n\n".join(
            "    " + nest_type_text(txt, t.kind).replace("\n", "\n    ")
            for txt, t in zip(donor_types_text, du.types))
        # Insert before the main type's closing brace.
        close = host_main_text.rstrip().rfind("}")
        host_main_text = (host_main_text[:close].rstrip() + "\n\n"
                          + (extra_members + "\n\n" if extra_members else "")
                          + nested + "\n}" + host_main_text[close + 1:])
        parts = []
        if hu.preamble:
            parts.append(hu.preamble)
        dtests = _tests_only(du.preamble)
        if dtests:
            parts.append(dtests)
        # The package: the host's, or the donor's when the host has none.
        # A jtreg test's same-package helpers (compiler/c2/Helper.java next
        # to the test) are found through the driver's -sourcepath, but only
        # from inside that package: a host in the unnamed package can take
        # the donor's, and a host with its own imports the donor's.
        package = hu.package or du.package
        donor_imports = list(du.imports)
        if hu.package and du.package and du.package != hu.package:
            donor_imports.append(f"import {du.package}.*;")
        if package:
            parts.append(f"package {package};")
        imports = merge_imports(hu.imports, donor_imports, {t.name for t in hu.types})
        if imports:
            parts.append("\n".join(imports))
        body = []
        for t in hu.types:
            if t is p.host_main:
                body.append(host_main_text)
            else:
                # Only the entry type may stay public: javac ties a public
                # top-level type to its file name.
                body.append(_strip_public(hu.type_text(t)) if re.search(r'\bpublic\b', t.modifiers)
                            else hu.type_text(t))
        parts.append("\n\n".join(body))
        return "\n\n".join(parts) + "\n"

    _WRAPPER = """\
    public static void main(String[] {p}) throws Throwable {{  {tag}
        try {{ {host}({p}); }} catch (Throwable ffl$t) {{ }}
        try {{ {donor}.main({p}); }} catch (Throwable ffl$t) {{ }}
    }}"""

    def _wrapped(self, p: _Prepared, tag_kind: str, extra_members: str = "",
                 donor_types_text=None) -> Optional[str]:
        """Host main renamed, a new `main` running host then donor."""
        hu = p.host
        hm = find_main(hu, p.host_main)
        if hm is None or p.donor_main is None:
            return None
        text = hu.type_text(p.host_main)
        off = p.host_main.start
        host_fn = _unique_suffixed(hu.text, "ffl$hostMain", "x")
        # Rename the declaration only: `void main(` -> `void ffl$hostMain(`.
        decl_end = hm.body_open - off
        head = text[:decl_end]
        head_new = re.sub(r'\bvoid(\s+)main(\s*\()', lambda mm: f"void{mm.group(1)}{host_fn}{mm.group(2)}",
                          head[hm.start - off:], count=1)
        # The original keeps its modifiers but must not be `public static
        # void main` any more; it also may not throw checked exceptions the
        # wrapper does not declare — the wrapper declares Throwable.
        text = text[:hm.start - off] + head_new + text[decl_end:]
        wrapper = self._WRAPPER.format(p=hm.param, tag=self._tag(tag_kind),
                                       host=host_fn, donor=p.donor_main.name)
        members = wrapper + ("\n\n" + extra_members if extra_members else "")
        return self._assemble(p, text, members, donor_types_text)

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        direction = "ab"
        # The edge needs a static field of the host's main class (the only
        # names the nested donor sees unqualified). The shared rename's
        # fallback, renaming A toward B's file-scope names, does not hold
        # here — the host cannot see the donor's nested members — so the
        # roles are swapped instead when only B has such fields.
        if (not self._visible_dataflow_names(parent_a.content or "")
                and self._visible_dataflow_names(parent_b.content or "")):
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
        p = self._prepare(parent_a, parent_b, code_a, code_b, "b" + re.sub(r"\W", "_", parent_b.id[:6]))
        content = self._wrapped(p, "dataflow") if p else None
        if content is None:
            content = code_a          # no entry point to combine at
            df_mode = 'df_unfusable'
        return Seed(content=content, metadata={
            "parents": [parent_a.id, parent_b.id],
            "type": "java",
            "extension": ".java",
            "mode": df_mode,
            "description": f"Fused {parent_a.id} + {parent_b.id}",
        })


class JavaStateFusionStrategy(StateFusion, JavaFusionStrategy):
    """
    State fusion for Java: the two `main` bodies are interleaved
    statement-wise (core/fusion/state_analysis.py's four-segment cut,
    A_prefix + B_prefix + A_suffix + B_suffix) into one method.

    That method is the donor main type's `main`, not the host's. Inside
    the donor's (now nested) class both sides' names resolve: the donor's
    own members directly, the host's static members through the enclosing
    class. The host's `main` just calls it. For that to hold, three more
    collisions are removed first: host static members the donor's class
    also declares (the donor's would shadow them), locals both bodies
    declare (Java forbids redeclaring one in a method), and the parameter
    name, which becomes the host's.
    """

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        return self._has_entries(parent_a, parent_b)

    def _direction_viable(self, host: Seed, donor: Seed) -> bool:
        return bool(self._entry(host) and self._entry(donor))

    def _state_prepare(self, host: Seed, donor: Seed):
        tag = "d" + re.sub(r"\W", "_", donor.id[:6])
        p = self._prepare(host, donor, host.content or "", donor.content or "", tag)
        if p is None or p.donor_main is None:
            return host.content, "", None
        hm = find_main(p.host, p.host_main)
        dm = find_main(p.donor, p.donor_main)
        if hm is None or dm is None:
            return host.content, "", None
        host_code, donor_code = p.host.text, p.donor.text

        # Host static members that the donor's class also declares.
        dmembers = {m.name for m in class_members(donor_code, p.donor_main)}
        dmembers |= declared_type_names(p.donor.type_text(p.donor_main))
        for m in class_members(host_code, p.host_main):
            if m.is_static and m.name in dmembers and m.name != "main":
                host_code = rename_code_ident(host_code, m.name,
                                              _unique_suffixed(host_code + donor_code, m.name, "h" + tag),
                                              members_only=False)
        p = self._reparse(p, host_code, donor_code)
        hm, dm = find_main(p.host, p.host_main), find_main(p.donor, p.donor_main)
        if hm is None or dm is None:
            return host.content, "", None
        host_body = p.host.text[hm.body_open + 1:hm.body_close]
        donor_body = p.donor.text[dm.body_open + 1:dm.body_close]

        # The donor's parameter becomes the host's.
        if dm.param != hm.param:
            donor_body = rename_code_ident(donor_body, dm.param, hm.param, members_only=True)
        # Locals: a donor local the host's body mentions, then a host local
        # the donor's body mentions, renamed on its own side.
        host_ids = code_identifiers(host_body)
        for n in sorted(local_names(donor_body) & (host_ids | {hm.param})):
            donor_body = rename_code_ident(donor_body, n,
                                           _unique_suffixed(host_body + donor_body, n, tag), members_only=True)
        donor_ids = code_identifiers(donor_body)
        for n in sorted(local_names(host_body) & donor_ids):
            host_body = rename_code_ident(host_body, n,
                                          _unique_suffixed(host_body + donor_body, n, "h" + tag), members_only=True)
        return host_body.strip("\n"), donor_body.strip("\n"), (p, hm, dm)

    def _reparse(self, p: _Prepared, host_code: str, donor_code: str) -> _Prepared:
        hu, du = split_java_file(host_code), split_java_file(donor_code)
        hmain = next((t for t in hu.types if t.name == p.host_main.name), None) or main_type(hu)
        dmain = next((t for t in du.types if t.name == p.donor_main.name), None) or main_type(du)
        return _Prepared(host=hu, host_main=hmain, donor=du, donor_main=dmain)

    def _state_graft_donor(self, donor_body: str, donor_point) -> str:
        from core.fusion.state_analysis import truncate_to_balanced
        lines = donor_body.splitlines()
        start = (donor_point.line_idx + 1) if donor_point else 0
        return "\n".join(lines[:truncate_to_balanced(donor_body, start, "java")])

    def _state_assemble(self, context, fused_body, host, donor, direction, host_point):
        if context is None:
            return host.content
        p, hm, dm = context
        param = hm.param
        # The donor's main, rewritten to hold the fused body.
        dtext = p.donor.text
        new_donor_main = (f"public static void main(String[] {param}) throws Throwable {{\n"
                          + fused_body + "\n    }")
        dtext = dtext[:dm.start] + new_donor_main + dtext[dm.body_close + 1:]
        du = split_java_file(dtext)
        dmain = next((t for t in du.types if t.name == p.donor_main.name), None)
        # The host's main just enters the donor's class.
        htext = p.host.text
        new_host_main = (f"public static void main(String[] {param}) throws Throwable {{  "
                         f"{self._tag('state')}\n        {p.donor_main.name}.main({param});\n    }}")
        htext = htext[:hm.start] + new_host_main + htext[hm.body_close + 1:]
        hu = split_java_file(htext)
        hmain = next((t for t in hu.types if t.name == p.host_main.name), None)
        if hmain is None or dmain is None:
            return host.content
        q = _Prepared(host=hu, host_main=hmain, donor=du, donor_main=dmain)
        return self._assemble(q, hu.type_text(hmain))

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        return {"type": "java", "extension": ".java"}


class JavaDeclarationFusionStrategy(DeclarationFusion, JavaFusionStrategy):
    """
    Declaration fusion for Java: the donor's types are nested into the
    host as for dataflow fusion, and then one of the host's own
    declarations is pointed at one of them:

      extends     a host class (not the main class: a class extending its
                  own member type is cyclic) gains `extends Main.D`, D a
                  concrete, non-final donor class constructible with no
                  arguments. Class hierarchy analysis, vtable layout and
                  C2's type-profile speculation all key on the hierarchy,
                  so a new superclass under an unrelated program reaches
                  code a single seed rarely does.
      implements  a host class gains a donor interface with no abstract
                  method (a marker, or default-only).
      field       a static field of donor type, initialised in the main
                  class's static initialiser — the donor class is then
                  loaded and initialised during the host's own <clinit>.
    """

    def _direction_viable(self, host: Seed, donor: Seed) -> bool:
        return bool(self._entry(host) and self._entry(donor))

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        return self._direction_viable(parent_a, parent_b) or self._direction_viable(parent_b, parent_a)

    @staticmethod
    def _constructible(text: str, t: JavaType) -> bool:
        """A no-argument constructor exists (explicit or implicit)."""
        body = _mask(text)[t.open_brace + 1:t.end - 1]
        ctors = re.findall(r'(?<![\w$.])' + re.escape(t.name) + r'\s*\(([^)]*)\)\s*(?:throws[^{]*)?\{', body)
        if not ctors:
            return True
        return any(not c.strip() for c in ctors)

    def _donor_candidates(self, du: JavaUnit):
        """(kind, type) pairs the donor offers."""
        out = []
        for t in du.types:
            nested_text = du.type_text(t)
            mods = t.modifiers
            if t.kind == "class":
                if re.search(r'\b(?:final|sealed|abstract)\b', mods):
                    continue
                head = _mask(du.text)[t.kw_start:t.open_brace]
                if "<" in head.split("extends")[0].split("implements")[0]:
                    continue          # generic: raw use is a warning, but skip
                if self._constructible(du.text, t):
                    out.append(("extends", t))
                    out.append(("field", t))
            elif t.kind == "interface":
                body = _mask(nested_text)
                body = body[body.find("{") + 1:body.rfind("}")]
                # Abstract methods at depth 0 of the body: `T name(...);`
                depth, abstract = 0, False
                for mm in re.finditer(r'[{}]|\)\s*(?:throws[^;{]*)?;', body):
                    tok = mm.group(0)
                    if tok == "{":
                        depth += 1
                    elif tok == "}":
                        depth -= 1
                    elif depth == 0:
                        abstract = True
                        break
                if not abstract and "<" not in _mask(du.text)[t.kw_start:t.open_brace]:
                    out.append(("implements", t))
            elif t.kind == "enum":
                out.append(("field", t))
        return out

    _HOST_CLASS_RE = re.compile(
        r'(?<![\w$.@-])((?:' + _MODIFIER + r'\s+)*)(class)\s+([A-Za-z_$][\w$]*)\s*(<[^{]*?>)?\s*'
        r'((?:extends\s+[\w$.<>,\s]+?)?)\s*((?:implements\s+[\w$.<>,\s]+?)?)\s*((?:permits\s+[\w$.<>,\s]+?)?)\s*\{')

    def _build_declaration_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
        tag = "d" + re.sub(r"\W", "_", donor.id[:6])
        p = self._prepare(host, donor, host.content or "", donor.content or "", tag)
        content, kind, donated = None, "none", None
        if p is not None and p.donor_main is not None:
            hu, du = p.host, p.donor
            cands = self._donor_candidates(du)
            random.shuffle(cands)
            main_name = p.host_main.name
            masked = _mask(hu.text)
            # Host classes that may take a new supertype: not the main
            # class, not an anonymous/local class (those are in method
            # bodies — depth checked below), and for `extends` not one
            # that already extends something.
            depths = _brace_depths(masked)
            mt = p.host_main
            hosts = []
            for m in self._HOST_CLASS_RE.finditer(masked):
                if m.group(3) == main_name:
                    continue
                d = depths[m.start(2)]
                inside_main = mt.open_brace < m.start() < mt.end
                # Top-level (depth 0) or a member of the main type (depth 1).
                if not (d == 0 or (inside_main and d == 1)):
                    continue
                if re.search(r'\b(?:record|enum)\b', m.group(0)):
                    continue
                hosts.append(m)
            for ckind, t in cands:
                qualified = f"{main_name}.{t.name}"
                if ckind == "extends":
                    targets = [m for m in hosts if not m.group(5).strip()]
                    if not targets:
                        continue
                    m = random.choice(targets)
                    ins = m.end(4) if m.group(4) else m.end(3)
                    new_host = hu.text[:ins] + f" extends {qualified}" + hu.text[ins:]
                elif ckind == "implements":
                    if not hosts:
                        continue
                    m = random.choice(hosts)
                    if m.group(6).strip():
                        ins = m.end(6)
                        new_host = hu.text[:ins] + f", {qualified}" + hu.text[ins:]
                    else:
                        ins = m.end(5) if m.group(5).strip() else (m.end(4) if m.group(4) else m.end(3))
                        new_host = hu.text[:ins] + f" implements {qualified}" + hu.text[ins:]
                else:
                    init = (f"{t.name}.values().length > 0 ? {t.name}.values()[0] : null"
                            if t.kind == "enum" else f"new {t.name}()")
                    fname = _unique_suffixed(hu.text + du.text, "ffl$decl", tag)
                    extra = f"    static {t.name} {fname} = {init};  {self._tag('declaration')}"
                    content = self._wrapped(p, "declaration", extra_members=extra)
                    kind, donated = ckind, t.name
                    break
                # Re-anchor the prepared host on the rewritten text and tag
                # the altered header line.
                nl = new_host.find("\n", ins)
                if nl == -1:
                    nl = len(new_host)
                new_host = new_host[:nl] + f"  {self._tag('declaration')}" + new_host[nl:] \
                    if "//" not in new_host[new_host.rfind("\n", 0, ins) + 1:nl] else new_host
                hu2 = split_java_file(new_host)
                hmain2 = next((x for x in hu2.types if x.name == main_name), None)
                if hmain2 is None:
                    continue
                q = _Prepared(host=hu2, host_main=hmain2, donor=du, donor_main=p.donor_main)
                content = self._wrapped(q, "declaration")
                if content:
                    kind, donated = ckind, t.name
                    break
            if content is None:
                content = self._wrapped(p, "declaration")
        if content is None:
            content = host.content
        return Seed(content=content, metadata={
            "parents": [host.id, donor.id],
            "type": "java",
            "extension": ".java",
            "donated_type": donated,
            "mode": f"decl_{kind}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({direction})",
        })
