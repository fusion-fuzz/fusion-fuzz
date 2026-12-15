"""Go fusion strategies."""

import random
import re
from typing import List

from core.fusion.mutation import BaseMutator
from core.fusion.base import (
    GenericDataflowStrategy, Seed, _unique_suffixed, pick_occurrence_count,
    rename_all_word_occurrences, replace_word_occurrences, StateFusion,
)


# ==========================================
# Go
# ==========================================

# Go's file structure is rigid in a way that shapes every strategy here:
# exactly one `package` clause, and it must come first; imports next; then
# declarations. Two Go files therefore cannot simply be concatenated the
# way two C translation units can.
_GO_PACKAGE_RE = re.compile(r'^package\s+(\w+)\s*$', re.M)
_GO_IMPORT_BLOCK_RE = re.compile(r'^import\s*\(([^)]*)\)\s*$', re.M | re.S)
_GO_IMPORT_ONE_RE = re.compile(r'^import\s+((?:[\w.]+\s+)?(?:"[^"]+"|`[^`]+`))\s*$', re.M)
_GO_IMPORT_SPEC_RE = re.compile(r'((?:[\w.]+\s+)?(?:"[^"]+"|`[^`]+`))')

# Top-level declarations, matched at column 0 — anything indented belongs to
# a function body and is not a package-scope name.
_GO_TOPLEVEL_FUNC_RE = re.compile(r'^func\s+(\w+)\s*[\(\[]', re.M)
_GO_TOPLEVEL_TYPE_RE = re.compile(r'^type\s+(\w+)\b', re.M)
_GO_TOPLEVEL_VAR_RE = re.compile(r'^(?:var|const)\s+(\w+)\b', re.M)
# `var a, b int` / `const x, y = 1, 2`: the whole name list.
_GO_TOPLEVEL_VARSPEC_RE = re.compile(r'^(?:var|const)\s+([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\b', re.M)
# Grouped declarations at column 0, up to the closing paren at column 0.
_GO_TOPLEVEL_GROUP_RE = re.compile(r'^(var|const|type)\s*\(\s*\n(.*?)^\)', re.M | re.S)
_GO_BUILD_CONSTRAINT_RE = re.compile(r'^//(?:go:build|\s*\+build)\b[^\n]*\n?', re.M)

# Declarations Go explicitly permits more than one of, so a collision here
# is not a collision. `init` may be declared repeatedly in one package and
# every copy runs; `_` is the blank identifier.
_GO_REDECLARABLE = frozenset({"init", "_"})


def split_go_file(content):
    """Split a Go file into (package_name, import_specs, body).

    The body is everything after the package clause and import
    declarations, with those removed — which is what makes two files
    joinable at all.
    """
    package = None
    m = _GO_PACKAGE_RE.search(content)
    if m:
        package = m.group(1)

    imports = []
    body = content
    for rx in (_GO_IMPORT_BLOCK_RE, _GO_IMPORT_ONE_RE):
        for match in list(rx.finditer(body)):
            group = match.group(1)
            if rx is _GO_IMPORT_BLOCK_RE:
                imports.extend(x.strip() for x in _GO_IMPORT_SPEC_RE.findall(group))
            else:
                imports.append(group.strip())
        body = rx.sub("", body)
    if m:
        body = _GO_PACKAGE_RE.sub("", body, count=1)
    # Build constraints are only honoured at the top of the file and
    # a fused child targets whatever GOOS/GOARCH the driver draws, so
    # one seed's `//go:build linux` would exclude the whole child on
    # every other target ("build constraints exclude all Go files").
    body = _GO_BUILD_CONSTRAINT_RE.sub("", body)
    return package, list(dict.fromkeys(i for i in imports if i)), body.strip("\n")


def go_toplevel_names(body):
    """Package-scope names declared in `body`.

    Includes grouped declarations — `var ( a = 1; b = 2 )`, `const (...)`,
    `type (...)` — and multi-name specs (`var a, b int`), which the
    one-regex-per-keyword scan missed: every such name then collided
    across the two halves as "x redeclared in this block".
    """
    names = set()
    for rx in (_GO_TOPLEVEL_FUNC_RE, _GO_TOPLEVEL_TYPE_RE):
        names.update(rx.findall(body))
    for m in _GO_TOPLEVEL_VARSPEC_RE.finditer(body):
        for n in re.findall(r'[A-Za-z_]\w*', m.group(1)):
            names.add(n)
    for m in _GO_TOPLEVEL_GROUP_RE.finditer(body):
        kind, block = m.group(1), m.group(2)
        for line in block.splitlines():
            line = line.split("//", 1)[0].strip()
            if not line:
                continue
            if kind == "type":
                mm = re.match(r'([A-Za-z_]\w*)', line)
                if mm:
                    names.add(mm.group(1))
            else:
                # `a, b = 1, 2` / `a, b int` / `a = 1`: the leading
                # comma-separated identifier list is the name list.
                mm = re.match(r'([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)', line)
                if mm:
                    names.update(re.findall(r'[A-Za-z_]\w*', mm.group(1)))
    return names - _GO_REDECLARABLE


def assemble_go_file(package, imports, *bodies):
    """Build one compilable file from merged parts.

    Imports are merged rather than dropped, and both bodies are always
    kept, because Go makes an *unused import* a compile error: an import
    is only safe to carry if the code that used it comes with it.
    """
    parts = [f"package {package or 'main'}"]
    specs = list(dict.fromkeys(i for i in imports if i))
    # A rename can take away the only use of a package; Go rejects the
    # import then ("imported and not used", 4% of dataflow failures).
    # Keep an import only while some body still mentions its name;
    # blank (`_`) and dot imports are side-effect/namespace imports and
    # are kept regardless.
    text = "\n".join(b for b in bodies if b)
    kept = []
    for spec in specs:
        m = re.match(r'\s*(?:(\S+)\s+)?"([^"]+)"', spec)
        if not m:
            kept.append(spec)
            continue
        alias, path = m.group(1), m.group(2)
        if alias in ("_", "."):
            kept.append(spec)
            continue
        name = alias or path.rsplit("/", 1)[-1]
        if re.search(r'(?<![\w.])' + re.escape(name) + r'\.', text):
            kept.append(spec)
    if kept:
        parts.append("import (\n" + "\n".join(f"\t{i}" for i in kept) + "\n)")
    parts.extend(b for b in bodies if b and b.strip())
    return "\n\n".join(parts) + "\n"


class GoFusionStrategy(GenericDataflowStrategy):
    """
    Go (gc) fusion strategy.

    Dataflow fusion is the shared rename (FusionStrategy.rename_across):
    a name from A replaces a name in B. Go is a good fit for it — both
    bodies end up at package scope in one file, so A's top-level names
    really are visible where B uses them.

    Everything else here is about Go's structural rules. Concatenation
    alone produces a file with two `package` clauses and two import
    blocks, which fails in the parser before any of the compiler this
    fuzzer is aiming at ever runs.
    """
    _BARE_IDENT_FALLBACK = True


    LANGUAGE = "go"

    # Keywords and predeclared identifiers: renaming to or from one of
    # these is a guaranteed parse failure (`int32 main()`), not a
    # dataflow edge. See FusionStrategy._DATAFLOW_KEYWORDS.
    _DATAFLOW_KEYWORDS = frozenset({
        "break", "case", "chan", "const", "continue", "default", "defer",
        "else", "fallthrough", "for", "func", "go", "goto", "if", "import",
        "interface", "map", "package", "range", "return", "select", "struct",
        "switch", "type", "var",
        "bool", "byte", "complex64", "complex128", "error", "float32",
        "float64", "int", "int8", "int16", "int32", "int64", "rune", "string",
        "uint", "uint8", "uint16", "uint32", "uint64", "uintptr", "any",
        "comparable", "true", "false", "iota", "nil",
        "append", "cap", "clear", "close", "complex", "copy", "delete",
        "imag", "len", "make", "max", "min", "new", "panic", "print",
        "println", "real", "recover",
        "main", "init",
    })

    def __init__(self, project_root="projects/go", lightweight: bool = False):
        super().__init__(mutator=BaseMutator(), lightweight=lightweight)
        self.project_root = project_root
        self.mutation = True
        self.dataflow_fusion = True

    # Go identifiers are bare, so a substring replace would corrupt
    # unrelated names — the same reason ClangFusionStrategy overrides this.
    def _lightweight_replace(self, code: str, var: str, bridge: str) -> str:
        return replace_word_occurrences(code, var, bridge)

    def _dataflow_replace(self, code: str, old: str, new: str) -> str:
        """Rename value uses only: not a package qualifier (`fmt.Print`,
        `unsafe.Sizeof` — "undefined: I1" was the largest remaining Go
        dataflow class), not a selector (`x.old`), not the declaration
        (`old := `, `var old`, `func old(`), whose rename strands every
        other use."""
        def _is_use(mm):
            before = code[:mm.start()]
            after = code[mm.end():]
            if re.match(r'\s*\.', after) or before.endswith('.'):
                return False
            if before.endswith(('"', '`')) or after.startswith(('"', '`')):
                return False                                   # import path / string
            if re.match(r'\s*(?:,\s*[\w, ]+)?\s*:=', after):
                return False
            if re.search(r'\b(?:var|const|func|type|package|import)\s+$', before):
                return False
            if re.match(r'\s*\(', after) and re.search(r'\bfunc\s*$', before):
                return False
            if re.match(r'\s*\(', after):
                return False              # callee position: a value cannot replace it ("cannot call non-function")
            return True
        uses = [mm for mm in re.finditer(r'(?<![\w])' + re.escape(old) + r'(?![\w])', code) if _is_use(mm)]
        if not uses:
            return code
        k = min(pick_occurrence_count(), len(uses))
        for mm in sorted(random.sample(uses, k), key=lambda x: x.start(), reverse=True):
            code = code[:mm.start()] + new + code[mm.end():]
        if k == len(uses):
            # Every use went to the new name: Go rejects a local that is
            # declared and never read ("declared and not used", 14% of
            # dataflow and 16% of combined failures). `_ = old` after the
            # declaration keeps the program legal without changing what
            # it computes; a package-level `var` needs no such line.
            m = re.search(r'^([ \t]+)(?:var\s+' + re.escape(old) + r'\b|(?:[\w, ]*\b)?' + re.escape(old)
                          + r'\b[\w, ]*:=)[^\n]*', code, re.M)
            if m:
                # Same line (`x := 3; _ = x`): a rename must not change B's
                # line count (the tags and the reducer rely on it).
                line = m.group(0)
                cut = line.find('//')
                head = line if cut < 0 else line[:cut]
                tail = '' if cut < 0 else line[cut:]
                code = code[:m.start()] + head.rstrip() + f"; _ = {old}" + (' ' + tail if tail else '') + code[m.end():]
        return code

    _GO_DECL_RE = re.compile(
        r'\bvar\s+([A-Za-z_]\w*)|^\s*([A-Za-z_]\w*)\s*:=(?!=)', re.M)

    def _lightweight_vars(self, code: str) -> List[str]:
        """Declared names, rather than every identifier.

        Package and type names read the same as variables lexically, and
        renaming `fmt` to a local is a guaranteed parse failure rather than
        an interesting one — see FusionStrategy._DATAFLOW_KEYWORDS for the
        same argument about keywords.
        """
        names = []
        for m in self._GO_DECL_RE.finditer(code):
            names.append(m.group(1) or m.group(2))
        return list(dict.fromkeys(n for n in names if n))

    # `var` only: a renamed use may sit on the left of `=`, and assigning
    # to a package `const` is an error every time.
    # Package-level `var` and `const`: both are values another function
    # can refer to (the test corpus declares far more consts than vars;
    # with vars alone 226 of 300 dev pairs had no donor).
    _GO_PKG_VAR_RE = re.compile(r'^(?:var|const)\s+([A-Za-z_]\w*)', re.M)
    _GO_PKG_GROUP_RE = re.compile(r'^(?:var|const)\s*\((.*?)^\)', re.M | re.S)

    _GO_TYPE_PARAM_RE = re.compile(r'(?:type|func)\s+\w+\s*\[([^\]\n]*)\]')

    def _filter_dataflow_names(self, code: str, names):
        """Drop names that are not values in scope anywhere: a name only
        ever seen as a selector member (`fmt.Println`, `x.doSomething`),
        a generic type parameter (`type Bar[A1, A2 any]`), and Go's
        predeclared identifiers. "undefined: X" was 57 of 151 dataflow
        failures on the dev sample; 17 of those were these."""
        tparams = set()
        for m in self._GO_TYPE_PARAM_RE.finditer(code):
            for part in m.group(1).split(','):
                tok = part.strip().split()
                if tok:
                    tparams.add(tok[0])
        out = []
        for n in names:
            if n in tparams or n in self._GO_PREDECLARED:
                continue
            bare = re.search(r'(?<![\w.])' + re.escape(n) + r'(?![\w])', code)
            if not bare:
                continue        # selector member only
            out.append(n)
        return out

    _GO_PREDECLARED = frozenset({
        "append", "cap", "close", "complex", "copy", "delete", "imag", "len", "make",
        "new", "panic", "print", "println", "real", "recover", "clear", "min", "max",
        "true", "false", "nil", "iota", "error", "any", "comparable",
    })

    # Kind of a package-level value: its explicit type (`var x int`,
    # `const c uint8 = 1`) or the literal kind of its initializer.
    _GO_VALUE_RE = re.compile(r'(?m)^(?:var|const)\s+([A-Za-z_]\w*)(?:\s+([A-Za-z_][\w.\[\]*]*))?\s*(?:=\s*([^\n]+?))?\s*$')
    _TYPED_RENAME_SHARE = 0.9

    @classmethod
    def _go_value_kinds(cls, code: str) -> dict:
        kinds = {}
        specs = [(m.group(1), m.group(2), (m.group(3) or '').strip()) for m in cls._GO_VALUE_RE.finditer(code)]
        # Grouped blocks: each `name [type] [= init]` line inside `var (` / `const (`.
        for grp in cls._GO_PKG_GROUP_RE.findall(code):
            for line in grp.splitlines():
                mm = re.match(r'\s*([A-Za-z_]\w*)(?:\s+([A-Za-z_][\w.\[\]*]*))?\s*(?:=\s*([^\n]+?))?\s*(?://.*)?$', line)
                if mm and mm.group(1) and not line.strip().startswith('//') and (mm.group(2) or mm.group(3)):
                    specs.append((mm.group(1), mm.group(2), (mm.group(3) or '').strip()))
        for name, typ, init in specs:
            if typ:
                kinds[name] = typ
            elif re.match(r'^-?\d+$', init):
                kinds[name] = 'int'
            elif re.match(r'^-?\d+\.\d+', init):
                kinds[name] = 'float64'
            elif init.startswith('"') or init.startswith('`'):
                kinds[name] = 'string'
            elif init in ('true', 'false'):
                kinds[name] = 'bool'
            elif re.match(r'^\[\]?\w+\{', init):
                kinds[name] = init.split('{', 1)[0]
        return kinds

    def rename_across(self, code_a: str, code_b: str, names_a=None, names_b=None):
        """Prefer a rename between package-level values of the same kind
        (explicit type or literal): after the direction rule, Go's real
        edges fail mostly on one-off type mismatches (`cannot use Cf2
        (untyped float constant) as string value`). 10% untyped."""
        ka, kb = self._go_value_kinds(code_a), self._go_value_kinds(code_b)
        if ka and kb and random.random() < self._TYPED_RENAME_SHARE:
            pairs = [(a, b) for a in ka for b in kb if a != b and ka[a] == kb[b]]
            random.shuffle(pairs)
            for a, b in pairs[:6]:
                renamed = self._dataflow_replace(code_b, b, a)
                if renamed != code_b:
                    return code_a, self._tag_renamed_lines(code_b, renamed)
        return super().rename_across(code_a, code_b, names_a, names_b)

    _GATE_ON_VISIBLE = True
    _UNGATED_SHARE = 0.1

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """A rename needs a package-level value on one side (199 of 300
        dev pairs had none and produced no edge); 10% ungated."""
        if not self._GATE_ON_VISIBLE:
            return super().is_viable_pair(parent_a, parent_b)
        if (self._visible_dataflow_names(parent_a.content or "")
                or self._visible_dataflow_names(parent_b.content or "")):
            return True
        return random.random() < self._UNGATED_SHARE

    def _visible_dataflow_names(self, code: str):
        """Package-level `var`/`const` names, grouped blocks included."""
        out = set(self._GO_PKG_VAR_RE.findall(code))
        for grp in self._GO_PKG_GROUP_RE.findall(code):
            for line in grp.splitlines():
                mm = re.match(r'\s*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*(?:[=\s]|$)', line)
                if mm and not line.strip().startswith('//'):
                    out.update(x.strip() for x in mm.group(1).split(','))
        return out - {'_'}

    def _dedupe_toplevel(self, a_body: str, b_body: str, tag: str):
        """Rename B's package-scope names that collide with A's.

        Go rejects a redeclaration outright ("main redeclared in this
        block"), and with two seeds each carrying `func main` that is the
        common case rather than an edge one — left alone it would reject
        nearly every fused pair in the parser.
        """
        # Chained fusion feeds the donor in again: a declaration the host
        # already holds verbatim is dropped, and a colliding name gets a
        # suffix that is new in the host (`name_tag` from the first round
        # is a host name by then — "X redeclared in this block", 21% of
        # combined failures).
        b_body = self._drop_verbatim_go_decls(a_body, b_body)
        collisions = go_toplevel_names(a_body) & go_toplevel_names(b_body)
        for name in sorted(collisions):
            b_body = rename_all_word_occurrences(b_body, name, _unique_suffixed(a_body, name, tag))
        return b_body, collisions

    _GO_TAG_RE = re.compile(r'\s*//\s*\w+ fusion\s*$', re.M)

    def _drop_verbatim_go_decls(self, a_body: str, b_body: str) -> str:
        """Drop B's package-level declarations that A contains verbatim
        (fusion tags stripped): the chained donor's second copy."""
        host = self._GO_TAG_RE.sub('', a_body)
        out, depth, cur = [], 0, []
        for line in b_body.splitlines(keepends=True):
            cur.append(line)
            code_part = re.sub(r'"(?:[^"\\]|\\.)*"|`[^`]*`', '""', line.split('//')[0])
            depth += code_part.count('{') - code_part.count('}')
            stripped = line.strip()
            item_end = (depth == 0 and stripped and not line[:1].isspace()
                        and not stripped.endswith(('{', ',', '(', '=')))
            if depth == 0 and (stripped.endswith(('}', ')')) or item_end):
                text = self._GO_TAG_RE.sub('', ''.join(cur)).strip()
                if not (len(text) >= 12 and re.match(r'(?:func|type|var|const)\b', text) and text in host):
                    out.append(''.join(cur))
                cur = []
        out.append(''.join(cur))
        return ''.join(out)

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        code_a, code_b = parent_a.content, parent_b.content
        if self.mutation and self.mut:
            code_a = self.mut.mutate(code_a)
            code_b = self.mut.mutate(code_b)

        pkg_a, imports_a, body_a = split_go_file(code_a)
        pkg_b, imports_b, body_b = split_go_file(code_b)

        before = (body_a, body_b)
        body_a, body_b = self.interleave_code_blocks(
            body_a, body_b,
            (parent_a.metadata or {}).get("dataflows"),
            (parent_b.metadata or {}).get("dataflows"))
        df_mode = 'df_none_ab' if (body_a, body_b) == before else 'df_ab'

        # After the dataflow rename, never before. A package-scope `var` is
        # in both sets — the names this dedupes and the names the rename
        # draws from — so running the rename second puts a colliding name
        # back, and Go rejects the redeclaration outright. Worse, the
        # rename only rewrites a weighted-random subset of occurrences, so
        # the uses left behind then refer to a name nothing declares.
        tag = f"b{parent_b.id[:6]}"
        body_b, collisions = self._dedupe_toplevel(body_a, body_b, tag)

        # `package main` when either side is: only a main package can be
        # linked, so preferring it keeps the child reachable by more of the
        # toolchain than a library package would be.
        package = "main" if "main" in (pkg_a, pkg_b) else (pkg_a or pkg_b or "main")
        content = assemble_go_file(package, imports_a + imports_b, body_a, body_b)

        return Seed(content=content, metadata={
            "parents": [parent_a.id, parent_b.id],
            "type": "go",
            "extension": ".go",
            "is_main": package == "main",
            "renamed": sorted(collisions),
            "mode": df_mode,
            "description": f"Fused {parent_a.id} + {parent_b.id}",
        })


class GoStateFusionStrategy(StateFusion, GoFusionStrategy):
    """
    State fusion for Go (core/fusion/state_analysis.py): interleaves the two
    seeds' segments at a profiled most-complex state rather than joining
    them end to end.

    The preamble handling is what differs from the other brace languages:
    the package clause and imports must be hoisted out before the splice,
    or the interleave drops an `import` block into the middle of a
    function body.
    """
    _GATE_ON_VISIBLE = False


    def _state_prepare(self, host: Seed, donor: Seed):
        pkg_h, imports_h, body_h = split_go_file(host.content)
        pkg_d, imports_d, body_d = split_go_file(donor.content)
        body_d, _ = self._dedupe_toplevel(body_h, body_d, f"d{donor.id[:6]}")
        package = "main" if "main" in (pkg_h, pkg_d) else (pkg_h or pkg_d or "main")
        return body_h, body_d, (package, imports_h + imports_d)

    def _state_graft_donor(self, donor_body: str, donor_point) -> str:
        from core.fusion.state_analysis import truncate_to_balanced
        lines = donor_body.splitlines()
        start = (donor_point.line_idx + 1) if donor_point else 0
        return "\n".join(lines[:truncate_to_balanced(donor_body, start, "go")])

    def _state_assemble(self, context, fused_body, host, donor, direction, host_point):
        package, imports = context
        return assemble_go_file(package, imports, fused_body)

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        return {"type": "go", "extension": ".go"}


class GoDeclarationFusionStrategy(GoFusionStrategy):
    """
    Declaration fusion for Go: injects a donor-declared type into the host
    and points one of the host's declarations at it.

    Go's type identity is structural for interfaces and nominal for named
    types, and the compiler's type checker, escape analysis and shape
    stenciling for generics all key off that — so a donated type reaching
    an unrelated function's signature is a cheap way into paths that a
    single seed rarely reaches.
    """
    _GATE_ON_VISIBLE = False


    # `type X struct {...}` / `type X interface {...}` / `type X = Y`,
    # captured whole so the injection carries the body with it.
    _GO_TYPE_DECL_RE = re.compile(
        r'^type\s+(\w+)(?:\[[^\]]*\])?\s+(struct|interface)\s*\{.*?^\}',
        re.M | re.S)
    _GO_TYPE_ALIAS_RE = re.compile(r'^type\s+(\w+)\s*=?\s*([\w\[\]*.]+)\s*$', re.M)

    def is_viable_pair(self, seed_a: Seed, seed_b: Seed) -> bool:
        """Only pairs where the donor actually declares a type.

        Without this the strategy silently degrades to plain concatenation
        and the run reports declaration fusions that never injected
        anything.
        """
        donor = seed_b.content or ""
        return bool(self._GO_TYPE_DECL_RE.search(donor)
                    or self._GO_TYPE_ALIAS_RE.search(donor))

    def _donor_type(self, donor_body: str):
        """A type name the donor declares. Only the name is needed: the
        declaration stays where it is, in the donor's half of the file."""
        decls = list(self._GO_TYPE_DECL_RE.finditer(donor_body))
        if decls:
            return random.choice(decls).group(1), None
        aliases = list(self._GO_TYPE_ALIAS_RE.finditer(donor_body))
        if aliases:
            return random.choice(aliases).group(1), None
        return None, None

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        pkg_a, imports_a, body_a = split_go_file(parent_a.content)
        pkg_b, imports_b, body_b = split_go_file(parent_b.content)

        tag = f"d{parent_b.id[:6]}"
        body_b, _ = self._dedupe_toplevel(body_a, body_b, tag)
        name, decl = self._donor_type(body_b)

        host = body_a
        if name:
            # Embed the donor's type into one of the host's own structs, by
            # *name* — the declaration is not copied across.
            #
            # Copying it was the first attempt and it cannot work: both
            # bodies end up in the same package, so the host would then hold
            # a second declaration of a type the donor body still declares,
            # and Go rejects that outright ("other declaration of T", plus
            # "method T.M already declared" for every method on it). Since
            # they share a package, a bare reference already resolves.
            #
            # Embedding rather than replacing keeps the host type's own
            # fields, so the result is a wider type rather than a
            # differently-shaped one — more likely to still satisfy whatever
            # used it, which is what puts the donated type in front of the
            # type checker instead of stopping at a field-count error.
            host_types = list(self._GO_TYPE_DECL_RE.finditer(host))
            if host_types:
                target = random.choice(host_types)
                inner = target.group(0)
                brace = inner.find("{")
                if brace != -1:
                    # The newline is load-bearing: `//` comments out the
                    # rest of its line, so without it the tag swallows
                    # whatever followed the opening brace.
                    widened = (inner[:brace + 1]
                               + f"\n\t{name}  {self._tag('declaration')}\n"
                               + inner[brace + 1:].lstrip("\n"))
                    host = host[:target.start()] + widened + host[target.end():]

        package = "main" if "main" in (pkg_a, pkg_b) else (pkg_a or pkg_b or "main")
        content = assemble_go_file(package, imports_a + imports_b, host, body_b)
        return Seed(content=content, metadata={
            "parents": [parent_a.id, parent_b.id],
            "type": "go",
            "extension": ".go",
            "donated_type": name,
            "description": f"Declaration-fused {parent_a.id} <- {parent_b.id}",
        })
