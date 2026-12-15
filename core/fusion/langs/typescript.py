"""TypeScript fusion strategies."""

import random
import re
from typing import List

from core.fusion.mutation import BaseMutator
from core.fusion.base import (
    FusionStrategy, Seed, pick_occurrence_count, rename_all_word_occurrences,
    DeclarationFusion, StateFusion,
)


# ==========================================
# TypeScript Specific Fusion Strategy
# ==========================================

class TypeScriptFusionStrategy(FusionStrategy):
    """TypeScript (projects/typescript): the Go-native `tsc`, which
    *checks* rather than executes, so what a fused program exercises is
    the checker, the transformers and the declaration emitter.

    That changes what a dataflow rename should aim at. TypeScript has two
    namespaces — values and types — and the same identifier can live in
    both (a `class` or `enum` declares one of each). A rename that puts a
    type name where a value is expected is "only refers to a type, but is
    being used as a value here": a diagnostic produced by the resolver
    before any type is compared, which is the shallowest failure there is.
    Pairing by namespace (85% of draws) keeps the child in the checker's
    interesting paths — assignability, inference, overload resolution —
    which is where a checker's bugs are.
    """

    LANGUAGE = "typescript"

    _DATAFLOW_KEYWORDS = frozenset({
        "let", "const", "var", "function", "class", "interface", "type",
        "enum", "namespace", "module", "import", "export", "default",
        "return", "if", "else", "for", "while", "do", "switch", "case",
        "break", "continue", "new", "this", "super", "typeof", "instanceof",
        "in", "of", "void", "delete", "throw", "try", "catch", "finally",
        "yield", "await", "async", "as", "is", "keyof", "readonly", "infer",
        "declare", "abstract", "implements", "extends", "static", "public",
        "private", "protected", "get", "set", "constructor", "satisfies",
        "any", "unknown", "never", "number", "string", "boolean", "symbol",
        "object", "bigint", "undefined", "null", "true", "false", "asserts",
        "out", "override", "accessor", "using", "global", "require",
        "Array", "Promise", "Object", "Function", "String", "Number",
        "Boolean", "Symbol", "Math", "JSON", "Map", "Set", "WeakMap",
        "console", "window", "document", "Error", "Date", "RegExp",
        "Partial", "Readonly", "Record", "Pick", "Omit", "Exclude",
        "Extract", "Required", "ReturnType", "Parameters", "Awaited",
    })

    # Value declarations and type declarations. `class` and `enum` appear
    # in both lists on purpose: each declares a value *and* a type, so a
    # class name is a legal rename target in either position.
    _TS_VALUE_DECL_RE = re.compile(
        r'^[ \t]*(?:export\s+)?(?:declare\s+)?(?:abstract\s+)?'
        r'(?:let|const|var|function\s*\*?|class|enum)\s+([A-Za-z_$][\w$]*)', re.M)
    _TS_TYPE_DECL_RE = re.compile(
        r'^[ \t]*(?:export\s+)?(?:declare\s+)?(?:abstract\s+)?'
        r'(?:interface|type|class|enum)\s+([A-Za-z_$][\w$]*)', re.M)
    # File scope: column zero (the corpus indents everything nested).
    _TS_TOP_VALUE_RE = re.compile(
        r'^(?:export\s+)?(?:declare\s+)?(?:abstract\s+)?'
        r'(?:let|const|var|function\s*\*?|class|enum)\s+([A-Za-z_$][\w$]*)', re.M)
    _TS_TOP_TYPE_RE = re.compile(
        r'^(?:export\s+)?(?:declare\s+)?(?:abstract\s+)?'
        r'(?:interface|type|class|enum)\s+([A-Za-z_$][\w$]*)', re.M)
    _TS_ANY_NAME_RE = re.compile(r'(?<![\w$.])([A-Za-z_$][\w$]*)')
    # Names of A that can stand on the left of a `(`: a function, a class
    # (through `new`), an arrow or function expression bound to a name.
    # A value use that happens to be a *call* needs one of these; pairing
    # it with an ordinary value is "This expression is not callable",
    # which was 8% of the real-edge failures.
    _TS_CALLABLE_DECL_RE = re.compile(
        r'^[ \t]*(?:export\s+)?(?:declare\s+)?(?:abstract\s+)?'
        r'(?:function\s*\*?\s+([A-Za-z_$][\w$]*)'
        r'|class\s+([A-Za-z_$][\w$]*)'
        r'|(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=\n]+)?=\s*'
        r'(?:async\s+)?(?:function\b|\([^()]*\)\s*(?::[^=>\n]+)?=>|[A-Za-z_$][\w$]*\s*=>))', re.M)
    # A directive line the harness reads (`// @target: es2015`) — it is
    # configuration, not program text, and must stay at the top.
    _TS_DIRECTIVE_RE = re.compile(r'^\s*//\s*@[A-Za-z]+\s*:[^\n]*$')

    _KIND_AWARE_SHARE = 0.85
    _UNGATED_SHARE = 0.1

    def __init__(self, project_root="projects/typescript", lightweight: bool = False):
        self.project_root = project_root
        self.mutation = True
        self.mut = BaseMutator()
        self.lightweight = lightweight

    # ── preamble ─────────────────────────────────────────────────────

    def _split_preamble(self, code):
        """(body, directive_lines). The `// @option:` lines drive
        projects/typescript/driver.py's command line; they only mean
        anything at the top of the file.

        The byte-order mark goes too. It is legal only as the very first
        character of a file, so concatenating two seeds that both carry
        one puts an illegal character in the middle of the child
        ("Invalid character", TS1127) — and it hid the directive line
        behind it from this scan.
        """
        pre, body = [], []
        for line in code.replace("\ufeff", "").splitlines():
            (pre if self._TS_DIRECTIVE_RE.match(line) else body).append(line)
        return "\n".join(body), pre

    @staticmethod
    def _merge_preambles(pre_a, pre_b):
        """Both seeds' directives, first spelling of each option winning:
        a second `// @target:` would silently replace the level the other
        seed was written for."""
        out, seen = [], set()
        for line in list(pre_a) + list(pre_b):
            key = line.split("@", 1)[1].split(":", 1)[0].strip().lower()
            if key not in seen:
                seen.add(key)
                out.append(line)
        return out

    # ── dataflow hooks ───────────────────────────────────────────────

    def _dataflow_names(self, code: str) -> List[str]:
        code = self._strip_comments(code)
        names = self._TS_VALUE_DECL_RE.findall(code) + self._TS_TYPE_DECL_RE.findall(code)
        return [n for n in dict.fromkeys(names) if n not in self._DATAFLOW_KEYWORDS]

    def _visible_dataflow_names(self, code: str):
        code = self._strip_comments(code)
        vis = set(self._TS_TOP_VALUE_RE.findall(code)) | set(self._TS_TOP_TYPE_RE.findall(code))
        return {n for n in vis if n not in self._DATAFLOW_KEYWORDS}

    def _callable_names(self, code):
        return {n for m in self._TS_CALLABLE_DECL_RE.finditer(self._strip_comments(code))
                for n in m.groups() if n and n not in self._DATAFLOW_KEYWORDS}

    def _type_names(self, code):
        return {n for n in self._TS_TYPE_DECL_RE.findall(self._strip_comments(code))
                if n not in self._DATAFLOW_KEYWORDS}

    def _value_names(self, code):
        return {n for n in self._TS_VALUE_DECL_RE.findall(self._strip_comments(code))
                if n not in self._DATAFLOW_KEYWORDS}

    # Positions where an identifier denotes a *type*: after `:` (an
    # annotation), after `extends`/`implements`, inside `<...>` type
    # arguments, after `as`/`satisfies`, after `keyof`/`typeof`-in-type.
    _TS_TYPE_POS_RE = re.compile(
        r'(?::\s*|extends\s+|implements\s+|as\s+|satisfies\s+|keyof\s+|'
        r'<\s*|,\s*(?=[^()]*>)|\|\s*|&\s*)$')

    def _use_kind(self, name, code):
        """"type", "value" or "both" for `name` as B uses it."""
        declared_t = name in self._type_names(code)
        declared_v = name in self._value_names(code)
        if declared_t and declared_v:
            return "both"
        if declared_t:
            return "type"
        if declared_v:
            return "value"
        # Not declared here: decide from the first use site.
        for m in re.finditer(r'(?<![\w$.])' + re.escape(name) + r'(?![\w$])', code):
            ls = code.rfind("\n", 0, m.start()) + 1
            if self._TS_TYPE_POS_RE.search(code[ls:m.start()]):
                return "type"
        return "value"

    def _dataflow_replace(self, code: str, old: str, new: str) -> str:
        """Rename use sites: never after `.` (a property), never a string
        key, never the name in its own declaration, and never inside a
        `// @option:` directive."""
        pat = re.compile(r'(?<![\w$.])' + re.escape(old) + r'(?![\w$])')
        decl = re.compile(
            r'(?:let|const|var|function\s*\*?|class|interface|type|enum|namespace)\s+$')
        matches = []
        for m in pat.finditer(code):
            ls = code.rfind("\n", 0, m.start()) + 1
            head = code[ls:m.start()]
            if head.lstrip().startswith("//") or decl.search(head):
                continue
            matches.append(m)
        if not matches:
            return code
        n = min(pick_occurrence_count(), len(matches))
        for m in sorted(random.sample(matches, n), key=lambda x: x.start(), reverse=True):
            code = code[:m.start()] + new + code[m.end():]
        return code

    _TS_TYPE_PARAMS_RE = re.compile(
        r'^[ \t]*(?:export\s+)?(?:declare\s+)?(?:abstract\s+)?'
        r'(?:interface|type|class|enum)\s+(?P<name>[A-Za-z_$][\w$]*)\s*'
        r'<(?P<tp>[^<>]*(?:<[^<>]*>[^<>]*)*)>', re.M)

    @staticmethod
    def _tp_count(text):
        depth, n = 0, 1
        for ch in text:
            if ch in "([{<":
                depth += 1
            elif ch in ")]}>":
                depth -= 1
            elif ch == "," and depth == 0:
                n += 1
        return n if text.strip() else 0

    def _arity_matched(self, pool, code_a, code_b, var_b):
        """Names of `pool` whose type-parameter count matches how B uses
        `var_b`. "Type 'X' is not generic" and "requires N type
        arguments" are arity complaints — a fact about the substitution
        rather than about the two programs."""
        m = re.search(r'(?<![\w$.])' + re.escape(var_b) + r'\s*<([^<>]*(?:<[^<>]*>[^<>]*)*)>', code_b)
        want = self._tp_count(m.group(1)) if m else 0
        counts = {mm.group("name"): self._tp_count(mm.group("tp"))
                  for mm in self._TS_TYPE_PARAMS_RE.finditer(self._strip_comments(code_a))}
        exact = [n for n in pool if counts.get(n, 0) == want]
        if exact:
            return exact
        # No exact match: at least keep the generic/non-generic split, or
        # the child fails on "Type 'X' is not generic" — an arity
        # complaint about the substitution rather than about the two
        # programs.
        return [n for n in pool if (counts.get(n, 0) > 0) == (want > 0)]

    def _has_use_site(self, code, name):
        """True when `name` appears somewhere other than its own
        declaration. Half of this corpus declares a type or a value only
        to check the declaration itself, and renaming a name that is
        never used again is an alpha-rename, not an edge."""
        return self._dataflow_replace(code, name, name + "_ffl_probe") != code

    def rename_across(self, code_a: str, code_b: str, names_a=None, names_b=None):
        names_a = [n for n in (names_a or self._dataflow_names(code_a))
                   if n not in self._DATAFLOW_KEYWORDS]
        names_b = [n for n in (names_b or self._dataflow_names(code_b))
                   if n not in self._DATAFLOW_KEYWORDS]
        if names_b and random.random() < self._KIND_AWARE_SHARE:
            visible = self._visible_dataflow_names(code_a)
            types, values = self._type_names(code_a), self._value_names(code_a)
            callables = self._callable_names(code_a)
            # File-scope names first: B's half is concatenated after A's,
            # so only A's file-scope declarations are in scope there. When
            # A has none (everything is inside a `namespace` or a
            # function), the rename is out of scope wherever it lands —
            # kept, because "Cannot find name" is the checker's recovery
            # path, but only after the in-scope pools are exhausted.
            a_types = (types & visible) or types
            a_values = (values & visible) or values
            # B's pool is wider than A's on purpose. A must really
            # *declare* what B is renamed to, but B's side only has to be
            # a use — and a third of this corpus declares nothing my scan
            # recognises while using plenty (a test case that exercises a
            # type by annotating an existing binding). Every identifier B
            # uses that is not a keyword or a global is a rename target,
            # so B's use of it becomes a use of A's declaration.
            declared = [n for n in names_b if self._has_use_site(code_b, n)]
            bare = [n for n in dict.fromkeys(
                        self._TS_ANY_NAME_RE.findall(self._strip_comments(code_b)))
                    if n not in self._DATAFLOW_KEYWORDS and n not in set(names_b)
                    and self._has_use_site(code_b, n)]
            usable_b = (random.sample(declared, min(len(declared), 5))
                        + random.sample(bare, min(len(bare), 5))) or names_b
            for var_b in usable_b[:8]:
                kind = self._use_kind(var_b, code_b)
                # A class or enum declares a value *and* a type, so it is
                # the only substitution for a name used as both. Crossing
                # the namespaces is never worth it: "only refers to a
                # type, but is being used as a value here" is raised by
                # the resolver before a single type is compared, and
                # letting an empty pool fall through to the other
                # namespace made it 25% of the real-edge failures. When
                # this B name has no partner, the next one is tried.
                pool = (a_types & a_values) if kind == "both" else \
                       a_types if kind == "type" else a_values
                pool = [n for n in sorted(pool) if n != var_b]
                if kind == "value" and re.search(
                        r'(?<![\w$.])' + re.escape(var_b) + r'\s*[(<]', code_b):
                    # B calls it (or instantiates it with type arguments),
                    # so only something of A's that can be called will do.
                    pool = [n for n in pool if n in callables] or pool
                if kind != "value":
                    pool = self._arity_matched(pool, code_a, code_b, var_b) or pool
                if not pool:
                    continue
                renamed = self._dataflow_replace(code_b, var_b, random.choice(pool))
                if renamed != code_b:
                    return code_a, self._tag_renamed_lines(code_b, renamed)
            if random.random() >= self._UNGATED_SHARE:
                return code_a, code_b
        return super().rename_across(code_a, code_b, names_a, names_b)

    # ── fuse ─────────────────────────────────────────────────────────

    def _dedupe_toplevel(self, a_body, b_body, tag):
        """Rename B's file-scope declarations that collide with A's.

        A redeclared `let`/`const`/`class`/`interface`-with-conflicting-
        members is an error raised while binding, before a single type is
        checked — and two test cases both declaring `x` or `Foo` is
        ordinary in this corpus.
        """
        collisions = self._visible_dataflow_names(a_body) & self._visible_dataflow_names(b_body)
        for name in sorted(collisions):
            b_body = rename_all_word_occurrences(b_body, name, f"{name}_{tag}")
        return b_body, collisions

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        sa, sb = parent_a.content, parent_b.content
        a_body, a_pre = self._split_preamble(sa)
        b_body, b_pre = self._split_preamble(sb)
        if self.mutation:
            a_body, b_body = self.mut.mutate(a_body), self.mut.mutate(b_body)

        # Dedupe first, rename second: the rename's whole job is to make a
        # name of A appear in B, so deduping afterwards would undo it.
        b_body, collisions = self._dedupe_toplevel(a_body, b_body, f"b{parent_b.id[:6]}")
        # A donates names, so A's half goes first. When A declares nothing
        # at file scope and B does, the two swap: the donor's declarations
        # have to precede the uses that were renamed to them.
        swapped = False
        if not self._visible_dataflow_names(a_body) and self._visible_dataflow_names(b_body) \
                and random.random() < self._VISIBLE_RENAME_SHARE:
            swapped = True
            a_body, b_body = b_body, a_body
            a_pre, b_pre = b_pre, a_pre
        before_b = b_body
        a_body, b_body = self.rename_across(a_body, b_body)
        renamed_any = b_body != before_b

        pre = self._merge_preambles(a_pre, b_pre)
        content = ("\n".join(pre) + "\n" if pre else "") + \
                  a_body.rstrip("\n") + "\n\n" + b_body.rstrip("\n") + "\n"
        return Seed(content=content, metadata={
            "parents": [parent_a.id, parent_b.id],
            "type": "typescript",
            "extension": ".ts",
            "renamed": sorted(collisions),
            "mode": ("df_ba" if swapped else "df_ab") if renamed_any else "df_none_ab",
            "description": f"Fused {parent_a.id} + {parent_b.id}",
        })


class TypeScriptStateFusionStrategy(StateFusion, TypeScriptFusionStrategy):
    """State fusion for TypeScript (core/fusion/state_analysis.py): the
    four-segment interleave. For a checker "state" is the set of bindings
    and their inferred types at a point, so a segment of B placed inside
    A's declarations is checked against types its author never wrote it
    for — control-flow narrowing, inference from a differently-typed
    initialiser, overload resolution against another signature set."""

    def _state_prepare(self, host: Seed, donor: Seed):
        host_body, host_pre = self._split_preamble(host.content)
        donor_body, donor_pre = self._split_preamble(donor.content)
        if self.mutation:
            host_body, donor_body = self.mut.mutate(host_body), self.mut.mutate(donor_body)
        donor_body, _ = self._dedupe_toplevel(host_body, donor_body, f"d{donor.id[:6]}")
        return host_body, donor_body, self._merge_preambles(host_pre, donor_pre)

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        return {"type": "typescript", "extension": ".ts"}


class TypeScriptDeclarationFusionStrategy(DeclarationFusion, TypeScriptFusionStrategy):
    """Declaration fusion for TypeScript: a type the donor declares is
    wired into one of the host's declarations — a base class, an
    implemented interface, an extended interface, an intersection member
    of a type alias, or the annotation of a variable.

    This is the technique's best fit in the whole campaign. Everything it
    injects is resolved at *check* time and nothing else: TypeScript
    erases types, so a declaration-fused child emits the same JavaScript
    the host would have emitted, and the entire difference is work the
    checker did — inheritance-chain resolution, structural conformance,
    variance, intersection reduction. That is the paper's
    declare/compile-time-only trigger with no runtime component at all.
    """

    # Donor declarations, with the span of the whole declaration so it can
    # be copied into the child.
    _TS_DECL_HEAD_RE = re.compile(
        r'^(?P<exp>export\s+)?(?P<dec>declare\s+)?(?P<abs>abstract\s+)?'
        r'(?P<kind>interface|type|class|enum)\s+(?P<name>[A-Za-z_$][\w$]*)'
        r'(?P<tp><[^<>]*(?:<[^<>]*>[^<>]*)*>)?')
    _TS_CLASS_HEAD_RE = re.compile(
        r'^(?P<pre>(?:export\s+)?(?:declare\s+)?(?:abstract\s+)?class\s+'
        r'(?P<name>[A-Za-z_$][\w$]*)(?P<tp><[^<>]*(?:<[^<>]*>[^<>]*)*>)?)'
        r'(?P<ext>\s+extends\s+[^{]+?)?(?P<impl>\s+implements\s+[^{]+?)?\s*\{')
    _TS_IFACE_HEAD_RE = re.compile(
        r'^(?P<pre>(?:export\s+)?(?:declare\s+)?interface\s+'
        r'(?P<name>[A-Za-z_$][\w$]*)(?P<tp><[^<>]*(?:<[^<>]*>[^<>]*)*>)?)'
        r'(?P<ext>\s+extends\s+[^{]+?)?\s*\{')
    _TS_ALIAS_HEAD_RE = re.compile(
        r'^(?P<pre>(?:export\s+)?(?:declare\s+)?type\s+'
        r'(?P<name>[A-Za-z_$][\w$]*)(?P<tp><[^<>]*(?:<[^<>]*>[^<>]*)*>)?\s*=\s*)'
        r'(?P<rhs>[^;\n]+);?\s*$')
    _TS_ANNOT_RE = re.compile(
        r'^(?:export\s+)?(?:declare\s+)?(?:let|const|var)\s+[A-Za-z_$][\w$]*\s*:\s*'
        r'(?P<ty>[^=;\n]+?)\s*(?==|;|$)')
    # A parameter or return annotation on a function or method signature.
    # Far more common than a variable annotation in this corpus, and the
    # checker path is a different one: a parameter type drives assignability
    # at every call site, a return type drives inference in the caller.
    _TS_PARAM_ANNOT_RE = re.compile(
        r'^[ \t]*(?:export\s+)?(?:declare\s+)?(?:public\s+|private\s+|protected\s+|static\s+|abstract\s+|readonly\s+)*'
        r'(?:function\s*\*?\s+)?[A-Za-z_$][\w$]*\s*(?:<[^<>()]*>)?\s*'
        r'\([^()]*?[A-Za-z_$][\w$]*\s*\??\s*:\s*(?P<ty>[A-Za-z_$][\w$.]*(?:<[^<>()]*>)?)')
    _TS_RETURN_ANNOT_RE = re.compile(
        r'^[ \t]*(?:export\s+)?(?:declare\s+)?(?:public\s+|private\s+|protected\s+|static\s+|abstract\s+)*'
        r'(?:function\s*\*?\s+)?[A-Za-z_$][\w$]*\s*(?:<[^<>()]*>)?\s*'
        r'\([^()]*\)\s*:\s*(?P<ty>[A-Za-z_$][\w$.]*(?:<[^<>()]*>)?)')

    @classmethod
    def _donor_decls(cls, code):
        """[(kind, name, generic, start, end)] for every column-zero
        `interface`/`type`/`class`/`enum`, `end` exclusive.

        A generic donor is kept separately: `class H extends D` needs a
        type argument when D takes one, and supplying `any` is what makes
        the injection check rather than fail on arity."""
        lines = code.splitlines()
        out = []
        for i, line in enumerate(lines):
            m = cls._TS_DECL_HEAD_RE.match(line)
            if not m:
                continue
            kind, name = m.group("kind"), m.group("name")
            tp = m.group("tp")
            if kind == "type":
                # A type alias ends at its `;` or at the first column-zero
                # line that starts a new statement.
                j = i
                while j < len(lines) and not lines[j].rstrip().endswith(";"):
                    if j > i and lines[j][:1].strip() and not lines[j].startswith(("|", "&", " ", "\t")):
                        break
                    j += 1
                out.append((kind, name, tp, i, min(j + 1, len(lines))))
                continue
            # Brace-delimited: to the column-zero `}`.
            for j in range(i + 1, len(lines)):
                if lines[j].rstrip() == "}":
                    out.append((kind, name, tp, i, j + 1))
                    break
        return out

    def _host_sites(self, code):
        """[(kind, line_index)] — where a donor type can be wired in."""
        sites = []
        for i, line in enumerate(code.splitlines()):
            if self._TS_CLASS_HEAD_RE.match(line):
                sites.append(("class", i))
            elif self._TS_IFACE_HEAD_RE.match(line):
                sites.append(("interface", i))
            elif self._TS_ALIAS_HEAD_RE.match(line):
                sites.append(("alias", i))
            elif self._TS_ANNOT_RE.match(line):
                sites.append(("annotation", i))
            elif self._TS_RETURN_ANNOT_RE.match(line):
                sites.append(("return_annotation", i))
            elif self._TS_PARAM_ANNOT_RE.match(line):
                sites.append(("param_annotation", i))
        return sites

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        host, _ = self._split_preamble(parent_a.content)
        if not self._host_sites(host):
            return False
        donor, _ = self._split_preamble(parent_b.content)
        return bool(self._donor_decls(donor))

    @staticmethod
    def _ref(name, generic):
        """A reference to the donor type: `D` or `D<any, any>`. A generic
        used bare is "requires N type arguments", which is an arity
        complaint rather than the conformance check this is aiming at."""
        if not generic:
            return name
        n = generic.count(",") + 1
        return f"{name}<{', '.join(['any'] * n)}>"

    def _wire(self, line, site_kind, donor_kind, ref):
        """(new_line, applied) or (None, None)."""
        tag = self._tag("declaration")
        if site_kind == "class":
            m = self._TS_CLASS_HEAD_RE.match(line)
            if donor_kind == "class" and not m.group("ext"):
                # Only where the host has no base of its own: TypeScript
                # is single-inheritance, and replacing an existing base
                # would delete the host's own hierarchy rather than
                # deepening it.
                new = m.group("pre") + f" extends {ref}" + (m.group("impl") or "") + " {"
                return new + line[m.end():] + f"  {tag}", "extends_class"
            if donor_kind in ("interface", "type", "class"):
                impl = m.group("impl")
                new = m.group("pre") + (m.group("ext") or "") + \
                    ((impl + ", " + ref) if impl else f" implements {ref}") + " {"
                return new + line[m.end():] + f"  {tag}", "implements"
            return None, None
        if site_kind == "interface":
            if donor_kind not in ("interface", "class", "type"):
                return None, None
            m = self._TS_IFACE_HEAD_RE.match(line)
            ext = m.group("ext")
            new = m.group("pre") + ((ext + ", " + ref) if ext else f" extends {ref}") + " {"
            return new + line[m.end():] + f"  {tag}", "interface_extends"
        if site_kind == "alias":
            m = self._TS_ALIAS_HEAD_RE.match(line)
            op = random.choices(("&", "|"), weights=(7, 3))[0]
            return f"{m.group('pre')}{m.group('rhs')} {op} {ref};  {tag}", \
                ("alias_intersection" if op == "&" else "alias_union")
        if site_kind in ("annotation", "param_annotation", "return_annotation"):
            rx = {"annotation": self._TS_ANNOT_RE,
                  "param_annotation": self._TS_PARAM_ANNOT_RE,
                  "return_annotation": self._TS_RETURN_ANNOT_RE}[site_kind]
            m = rx.match(line)
            if m is None:
                return None, None
            # `A & B` binds tighter than `=>`, but a union or an
            # intersection inside a parameter list still needs no
            # parentheses here because the annotation captured is a
            # single type reference, never a function type.
            new = line[:m.start("ty")] + f"{m.group('ty')} & {ref}" + line[m.end("ty"):]
            return new + f"  {tag}", f"{site_kind}_intersection"
        return None, None

    def _build_declaration_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
        host_body, host_pre = self._split_preamble(host.content)
        donor_body, donor_pre = self._split_preamble(donor.content)
        if self.mutation:
            host_body, donor_body = self.mut.mutate(host_body), self.mut.mutate(donor_body)
        donor_body, collisions = self._dedupe_toplevel(host_body, donor_body, f"d{donor.id[:6]}")

        applied = None
        lines = host_body.splitlines()
        sites = self._host_sites(host_body)
        decls = self._donor_decls(donor_body)
        if sites and decls:
            random.shuffle(sites)
            for site_kind, hi in sites[:4]:
                kind, name, tp, ds, de = random.choice(decls)
                new_line, applied = self._wire(lines[hi], site_kind, kind,
                                               self._ref(name, tp))
                if new_line is None:
                    continue
                lines[hi] = new_line
                # The whole donor half goes in front of the host's, not
                # just the chosen declaration. A declaration's body names
                # other things the donor file declares — a member typed by
                # a sibling interface, a base class two lines up — and
                # copying it alone left those unresolved: "Cannot find
                # name" was 55% of this strategy's failures. Both parents
                # are present in the child either way, which is what the
                # other executing-language adapters do (V8's assembles
                # donor body then host body for the same reason).
                donor_lines = donor_body.splitlines()
                if ds < len(donor_lines):
                    donor_lines[ds] = f"{donor_lines[ds]}  {self._tag('declaration')}"
                lines[0:0] = donor_lines + [""]
                break
            else:
                applied = None

        content = ("\n".join(self._merge_preambles(host_pre, donor_pre)) + "\n"
                   if (host_pre or donor_pre) else "") + "\n".join(lines).rstrip("\n") + "\n"
        return Seed(content=content, metadata={
            "parents": [host.id, donor.id],
            "type": "typescript",
            "extension": ".ts",
            "renamed": sorted(collisions),
            "mode": f"decl_{applied or 'none'}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({direction})",
        })
