"""C and C++ (clang, gcc) and CUDA fusion strategies."""

import random
import re
from typing import List, Dict, Tuple

from core.fusion.mutation import BaseMutator
from core.fusion.base import (
    GenericDataflowStrategy, Seed, pick_occurrence_count, replace_word_occurrences,
    DeclarationFusion, StateFusion,
)


# ==========================================
# Clang / C-C++ Specific Fusion Strategy
# ==========================================

class ClangFusionStrategy(GenericDataflowStrategy):
    """
    Clang (C/C++) fusion strategy. Supports two modes, mirroring PHP:

    - Dataflow fusion (default): concatenates the two seeds and renames one
      of B's variables to a name from A (`interleave_code_blocks`, inherited
      from GenericDataflowStrategy). Nothing is inserted and nothing checks
      the surrounding context — when A's name happens to be visible at B's
      use site the two programs are genuinely wired together, and when it is
      not the child is ill-formed, which is still worth compiling: we're
      stressing the frontend and its error-recovery paths, not producing
      working programs.

    - Statement fusion: splits both seeds into top-level "statement" units
      (a unit is a full function/struct/enum/class definition, a single
      declaration, or a preprocessor directive — never partially split), then
      interleaves them via dependency-graph topological sort (variable/
      function/type def-use), with optional injection of a top-level unit
      into a compound block body.
    """
    _BARE_IDENT_FALLBACK = True


    # Best-effort C/C++ variable-declaration type extractor — a heuristic,
    # preference. Matches `<base-type> [*...] name (=|;|,|\))`.
    _C_VAR_DECL_RE = re.compile(
        r'\b(_Bool|bool|char|short(?:\s+int)?|int|long(?:\s+long)?(?:\s+int)?|'
        r'float|double|long\s+double|'
        r'unsigned(?:\s+(?:char|short|int|long(?:\s+long)?))?|'
        r'signed(?:\s+(?:char|short|int|long(?:\s+long)?))?|'
        r'size_t|ssize_t|int8_t|int16_t|int32_t|int64_t|'
        r'uint8_t|uint16_t|uint32_t|uint64_t)'
        r'\s*(\*{0,2})\s*([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*(?:=(?!=)|;|,|\))'
    )

    LANGUAGE = "clang"

    def __init__(self, project_root="projects/clang",
                 lightweight: bool = False, langs=None):
        super().__init__(mutator=BaseMutator(), lightweight=lightweight)
        self.project_root = project_root
        # --c/--cpp/--m: which of clang's input languages this run may emit.
        # None/empty = unrestricted (every language), the pre-flag behavior.
        self.langs = set(langs) if langs else None
        self.cpp_enabled = (self.langs is None) or ('cpp' in self.langs)
        self.mutation = True
        self.stmt_fusion = False
        self.dataflow_fusion = True
        self.all_fusion = False
        # same-declared-type pair 90% of the time (falling back to random
        # when no match exists), and pick purely at random the other 10%.
        # Off by default — behavior is unchanged from before this flag existed.

    # Extension/type of a fused program. C++ and Objective-C are each a
    # superset of C, and Objective-C++ (.mm) is the superset of both, so a
    # program fused from two dialects has to be labelled with whichever
    # dialect can still compile every construct both parents contributed —
    # otherwise a C++ (or Obj-C) fragment lands in a .c file and dies on a
    # syntax error instead of reaching the frontend paths we're stressing.
    _CXX_ONLY_EXTS = ('.cpp', '.cc', '.cxx')
    _OBJC_ONLY_EXTS = ('.m',)

    _C_ONLY_SPELLINGS = ((re.compile(r'\b_Bool\b'), 'bool'), (re.compile(r'\brestrict\b'), '__restrict'))

    def _cxx_compat(self, code: str, meta_a, meta_b, seed_type: str) -> str:
        """A C parent fused into a C++ child: the C-only spellings that
        never compile as C++ (`_Bool`, `restrict`) are rewritten to their
        C++ equivalents. 3% of clang's failures were these."""
        if seed_type not in ('cpp', 'objcpp'):
            return code
        if not any((m or {}).get('type') in ('c', 'objc') for m in (meta_a, meta_b)):
            return code
        for rx, rep in self._C_ONLY_SPELLINGS:
            code = rx.sub(rep, code)
        return code

    def _result_lang(self, meta_a, meta_b, cxx_required: bool = False):
        ext_a = (meta_a.get('extension') or '').lower()
        ext_b = (meta_b.get('extension') or '').lower()
        exts = (ext_a, ext_b)
        objc = any(e in self._OBJC_ONLY_EXTS or e == '.mm' for e in exts)
        cxx = cxx_required or any(e in self._CXX_ONLY_EXTS or e == '.mm' for e in exts)
        if objc and cxx:
            return '.mm', 'objcpp'
        if objc:
            return '.m', 'objc'
        if cxx:
            for e in exts:
                if e in self._CXX_ONLY_EXTS:
                    return e, 'cpp'
            return '.cpp', 'cpp'
        return (ext_a or ext_b or '.c'), (meta_a.get('type') or 'c')

    def _lightweight_vars(self, code: str) -> List[str]:
        """Reuse the variable-declaration extractor on the fly instead of
        parse-time dataflow1/dataflow2 metadata."""
        return list(self._infer_c_var_types(code).keys())

    # `name` in type position: `name x`, `name *p`, `name x(`.
    _C_TYPE_USE_TMPL = r'\b{}\s*\**\s*[A-Za-z_]\w*\s*[;,=)(\[]'
    _C_TYPEDEF_NAME_RE = re.compile(r'\btypedef\b[^;]*?\b([A-Za-z_]\w*)\s*;')
    _C_USING_ALIAS_RE = re.compile(r'\busing\s+([A-Za-z_]\w*)\s*=')
    # `: 3` after a member name — a bit-field width. Matched at an offset
    # with .match(text, pos), which is anchored at pos like the old
    # re.match over the 4-character slice was.
    _C_BITFIELD_TAIL_RE = re.compile(r'\s*:\s*\d')
    _C_DECL_TAIL_RE = re.compile(r'([A-Za-z_]\w*)\s*[*&]*\s*$')
    _C_CALL_TAIL_RE = re.compile(r'\s*\(')

    _C_MACRO_RE = re.compile(r'^\s*#\s*define\s+([A-Za-z_]\w*)(?!\()', re.M)

    # Only the dataflow strategy itself is gated; the state/declaration
    # subclasses set this to False. Off for C/C++: measured, gating did
    # not raise the rate over the pairs it kept (26.5% vs 26.7%) — C's
    # remaining dataflow failures are not scope failures — so it would
    # only have removed half of the dataflow children. On for WGSL (Naga
    # sets it), where the gate turned 82% of dataflow failures into
    # state/declaration fusions.
    # On for C since 2026-09-09 17:15: with the direction rule a pair is
    # viable when *either* side has a file-scope value; the 164 of 300
    # pairs with none on both sides were no-edge children (`df_none`)
    # that cost the fuzzer a compile each.
    _GATE_ON_VISIBLE = True
    _UNGATED_SHARE = 0.1

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """A function cannot name another function's locals, so a rename
        into a host with no file-scope variable/macro (C) or module-scope
        var (WGSL: 82% of naga's dataflow failures) fails to resolve every
        time. Such pairs go to the state/declaration strategies instead,
        except a 10% allowance for the resolver's error path."""
        if not self._GATE_ON_VISIBLE:
            return super().is_viable_pair(parent_a, parent_b)
        if (self._visible_dataflow_names(parent_a.content or "")
                or self._visible_dataflow_names(parent_b.content or "")):
            return True
        return random.random() < self._UNGATED_SHARE

    def _visible_dataflow_names(self, code: str):
        """File-scope variables (declarators on non-indented lines that
        are not functions) and object-like macros: the only C names a
        second translation unit's worth of code can refer to."""
        out = set(self._C_MACRO_RE.findall(code))
        for line in code.splitlines():
            if not line or line[:1].isspace() or line.lstrip().startswith(('#', '//', '/*', '*')):
                continue
            head = line.split('//')[0]
            if '(' in head.split('=')[0]:
                continue                      # prototype / definition
            # `typedef long ssize_t;` names a type, `struct S { int a, b; };`
            # on one line names members: neither is a value ("'ssize_t'
            # undeclared", "'a' undeclared" after the rename).
            if re.match(r'\s*(?:typedef|template|using|friend)\b', head) or '{' in head or '}' in head:
                continue                      # `template <typename R>`: R is not a value
            if re.match(r'\s*(?:struct|union|class|enum)\s+[A-Za-z_]\w*\s*;', head) or head.lstrip().startswith('@'):
                continue                      # forward declaration / `@class Foo;`: a tag, not a value
            for m in self._C_LOCAL_DECL_RE.finditer(head):
                out.add(m.group(1))
            for m in self._C_VAR_DECL_RE.finditer(head):
                out.add(m.group(m.lastindex))
        # File-scope enumerators are values too (`enum { A, B = 2 };`),
        # and the C++ tests that declare no variable often declare an
        # enum: 147 of 300 dev pairs had no donor on either side.
        for em in self._C_FILE_ENUM_RE.finditer(code):
            for item in (em.group(1) or em.group(2) or '').split(','):
                name = item.split('=')[0].strip()
                if re.fullmatch(r'[A-Za-z_]\w*', name):
                    out.add(name)
        # A macro that the seed `#undef`s is gone by the time B runs.
        out -= set(re.findall(r'(?m)^\s*#\s*undef\s+([A-Za-z_]\w*)', code))
        return out - self._C_KEYWORDS

    # Unscoped only: `enum class K { P }` needs `K::P`.
    _C_FILE_ENUM_RE = re.compile(r'(?m)^(?:typedef\s+)?enum\s+(?!class\b|struct\b)(?:[A-Za-z_]\w*\s*)?(?::\s*[\w:]+\s*)?\{([^{}]*)\}()')

    _TYPED_RENAME_SHARE = 0.9

    def rename_across(self, code_a: str, code_b: str, names_a=None, names_b=None):
        """Prefer a rename between two names declared with the same type
        (`int x` for `int y`, `char *p` for `char *q`): with the rename now
        always making a real edge, type mismatches ("invalid conversion",
        "could not convert", "subscripted value is neither array nor
        pointer") are the largest remaining C dataflow class. The pair is
        drawn from A's file-scope names and B's names with a use site;
        10% of the draws keep the untyped choice."""
        visible = self._visible_dataflow_names(code_a)
        if visible and random.random() < self._TYPED_RENAME_SHARE:
            ta = self._infer_c_var_types(code_a)
            tb = self._infer_c_var_types(code_b)
            cand_b = [n for n in self._filter_dataflow_names(code_b, list(tb)) if n not in self._C_KEYWORDS]
            pairs = [(a, b) for a in sorted(visible) if a in ta
                     for b in cand_b if b != a and tb[b] == ta[a]]
            random.shuffle(pairs)
            for a, b in pairs[:6]:
                renamed = self._dataflow_replace(code_b, b, a)
                if renamed != code_b:
                    return code_a, self._tag_renamed_lines(code_b, renamed)
        return super().rename_across(code_a, code_b, names_a, names_b)

    def _filter_dataflow_names(self, code: str, names):
        """Keep only names that can be values. --pre-analysis's groups hold
        every identifier on a line, so the pool held type names
        (`vbool4_t f(vbool4_t op1)` renamed to `u f(u op1)`: "unknown type
        name") and function definitions (`void plain() {}` renamed to a
        variable of the other seed: "redefinition as different kind of
        symbol") — together 15-20% of dataflow failures."""
        if not names:
            return names
        stripped = self._C_NORM_STR.sub('""', code)
        funcs = set(self._C_FUNC_DEF_RE.findall(stripped))
        types = set(self._C_TYPE_DEF_RE.findall(stripped))
        types |= set(self._C_TYPEDEF_NAME_RE.findall(stripped))
        types |= set(self._C_USING_ALIAS_RE.findall(stripped))
        # The two per-name scans of the whole file (a type-use search and
        # an occurrence scan, each a fresh regex) are one pass each over an
        # alternation of the candidates. Same answers: the type-use test
        # only asked whether a match exists, and the occurrence test is a
        # per-name predicate over that name's own matches.
        cands = [n for n in names
                 if not (n in self._C_KEYWORDS or n in funcs or n in types or n.endswith('_t'))
                 and not (n.isupper() and len(n) > 1)]
        if not cands:
            return []
        alt = '|'.join(re.escape(n) for n in sorted(set(cands), key=len, reverse=True))
        type_used = set(re.findall(self._C_TYPE_USE_TMPL.format('(' + alt + ')'), stripped))
        occ_by_name = {}
        for m in re.finditer(r'(?<![\w])(' + alt + r')(?![\w])', stripped):
            occ_by_name.setdefault(m.group(1), []).append(m)
        out = []
        for n in cands:
            if n in type_used:
                continue
            # Only ever a struct member (`p->ir`, `x.ll`) or a bit-field /
            # member declaration: not a value that can be rewired.
            occ = occ_by_name.get(n, [])
            if occ and all(stripped[max(0, m.start() - 2):m.start()].endswith(('.', '->'))
                           or self._C_BITFIELD_TAIL_RE.match(stripped, m.end()) for m in occ):
                continue
            out.append(n)
        return out

    _C_USE_KEYWORDS = frozenset({"return", "sizeof", "case", "goto", "else", "do", "throw",
                                 "new", "delete", "typeof", "__typeof__", "alignof", "co_return",
                                 "co_yield", "co_await", "in", "not", "and", "or"})

    def _dataflow_replace(self, code: str, old: str, new: str) -> str:
        """Rename value occurrences only: not member accesses (`.old`,
        `->old`), not bit-fields, not declarations."""
        def _is_use(m):
            # Everything this test looks at is the previous token: walk
            # back over whitespace, then over `*`/`&`, then over the
            # identifier, and take only that window. The old code copied
            # the whole file prefix and ran a `$`-anchored search over it
            # for every occurrence — quadratic in the file, under the GIL.
            j = m.start()
            while j > 0 and code[j - 1] in ' \t\r\n':
                j -= 1
            k = j
            while k > 0 and code[k - 1] in '*& \t\r\n':
                k -= 1
            while k > 0 and (code[k - 1].isalnum() or code[k - 1] == '_'):
                k -= 1
            before = code[max(0, k - 2):j]            # 2 extra chars for `->`
            line_before = code[code.rfind('\n', 0, m.start()) + 1:m.start()]
            if '//' in line_before or line_before.lstrip().startswith(('*', '/*')):
                return False                                  # comment (`// CHECK: old`)
            if before.endswith(('.', '->')):
                return False
            if self._C_BITFIELD_TAIL_RE.match(code, m.end()):
                return False                                  # bit-field
            if self._C_CALL_TAIL_RE.match(code, m.end()):
                return False                                  # callee position: a value cannot replace it ("implicit declaration of function", "called object is not a function")
            # `int old`, `char *old`, `struct S old`: a declaration, whose
            # rename strands every other use ("use of undeclared
            # identifier", 11% of C dataflow failures).
            mm = self._C_DECL_TAIL_RE.search(before)
            if mm and mm.group(1) not in self._C_USE_KEYWORDS:
                return False
            return True

        uses = [m for m in re.finditer(r'(?<![\w])' + re.escape(old) + r'(?![\w])', code) if _is_use(m)]
        if not uses:
            return code
        k = min(pick_occurrence_count(), len(uses))
        for m in sorted(random.sample(uses, k), key=lambda x: x.start(), reverse=True):
            code = code[:m.start()] + new + code[m.end():]
        return code

    def _lightweight_replace(self, code: str, var: str, bridge: str) -> str:
        return self._replace_random_occurrence_word(code, var, bridge)

    @staticmethod
    def _replace_random_occurrence_word(s: str, old: str, new: str) -> str:
        """Word-boundary-safe replacement. Unlike PHP's `$`-sigil or MLIR's
        `%`-sigil variables, bare C identifiers have no unambiguous prefix,
        so a naive substring replace (replace_random_occurrence) can corrupt
        unrelated identifiers or even keywords that merely contain `old` as
        a substring (e.g. replacing bare `r` would turn `struct` into
        `styuct`, or `for` into `foy`). Delegates to the shared
        replace_word_occurrences (also used by Swift) for the actual
        weighted-occurrence-count replacement."""
        return replace_word_occurrences(s, old, new)

    def _infer_c_var_types(self, code: str) -> Dict[str, str]:
        """Best-effort name -> declared-type map (e.g. 'int', 'char*') from
        simple declarations in `code`. Heuristic, not a real parser."""
        types = {}
        for m in self._C_VAR_DECL_RE.finditer(code):
            base_type, stars, name = m.group(1), m.group(2), m.group(3)
            types[name] = re.sub(r'\s+', ' ', base_type.strip()) + stars
        return types

    _C_KEYWORDS = frozenset({
        "auto", "break", "case", "char", "const", "continue", "default", "do",
        "double", "else", "enum", "extern", "float", "for", "goto", "if",
        "inline", "int", "long", "register", "restrict", "return", "short",
        "signed", "sizeof", "static", "struct", "switch", "typedef", "union",
        "unsigned", "void", "volatile", "while",
        "_Alignas", "_Alignof", "_Atomic", "_Bool", "_Complex", "_Generic",
        "_Imaginary", "_Noreturn", "_Static_assert", "_Thread_local",
        "alignas", "alignof", "and", "and_eq", "asm", "bitand", "bitor",
        "bool", "catch", "class", "compl", "concept", "const_cast",
        "consteval", "constexpr", "constinit", "co_await", "co_return",
        "co_yield", "decltype", "delete", "dynamic_cast", "explicit",
        "export", "false", "friend", "mutable", "namespace", "new",
        "noexcept", "not", "not_eq", "nullptr", "operator", "or", "or_eq",
        "private", "protected", "public", "reinterpret_cast", "requires",
        "static_assert", "static_cast", "template", "this", "thread_local",
        "throw", "true", "try", "typeid", "typename", "using", "virtual",
        "wchar_t", "xor", "xor_eq", "NULL",
    })
    _C_CONTROL_KW = frozenset({"if", "for", "while", "switch", "catch"})

    _C_VAR_ASSIGN_RE = re.compile(r'\b([A-Za-z_]\w*)\s*=(?!=)')
    # The declared name of a local declaration/parameter: `int *p,` -> p.
    # Deliberately captures only the trailing declarator, never the type.
    _C_LOCAL_DECL_RE = re.compile(
        r'\b[A-Za-z_]\w*\s*[*&\s]\s*([A-Za-z_]\w*)\s*(?=[;,=)\[])')
    _C_FUNC_DEF_RE = re.compile(r'\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:const\s*)?\{')
    _C_TYPE_DEF_RE = re.compile(r'\b(?:struct|class|union|enum)\s+([A-Za-z_]\w*)')
    _C_IDENT_RE = re.compile(r'\b([A-Za-z_]\w*)\b')
    _C_NORM_STR = re.compile(r'"(?:[^"\\]|\\.)*"')
    _C_NORM_CHAR = re.compile(r"'(?:[^'\\]|\\.)*'")
    _C_NORM_NUM = re.compile(r'\b0[xX][0-9a-fA-F]+[uUlL]*\b|\b\d+(?:\.\d+)?[uUlLfF]*\b')

    _C_BLOCK_HEAD_RE = re.compile(
        r'^\s*(?:'
        r'if\s*\(|else\b|for\s*\(|while\s*\(|do\b|switch\s*\('
        r'|try\b|catch\s*\('
        r'|struct\s+\w+|class\s+\w+|union\s+\w+|enum\s+\w+|namespace\s+\w+'
        r'|[A-Za-z_][\w:\*&<>,\s]*?\s+[A-Za-z_]\w*\s*\([^;{}]*\)\s*(?:const\s*)?'
        r')'
    )

    _CONTINUATION_RE = re.compile(r'^\s*(?:else\b|while\s*\(|catch\s*\()')

    # Characters at which the statement splitter's state can change.
    # Everything between two of them is copied verbatim.
    _C_SPLIT_INTERESTING_RE = re.compile(r'[\\\'"#/(){};]')
    # _CONTINUATION_RE without its `^`: Pattern.match(code, k) still
    # anchors `^` to the real start of the string, not to k.
    _C_CONTINUATION_AT_RE = re.compile(r'\s*(?:else\b|while\s*\(|catch\s*\()')

    @classmethod
    def _split_statements(cls, code: str) -> List[str]:
        """Split C/C++ code into top-level statement units, respecting
        brace/paren depth, string/char literals, comments, and preprocessor
        directives (kept as a single atomic line, honouring `\\`-continuation).
        Compound blocks (functions, structs, control structures, including
        do/while and if/else chains) are kept as single units.

        The scanner jumps between the characters that can change its state
        (quotes, backslash, `#`, `/`, brackets, `;`) and copies the text in
        between as one slice; the previous version appended every
        character of the file to a list one at a time, under the GIL, and
        was the largest remaining item in the C-family fusion profile
        after the lexical-mask rewrite. Output is identical."""
        statements: List[str] = []
        current: List[str] = []
        brace_depth = 0
        paren_depth = 0
        n = len(code)
        find = cls._C_SPLIT_INTERESTING_RE.search
        cont = cls._C_CONTINUATION_AT_RE

        def _is_blank(buf: List[str]) -> bool:
            return not ''.join(buf).strip()

        def _emit():
            stmt = ''.join(current).strip()
            if stmt:
                statements.append(stmt)

        i = 0
        while i < n:
            m = find(code, i)
            if m is None:
                current.append(code[i:])
                break
            j = m.start()
            if j > i:
                current.append(code[i:j])
            ch = code[j]
            nch = code[j + 1] if j + 1 < n else ''
            i = j

            if ch == '\\':
                # Outside a literal a backslash is an ordinary character
                # (the old scanner only treated it as an escape inside
                # quotes, and those are consumed whole below).
                current.append(ch)
                i += 1
                continue

            if ch == "'" or ch == '"':
                # Consume the whole literal, honouring backslash escapes;
                # an unterminated literal runs to end of file, as before.
                q = ch
                k = j + 1
                while k < n:
                    c = code[k]
                    if c == '\\':
                        k += 2
                        continue
                    if c == q:
                        k += 1
                        break
                    k += 1
                else:
                    k = n
                k = min(k, n)
                current.append(code[j:k])
                i = k
                continue

            if (ch == '#' and brace_depth == 0 and paren_depth == 0
                    and _is_blank(current)):
                # A preprocessor line is its own unit, with `\`-continuation.
                current = []
                k = j
                while k < n:
                    nl = code.find('\n', k)
                    if nl == -1:
                        k = n
                        break
                    if nl > 0 and code[nl - 1] == '\\':
                        k = nl + 1
                        continue
                    k = nl + 1
                    break
                current.append(code[j:k])
                _emit()
                current = []
                i = k
                continue

            if ch == '/' and nch == '/':
                nl = code.find('\n', j)
                k = n if nl == -1 else nl           # the newline itself is not consumed
                current.append(code[j:k])
                i = k
                continue
            if ch == '/' and nch == '*':
                e = code.find('*/', j + 2)
                k = n if e == -1 else e + 2
                current.append(code[j:k])
                i = k
                continue
            if ch == '/' or ch == '#':
                current.append(ch)
                i += 1
                continue

            current.append(ch)
            if ch == '(':
                paren_depth += 1
            elif ch == ')':
                paren_depth -= 1
            elif ch == '{':
                brace_depth += 1
            elif ch == '}':
                brace_depth -= 1
                if brace_depth <= 0 and paren_depth <= 0:
                    brace_depth = 0
                    k = j + 1
                    while k < n and code[k] in (' ', '\t', '\n', '\r'):
                        k += 1
                    if cont.match(code, k):
                        i += 1
                        continue
                    _emit()
                    current = []
                    i += 1
                    continue
            elif ch == ';' and brace_depth <= 0 and paren_depth <= 0:
                _emit()
                current = []
                i += 1
                continue
            i += 1

        leftover = ''.join(current).strip()
        if leftover:
            statements.append(leftover)
        return statements

    def _stmt_defines_uses(self, stmt: str):
        """Return (defines, func_or_type_defines, uses) for a statement unit.
        `func_or_type_defines` (functions/structs/classes/enums/unions) is a
        subset of `defines` eligible for cross-seed dependency edges — plain
        variable assignments stay seed-local (cross-seed variable refs are
        intentionally invalid/best-effort, same rationale as PHP fusion)."""
        func_defines = set()
        for m in self._C_FUNC_DEF_RE.finditer(stmt):
            name = m.group(1)
            if name not in self._C_KEYWORDS and name not in self._C_CONTROL_KW:
                func_defines.add(name)
        for m in self._C_TYPE_DEF_RE.finditer(stmt):
            func_defines.add(m.group(1))

        var_defines = set()
        for m in self._C_VAR_ASSIGN_RE.finditer(stmt):
            name = m.group(1)
            if name not in self._C_KEYWORDS:
                var_defines.add(name)

        uses = {t for t in self._C_IDENT_RE.findall(stmt) if t not in self._C_KEYWORDS}

        return (var_defines | func_defines), func_defines, uses

    def _normalize_stmt(self, stmt: str) -> str:
        """Normalize for similarity comparison: blank out string/char
        literals, numeric literals, and non-keyword identifiers."""
        s = self._C_NORM_STR.sub('"_"', stmt)
        s = self._C_NORM_CHAR.sub("'_'", s)
        s = self._C_NORM_NUM.sub('0', s)
        s = self._C_IDENT_RE.sub(
            lambda m: m.group(0) if m.group(0) in self._C_KEYWORDS else '_', s)
        return s

    @staticmethod
    def _token_similarity(norm_a: str, norm_b: str) -> float:
        toks_a = set(norm_a.split())
        toks_b = set(norm_b.split())
        if not toks_a and not toks_b:
            return 1.0
        union = toks_a | toks_b
        return len(toks_a & toks_b) / len(union) if union else 0.0

    def _dependency_graph_interleave(self, stmts_a: List[str], stmts_b: List[str]) -> List[str]:
        """Interleave statement units from seed A and seed B using a
        dependency-graph topological sort with token-similarity tie-breaking
        (same approach as PHP statement fusion)."""
        tagged = [(s, 'a') for s in stmts_a] + [(s, 'b') for s in stmts_b]
        n = len(tagged)
        if n == 0:
            return []

        info = []
        for stmt, origin in tagged:
            defines, func_defines, uses = self._stmt_defines_uses(stmt)
            info.append({
                'stmt': stmt, 'origin': origin, 'defines': defines,
                'func_defines': func_defines, 'uses': uses,
                'norm': self._normalize_stmt(stmt),
            })

        def_map: Dict[str, List[Tuple[int, str]]] = {}
        for i, inf in enumerate(info):
            for name in inf['defines']:
                def_map.setdefault(name, []).append((i, inf['origin']))

        deps = [set() for _ in range(n)]
        for j, inf_j in enumerate(info):
            for name in inf_j['uses']:
                if name not in def_map:
                    continue
                for di, d_origin in def_map[name]:
                    if di == j:
                        continue
                    if d_origin == inf_j['origin']:
                        deps[j].add(di)
                    elif name in info[di]['func_defines']:
                        # Cross-seed edge only for function/type names — a
                        # call to a function defined in the other seed must
                        # come after its definition.
                        deps[j].add(di)

        emitted = [False] * n
        result: List[str] = []
        in_degree = [len(d) for d in deps]
        dependents = [[] for _ in range(n)]
        for j in range(n):
            for di in deps[j]:
                dependents[di].append(j)

        ready = [i for i in range(n) if in_degree[i] == 0]
        last_norm = ""
        while ready:
            if not result:
                pick_idx = random.choice(ready)
            else:
                scored = sorted(
                    ((self._token_similarity(last_norm, info[ri]['norm']), ri) for ri in ready),
                    key=lambda x: -x[0])
                top_k = min(3, len(scored))
                pick_idx = random.choice([s[1] for s in scored[:top_k]])

            ready.remove(pick_idx)
            emitted[pick_idx] = True
            result.append(info[pick_idx]['stmt'])
            last_norm = info[pick_idx]['norm']

            for dep_j in dependents[pick_idx]:
                in_degree[dep_j] -= 1
                if in_degree[dep_j] == 0 and not emitted[dep_j]:
                    ready.append(dep_j)

        for i in range(n):
            if not emitted[i]:
                result.append(info[i]['stmt'])

        return result

    def _stmt_cross_replace_variable(self, code: str, vars_a: List[str], vars_b: List[str]) -> str:
        if not vars_a or not vars_b:
            return code
        var_b = random.choice(vars_b)
        var_a = random.choice(vars_a)
        if var_a == var_b:
            return code
        return self._replace_random_occurrence_word(code, var_b, var_a)

    @staticmethod
    def _find_outermost_brace_body(stmt: str):
        in_sq = in_dq = escaped = False
        depth = 0
        body_start = -1
        for i, ch in enumerate(stmt):
            if escaped:
                escaped = False
                continue
            if ch == '\\' and (in_sq or in_dq):
                escaped = True
                continue
            if in_sq:
                if ch == "'":
                    in_sq = False
                continue
            if in_dq:
                if ch == '"':
                    in_dq = False
                continue
            if ch == "'":
                in_sq = True
                continue
            if ch == '"':
                in_dq = True
                continue
            if ch == '{':
                depth += 1
                if depth == 1:
                    body_start = i + 1
            elif ch == '}':
                depth -= 1
                if depth == 0 and body_start != -1:
                    return (body_start, i)
        return None

    def _inject_into_block(self, stmts: List[str]) -> List[str]:
        candidates = []
        atomic = []
        for idx, s in enumerate(stmts):
            if self._C_BLOCK_HEAD_RE.match(s) and '{' in s:
                span = self._find_outermost_brace_body(s)
                if span:
                    body_start, body_end = span
                    body = s[body_start:body_end].strip()
                    if len(body) > 5:
                        candidates.append((idx, body_start, body_end))
            elif s.strip():
                atomic.append((idx, s))

        if not candidates or not atomic:
            return stmts

        target_idx, body_start, body_end = random.choice(candidates)
        target = stmts[target_idx]
        body = target[body_start:body_end]

        donors = [(i, s) for i, s in atomic if i != target_idx]
        if not donors:
            return stmts
        n_inject = min(random.randint(1, 3), len(donors))
        chosen = random.sample(donors, n_inject)
        inject_stmts = [s for _, s in chosen]

        body_lines = body.split('\n')
        insert_pos = random.randint(0, len(body_lines))

        indent = "    "
        for ln in body_lines:
            stripped = ln.lstrip()
            if stripped:
                indent = ln[:len(ln) - len(stripped)]
                break

        injected = [indent + s.strip() for s in inject_stmts]
        new_body_lines = body_lines[:insert_pos] + injected + body_lines[insert_pos:]
        new_body = '\n'.join(new_body_lines)

        new_stmt = target[:body_start] + new_body + target[body_end:]
        result = list(stmts)
        result[target_idx] = new_stmt
        return result

    def _statement_fuse(self, clean1: str, clean2: str,
                         vars1: List[str], vars2: List[str]) -> str:
        stmts_a = self._split_statements(clean1)
        stmts_b = self._split_statements(clean2)

        if not stmts_a and not stmts_b:
            return clean1 + '\n' + clean2

        interleaved = self._dependency_graph_interleave(stmts_a, stmts_b)

        if random.random() < 0.3:
            interleaved = self._inject_into_block(interleaved)

        fused_code = '\n'.join(interleaved)
        fused_code = self._stmt_cross_replace_variable(fused_code, vars1, vars2)
        return fused_code

    # ── Top-level name-conflict resolution ────────────────────────

    def _extract_top_level_names(self, code: str):
        names = set(self._C_FUNC_DEF_RE.findall(code)) | set(self._C_TYPE_DEF_RE.findall(code))
        return names - self._C_KEYWORDS - self._C_CONTROL_KW

    # A file-scope prototype: return type, name, parameter list, `;` on a
    # line starting at column 0. Calls never start at column 0 in this
    # corpus, so this does not sweep `printf(...)` into the set.
    _C_PROTO_RE = re.compile(
        r'^(?:[A-Za-z_][\w\s\*]*?[\s\*])([A-Za-z_]\w*)\s*\([^;{}]*\)\s*;', re.M)
    _C_ATTR_RE = re.compile(r'__attribute__\s*\(\((?:[^()]|\([^()]*\))*\)\)')

    def _conflict_sets(self, code: str):
        """(type tags, function names) defined at top level in `code`.

        `__attribute__ ((...))` is stripped first: GCC's testsuite writes
        `double __attribute__ ((noinline)) f (double *x)` and the
        definition regex then captured `__attribute__` as the function,
        leaving `f` to collide — "conflicting types for 'f'" was the
        second-largest dataflow failure class. File-scope prototypes
        count as well: a prototype of `f` in one seed and a definition in
        the other conflict just the same.
        """
        kw = self._C_KEYWORDS | self._C_CONTROL_KW
        stripped = self._C_ATTR_RE.sub('', code)
        types = set(self._C_TYPE_DEF_RE.findall(stripped)) - kw
        funcs = set(self._C_FUNC_DEF_RE.findall(stripped)) - kw
        funcs |= set(self._C_PROTO_RE.findall(stripped)) - kw
        return types, funcs


    def _top_level_chunks(self, code: str):
        """(start, end) spans of top-level items: runs of lines that end
        at brace depth 0 with `;` or `}` (a `template<...>` line stays
        with the declaration it prefixes). Preprocessor lines and macro
        continuations are their own chunks and are never dropped."""
        spans, depth, cur_start, pos = [], 0, 0, 0
        in_block_comment = False
        for line in code.splitlines(keepends=True):
            code_part = line.split('//')[0]
            # The two normalisers only rewrite quoted spans; most lines
            # have none, and the pair of subs per line was a third of
            # this function's time.
            if '"' in code_part or "'" in code_part:
                code_part = self._C_NORM_CHAR.sub("' '", self._C_NORM_STR.sub('""', code_part))
            # Braces inside /* ... */ comments do not count either.
            if in_block_comment:
                if '*/' in code_part:
                    code_part = code_part.split('*/', 1)[1]
                    in_block_comment = False
                else:
                    code_part = ''
            if '/*' in code_part and '*/' not in code_part.split('/*', 1)[1]:
                code_part = code_part.split('/*', 1)[0]
                in_block_comment = True
            elif '/*' in code_part:
                code_part = self._C_INLINE_BLOCK_COMMENT_RE.sub('', code_part)
            depth += code_part.count('{') - code_part.count('}')
            pos += len(line)
            stripped = line.strip()
            # Preprocessor lines, macro continuations and comment-only lines
            # (`/* { dg-do compile } */`, `// RUN:`) are not part of an item:
            # a fusion tag appended to such a line made the following
            # declaration look different from the host's copy.
            if (stripped.startswith(('#', '//')) or stripped.endswith('\\')
                    or (stripped.startswith('/*') and stripped.endswith('*/')) or not stripped):
                if depth == 0:
                    cur_start = pos
                continue
            # Objective-C `@interface/@implementation/@protocol ... @end` is
            # one item: dropping its head as a duplicate left an orphan
            # `@end` ("'@end' must appear in an Objective-C context").
            if self._OBJC_CONTAINER_RE.match(stripped):
                depth += 1
            elif stripped.startswith('@end'):
                depth -= 1
                if depth == 0:
                    spans.append((cur_start, pos))
                    cur_start = pos
                continue
            # The item ends where the *code* ends with `;` or `}`: a trailing
            # comment (`} // namespace Test1`) hid the closer and merged the
            # rest of the file into one chunk that never matched anything.
            code_stripped = code_part.strip()
            if depth == 0 and code_stripped.endswith((';', '}')):
                spans.append((cur_start, pos))
                cur_start = pos
            elif depth == 0 and cur_start == pos - len(line) and self._C_MACRO_CALL_RE.match(code_part.strip()):
                # A bare macro invocation (`B (ceil)`, `TEST_ALL (v16i8)`)
                # ends no statement, so a run of them plus the next
                # declaration formed one chunk that never matched the
                # host's copy. The line is its own item unless a `{`
                # follows (a K&R-style or Allman function definition).
                nxt = code[pos:].lstrip()
                if not nxt.startswith('{'):
                    spans.append((cur_start, pos))
                    cur_start = pos
        return spans

    _C_MACRO_CALL_RE = re.compile(r'^[A-Za-z_]\w*\s*\((?:[^()]|\([^()]*\))*\)\s*$')
    _C_INLINE_BLOCK_COMMENT_RE = re.compile(r'/\*.*?\*/')
    _OBJC_CONTAINER_RE = re.compile(r'@(?:interface|implementation|protocol)\b')

    _FUSION_TAG_RE = re.compile(r'\s*(?://|/\*)\s*\w+ fusion\s*(?:\*/)?\s*$', re.M)

    def _drop_verbatim_duplicates(self, code_a: str, code_b: str) -> str:
        """Remove from code_b every top-level item whose text code_a already
        contains verbatim. Chained fusion feeds the same donor in two or
        three times, so the second round's donor definitions are already
        in the host: keeping them is "redefinition of f" (13% of gcc's and
        clang's combined failures), and the rest of the donor's code refers
        to the host's copy just as well."""
        if len(code_b) < 40:
            return code_b
        host = self._FUSION_TAG_RE.sub('', code_a)
        # The first round may have *changed* the host's copy (a state graft
        # or a dataflow rename inside the function body), so the second
        # copy is no longer verbatim-equal yet still "redefinition of f".
        # A definition is therefore also dropped when the host already
        # defines the same function (name and arity) or the same
        # class/struct/union/enum.
        host_keys = set()
        for a, b in self._top_level_chunks(host):
            host_keys.update(self._definition_keys(host[a:b]))
        out, cut = [], 0
        for a, b in self._top_level_chunks(code_b):
            text = self._FUSION_TAG_RE.sub('', code_b[a:b]).strip()
            # `int c = 5;` is 10 characters: the old 12-character minimum let
            # short declarations through (the last "redefinition" class).
            dup = len(text) >= 6 and re.search(r'[A-Za-z_]', text) and text in host
            if not dup and host_keys and (self._definition_keys(text) & host_keys):
                dup = True
            if dup:
                out.append(code_b[cut:a])
                cut = b
        out.append(code_b[cut:])
        return "".join(out)

    _C_FUNC_KEY_RE = re.compile(
        r'^(?:[^;{}=()]|__attribute__\s*\(\(.*?\)\)|\[\[[^\]]*\]\])*?\b([A-Za-z_][\w:~]*)\s*\(((?:[^;{}()]|\([^;{}()]*\))*)\)'
        r'\s*(?:(?:const|volatile|noexcept|override|final|throw\s*\(\)|__attribute__\s*\(\(.*?\)\))\s*)*'
        r'(?:->\s*[\w:<>]+\s*)?\{', re.S)
    _C_TYPE_KEY_RE = re.compile(
        r'^(?:template\s*<[^{;]*>\s*)?(?:typedef\s+)?(struct|class|union|enum)\s+'
        r'(?:(?:__attribute__\s*\(\(.*?\)\)|\[\[[^\]]*\]\]|alignas\s*\([^)]*\))\s*)*'
        r'([A-Za-z_]\w*)\s*(?:final\s*)?[:{]', re.S)

    _C_NAMESPACE_RE = re.compile(r'^(?:inline\s+)?namespace\s+([\w:]+)?\s*\{(.*)\}\s*$', re.S)

    def _definition_keys(self, text: str):
        """Keys identifying what a top-level chunk *defines*: ('f', 'name',
        arity) for a function definition, ('t', 'name') for a class-key
        definition. ALL-CAPS "functions" are macro invocations and get no key
        (`TEST(a) {..}` and `TEST(b) {..}` are different functions)."""
        keys = set()
        code = re.sub(r'//[^\n]*|/\*.*?\*/', '', text, flags=re.S).strip()
        if not code or code.startswith('#'):
            return keys
        # `namespace N { struct A {..}; }`: the redefinition is of N::A, so
        # key the items inside (re-opening a namespace itself is legal).
        m = self._C_NAMESPACE_RE.match(code)
        if m:
            ns, inner = m.group(1) or '', m.group(2)
            for a, b in self._top_level_chunks(inner):
                for k in self._definition_keys(inner[a:b]):
                    keys.add((k[0], ns + '::' + k[1]) + k[2:])
            return keys
        m = self._C_TYPE_KEY_RE.match(code)
        if m:
            keys.add(('t', m.group(2)))
            return keys
        m = self._C_FUNC_KEY_RE.match(code)
        if m:
            name, params = m.group(1), m.group(2).strip()
            if name.split('::')[-1] in self._C_KEYWORDS | self._C_CONTROL_KW:
                return keys
            if name.isupper() or (name.upper() == name and '_' in name):
                return keys
            arity = 0 if params in ('', 'void') else params.count(',') + 1
            keys.add(('f', name, arity))
        return keys

    def _resolve_name_conflicts(self, code_a: str, code_b: str) -> str:
        """Rename top-level functions/types in code_b that clash with names
        defined in code_a, to reduce duplicate-symbol diagnostics.

        The replacement is *borrowed from the other seed* rather than
        invented: a clashing name is renamed to an identifier that already
        exists in code_a. That keeps the fused program looking like real
        code (no synthetic `_ffl` suffixes to explain away in a reduced
        reproducer) and adds one more genuine cross-seed name dependency,
        which is the point of fusing in the first place.

        The donor pool is code_a's *local* names — identifiers it only
        ever uses on indented lines (parameters, block-scope variables,
        struct members), never at file scope. Those occupy no global name,
        so reusing one as a top-level tag or function name in code_b
        cannot collide with anything code_a declares, in C or C++.

        When no suitable donor name exists the clashing name is left
        untouched: an unresolved duplicate is a better outcome than a
        synthetic identifier.
        """
        code_b = self._drop_verbatim_duplicates(code_a, code_b)
        a_types, a_funcs = self._conflict_sets(code_a)
        b_types, b_funcs = self._conflict_sets(code_b)
        conflicts = (a_types | a_funcs) & (b_types | b_funcs)
        if not conflicts:
            return code_b

        kw = self._C_KEYWORDS | self._C_CONTROL_KW
        # Split code_a's identifiers by where they appear: a name seen on
        # any non-indented line may be a file-scope declaration, so only
        # names exclusive to indented lines (parameters, block-scope
        # variables, struct members) are safe to reuse as a global name.
        top_level, indented = set(), set()
        for line in code_a.splitlines():
            names = set(self._C_IDENT_RE.findall(line)) - kw
            if line[:1].isspace():
                # Only the *declared* name of a local declaration, never the
                # type part of it: a name like `size_t` or `MyClass` may
                # appear solely on indented lines yet still be a type, and
                # reusing it as code_b's tag ("struct size_t") clashes with
                # the typedef it names.
                indented.update(m.group(1) for m in self._C_LOCAL_DECL_RE.finditer(line))
            else:
                top_level.update(names)
        # Anything code_b already mentions (locals, members, parameters
        # included) is off limits: borrowing it would relocate the clash
        # rather than resolve it — measured, that alone took redefinition
        # errors from 4% to 16%.
        b_top, b_indented = set(), set()
        for line in code_b.splitlines():
            names = set(self._C_IDENT_RE.findall(line)) - kw
            (b_indented if line[:1].isspace() else b_top).update(names)
        b_idents = b_top | b_indented
        pool = sorted(indented - top_level - a_types - a_funcs - b_idents)
        # Second choice, when code_a offers nothing: one of code_b's own
        # local names, which is still a name the fused program already
        # contains rather than an invented one.
        fallback_pool = sorted(b_indented - b_top - top_level - a_types - a_funcs)

        result = code_b
        used = set()
        for name in sorted(conflicts, key=len, reverse=True):
            candidates = ([n for n in pool if n not in used and n != name]
                          or [n for n in fallback_pool if n not in used and n != name])
            if not candidates:
                continue  # leave the clash rather than invent a name
            borrowed = random.choice(candidates)
            used.add(borrowed)
            result = re.sub(
                rf'(?<![\w.:>])\b{re.escape(name)}\b',
                borrowed,
                result,
            )
        return result

    # ── Entry points ───────────────────────────────────────────────

    def _build_fused_test(self, parent_a: Seed, parent_b: Seed, mode: str) -> Seed:
        code1 = parent_a.content
        code2 = parent_b.content
        meta1 = parent_a.metadata
        meta2 = parent_b.metadata
        variable1 = meta1.get('variables', [])
        variable2 = meta2.get('variables', [])
        dataflow1 = meta1.get('dataflows', [])
        dataflow2 = meta2.get('dataflows', [])

        if self.mutation:
            code1 = self.mut.mutate(code1)
            code2 = self.mut.mutate(code2)

        code2 = self._resolve_name_conflicts(code1, code2)

        if mode == 'stmt_ab':
            fused = self._statement_fuse(code1, code2, variable1, variable2)
        elif mode == 'stmt_ba':
            fused = self._statement_fuse(code2, code1, variable2, variable1)
        elif mode == 'df_ab':
            new_code1, new_code2 = self.interleave_code_blocks(code1, code2, dataflow1, dataflow2)
            # The name source goes first (C declares before use). When the
            # rename swapped direction (B donated into A, A changed) B is
            # the source: emitting A first made 21 of 45 residual
            # "was not declared in this scope" failures.
            fused = f"{new_code2}\n{new_code1}" if new_code1 != code1 else f"{new_code1}\n{new_code2}"
            if (new_code1, new_code2) == (code1, code2):
                mode = 'df_none_ab'      # no edge made: the plain combination
        elif mode == 'df_ba':
            new_code2, new_code1 = self.interleave_code_blocks(code2, code1, dataflow2, dataflow1)
            if (new_code1, new_code2) == (code1, code2):
                mode = 'df_none_ba'
            # The renamed side (A here) now refers to B's names: in C a
            # file-scope name must be declared before use, so the name
            # source goes first — the mirror of df_ab's order.
            fused = f"{new_code2}\n{new_code1}" if new_code2 == code2 else f"{new_code1}\n{new_code2}"
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Prefer C++/Obj-C metadata from either parent so the driver picks
        # clang++ (and the right dialect) when either side actually needs it.
        ext, seed_type = self._result_lang(meta1, meta2)
        fused = self._cxx_compat(fused, meta1, meta2, seed_type)

        return Seed(content=fused, metadata={
            "parents": [parent_a.id, parent_b.id],
            "type": seed_type,
            "extension": ext,
            "mode": mode,
            "description": f"Fused {parent_a.id} + {parent_b.id} ({mode})",
        })

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        mode = 'stmt_ab' if self.stmt_fusion else 'df_ab'
        return self._build_fused_test(parent_a, parent_b, mode)

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        """Produce both A->B and B->A variants for the active fusion kind."""
        if self.stmt_fusion:
            return [
                self._build_fused_test(parent_a, parent_b, 'stmt_ab'),
                self._build_fused_test(parent_a, parent_b, 'stmt_ba'),
            ]
        return [
            self._build_fused_test(parent_a, parent_b, 'df_ab'),
            self._build_fused_test(parent_a, parent_b, 'df_ba'),
        ]


# ==========================================
# Clang Declaration Fusion Strategy
# ==========================================

class ClangDeclarationFusionStrategy(DeclarationFusion, ClangFusionStrategy):
    _GATE_ON_VISIBLE = False
    """
    Declaration fusion for C/C++: confuses *declarations* rather than
    *dataflow*. Unlike ClangFusionStrategy's dataflow/statement modes,
    which need a runtime value from one seed to actually reach and trigger
    a bug in the other, these bugs are triggered simply by declaring or
    instantiating the fused definition — no execution required, which
    makes this the more effective lever on clang's frontend/sema (name
    resolution, overload/template instantiation, class layout) where
    dataflow fusion offers comparatively little.

    Three primitives, mirroring the paper's "extensible declaration
    expressions" for C++ (base class lists, template parameters):

    - base_class:    make a class/struct in the host seed additionally
                      inherit from a class/struct declared in the donor
                      seed (`class Foo : public Bar { ... }` ->
                      `class Foo : public Bar, public <donor> { ... }`).
    - template_param: add a defaulted template parameter to a template
                      class/struct in the host, defaulting to a type
                      declared in the donor seed.
    - item_nest:      nest a whole struct/class/enum declaration from the
                      donor seed inside a namespace/class/function body
                      found in the host (same core primitive as Rust's
                      RustStructFusionStrategy, adapted to C++ syntax).

    Reuses ClangFusionStrategy's literal-aware statement splitter
    (_split_statements) and name-conflict resolution rather than
    reimplementing a C++ parser.
    """

    _CLASS_HEADER_RE = re.compile(
        r'(?P<template>template\s*<[^>]*>\s*)?'
        r'\b(?P<kind>class|struct)\s+(?P<name>[A-Za-z_]\w*)'
        r'(?P<bases>\s*:\s*[^{;]+)?'
        r'\s*\{'
    )

    def __init__(self, project_root="projects/clang", langs=None):
        super().__init__(project_root=project_root, langs=langs)

    # ── Declaration-site discovery ──────────────────────────────────

    @classmethod
    def _extract_type_names(cls, code: str):
        """name -> True if declared as a template (so any reference to it as
        a base class or default-template-argument needs `<...>` args)."""
        names: Dict[str, bool] = {}
        for m in cls._CLASS_HEADER_RE.finditer(code):
            name = m.group('name')
            if name in cls._C_KEYWORDS or name in cls._C_CONTROL_KW:
                continue
            names[name] = names.get(name, False) or bool(m.group('template'))
        # `template <class T, class S>` declares parameters, not types:
        # a default template argument of `= S` or a base class `S` from
        # there is "unknown type name 'S'".
        tparams = set()
        for tm in re.finditer(r'template\s*<([^>]*)>', code):
            tparams.update(re.findall(r'\b(?:class|typename)\s+([A-Za-z_]\w*)', tm.group(1)))
        for name in cls._C_TYPE_DEF_RE.findall(code):
            if name in cls._C_KEYWORDS or name in cls._C_CONTROL_KW or name in tparams:
                continue
            names.setdefault(name, False)
        for tp in tparams:
            names.pop(tp, None)
        return names

    @staticmethod
    def _donor_type_ref(name: str, is_template: bool) -> str:
        # A template needs args to be used as a base class or a type
        # argument (`Container` alone isn't a type, `Container<int>` is) —
        # otherwise every fusion that happens to pick a template donor
        # would deterministically fail with the same boring diagnostic.
        return f"{name}<int>" if is_template else name

    @classmethod
    def _donor_type_items(cls, code: str):
        """Top-level struct/class/enum declaration units from `code`,
        suitable for nesting whole into another seed's container."""
        items = []
        for stmt in cls._split_statements(code):
            head = stmt.lstrip()[:200]
            if re.match(r'(?:template\s*<[^>]*>\s*)?\b(?:struct|class|enum)\b', head):
                # _split_statements emits the closing '}' of a struct/class/
                # enum as the end of the unit but treats the mandatory
                # trailing ';' as its own separate (bare) statement — so a
                # unit lifted out on its own is missing it. Always ensured
                # here since nesting/nesting-adjacent code takes each item
                # out of that surrounding statement-list context.
                fixed = stmt if stmt.rstrip().endswith(';') else stmt.rstrip() + ';'
                items.append(fixed)
        return items

    @classmethod
    def has_injectable_declaration(cls, code: str) -> bool:
        """True if `code` has at least one struct/class/enum a donor could
        contribute — either as a base-class/template-default reference
        (_extract_type_names, which also picks up bare forward
        declarations) or as a whole nestable unit (_donor_type_items).
        Mirrors exactly what _build_declaration_fused checks before
        setting `applied`, so pre-analysis's cached has_declaration flag
        (core/dryrun.py) never drifts from what this strategy actually
        looks for."""
        return bool(cls._extract_type_names(code)) or bool(cls._donor_type_items(code))

    _C_VAR_DONOR_RE = re.compile(r'^\s*(struct|union)\s+([A-Za-z_]\w*)\s*(?::[^{]*)?\{', re.S)
    _C_SCALAR_MEMBER_RE = re.compile(
        r'^[ \t]*(?:const\s+)?(?:unsigned\s+|signed\s+)?(?:int|long|short|char|float|double|bool|_Bool|size_t)'
        r'[ \t]+([A-Za-z_]\w*)[ \t]*;', re.M)
    _C_FUNC_BODY_STMT_RE = re.compile(r'[A-Za-z_]\w*\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{')

    def _inject_variable(self, host_stmts: List[str], donor_item: str):
        """Host without a declaration of its own: a file-scope variable of
        the donor's struct/union and one member store in the host's first
        function — the host now depends on the donor's type layout. The
        donor's code is emitted first, so the type is complete there."""
        m = self._C_VAR_DONOR_RE.match(donor_item.lstrip())
        if not m or donor_item.lstrip().startswith('template'):
            return host_stmts, False
        key, name = m.group(1), m.group(2)
        var = f"ffl_{name[:16]}"
        mem = self._C_SCALAR_MEMBER_RE.search(donor_item)
        use = f"{var}.{mem.group(1)} = 1;" if mem else f"(void){var};"
        decl = f"static {key} {name} {var};  {self._tag('declaration')}"
        result = list(host_stmts)
        for idx, st in enumerate(result):
            fm = self._C_FUNC_BODY_STMT_RE.search(st)
            if not fm:
                continue
            head = st[:fm.start()]
            head = head[max(head.rfind(';'), head.rfind('}')) + 1:]
            if '=' in head or re.match(r'\s*(?:if|for|while|switch|do|else|catch)\b', head):
                continue
            at = fm.end()
            result[idx] = st[:at] + f"\n    {use}" + st[at:]
            result.insert(idx, decl)
            return result, True
        # No function body to use it in: the declaration alone.
        return [decl] + result, True

    def _direction_viable(self, host: Seed, donor: Seed) -> bool:
        """The donor must offer a declaration; the host either has one
        (base class / template argument / nesting slots) or any code at
        all (a variable of the donor's type). The both-sides gate left
        16–24% of pairs viable."""
        if not self._cached_has_declaration(donor):
            return False
        return self._cached_has_declaration(host) or bool((host.content or "").strip())

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        return self._direction_viable(parent_a, parent_b) or self._direction_viable(parent_b, parent_a)

    def _cached_has_declaration(self, seed: Seed) -> bool:
        """has_injectable_declaration(seed), memoized on the seed itself.

        The answer is a pure function of the seed's text, but the scan is
        two regex passes over the whole source and runs on every candidate
        pair — measured at 0.4 ms per iteration, ~3% of the fuzzing loop's
        Python time. --pre-analysis stores the same flag under
        `has_declaration`; this fills it in for the (many) seeds whose
        cached metadata predates that field."""
        meta = seed.metadata if seed.metadata is not None else {}
        if "has_declaration" not in meta:
            meta["has_declaration"] = self.has_injectable_declaration(seed.content)
            seed.metadata = meta
        return bool(meta["has_declaration"])

    # ── Primitive 1: base class list injection ──────────────────────

    def _inject_base_class(self, stmt: str, donor_name: str):
        matches = list(self._CLASS_HEADER_RE.finditer(stmt))
        if not matches:
            return stmt, False
        m = random.choice(matches)
        brace_pos = m.end() - 1  # index of the matched '{'
        if m.group('bases'):
            new_stmt = stmt[:brace_pos].rstrip() + f", public {donor_name} " + stmt[brace_pos:]
        else:
            new_stmt = stmt[:brace_pos].rstrip() + f" : public {donor_name} " + stmt[brace_pos:]
        new_stmt = self._tag_after(new_stmt, m.start(), 'declaration')
        return new_stmt, True

    # ── Primitive 2: template parameter injection ────────────────────

    def _inject_template_param(self, stmt: str, donor_name: str):
        matches = [m for m in self._CLASS_HEADER_RE.finditer(stmt) if m.group('template')]
        if not matches:
            return stmt, False
        m = random.choice(matches)
        tmpl = m.group('template')
        close_rel = tmpl.rfind('>')
        if close_rel == -1:
            return stmt, False
        insert_at = m.start('template') + close_rel
        new_param = f", typename _FflDeclT = {donor_name}"
        new_stmt = stmt[:insert_at] + new_param + stmt[insert_at:]
        new_stmt = self._tag_after(new_stmt, m.start('template'), 'declaration')
        return new_stmt, True

    # ── Primitive 3: item nesting ─────────────────────────────────────

    def _nest_declaration(self, host_stmts: List[str], donor_item: str):
        candidates = []
        for idx, s in enumerate(host_stmts):
            if self._C_BLOCK_HEAD_RE.match(s) and '{' in s:
                span = self._find_outermost_brace_body(s)
                if span:
                    candidates.append((idx, span))
        if not candidates:
            return host_stmts, False
        idx, (body_start, body_end) = random.choice(candidates)
        target = host_stmts[idx]
        tagged_item = self._tag_after(donor_item, 0, 'declaration')
        new_stmt = target[:body_end] + "\n" + tagged_item + "\n" + target[body_end:]
        result = list(host_stmts)
        result[idx] = new_stmt
        return result, True

    # ── Entry points ───────────────────────────────────────────────

    def _build_declaration_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
        host_code = host.content
        donor_code = donor.content
        if self.mutation:
            host_code = self.mut.mutate(host_code)
            donor_code = self.mut.mutate(donor_code)

        donor_code = self._resolve_name_conflicts(host_code, donor_code)

        donor_types = self._extract_type_names(donor_code)
        host_stmts = self._split_statements(host_code)

        # base_class/template_param emit C++-only syntax and force the result
        # to be compiled as C++. With --cpp off (e.g. --c alone), that would
        # smuggle C++ programs into a run the user restricted to C/Obj-C, so
        # only item_nest — a nested struct/enum declaration, valid in every
        # dialect — is available there.
        techniques = (['base_class', 'template_param', 'item_nest']
                      if self.cpp_enabled else ['item_nest'])
        technique = random.choice(techniques)
        applied = False

        if technique in ('base_class', 'template_param') and donor_types:
            donor_name, is_tmpl = random.choice(list(donor_types.items()))
            donor_ref = self._donor_type_ref(donor_name, is_tmpl)
            targets = list(range(len(host_stmts)))
            random.shuffle(targets)
            for idx in targets:
                if technique == 'base_class':
                    new_stmt, ok = self._inject_base_class(host_stmts[idx], donor_ref)
                else:
                    new_stmt, ok = self._inject_template_param(host_stmts[idx], donor_ref)
                if ok:
                    host_stmts[idx] = new_stmt
                    applied = True
                    break

        host_has_decl = self.has_injectable_declaration(host_code)
        if not applied and host_has_decl:
            donor_items = self._donor_type_items(donor_code)
            if donor_items:
                donor_item = random.choice(donor_items)
                host_stmts, applied = self._nest_declaration(host_stmts, donor_item)
                technique = 'item_nest'
        if not applied:
            donor_items = [it for it in self._donor_type_items(donor_code)
                           if self._C_VAR_DONOR_RE.match(it.lstrip())]
            if donor_items:
                host_stmts, applied = self._inject_variable(host_stmts, random.choice(donor_items))
                technique = 'variable' if applied else technique
            if not applied and host_has_decl:
                all_items = self._donor_type_items(donor_code)
                if all_items:
                    host_stmts, applied = self._nest_declaration(host_stmts, random.choice(all_items))
                    technique = 'item_nest'

        fused_host = '\n'.join(host_stmts)
        # Donor code goes FIRST: a base-class or default-template-argument
        # reference to a type needs that type already declared earlier in
        # the translation unit, same as any ordinary C++ forward-reference
        # rule. (For item_nest this duplicates the donor's declaration at
        # top level in addition to the nested copy — harmless, just extra
        # surface for redeclaration/ODR diagnostics.)
        fused = f"{donor_code}\n{fused_host}"

        # Base-class/template injection is C++-only syntax, so those two
        # techniques force a C++ result even from two C parents; item_nest
        # stays in whatever dialect the parents already were.
        ext, seed_type = self._result_lang(
            host.metadata, donor.metadata,
            cxx_required=(technique in ('base_class', 'template_param')),
        )
        fused = self._cxx_compat(fused, host.metadata, donor.metadata, seed_type)

        return Seed(content=fused, metadata={
            "parents": [host.id, donor.id],
            "type": seed_type,
            "extension": ext,
            "mode": f"decl_{technique}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({technique}, {direction})",
        })


class ClangStateFusionStrategy(StateFusion, ClangFusionStrategy):
    _GATE_ON_VISIBLE = False
    """
    State fusion for C/C++ (core/fusion/state_analysis.py): grafts one seed's
    continuation into the other's state at a profiled most complex state
    (`free()`/destructor call, an explicit cast, a try/catch boundary)
    instead of bridging a single value or interleaving whole statements by
    dependency graph. Complements ClangFusionStrategy's existing modes.
    """

    _INCLUDE_RE = re.compile(r'^[ \t]*#[ \t]*(?:include|import)\b.*$', re.MULTILINE)

    @classmethod
    def _extract_includes_and_body(cls, code: str):
        includes = cls._INCLUDE_RE.findall(code)
        body = cls._INCLUDE_RE.sub('', code)
        return body, includes

    def _state_prepare(self, host: Seed, donor: Seed):
        host_code, donor_code = host.content, donor.content
        if self.mutation:
            host_code = self.mut.mutate(host_code)
            donor_code = self.mut.mutate(donor_code)
        donor_code = self._resolve_name_conflicts(host_code, donor_code)
        # #include lines are hoisted: they belong to the preamble, and a
        # splice landing after them would otherwise leave the continuation's
        # identifiers unresolved.
        host_body, host_includes = self._extract_includes_and_body(host_code)
        donor_body, donor_includes = self._extract_includes_and_body(donor_code)
        includes = sorted({i.strip() for i in host_includes} | {i.strip() for i in donor_includes})
        _ext, seed_type = self._result_lang(host.metadata, donor.metadata)
        host_body = self._cxx_compat(host_body, host.metadata, donor.metadata, seed_type)
        donor_body = self._cxx_compat(donor_body, host.metadata, donor.metadata, seed_type)
        return host_body, donor_body, includes

    def _state_graft_donor(self, donor_body: str, donor_point) -> str:
        from core.fusion.state_analysis import truncate_to_balanced
        lines = donor_body.splitlines()
        start = (donor_point.line_idx + 1) if donor_point else 0
        return "\n".join(lines[:truncate_to_balanced(donor_body, start, "clang")])

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        ext, seed_type = self._result_lang(host.metadata, donor.metadata)
        return {"type": seed_type, "extension": ext}


class _CUDALangMixin:
    """`.cu` in, `.cu` out: CUDA sources are C++ already, so the C-to-C++
    spelling rewrite is a no-op and the child never becomes a .c file."""
    def _result_lang(self, meta_a, meta_b, cxx_required=False):
        return ".cu", "cuda"

    def _cxx_compat(self, code, meta_a, meta_b, seed_type):
        return code


class CUDAFusionStrategy(_CUDALangMixin, ClangFusionStrategy):
    LANGUAGE = "cuda"


class CUDADeclarationFusionStrategy(_CUDALangMixin, ClangDeclarationFusionStrategy):
    LANGUAGE = "cuda"


class CUDAStateFusionStrategy(_CUDALangMixin, ClangStateFusionStrategy):
    LANGUAGE = "cuda"
