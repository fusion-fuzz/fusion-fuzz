"""Fortran (flang, lfortran) fusion strategies."""

import random
import re
from typing import List, Dict, Tuple, Set

from core.fusion.mutation import BaseMutator
from core.fusion.base import (
    GenericDataflowStrategy, Seed, replace_word_occurrences, DeclarationFusion,
    StateFusion,
)


# ==========================================
# Flang / Fortran Specific Fusion Strategy
# ==========================================

class FlangFusionStrategy(GenericDataflowStrategy):
    """
    Flang (Fortran) fusion strategy. Same two modes as ClangFusionStrategy,
    adapted for Fortran's very different structure:

    - No braces — blocks are opened/closed by keyword pairs (IF...THEN /
      END IF, DO / END DO, SUBROUTINE ... / END SUBROUTINE, ...). Depth
      tracking here uses two counters instead of one: `udepth` (nesting of
      PROGRAM/MODULE/SUBROUTINE/FUNCTION/BLOCK DATA "program units") and
      `idepth` (nesting of inner control blocks — IF/DO/SELECT/...).
      Almost all Fortran source lives inside a program unit (unlike C,
      where bare top-level statements are common), so the granularity
      statement fusion actually interleaves is the *body* of the first
      program unit (udepth==1, idepth==0) — a nested IF/DO block or a
      second, CONTAINS-nested unit is kept atomic, exactly like a
      compound-statement block in the C/PHP splitters.

    - No unconditional "append a global declaration at file scope" trick
      for dataflow fusion's bridge variable — a bare statement after the
      last END is not valid Fortran (there is no such thing as top-level
      executable code outside any program unit). Instead the bridge
      assignment is inserted just before the outermost unit's closing END.

    - String literals use doubled-quote escaping ('' / "") instead of
      backslash escaping.
    """

    # Best-effort Fortran variable-declaration type extractor — a
    # heuristic, not a real parser, used only to bias --dataflow-type-
    # match's same-type preference. Matches `<type>[(kind)] :: name[, ...]`.
    _FORTRAN_VAR_DECL_RE = re.compile(
        r'\b(integer|real|double\s+precision|complex|logical|character)\b'
        r'\s*(\([^)]*\)|\*\d+)?\s*(?:,[^:]*)?::\s*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)',
        re.IGNORECASE,
    )

    LANGUAGE = "flang"

    def __init__(self, project_root="projects/flang",
                 lightweight: bool = False):
        super().__init__(mutator=BaseMutator(), lightweight=lightweight)
        self.project_root = project_root
        self.mutation = True
        self.stmt_fusion = False
        self.dataflow_fusion = True
        self.all_fusion = False
        # same-declared-type pair 90% of the time (falling back to random
        # when no match exists), and pick purely at random the other 10%.
        # Off by default — behavior is unchanged from before this flag existed.

    def _lightweight_vars(self, code: str) -> List[str]:
        """On-the-fly declared-name scan instead of parse-time
        dataflow1/dataflow2 metadata."""
        names = []
        for m in self._FORTRAN_VAR_DECL_RE.finditer(code):
            for name in m.group(3).split(','):
                name = re.split(r'[\s(]', name.strip(), 1)[0]
                if name:
                    names.append(name)
        return names

    def _lightweight_replace(self, code: str, var: str, bridge: str) -> str:
        return self._replace_random_occurrence_word(code, var, bridge)

    # ── Shared lexical helpers ──────────────────────────────────────

    @staticmethod
    def _strip_comment(line: str) -> str:
        """Strip a trailing '! comment', respecting string literals with
        Fortran's doubled-quote escaping ('' inside '...', "" inside "...")."""
        in_sq = in_dq = False
        i, n = 0, len(line)
        while i < n:
            ch = line[i]
            if in_sq:
                if ch == "'":
                    if i + 1 < n and line[i + 1] == "'":
                        i += 2
                        continue
                    in_sq = False
                i += 1
                continue
            if in_dq:
                if ch == '"':
                    if i + 1 < n and line[i + 1] == '"':
                        i += 2
                        continue
                    in_dq = False
                i += 1
                continue
            if ch == "'":
                in_sq = True
                i += 1
                continue
            if ch == '"':
                in_dq = True
                i += 1
                continue
            if ch == '!':
                return line[:i]
            i += 1
        return line

    @classmethod
    def _join_continuations(cls, code: str) -> List[str]:
        """Merge free-form continuation lines (trailing '&', outside strings
        and comments) into logical lines — each returned entry may itself
        contain embedded '\\n' for a multi-physical-line statement, original
        text preserved."""
        physical = code.split('\n')
        logical: List[str] = []
        buf: List[str] = []
        in_sq = in_dq = False
        for line in physical:
            j, ll = 0, len(line)
            code_end = ll
            local_sq, local_dq = in_sq, in_dq
            while j < ll:
                c = line[j]
                if local_sq:
                    if c == "'":
                        if j + 1 < ll and line[j + 1] == "'":
                            j += 2
                            continue
                        local_sq = False
                    j += 1
                    continue
                if local_dq:
                    if c == '"':
                        if j + 1 < ll and line[j + 1] == '"':
                            j += 2
                            continue
                        local_dq = False
                    j += 1
                    continue
                if c == "'":
                    local_sq = True
                    j += 1
                    continue
                if c == '"':
                    local_dq = True
                    j += 1
                    continue
                if c == '!':
                    code_end = j
                    break
                j += 1
            in_sq, in_dq = local_sq, local_dq
            code_part = line[:code_end]
            is_cont = (not in_sq and not in_dq) and code_part.rstrip().endswith('&')
            buf.append(line)
            if is_cont:
                continue
            logical.append('\n'.join(buf))
            buf = []
        if buf:
            logical.append('\n'.join(buf))
        return logical

    # ── Statement Fusion helpers ──────────────────────────────────

    _KEYWORDS = frozenset(w.upper() for w in (
        "program", "end", "module", "submodule", "subroutine", "function",
        "use", "only", "implicit", "none", "integer", "real", "logical",
        "character", "complex", "double", "precision", "type", "class",
        "dimension", "allocatable", "pointer", "target", "intent", "in",
        "out", "inout", "optional", "parameter", "save", "public",
        "private", "protected", "value", "external", "intrinsic",
        "recursive", "pure", "elemental", "impure", "result", "contains",
        "interface", "generic", "operator", "assignment", "if", "then",
        "else", "elseif", "endif", "do", "while", "concurrent", "enddo",
        "exit", "cycle", "select", "case", "selecttype", "default",
        "where", "elsewhere", "endwhere", "forall", "endforall",
        "associate", "endassociate", "block", "endblock", "critical",
        "endcritical", "goto", "continue", "stop", "errorstop", "return",
        "call", "allocate", "deallocate", "nullify", "read", "write",
        "print", "format", "open", "close", "inquire", "rewind",
        "backspace", "endfile", "common", "equivalence", "data",
        "namelist", "entry", "procedure", "abstract", "deferred", "nopass",
        "pass", "bind", "import", "enum", "enumerator", "sequence",
        "volatile", "asynchronous", "codimension", "contiguous", "errmsg",
        "mold", "source", "sync", "lock", "unlock", "team", "event",
        "images", "kind", "len", "blockdata", "final", "extends",
    ))

    _VAR_ASSIGN_RE = re.compile(r'^\s*([A-Za-z_]\w*)\s*=(?!=)')
    _DECL_RE = re.compile(
        r'^\s*(?:integer|real|logical|character|complex|double\s*precision'
        r'|type\s*\(|class\s*\()[^:]*::\s*(.+)$',
        re.IGNORECASE,
    )
    _DECL_NAME_RE = re.compile(r'([A-Za-z_]\w*)')
    _UNIT_NAME_RE = re.compile(
        r'^\s*(?:[A-Za-z_][\w()*,: \t]*?\s+)?(?:program|module|submodule|subroutine|function)\s+([A-Za-z_]\w*)',
        re.IGNORECASE,
    )
    _CALL_RE = re.compile(r'\bcall\s+([A-Za-z_]\w*)', re.IGNORECASE)
    _IDENT_RE = re.compile(r'\b([A-Za-z_]\w*)\b')
    _NORM_STR = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"")
    _NORM_NUM = re.compile(r'\b\d+\.?\d*(?:[eEdD][+-]?\d+)?\b')

    _UNIT_OPEN_RE = re.compile(
        r'^(?:[A-Za-z_][\w()*,: \t]*?\s+)?(program|module|submodule|subroutine|function|block\s*data)\b',
        re.IGNORECASE,
    )
    # A block opener only counts when it really requires a matching END.
    # `DO 10 I=1,N` (labelled, terminated by the label), `FORALL (...) stmt`
    # and `TYPE IS (...)` / `CLASS IS (...)` inside a SELECT TYPE are
    # single statements, not blocks: counting them as openers desynchronises
    # every depth-based scan below (unit splitting most of all).
    _INNER_OPEN_RE = re.compile(
        r'^(if\s*\(.*\)\s*then\s*$|do(?!\s+\d)\b|select\s*(?:case|type)\b'
        r'|where\s*\(.*\)\s*$|forall\s*\(.*\)\s*$'
        r'|type(?!\s*\()(?!\s+is\b)(?:\s*,|\s*::|\s|$)'
        r'|interface\b|associate\s*\(|block(?!\s*data)\b|critical\b'
        r'|enum\b|change\s+team\b)',
        re.IGNORECASE,
    )
    _INNER_CLOSE_RE = re.compile(
        r'^end\s*(if|do|select|where|forall|type|interface|associate|block|critical|enum|team)\b',
        re.IGNORECASE,
    )
    _UNIT_CLOSE_RE = re.compile(r'^end\b', re.IGNORECASE)

    @classmethod
    def _classify(cls, code_line: str):
        """Classify a (comment-stripped) line as one of:
        'inner_close', 'unit_close', 'inner_open', 'unit_open', or None."""
        if not code_line:
            return None
        if cls._INNER_CLOSE_RE.match(code_line):
            return 'inner_close'
        if cls._UNIT_CLOSE_RE.match(code_line):
            return 'unit_close'
        if cls._INNER_OPEN_RE.match(code_line):
            return 'inner_open'
        if cls._UNIT_OPEN_RE.match(code_line):
            return 'unit_open'
        return None

    @classmethod
    def _split_statements(cls, code: str) -> List[str]:
        """Split Fortran source into statement units. Each program-unit
        header/footer (PROGRAM/SUBROUTINE/.../END ...) and each ordinary
        body line directly inside a unit (at any unit-nesting depth, e.g.
        a CONTAINS-nested internal subroutine too) becomes its own
        standalone statement; nested control-flow blocks (IF/DO/SELECT/...)
        are kept atomic as a single multi-line unit, mirroring how the
        C/PHP splitters treat compound-statement bodies."""
        logical_lines = cls._join_continuations(code)
        statements: List[str] = []
        current: List[str] = []
        udepth = 0
        idepth = 0

        def flush():
            nonlocal current
            stmt = '\n'.join(current).strip()
            if stmt:
                statements.append(stmt)
            current = []

        for logical in logical_lines:
            first_phys = logical.split('\n', 1)[0]
            code_part = cls._strip_comment(first_phys).strip()
            kind = cls._classify(code_part)

            if kind == 'inner_close':
                # Closing line belongs to whatever inner block has been
                # accumulating in `current` since its matching inner_open —
                # append it there, and once idepth bottoms out the whole
                # nested block (open line through close line) flushes as
                # ONE atomic statement.
                current.append(logical)
                idepth = max(idepth - 1, 0)
                if idepth == 0:
                    flush()
                continue

            if kind == 'unit_close':
                # A program-unit header (PROGRAM/SUBROUTINE/...) is emitted
                # as its own standalone statement below (in 'unit_open'), so
                # its closing END line must also stand alone — never glue it
                # onto whatever inner block happened to flush last.
                if current:
                    flush()
                udepth = max(udepth - 1, 0)
                statements.append(logical)
                continue

            if kind == 'unit_open':
                if current:
                    flush()
                statements.append(logical)
                udepth += 1
                continue

            if kind == 'inner_open':
                current.append(logical)
                idepth += 1
                continue

            # ordinary line
            if udepth >= 1 and idepth == 0:
                if current:
                    flush()
                if logical.strip():
                    statements.append(logical)
            else:
                current.append(logical)

        flush()
        return statements

    def _stmt_defines_uses(self, stmt: str):
        """Return (defines, unit_defines, uses) for a statement unit.
        `unit_defines` (PROGRAM/MODULE/SUBROUTINE/FUNCTION names) is the
        subset eligible for cross-seed dependency edges — plain variable
        assignments/declarations stay seed-local."""
        first_line = self._strip_comment(stmt.split('\n', 1)[0])

        unit_defines = set()
        m = self._UNIT_NAME_RE.match(first_line)
        if m:
            unit_defines.add(m.group(1).upper())

        var_defines = set()
        m = self._VAR_ASSIGN_RE.match(first_line)
        if m and m.group(1).upper() not in self._KEYWORDS:
            var_defines.add(m.group(1).upper())
        m = self._DECL_RE.match(first_line)
        if m:
            for part in m.group(1).split(','):
                nm = self._DECL_NAME_RE.match(part.strip())
                if nm and nm.group(1).upper() not in self._KEYWORDS:
                    var_defines.add(nm.group(1).upper())

        uses = {t.upper() for t in self._IDENT_RE.findall(stmt) if t.upper() not in self._KEYWORDS}

        return (var_defines | unit_defines), unit_defines, uses

    def _normalize_stmt(self, stmt: str) -> str:
        s = self._NORM_STR.sub("'_'", stmt)
        s = self._NORM_NUM.sub('0', s)
        s = self._IDENT_RE.sub(
            lambda m: m.group(0) if m.group(0).upper() in self._KEYWORDS else '_', s)
        return s

    @staticmethod
    def _token_similarity(norm_a: str, norm_b: str) -> float:
        toks_a = set(norm_a.split())
        toks_b = set(norm_b.split())
        if not toks_a and not toks_b:
            return 1.0
        union = toks_a | toks_b
        return len(toks_a & toks_b) / len(union) if union else 0.0

    @classmethod
    def _unit_order_chain(cls, stmts: List[str]) -> List[Tuple[int, int]]:
        """Return (i, j) pairs meaning "statement i must come after
        statement j" for consecutive entries that lie inside the same
        still-open program unit (from its header line through its footer,
        inclusive). Def/use edges alone don't keep a unit's body attached
        to its own header/footer — e.g. a SUBROUTINE's local variable
        declarations don't "use" the subroutine's name — so without this,
        topological sort is free to scatter a unit's body outside its own
        header/footer entirely. This forces the original relative order to
        be preserved for anything still inside an open unit."""
        pairs = []
        depth = 0
        prev_in_unit = None
        for i, s in enumerate(stmts):
            first = cls._strip_comment(s.split('\n', 1)[0]).strip()
            kind = cls._classify(first)
            if kind == 'unit_open':
                if depth > 0 and prev_in_unit is not None:
                    pairs.append((i, prev_in_unit))
                depth += 1
                prev_in_unit = i
                continue
            if kind == 'unit_close':
                if prev_in_unit is not None:
                    pairs.append((i, prev_in_unit))
                depth = max(depth - 1, 0)
                prev_in_unit = i if depth > 0 else None
                continue
            if depth > 0:
                if prev_in_unit is not None:
                    pairs.append((i, prev_in_unit))
                prev_in_unit = i
        return pairs

    def _dependency_graph_interleave(self, stmts_a: List[str], stmts_b: List[str]) -> List[str]:
        tagged = [(s, 'a') for s in stmts_a] + [(s, 'b') for s in stmts_b]
        n = len(tagged)
        if n == 0:
            return []

        info = []
        for stmt, origin in tagged:
            defines, unit_defines, uses = self._stmt_defines_uses(stmt)
            info.append({
                'stmt': stmt, 'origin': origin, 'defines': defines,
                'unit_defines': unit_defines, 'uses': uses,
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
                    elif name in info[di]['unit_defines']:
                        deps[j].add(di)

        # Keep each seed's own program-unit bodies attached to their own
        # header/footer (see _unit_order_chain).
        offset_b = len(stmts_a)
        for i, j in self._unit_order_chain(stmts_a):
            deps[i].add(j)
        for i, j in self._unit_order_chain(stmts_b):
            deps[offset_b + i].add(offset_b + j)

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

    def _replace_random_occurrence_word(self, s: str, old: str, new: str) -> str:
        """Word-boundary-safe, case-insensitive replacement (Fortran is
        case-insensitive, so 'X' and 'x' are the same identifier). Delegates
        to the shared replace_word_occurrences for the actual weighted-
        occurrence-count replacement."""
        return replace_word_occurrences(s, old, new, ignorecase=True)

    def _stmt_cross_replace_variable(self, code: str, vars_a: List[str], vars_b: List[str]) -> str:
        if not vars_a or not vars_b:
            return code
        var_b = random.choice(vars_b)
        var_a = random.choice(vars_a)
        if var_a.upper() == var_b.upper():
            return code
        return self._replace_random_occurrence_word(code, var_b, var_a)

    def _find_body_span(self, stmt: str):
        """For one atomic statement unit (e.g. a whole IF/DO block or a
        whole program unit), return (body_start_line, body_end_line) index
        range (exclusive of the header/footer lines) — or None."""
        logical_lines = self._join_continuations(stmt)
        if len(logical_lines) < 2:
            return None
        first = self._strip_comment(logical_lines[0].split('\n', 1)[0]).strip()
        if self._classify(first) not in ('unit_open', 'inner_open'):
            return None
        depth = 1
        for i in range(1, len(logical_lines)):
            code_part = self._strip_comment(logical_lines[i].split('\n', 1)[0]).strip()
            kind = self._classify(code_part)
            if kind in ('unit_open', 'inner_open'):
                depth += 1
            elif kind in ('unit_close', 'inner_close'):
                depth -= 1
                if depth == 0:
                    if i - 1 < 1:
                        return None
                    return (1, i, logical_lines)
        return None

    # Program-unit headers (PROGRAM/SUBROUTINE/...) are always standalone
    # single-line statements now (see _split_statements), never a multi-line
    # atomic block — only inner control-flow blocks can be injection targets.
    _BLOCK_HEAD_RE = re.compile(
        r'^(if\s*\(.*\)\s*then\s*$|do\b|select\s*(?:case|type)\b'
        r'|where\s*\(.*\)\s*$|forall\b.*$)',
        re.IGNORECASE,
    )

    def _inject_into_block(self, stmts: List[str]) -> List[str]:
        candidates = []
        atomic = []
        for idx, s in enumerate(stmts):
            first = self._strip_comment(s.split('\n', 1)[0]).strip()
            if self._BLOCK_HEAD_RE.match(first):
                span = self._find_body_span(s)
                if span:
                    start, end, lines = span
                    body = '\n'.join(lines[start:end])
                    if len(body.strip()) > 5:
                        candidates.append((idx, start, end, lines))
            elif s.strip() and self._classify(first) not in ('unit_open', 'unit_close'):
                # A lone PROGRAM/SUBROUTINE/... header or its END footer is
                # never a valid donor — injecting one into an unrelated
                # block would open/close a program unit boundary in the
                # middle of that block, breaking the balanced nesting that
                # the rest of the seed (and its own real header/footer)
                # depends on.
                atomic.append((idx, s))

        if not candidates or not atomic:
            return stmts

        target_idx, body_start, body_end, lines = random.choice(candidates)

        donors = [(i, s) for i, s in atomic if i != target_idx]
        if not donors:
            return stmts
        n_inject = min(random.randint(1, 3), len(donors))
        chosen = random.sample(donors, n_inject)
        inject_stmts = [s for _, s in chosen]

        indent = "  "
        for ln in lines[body_start:body_end]:
            stripped = ln.lstrip()
            if stripped:
                indent = ln[:len(ln) - len(stripped)]
                break

        insert_pos = random.randint(body_start, body_end)
        injected = [indent + s.strip() for s in inject_stmts]
        new_lines = lines[:insert_pos] + injected + lines[insert_pos:]

        result = list(stmts)
        result[target_idx] = '\n'.join(new_lines)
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

    # ── Dataflow fusion: insert before the outermost unit's END ──────


    # ── Dataflow fusion: carry A's declaration over with A's name ───

    def _dataflow_replace(self, code: str, old: str, new: str) -> str:
        """Replace one occurrence of `old`, matching case-insensitively:
        Fortran folds case, so a name declared `Count` is the same entity
        as `COUNT` two lines down, and a case-sensitive scan would miss
        most of its uses."""
        def _is_use(m):
            ls = code.rfind('\n', 0, m.start()) + 1
            line = code[ls:code.find('\n', m.start()) if code.find('\n', m.start()) != -1 else len(code)]
            st = line.strip()
            if not st or st.startswith('!') or st.startswith('#'):
                return False              # comment, directive, preprocessor
            if '!' in code[ls:m.start()]:
                return False              # inside a trailing comment
            first = re.split(r'[^A-Za-z]', st, 1)[0].lower()
            # A declaration (`integer i, j, k`, `real(real64) :: x`) is
            # not a use: renaming it leaves every use undeclared
            # ("Variable 'k' is not declared"). Nor is a unit header:
            # `subroutine X1(n)` renamed its dummy argument and left the
            # body's declaration behind ("No explicit type declared for
            # 'n'", 8% of flang's real-edge dataflow failures).
            if re.match(r'(?:(?:pure|elemental|recursive|impure|module)\s+)*(?:subroutine|function|program|entry|end)\b', st, re.I):
                return False
            if re.match(r'(?:integer|real|logical|character|complex|type\s*\(|class\s*\(|double)[^\n]*\bfunction\b', st, re.I):
                return False                  # typed function header
            return first not in self._DECL_FIRST
        matches = [m for m in re.finditer(
            rf'(?<!\w){re.escape(old)}(?!\w)', code, re.IGNORECASE) if _is_use(m)]
        if not matches:
            return code
        m = random.choice(matches)
        return code[:m.start()] + new + code[m.end():]

    def _intrinsic_decls(self, code: str) -> Dict[str, str]:
        """name -> a declaration statement for it, for every variable
        `code` declares with an *intrinsic* type.

        Derived types are deliberately excluded: their definition lives in
        the donor's own program unit and is not visible from the unit the
        name is being spliced into, so carrying such a declaration over
        would only trade one error for another."""
        decls: Dict[str, str] = {}
        for m in self._FORTRAN_VAR_DECL_RE.finditer(code):
            base = re.sub(r'\s+', ' ', m.group(1).strip())
            kind = (m.group(2) or '').strip()
            for name in m.group(3).split(','):
                name = re.split(r'[\s(]', name.strip(), 1)[0]
                if name:
                    decls[name] = f"  {base}{kind} :: {name}"
        return decls

    def rename_across(self, code_a: str, code_b: str,
                      names_a=None, names_b=None):
        """Connect the two seeds by giving one of B's variables a name — and
        a declared type — taken from A.

        The base implementation just renames an occurrence in B to a name
        from A. In C or PHP the fused halves share one scope, so that name
        resolves; Fortran keeps A and B as separate program units, so the
        spliced name is simply undeclared in B ("No explicit type declared
        for 'x'" was the single largest source of invalid children here).
        Copying A's declaration of the name into the *same* unit of B both
        makes the child legal and is what actually crosses the two seeds:
        B's expression now runs against A's declared type."""
        decls_a = self._intrinsic_decls(code_a)
        units_b, ok = self._split_top_level(code_b)
        if not decls_a or not ok:
            return super().rename_across(code_a, code_b, names_a, names_b)

        idx = next((i for i, (k, _) in enumerate(units_b) if k == 'program'), None)
        if idx is None:
            idx = next((i for i, (k, _) in enumerate(units_b) if k == 'subprogram'), None)
        if idx is None:
            return super().rename_across(code_a, code_b, names_a, names_b)

        unit = self._decompose_unit(units_b[idx][1])
        declared_b = sorted(self._declared_names(unit["decls"]))
        if not unit["execs"] or not declared_b:
            return super().rename_across(code_a, code_b, names_a, names_b)

        var_a = random.choice(sorted(decls_a))
        var_b = random.choice(declared_b)
        # Same declared type when one exists (`integer :: n` for
        # `integer :: k`): "No intrinsic or user-defined ASSIGNMENT(=)
        # matches operand types" and "Actual argument has bad type" were
        # 19 of 146 real-edge flang dataflow failures. 10% untyped.
        decls_b = self._intrinsic_decls('\n'.join(unit["decls"]))
        def _ty(d):
            return re.sub(r'\s+', '', d.split('::')[0].strip().lower())
        if random.random() < 0.9:
            pairs = [(a, b) for a in sorted(decls_a) for b in declared_b
                     if a.upper() != b.upper() and b in decls_b and _ty(decls_a[a]) == _ty(decls_b[b])]
            if pairs:
                var_a, var_b = random.choice(pairs)
        if var_a.upper() == var_b.upper():
            return code_a, code_b

        exec_text = '\n'.join(unit["execs"])
        renamed = self._dataflow_replace(exec_text, var_b, var_a)
        if renamed == exec_text:
            return code_a, code_b
        renamed = self._tag_renamed_lines(exec_text, renamed)

        new_decls = list(unit["decls"])
        if var_a.upper() not in {n.upper() for n in declared_b}:
            new_decls.append(decls_a[var_a])
            # A's declaration may name a kind from an intrinsic module
            # (`real(real64)`, `integer(c_int)`): the copy needs that
            # module too ("Variable 'real64' is not declared", 15% of
            # lfortran's dataflow failures). `use` precedes `implicit`.
            for kind in re.findall(r'\(\s*(?:kind\s*=\s*)?([A-Za-z_]\w*)\s*\)', decls_a[var_a]):
                mod = self._KIND_MODULES.get(kind.lower())
                if mod and not re.search(r'(?im)^\s*use\b.*\b' + re.escape(mod) + r'\b', '\n'.join(new_decls)):
                    new_decls.insert(0, f"  use, intrinsic :: {mod}, only: {kind}")

        parts = ([unit["header"]] + new_decls + renamed.split('\n')
                 + unit["tail"] + [unit["footer"]])
        units_b[idx] = (units_b[idx][0],
                        '\n'.join(p for p in parts if p is not None))
        return code_a, '\n'.join(t for _, t in units_b)

    # ── Program-unit structure ────────────────────────────────────
    #
    # Fortran has no braces: a file is a flat sequence of program units
    # (PROGRAM / MODULE / SUBMODULE / SUBROUTINE / FUNCTION / BLOCK DATA),
    # and the language enforces two rules that plain `code_a + code_b`
    # concatenation violates on almost every pair:
    #
    #   1. "A source file cannot contain more than one main program" —
    #      both sides of a fusion normally have one (an explicit PROGRAM
    #      unit, or a bare specification+execution part with no header,
    #      which *is* a main program).
    #   2. A MODULE must precede any unit that USEs it.
    #
    # Splitting both sides into units lets the donor's main program be
    # demoted to an ordinary SUBROUTINE and every module be hoisted, which
    # is what makes a fused Fortran file compile at all.

    _KIND_MODULES = {k: 'iso_fortran_env' for k in ('int8', 'int16', 'int32', 'int64', 'real32', 'real64', 'real128')}
    _KIND_MODULES.update({k: 'iso_c_binding' for k in (
        'c_int', 'c_short', 'c_long', 'c_long_long', 'c_size_t', 'c_int8_t', 'c_int16_t', 'c_int32_t', 'c_int64_t',
        'c_float', 'c_double', 'c_long_double', 'c_bool', 'c_char', 'c_ptr', 'c_funptr')})

    _MODULE_HEAD_RE = re.compile(r'^(module|submodule)\b', re.IGNORECASE)
    _PROGRAM_HEAD_RE = re.compile(r'^program\b', re.IGNORECASE)
    _SUBPROGRAM_KW_RE = re.compile(r'\b(subroutine|function)\b', re.IGNORECASE)
    _BLOCKDATA_HEAD_RE = re.compile(r'^block\s*data\b', re.IGNORECASE)
    _CONTAINS_RE = re.compile(r'^contains\s*$', re.IGNORECASE)
    _PREPROC_RE = re.compile(r'^\s*#')

    #: First token of a statement that belongs to a unit's *specification*
    #: part. Anything else starts the execution part.
    _DECL_FIRST = frozenset((
        "use", "import", "implicit", "integer", "real", "double", "complex",
        "logical", "character", "type", "class", "parameter", "dimension",
        "allocatable", "pointer", "target", "external", "intrinsic",
        "common", "equivalence", "data", "namelist", "public", "private",
        "protected", "optional", "intent", "save", "volatile",
        "asynchronous", "bind", "value", "sequence", "interface",
        "abstract", "enum", "procedure", "format", "entry", "generic",
        "contiguous", "codimension", "automatic", "static", "end",
    ))

    @classmethod
    def _unit_kind(cls, first_line: str) -> str:
        """'module' | 'program' | 'subprogram' for a unit header line.

        The SUBROUTINE/FUNCTION test comes first on purpose: a separate
        module procedure is spelled `MODULE FUNCTION f(...)`, which starts
        with `module` but is a subprogram, not a module."""
        low = first_line.strip().lower()
        if cls._SUBPROGRAM_KW_RE.search(low):
            return 'subprogram'
        if cls._MODULE_HEAD_RE.match(low):
            return 'module'
        if cls._PROGRAM_HEAD_RE.match(low):
            return 'program'
        if cls._BLOCKDATA_HEAD_RE.match(low):
            return 'subprogram'
        return 'subprogram'

    @classmethod
    def _split_top_level(cls, code: str):
        """Split a file into top-level program units.

        Returns ([(kind, text)], ok) with kind in
        {'module', 'program', 'subprogram', 'loose'}; 'loose' is
        comments/preprocessor lines between units. A header-less
        specification+execution part is reported as 'program' — that is
        exactly what Fortran calls it. `ok` is False when the depth scan
        didn't balance, in which case callers must fall back to leaving
        the text alone rather than rearranging a mis-parsed file."""
        logical = cls._join_continuations(code)
        units, cur = [], []
        cur_kind = None
        udepth = idepth = 0
        ok = True

        def flush(kind):
            nonlocal cur, cur_kind
            if cur:
                units.append((kind, '\n'.join(cur)))
            cur, cur_kind = [], None

        for ll in logical:
            first = cls._strip_comment(ll.split('\n', 1)[0]).strip()
            kind = cls._classify(first)

            if idepth > 0:
                cur.append(ll)
                if kind == 'inner_open':
                    idepth += 1
                elif kind == 'inner_close':
                    idepth -= 1
                continue

            if udepth == 0:
                if kind == 'unit_open':
                    if cur:
                        # Executable/spec text before this header is a
                        # header-less main program only if it is more than
                        # blank lines and comments.
                        flush('program' if cls._is_code_block('\n'.join(cur)) else 'loose')
                    cur = [ll]
                    cur_kind = cls._unit_kind(first)
                    udepth = 1
                elif kind == 'unit_close':
                    # Terminates a header-less main program.
                    cur.append(ll)
                    flush('program' if cls._is_code_block('\n'.join(cur)) else 'loose')
                elif kind == 'inner_close':
                    ok = False
                    cur.append(ll)
                else:
                    if kind == 'inner_open':
                        idepth += 1
                    cur.append(ll)
                continue

            cur.append(ll)
            if kind == 'unit_open':
                udepth += 1
            elif kind == 'unit_close':
                udepth -= 1
                if udepth == 0:
                    flush(cur_kind or 'subprogram')
            elif kind == 'inner_open':
                idepth += 1

        if cur:
            flush(cur_kind or ('program' if cls._is_code_block('\n'.join(cur)) else 'loose'))
        if udepth != 0 or idepth != 0:
            ok = False
        return units, ok

    @classmethod
    def _is_code_block(cls, text: str) -> bool:
        """True when `text` holds a real statement (not just blank lines,
        `!` comments and preprocessor directives)."""
        for line in text.split('\n'):
            if cls._PREPROC_RE.match(line):
                continue
            if cls._strip_comment(line).strip():
                return True
        return False

    @classmethod
    def _demote_main(cls, text: str, new_name: str) -> str:
        """Turn a main program into `SUBROUTINE new_name ... END SUBROUTINE`.

        Handles both spellings: an explicit `PROGRAM p` header (rewritten
        in place) and a header-less main program (wrapped)."""
        lines = text.split('\n')
        head_idx = next((i for i, ln in enumerate(lines)
                         if cls._strip_comment(ln).strip()), None)
        has_header = (head_idx is not None
                      and cls._PROGRAM_HEAD_RE.match(cls._strip_comment(lines[head_idx]).strip()))

        end_idx = None
        for i in range(len(lines) - 1, -1, -1):
            stripped = cls._strip_comment(lines[i]).strip()
            if not stripped:
                continue
            if cls._UNIT_CLOSE_RE.match(stripped) and not cls._INNER_CLOSE_RE.match(stripped):
                end_idx = i
            break

        out = list(lines)
        if end_idx is not None:
            indent = out[end_idx][:len(out[end_idx]) - len(out[end_idx].lstrip())]
            out[end_idx] = f"{indent}end subroutine {new_name}"
        else:
            out.append(f"end subroutine {new_name}")

        if has_header:
            indent = out[head_idx][:len(out[head_idx]) - len(out[head_idx].lstrip())]
            out[head_idx] = f"{indent}subroutine {new_name}"
        else:
            out.insert(0, f"subroutine {new_name}")
        return '\n'.join(out)

    @classmethod
    def _insert_call_before_end(cls, text: str, callee: str) -> str:
        """Add `CALL callee` at the end of a unit's execution part — just
        before its CONTAINS (if any), otherwise before its END."""
        lines = text.split('\n')
        stop = len(lines)
        depth = 0
        for i, ln in enumerate(lines):
            stripped = cls._strip_comment(ln).strip()
            if not stripped:
                continue
            kind = cls._classify(stripped)
            if kind == 'inner_open':
                depth += 1
            elif kind == 'inner_close':
                depth = max(depth - 1, 0)
            elif depth == 0 and cls._CONTAINS_RE.match(stripped):
                stop = i
                break
        else:
            for i in range(len(lines) - 1, -1, -1):
                stripped = cls._strip_comment(lines[i]).strip()
                if not stripped:
                    continue
                if cls._UNIT_CLOSE_RE.match(stripped) and not cls._INNER_CLOSE_RE.match(stripped):
                    stop = i
                break
        return '\n'.join(lines[:stop] + [f"  call {callee}"] + lines[stop:])

    #: Base name given to a donor main program that had to be demoted so
    #: the fused file keeps exactly one main program.
    DONOR_MAIN_NAME = "ffl_donor_main"

    @classmethod
    def _unique_donor_name(cls, *codes: str) -> str:
        """A demoted-main name not already taken. Fusion chains feed one
        fused child back in as the next host, so a fixed name would collide
        with the subroutine the previous link in the chain created."""
        taken = ' '.join(codes).lower()
        name = cls.DONOR_MAIN_NAME
        n = 2
        while re.search(rf'(?<!\w){name}(?!\w)', taken):
            name = f"{cls.DONOR_MAIN_NAME}{n}"
            n += 1
        return name

    def _concat_units(self, code_a: str, code_b: str) -> str:
        """Concatenate two Fortran sources as one legal compilation unit:
        at most one main program survives (the donor's is demoted to a
        subroutine and called from the host's), and every MODULE is
        hoisted ahead of the units that might USE it."""
        units_a, ok_a = self._split_top_level(code_a)
        units_b, ok_b = self._split_top_level(code_b)
        if not (ok_a and ok_b):
            return f"{code_a}\n{code_b}"

        a_main = next((i for i, (k, _) in enumerate(units_a) if k == 'program'), None)
        b_main = next((i for i, (k, _) in enumerate(units_b) if k == 'program'), None)

        if a_main is not None and b_main is not None:
            name = self._unique_donor_name(code_a, code_b)
            units_b[b_main] = ('subprogram', self._demote_main(units_b[b_main][1], name))
            if random.random() < 0.5:
                units_a[a_main] = ('program',
                                   self._insert_call_before_end(units_a[a_main][1], name))

        mods = [t for k, t in units_a if k == 'module'] + [t for k, t in units_b if k == 'module']
        rest = [t for k, t in units_a if k != 'module'] + [t for k, t in units_b if k != 'module']
        return '\n'.join(mods + rest)


    # ── Top-level name-conflict resolution ────────────────────────
    # ── Unit-body decomposition (spec part / execution part) ───────

    _FIRST_TOKEN_RE = re.compile(r'^([A-Za-z_]\w*)')
    _DECL_NAMES_RE = re.compile(r'::\s*(.+)$')

    @classmethod
    def _group_statements(cls, logical_lines: List[str]) -> List[str]:
        """Group logical lines into statements, keeping a nested block
        (IF/DO/SELECT/TYPE/INTERFACE/...) atomic as one entry — the same
        rule _split_statements uses, but applied to a bare unit body that
        has already had its header and footer removed."""
        out: List[str] = []
        cur: List[str] = []
        idepth = 0
        for ll in logical_lines:
            first = cls._strip_comment(ll.split('\n', 1)[0]).strip()
            kind = cls._classify(first)
            if idepth > 0:
                cur.append(ll)
                if kind == 'inner_open':
                    idepth += 1
                elif kind == 'inner_close':
                    idepth -= 1
                    if idepth == 0:
                        out.append('\n'.join(cur))
                        cur = []
                continue
            if kind == 'inner_open':
                cur = [ll]
                idepth = 1
            else:
                out.append(ll)
        if cur:
            out.append('\n'.join(cur))
        return out

    @classmethod
    def _stmt_head(cls, stmt: str) -> str:
        """Lowercased first token of a statement's first code line ('' for
        a blank/comment-only statement)."""
        for line in stmt.split('\n'):
            code = cls._strip_comment(line).strip()
            if code:
                m = cls._FIRST_TOKEN_RE.match(code)
                return m.group(1).lower() if m else ''
        return ''

    @classmethod
    def _decompose_unit(cls, text: str) -> dict:
        """Split one program unit into header / specification part /
        execution part / internal-subprogram tail / footer.

        Fortran orders these strictly (USE, then IMPORT, then IMPLICIT,
        then the rest of the declarations, then executable statements,
        then CONTAINS), and violating the order is a hard error — which is
        exactly what a position-blind line splice does."""
        logical = cls._join_continuations(text)
        header = footer = None

        head_i = next((i for i, ll in enumerate(logical)
                       if cls._strip_comment(ll.split('\n', 1)[0]).strip()), None)
        if head_i is not None:
            first = cls._strip_comment(logical[head_i].split('\n', 1)[0]).strip()
            if cls._classify(first) == 'unit_open':
                header = '\n'.join(logical[:head_i + 1])
                logical = logical[head_i + 1:]

        for i in range(len(logical) - 1, -1, -1):
            code = cls._strip_comment(logical[i].split('\n', 1)[0]).strip()
            if not code:
                continue
            if cls._UNIT_CLOSE_RE.match(code) and not cls._INNER_CLOSE_RE.match(code):
                footer = '\n'.join(logical[i:])
                logical = logical[:i]
            break

        stmts = cls._group_statements(logical)
        decls: List[str] = []
        execs: List[str] = []
        tail: List[str] = []
        in_exec = False
        for idx, stmt in enumerate(stmts):
            head = cls._stmt_head(stmt)
            if not in_exec and head == 'contains':
                tail = stmts[idx:]
                break
            if head == 'contains':
                tail = stmts[idx:]
                break
            if in_exec:
                execs.append(stmt)
                continue
            if head == '' or head in cls._DECL_FIRST:
                decls.append(stmt)
            else:
                in_exec = True
                execs.append(stmt)
        return {"header": header, "footer": footer,
                "decls": decls, "execs": execs, "tail": tail}

    @classmethod
    def _declared_names(cls, decls: List[str]) -> Set[str]:
        names = set()
        for stmt in decls:
            head = cls._stmt_head(stmt)
            if head in ('use', 'import', 'implicit', 'interface', 'procedure'):
                continue
            for line in stmt.split('\n'):
                m = cls._DECL_NAMES_RE.search(cls._strip_comment(line))
                if not m:
                    continue
                depth = 0
                buf = ''
                for ch in m.group(1) + ',':
                    if ch in '([':
                        depth += 1
                    elif ch in ')]':
                        depth -= 1
                    if ch == ',' and depth == 0:
                        nm = cls._FIRST_TOKEN_RE.match(buf.strip())
                        if nm:
                            names.add(nm.group(1))
                        buf = ''
                    else:
                        buf += ch
        return names

    @staticmethod
    def _rename_names(code: str, names, suffix: str) -> str:
        for name in sorted(names, key=len, reverse=True):
            code = re.sub(rf'(?<!\w){re.escape(name)}(?!\w)', name + suffix,
                          code, flags=re.IGNORECASE)
        return code



    def _extract_top_level_names(self, code: str):
        names = set()
        for logical in self._join_continuations(code):
            first = self._strip_comment(logical.split('\n', 1)[0]).strip()
            m = self._UNIT_NAME_RE.match(first)
            if m:
                names.add(m.group(1).upper())
        return names

    _FORTRAN_TAG_RE = re.compile(r'[ \t]*!\s*\w+ fusion[ \t]*$', re.M)

    def _drop_verbatim_units(self, code_a: str, code_b: str) -> str:
        """Chained fusion: a donor program unit the host already holds
        verbatim (tags stripped, case and blank lines ignored) is dropped
        — "Module X appears multiple times in a compilation unit", "X is
        already declared in this scoping unit"."""
        units, ok = self._split_top_level(code_b)
        if not ok or len(units) < 1:
            return code_b
        norm = lambda t: re.sub(r'\s+', ' ', self._FORTRAN_TAG_RE.sub('', t)).strip().lower()
        host = norm(code_a)
        kept = [t for k, t in units if not (len(t) >= 40 and norm(t) in host)]
        if len(kept) == len(units):
            return code_b
        return '\n'.join(kept)

    def _resolve_name_conflicts(self, code_a: str, code_b: str) -> str:
        code_b = self._drop_verbatim_units(code_a, code_b)
        conflicts = self._extract_top_level_names(code_a) & self._extract_top_level_names(code_b)
        if not conflicts:
            return code_b
        result = code_b
        low = code_a.lower()
        for name in sorted(conflicts, key=len, reverse=True):
            # The suffix must be new in the host: a chained fusion has the
            # first round's `name_ffl` there already.
            new_name, k = name + '_ffl', 2
            while re.search(r'(?<!\w)' + re.escape(new_name.lower()) + r'(?!\w)', low):
                new_name = f"{name}_ffl{k}"
                k += 1
            result = re.sub(
                rf'(?<!\w)\b{re.escape(name)}\b(?!\w)',
                new_name,
                result,
                flags=re.IGNORECASE,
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
            fused = self._concat_units(new_code1, new_code2)
        elif mode == 'df_ba':
            new_code2, new_code1 = self.interleave_code_blocks(code2, code1, dataflow2, dataflow1)
            fused = self._concat_units(new_code1, new_code2)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        ext = meta1.get('extension', '.f90')
        seed_type = meta1.get('type', 'fortran')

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


class FlangStateFusionStrategy(StateFusion, FlangFusionStrategy):
    """
    State fusion for Fortran (core/fusion/state_analysis.py): grafts one seed's
    continuation into the other's state at a profiled most complex state
    (CLOSE/DEALLOCATE, an INT/REAL/DBLE conversion, an ERROR STOP/STAT=
    boundary). Fortran has no brace delimiters, so the continuation is
    truncated at the next program-unit boundary (bare END, or a fresh
    PROGRAM/SUBROUTINE/FUNCTION header) using the same keyword-based
    classifier _split_statements already uses, instead of
    core/fusion/state_analysis.py's generic brace-balance truncation.
    """

    def _truncate_before_unit_boundary(self, lines: List[str], start_idx: int) -> int:
        depth = 0
        for i in range(start_idx, len(lines)):
            code_part = self._strip_comment(lines[i]).strip()
            kind = self._classify(code_part)
            if depth == 0 and kind in ('unit_close', 'unit_open'):
                return i
            if kind == 'inner_open':
                depth += 1
            elif kind == 'inner_close':
                depth = max(depth - 1, 0)
        return len(lines)

    def _state_prepare(self, host: Seed, donor: Seed):
        host_code, donor_code = host.content, donor.content
        if self.mutation:
            host_code = self.mut.mutate(host_code)
            donor_code = self.mut.mutate(donor_code)
        return host_code, self._resolve_name_conflicts(host_code, donor_code), []

    def _state_graft_donor(self, donor_body: str, donor_point) -> str:
        lines = donor_body.splitlines()
        start = (donor_point.line_idx + 1) if donor_point else 0
        return "\n".join(lines[:self._truncate_before_unit_boundary(lines, start)])

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        return {"type": host.metadata.get("type", "fortran"),
                "extension": host.metadata.get("extension", ".f90")}

    # ── Unit-aware four-segment weave ──────────────────────────────

    def _merge_decls(self, host_decls: List[str], donor_decls: List[str]) -> List[str]:
        """Concatenate two specification parts in the order Fortran
        mandates: every USE first, then IMPORT, then a single IMPLICIT
        (the donor's is dropped — a second one in the same scope is an
        error), then everything else."""
        def bucket(decls, keep_implicit):
            uses, imports, implicits, rest = [], [], [], []
            for stmt in decls:
                head = self._stmt_head(stmt)
                if head == 'use':
                    uses.append(stmt)
                elif head == 'import':
                    imports.append(stmt)
                elif head == 'implicit':
                    if keep_implicit:
                        implicits.append(stmt)
                else:
                    rest.append(stmt)
            return uses, imports, implicits, rest

        h_use, h_imp, h_impl, h_rest = bucket(host_decls, True)
        d_use, d_imp, _, d_rest = bucket(donor_decls, False)
        return h_use + d_use + h_imp + d_imp + h_impl + h_rest + d_rest

    def _weave_mains(self, host_code: str, donor_code: str) -> str:
        """Weave the donor's main program into the host's, segment by
        segment, and keep every other unit of both files alongside.

        The generic four-segment weave in core/fusion/state_analysis.py cuts on
        raw line indices, which in Fortran lands inside a specification
        part, an INTERFACE block or a derived-type definition far more
        often than not. Here the cut is taken in the *execution part* of
        each main program, the only region where an arbitrary statement
        boundary is legal, and the two specification parts are merged
        under Fortran's ordering rules instead of being interleaved."""
        units_h, ok_h = self._split_top_level(host_code)
        units_d, ok_d = self._split_top_level(donor_code)
        if not (ok_h and ok_d):
            return self._concat_units(host_code, donor_code)

        h_idx = next((i for i, (k, _) in enumerate(units_h) if k == 'program'), None)
        d_idx = next((i for i, (k, _) in enumerate(units_d) if k == 'program'), None)
        if h_idx is None or d_idx is None:
            return self._concat_units(host_code, donor_code)

        host_main = self._decompose_unit(units_h[h_idx][1])
        donor_text = units_d[d_idx][1]

        # A name the donor declares for itself and the host also declares
        # would be a duplicate declaration once the two specification
        # parts share a scope, so rename the donor's copy.
        donor_probe = self._decompose_unit(donor_text)
        host_declared = {n.upper() for n in self._declared_names(host_main["decls"])}
        clashes = {n for n in self._declared_names(donor_probe["decls"])
                   if n.upper() in host_declared}
        if clashes:
            donor_text = self._rename_names(donor_text, clashes, "_ffl")
        donor_main = self._decompose_unit(donor_text)

        h_exec, d_exec = host_main["execs"], donor_main["execs"]
        p = random.randint(0, len(h_exec))
        q = random.randint(0, len(d_exec))
        tag = self._tag("state")

        def tagged(seg):
            """Mark the first real statement of a donor segment so a
            reader (and the line-based reducer) can see what came from the
            donor."""
            seg = list(seg)
            idx = next((i for i, st in enumerate(seg) if st.strip()), None)
            if tag and idx is not None:
                seg[idx] = seg[idx] + f"  {tag}"
            return seg

        woven = (list(h_exec[:p]) + tagged(d_exec[:q])
                 + list(h_exec[p:]) + tagged(d_exec[q:]))

        tail = list(host_main["tail"])
        donor_tail = list(donor_main["tail"])
        if donor_tail:
            # Drop the donor's own CONTAINS keyword when the host already
            # opened one; otherwise reuse it verbatim.
            if tail:
                donor_tail = donor_tail[1:]
            tail = tail + donor_tail

        parts = []
        if host_main["header"]:
            parts.append(host_main["header"])
        parts.extend(self._merge_decls(host_main["decls"], donor_main["decls"]))
        parts.extend(woven)
        parts.extend(tail)
        if host_main["footer"]:
            parts.append(host_main["footer"])
        fused_main = '\n'.join(x for x in parts if x is not None)

        rest_h = [(k, t) for i, (k, t) in enumerate(units_h) if i != h_idx]
        rest_d = [(k, t) for i, (k, t) in enumerate(units_d) if i != d_idx]
        mods = ([t for k, t in rest_h if k == 'module']
                + [t for k, t in rest_d if k == 'module'])
        others = ([t for k, t in rest_h if k != 'module']
                  + [t for k, t in rest_d if k != 'module'])
        return '\n'.join(mods + [fused_main] + others)

    def _build_state_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
        host_code, donor_code, _ = self._state_prepare(host, donor)
        fused = self._weave_mains(host_code, donor_code)
        return Seed(content=fused, metadata={
            "parents": [host.id, donor.id],
            **self._state_seed_metadata(host, donor),
            "mode": f"state4_{direction}",
            "description": f"State-fused {host.id} <- {donor.id} ({direction})",
        })


class FlangDeclarationFusionStrategy(DeclarationFusion, FlangFusionStrategy):
    """
    Declaration fusion for Fortran: injects `EXTENDS(DonorType)` into a
    host derived-type declaration (`TYPE :: Foo` -> `TYPE, EXTENDS(Bar) ::
    Foo`) — Fortran 2003+ type extension, the closest analogue to a
    base-class list. An EXTENDS naming a type that isn't visible, or that
    creates a component/binding conflict, is rejected purely from the
    TYPE declaration itself; no procedure needs to be called.
    """

    # Both spellings of a derived-type definition: `type, attrs :: name`
    # and the bare `type name` (no `::`), which most of flang's tests use.
    # `type(t) :: x` (a variable) and `type is (...)` (a SELECT TYPE
    # guard) are not definitions.
    _FORTRAN_TYPE_HEADER_RE = re.compile(
        r'(?im)^(?P<indent>[ \t]*)(?P<kw>type)'
        r'(?:(?P<attrs>\s*,\s*[^:!\n]+)?\s*::\s*|\s+(?!is\b)(?!\())'
        r'(?P<name>[A-Za-z_]\w*)\s*(?:!.*)?$'
    )
    _FORTRAN_END_TYPE_RE = re.compile(r'(?im)^[ \t]*end\s*type\b.*$')

    def _type_block(self, code: str, m) -> str:
        """The definition `m` heads, through its `end type`."""
        e = self._FORTRAN_END_TYPE_RE.search(code, m.end())
        return code[m.start():e.end()] if e else ""

    @staticmethod
    def _extensible(header_attrs: str, block: str) -> bool:
        """A BIND(C) or SEQUENCE type can neither extend nor be extended."""
        if re.search(r'(?i)\bbind\s*\(', header_attrs or ""):
            return False
        return not re.search(r'(?im)^[ \t]*sequence\b', block)

    def _inject_extends(self, code: str, donor_name: str, donor_block: str = ""):
        """Make a host derived type extend the donor's, and copy the donor's
        definition into the host's scoping unit right before it: the
        extended type has to be visible where it is named, and the donor's
        own copy lives in another unit (a program cannot be USEd)."""
        matches = [m for m in self._FORTRAN_TYPE_HEADER_RE.finditer(code)
                   if self._extensible(m.group('attrs'), self._type_block(code, m))
                   and not re.search(r'(?i)extends\s*\(', m.group('attrs') or "")]
        if not matches:
            return code, False
        # A component name shared with the donor's type is "Component X is
        # already declared in a parent of this derived type" (10 of 60
        # chained declaration failures on flang): prefer hosts without one.
        donor_comps = {c.lower() for c in re.findall(r'(?im)::\s*([A-Za-z_]\w*)', donor_block or "")}
        if donor_comps:
            clean = [m for m in matches
                     if not (donor_comps & {c.lower() for c in re.findall(r'(?im)::\s*([A-Za-z_]\w*)', self._type_block(code, m))})]
            if clean:
                matches = clean
        m = random.choice(matches)
        if m.group('attrs'):
            new_code = code[:m.end('attrs')] + f", extends({donor_name})" + code[m.end('attrs'):]
        else:
            # `type name` (no `::`) becomes `type, extends(x) :: name`: an
            # attribute list requires the double colon.
            new_code = (code[:m.end('kw')] + f", extends({donor_name}) :: "
                        + code[m.start('name'):])
        new_code = self._tag_after(new_code, m.start(), 'declaration')
        if donor_block:
            indent = m.group('indent')
            # The copy lands in the host's scoping unit, so its name must
            # be new there (`t` extending `t`, "already declared"), and
            # its type-bound procedures would name donor procedures the
            # unit does not have: the binding part is left out.
            block_lines = donor_block.splitlines()
            cut = next((i for i, ln in enumerate(block_lines)
                        if re.match(r'(?i)^\s*contains\b', ln)), None)
            if cut is not None:
                block_lines = block_lines[:cut] + [block_lines[-1]]
            # `private`/`public` component statements are module-only.
            block_lines = [ln for ln in block_lines
                           if not re.match(r'(?i)^\s*(?:private|public)\s*$', ln)]
            copied = "\n".join(indent + ln.strip() for ln in block_lines)
            new_code = new_code[:m.start()] + copied + "\n" + new_code[m.start():]
        return new_code, True

    def _unique_type_name(self, host_code: str, name: str) -> str:
        """`name` if the host does not use it as an identifier, else a
        suffixed variant it does not use."""
        if not re.search(r'(?i)(?<![\w%])' + re.escape(name) + r'\b', host_code):
            return name
        k = 1
        while re.search(r'(?i)\b' + re.escape(f"{name}_ffl{k}") + r'\b', host_code):
            k += 1
        return f"{name}_ffl{k}"

    def _extensible_types(self, code: str):
        return [(m, self._type_block(code, m)) for m in self._FORTRAN_TYPE_HEADER_RE.finditer(code)
                if self._extensible(m.group('attrs'), self._type_block(code, m))]

    _FORTRAN_UNIT_HEADER_RE = re.compile(
        r'(?im)^[ \t]*(?:(?:recursive|pure|elemental|impure|module)\s+)*'
        r'(?:program|subroutine|module(?!\s+procedure)|(?:[\w()=,* ]+\s+)?function)\s+[A-Za-z_]\w*[^\n]*$')
    _FORTRAN_IMPLICIT_NONE_RE = re.compile(r'(?im)^[ \t]*implicit\s+none\b[^\n]*$')
    _FORTRAN_UNIT_END_RE = re.compile(r'(?im)^[ \t]*(?:contains\b|end\s*(?:program|subroutine|function|module)\b)[^\n]*$')
    _FORTRAN_COMPONENT_RE = re.compile(
        r'(?im)^[ \t]*(integer|real|double\s+precision|logical|character)\b'
        r'(?P<spec>[^:!\n]*)::[ \t]*(?P<name>[A-Za-z_]\w*)[ \t]*(?:[!\n]|$)')
    _FIXED_FORM_EXTS = ('.f', '.for', '.ftn', '.fpp')

    @staticmethod
    def _free_form(seed: Seed) -> bool:
        ext = str((seed.metadata or {}).get('extension', '.f90')).lower()
        return ext not in FlangDeclarationFusionStrategy._FIXED_FORM_EXTS

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """One side must declare an extensible derived type (the donor);
        the other either has one too (it receives `extends(...)`) or is a
        free-form unit that can take the donor's type as a new component
        declaration. The extends-only gate left 2–5% of pairs viable
        (27% of seeds declare a type, so both-sides is 7%); without any
        gate 48% of LFortran's iterations were `decl_none` concatenations."""
        a, b = parent_a.content or "", parent_b.content or ""
        ta, tb = bool(self._extensible_types(a)), bool(self._extensible_types(b))
        if ta and tb:
            return True
        return ((tb and self._free_form(parent_a) and bool(self._FORTRAN_UNIT_HEADER_RE.search(a)))
                or (ta and self._free_form(parent_b) and bool(self._FORTRAN_UNIT_HEADER_RE.search(b))))

    _FORTRAN_TYPE_CONTAINS_RE = re.compile(r'(?is)^[ \t]*contains\b.*?(?=^[ \t]*end\s*type\b)', re.M)

    def _component_candidate(self, block: str):
        """The donor type as it can stand alone in the host: no `extends`,
        `abstract` or type parameters in the header, no component of
        another derived type or of a named kind, no bindings (`contains`
        part dropped: the procedures are not copied). None when the type
        cannot be made self-contained — the largest component-mode
        failure classes were exactly these ("Derived type not found",
        "binding must be an accessible module procedure", "ABSTRACT
        derived type may not be used here", "No explicit type declared")."""
        head, _, rest = block.partition('\n')
        if re.search(r'(?i)\b(?:abstract|extends\s*\(|bind\s*\()', head) or re.search(r'::\s*\w+\s*\(', head):
            return None
        body = self._FORTRAN_TYPE_CONTAINS_RE.sub('', rest)
        lines = [ln for ln in body.splitlines()
                 if not re.match(r'(?i)^[ \t]*(?:private|public|sequence)\s*(?:!.*)?$', ln)]
        comps = [ln for ln in lines if not re.match(r'(?i)^[ \t]*end\s*type\b', ln) and ln.strip() and not ln.strip().startswith('!')]
        if not comps:
            return None
        for ln in comps:
            if re.search(r'(?i)\b(?:type|class|procedure)\s*\(', ln):
                return None
            spec = ln.split('::')[0] if '::' in ln else ln
            # `integer(kind=k)`, `real(dp)`: a named kind lives elsewhere
            for km in re.finditer(r'\(([^()]*)\)', spec):
                inner = km.group(1)
                if re.search(r'(?i)(?:kind|len)\s*=\s*[A-Za-z_]', inner) or re.fullmatch(r'\s*[A-Za-z_]\w*\s*', inner):
                    return None
        return head + '\n' + '\n'.join(lines)

    def _inject_component(self, code: str, uname: str, dblock: str):
        """Host without a derived type: copy the donor's type into the
        host's first unit's specification part, declare a variable of it,
        and assign one scalar intrinsic component before the unit ends."""
        h = self._FORTRAN_UNIT_HEADER_RE.search(code)
        if not h:
            return code, False
        # Insertion point: after `implicit none` of that unit when present,
        # else right after the unit header (and its `use` lines).
        unit_end = self._FORTRAN_UNIT_END_RE.search(code, h.end())
        end_pos = unit_end.start() if unit_end else len(code)
        imp = self._FORTRAN_IMPLICIT_NONE_RE.search(code, h.end(), end_pos)
        if imp:
            at = imp.end()
        else:
            at = h.end()
            for um in re.finditer(r'(?im)^[ \t]*use\b[^\n]*$', code[at:end_pos]):
                at = at + um.end()
        line_start = code.rfind('\n', 0, h.start()) + 1
        indent = re.match(r'[ \t]*', code[line_start:h.end()]).group(0) + "  "
        var = f"ffl_{uname[:12]}"
        block = "\n".join(indent + ln.strip() for ln in dblock.strip().splitlines())
        decl = f"\n{block}\n{indent}type({uname}) :: {var}"
        # One executable use, before `contains`/`end <unit>`.
        use_stmt = ""
        cm = next((m for m in self._FORTRAN_COMPONENT_RE.finditer(dblock)
                   if not re.search(r'(?i)allocatable|pointer|dimension|\(', m.group('spec'))), None)
        if cm:
            kind = cm.group(1).lower()
            lit = {"integer": "1", "logical": ".true.", "character": "'x'"}.get(kind, "1.0")
            use_stmt = f"{indent}{var}%{cm.group('name')} = {lit}\n"
        new_code = code[:at] + decl + code[at:]
        # A module's specification part cannot hold an executable
        # statement ("expected declaration construct"): declaration only.
        if use_stmt and re.match(r'(?i)\s*module\b', code[line_start:h.end()]):
            use_stmt = ""
        if use_stmt:
            ue = self._FORTRAN_UNIT_END_RE.search(new_code, h.end())
            if ue:
                ls = new_code.rfind('\n', 0, ue.start()) + 1
                new_code = new_code[:ls] + use_stmt + new_code[ls:]
        return self._tag_after(new_code, at + 1, 'declaration'), True

    def _build_declaration_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
        host_code, donor_code = host.content, donor.content
        if self.mutation:
            host_code = self.mut.mutate(host_code)
            donor_code = self.mut.mutate(donor_code)
        donor_code = self._resolve_name_conflicts(host_code, donor_code)

        donor_types = self._extensible_types(donor_code)
        fused_host, applied, mode = host_code, False, 'none'
        if donor_types:
            dm, dblock = random.choice(donor_types)
            dname = dm.group('name')
            uname = self._unique_type_name(host_code, dname)
            if uname != dname:
                dblock = re.sub(r'(?i)(?<![\w%])' + re.escape(dname) + r'\b', uname, dblock)
            if self._extensible_types(host_code) and random.random() < 0.8:
                fused_host, applied = self._inject_extends(host_code, uname, dblock)
                mode = 'extends'
            if not applied and self._free_form(host):
                # Prefer a donor type that can stand alone in the host.
                cands = []
                for cm_, cb in donor_types:
                    cn = cm_.group('name'); cu = self._unique_type_name(host_code, cn)
                    if cu != cn:
                        cb = re.sub(r'(?i)(?<![\w%])' + re.escape(cn) + r'\b', cu, cb)
                    cleaned = self._component_candidate(cb)
                    if cleaned:
                        cands.append((cu, cleaned))
                if cands:
                    uname, dblock = random.choice(cands)
                fused_host, applied = self._inject_component(host_code, uname, dblock)
                mode = 'component' if applied else 'none'

        fused = self._concat_units(donor_code, fused_host)

        ext = host.metadata.get('extension', '.f90')
        seed_type = host.metadata.get('type', 'fortran')

        return Seed(content=fused, metadata={
            "parents": [host.id, donor.id],
            "type": seed_type,
            "extension": ext,
            "mode": f"decl_{mode}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({direction})",
        })

    def _direction_viable(self, host: Seed, donor: Seed) -> bool:
        """The donor must offer an extensible type; the host either has
        one (extends) or is a free-form unit (component injection)."""
        h, d = host.content or "", donor.content or ""
        if not self._extensible_types(d):
            return False
        return bool(self._extensible_types(h)) or (
            self._free_form(host) and bool(self._FORTRAN_UNIT_HEADER_RE.search(h)))


class LFortranFusionStrategy(FlangFusionStrategy):
    """
    LFortran fusion strategy. LFortran and flang are both plain Fortran
    frontends fuzzing off the exact same seed corpus (see
    projects/lfortran/config.yaml) — FlangFusionStrategy's splitter and
    dataflow-bridging logic operates purely on Fortran source syntax with
    no LLVM/flang-specific behavior, so it's reused as-is; only the
    default project_root differs.
    """

    def __init__(self, project_root="projects/lfortran",
                 lightweight: bool = False):
        super().__init__(project_root=project_root, lightweight=lightweight)


class LFortranStateFusionStrategy(FlangStateFusionStrategy):
    """State fusion for LFortran — see LFortranFusionStrategy."""

    def __init__(self, project_root="projects/lfortran", lightweight: bool = False):
        super().__init__(project_root=project_root, lightweight=lightweight)


class LFortranDeclarationFusionStrategy(FlangDeclarationFusionStrategy):
    """Declaration fusion for LFortran — see LFortranFusionStrategy."""

    def __init__(self, project_root="projects/lfortran"):
        super().__init__(project_root=project_root)
