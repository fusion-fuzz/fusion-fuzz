import abc
import collections
import ast
import uuid
import random
import sqlite3
import os
import re
import textwrap
import io
import logging
import tokenize
import keyword
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Set
from .mutation import BaseMutator, PHPMutator, CPythonMutator, RustMutator, HaskellMutator

logger = logging.getLogger("FFL.Fusion")

@dataclass
class Seed:
    content: str
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    metadata: dict = field(default_factory=dict)

class FusionStrategy(abc.ABC):
    # Which language this strategy targets, purely to pick the right
    # single-line comment token when tagging an altered/inserted statement
    # (see _tag) — set per concrete subclass, inherited by its state/
    # declaration variants.
    LANGUAGE = "clang"

    LINE_COMMENT_TOKENS: Dict[str, str] = {
        "php": "//", "cpython": "#", "clang": "//", "flang": "!",
        "swift": "//", "mlir": "//", "rust": "//", "haskell": "--",
        "naga": "//", "wgsl": "//", "ruby": "#", "typescript": "//", "r": "#",
        "mojo": "#", "tvm": "#",
        "julia": "#", "xla": "//", "lean": "--", "wat": ";;",
    }

    def _tag(self, kind: str) -> str:
        """One-line comment, in this strategy's own language syntax,
        tagging a statement this fusion technique altered or inserted.
        `kind` is one of "dataflow", "state", "declaration".

        C uses the block form: the gcc/clang drivers draw `-std=c90` and
        `-ansi`, under which `//` is "C++ style comments are not allowed
        in ISO C90" — a harness comment failing the whole child (4.5% of
        gcc's state-fusion failures)."""
        if self.LANGUAGE == "clang":
            return f"/* {kind} fusion */"
        token = self.LINE_COMMENT_TOKENS.get(self.LANGUAGE, "//")
        return f"{token} {kind} fusion"

    def _strip_comments(self, code: str) -> str:
        """Code without its comments, for a bare-identifier scan: a
        testsuite header (`Copyright`, `dg-options`) is not a name pool."""
        code = re.sub(r'/\*.*?\*/', ' ', code, flags=re.S)
        token = self.LINE_COMMENT_TOKENS.get(self.LANGUAGE, "//")
        if token == "#":
            return re.sub(r'#[^\n]*', ' ', code)
        return re.sub(re.escape(token) + r'[^\n]*', ' ', code)

    def _tag_after(self, text: str, search_from: int, kind: str) -> str:
        """Return `text` with a trailing same-line comment tagging `kind`
        spliced in just before the next newline at/after `search_from`
        (or appended at the very end of `text` if there is none).
        Deliberately placed on the SAME physical line as the statement
        this fusion technique altered/inserted, rather than as its own
        standalone comment line — a line-based test-case reducer can't
        delete just the tag while keeping the statement it marks, since
        doing so would delete both or neither."""
        nl = text.find('\n', search_from)
        tag = f"  {self._tag(kind)}"
        return text[:nl] + tag + text[nl:] if nl != -1 else text + tag

    @abc.abstractmethod
    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        pass

    # ── Dataflow fusion: shared implementation ─────────────────────
    #
    # Every language does the same one thing: take a variable name from A,
    # take one from B, and rename B's to A's. Nothing is inserted, nothing
    # is declared, and nothing inspects the code around the substitution —
    # whether the result compiles is left to chance on purpose.
    #
    # This replaced a per-language "bridge variable" construction, where
    # each strategy synthesised a declaration carrying a value out of A
    # (`static long fusion_var = (long)(x);` for C, an IORef for Haskell, a
    # whole `func.func @_ffl_bridge_N` for MLIR) and then pointed B at it.
    # It was elaborate, it was different in every language, and in C it
    # could not work at all: A is a complete translation unit, so the
    # declaration landed at file scope where A's locals are not in scope,
    # and a file-scope initialiser must be constant anyway. Measured on
    # GCC's testsuite it yielded a 5.6% valid rate against state fusion's
    # 38%, and even the children that did compile carried no runtime value
    # across, so it never established the dataflow it was named for.
    #
    # Renaming has the property the bridge was reaching for: when A's name
    # is visible where B uses it — a global, a macro, a type, a function —
    # the two programs really are wired together. When it is not, the child
    # is ill-formed, which is still worth compiling: compilers' error
    # recovery paths are a productive bug source (the GCC adapter's first
    # ICE was an ICE-on-invalid).
    #
    # Languages override the two hooks below, and nothing else: which
    # tokens count as variable names, and how to substitute one safely in
    # that language's syntax.

    _DATAFLOW_IDENT_RE = re.compile(r'\b[A-Za-z_]\w*\b')

    # Keywords are excluded from the rename pool. Not to keep the child
    # valid — validity is left to chance on purpose — but because renaming
    # `func`, `def` or `fn` rewrites every declaration in the file at once,
    # which is a guaranteed parse failure rather than a coin flip, and
    # spends an execution learning nothing. Subclasses that scan raw tokens
    # set this; those that scan declarations or sigils do not need it.
    _DATAFLOW_KEYWORDS: frozenset = frozenset()

    def _dataflow_names(self, code: str) -> List[str]:
        """Identifiers eligible to be renamed / renamed to.

        The default is every bare identifier that is not a keyword.
        Override where the language marks variables (PHP's `$x`, MLIR's
        `%x`) or where a declaration scan gives a better pool than raw
        tokens.
        """
        return [n for n in dict.fromkeys(self._DATAFLOW_IDENT_RE.findall(code))
                if n not in self._DATAFLOW_KEYWORDS]

    def _dataflow_replace(self, code: str, old: str, new: str) -> str:
        """Substitute a weighted-random number of `old`'s occurrences.

        Word-boundary safe by default: bare identifiers have no sigil, so a
        substring replace would corrupt unrelated names (renaming `r` would
        turn `struct` into `styuct`). Override for sigil languages, where
        the sigil already makes the match unambiguous.
        """
        return replace_word_occurrences(code, old, new)

    # Second-draw fallbacks of rename_across. The bare-identifier scan
    # only makes sense where the language's names are bare identifiers
    # (C family, Go): in PHP it renamed function names and keywords into
    # `$`-code (dataflow 93 -> 84). The first-draw fallback to the
    # file-scope names is switchable per adapter (WGSL: measured both
    # ways, see NagaFusionStrategy).
    _BARE_IDENT_FALLBACK = False
    _FIRST_DRAW_VISIBLE_FALLBACK = True

    def rename_across(self, code_a: str, code_b: str,
                      names_a=None, names_b=None):
        """Dataflow fusion, entire. Returns `(code_a, code_b)`.

        `code_a` is returned untouched — only B is rewritten, so the donor
        program keeps whatever meaning its name had. Callers may pass
        `names_a`/`names_b` to draw from a better pool (e.g. the
        co-occurrence groups --pre-analysis builds) instead of a raw scan.
        """
        names_a = names_a or self._dataflow_names(code_a)
        names_b = names_b or self._dataflow_names(code_b)
        # The keyword exclusion applied only to the raw scan; a caller
        # passing --pre-analysis's co-occurrence groups bypassed it, and
        # those groups hold every token on a line — `func`, `type`,
        # `int32` included. Measured on Go: `type` renamed to `Println`
        # and `func` to `int32` were the largest dataflow failure class.
        if self._DATAFLOW_KEYWORDS:
            names_a = [n for n in names_a if n not in self._DATAFLOW_KEYWORDS]
            names_b = [n for n in names_b if n not in self._DATAFLOW_KEYWORDS]
        names_a = self._filter_dataflow_names(code_a, names_a)
        names_b = self._filter_dataflow_names(code_b, names_b)
        # B's code ends up next to A's, not inside A's functions, so a
        # name of A that B is renamed to must be visible at file scope for
        # the edge to type-check at all. Where the language has a notion
        # of that (globals, module-scope vars), prefer those names; the
        # occasional out-of-scope rename is kept for the error paths.
        visible = self._visible_dataflow_names(code_a)
        if visible is not None and not visible:
            # The language distinguishes file-scope names and A has none
            # to donate: every rename would target one of A's locals
            # ("undefined: x" / "was not declared in this scope"). Donate
            # from B into A when B has file-scope names; otherwise there
            # is no edge to make (10% of draws keep the raw pool for the
            # error paths). Same rule as the Haskell adapter.
            if random.random() < self._VISIBLE_RENAME_SHARE:
                if self._visible_dataflow_names(code_b):
                    # B has file-scope names, so the swapped call does
                    # not come back here (no recursion).
                    new_b, new_a = self.rename_across(code_b, code_a, names_b, names_a)
                    return new_a, new_b
                return code_a, code_b
        if visible:
            # The group rarely holds a file-scope name; when it does not,
            # the file-scope names themselves are the pool ("was not
            # declared in this scope" was still 49% of gcc's real-edge
            # failures with the group's locals as the first draw).
            vis = [n for n in names_a if n in visible]
            if not vis and self._FIRST_DRAW_VISIBLE_FALLBACK:
                vis = sorted(visible)
            if vis and random.random() < self._VISIBLE_RENAME_SHARE:
                names_a = vis
        if names_a and names_b:
            var_a = random.choice(names_a)
            var_b = random.choice(names_b)
            if var_a != var_b:           # renaming a name to itself is a no-op
                renamed = self._dataflow_replace(code_b, var_b, var_a)
                if renamed != code_b:
                    return code_a, self._tag_renamed_lines(code_b, renamed)
        # The co-occurrence group is often one or two names with no use
        # site the rename accepts (a callee, a definition): measured on
        # gcc/clang, 56-61% of the dataflow children were the plain
        # combination of the parents. Second draw from the raw scan,
        # restricted to B names that have a use site and to A names that
        # are visible where the language knows the difference.
        # A language's own scan may be declaration-based and find nothing
        # in, say, a C++ template test; the bare-identifier scan (filtered
        # by the language's veto) is the last resort.
        def _raw(code):
            names = self._dataflow_names(code)
            if not names and self._BARE_IDENT_FALLBACK:
                names = FusionStrategy._dataflow_names(self, self._strip_comments(code))
            return [n for n in self._filter_dataflow_names(code, names) if n not in self._DATAFLOW_KEYWORDS]
        raw_b = [n for n in _raw(code_b) if self._dataflow_replace(code_b, n, n + "_ffl_probe") != code_b]
        raw_a = _raw(code_a)
        if visible:
            vis = [n for n in raw_a if n in visible] or sorted(visible)
            if random.random() < self._VISIBLE_RENAME_SHARE:
                raw_a = vis
        raw_a = [n for n in raw_a if n not in raw_b] or raw_a
        if not raw_a or not raw_b:
            return code_a, code_b
        var_a = random.choice(raw_a)
        var_b = random.choice(raw_b)
        if var_a == var_b:
            return code_a, code_b
        renamed = self._dataflow_replace(code_b, var_b, var_a)
        return code_a, self._tag_renamed_lines(code_b, renamed)

    def _filter_dataflow_names(self, code: str, names):
        """Per-language veto on rename candidates (a dataflow rename joins
        two *values*; a type or a function definition is not one). The
        default keeps everything."""
        return names

    _VISIBLE_RENAME_SHARE = 0.95   # 10% any-name draws were still 12% of clang's dataflow failures

    def _visible_dataflow_names(self, code: str):
        """Names of `code` that are visible from another top-level unit
        placed beside it (file-scope variables, module-scope constants),
        or None when the language has no such distinction here."""
        return None

    def _tag_renamed_lines(self, before: str, after: str) -> str:
        """Mark each line the rename touched with a trailing comment.

        Diffing the two texts is what makes this work for every language:
        the substitution itself happens inside a per-language
        `_dataflow_replace`, which may rewrite one occurrence or several,
        so there is no single position to report back. Comparing line by
        line finds exactly the lines that changed, whatever the replacement
        did.

        The comment goes at the end of the line it describes rather than on
        a line of its own, so a line-based test-case reducer cannot delete
        the tag while keeping the statement it marks (the same reasoning as
        _tag_after).
        """
        old_lines = before.splitlines()
        new_lines = after.splitlines()
        if len(old_lines) != len(new_lines):
            return after                 # a rename cannot change line count
        tag = self._tag("dataflow")
        out = []
        for old, new in zip(old_lines, new_lines):
            if old != new and tag not in new and not self._resists_tagging(new):
                new = f"{new}  {tag}"
            out.append(new)
        tagged = "\n".join(out)
        # splitlines() drops a trailing newline; put it back so the tag does
        # not silently reflow the end of the file.
        return tagged + "\n" if after.endswith("\n") else tagged

    def _resists_tagging(self, line: str) -> bool:
        """Lines where appending a comment would change what the code means.

        A line ending in a backslash is a continuation — in C that is how
        multi-line macros are written, and putting anything after the
        backslash ends the macro early. GCC's testsuite is full of them.
        """
        return line.rstrip().endswith("\\")

    # ── State fusion: shared skeleton ──────────────────────────────
    #
    # Seven of the eight state strategies ran the same seven steps in the
    # same order and differed only in how they split a preamble off, how
    # they reassemble the result, and what they put in the child's
    # metadata. They were 52-75% textually identical, which meant every
    # change to the technique had to be made — correctly — seven times.
    # (It was: the four-segment rewrite was applied by script, and an
    # earlier one-line import edit silently disabled two languages.)
    #
    # Subclasses now override the hooks below. MLIR keeps its own
    # _build_state_fused: its SSA/terminator constraints make the shared
    # flow inapplicable, and pretending otherwise would be worse than the
    # duplication.

    #: Force pick_state_point's lightweight mode regardless of
    #: --pre-analysis. Haskell's layout-based scoping doesn't fit the
    #: live-variable model, so it always picks a uniformly random line.
    STATE_FORCE_LIGHTWEIGHT = False

    def _state_prepare(self, host: Seed, donor: Seed):
        """(host_body, donor_body, context) for state fusion.

        Where mutation, cross-seed name-conflict resolution and preamble
        hoisting (imports/includes — they belong at the top of the fused
        file, not wherever the splice happens to land) are applied.

        `context` is passed through untouched to _state_assemble. The
        default treats it as a list of preamble lines; a language needing
        more (Haskell carries pragmas, imports and an entry action) can put
        any object there and read it back in its own _state_assemble.
        """
        return host.content, donor.content, []

    def _state_graft_donor(self, donor_body: str, donor_point) -> str:
        """Donor text for the *fallback* graft path only (the four-segment
        path takes the whole body). Languages whose continuation must be
        cut before an unbalanced delimiter override this."""
        return donor_body

    def _state_assemble(self, context, fused_body: str, host: Seed, donor: Seed,
                        direction: str, host_point) -> str:
        """Final file content from _state_prepare's context and the fused
        body. Default: context is a list of preamble lines."""
        return ("\n".join(context) + "\n" + fused_body) if context else fused_body

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        """Language-specific metadata for the child (type, extension...)."""
        return {"type": self.LANGUAGE}

    def _build_state_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
        from .state_analysis import (pick_state_point, graft_continuation, StatePoint,
                                     interleave_segments)

        host_body, donor_body, context = self._state_prepare(host, donor)
        lightweight = self.STATE_FORCE_LIGHTWEIGHT or getattr(self, "lightweight", False)

        # --pre-analysis caches `most_complex_states` and
        # `segment_boundaries` as *line indices into the seed's original
        # content*. _state_prepare may return a body that is no longer that
        # text — every language that hoists a preamble does exactly this:
        # CPython strips module-level imports, Swift its `import` lines,
        # Rust its crate attributes and `use`s, Go its package clause. Each
        # removed line shifts every index below it, so a cut computed as
        # "between two top-level statements" lands somewhere else entirely.
        #
        # Measured on the CPython Lib corpus that put 52 of 116
        # four-segment children inside a compound statement — `if:` and
        # `class:` headers left with no body, `return` outside a function.
        #
        # Recomputing costs a scan of one body; using a stale index costs
        # the child. The cache still applies wherever _state_prepare is a
        # no-op, which is where it was doing the work anyway.
        host_meta = _current_pre_analysis(host) if host_body == host.content else {}
        donor_meta = _current_pre_analysis(donor) if donor_body == donor.content else {}
        host_cache = host_meta.get("most_complex_states")
        donor_cache = donor_meta.get("most_complex_states")
        host_bounds = host_meta.get("segment_boundaries")
        donor_bounds = donor_meta.get("segment_boundaries")

        host_point = pick_state_point(host_body, self.LANGUAGE, self.project_root,
                                      cached=host_cache,
                                      lightweight=lightweight)
        donor_point = pick_state_point(donor_body, self.LANGUAGE, self.project_root,
                                       cached=donor_cache,
                                       lightweight=lightweight)
        if host_point is None:
            lines = host_body.splitlines()
            host_point = StatePoint(max(len(lines) - 1, 0), "fallback", "", "")

        # Four-segment interleave (A_prefix + B_prefix + A_suffix + B_suffix);
        # the suffix graft is the fallback for when one side offers no legal
        # split boundary.
        seg_meta, mode_prefix = {}, "state4"
        woven = interleave_segments(
            host_body, donor_body, host_point, donor_point, self.LANGUAGE,
            tag_comment=self._tag("state"),
            a_boundaries=host_bounds,
            b_boundaries=donor_bounds)
        if woven is not None:
            fused_body, segments = woven
            seg_meta = segments.to_metadata()
        else:
            mode_prefix = "state"
            fused_body = graft_continuation(
                host_body, self._state_graft_donor(donor_body, donor_point),
                host_point, donor_point, tag_comment=self._tag("state"))

        content = self._state_assemble(context, fused_body, host, donor,
                                       direction, host_point)
        return Seed(content=content, metadata={
            "parents": [host.id, donor.id],
            **self._state_seed_metadata(host, donor),
            **seg_meta,
            "mode": f"{mode_prefix}_{host_point.category}_{direction}",
            "description": f"State-fused {host.id} <- {donor.id} ({direction})",
        })

    def fuse_state_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [self._build_state_fused(parent_a, parent_b, "ab"),
                self._build_state_fused(parent_b, parent_a, "ba")]

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """True if this strategy is worth attempting on this specific parent
        pair. Default: always viable — most strategies degrade gracefully
        (e.g. dataflow fusion falls back to an on-the-fly scan) rather than
        needing a hard precondition. Override when a strategy can determine,
        from cached pre-analysis metadata, that it would just produce a
        syntactically-unchanged no-op fuse for this pair (see
        ClangDeclarationFusionStrategy) — core/orchestrator.py's
        process_iteration uses this to drop the strategy from the pair's
        technique pool instead of wasting a compile on a no-op."""
        return True

# ==========================================
# Helpers
# ==========================================

def pick_occurrence_count() -> int:
    """
    How many occurrences of a chosen bridge variable to replace in one
    dataflow-fusion substitution: usually a single clean edge into B, rarely
    two, almost never three — occasionally widening the bridge's reach
    without making broad cross-contamination the common case.
    """
    return random.choices((1, 2, 3), weights=(89, 10, 1))[0]

def replace_random_occurrence(s, old, new):
    """
    Simple string replacement for non-sensitive contexts. Replaces a
    weighted-random number of occurrences (see pick_occurrence_count)
    rather than always exactly one.
    """
    positions = []
    start = 0
    while True:
        start = s.find(old, start)
        if start == -1:
            break
        positions.append(start)
        start += len(old)

    if not positions:
        return s

    n = min(pick_occurrence_count(), len(positions))
    # Replace right-to-left so earlier offsets stay valid as we edit.
    for pos in sorted(random.sample(positions, n), reverse=True):
        s = s[:pos] + new + s[pos + len(old):]
    return s

def replace_random_occurrence_indented(s, old, new):
    """
    Context-aware replacement that respects indentation.
    Vital for Python to prevent IndentationError. Replaces a weighted-random
    number of occurrences (see pick_occurrence_count) rather than always
    exactly one.
    """
    matches = list(re.finditer(re.escape(old), s))
    if not matches:
        return s

    n = min(pick_occurrence_count(), len(matches))
    chosen = sorted(random.sample(matches, n), key=lambda m: m.start(), reverse=True)

    for match in chosen:
        start, end = match.span()

        line_start = s.rfind('\n', 0, start) + 1
        line_content = s[line_start:start]

        indent_match = re.match(r'^(\s*)', line_content)
        indent = indent_match.group(1) if indent_match else ""

        if '\n' in new:
            lines = new.split('\n')
            indented_new = lines[0] + '\n' + '\n'.join([indent + line for line in lines[1:]])
            replacement = indented_new
        else:
            replacement = new

        s = s[:start] + replacement + s[end:]
    return s


def _current_pre_analysis(seed) -> dict:
    """The seed's cached --pre-analysis metadata, or {} when it was written
    by an older analysis (core/dryrun.PRE_ANALYSIS_VERSION). A corpus
    stamped with an old version served stale segment boundaries to every
    state fusion — the validity harness reads corpus.db directly and never
    re-analyses, so a boundary-rule fix measured as nothing for a day."""
    meta = seed.metadata or {}
    try:
        from .dryrun import PRE_ANALYSIS_VERSION
    except Exception:
        return meta
    if meta.get("pre_analysis_version") != PRE_ANALYSIS_VERSION:
        return {}
    return meta


def _unique_suffixed(host_body: str, name: str, tag: str) -> str:
    """`name_tag`, or `name_tag2`, `name_tag3`... when the host already has
    that identifier: chained fusion feeds the same donor in again, so the
    suffix from the previous round is already taken."""
    cand = f"{name}_{tag}"
    k = 2
    while re.search(r'\b' + re.escape(cand) + r'\b', host_body):
        cand = f"{name}_{tag}{k}"
        k += 1
    return cand

def rename_all_word_occurrences(s: str, old: str, new: str) -> str:
    """Rename *every* word-boundary occurrence of `old`.

    Distinct from replace_word_occurrences, which deliberately rewrites a
    weighted-random *subset* — that is what dataflow fusion wants, since a
    partial rename is the connection it is making.

    De-collision wants the opposite. Renaming a declaration but only some
    of its uses (or some uses but not the declaration) turns one
    "defined multiple times" error into a pile of "cannot find type X in
    this scope" ones. Measured on the rust-lang/rust corpus, using the
    random-subset function here produced 162 such errors per 120 fused
    files, and left the original E0428 collisions half-unfixed.
    """
    return re.sub(rf'(?<!\w){re.escape(old)}(?!\w)', new.replace('\\', '\\\\'), s)


def replace_word_occurrences(s: str, old: str, new: str, ignorecase: bool = False) -> str:
    """
    Word-boundary-safe replacement — unlike PHP's `$`-sigil or MLIR's
    `%`-sigil variables, bare identifiers (C, Swift, Fortran) have no
    unambiguous prefix, so a naive substring replace can corrupt unrelated
    identifiers or keywords that merely contain `old` as a substring (e.g.
    replacing bare `r` would turn `struct` into `styuct`, or `for` into
    `foy`). `ignorecase` is for Fortran, which is case-insensitive ('X' and
    'x' are the same identifier). Replaces a weighted-random number of
    occurrences (see pick_occurrence_count) rather than always exactly one.
    """
    flags = re.IGNORECASE if ignorecase else 0
    matches = list(re.finditer(rf'(?<!\w){re.escape(old)}(?!\w)', s, flags))
    if not matches:
        return s
    n = min(pick_occurrence_count(), len(matches))
    chosen = sorted(random.sample(matches, n), key=lambda m: m.start(), reverse=True)
    for match in chosen:
        start, end = match.span()
        s = s[:start] + new + s[end:]
    return s

# ==========================================
# Python Fusion Helpers
# ==========================================

KW = set(keyword.kwlist)
ASSIGN_RE = re.compile(r'^([A-Za-z_]\w*)\s*=', re.ASCII)
FUTURE_RE = re.compile(r'^\s*from\s+__future__\s+import\b')
TOKEN_RE  = re.compile(r'\b([A-Za-z_]\w*)\b', re.ASCII)

def collect_top_level_assigned_vars(src_text):
    """
    Returns a list of all variables assigned at the top level (indentation 0).
    """
    cands = []
    for ln in src_text.splitlines():
        if ln.startswith((" ", "\t")): continue
        m = ASSIGN_RE.match(ln)
        if m:
            name = m.group(1)
            if name not in KW:
                cands.append(name)
    return cands

def collect_bare_vars(src_text):
    out = []
    for m in TOKEN_RE.finditer(src_text):
        name = m.group(1)
        if name in KW: continue
        start, end = m.span()
        prev_ch = src_text[start-1] if start > 0 else ""
        next_ch = src_text[end] if end < len(src_text) else ""
        if prev_ch == "." or re.match(r'\s*\.', next_ch): continue
        out.append(name)
    return out

def replace_one_b_occurrence(src_text, name, replacement):
    """
    Replaces a weighted-random number of occurrences (see
    pick_occurrence_count) of a variable in B with 'replacement', handling
    indentation context for each.
    """
    if not name: return src_text, False

    patt = re.compile(rf'(?<!\.)\b{re.escape(name)}\b(?!\s*\.)')

    matches = list(patt.finditer(src_text))
    if not matches:
        return src_text, False

    n = min(pick_occurrence_count(), len(matches))
    chosen = sorted(random.sample(matches, n), key=lambda m: m.start(), reverse=True)

    for match in chosen:
        start, end = match.span()

        line_start = src_text.rfind('\n', 0, start) + 1
        indent_match = re.match(r'^(\s*)', src_text[line_start:start])
        indent = indent_match.group(1) if indent_match else ""

        final_repl = replacement
        if '\n' in replacement:
            lines = replacement.split('\n')
            final_repl = lines[0] + '\n' + '\n'.join([indent + l for l in lines[1:]])

        src_text = src_text[:start] + final_repl + src_text[end:]

    return src_text, True

MLIR_FUNC_DEF = re.compile(r'(func\.func\s+@)([A-Za-z_0-9_.$-]+)')
# Upgrade bare `func @name` (LLVM <23 syntax) to `func.func @name` in place.
# Negative lookbehind on both word chars and `.` avoids double-patching
# already-correct `func.func @` occurrences.
_MLIR_BARE_FUNC_RE = re.compile(r'(?<![\w.])func\s+@')
MLIR_GLOB_DEF = re.compile(r'(memref\.global\s+@)([A-Za-z_0-9_.$-]+)')
# Every other symbol-defining op: `gpu.module @kernel`, `gpu.func @f`,
# `llvm.func @f`, `llvm.mlir.global internal @g`, `transform.named_sequence
# @s`, `ml_program.global private mutable @v`. A --split-input-file test
# re-defines these per section just like `func.func @main`; unrenamed,
# the merged module had `gpu.module @kernel` five times ("redefinition of
# symbol", 10 of 121 mlir combined failures).
MLIR_SYM_DEF = re.compile(
    r'((?<![\w.@%])(?:[\w.]*\.)?(?:func|module|global|named_sequence)\s+'
    r'(?:(?:private|public|nested|internal|external|dso_local|constant|mutable|weak|linkonce|'
    r'linkonce_odr|hidden|thread_local|unnamed_addr|local_unnamed_addr|extern_weak|available_externally)\s+)*@)'
    r'([A-Za-z_0-9_.$-]+)')
MLIR_CONST_RE = re.compile(
    r'^\s*(%[A-Za-z0-9_.$-]+)\s*=\s*arith\.constant\s+(.*?)\s*:\s*([A-Za-z0-9_<>{}\[\], :\?*\-]+)\s*$',
    re.M
)

def mlir_rename_symbols(src: str, prefix: str):
    defs = []
    def repl_func(m):
        defs.append(m.group(2))
        return m.group(1) + prefix + m.group(2)
    out = MLIR_FUNC_DEF.sub(repl_func, src)
    def repl_glob(m):
        defs.append(m.group(2))
        return m.group(1) + prefix + m.group(2)
    out = MLIR_GLOB_DEF.sub(repl_glob, out)
    def repl_sym(m):
        if m.group(2).startswith(prefix):
            return m.group(0)                # renamed by a pass above
        defs.append(m.group(2))
        return m.group(1) + prefix + m.group(2)
    out = MLIR_SYM_DEF.sub(repl_sym, out)
    for name in sorted(set(defs), key=len, reverse=True):
        out = re.sub(r'@' + re.escape(name) + r'\b', '@' + prefix + name, out)
    return out

# File-level attribute (`#map0 = affine_map<...>`) and type (`!ty = ...`)
# alias definitions. Both seeds land in one module now, and `#map0` / `#map`
# are near-universal names in MLIR tests, so their aliases must be renamed
# the way mlir_rename_symbols renames @symbols or the second definition is a
# redefinition error.
MLIR_ALIAS_DEF = re.compile(r'^\s*([#!])([A-Za-z_][A-Za-z0-9_.$]*)\s*=', re.M)

# A defined (not merely declared) function: `func.func @name(args) -> ret {`.
# Requires the trailing `{` so bodiless declarations, which can't be the
# producer/consumer of a call bridge, don't match.
MLIR_FUNC_SIG_RE = re.compile(
    r'func\.func\s+(?:private\s+)?@(?P<name>[A-Za-z_][\w.$-]*)\s*'
    r'\((?P<args>[^)]*)\)\s*(?:->\s*(?P<ret>[^\{]+?))?\s*\{'
)


def mlir_split_top_level(text: str):
    """Split a signature's argument list on commas that aren't nested inside
    <>, () or {} — MLIR types (`memref<4x?xf32, strided<[1], offset: 0>>`)
    contain commas of their own."""
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch in '<({[':
            depth += 1
        elif ch in '>)}]':
            depth -= 1
        if ch == ',' and depth == 0:
            parts.append(''.join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if ''.join(cur).strip():
        parts.append(''.join(cur).strip())
    return parts


def mlir_rename_aliases(src: str, prefix: str) -> str:
    names = [(m.group(1), m.group(2)) for m in MLIR_ALIAS_DEF.finditer(src)]
    out = src
    # Longest first: renaming `#map` before `#map0` would corrupt `#map0`.
    for sigil, name in sorted(set(names), key=lambda p: len(p[1]), reverse=True):
        out = re.sub(re.escape(sigil) + name + r'\b', f'{sigil}{prefix}{name}', out)
    return out

def _mlir_strip_strings(code: str) -> str:
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', code)


def _mlir_bracket_delta(line: str) -> int:
    """Net open brackets on one line (`->` arrows and string contents
    ignored). Used to find the end of a multi-line alias definition."""
    code = _mlir_strip_strings(line.split('//')[0]).replace('->', '')
    return sum(code.count(o) - code.count(c) for o, c in ('<>', '{}', '()', '[]'))


def mlir_split_alias_defs(src: str):
    """Split file-scope `#alias = ...` / `!alias = ...` definitions from the
    rest of the text, keeping a definition that spans several lines
    (`#trait = {` ... `}`, `#enc = #sparse_tensor.encoding<{` ... `}>`)
    whole. Returns (alias_text, rest_text). A line-by-line split hoists
    only the first line of such a definition and leaves its body behind:
    "expected '}' in attribute dictionary" / "unbalanced '{' character in
    pretty dialect name" errors that are the assembly's fault."""
    lines = src.splitlines()
    alias, rest = [], []
    i = 0
    while i < len(lines):
        if MLIR_ALIAS_DEF.match(lines[i]):
            depth = _mlir_bracket_delta(lines[i])
            j = i
            while depth > 0 and j + 1 < len(lines):
                j += 1
                depth += _mlir_bracket_delta(lines[j])
            alias.extend(lines[i:j + 1])
            i = j + 1
        else:
            rest.append(lines[i])
            i += 1
    return "\n".join(alias), "\n".join(rest)


# `{-# dialect_resources: {...} #-}` file-metadata blocks (dense resources,
# external resources) sit after the module at file scope.
_MLIR_RESOURCE_BLOCK_RE = re.compile(r'^[ \t]*\{-#.*?#-\}[ \t]*$', re.M | re.S)


def mlir_split_resource_blocks(src: str):
    """(blocks, rest): the file-metadata blocks and the text without them."""
    blocks = [m.group(0).strip() for m in _MLIR_RESOURCE_BLOCK_RE.finditer(src)]
    return blocks, _MLIR_RESOURCE_BLOCK_RE.sub('', src)


def _mlir_split_top(s: str, sep: str = ',') -> List[str]:
    """Split on `sep` outside brackets."""
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch in '<{([':
            depth += 1
        elif ch in '>})]':
            depth -= 1
        if ch == sep and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur or parts:
        parts.append("".join(cur).strip())
    return [x for x in parts if x]


def _mlir_trailing_type(code: str):
    """(head, type_text) for an op line `head : type`, splitting at the
    last `:` outside brackets; (code, None) when there is none."""
    code = _mlir_strip_strings(code.split('//')[0]).rstrip()
    depth, cut = 0, -1
    for k, ch in enumerate(code):
        if ch in '<{([':
            depth += 1
        elif ch in '>})]':
            depth -= 1
        elif ch == ':' and depth == 0:
            cut = k
    if cut < 0:
        return code, None
    tail = code[cut + 1:].strip()
    if not tail or tail.endswith('{') or tail.endswith(','):
        return code, None
    return code[:cut], tail


_MLIR_LOAD_LIKE = ('memref.load', 'affine.load', 'vector.load', 'tensor.extract',
                   'vector.extract', 'tensor.dim', 'memref.dim', 'memref.store',
                   'affine.store', 'vector.store', 'memref.cast', 'tensor.cast',
                   'arith.cmpi', 'arith.cmpf', 'arith.select', 'vector.print',
                   'linalg.generic', 'linalg.matmul', 'linalg.fill', 'linalg.yield',
                   'memref.subview', 'tensor.extract_slice', 'tensor.insert_slice')


def mlir_result_type(code: str):
    """Best-effort result type of an SSA definition line: the `R` of a
    `: (...) -> R` function type, the `B` of `: A to B`, or the single
    trailing type of an arith-style op. None when the form is one whose
    trailing type is not the result's (loads, casts, comparisons...) or
    when the line defines several results."""
    head, ty = _mlir_trailing_type(code)
    if ty is None:
        return None
    m = re.match(r'^\s*%[A-Za-z0-9_$.]+(:\d+)?\s*=\s*(?:"?)([\w.]+)', head)
    if not m or m.group(1):
        return None
    op = m.group(2)
    fm = re.match(r'^\(.*\)\s*->\s*(.+)$', ty)
    if fm:
        res = fm.group(1).strip()
        if res.startswith('('):
            inner = _mlir_split_top(res[1:-1]) if res.endswith(')') else []
            return inner[0] if len(inner) == 1 else None
        return res
    tm = re.match(r'^(.+?)\s+to\s+(.+)$', ty)
    if tm:
        return tm.group(2).strip()
    if '->' in ty:
        res = ty.split('->', 1)[1].strip()
        return res if not res.startswith('(') else None
    if op in ('arith.cmpi', 'arith.cmpf'):
        return 'i1'
    if any(op == x or op.startswith(x + ' ') for x in _MLIR_LOAD_LIKE):
        return None
    return ty


def mlir_operand_types(code: str):
    """Best-effort {value_name: type} for the operands an op line uses:
    positional from a `: (T1, T2) -> R` function type, the shared trailing
    type for arith-style `%a, %b : T`, `index` for values inside `[...]`.
    Empty when nothing can be told."""
    head, ty = _mlir_trailing_type(code)
    if ty is None:
        return {}
    if '=' in head:
        head = head[head.index('=') + 1:]
    types = {}
    for name in re.findall(r'\[([^\]]*)\]', head):
        for v in re.findall(r'%[A-Za-z0-9_$.]+', name):
            types[v] = 'index'
    outside = re.sub(r'\[[^\]]*\]', '', head)
    values = re.findall(r'%[A-Za-z0-9_$.]+', outside)
    fm = re.match(r'^\((.*)\)\s*->', ty)
    if fm:
        tys = _mlir_split_top(fm.group(1))
        if len(tys) == len(values):
            types.update(zip(values, tys))
        return types
    if '->' in ty:
        # `%p : !llvm.ptr -> i32` (llvm.call) / `%s : memref<..> -> !desc`:
        # operands are the left side, the result the right.
        left = _mlir_split_top(ty.split('->', 1)[0].strip())
        if len(left) == len(values):
            types.update(zip(values, left))
        elif len(left) == 1:
            types.update({v: left[0] for v in values if v not in types})
        return types
    tm = re.match(r'^(.+?)\s+to\s+(.+)$', ty)
    if tm:
        ty = tm.group(1).strip()
    op = re.match(r'^\s*"?([\w.]+)', head.strip())
    if op and any(op.group(1) == x or op.group(1).startswith(x + ' ') for x in _MLIR_LOAD_LIKE):
        # loads/stores: only the memref/tensor operand has the trailing
        # type; comparisons: operands T, result i1; select: cond is i1.
        name = op.group(1)
        if name in ('arith.cmpi', 'arith.cmpf'):
            types.update({v: ty for v in values if v not in types})
        elif name == 'arith.select' and values:
            types[values[0]] = 'i1'
            types.update({v: ty for v in values[1:] if v not in types})
        elif values and name in ('memref.load', 'affine.load', 'vector.load', 'tensor.extract',
                                 'memref.store', 'affine.store', 'vector.store', 'memref.cast',
                                 'tensor.cast', 'tensor.dim', 'memref.dim', 'vector.print'):
            mem = values[-1] if name.endswith('store') and len(values) > 1 else values[0]
            if name.endswith('store') and len(values) > 1:
                mem = values[1]
            if mem not in types:
                types[mem] = ty
        return types
    # `%a, %b : T` shares one type; `%a, %b : T1, T2` lists them.
    tys = _mlir_split_top(ty)
    if len(tys) == len(values) and len(tys) > 1:
        types.update({v: t for v, t in zip(values, tys) if v not in types})
    elif len(tys) == 1:
        types.update({v: ty for v in values if v not in types})
    return types



def mlir_extract_constants(src: str):
    out = []
    for m in MLIR_CONST_RE.finditer(src):
        res, lit, ty = m.group(1), m.group(2), m.group(3).strip()
        out.append({"res": res, "lit": lit, "ty": ty, "span": m.span(), "line": m.group(0)})
    return out

_MLIR_SECTION_SEP_RE = re.compile(r'^\s*//\s*-{3,}\s*$', re.M)


def mlir_isolate_sections(src: str) -> str:
    """A `--split-input-file` test is several independent programs
    separated by `// -----` lines, and each of them freely re-defines
    `@main`, `#map` or `!ty`. Fused into one module that is a redefinition
    error, so give every section after the first its own symbol/alias
    prefix; the separators are dropped."""
    parts = _MLIR_SECTION_SEP_RE.split(src)
    if len(parts) <= 1:
        return src
    out = [parts[0]]
    for k, sec in enumerate(parts[1:], 1):
        if sec.strip():
            sec = mlir_rename_aliases(mlir_rename_symbols(sec, f"s{k}_"), f"s{k}_")
        out.append(sec)
    return "\n".join(out)


def mlir_strip_directives(src: str) -> str:
    """
    Remove FileCheck / lit test-runner directive lines from MLIR source.
    These are comment lines meaningful only to the test harness, not to
    mlir-opt.  Keeping them causes two problems:
      1. mlir_strip_outer_module sees 'module' at a non-zero offset and
         returns the source unchanged, producing illegal nested modules.
      2. --verify-diagnostics mode expects 'expected-error' annotations
         that no longer match after fusion, causing spurious failures.
    """
    _DIR_RE = re.compile(
        r'^\s*//\s*(?:RUN(?:-[A-Z]+)?:|CHECK(?:-[A-Z0-9]+)?:|XFAIL:|REQUIRES:|UNSUPPORTED:|DEFINE:|REDEFINE:|'
        r'expected-(?:error|warning|note|remark))',
        re.IGNORECASE,
    )
    lines = [ln for ln in src.splitlines() if not _DIR_RE.match(ln)]
    return "\n".join(lines)

def mlir_strip_outer_module(src: str) -> str:
    """
    Strip the outermost 'module { ... }' wrapper.
    Skips leading blank lines, // comment lines, and file-level attribute/type
    alias lines (#alias = ..., !alias = ...) so that seeds with preambles are
    handled correctly.
    Returns src unchanged when no top-level module wrapper is found.
    """
    s = src
    # Walk past leading whitespace, // comment lines, and #/! alias definitions.
    while True:
        s = s.lstrip()
        if s.startswith("//"):
            nl = s.find("\n")
            s = s[nl + 1:] if nl != -1 else ""
        elif s.startswith("#") or s.startswith("!"):
            # Skip attribute/type alias definition lines (#alias = ..., !alias = ...)
            nl = s.find("\n")
            s = s[nl + 1:] if nl != -1 else ""
        else:
            break
    if not s.startswith("module"):
        return src
    # `module attributes {...} { ... }` has *two* brace groups, and the
    # first belongs to the attribute dictionary, not to the module body.
    # Taking `find("{")` returns the attribute list as if it were the
    # body: the operations are dropped and a bare `"ttg.num-warps" = 4 :
    # i32, ...` is spliced in where code should be, which then fails to
    # parse with `expected '(' to start operand list`. Triton's corpus is
    # mostly this form — 230 of its 297 tests — so the wrong brace was
    # taken almost every time.
    lb = s.find("{")
    if lb != -1 and re.match(r'module\s+(?:@[\w$.]+\s+)?attributes\b', s):
        depth = 0
        for i, ch in enumerate(s[lb:], start=lb):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    # First `{` after the attribute dictionary closes.
                    nxt = s.find("{", i + 1)
                    lb = nxt if nxt != -1 else -1
                    break
    if lb == -1:
        return src
    depth = 0
    end = -1
    for i, ch in enumerate(s[lb:], start=lb):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end == -1:
        return src
    return s[lb + 1:end]

def mlir_outer_module_attrs(src: str) -> str:
    """The attribute dictionary of `src`'s outermost `module attributes
    {...} { ... }`, as text including the braces, or "" when there is none.
    Same preamble skipping as mlir_strip_outer_module."""
    s = src
    while True:
        s = s.lstrip()
        if s.startswith("//") or s.startswith("#") or s.startswith("!"):
            nl = s.find("\n")
            s = s[nl + 1:] if nl != -1 else ""
        else:
            break
    # `module @name attributes {...} {` is the named form of the same thing.
    m = re.match(r'module\s+(?:@[\w$.]+\s+)?attributes\s*\{', s)
    if not m:
        return ""
    depth, start = 0, m.end() - 1
    for i, ch in enumerate(s[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return ""


def mlir_merge_module_attrs(*attr_texts: str) -> str:
    """One `attributes {...}` clause from several seeds' outer modules,
    first definition of a key wins. Empty when no seed had any.

    A seed whose outer module carried `gpu.container_module` (or triton's
    `ttg.num-warps`) loses it when its body is lifted into the shared
    module the fused program uses; the verifier then rejects every op
    that requires it ("expected the closest surrounding module to have
    the gpu.container_module attribute" — 6% of dataflow failures).
    """
    seen, parts = {}, []
    for text in attr_texts:
        text = (text or "").strip()
        if not text.startswith("{"):
            continue
        body, depth, cur = text[1:-1], 0, ""
        items = []
        for ch in body:
            if ch in "{[(<":
                depth += 1
            elif ch in "}])>":
                depth -= 1
            if ch == "," and depth == 0:
                items.append(cur); cur = ""
            else:
                cur += ch
        items.append(cur)
        for item in items:
            item = item.strip()
            if not item:
                continue
            key = item.split("=", 1)[0].strip()
            if key not in seen:
                seen[key] = item
                parts.append(item)
    return ("attributes {" + ", ".join(parts) + "}") if parts else ""


# ==========================================
# Generic Strategies
# ==========================================

class GenericDataflowStrategy(FusionStrategy):
    def __init__(self, mutator: BaseMutator = None, lightweight: bool = False):
        self.mut = mutator if mutator else BaseMutator()
        # --pre-analysis off: bypass whatever parse-time dataflow-graph
        # metadata (dataflow1/dataflow2 below) this strategy would
        # otherwise consume and scan each side's names on the fly instead.
        self.lightweight = lightweight

    _LIGHTWEIGHT_VAR_RE = re.compile(r'\b[A-Za-z_]\w*\b')

    def _lightweight_vars(self, code: str) -> List[str]:
        """On-the-fly variable-name scan used in place of dataflow1/
        dataflow2 when --pre-analysis is off. Subclasses override for
        their own variable syntax (PHP's $var sigil, Fortran's
        declarations, ...)."""
        return self._LIGHTWEIGHT_VAR_RE.findall(code)

    def _lightweight_replace(self, code: str, var: str, bridge: str) -> str:
        """Substitute a weighted-random number of occurrences of `var`
        with `bridge` in `code`. Subclasses override for identifier
        syntax that needs word-boundary safety (bare C/Fortran
        identifiers, where a substring replace could corrupt an unrelated
        identifier)."""
        return replace_random_occurrence(code, var, bridge)

    # The two hooks above are this family's spelling of the base class's
    # _dataflow_names / _dataflow_replace, kept under their original names
    # so the per-language overrides below still apply.

    def _dataflow_names(self, code: str) -> List[str]:
        return self._lightweight_vars(code)

    def _dataflow_replace(self, code: str, old: str, new: str) -> str:
        return self._lightweight_replace(code, old, new)

    def interleave_code_blocks(self, code1, code2, dataflow1, dataflow2, extra_flows=None):
        """Rename one of B's variables to one of A's names.

        When --pre-analysis has built co-occurrence groups, names are drawn
        from a group rather than from a flat scan: a group is a cluster of
        identifiers that appear together, so substituting inside one tends
        to reach more of the program than a uniformly random token would.
        Without those groups (--pre-analysis off) it falls back to the
        scan, which is the same technique with a worse name pool.
        """
        if self.lightweight or not dataflow1 or not dataflow2:
            return self.rename_across(code1, code2)

        if extra_flows:
            dataflow1 = dataflow1 + extra_flows

        # Either sample any group, or take the largest on each side — the
        # largest is the most connected cluster of names.
        if random.choice([True, False]):
            group1, group2 = random.choice(dataflow1), random.choice(dataflow2)
        else:
            group1 = max(dataflow1, key=len)
            group2 = max(dataflow2, key=len)
        return self.rename_across(code1, code2, group1, group2)


class PHPFusionStrategy(GenericDataflowStrategy):
    LANGUAGE = "php"

    # PHP variables carry a $ sigil, so the *start* of a match is
    # unambiguous; the end is not. A plain substring replace of `$a`
    # also rewrites the first two characters of `$array`, and the result
    # (`$xrray`) is not a dataflow edge but a misspelt name — measured on
    # the phpt corpus it produced the "Duplicate type"/"undefined
    # variable" tail that no fusion technique intended. The word boundary
    # after the name is what keeps the rename a rename.
    _LIGHTWEIGHT_VAR_RE = re.compile(r'\$[A-Za-z_]\w*')

    # Never a rename target or source: assigning to `$this` or to an
    # auto-global is a compile-time error ("Cannot re-assign $this"),
    # so a child that does it never runs at all — the same reasoning as
    # FusionStrategy._DATAFLOW_KEYWORDS.
    _PHP_UNRENAMABLE = frozenset({
        "$this", "$GLOBALS", "$_SERVER", "$_GET", "$_POST", "$_FILES",
        "$_COOKIE", "$_SESSION", "$_REQUEST", "$_ENV", "$http_response_header",
    })

    def _lightweight_vars(self, code: str) -> List[str]:
        return [v for v in self._LIGHTWEIGHT_VAR_RE.findall(code)
                if v not in self._PHP_UNRENAMABLE]

    def rename_across(self, code_a: str, code_b: str, names_a=None, names_b=None):
        if names_a:
            names_a = [n for n in names_a if n not in self._PHP_UNRENAMABLE]
        if names_b:
            names_b = [n for n in names_b if n not in self._PHP_UNRENAMABLE]
        return super().rename_across(code_a, code_b, names_a, names_b)

    def _lightweight_replace(self, code: str, var: str, bridge: str) -> str:
        matches = list(re.finditer(re.escape(var) + r'(?!\w)', code))
        if not matches:
            return code
        n = min(pick_occurrence_count(), len(matches))
        chosen = sorted(random.sample(matches, n), key=lambda m: m.start(), reverse=True)
        for m in chosen:
            code = code[:m.start()] + bridge + code[m.end():]
        return code

    def __init__(self, project_root="projects/php", lightweight: bool = False):
        super().__init__(mutator=PHPMutator(), lightweight=lightweight)
        self.project_root = project_root
        self.apifuzz = True
        self.ini = True
        self.mutation = True
        self.stmt_fusion = False
        self.dataflow_fusion = True
        self.all_fusion = False
        self.apis = []
        self.classes = []
        self._load_apis()
        self._load_classes()

    def _load_apis(self):
        db_path = os.path.join(self.project_root, "apis.db")
        if not os.path.exists(db_path):
            return
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT name, num_params FROM functions")
            self.apis = cursor.fetchall()
            conn.close()
        except Exception as e:
            print(f"Error loading APIs: {e}")

    def _load_classes(self):
        db_path = os.path.join(self.project_root, "class.db")
        if not os.path.exists(db_path):
            return
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT id, class_name FROM classes")
            class_rows = cursor.fetchall()
            self.classes = []
            for cls in class_rows:
                cls_id = cls[0]
                cls_name = cls[1]
                cursor.execute("SELECT name FROM attributes WHERE class_id = ?", (cls_id,))
                attrs = [r[0] for r in cursor.fetchall()]
                cursor.execute("SELECT name, params_count FROM methods WHERE class_id = ?", (cls_id,))
                methods = [{'name': r[0], 'params_count': r[1]} for r in cursor.fetchall()]
                self.classes.append({'name': cls_name, 'attributes': attrs, 'methods': methods})
            conn.close()
        except Exception as e:
            print(f"Error loading Classes: {e}")

    def random_jit_mode(self):
        jit_mode = random.choice(['1254','1205'])
        return f"\nopcache.enable=1\nopcache.enable_cli=1\nopcache.jit={jit_mode}\n"

    def get_random_config(self):
        config_options = {
            "precision": random.choice([10, 12, 13, 14, 17]),
            "serialize_precision": random.choice([5, 10, 14, 15, 75, -1]),
            "memory_limit": random.choice(["100M", "256M", "512M", "128M", "6G", "-1"]),
            "max_execution_time": random.choice([0, 1, 2, 10, 12, 60]),
            "opcache.enable": random.choice([0, 1]),
            "opcache.enable_cli": random.choice([0, 1]),
            "opcache.jit": random.choice([0, 1205, 1235, 1255]),
            "error_reporting": random.choice([0, -1, "E_ALL"]),
        }
        random_key = random.choice(list(config_options.keys()))
        return f"{random_key}={config_options[random_key]}"

    def random_inis(self):
        if not self.ini: return ""
        inis = self.get_random_config() + '\n'
        if random.choice([True, False, False, False]):
            inis += self.random_jit_mode()
        return inis

    # Regex helpers for PHP symbol extraction
    _PHP_IDENT = r'[a-zA-Z_\x80-\xff][a-zA-Z0-9_\x80-\xff]*'
    _PHP_FUNC_DEF_RE = re.compile(r'(?<=function )([a-zA-Z_\x80-\xff][a-zA-Z0-9_\x80-\xff]*)')
    _PHP_CLASS_DEF_RE = re.compile(r'(?:(?<=class )|(?<=interface )|(?<=trait )|(?<=enum ))([a-zA-Z_\x80-\xff][a-zA-Z0-9_\x80-\xff]*)')
    # Only the statement forms are hoisted. `declare(ticks=1) {` and
    # `namespace X {` open a block: moving the header line alone leaves
    # its `}` orphaned ("unexpected token, expecting end of file"), and
    # both block forms are legal where they stand.
    _PHP_PREAMBLE_RE = re.compile(
        r'^\s*(?:declare\s*\([^)]*\)\s*;|namespace\s+[\w\\]+\s*;)', re.M)
    _PHP_SKIP_NAMES = frozenset({
        '__construct', '__destruct', '__toString', '__invoke', '__clone',
        '__get', '__set', '__isset', '__unset', '__call', '__callStatic',
        '__sleep', '__wakeup', '__serialize', '__unserialize', '__debugInfo',
        'get', 'set',
    })

    @staticmethod
    def _dep_dirs(*seeds) -> List[str]:
        """php-src test directories whose fixtures the child needs: each
        parent's own (`source_dir`, from the parser) plus whatever an
        intermediate child of a chained fusion already carried
        (`dep_dirs`). projects/php/driver.py links their files beside
        the program, so a parent's `require __DIR__.'/x.inc'` keeps
        working after fusion."""
        out = []
        for sd in seeds:
            meta = (sd.metadata or {}) if sd is not None else {}
            for d in ([meta.get("source_dir")] if meta.get("source_dir") else []) + list(meta.get("dep_dirs") or []):
                if d and d not in out:
                    out.append(d)
        return out

    # Statements PHP only accepts at the outermost scope. Inside the
    # try/catch that keeps one half's exception from ending the run they
    # are a parse error (`use`, `const`, `namespace`, `declare`,
    # `__halt_compiler`), or lose early binding (`function`, `class`).
    _PHP_TOPLEVEL_ONLY_RE = re.compile(
        r'^(?:use\s|const\s|namespace\b|declare\s*\(|__halt_compiler\b|#\['
        r'|(?:(?:abstract|final|readonly)\s+)*(?:function\s+&?\s*[A-Za-z_\x80-\xff]'
        r'|class\s+[A-Za-z_\x80-\xff]|interface\s|trait\s|enum\s+[A-Za-z_\x80-\xff]))')

    # The argument may be an expression (`__DIR__ . '/file.inc'`): the key
    # is its text, whitespace-normalised.
    _PHP_INCLUDE_RE = re.compile(r"\b(include|require)(_once)?(\s*\(?\s*)([^;\n]+?)(\s*\)?\s*;)")

    def _once_repeated_includes(self, body: str) -> str:
        """A helper file included twice declares its classes twice: the
        chained donor brings its `include 'X.inc';` in again ("Cannot
        redeclare class", 12 of 45 php combined failures). Every include
        of a path that occurs more than once becomes `include_once`."""
        def key(m):
            return re.sub(r"\s+", "", m.group(4))
        counts = collections.Counter(key(m) for m in self._PHP_INCLUDE_RE.finditer(body))
        repeated = {path for path, n in counts.items() if n > 1}
        if not repeated:
            return body
        return self._PHP_INCLUDE_RE.sub(
            lambda m: (m.group(1) + "_once" + m.group(3) + m.group(4) + m.group(5))
            if key(m) in repeated else m.group(0), body)

    def _wrap_php_body(self, body: str) -> str:
        """Wrap the executable statements of a fused body in try/catch so
        an exception in one half does not end the program, while every
        statement PHP only accepts at the outermost scope stays there.

        One try around the whole body — the previous form — was a parse
        error for the 371 seeds that begin with `use Random\\Randomizer;`
        and the 426 declaring a top-level `const`, on every strategy. It
        also stopped the whole child at the first exception, so a donor
        placed after a throwing statement never ran at all. Wrapping each
        run of ordinary statements separately keeps both properties: a
        declaration is early-bound as in the seed it came from, and the
        statements after a throw still execute.
        """
        body = self._once_repeated_includes(body)
        stmts = self._split_statements(body)
        if not stmts:
            return body
        out, run = [], []

        def flush():
            if run:
                out.append("try {\n" + "\n".join(run) + "\n} catch (\\Throwable $_ffl_e) {}")
                run.clear()

        for stmt in stmts:
            # A fusion tag or a seed comment may precede the declaration
            # inside the same statement unit; classify by the code.
            head = re.sub(r'^(?:\s*(?://[^\n]*|#(?!\[)[^\n]*|/\*.*?\*/)\s*)*', '', stmt, flags=re.S)
            if self._PHP_TOPLEVEL_ONLY_RE.match(head.lstrip()):
                flush()
                out.append(stmt)
            else:
                run.append(stmt)
        flush()
        return "\n".join(out)

    # A corpus seed's `content` is the bare --FILE-- section (the parser
    # strips the envelope); a child's `content` is a whole .phpt. A
    # chained fusion feeds the latter back in as a parent, and before this
    # the second technique spliced `--TEST--`/`--FILE--`/`--EXPECT--`
    # lines into the program: 84% of combined-mode children failed with
    # "Unmatched '}'" while every single technique was at 86-89%.
    _PHPT_FILE_SECTION_RE = re.compile(
        r'^--FILE--[ \t]*\n(.*?)(?=^--[A-Z_]+--[ \t]*$|\Z)', re.M | re.S)
    _PHPT_INI_SECTION_RE = re.compile(
        r'^--INI--[ \t]*\n(.*?)(?=^--[A-Z_]+--[ \t]*$|\Z)', re.M | re.S)

    @classmethod
    def _seed_php_code(cls, seed: Seed) -> str:
        content = seed.content or ""
        m = cls._PHPT_FILE_SECTION_RE.search(content)
        return m.group(1) if m else content

    @classmethod
    def _seed_ini(cls, seed: Seed) -> str:
        meta = seed.metadata or {}
        if meta.get("configuration"):
            return str(meta["configuration"])
        m = cls._PHPT_INI_SECTION_RE.search(seed.content or "")
        return m.group(1).strip() if m else ""

    def _extract_preamble(self, code: str):
        """Split code into (preamble_lines, rest) where preamble contains declare/namespace."""
        preamble, rest = [], []
        for line in code.splitlines():
            if self._PHP_PREAMBLE_RE.match(line):
                preamble.append(line.strip())
            else:
                rest.append(line)
        return preamble, '\n'.join(rest)

    _PHP_TOPLEVEL_DECL_RE = re.compile(
        r'^(?:(?:abstract|final|readonly)\s+)*'
        r'(?:function\s+&?\s*|class\s+|interface\s+|trait\s+|enum\s+)'
        r'([a-zA-Z_\x80-\xff][a-zA-Z0-9_\x80-\xff]*)')

    def _extract_top_level_names(self, code: str):
        """Functions and classes declared at the top level of `code`.

        Only those can collide between two seeds — a method named `test`
        inside class A and one inside class B coexist. Scanning every
        `function X` regardless of depth (the previous rule) put method
        names into the conflict set, and renaming a method's declaration
        while its `->test()` call sites stay put breaks the donor.
        """
        names = set()
        for stmt in self._split_statements(code):
            # Skip a leading fusion tag / seed comment / attribute so the
            # declaration behind it is still seen.
            head = re.sub(r'^(?:\s*(?://[^\n]*|#(?!\[)[^\n]*|/\*.*?\*/|#\[[^\n]*))*', '', stmt, flags=re.S)
            m = self._PHP_TOPLEVEL_DECL_RE.match(head.lstrip())
            if m:
                names.add(m.group(1))
        return names - self._PHP_SKIP_NAMES

    _PHP_TAG_RE = re.compile(r"\s*//\s*\w+ fusion\s*$", re.M)

    def _drop_verbatim_php_decls(self, code_a: str, code_b: str) -> str:
        """Chained fusion: a donor function/class declaration the host
        already holds verbatim (tags stripped) is dropped, not renamed —
        the host's copy serves the donor's calls ("Cannot redeclare
        function", the remainder of php's combined duplicates)."""
        host = self._PHP_TAG_RE.sub('', code_a)
        stmts = self._split_statements(code_b)
        if not stmts:
            return code_b
        kept, dropped = [], 0
        for stmt in stmts:
            head = re.sub(r'^(?:\s*(?://[^\n]*|#(?!\[)[^\n]*|/\*.*?\*/|#\[[^\n]*))*', '', stmt, flags=re.S)
            text = self._PHP_TAG_RE.sub('', stmt).strip()
            if (self._PHP_TOPLEVEL_DECL_RE.match(head.lstrip()) and len(text) >= 20
                    and text in host):
                dropped += 1
                continue
            kept.append(stmt)
        if not dropped:
            return code_b
        return "\n".join(kept)

    def _resolve_name_conflicts(self, code_a: str, code_b: str) -> str:
        """Rename functions/classes in code_b that clash with names in code_a.

        Two seeds that both declare `function test()` or `class A` — the
        commonest names in a test suite — cannot share a file: "Cannot
        redeclare" is a compile-time fatal, so neither half runs. Renaming
        B's declaration and its references keeps both halves executing.

        The previous pattern excluded a preceding space from the match,
        which is exactly what precedes every declaration (`function test`,
        `class A`, `new A`) — so it never renamed anything but a name at
        the start of a line, and the collisions it was written for were
        left in place. Measured on the phpt corpus, "Cannot redeclare" was
        the fourth-largest failure class of combined fusion.
        """
        code_b = self._drop_verbatim_php_decls(code_a, code_b)
        names_a = self._extract_top_level_names(code_a)
        conflicts = names_a & self._extract_top_level_names(code_b)
        if not conflicts:
            return code_b
        result = code_b
        for name in sorted(conflicts, key=len, reverse=True):
            # A chained fusion fuses the same donor twice, so `name_ffl`
            # may already be declared in the host; take the first suffix
            # that is not.
            new_name = name + '_ffl'
            k = 2
            while new_name in names_a or re.search(rf'\b{re.escape(new_name)}\b', code_a):
                new_name = f"{name}_ffl{k}"
                k += 1
            # Not a variable ($name), a member (->name, ::name), a
            # namespace-qualified part (\name), or text inside quotes.
            result = re.sub(
                rf'(?<![-\w$>.:\'"`\\])\b{re.escape(name)}\b',
                new_name,
                result,
            )
            # A string that is exactly the name is a reference to it —
            # `new ReflectionClass('Foo')`, `class_exists('Foo')`,
            # `call_user_func('test')` — and must follow the rename, or
            # the donor throws "Class Foo does not exist".
            result = re.sub(
                rf'([\'"]){re.escape(name)}\1',
                lambda m: m.group(1) + new_name + m.group(1),
                result,
            )
        return result

    def _instrumentation_classfuzz(self, defined_vars) -> Tuple[str, str, List[str]]:
        if not self.classes: return "", "", []
        _after_instrument = []
        new_vars = []
        try:
            class_info = random.choice(self.classes)
            class_name = class_info['name']
            # Wrap constructor in try/catch — many classes require constructor args.
            pre_str = (
                f"\ntry {{ $cls = new {class_name}(); }}"
                f" catch (\\Throwable $_e) {{ $cls = new stdClass(); }}\n"
            )
            new_vars.append("$cls")
            if class_info['attributes']:
                attr_name = random.choice(class_info['attributes'])
                pre_str += f"try {{ $clsAttr=$cls->{attr_name}; }} catch (\\Throwable $_e) {{}}\n"
                new_vars.append("$clsAttr")
            if class_info['methods']:
                method_info = random.choice(class_info['methods'])
                method_name = method_info['name']
                params_count = method_info['params_count']
                vars_pool = defined_vars if defined_vars else ["'test'", "0"]
                for _ in range(5):
                    args = [random.choice(vars_pool) for _ in range(params_count)]
                    _call = f"$cls->{method_name}({','.join(args)});"
                    _wrapper = f"try {{ {_call} }} catch (\\Throwable $e) {{}};"
                    _after_instrument.append(_wrapper)
                _after_str = '\n'.join(_after_instrument) + '\n'
            else:
                _after_str = ""
            return pre_str, _after_str, new_vars
        except Exception:
            return "", "", []

    def select_random_function(self):
        if not self.apis: return "var_dump", 1
        return random.choice(self.apis)

    def _instrumentation_apifuzz(self, defined_vars):
        if not self.apis: return ""
        _instruments = []
        func, param_num = self.select_random_function()
        vars_pool = defined_vars if defined_vars else ["'test'", "0", "null"]
        for _ in range(5):
            args = []
            for _ in range(param_num):
                args.append(random.choice(vars_pool))
            _call = f"{func}({','.join(args)});"
            _wrapper = f"try {{ {_call} }} catch (\\Throwable $e) {{}};"
            _instruments.append(_wrapper)
        return '\n'.join(_instruments) + '\n'

    # ── Statement Fusion helpers ──────────────────────────────────

    _PHP_VAR_RE = re.compile(r'\$[a-zA-Z_\x80-\xff][a-zA-Z0-9_\x80-\xff]*')
    _PHP_FUNC_CALL_RE = re.compile(r'(?<![->:])\b([a-zA-Z_\x80-\xff][a-zA-Z0-9_\x80-\xff]*)\s*\(')
    _PHP_NEW_RE = re.compile(r'\bnew\s+([a-zA-Z_\x80-\xff][a-zA-Z0-9_\x80-\xff]*)')
    _PHP_ASSIGN_RE = re.compile(r'(\$[a-zA-Z_\x80-\xff][a-zA-Z0-9_\x80-\xff]*)\s*=[^=]')
    _PHP_COMPOUND_KW = re.compile(
        r'^\s*(?:function\s|class\s|interface\s|trait\s|enum\s|abstract\s+class\s'
        r'|if\s*\(|else\s*\{|elseif\s*\(|else\s+if\s*\('
        r'|for\s*\(|foreach\s*\(|while\s*\(|do\s*\{'
        r'|switch\s*\(|match\s*\('
        r'|try\s*\{|catch\s*\(|finally\s*\{)')
    _PHP_NORM_VAR = re.compile(r'\$[a-zA-Z_\x80-\xff][a-zA-Z0-9_\x80-\xff]*')
    _PHP_NORM_STR = re.compile(r"(?:\"[^\"]*\"|'[^']*')")
    _PHP_NORM_NUM = re.compile(r'\b\d+(?:\.\d+)?\b')

    _PHP_CONTINUATION_RE = re.compile(
        r'^\s*(?:catch\s*\(|finally\s*\{|else\s*\{|elseif\s*\(|else\s+if\s*\()')

    _PHP_SPLIT_INTERESTING_RE = re.compile(r'[\\\'"#/<(){};]')
    # _PHP_CONTINUATION_RE without its `^`: Pattern.match(code, k) keeps
    # `^` anchored to the real start of the string, not to k.
    _PHP_CONTINUATION_AT_RE = re.compile(
        r'\s*(?:catch\s*\(|finally\s*\{|else\s*\{|elseif\s*\(|else\s+if\s*\()')

    @classmethod
    def _split_statements(cls, code: str) -> List[str]:
        """Split PHP code into statement units respecting brace/paren depth
        and string literals.  Compound blocks (functions, classes, control
        structures including try/catch/finally and if/elseif/else chains)
        are kept as single units.

        Span-copying scanner: one compiled regex finds the next character
        that can change the splitter's state and the text in between is
        copied as a slice, instead of appending every character of the
        program to a list one at a time under the GIL. Output identical."""
        statements: List[str] = []
        current: List[str] = []
        brace_depth = 0
        paren_depth = 0
        n = len(code)
        find = cls._PHP_SPLIT_INTERESTING_RE.search
        cont = cls._PHP_CONTINUATION_AT_RE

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
                # Outside a literal a backslash is an ordinary character.
                current.append(ch)
                i += 1
                continue

            if ch == "'" or ch == '"':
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

            # ── comments ──
            if ch == '/' and nch == '/':
                nl = code.find('\n', j)
                k = n if nl == -1 else nl
                current.append(code[j:k])
                i = k
                continue
            if ch == '#' and nch != '[':
                nl = code.find('\n', j)
                k = n if nl == -1 else nl
                current.append(code[j:k])
                i = k
                continue
            if ch == '/' and nch == '*':
                e = code.find('*/', j + 2)
                k = n if e == -1 else e + 2
                current.append(code[j:k])
                i = k
                continue

            # ── heredoc / nowdoc ──
            if ch == '<' and code.startswith('<<<', j):
                current.append('<<<')
                k = j + 3
                tag_start = k
                while k < n and code[k] not in ('\n', '\r'):
                    k += 1
                heredoc_tag = code[tag_start:k].strip().strip("'\"")
                current.append(code[tag_start:k])
                # The body runs to the line that is exactly the tag
                # (followed by `;`, a newline, or only whitespace to EOF).
                p = k
                closed = False
                while p < n:
                    nl = code.find('\n', p)
                    if nl == -1:
                        break
                    rest_start = nl + 1
                    if (code.startswith(heredoc_tag + ';', rest_start)
                            or code.startswith(heredoc_tag + '\n', rest_start)
                            or code[rest_start:].rstrip() == heredoc_tag):
                        # body up to and including this newline, then the tag
                        current.append(code[k:rest_start])
                        e = rest_start + len(heredoc_tag)
                        current.append(code[rest_start:e])
                        if e < n and code[e] == ';':
                            current.append(';')
                            e += 1
                        i = e
                        closed = True
                        break
                    p = nl + 1
                if not closed:
                    current.append(code[k:])
                    i = n
                continue

            if ch == '/' or ch == '#' or ch == '<':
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
                    if k < n and code[k] == ';':
                        current.append(code[j + 1:k + 1])
                        i = k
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
        """Return (defines: set, uses: set) for a single PHP statement.
        'defines' = variable assignments + function/class declarations.
        'uses'    = variables and user-defined function/class references
                    that appear but are not the assignment target."""
        defines = set()
        uses = set()

        # Function / class / interface / trait / enum definitions
        for name in self._PHP_FUNC_DEF_RE.findall(stmt):
            if name not in self._PHP_SKIP_NAMES:
                defines.add(name)
        for name in self._PHP_CLASS_DEF_RE.findall(stmt):
            if name not in self._PHP_SKIP_NAMES:
                defines.add(name)

        # Variable assignments: $x = ...
        for m in self._PHP_ASSIGN_RE.finditer(stmt):
            defines.add(m.group(1))

        # All variables referenced
        all_vars = set(self._PHP_VAR_RE.findall(stmt))
        uses |= all_vars

        # Function calls (user-defined, not builtins — we can't distinguish
        # perfectly, but that's fine: extra edges just add ordering constraints)
        for m in self._PHP_FUNC_CALL_RE.finditer(stmt):
            uses.add(m.group(1))

        # new ClassName
        for m in self._PHP_NEW_RE.finditer(stmt):
            uses.add(m.group(1))

        return defines, uses

    def _normalize_stmt(self, stmt: str) -> str:
        """Normalize a statement for similarity comparison:
        strip variable names, string literals, and numeric literals."""
        s = self._PHP_NORM_VAR.sub('$_', stmt)
        s = self._PHP_NORM_STR.sub('"_"', s)
        s = self._PHP_NORM_NUM.sub('0', s)
        return s

    @staticmethod
    def _token_similarity(norm_a: str, norm_b: str) -> float:
        """Jaccard similarity on whitespace-split tokens of normalized statements."""
        toks_a = set(norm_a.split())
        toks_b = set(norm_b.split())
        if not toks_a and not toks_b:
            return 1.0
        intersection = toks_a & toks_b
        union = toks_a | toks_b
        return len(intersection) / len(union) if union else 0.0

    def _dependency_graph_interleave(self, stmts_a: List[str], stmts_b: List[str]) -> List[str]:
        """Interleave statements from seed A and seed B using dependency-graph
        topological sort with token-similarity tie-breaking.

        1. Build a dependency DAG across all statements (A ∪ B).
        2. Topologically sort: at each step, among ready statements (all
           dependencies met), pick the one most similar to the last emitted
           statement (with randomness in the top-k for diversity).
        3. The result is a valid interleaving that respects def-use order
           and clusters structurally similar statements.
        """
        # Tag each statement with its origin for bookkeeping
        tagged = [(s, 'a') for s in stmts_a] + [(s, 'b') for s in stmts_b]
        n = len(tagged)
        if n == 0:
            return []

        # Pre-compute defines/uses and normalized forms
        info = []
        for stmt, origin in tagged:
            defines, uses = self._stmt_defines_uses(stmt)
            norm = self._normalize_stmt(stmt)
            info.append({
                'stmt': stmt,
                'origin': origin,
                'defines': defines,
                'uses': uses,
                'norm': norm,
            })

        # Build dependency edges: stmt j depends on stmt i if j uses
        # something i defines.  We only add the edge to the *last* definer
        # within the same seed to avoid over-constraining across seeds
        # (cross-seed deps don't exist in the original programs).
        # However, for function/class names we add cross-seed edges too,
        # since a call to a function defined in the other seed must come after.
        deps = [set() for _ in range(n)]  # deps[j] = set of indices j depends on

        # Map: name → list of (index, origin) that define it
        def_map: Dict[str, List[Tuple[int, str]]] = {}
        for i, inf in enumerate(info):
            for name in inf['defines']:
                def_map.setdefault(name, []).append((i, inf['origin']))

        for j, inf_j in enumerate(info):
            for name in inf_j['uses']:
                if name not in def_map:
                    continue
                definers = def_map[name]
                for di, d_origin in definers:
                    if di == j:
                        continue
                    # Same-seed edge: always add (preserves original order intent)
                    if d_origin == inf_j['origin']:
                        deps[j].add(di)
                    else:
                        # Cross-seed edge: only for function/class definitions
                        # (not variables — cross-seed variable refs are intentionally
                        # invalid to stress the interpreter)
                        if not name.startswith('$'):
                            deps[j].add(di)

        # Topological sort with similarity tie-breaking
        emitted = [False] * n
        emit_count = [0]  # use list for mutability in nested func
        result: List[str] = []

        # in-degree for each node
        in_degree = [len(d) for d in deps]

        # reverse map: who depends on me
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
                # Score each ready statement by similarity to the last emitted
                scored = []
                for ri in ready:
                    sim = self._token_similarity(last_norm, info[ri]['norm'])
                    scored.append((sim, ri))
                scored.sort(key=lambda x: -x[0])
                # Pick from top-3 for diversity
                top_k = min(3, len(scored))
                pick_idx = random.choice([s[1] for s in scored[:top_k]])

            ready.remove(pick_idx)
            emitted[pick_idx] = True
            result.append(info[pick_idx]['stmt'])
            last_norm = info[pick_idx]['norm']

            # Unblock dependents
            for dep_j in dependents[pick_idx]:
                in_degree[dep_j] -= 1
                if in_degree[dep_j] == 0 and not emitted[dep_j]:
                    ready.append(dep_j)

        # If there are remaining statements (cycles — shouldn't happen with
        # valid seeds, but be defensive), append them in original order
        for i in range(n):
            if not emitted[i]:
                result.append(info[i]['stmt'])

        return result

    def _stmt_cross_replace_variable(self, code: str, vars_a: List[str], vars_b: List[str]) -> str:
        """Pick one random variable from B's set and replace one random
        occurrence with a random variable from A's set."""
        if not vars_a or not vars_b:
            return code
        var_b = random.choice(vars_b)
        var_a = random.choice(vars_a)
        if var_a == var_b:
            return code
        return replace_random_occurrence(code, var_b, var_a)

    _PHP_BLOCK_HEAD_RE = re.compile(
        r'^\s*(?:function\s|class\s|interface\s|trait\s|enum\s|abstract\s+class\s'
        r'|if\s*\(|elseif\s*\(|else\s*\{'
        r'|for\s*\(|foreach\s*\(|while\s*\(|do\s*\{'
        r'|switch\s*\(|match\s*\('
        r'|try\s*\{|catch\s*\(|finally\s*\{)')

    @staticmethod
    def _find_outermost_brace_body(stmt: str):
        """Find the span of the outermost { body } in a statement.
        Returns (body_start, body_end) indices into stmt where body_start
        is the index after '{' and body_end is the index of the matching '}'.
        Returns None if no brace block found."""
        in_sq = False
        in_dq = False
        escaped = False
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
        """Pick a random compound block from stmts, inject 1-3 random atomic
        statements (also from stmts) into its body at a random position.
        Returns the modified statement list."""
        candidates = []
        atomic = []
        for idx, s in enumerate(stmts):
            if self._PHP_BLOCK_HEAD_RE.match(s) and '{' in s:
                span = self._find_outermost_brace_body(s)
                if span:
                    body_start, body_end = span
                    body = s[body_start:body_end].strip()
                    if len(body) > 5:
                        candidates.append((idx, body_start, body_end))
            else:
                if s.strip():
                    atomic.append((idx, s))

        if not candidates or not atomic:
            return stmts

        target_idx, body_start, body_end = random.choice(candidates)
        target = stmts[target_idx]
        body = target[body_start:body_end]

        # Pick 1-3 atomic statements (not the target itself) to inject
        donors = [(i, s) for i, s in atomic if i != target_idx]
        if not donors:
            return stmts
        n_inject = min(random.randint(1, 3), len(donors))
        chosen = random.sample(donors, n_inject)
        inject_stmts = [s for _, s in chosen]

        # Find injection point: split body into lines, pick a random line boundary
        body_lines = body.split('\n')
        insert_pos = random.randint(0, len(body_lines))

        # Detect indentation from existing body lines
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
        """Statement fusion: split both seeds into statements, interleave
        via dependency-graph topological sort with similarity tie-breaking,
        optionally inject statements into compound block bodies,
        then cross-replace one variable."""
        stmts_a = self._split_statements(clean1)
        stmts_b = self._split_statements(clean2)

        if not stmts_a and not stmts_b:
            return clean1 + '\n' + clean2

        interleaved = self._dependency_graph_interleave(stmts_a, stmts_b)

        # Block injection pass: inject atomic statements into a compound block body
        if random.random() < 0.3:
            interleaved = self._inject_into_block(interleaved)

        fused_code = '\n'.join(interleaved)

        # Cross-replace one variable from B with one from A
        fused_code = self._stmt_cross_replace_variable(fused_code, vars1, vars2)

        return fused_code

    # Matches goto jump and label statements that break when merged across seeds.
    _PHP_GOTO_RE = re.compile(r'^\s*goto\s+\w+\s*;.*$', re.M)
    _PHP_LABEL_RE = re.compile(r'^\s*\w+\s*:\s*$', re.M)

    _PHP_REOPEN_RE = re.compile(r'<\?(?:php\b|=|(?![a-zA-Z]))')
    _PHP_HEREDOC_RE = re.compile(
        r'<<<[ \t]*(["\']?)([A-Za-z_]\w*)\1[ \t]*\r?\n.*?^[ \t]*\2\b', re.M | re.S)

    def _inline_html_to_echo(self, code: str) -> str:
        """Turn `?> html <?php` spans into `echo 'html';`.

        A .phpt commonly ends with `?>\nDONE` (or `===DONE===`), and a
        few switch in and out of PHP mode mid-file. Once the code sits
        inside a try block, a `?>` ends PHP mode with the block open, and
        the `} catch` that closes it is inline HTML: "Unclosed '{'" on
        every such child. Inline HTML *is* output in PHP, so echoing it
        keeps the program's behaviour while keeping the parser in PHP
        mode. `<?= expr ?>` becomes `echo expr;` for the same reason.
        """
        if '?>' not in code:
            return code
        from .state_analysis import _lexical_mask
        mask = _lexical_mask(code, 'php')
        # The shared lexer knows quotes and comments but not heredocs,
        # and `<<<XML ... <?xml version="1.0"?> ... XML;` is a common
        # fixture in DOM/XML tests: the `?>` inside is string content.
        for m in self._PHP_HEREDOC_RE.finditer(code):
            for k in range(m.start(), m.end()):
                mask[k] = False
        out, i, n = [], 0, len(code)
        while i < n:
            j = code.find('?>', i)
            while j != -1 and not mask[j]:
                j = code.find('?>', j + 2)
            if j == -1:
                out.append(code[i:])
                break
            out.append(code[i:j])
            m = self._PHP_REOPEN_RE.search(code, j + 2)
            html = code[j + 2:m.start()] if m else code[j + 2:]
            if html.startswith('\n'):
                html = html[1:]          # the newline right after ?> is eaten by PHP
            if html.strip():
                out.append("\necho '" + html.replace('\\', '\\\\').replace("'", "\\'") + "';\n")
            else:
                out.append("\n")
            if m is None:
                break
            if m.group(0) == '<?=':
                out.append("echo ")
                i = m.end()
                k = code.find('?>', i)
                expr = code[i:k] if k != -1 else code[i:]
                out.append(expr.strip().rstrip(';') + ";")
                i = (k + 2) if k != -1 else n
                # any html after this ?> is handled by the loop
                continue
            i = m.end()
        return "".join(out)

    def clean_php_header_tail(self, phpcode):
        s = phpcode.strip()
        for tag in ("===DONE===", "==DONE==", "Done"):
            if s.endswith(tag): s = s[: -len(tag)]
        s = s.strip()
        if s.startswith('<?php'): s = s[5:].lstrip()
        if s.endswith('?>'):      s = s[:-2].rstrip()
        s = self._inline_html_to_echo(s)
        # Remove goto/label pairs — labels from one seed become dangling when
        # the corresponding goto ends up in the other seed after fusion.
        s = self._PHP_GOTO_RE.sub('', s)
        s = self._PHP_LABEL_RE.sub('', s)
        return '\n' + s + '\n'

    def adhoc_syntax_patch(self, phpt):
        phpt = phpt.replace('echo "Done"\n', 'echo "Done";\n')
        return phpt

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

    def _build_fused_test(self, parent_a, parent_b, mode):
        """Build a single fused test for a specific mode.
        mode is one of: 'stmt_ab', 'stmt_ba', 'df_ab', 'df_ba'."""
        phpcode1 = self._seed_php_code(parent_a)
        phpcode2 = self._seed_php_code(parent_b)
        meta1 = parent_a.metadata
        meta2 = parent_b.metadata
        variable1 = meta1.get('variables', [])
        variable2 = meta2.get('variables', [])
        dataflow1 = meta1.get('dataflows', [])
        dataflow2 = meta2.get('dataflows', [])
        # Strip the `<?php` / `?>` envelope *before* mutating, as the
        # state and declaration paths already do: mutating first let the
        # spaceship rule turn `<?php` into `<=>?php`.
        clean1 = self.clean_php_header_tail(phpcode1)
        clean2 = self.clean_php_header_tail(phpcode2)
        if self.mutation:
            clean1 = self.mut.mutate(clean1)
            clean2 = self.mut.mutate(clean2)

        preamble1, clean1 = self._extract_preamble(clean1)
        preamble2, clean2 = self._extract_preamble(clean2)
        preamble_lines = list(dict.fromkeys(preamble1 + preamble2))
        preamble_code = '\n'.join(preamble_lines)

        clean2 = self._resolve_name_conflicts(clean1, clean2)

        _pre_cls = ""
        _after_cls = ""
        extra_class_flows = []
        all_vars = variable1 + variable2
        if random.random() < 0.2:
            _pre_cls, _after_cls, class_vars = self._instrumentation_classfuzz(all_vars)
            if class_vars:
                extra_class_flows = [class_vars]
                all_vars.extend(class_vars)

        if mode == 'stmt_ab':
            fused_body = self._statement_fuse(clean1, clean2, variable1, variable2)
            inner = f"{_pre_cls}\n{fused_body}\n"
        elif mode == 'stmt_ba':
            fused_body = self._statement_fuse(clean2, clean1, variable2, variable1)
            inner = f"{_pre_cls}\n{fused_body}\n"
        elif mode == 'df_ab':
            new_code1, new_code2 = self.interleave_code_blocks(
                clean1, clean2, dataflow1, dataflow2,
                extra_flows=extra_class_flows)
            inner = f"{_pre_cls}\n{new_code1}\n{new_code2}\n"
            if (new_code1, new_code2) == (clean1, clean2):
                mode = 'df_none_ab'      # no edge made: the plain combination
        elif mode == 'df_ba':
            new_code2, new_code1 = self.interleave_code_blocks(
                clean2, clean1, dataflow2, dataflow1,
                extra_flows=extra_class_flows)
            inner = f"{_pre_cls}\n{new_code1}\n{new_code2}\n"
            if (new_code1, new_code2) == (clean1, clean2):
                mode = 'df_none_ba'
        else:
            raise ValueError(f"Unknown mode: {mode}")

        _inst_api = ""
        if self.apifuzz and random.random() < 0.2:
            _inst_api = self._instrumentation_apifuzz(all_vars)
        _inst_dump = "\nvar_dump(get_defined_vars());\n"

        inner += f"{_inst_dump}\n{_inst_api}\n{_after_cls}"
        php_body = f"{preamble_code}\n{self._wrap_php_body(inner)}\n"
        fused_file = f"\n--FILE--\n<?php\n{php_body}"
        desc = f"--TEST--\nFused {parent_a.id} + {parent_b.id} ({mode})\n"
        conf = f"\n--INI--\n{self._seed_ini(parent_a)}\n{self._seed_ini(parent_b)}\n{self.random_inis()}\n"
        ext = ""
        if meta1.get('extension') or meta2.get('extension'):
            ext = f"\n--EXTENSION--\n{meta1.get('extension','')}\n{meta2.get('extension','')}\n"
        expect = "\n--EXPECT--\nthis is a flowfusion test\n"
        fused_test = f"{desc}{conf}{ext}{fused_file}{expect}"
        fused_test = re.sub("\n+", "\n", fused_test)
        fused_test = self.adhoc_syntax_patch(fused_test)
        return Seed(content=fused_test, metadata={
            "parents": [parent_a.id, parent_b.id],
            "type": "phpt",
            "mode": mode,
            "dep_dirs": self._dep_dirs(parent_a, parent_b),
            "description": f"Fused {parent_a.id} + {parent_b.id} ({mode})",
        })


class PHPStateFusionStrategy(PHPFusionStrategy):
    """
    State fusion for PHP (core/state_analysis.py): grafts one seed's
    continuation into the other's state at a profiled *most complex state*
    (resource release / type conversion / exception boundary) rather than
    bridging a single value through --dataflow-fusion's shared variable,
    or interleaving whole statements by dependency graph like PHP's
    existing --state-fusion mode. Picks an intermediate program point in
    each seed instead of only ever combining seeds at their final state,
    per the design's "richer search space" argument for state fusion.
    """

    def _state_prepare(self, host: Seed, donor: Seed):
        host_code = self.clean_php_header_tail(self._seed_php_code(host))
        donor_code = self.clean_php_header_tail(self._seed_php_code(donor))
        if self.mutation:
            host_code = self.mut.mutate(host_code)
            donor_code = self.mut.mutate(donor_code)
        # `declare(strict_types=1)` must be the very first statement and
        # `namespace X;` must precede any code, so both are hoisted out of
        # the bodies and re-emitted at the top of the child — the same
        # rule the dataflow path applies. Interleaving segments with the
        # declare left in place produced "strict_types declaration must be
        # the very first statement" on 9% of state-fusion failures.
        pre_h, host_code = self._extract_preamble(host_code)
        pre_d, donor_code = self._extract_preamble(donor_code)
        preamble = list(dict.fromkeys(pre_h + pre_d))
        return host_code, self._resolve_name_conflicts(host_code, donor_code), preamble

    def _state_assemble(self, preamble, fused_body, host, donor, direction, host_point):
        """Rebuild the .phpt envelope the driver expects, with the fused
        body wrapped so an exception in one half doesn't mask the other."""
        preamble_code = ("\n".join(preamble) + "\n") if preamble else ""
        php_body = f"{preamble_code}{self._wrap_php_body(fused_body)}\n"
        desc = (f"--TEST--\nState-fused {host.id} <- {donor.id} "
                f"({direction}, {host_point.category})\n")
        # The parents' own INI (opcache, memory_limit, error_reporting...)
        # is what their code was written against; the dataflow path
        # already carries it, and without it a seed that needs
        # `opcache.enable_cli=1` fails for a reason unrelated to fusion.
        conf = f"\n--INI--\n{self._seed_ini(host)}\n{self._seed_ini(donor)}\n{self.random_inis()}\n"
        fused_test = re.sub("\n+", "\n",
                            f"{desc}{conf}\n--FILE--\n<?php\n{php_body}"
                            f"\n--EXPECT--\nthis is a flowfusion test\n")
        return self.adhoc_syntax_patch(fused_test)

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        return {"type": "phpt", "dep_dirs": self._dep_dirs(host, donor)}

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_state_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [
            self._build_state_fused(parent_a, parent_b, "ab"),
            self._build_state_fused(parent_b, parent_a, "ba"),
        ]


class PHPDeclarationFusionStrategy(PHPFusionStrategy):
    """
    Declaration fusion for PHP: makes an extensible declaration expression
    in one seed refer to a declaration in the other, rather than bridging
    a runtime value. Two primitives:

    - base_ref: inject a donor class/interface name into a host class's
      `implements` list (or interface's `extends` list, which is the only
      form PHP allows for interface-to-interface inheritance).
    - trait_use: insert a `use DonorName;` as the first statement in a
      host class/trait body.

    Both can produce a "fatal error" purely from the class declaration
    executing (unresolvable interface, `use` on a non-trait, incompatible
    method signatures) — no call into the class is needed, matching the
    paper's declare/compile-time trigger for declaration fusion. The
    donor's declaration is placed first so it's defined by the time the
    host's class statement executes (PHP resolves `implements`/`extends`
    when the class declaration runs, same top-to-bottom order as any
    other statement).
    """

    _PHP_CLASS_HEADER_RE = re.compile(
        r'\b(?P<kind>class|interface|trait)\s+(?P<name>[A-Za-z_]\w*)'
        r'(?P<extends>\s+extends\s+[A-Za-z_][\w\\,\s]*?)?'
        r'(?P<implements>\s+implements\s+[A-Za-z_][\w\\,\s]*?)?'
        r'\s*\{'
    )

    @staticmethod
    def _matching_brace(text: str, mask: List[bool], open_pos: int):
        depth = 0
        for i in range(open_pos, len(text)):
            if i >= len(mask) or not mask[i]:
                continue
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
                if depth == 0:
                    return i
        return None

    def _inject_base_ref(self, code: str, donor_name: str):
        matches = list(self._PHP_CLASS_HEADER_RE.finditer(code))
        if not matches:
            return code, False
        m = random.choice(matches)
        brace_pos = m.end() - 1
        kind = m.group('kind')
        if kind == 'trait':
            return code, False  # traits can't extend/implement
        group = 'extends' if kind == 'interface' else 'implements'
        keyword = 'extends' if kind == 'interface' else 'implements'
        if m.group(group):
            new_code = code[:brace_pos].rstrip() + f", {donor_name} " + code[brace_pos:]
        else:
            new_code = code[:brace_pos].rstrip() + f" {keyword} {donor_name} " + code[brace_pos:]
        new_code = self._tag_after(new_code, m.start(), 'declaration')
        return new_code, True

    def _inject_trait_use(self, code: str, donor_name: str):
        from .state_analysis import _lexical_mask
        mask = _lexical_mask(code, 'php')
        matches = [m for m in self._PHP_CLASS_HEADER_RE.finditer(code) if m.group('kind') in ('class', 'trait')]
        if not matches:
            return code, False
        m = random.choice(matches)
        brace_pos = m.end() - 1
        close = self._matching_brace(code, mask, brace_pos)
        if close is None:
            return code, False
        insert_at = brace_pos + 1
        new_code = code[:insert_at] + f"\n    use {donor_name};  {self._tag('declaration')}\n" + code[insert_at:]
        return new_code, True

    # Declaration fusion has nothing to do unless the donor declares a
    # class/interface/trait to point the host at. Without this gate the
    # orchestrator spent a full execution on a `decl_none` child — the
    # two seeds merely concatenated — on 53% of iterations of the
    # default three-technique run (measured over 20 min on the phpt
    # corpus). Same rule Clang/Go/Naga already apply.
    _PHP_HAS_DECL_RE = re.compile(r'\b(?:class|interface|trait)\s+[A-Za-z_]\w*', re.M)

    _PHP_PLAIN_CLASS_RE = re.compile(
        r'(?m)^[ \t]*(?:final\s+)?class\s+(?P<name>[A-Za-z_]\w*)\s*\{')
    _PHP_CTOR_RE = re.compile(r'function\s+__construct\s*\(([^)]*)\)')
    _PHP_PUBLIC_METHOD_RE = re.compile(
        r'(?m)^[ \t]*(?:public\s+)?(?:static\s+)?function\s+(?!__)(?P<name>[A-Za-z_]\w*)\s*\(([^)]*)\)')

    @staticmethod
    def _all_defaulted(params: str) -> bool:
        params = params.strip()
        return not params or all('=' in p or p.strip().startswith('...') for p in params.split(','))

    def _instantiable_classes(self, code: str):
        """(name, method) for each plain class (`class X {`: no extends,
        implements, abstract) whose constructor takes no required
        argument; `method` is a public, non-static, non-magic method with
        no required argument, or None."""
        out = []
        for m in self._PHP_PLAIN_CLASS_RE.finditer(code):
            body = code[m.end():]
            nxt = re.search(r'(?m)^[ \t]*(?:abstract\s+|final\s+)*(?:class|interface|trait|enum)\s', body)
            body = body[:nxt.start()] if nxt else body
            cm = self._PHP_CTOR_RE.search(body)
            if cm and not self._all_defaulted(cm.group(1)):
                continue
            method = None
            for mm in self._PHP_PUBLIC_METHOD_RE.finditer(body):
                line = body[body.rfind('\n', 0, mm.start()) + 1:mm.end()]
                if 'static' in line or 'private' in line or 'protected' in line or 'abstract' in line:
                    continue
                if self._all_defaulted(mm.group(2)):
                    method = mm.group('name')
                    break
            out.append((m.group('name'), method))
        return out

    def _inject_instantiate(self, host_code: str, donor_code: str):
        """Host without a class of its own: instantiate a donor class at
        the end of the host's code and call one of its methods — the host
        program now depends on the donor's declaration."""
        cands = self._instantiable_classes(donor_code)
        if not cands:
            return host_code, False
        name, method = random.choice(cands)
        stmts = [f"$ffl_obj = new {name}();  {self._tag('declaration')}", "var_dump($ffl_obj);"]
        if method:
            stmts.append(f"var_dump($ffl_obj->{method}());")
        return host_code.rstrip() + "\n" + "\n".join(stmts) + "\n", True

    def _direction_viable(self, host: Seed, donor: Seed) -> bool:
        d = self._seed_php_code(donor) or ""
        if not self._PHP_HAS_DECL_RE.search(d):
            return False
        h = self._seed_php_code(host) or ""
        return bool(self._PHP_HAS_DECL_RE.search(h)) or bool(self._instantiable_classes(d))

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """The donor declares a class/interface/trait; the host either has
        one to point at the donor's, or the donor has a plain class the
        host can instantiate. The both-sides gate left 3% of pairs viable
        (22% of seeds declare a class)."""
        return self._direction_viable(parent_a, parent_b) or self._direction_viable(parent_b, parent_a)

    def _inject_extends(self, code: str, donor_name: str):
        """`class Host extends DonorClass` on a host class that has no
        superclass yet — the class-to-class declaration dependency."""
        matches = [m for m in self._PHP_CLASS_HEADER_RE.finditer(code)
                   if m.group('kind') == 'class' and not m.group('extends')]
        if not matches:
            return code, False
        m = random.choice(matches)
        # Insert right after the class name (before any implements list).
        at = m.start('name') + len(m.group('name'))
        new_code = code[:at] + f" extends {donor_name}" + code[at:]
        return self._tag_after(new_code, m.start(), 'declaration'), True

    def _build_declaration_fused_test(self, host: Seed, donor: Seed, direction: str) -> Seed:
        host_code = self.clean_php_header_tail(self._seed_php_code(host))
        donor_code = self.clean_php_header_tail(self._seed_php_code(donor))
        if self.mutation:
            host_code = self.mut.mutate(host_code)
            donor_code = self.mut.mutate(donor_code)
        pre_h, host_code = self._extract_preamble(host_code)
        pre_d, donor_code = self._extract_preamble(donor_code)
        preamble_code = "\n".join(dict.fromkeys(pre_h + pre_d))
        donor_code = self._resolve_name_conflicts(host_code, donor_code)

        # (kind, name) of what the donor declares. The slot a name goes
        # into follows its kind — interface -> implements/extends, trait
        # -> use, class -> extends — so the dependency the child declares
        # is one PHP can resolve, and the program runs past its class
        # declarations. Measured with kind ignored, 0 of 10 viable pairs
        # produced a child that got that far: `implements SomeClass` is
        # "cannot implement X - it is not an interface", a compile-time
        # fatal, every time. A kind-mismatched slot is still drawn 20% of
        # the time, since that error path is worth reaching too.
        donor_decls = [(m.group('kind'), m.group('name'))
                       for m in self._PHP_CLASS_HEADER_RE.finditer(donor_code)]
        fused_host = host_code
        technique = 'none'
        if donor_decls:
            donor_kind, donor_name = random.choice(donor_decls)
            by_kind = {'interface': ['base_ref'], 'trait': ['trait_use'],
                       'class': ['extends']}
            if random.random() < 0.8:
                order = by_kind[donor_kind] + [c for c in ('base_ref', 'trait_use', 'extends')
                                               if c not in by_kind[donor_kind]]
            else:
                order = random.sample(['base_ref', 'trait_use', 'extends'], k=3)
            for candidate in order:
                if candidate == 'base_ref':
                    fused_host, applied = self._inject_base_ref(host_code, donor_name)
                elif candidate == 'trait_use':
                    fused_host, applied = self._inject_trait_use(host_code, donor_name)
                else:
                    fused_host, applied = self._inject_extends(host_code, donor_name)
                if applied:
                    technique = candidate
                    break
            else:
                fused_host = host_code
        if technique == 'none':
            fused_host, applied = self._inject_instantiate(host_code, donor_code)
            technique = 'instantiate' if applied else 'none'

        # Donor declarations first: PHP resolves extends/implements/use
        # when the class statement executes, top-to-bottom like any other
        # statement, so the referenced declaration must run first.
        inner = f"{donor_code}\n{fused_host}\n"
        php_body = f"{preamble_code}\n{self._wrap_php_body(inner)}\n"
        fused_file = f"\n--FILE--\n<?php\n{php_body}"
        desc = f"--TEST--\nDeclaration-fused {host.id} <- {donor.id} ({direction}, {technique})\n"
        conf = f"\n--INI--\n{self._seed_ini(host)}\n{self._seed_ini(donor)}\n{self.random_inis()}\n"
        expect = "\n--EXPECT--\nthis is a flowfusion test\n"
        fused_test = re.sub("\n+", "\n", f"{desc}{conf}{fused_file}{expect}")
        fused_test = self.adhoc_syntax_patch(fused_test)

        return Seed(content=fused_test, metadata={
            "parents": [host.id, donor.id],
            "type": "phpt",
            "dep_dirs": self._dep_dirs(host, donor),
            "mode": f"decl_{technique}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({direction})",
        })

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        if not self._direction_viable(parent_a, parent_b) and self._direction_viable(parent_b, parent_a):
            return self._build_declaration_fused_test(parent_b, parent_a, "ba")
        return self._build_declaration_fused_test(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        out = []
        if self._direction_viable(parent_a, parent_b):
            out.append(self._build_declaration_fused_test(parent_a, parent_b, "ab"))
        if self._direction_viable(parent_b, parent_a):
            out.append(self._build_declaration_fused_test(parent_b, parent_a, "ba"))
        return out or [self._build_declaration_fused_test(parent_a, parent_b, "ab")]


# ==========================================
# CPython Specific Fusion Strategy
# ==========================================

class CPythonFusionStrategy(FusionStrategy):

    # See FusionStrategy._DATAFLOW_KEYWORDS. CPython's fuse() draws from
    # collect_top_level_assigned_vars / collect_bare_vars rather than the
    # raw scan, so this only applies when rename_across is called directly
    # — but leaving it empty would make that path rewrite `def`.
    # Kind-aware draw: a name B *calls* is replaced by a name A *defines as
    # callable* (def/class/lambda), a name B uses as a value by a non-callable
    # of A. "'X' object is not callable" was 13% of the remaining dataflow
    # failures; 15% of draws stay kind-blind.
    _PY_CALLABLE_DEF_RE = re.compile(r'^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)|^\s*([A-Za-z_]\w*)\s*=\s*lambda\b', re.M)
    _KIND_AWARE_SHARE = 0.85

    def rename_across(self, code_a: str, code_b: str, names_a=None, names_b=None):
        names_a = names_a or self._dataflow_names(code_a)
        names_b = names_b or self._dataflow_names(code_b)
        if self._DATAFLOW_KEYWORDS:
            names_a = [x for x in names_a if x not in self._DATAFLOW_KEYWORDS]
            names_b = [x for x in names_b if x not in self._DATAFLOW_KEYWORDS]
        if names_a and names_b and random.random() < self._KIND_AWARE_SHARE:
            callables_a = {a or b for a, b in self._PY_CALLABLE_DEF_RE.findall(code_a)}
            var_b = random.choice(names_b)
            called_b = re.search(r'(?<![\w.])' + re.escape(var_b) + r'\s*\(', code_b) is not None
            pool = [x for x in names_a if (x in callables_a) == called_b and x != var_b]
            if pool:
                var_a = random.choice(pool)
                renamed = self._dataflow_replace(code_b, var_b, var_a)
                return code_a, self._tag_renamed_lines(code_b, renamed)
        return super().rename_across(code_a, code_b, names_a, names_b)

    _DATAFLOW_KEYWORDS = frozenset({
        "def", "class", "return", "if", "elif", "else", "for", "while",
        "in", "is", "not", "and", "or", "import", "from", "as", "pass",
        "break", "continue", "try", "except", "finally", "raise", "with",
        "lambda", "yield", "global", "nonlocal", "assert", "del", "async",
        "await", "True", "False", "None", "self", "print", "len", "range",
        "int", "str", "float", "bool", "list", "dict", "set", "tuple",
    })
    LANGUAGE = "cpython"

    def __init__(self, project_root="projects/cpython", lightweight: bool = False):
        self.project_root = project_root
        self.mutation = True
        self.mut = CPythonMutator()
        # Dataflow fusion here is already the on-the-fly, purely-random
        # scheme --pre-analysis-off calls for (no cached metadata
        # dependency), so this flag is a no-op for fuse() — it only exists
        # so CPythonStateFusionStrategy (which inherits this __init__) can
        # read self.lightweight for its own pick_state_point() calls.
        self.lightweight = lightweight

    # Only a *module-level* import may be hoisted: it must start at column
    # zero. `import` inside a block belongs to that block. Used as the
    # fallback when `code` does not parse.
    _PY_TOPLEVEL_IMPORT_RE = re.compile(r'^(?:import|from)\s')

    @staticmethod
    def _py_import_spans(code):
        """(start, end) line spans of `code`'s module-level import
        statements, or None if it does not parse.

        Spans, not lines: a parenthesised import runs across several.

            from typing import (
                Foo,
                Bar,
            )

        Matching only the first line hoists `from typing import (` and
        leaves the rest behind, so both halves are syntax errors. That was
        53 of ~70 remaining parse failures on the CPython Lib corpus —
        larger than every other cause combined.
        """
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return None
        spans = []
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                spans.append((node.lineno - 1,
                              getattr(node, "end_lineno", node.lineno)))
        return spans

    def _extract_imports_and_body(self, code):
        """Split module-level imports out of `code`, leaving nested ones.

        The indentation test is the whole point. This previously hoisted
        every line whose *stripped* form began with `import`/`from`, at any
        depth, and appended the de-indented text to the module's import
        list. Two things broke at once:

          * The block it came from was left empty. A conditional import —

                try:
                    import _md5
                except ImportError:
                    ...

            became `try:` immediately followed by `except`, which is
            "IndentationError: expected an indented block after 'try'
            statement". Measured on the CPython Lib corpus this was the
            single largest cause of invalid children.

          * The import stopped being conditional. Hoisting it to module
            level turns "use this if available" into a hard dependency, so
            the child fails on any machine without the module — including
            the one it was fused on.
        """
        lines = code.splitlines()
        spans = self._py_import_spans(code)
        if spans is None:
            # Host `ast` is older than the interpreter under test, so this
            # runs on valid code often enough to matter. Track parenthesis
            # depth: a `from x import (` continues across lines, and
            # hoisting only its first line leaves both halves broken.
            imports, body_lines, depth, buf = [], [], 0, []
            for line in lines:
                if depth == 0 and not buf:
                    if not self._PY_TOPLEVEL_IMPORT_RE.match(line):
                        body_lines.append(line)
                        continue
                buf.append(line)
                depth += line.count("(") - line.count(")")
                if depth <= 0 and not line.rstrip().endswith("\\"):
                    imports.append("\n".join(buf))
                    buf, depth = [], 0
            if buf:                      # unbalanced; keep it in the body
                body_lines.extend(buf)
            return "\n".join(body_lines), imports

        hoisted = set()
        imports = []
        for start, end in spans:
            imports.append("\n".join(lines[start:end]))
            hoisted.update(range(start, end))
        body_lines = [ln for i, ln in enumerate(lines) if i not in hoisted]
        return "\n".join(body_lines), imports

    def _instrumentation_builtins(self, defined_vars):
        if not defined_vars: return ""
        builtins = ["len", "str", "int", "bool", "type", "repr", "dir", "id", "hash", "list", "tuple", "set"]
        instruments = []
        vars_pool = defined_vars
        for _ in range(5):
            func = random.choice(builtins)
            var = random.choice(vars_pool)
            stmt = f"try: {func}({var})\nexcept: pass"
            instruments.append(stmt)
        return "\n".join(instruments) + "\n"

    def _instrumentation_bug_primitives_cpython(self, defined_vars):
        """
        (A+B)+C: Phase-directed bug primitives for CPython.
        Each primitive targets a specific CPython pipeline phase,
        using fused variables as input to make the probe meaningful.

        Phases targeted:
          P1. Peephole optimizer & constant folding
          P2a. Reference counting & UAF proxy
          P2b. GC cycle collection
          P3. Adaptive specialization & JIT boundary (CPython 3.11+)
          P4. Object model & runtime internals
        """
        if not defined_vars:
            return ""

        v1 = random.choice(defined_vars)
        v2 = random.choice(defined_vars)
        v3 = random.choice(defined_vars)

        # --- P1. Peephole Optimizer & Constant Folding ---
        # Targets: compile(), eval(), peephole pass, bytecode via dis.
        # Type-unstable fused variables break constant folding assumptions.
        p1 = f"""
# C: P1 - Peephole optimizer & constant folding
import dis, sys
try:
    _p1_v = {v1}
    # Oscillate type to stress type assumptions in folded expressions
    try: _p1_v = int(_p1_v)
    except: pass
    try: _p1_v = float(_p1_v)
    except: pass
    try: _p1_v = str(_p1_v)
    except: pass
    try: _p1_v = bool(_p1_v)
    except: pass
    try: _p1_v = list(_p1_v) if hasattr(_p1_v, '__iter__') else [_p1_v]
    except: pass

    # Probe constant folding: optimizer may incorrectly fold these
    # as compile-time constants despite type instability
    _p1_const = int({v1} or 0) + int({v2} or 0)
    _p1_fold  = _p1_const * 0        # optimizer may fold to 0 incorrectly
    _p1_dead  = (_p1_fold == 1)      # dead branch — optimizer may wrongly eliminate

    # Boundary arithmetic using fused values
    _p1_max  = sys.maxsize + int({v2} or 0)
    _p1_min  = -sys.maxsize - 1 - abs(int({v3} or 0))

    # Compile and inspect bytecode of a dynamically built expression
    # using fused values — probes the compiler's handling of live variables
    _p1_expr = "lambda x: x + " + str(int({v1} or 0))
    _p1_fn   = eval(_p1_expr)
    dis.dis(_p1_fn)
    print(_p1_v, _p1_fold, _p1_dead, _p1_max, _p1_min)
except Exception as _e:
    print(_e)
"""

        # --- P2a. Reference Counting & UAF Proxy ---
        # Targets: Py_INCREF/Py_DECREF logic, tp_dealloc, weakref callbacks.
        # Drops aliasing chain in a specific order to probe whether refcount
        # reaches zero prematurely while another path still holds a pointer.
        p2a = f"""
# C: P2a - Reference counting / UAF proxy
import sys, weakref
try:
    _p2_orig = {v1}
    print("refcount before aliasing:", sys.getrefcount(_p2_orig))

    # Build aliasing chain on fused variable
    _p2_ref1 = _p2_orig          # refcount +1
    _p2_ref2 = _p2_ref1          # refcount +1
    _p2_copy = _p2_orig          # soft copy
    print("refcount after aliasing:", sys.getrefcount(_p2_orig))

    # Attach a weakref to probe deallocation timing
    try:
        _p2_weak = weakref.ref(_p2_orig, lambda r: print("weakref callback fired"))
    except TypeError:
        _p2_weak = None           # not all types support weakref

    # Drop in reverse order — probes premature deallocation
    del _p2_orig
    del _p2_ref1
    _p2_read = _p2_ref2           # read through last alias
    _p2_ref2 = {v2}               # write through — probes stale pointer
    print("weakref alive:", _p2_weak() if _p2_weak else "N/A")
    print("p2_read:", _p2_read)
except Exception as _e:
    print(_e)
"""

        # --- P2b. GC Cycle Collection ---
        # Targets: gc.collect(), tp_traverse, tp_clear, finalizer ordering.
        # Builds heterogeneous cross-seed cycles to stress the collector
        # on object graphs it has never seen before.
        p2b = f"""
# C: P2b - GC cycle collection
import gc
try:
    class _FuzzNode:
        def __init__(self, val):
            self.val  = val
            self.next = None
            self.prev = None
        def __del__(self):
            pass  # finalizer during GC — probes finalizer ordering

    _p2_nodeA      = _FuzzNode({v1})
    _p2_nodeB      = _FuzzNode({v2})
    _p2_nodeA.next = _p2_nodeB        # cross-seed edge
    _p2_nodeB.prev = _p2_nodeA        # back edge — cycle
    _p2_nodeA.self = _p2_nodeA        # self-reference
    _p2_nodeB.data = {v3}             # attach fused value to cycle node

    # Trigger cycle collector on a non-trivial heterogeneous graph
    del _p2_nodeA, _p2_nodeB
    _collected = gc.collect()
    print("GC collected:", _collected)
except Exception as _e:
    print(_e)
"""

        # --- P3. Adaptive Specialization & JIT Boundary (CPython 3.11+) ---
        # Targets: LOAD_ATTR, CALL, BINARY_OP specialization/de-specialization,
        # and the tier-1 to tier-2 JIT boundary introduced in CPython 3.13.
        # Warms up the specializer with a consistent type, then violates
        # its recorded assumptions to force de-specialization.
        p3 = f"""
# C: P3 - Adaptive specialization & JIT boundary
try:
    class _FuzzSpecialize:
        def __init__(self, val):
            self.val = val
        def method(self, x):
            return self.val

    # Warm-up phase: feed consistent type to train the specializer
    # CALL and LOAD_ATTR will specialize for _FuzzSpecialize
    _p3_warm = _FuzzSpecialize({v1})
    for _i in range(100):
        _ = _p3_warm.method({v2})
        _ = _p3_warm.val

    # Violation phase: swap in incompatible types to trigger de-specialization
    for _p3_v in [int({v1} or 0), str({v2} or ''), None, {v3}, [], {{}}]:
        try:
            _ = _p3_warm.method(_p3_v)
        except Exception:
            pass

    # Tier boundary probe: oscillate between hot and cold paths
    for _i in range(200):
        try:
            _p3_obj = _FuzzSpecialize({v1}) if _i % 3 == 0 \
                 else (int({v2} or 0)       if _i % 3 == 1 \
                 else  str({v3} or ''))
            _p3_obj.method({v1}) if hasattr(_p3_obj, 'method') else str(_p3_obj)
        except Exception:
            pass  # cold path — probes exception handling in specialized frames

    # BINARY_OP specialization with type-unstable fused values
    _p3_a = {v1}
    _p3_b = {v2}
    for _p3_type in [int, float, str, bool]:
        try:
            _p3_result = _p3_type(_p3_a or 0) + _p3_type(_p3_b or 0)
            print(_p3_result)
        except Exception:
            pass
except Exception as _e:
    print(_e)
"""

        # --- P4. Object Model & Runtime Internals ---
        # Targets: copy protocol, pickle round-trips, __slots__ descriptor
        # stress, and __init_subclass__ type machinery — all of which
        # exercise deep object model logic rarely reached by normal execution.
        p4 = f"""
# C: P4 - Object model & runtime internals
import copy, pickle
try:
    _p4_obj = {v1}

    # Deep copy chain: mutations on copies should not affect the original
    try:
        _p4_c1 = copy.copy(_p4_obj)
        _p4_c2 = copy.deepcopy(_p4_obj)
        print("copy eq:", _p4_obj == _p4_c1)
        print("deepcopy eq:", _p4_obj == _p4_c2)
        del _p4_c1
    except Exception as _ce:
        print("copy error:", _ce)

    # Pickle round-trip: tests that fused object graph is internally
    # consistent across all supported protocol versions
    try:
        for _proto in range(pickle.HIGHEST_PROTOCOL + 1):
            _p4_ser   = pickle.dumps(_p4_obj, protocol=_proto)
            _p4_deser = pickle.loads(_p4_ser)
            print(f"pickle proto {{_proto}} eq:", _p4_deser == _p4_obj)
    except Exception as _pe:
        print("pickle error:", _pe)

    # __slots__ descriptor stress: probe descriptor protocol
    # (__get__, __set__, __delete__) using fused values
    try:
        class _FuzzSlot:
            __slots__ = ['a', 'b']
        _p4_slot   = _FuzzSlot()
        _p4_slot.a = {v2}
        _p4_slot.b = {v3}
        print("slot a:", _p4_slot.a, "slot b:", _p4_slot.b)
        del _p4_slot.a
    except Exception as _se:
        print("slot error:", _se)

    # __init_subclass__ stress: inject fused value into subclass
    # at creation time to probe the type machinery
    try:
        class _FuzzBase:
            def __init_subclass__(cls, **kwargs):
                super().__init_subclass__(**kwargs)
                cls.fused = {v1}
        class _FuzzChild(_FuzzBase):
            pass
        print("subclass fused:", _FuzzChild.fused)
    except Exception as _ie:
        print("subclass error:", _ie)

except Exception as _e:
    print(_e)
"""

        # --- P5. Frame & Code Object Manipulation ---
        # Targets: _PyEval_EvalFrameDefault, frame locals dict, types.CodeType.
        # CPython exposes live frame objects via sys._getframe() — mutating
        # f_locals or replacing a function's __code__ at runtime exercises
        # paths the interpreter assumes are read-only during execution.
        p5 = f"""
# C: P5 - Frame & code object manipulation
import sys, types, dis
try:
    # Capture the live frame and mutate f_locals with fused values
    _p5_frame = sys._getframe(0)
    _p5_frame.f_locals['_p5_injected'] = {v1}   # inject fused var into live frame
    print("injected into frame:", _p5_frame.f_locals.get('_p5_injected'))

    # Build a new code object by replacing the constants tuple
    # of a compiled function with fused-value-derived constants.
    # Probes whether the interpreter handles unexpected constant types.
    def _p5_target(x):
        return x + 1

    _p5_co       = _p5_target.__code__
    _p5_new_consts = tuple(
        {v1} if isinstance(c, int) else c
        for c in _p5_co.co_consts
    )
    try:
        _p5_new_co = _p5_co.replace(co_consts=_p5_new_consts)
        _p5_target.__code__ = _p5_new_co        # hot-swap code object
        print("hot-swapped result:", _p5_target({v2}))
    except Exception as _ce:
        print("code replace error:", _ce)

    # Inspect bytecode of a fused-value lambda — probes line number
    # table and co_linetable encoding for dynamically built code
    _p5_fn = eval("lambda x: x + " + str(int({v2} or 0)))
    dis.dis(_p5_fn)
    print("co_consts:", _p5_fn.__code__.co_consts)
    print("co_varnames:", _p5_fn.__code__.co_varnames)
except Exception as _e:
    print(_e)
"""

        # --- P6. Generator & Coroutine Frame Suspension ---
        # Targets: frame suspension/resumption logic, gi_frame lifecycle,
        # GeneratorExit propagation, and async coroutine __await__ protocol.
        # Generators suspend a live frame mid-execution — sending fused values
        # into a suspended frame probes the interpreter's ability to correctly
        # restore register state and local variables across yield points.
        p6 = f"""
# C: P6 - Generator & coroutine frame suspension
try:
    def _p6_gen(seed_val):
        val = seed_val
        while True:
            received = yield val       # suspend — frame frozen here
            val = received if received is not None else val

    _p6_g = _p6_gen({v1})
    _p6_first = next(_p6_g)
    print("gen initial:", _p6_first)

    # Send fused values into a suspended frame — probes frame restoration
    for _p6_v in [{v1}, {v2}, {v3}, None, 0, ""]:
        try:
            _p6_out = _p6_g.send(_p6_v)
            print("gen send:", _p6_out)
        except StopIteration:
            break
        except Exception as _ge:
            print("gen send error:", _ge)

    # Inject an exception into the suspended frame via throw()
    # probes GeneratorExit handling and frame cleanup
    try:
        _p6_g.throw(ValueError, ValueError("fuzz throw"))
    except (ValueError, StopIteration) as _te:
        print("gen throw caught:", _te)

    # Coroutine __await__ protocol stress
    import asyncio
    async def _p6_coro(val):
        await asyncio.sleep(0)
        return val

    async def _p6_runner():
        # Run coroutine with fused values as inputs
        for _v in [{v1}, {v2}, {v3}]:
            try:
                _result = await _p6_coro(_v)
                print("coro result:", _result)
            except Exception as _ae:
                print("coro error:", _ae)

    try:
        asyncio.run(_p6_runner())
    except Exception as _re:
        print("asyncio error:", _re)
except Exception as _e:
    print(_e)
"""

        # --- P7. Metaclass & MRO Stress ---
        # Targets: C3 MRO linearization, type.__new__, tp_mro, __set_name__,
        # __init_subclass__, and the descriptor protocol across class hierarchies.
        # Dynamic class creation with complex multiple inheritance exposes
        # edge cases in the MRO algorithm and class creation machinery
        # that static code rarely triggers.
        p7 = f"""
# C: P7 - Metaclass & MRO stress
try:
    # Inject fused value into class namespace via __prepare__
    class _FuzzMeta(type):
        def __prepare__(mcs, name, bases, **kwargs):
            ns = super().__prepare__(name, bases, **kwargs)
            ns['fused'] = {v1}           # inject fused value at class creation
            return ns
        def __new__(mcs, name, bases, ns, **kwargs):
            ns['fused_new'] = {v2}       # inject again at __new__
            return super().__new__(mcs, name, bases, ns)
        def __init__(cls, name, bases, ns, **kwargs):
            super().__init__(name, bases, ns)
            cls.fused_init = {v3}        # inject at __init__

    # Diamond inheritance — stresses C3 MRO with metaclass
    class _A(metaclass=_FuzzMeta): pass
    class _B(_A): pass
    class _C(_A): pass
    try:
        class _D(_B, _C): pass           # diamond: MRO must linearize correctly
        print("MRO:", [c.__name__ for c in _D.__mro__])
        print("fused:", _D.fused, _D.fused_new, _D.fused_init)
    except TypeError as _mro_e:
        print("MRO error:", _mro_e)      # inconsistent hierarchy — expected

    # __set_name__ stress: descriptor injected into dynamically created class
    class _FuzzDescriptor:
        def __set_name__(self, owner, name):
            self.name = name
            self.owner_fused = {v1}
        def __get__(self, obj, objtype=None):
            return self.owner_fused if obj is None else {v2}
        def __set__(self, obj, value):
            pass

    _DynCls = type('_DynCls', (), {{'attr': _FuzzDescriptor()}})
    print("descriptor get:", _DynCls.attr, _DynCls().attr)
except Exception as _e:
    print(_e)
"""

        # --- P8. Tracing & Profiling Hook Interference ---
        # Targets: interaction between sys.settrace and the adaptive specializing
        # interpreter. CPython disables specialization when a trace hook is active
        # — installing and removing hooks mid-execution forces repeated
        # transitions between traced (unspecialized) and untraced (specialized)
        # modes, probing the consistency of bytecode state across these switches.
        p8 = f"""
# C: P8 - Tracing hook interference with specialization
import sys
try:
    _p8_trace_events = []

    def _p8_tracer(frame, event, arg):
        _p8_trace_events.append((event, frame.f_lineno))
        return _p8_tracer     # return self to keep tracing

    # Warm up specialization without a trace hook
    class _FuzzTrace:
        def __init__(self, v): self.v = v
        def method(self, x):   return self.v

    _p8_obj = _FuzzTrace({v1})
    for _i in range(50):
        _ = _p8_obj.method({v2})   # specializes CALL + LOAD_ATTR

    # Install trace hook mid-execution — forces de-specialization
    sys.settrace(_p8_tracer)
    for _i in range(20):
        _ = _p8_obj.method({v2})   # now runs unspecialized under trace

    # Remove hook — interpreter must re-specialize cleanly
    sys.settrace(None)
    for _i in range(50):
        _ = _p8_obj.method({v2})   # should re-specialize

    # Oscillate hook on/off to maximally stress the mode transition
    for _i in range(10):
        sys.settrace(_p8_tracer if _i % 2 == 0 else None)
        _ = _p8_obj.method({v3})

    sys.settrace(None)             # always clean up
    print("trace events captured:", len(_p8_trace_events))
except Exception as _e:
    sys.settrace(None)
    print(_e)
"""

        # --- P9. Buffer Protocol & Memoryview ---
        # Targets: tp_as_buffer, PyBUF_* flags, memoryview slicing and casting,
        # and struct pack/unpack with fused-value-derived format strings.
        # The buffer protocol is a low-level interface that bypasses normal
        # Python object semantics — errors here typically surface as segfaults
        # or assertion failures rather than Python exceptions.
        p9 = f"""
# C: P9 - Buffer protocol & memoryview
import array, struct, ctypes
try:
    # Build a typed array from a fused value and probe buffer views
    _p9_size = max(1, abs(int({v1} or 1)) % 256)
    _p9_arr  = array.array('i', range(_p9_size))
    _p9_mv   = memoryview(_p9_arr)

    # Slice and cast the memoryview — probes buffer shape/strides
    _p9_slice = _p9_mv[::2] if len(_p9_mv) > 1 else _p9_mv
    try:
        _p9_cast = _p9_mv.cast('B')    # reinterpret as bytes
        print("cast itemsize:", _p9_cast.itemsize, "len:", len(_p9_cast))
    except Exception as _ce:
        print("cast error:", _ce)

    # struct pack/unpack with fused-value-derived data
    # probes struct module's handling of boundary values
    for _fmt, _val in [
        ('i',  int({v1} or 0) % (2**31)),
        ('f',  float({v2} or 0.0)),
        ('?',  bool({v3})),
        ('q',  int({v1} or 0)),
    ]:
        try:
            _p9_packed   = struct.pack(_fmt, _val)
            _p9_unpacked = struct.unpack(_fmt, _p9_packed)
            print(f"struct {{_fmt}}:", _p9_unpacked)
        except Exception as _se:
            print(f"struct error {{_fmt}}:", _se)

    # Write fused value into a ctypes buffer — probes raw memory write path
    try:
        _p9_buf = (ctypes.c_int * _p9_size)()
        _p9_buf[0] = int({v2} or 0) % (2**31)
        print("ctypes buf[0]:", _p9_buf[0])
    except Exception as _be:
        print("ctypes error:", _be)
except Exception as _e:
    print(_e)
"""

        # --- P10. Closure & Nonlocal Cell Mutation ---
        # Targets: LOAD_DEREF / STORE_DEREF opcodes, cell object lifecycle,
        # and the interaction between closures and the specializing interpreter.
        # Closures capture variables as cell objects — mutating a cell from
        # outside the closure (via __closure__) while the inner function is
        # executing probes whether the interpreter correctly reads through
        # the cell indirection under specialization.
        p10 = f"""
# C: P10 - Closure & nonlocal cell mutation
import ctypes
try:
    _p10_cell_val = {v1}

    def _p10_outer(init):
        _p10_x = init              # captured as cell object
        def _p10_inner():
            nonlocal _p10_x
            _p10_x = {v2}          # STORE_DEREF — writes through cell
            return _p10_x          # LOAD_DEREF — reads through cell
        return _p10_inner, lambda: _p10_x  # expose cell reader too

    _p10_inner, _p10_reader = _p10_outer(_p10_cell_val)

    # Warm up the inner function so the specializer sees LOAD_DEREF
    for _i in range(50):
        _ = _p10_inner()

    # Directly mutate the cell object from outside the closure
    # to create a state the specializer has never seen
    try:
        _p10_cell = _p10_inner.__closure__[0]
        _p10_cell.cell_contents = {v3}     # overwrite cell from outside
        print("cell after mutation:", _p10_reader())
        print("inner after mutation:", _p10_inner())
    except (ValueError, AttributeError) as _mut_e:
        print("cell mutation error:", _mut_e)

    # Nested closure depth stress — each level adds a cell indirection
    def _make_deep(depth, val):
        if depth == 0:
            return lambda: val
        inner = _make_deep(depth - 1, val)
        def _wrap():
            return inner()         # chains LOAD_DEREF across N frames
        return _wrap

    _p10_deep = _make_deep(min(abs(int({v1} or 1)) % 20 + 2, 20), {v2})
    print("deep closure:", _p10_deep())
except Exception as _e:
    print(_e)
"""


        phases = [p1, p2a, p2b, p3, p4, p5, p6, p7, p8, p9, p10]
        selected = random.choice(phases)
        return '\n' + selected + '\n'

    # Keywords that continue the statement above them at the same
    # indentation. A column-zero line starting with one of these is not a
    # new top-level block, and cutting before it orphans it.
    _PY_CONTINUATION_KW = ("except", "else", "elif", "finally", "case")

    @staticmethod
    def _py_blocks_by_indent(lines):
        """Split top-level statements without parsing.

        Groups a column-zero line with everything indented under it, and
        keeps together the three things a naive "column zero starts a
        block" rule tears apart: a decorator and the def it decorates, a
        `try` and its `except`/`finally`, and an `if` and its `else`.
        """
        blocks, current, pending_decorators = [], [], []

        def flush():
            if current:
                blocks.append("\n".join(current))
                current.clear()

        for line in lines:
            stripped = line.strip()
            starts_toplevel = bool(stripped) and not line[:1].isspace()
            if starts_toplevel:
                first = stripped.split("(")[0].split()[0].rstrip(":")
                if stripped.startswith("@"):
                    # A decorator belongs to whatever follows it.
                    flush()
                    pending_decorators.append(line)
                    continue
                if first in CPythonFusionStrategy._PY_CONTINUATION_KW:
                    # Continues the block above; do not start a new one.
                    current.append(line)
                    continue
                flush()
                current.extend(pending_decorators)
                pending_decorators.clear()
                current.append(line)
            else:
                # Indented or blank: part of the current block. Blank lines
                # are kept rather than dropped — removing them changes line
                # numbers, and the cached state indices are line-based.
                if current or pending_decorators:
                    current.append(line)
        current.extend(pending_decorators)
        flush()
        return [b for b in blocks if b.strip()]

    @staticmethod
    def _py_toplevel_blocks(code):
        """Top-level statements of `code`, each as a complete text block.

        Uses the real grammar (`ast`) rather than "a line starting at
        column zero begins a new block". That heuristic split apart every
        construct whose continuation is also at column zero:

            @decorator          -> flushed alone, leaving a decorator with
            def f(): ...           nothing to decorate

            try:                -> `try:` flushed alone with a synthesised
                ...                `pass`, and `except` orphaned
            except E:
                ...

        It also appended that `pass` at a fixed four spaces regardless of
        the header's own indentation, and dropped blank lines outright.

        Falls back to the line heuristic only when `code` does not parse.
        Parents come from CPython's own Lib, so in practice it always does;
        the fallback matters for a child being re-fused.
        """
        lines = code.splitlines()
        try:
            tree = ast.parse(code)
        except SyntaxError:
            # `ast` here is the *host* interpreter's, which is older than
            # the CPython being fuzzed — 3.12 in this adapter's image
            # against a 3.16 trunk. Seeds using newer syntax (PEP 695
            # `type X = ...`, PEP 654 `except*`, PEP 810 `lazy import`,
            # t-strings) do not parse for us even though the target accepts
            # them, so this fallback runs on real, valid code and has to be
            # good rather than merely present.
            return CPythonFusionStrategy._py_blocks_by_indent(lines)
        blocks = []
        for node in tree.body:
            # decorator_list entries precede the statement's own lineno, so
            # start from the earliest of them or the node itself.
            start = min([d.lineno for d in getattr(node, "decorator_list", [])]
                        + [node.lineno]) - 1
            end = getattr(node, "end_lineno", node.lineno)
            block = "\n".join(lines[start:end])
            if block.strip():
                blocks.append(block)
        return blocks

    def _splice_functions_or_classes(self, code1, code2, fusion_rhs="0"):
        blocks1 = self._py_toplevel_blocks(code1)
        blocks2 = self._py_toplevel_blocks(code2)
        # No bridge definition: dataflow fusion is a rename in B (see
        # FusionStrategy.rename_across), so the two bodies simply meet.
        return "\n".join(blocks1) + "\n" + "\n".join(blocks2)

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        sa = parent_a.content
        sb = parent_b.content

        if self.mutation:
            sa = self.mut.mutate(sa)
            sb = self.mut.mutate(sb)

        a_body, a_imports = self._extract_imports_and_body(sa)
        b_body, b_imports = self._extract_imports_and_body(sb)
        all_imports = sorted(list(set(a_imports + b_imports)))

        # CPython is dynamically typed, so a "same type" or "defined vs.
        # undefined" check on the bridge pair buys little over chance —
        # pick the A-side producer and the B-side substitution site
        # uniformly at random from each side's candidate names.
        a_candidates = collect_top_level_assigned_vars(a_body)
        b_candidates = collect_bare_vars(b_body)

        a_var    = random.choice(a_candidates) if a_candidates else None
        b_choice = random.choice(b_candidates) if b_candidates else None

        a_text = a_body
        b_text = b_body

        # Rename B's name to A's. In Python a top-level name from A really
        # is in scope where B's body runs once the two are concatenated,
        # so this wires them together whenever A's binding is live; when it
        # is not, the child raises NameError, which is still a program the
        # interpreter has to survive.
        renamed_any = False
        if a_var and b_choice and a_var != b_choice:
            _before = b_text
            b_text, _ = replace_one_b_occurrence(b_text, b_choice, a_var)
            # This path substitutes directly rather than through
            # rename_across (it needs indentation-aware replacement), so it
            # has to tag the changed lines itself.
            b_text = self._tag_renamed_lines(_before, b_text)
            renamed_any = b_text != _before
        if not renamed_any:
            # No assigned top-level name in A or no bare use in B for the
            # native path (196 of 300 dev pairs): the base rename's second
            # draw (raw scan, use-site probe, direction rule) still finds
            # an edge for many of them.
            _before_a, _before_b = a_text, b_text
            a_text, b_text = self.rename_across(a_text, b_text)
            renamed_any = a_text != _before_a or b_text != _before_b

        final_body = self._splice_functions_or_classes(a_text, b_text, a_var or "0")

        fut_block      = "".join(f + "\n" for f in all_imports if "future" in f)
        normal_imports = "".join(f + "\n" for f in all_imports if "future" not in f)
        final_content  = fut_block + normal_imports + "\n" + final_body

        # --- (A+B)+C: append phase-directed bug primitives ---
        # defined_vars pools every candidate from A and B so C has the
        # richest possible state to probe.
        defined_vars = list(set((a_candidates or []) + (b_candidates or [])))
        bug_primitives = self._instrumentation_bug_primitives_cpython(defined_vars)
        builtin_inst   = self._instrumentation_builtins(
            [a_var] if a_var else (defined_vars[:1] or ["_"]))

        final_content += "\n" + builtin_inst
        final_content += "\n" + bug_primitives

        return Seed(
            content=final_content,
            metadata={
                "parents": [parent_a.id, parent_b.id],
                "type": "python",
                # `df_none`: no rename happened (a side had no candidate);
                # the child is the splice plus instrumentation, no edge.
                "mode": "df_ab" if renamed_any else "df_none_ab",
                "description": f"Fused {parent_a.id} + {parent_b.id}"
            }
        )


class CPythonStateFusionStrategy(CPythonFusionStrategy):
    """
    State fusion for CPython (core/state_analysis.py): grafts one seed's
    continuation into the other's state at a profiled most complex state
    (a `.close()`/`del`/context-manager exit, a type-coercion call, an
    `except`/`finally` boundary) instead of CPythonFusionStrategy's
    single-bridge-variable substitution. Complements it rather than
    replacing it — this class is opted into separately.
    """

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_state_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [
            self._build_state_fused(parent_a, parent_b, "ab"),
            self._build_state_fused(parent_b, parent_a, "ba"),
        ]

    def _state_prepare(self, host: Seed, donor: Seed):
        host_src, donor_src = host.content, donor.content
        if self.mutation:
            host_src = self.mut.mutate(host_src)
            donor_src = self.mut.mutate(donor_src)
        host_body, host_imports = self._extract_imports_and_body(host_src)
        donor_body, donor_imports = self._extract_imports_and_body(donor_src)
        return host_body, donor_body, sorted(set(host_imports) | set(donor_imports))

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        return {"type": "python"}


class CPythonDeclarationFusionStrategy(CPythonFusionStrategy):
    """
    Declaration fusion for CPython: injects a donor-declared class as an
    additional base class in a host class's base-class list. CPython has
    no separate compile-time type check, but a `class` *statement*'s base
    tuple is still resolved the moment that statement executes — MRO
    (C3 linearization) computation, metaclass selection/conflict
    detection, and `__init_subclass__`/`__set_name__` hooks all run then,
    purely from the class being declared, before any method is ever
    called. That's the CPython analogue of the paper's declare/compile-
    time-only trigger.
    """

    _PY_CLASS_HEADER_RE = re.compile(
        r'^(?P<indent>[ \t]*)class\s+(?P<name>[A-Za-z_]\w*)\s*'
        r'(?:\((?P<bases>[^)]*)\))?'
        r'\s*:',
        re.MULTILINE,
    )

    @staticmethod
    def _insert_positional_base(bases_str: str, donor_name: str) -> str:
        """Insert `donor_name` as a new positional base. A base list can
        contain keyword args (`metaclass=Meta`) or `**kwargs`, and Python
        requires every positional argument to precede those — appending
        blindly at the end is a syntax error whenever the class already
        has one of those forms, so this inserts before the first keyword-
        like part instead of after the last part."""
        depth = 0
        parts, cur = [], ''
        for ch in bases_str:
            if ch in '([{':
                depth += 1
            elif ch in ')]}':
                depth = max(0, depth - 1)
            if ch == ',' and depth == 0:
                parts.append(cur)
                cur = ''
            else:
                cur += ch
        parts.append(cur)

        kw_idx = None
        for i, p in enumerate(parts):
            stripped = p.strip()
            if stripped.startswith('**') or re.match(r'^[A-Za-z_]\w*\s*=(?!=)', stripped):
                kw_idx = i
                break
        if kw_idx is None:
            parts.append(f' {donor_name}')
        else:
            parts.insert(kw_idx, f' {donor_name}')
        return ','.join(parts)

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """Both sides must declare a top-level class: one to donate, one
        to receive. Otherwise the child is the two seeds concatenated
        (`decl_none`, 23% of iterations measured), which spends an
        execution on no declaration fusion at all."""
        def has_cls(seed):
            return any(m.group('indent') == '' for m in
                       self._PY_CLASS_HEADER_RE.finditer(seed.content or ""))
        return has_cls(parent_a) and has_cls(parent_b)

    def _inject_base_class(self, code: str, donor_name: str):
        # Restrict to top-level (indent=='') class headers — a nested
        # donor/host class would need dotted qualification to reference,
        # which this lightweight regex-based approach doesn't track.
        matches = [m for m in self._PY_CLASS_HEADER_RE.finditer(code) if m.group('indent') == '']
        if not matches:
            return code, False
        m = random.choice(matches)
        if m.group('bases') is not None:
            new_bases = self._insert_positional_base(m.group('bases'), donor_name)
            new_code = code[:m.start('bases')] + new_bases + code[m.end('bases'):]
        else:
            colon_pos = m.end() - 1
            new_code = code[:colon_pos] + f"({donor_name})" + code[colon_pos:]
        # Trailing comment on the class header's own line — same physical
        # line as the statement this fusion technique altered.
        new_code = self._tag_after(new_code, m.start(), 'declaration')
        return new_code, True

    def _build_declaration_fused_test(self, host: Seed, donor: Seed, direction: str) -> Seed:
        host_src, donor_src = host.content, donor.content
        if self.mutation:
            host_src = self.mut.mutate(host_src)
            donor_src = self.mut.mutate(donor_src)

        host_body, host_imports = self._extract_imports_and_body(host_src)
        donor_body, donor_imports = self._extract_imports_and_body(donor_src)
        all_imports = sorted(set(host_imports) | set(donor_imports))

        donor_names = [m.group('name') for m in self._PY_CLASS_HEADER_RE.finditer(donor_body)
                        if m.group('indent') == '']
        fused_host, applied = host_body, False
        if donor_names:
            donor_name = random.choice(donor_names)
            fused_host, applied = self._inject_base_class(host_body, donor_name)

        # Donor first: a class statement's base tuple is evaluated the
        # instant that statement executes, so the referenced donor class
        # must already be defined, same top-to-bottom rule as any name.
        final_content = "\n".join(all_imports) + "\n" + donor_body + "\n" + fused_host

        return Seed(content=final_content, metadata={
            "parents": [host.id, donor.id],
            "type": "python",
            "mode": f"decl_{'base_class' if applied else 'none'}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({direction})",
        })

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_declaration_fused_test(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [
            self._build_declaration_fused_test(parent_a, parent_b, "ab"),
            self._build_declaration_fused_test(parent_b, parent_a, "ba"),
        ]


# ==========================================
# Swift Specific Fusion Strategy
# ==========================================

class SwiftFusionStrategy(FusionStrategy):

    # See FusionStrategy._DATAFLOW_KEYWORDS: renaming one of these rewrites
    # every declaration in the file at once, which fails deterministically
    # rather than by chance.
    _DATAFLOW_KEYWORDS = frozenset({
        "func", "var", "let", "if", "else", "for", "while", "return", "in",
        "class", "struct", "enum", "protocol", "extension", "import", "init",
        "self", "super", "guard", "defer", "do", "try", "catch", "throw",
        "throws", "switch", "case", "default", "break", "continue", "where",
        "as", "is", "nil", "true", "false", "public", "private", "internal",
        "static", "final", "override", "some", "any", "inout", "typealias",
        "Int", "Double", "String", "Bool", "Float", "Any", "Void", "print",
    })
    """
    Swift-Specific Fusion Strategy.
    Ensures correct structure by strictly ordering imports and bodies,
    and attempting simple type-safe bridging of values.
    """
    LANGUAGE = "swift"

    def __init__(self, project_root="projects/swift",
                 lightweight: bool = False):
        self.project_root = project_root
        # variable with the same inferred type as the chosen A-side variable
        # 90% of the time (falling back to a random B variable when none
        # match), and pick purely at random the other 10%. Off by default —
        # behavior is unchanged from before this flag existed.
        # Dataflow fusion here is already on-the-fly (_extract_vars scans
        # the seed directly, no cached metadata), so this is a no-op for
        # fuse() — it only exists so SwiftStateFusionStrategy (which
        # inherits this __init__) can read self.lightweight.
        self.lightweight = lightweight

    _SWIFT_MAIN_TYPE_RE = re.compile(
        r'^\s*(?:(?:public|internal|private|fileprivate|final)\s+)*'
        r'(?:struct|class|enum|actor)\s+([A-Za-z_]\w*)')

    def _split_imports_and_body(self, code):
        """Extracts imports to ensure they can be hoisted.

        Also lifts `@main`: a fused file always carries top-level code
        (the other seed's, or a bug primitive), and Swift rejects `@main`
        in a module that has any ("'@main' attribute cannot be used in a
        module that contains top-level code" — 7% of every strategy's
        failures, 441 seeds carry it). The attribute goes; the entry
        point it named is called explicitly at the end of the body, so
        the program still runs what it ran before.
        """
        imports = []
        body_lines = []
        main_types = []
        pending_main = False
        for line in code.splitlines():
            stripped = line.strip()
            if stripped.startswith("import "):
                imports.append(stripped)
                continue
            if stripped == "@main" or stripped.startswith("@main "):
                pending_main = True
                rest = stripped[len("@main"):].strip()
                if not rest:
                    continue
                line = line.replace("@main", "", 1)
                stripped = rest
            if pending_main:
                m = self._SWIFT_MAIN_TYPE_RE.match(stripped)
                if m:
                    main_types.append(m.group(1))
                    pending_main = False
                elif stripped and not stripped.startswith(("@", "//")):
                    pending_main = False
            body_lines.append(line)
        body = "\n".join(body_lines)
        for name in main_types:
            body += f"\n{name}.main()  // entry point, was @main\n"
        return body, imports

    # Top-level declarations at column 0. Swift has no redeclaration
    # allowance at file scope: two seeds both declaring `struct Foo` or
    # `func test()` fail with "invalid redeclaration" (28% of combined-
    # mode failures) before anything else is checked.
    _SWIFT_TOPLEVEL_DECL_RE = re.compile(
        r'^(?:(?:public|internal|private|fileprivate|open|final|indirect|'
        r'dynamic|static|nonisolated|mutating|@\w+(?:\([^)]*\))?)\s+)*'
        r'(?:struct|class|enum|protocol|actor|func|typealias|let|var|macro)\s+'
        r'([A-Za-z_]\w*)', re.M)

    _SWIFT_TOP_VAR_RE = re.compile(r'^(?:public\s+|private\s+|internal\s+|fileprivate\s+)?(?:let|var)\s+([A-Za-z_]\w*)', re.M)

    def _visible_dataflow_names(self, code: str):
        """Top-level `let`/`var` bindings (column 0): visible to every
        other top-level declaration in the file."""
        return set(self._SWIFT_TOP_VAR_RE.findall(code))

    # Top-level `let name: T = init` / `let name = init`: the kind of a
    # value, from the annotation or the literal.
    _SWIFT_VAR_INIT_RE = re.compile(r'^(?:(?:public|private|internal|fileprivate)\s+)?(?:let|var)\s+([A-Za-z_]\w*)'
                                    r'\s*(?::\s*([^=\n]+?))?\s*=\s*([^\n]+?)\s*$', re.M)
    _TYPED_RENAME_SHARE = 0.9

    @classmethod
    def _swift_value_kinds(cls, code: str) -> dict:
        kinds = {}
        for m in cls._SWIFT_VAR_INIT_RE.finditer(code):
            name, ann, init = m.group(1), m.group(2), m.group(3)
            if ann:
                kinds[name] = re.sub(r'\s+', '', ann)
            elif re.match(r'^-?\d+$', init):
                kinds[name] = 'Int'
            elif re.match(r'^-?\d+\.\d+$', init):
                kinds[name] = 'Double'
            elif init.startswith('"'):
                kinds[name] = 'String'
            elif init in ('true', 'false'):
                kinds[name] = 'Bool'
            elif re.match(r'^[A-Z]\w*\(', init):
                kinds[name] = init.split('(', 1)[0]
        return kinds

    def rename_across(self, code_a: str, code_b: str, names_a=None, names_b=None):
        """Prefer a rename between values of the same kind (annotation or
        literal): a renamed use keeps its members and operators ("value of
        type X has no member Y", a quarter of the gated dataflow failures).
        10% of the draws keep the untyped choice."""
        names_a = names_a or self._dataflow_names(code_a)
        names_b = names_b or self._dataflow_names(code_b)
        ka, kb = self._swift_value_kinds(code_a), self._swift_value_kinds(code_b)
        pairs = [(a, b) for a in names_a for b in names_b
                 if a != b and a in ka and b in kb and ka[a] == kb[b]]
        if pairs and random.random() < self._TYPED_RENAME_SHARE:
            var_a, var_b = random.choice(pairs)
            renamed = self._dataflow_replace(code_b, var_b, var_a)
            if renamed != code_b:
                return code_a, self._tag_renamed_lines(code_b, renamed)
        return super().rename_across(code_a, code_b, names_a, names_b)

    # Only the dataflow strategy is gated; state/declaration subclasses
    # set this to False.
    _GATE_ON_VISIBLE = True
    _UNGATED_SHARE = 0.1

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """A rename into a host with no top-level `let`/`var` cannot
        resolve ("cannot find in scope": 51% of swift's dataflow
        failures); such pairs go to state/declaration fusion, with a 10%
        allowance for the resolver's error path."""
        if not self._GATE_ON_VISIBLE:
            return super().is_viable_pair(parent_a, parent_b)
        if self._visible_dataflow_names(parent_a.content or ""):
            return True
        return random.random() < self._UNGATED_SHARE

    def _dataflow_names(self, code: str):
        """Bare identifiers of the code without its comments: the seeds'
        `// RUN:` / doc-comment lines put `the`, `test`, `not` into the
        pool (21 of 52 viable pairs then found no use site)."""
        return FusionStrategy._dataflow_names(self, self._strip_comments(code))

    def _filter_dataflow_names(self, code: str, names):
        """Drop names that only occur as members (`p.x`), argument labels
        (`f(x: 1)`) or after `@`/`#`: renaming those is "value of type has
        no member" (23% of swift's dataflow failures)."""
        # Swift types and protocols are UpperCamelCase: a rename of
        # `init(x: T)` / `struct S: P` is "cannot find type in scope"
        # (13 of 45 renames drawn from the bare scan of B).
        cands = [n for n in names if not n[:1].isupper()]
        if not cands:
            return []
        # One pass over the file for every candidate at once, grouped by
        # name, instead of a full scan per name: this function was 13 ms
        # of swift's 20 ms fusion cost per iteration. Same answers — the
        # per-name test only looks at that name's own matches.
        alt = '|'.join(re.escape(n) for n in sorted(set(cands), key=len, reverse=True))
        occ_by_name = {}
        for m in re.finditer(r'(?<![\w])(' + alt + r')(?![\w])', code):
            occ_by_name.setdefault(m.group(1), []).append(m)
        out = []
        for n in cands:
            occ = occ_by_name.get(n)
            if not occ:
                continue
            if all((m.start() > 0 and code[m.start() - 1] in '.@#$')
                   or self._SWIFT_LABEL_TAIL_RE.match(code, m.end()) for m in occ):
                continue
            out.append(n)
        return out

    _SWIFT_DECL_KW_RE = re.compile(r'\b(?:func|let|var|class|struct|enum|protocol|typealias|case|actor|extension|associatedtype|init|subscript|operator)\s+$')
    _SWIFT_LABEL_TAIL_RE = re.compile(r'\s*:')       # `name:` argument label, matched at an offset

    def _dataflow_replace(self, code: str, old: str, new: str) -> str:
        """Rename value occurrences only: not `.old` member accesses, not
        `old:` argument labels, not comments (`// CHECK: old`), not the
        declaration itself (`func old(`, `let old`) — those were half of
        the remaining "cannot find in scope" failures."""
        def _is_use(m):
            ls = code.rfind('\n', 0, m.start()) + 1
            before = code[ls:m.start()]
            if '//' in before:
                return False
            if m.start() > 0 and code[m.start() - 1] in '.@#$':
                return False
            if re.match(r'\s*:', code[m.end():m.end() + 2]):
                return False
            if self._SWIFT_DECL_KW_RE.search(before):
                return False
            if re.match(r'\s*\(', code[m.end():m.end() + 3]):
                return False              # callee position ("cannot call value of non-function type")
            return True
        uses = [m for m in re.finditer(r'(?<![\w])' + re.escape(old) + r'(?![\w])', code) if _is_use(m)]
        if not uses:
            return code
        k = min(pick_occurrence_count(), len(uses))
        for m in sorted(random.sample(uses, k), key=lambda x: x.start(), reverse=True):
            code = code[:m.start()] + new + code[m.end():]
        return code

    def _swift_toplevel_names(self, body):
        return {m.group(1) for m in self._SWIFT_TOPLEVEL_DECL_RE.finditer(body)} - {"main"}

    def _dedupe_toplevel(self, a_body, b_body, tag):
        """Rename B's top-level names that A also declares (same idea as
        GoFusionStrategy._dedupe_toplevel; the rename covers every
        occurrence so declaration and uses stay consistent)."""
        collisions = self._swift_toplevel_names(a_body) & self._swift_toplevel_names(b_body)
        for name in sorted(collisions, key=len, reverse=True):
            b_body = rename_all_word_occurrences(b_body, name, _unique_suffixed(a_body, name, tag))
        return b_body, collisions

    def _extract_vars(self, code):
        """
        Naive extraction of top-level variable definitions like 'var x = ...' or 'let x = ...'
        Returns a list of (var_name, inferred_type_hint) tuples.
        """
        # Matches: var x = 10, let y: Int = 20, var s = "string"
        # Group 2 is name, Group 3 is optional type hint, Group 4 is value
        # Column 0 only (an indented `let` is a function's local: "cannot
        # find in scope" when donated), modifiers allowed (`public let`),
        # any type up to the `=` (`[Int]`, `Foo<T>`): with the old pattern
        # 37 of 95 viable pairs found no donor and made no rename.
        regex = (r'^(?:(?:public|private|internal|fileprivate|open|static|final|lazy|weak|unowned|nonisolated)\s+)*'
                 r'(var|let)\s+([a-zA-Z0-9_]+)(\s*:\s*[^=\n]+?)?\s*=\s*(.+)')
        vars_found = []
        for line in code.splitlines():
            match = re.match(regex, line)
            if match:
                name = match.group(2)
                val_str = match.group(4).strip()
                
                # Simple type inference based on value structure
                inferred_type = "Any"
                if val_str.isdigit():
                    inferred_type = "Int"
                elif val_str.startswith('"'):
                    inferred_type = "String"
                elif val_str == "true" or val_str == "false":
                    inferred_type = "Bool"
                elif val_str.startswith("["):
                    inferred_type = "Array"
                
                vars_found.append((name, inferred_type))
        return vars_found

    _SWIFT_ANY_LITERAL_RE = re.compile(
        r'(?<![a-zA-Z0-9_."])\d+(?![a-zA-Z0-9_."])|"[^"]*"|\b(?:true|false)\b')



    def _bug_primitives(self, bridge_var: str, bridge_type: str) -> list:
        """
        Phase-directed bug primitives for the Swift compiler pipeline.
        Each primitive targets a distinct stress area: type inference,
        SIL verification, generics monomorphization, existentials, closures,
        ownership, concurrency, dynamic casting, and property wrappers.

        All symbols are prefixed _ffl_ to avoid collisions with seed code.
        The bridge_var is woven into each primitive so the constraint solver
        must reason about a cross-seed value of unknown-to-it provenance,
        amplifying the chance of triggering edge-case assertion failures.

        'bridge_type' drives which Swift type annotation is used for the
        bridge slot — Int, String, Bool, or Any (erased to protocol).
        """
        # Map inferred bridge type to Swift annotation used inside primitives
        _type_ann = {"Int": "Int", "String": "String", "Bool": "Bool"}.get(bridge_type, "Any")
        # A safe cast expression that works for all bridge types
        _as_int  = f"(Int(exactly: {bridge_var} as AnyObject as! NSObject as? Int ?? 0) ?? 0)" \
                   if bridge_type == "Any" else \
                   f"(Int(exactly: {bridge_var}) ?? 0)" if bridge_type == "Int" else "0"
        _bv = bridge_var  # shorthand

        # --- P1: Generic type-inference & constraint-solver stress ---
        # Targets: ConstraintSystem, associated-type deduction, where-clause
        # checking, and the generic specialisation pipeline.
        # Feeding a cross-seed bridge value into a deeply nested generic forces
        # the constraint solver to reason about a type it has no context for.
        p1 = f"""
// P1: Generic constraint solver & associated-type stress
protocol _FflEquatable {{
    associatedtype Value
    func value() -> Value
}}
struct _FflBox<T>: _FflEquatable {{
    private let _v: T
    init(_ v: T) {{ self._v = v }}
    func value() -> T {{ return _v }}
}}
struct _FflNested<Outer: _FflEquatable, Inner: _FflEquatable>
    where Outer.Value == Inner.Value {{
    let outer: Outer
    let inner: Inner
    func merged() -> Outer.Value {{ outer.value() }}
}}
func _ffl_p1_infer<T>(_ a: T, _ b: T) -> [T] {{ [a, b] }}
do {{
    let _ffl_box1 = _FflBox({_bv})
    let _ffl_box2 = _FflBox({_bv})
    let _ffl_nest = _FflNested(outer: _ffl_box1, inner: _ffl_box2)
    let _ffl_arr  = _ffl_p1_infer(_ffl_nest.merged(), _ffl_nest.outer.value())
    _ = _ffl_arr
}}
"""

        # --- P2: Existential boxing & protocol metatype stress ---
        # Targets: existential containers (type erasure), protocol metatypes,
        # and the `any`/`some` split introduced in Swift 5.7.
        # Repeated any↔concrete round-trips exercise open-existential SIL
        # lowering and protocol witness table lookup.
        p2 = f"""
// P2: Existential boxing / any-Protocol metatype stress
protocol _FflShape {{
    func area() -> Double
    var tag: String {{ get }}
}}
struct _FflCircle: _FflShape {{
    let r: Double
    func area() -> Double {{ .pi * r * r }}
    var tag: String {{ "circle" }}
}}
struct _FflRect: _FflShape {{
    let w, h: Double
    func area() -> Double {{ w * h }}
    var tag: String {{ "rect" }}
}}
func _ffl_p2_sum(_ shapes: [any _FflShape]) -> Double {{
    shapes.reduce(0.0) {{ $0 + $1.area() }}
}}
do {{
    let _ffl_r = Double(String(describing: {_bv}).count)
    let _ffl_shapes: [any _FflShape] = [_FflCircle(r: _ffl_r), _FflRect(w: _ffl_r, h: 2.0)]
    _ = _ffl_p2_sum(_ffl_shapes)
    let _ffl_meta: any _FflShape.Type = _FflCircle.self
    _ = _ffl_meta.init(r: _ffl_r)
}}
"""

        # --- P3: Opaque result types (`some`) & reverse type inference ---
        # Targets: reverse-inference of opaque return types, primary associated
        # types, and the SIL opaque-type lowering pass.
        # Returning a bridge-value-dependent concrete type through `some Protocol`
        # forces the compiler to prove type identity at the call site.
        p3 = f"""
// P3: Opaque result type (some) reverse-inference stress
protocol _FflProducer {{
    associatedtype Output
    func produce() -> Output
}}
struct _FflIntProducer: _FflProducer {{
    let seed: Int
    func produce() -> Int {{ seed &* 6364136223846793005 &+ 1442695040888963407 }}
}}
struct _FflStrProducer: _FflProducer {{
    let seed: String
    func produce() -> String {{ seed + seed }}
}}
func _ffl_p3_make(_ flag: Bool) -> some _FflProducer {{
    if flag {{ return _FflIntProducer(seed: 42) as! any _FflProducer as! _FflIntProducer }}
    return _FflIntProducer(seed: 0)
}}
do {{
    let _ffl_flag = String(describing: {_bv}).isEmpty
    let _ffl_prod = _ffl_p3_make(_ffl_flag)
    _ = _ffl_prod.produce()
}}
"""

        # --- P4: Closure capture, @escaping, and ownership stress ---
        # Targets: capture-list lowering, @escaping vs noescape ABI, and
        # the SIL ownership verifier's tracking of captured value lifetimes.
        # Capturing a bridge variable in nested closures of mixed escaping-ness
        # forces SIL to generate both stack and heap closures in the same function.
        p4 = f"""
// P4: Closure capture / @escaping / ownership stress
func _ffl_p4_apply<T>(_ f: () -> T) -> T {{ f() }}
func _ffl_p4_escape<T>(_ f: @escaping () -> T) -> () -> T {{ f }}
do {{
    var _ffl_cap = {_bv}
    // noescape: bridge captured by reference on the stack
    let _ffl_local = _ffl_p4_apply {{ _ffl_cap }}
    // @escaping: bridge promoted to heap box
    let _ffl_esc   = _ffl_p4_escape {{ _ffl_cap }}
    // nested closure capturing both outer and inner captures
    let _ffl_nest: () -> String = {{
        let inner = _ffl_esc()
        return "\\(inner) \\(_ffl_local)"
    }}
    _ = _ffl_nest()
    // mutation after escape — probes copy-on-write / exclusive-access
    _ffl_cap = {_bv}
    _ = _ffl_esc()
}}
"""

        # --- P5: Dynamic casting chain (as?, as!, type(of:)) ---
        # Targets: dynamic_cast SIL instruction, bridging conversions between
        # Swift and ObjC/Foundation types, and the metadata lookup machinery.
        # Chaining casts through protocol existentials and concrete types
        # exercises paths in the runtime that the type checker cannot fully
        # evaluate statically.
        p5 = f"""
// P5: Dynamic casting chain stress
protocol _FflCastable: AnyObject {{}}
class _FflBase: _FflCastable {{
    var v: Int = 0
}}
class _FflDerived: _FflBase {{
    var extra: String = ""
}}
func _ffl_p5_cast(_ obj: AnyObject) -> String {{
    if let d = obj as? _FflDerived {{ return "derived:\\(d.extra)" }}
    if let b = obj as? _FflBase    {{ return "base:\\(b.v)" }}
    if let s = obj as? CustomStringConvertible {{ return s.description }}
    return "unknown:\\(type(of: obj))"
}}
do {{
    let _ffl_seed = String(describing: {_bv}).count
    let _ffl_obj: AnyObject = _ffl_seed % 2 == 0
        ? _FflDerived() as AnyObject
        : _FflBase()    as AnyObject
    _ = _ffl_p5_cast(_ffl_obj)
    // Force-cast through Any — stresses value-witness metadata path
    let _ffl_any: Any = {_bv}
    _ = _ffl_any as? Int
    _ = _ffl_any as? String
    _ = _ffl_any as? Bool
    _ = type(of: _ffl_any)
}}
"""

        # --- P6: Non-copyable (~Copyable) ownership & consume/borrow ---
        # Targets: the move-only type verifier, consume/borrow operator
        # lowering, and the SIL ownership SSA verifier.
        # Move-only types must never be copied — the compiler must insert
        # explicit consumes and verify no path aliases a consumed value.
        p6 = f"""
// P6: Non-copyable (~Copyable) consume/borrow stress
struct _FflMoveOnly: ~Copyable {{
    var payload: Int
    init(_ v: Int) {{ payload = v }}
    consuming func consume() -> Int {{ payload }}
    borrowing func inspect() -> Int {{ payload }}
}}
func _ffl_p6_transfer(_ v: consuming _FflMoveOnly) -> Int {{
    v.consume()
}}
do {{
    var _ffl_mo = _FflMoveOnly(String(describing: {_bv}).count)
    _ = _ffl_mo.inspect()           // borrow — ownership retained
    let _ffl_result = _ffl_p6_transfer(_ffl_mo) // consume — ownership transferred
    _ = _ffl_result
    // Re-init after consume
    _ffl_mo = _FflMoveOnly(0)
    _ = _ffl_mo.inspect()
}}
"""

        # --- P7: Actor isolation & Sendable conformance ---
        # Targets: actor isolation checker, @MainActor, Sendable inference,
        # and the concurrency diagnostics pass in the Swift compiler.
        # Crossing actor isolation boundaries with a bridge value stresses
        # the data-race safety analysis without requiring actual concurrency.
        p7 = f"""
// P7: Actor isolation / Sendable / @MainActor stress
actor _FflCounter {{
    var count: Int = 0
    func increment(by n: Int) {{ count += n }}
    func get() -> Int {{ count }}
}}
@MainActor
func _ffl_p7_main_work(_ v: Int) -> String {{
    return "main:\\(v)"
}}
struct _FflSendableVal: Sendable {{
    let data: Int
}}
func _ffl_p7_drive() async {{
    let _ffl_actor = _FflCounter()
    let _ffl_n     = String(describing: {_bv}).count
    await _ffl_actor.increment(by: _ffl_n)
    let _ffl_c = await _ffl_actor.get()
    let _ffl_sv = _FflSendableVal(data: _ffl_c)
    _ = _ffl_sv
}}
"""

        # --- P8: Property wrapper composition & synthesised members ---
        # Targets: property wrapper type-checking, synthesised _storage
        # access paths, init(wrappedValue:) overload resolution, and
        # the SIL lowering of composed @propertyWrapper chains.
        p8 = f"""
// P8: Property wrapper composition stress
@propertyWrapper
struct _FflClamped<T: Comparable> {{
    private var _v: T
    let lo: T, hi: T
    init(wrappedValue: T, lo: T, hi: T) {{
        _v = min(max(wrappedValue, lo), hi)
        self.lo = lo; self.hi = hi
    }}
    var wrappedValue: T {{
        get {{ _v }}
        set {{ _v = min(max(newValue, lo), hi) }}
    }}
    var projectedValue: (T, T) {{ (lo, hi) }}
}}
@propertyWrapper
struct _FflLogged<T: CustomStringConvertible> {{
    var wrappedValue: T
    init(wrappedValue: T) {{ self.wrappedValue = wrappedValue }}
    var projectedValue: String {{ "logged:\\(wrappedValue)" }}
}}
struct _FflSettings {{
    @_FflClamped(lo: 0, hi: 100) var volume: Int = 50
    @_FflLogged var name: String = "default"
}}
do {{
    var _ffl_s = _FflSettings()
    _ffl_s.volume = String(describing: {_bv}).count % 200  // may exceed hi → clamped
    _ffl_s.name   = String(describing: {_bv})
    _ = _ffl_s.$name
    _ = _ffl_s.$volume
}}
"""

        # --- P9: Result builder & control-flow desugaring ---
        # Targets: @resultBuilder transform, buildBlock/buildOptional/
        # buildEither overload resolution, and the SIL lowering of
        # builder-transformed closures with complex control flow.
        p9 = f"""
// P9: @resultBuilder control-flow desugaring stress
@resultBuilder
struct _FflHTML {{
    static func buildBlock(_ parts: String...) -> String {{ parts.joined() }}
    static func buildOptional(_ part: String?) -> String {{ part ?? "" }}
    static func buildEither(first:  String) -> String {{ "<first>\\(first)</first>" }}
    static func buildEither(second: String) -> String {{ "<second>\\(second)</second>" }}
    static func buildArray(_ parts: [String]) -> String {{ parts.joined(separator: "\\n") }}
}}
func _ffl_p9_render(_ flag: Bool, items: [String]) -> String {{
    @_FflHTML var body: String {{
        "<root>"
        if flag {{
            "<active/>"
        }} else {{
            "<inactive/>"
        }}
        for item in items {{
            "<item>\\(item)</item>"
        }}
        if items.isEmpty {{
            "<empty/>"
        }}
        "</root>"
    }}
    return body
}}
do {{
    let _ffl_desc  = String(describing: {_bv})
    let _ffl_items = _ffl_desc.split(separator: " ").map(String.init)
    _ = _ffl_p9_render(_ffl_items.isEmpty, items: _ffl_items)
}}
"""

        return [p1, p2, p3, p4, p5, p6, p7, p8, p9]

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        sa = parent_a.content
        sb = parent_b.content

        # 1. Separate Structure
        a_body, a_imports = self._split_imports_and_body(sa)
        b_body, b_imports = self._split_imports_and_body(sb)
        all_imports = sorted(list(set(a_imports + b_imports)))

        # 2. Analyze Variables in A
        a_vars = self._extract_vars(a_body)
        if not a_vars:
            # `let x =` with the initializer on the next line, a tuple
            # pattern, a computed property: the viability gate saw a
            # top-level binding that the extractor cannot type. Donate it
            # untyped rather than making no rename at all.
            a_vars = [(n, "Any") for n in sorted(self._visible_dataflow_names(a_body))]

        # 3. Create Bridge
        # Pick a variable from A to inject into B
        # 4. Rename one of B's names to one of A's. A's declarations are
        # top-level, so the name really is in scope where B's body runs;
        # when the types disagree the child is ill-typed, which still
        # drives Swift's type checker and diagnostics.
        donor_var = None
        donor_type = "Any"
        final_b_body = b_body
        renamed_any = False
        b_first = False
        if a_vars:
            donor_var, donor_type = random.choice(a_vars)
            new_a, final_b_body = self.rename_across(a_body, b_body,
                                                     names_a=[donor_var])
            renamed_any = final_b_body != b_body or new_a != a_body
        else:
            # A has no top-level binding (the ungated 10%): the base rule
            # donates from B into A when B has one -- an edge in the
            # other direction rather than none.
            new_a, final_b_body = self.rename_across(a_body, b_body)
            renamed_any = final_b_body != b_body or new_a != a_body
            if new_a != a_body:
                # The base rename donated from B into A: keep the renamed
                # A (it was discarded before) and emit B first -- a
                # top-level `let` must precede its use in main.swift.
                a_body, b_first = new_a, True
        # After the rename, as in Go: the rename may put a colliding
        # name back, and Swift rejects the redeclaration outright.
        final_b_body, _ = self._dedupe_toplevel(
            a_body, final_b_body, f"b{re.sub(r'[^a-zA-Z0-9]', '', parent_b.id)[:6]}")

        # 5. Pick one bug primitive and append it
        # Use a sentinel var if A contributed no name, so primitives still compile
        prim_var  = donor_var or "_ffl_sentinel"
        prim_type = donor_type
        sentinel_decl = "" if donor_var else "var _ffl_sentinel: Int = 0\n"

        primitives  = self._bug_primitives(prim_var, prim_type)
        chosen_prim = random.choice(primitives)

        # 6. Assemble: Imports -> A -> B -> Primitive
        # A's variables are visible to B because they are top-level.
        final_content = "\n".join(all_imports) + "\n\n"
        if b_first:
            final_content += f"// --- Seed B ---\n{final_b_body}\n"
            final_content += f"// --- Seed A ---\n{a_body}\n"
        else:
            final_content += f"// --- Seed A ---\n{a_body}\n"
            final_content += f"// --- Seed B ---\n{final_b_body}\n"
        final_content += f"{sentinel_decl}"
        final_content += f"// --- Bug Primitive ---\n{chosen_prim}\n"

        return Seed(
            content=final_content,
            metadata={
                "parents": [parent_a.id, parent_b.id],
                "type": "swift",
                # `df_none`: no rename applied (no use site for any
                # candidate) -- the plain combination, reported as such.
                "mode": "df_ab" if renamed_any else "df_none_ab",
                "description": f"Fused {parent_a.id} + {parent_b.id}"
            }
        )


class SwiftStateFusionStrategy(SwiftFusionStrategy):
    _GATE_ON_VISIBLE = False
    """
    State fusion for Swift (core/state_analysis.py): grafts one seed's
    continuation into the other's state at a profiled most complex state
    (`deinit`/`.close()`, an `as`/`as!`/`as?` cast, a `do`/`catch`
    boundary) instead of SwiftFusionStrategy's single-literal bridge +
    phase-directed bug primitive. Complements it rather than replacing it.
    """

    def _state_prepare(self, host: Seed, donor: Seed):
        host_body, host_imports = self._split_imports_and_body(host.content)
        donor_body, donor_imports = self._split_imports_and_body(donor.content)
        donor_body, _ = self._dedupe_toplevel(
            host_body, donor_body, f"d{re.sub(r'[^a-zA-Z0-9]', '', donor.id)[:6]}")
        return host_body, donor_body, sorted(set(host_imports) | set(donor_imports))

    def _state_graft_donor(self, donor_body: str, donor_point) -> str:
        from .state_analysis import truncate_to_balanced
        lines = donor_body.splitlines()
        start = (donor_point.line_idx + 1) if donor_point else 0
        return "\n".join(lines[:truncate_to_balanced(donor_body, start, "swift")])

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_state_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [
            self._build_state_fused(parent_a, parent_b, "ab"),
            self._build_state_fused(parent_b, parent_a, "ba"),
        ]


class SwiftDeclarationFusionStrategy(SwiftFusionStrategy):
    _GATE_ON_VISIBLE = False
    """
    Declaration fusion for Swift: injects a donor-declared type/protocol
    into a host type's inheritance/conformance clause
    (`class Foo: Bar, DonorProto { ... }`). Swift resolves top-level
    declarations across the whole file in a first pass before checking
    bodies, so declaration order doesn't matter the way it does in
    PHP/Python — but a class/struct/enum claiming to conform to a
    protocol it doesn't fully implement, or a class trying to inherit
    from a struct/enum/protocol (only classes support superclass
    inheritance), is a pure declare/typecheck-time error, no call needed.
    """

    # `class func` / `class var` are static members, not type headers.
    _SWIFT_TYPE_HEADER_RE = re.compile(
        r'\b(?P<kind>class|struct|enum|protocol)\s+(?!(?:func|var|let|init|subscript)\b)(?P<name>[A-Za-z_]\w*)'
        r'(?:\s*<[^>]*>)?'
        r'(?P<conforms>\s*:\s*[^{]+)?'
        r'\s*\{'
    )

    def _usable_donor_decls(self, code: str, host_has_class: bool):
        """Donor declarations with a legal slot in the host: a non-generic
        protocol, or a non-generic class when the host has a class."""
        out = []
        for m in self._SWIFT_TYPE_HEADER_RE.finditer(code):
            generic = m.group(0).split(m.group('name'), 1)[1].lstrip().startswith('<')
            if generic:
                continue
            if m.group('kind') == 'protocol':
                # Only protocols whose every requirement can be stubbed
                # (no associatedtype/subscript/where, no inherited
                # protocols): "does not conform" was 16 of 103 conformance
                # children, all of these shapes.
                if self._protocol_stubs(code, m.group('name'), 'struct') is None:
                    continue
                out.append((m.group('kind'), m.group('name'), False))
            elif m.group('kind') == 'class' and host_has_class:
                line_start = code.rfind('\n', 0, m.start()) + 1
                if re.search(r'\bfinal\b', code[line_start:m.start()]):
                    continue              # "inheritance from a final class"
                out.append((m.group('kind'), m.group('name'), False))
        return out

    _SWIFT_STORED_RE = re.compile(r'(?m)^[ \t]*(?:(?:public|private|internal|fileprivate|final|static|lazy|weak|unowned)\s+)*(?:var|let)\s+[A-Za-z_]\w*\s*:\s*[^=\n{]+$')
    _SWIFT_INIT_PARAM_RE = re.compile(r'\binit\s*[?!]?\s*\(\s*[^)\s]')   # `init?(coder:)` too
    _SWIFT_CASE_RE = re.compile(r'(?m)^[ \t]*case\s+([A-Za-z_]\w*)\s*(?:,|$|//)')

    def _instance_donor_decls(self, code: str):
        """(kind, name, expression) for donor types a host can hold a value
        of without knowing more: a non-generic struct/class whose stored
        properties all have defaults and that declares no parameterised
        `init`, or an enum with a payload-free case."""
        out = []
        for m in self._SWIFT_TYPE_HEADER_RE.finditer(code):
            kind, name = m.group('kind'), m.group('name')
            if kind == 'protocol' or m.group(0).split(name, 1)[1].lstrip().startswith('<'):
                continue
            # Top-level only: a type nested in another type or extension
            # is not in scope at the top level ("cannot find X in scope").
            line_start = code.rfind('\n', 0, m.start()) + 1
            if code[line_start:m.start()].strip() not in ('', 'public', 'private', 'internal', 'fileprivate', 'final', 'public final', 'open', 'indirect'):
                continue
            if code[line_start:m.start()] and code[line_start] in ' \t':
                continue
            body_start = m.end()
            depth, i = 1, body_start
            while i < len(code) and depth:
                depth += (code[i] == '{') - (code[i] == '}')
                i += 1
            body = code[body_start:i - 1]
            if kind == 'enum':
                cm = self._SWIFT_CASE_RE.search(body)
                if cm:
                    out.append((kind, name, f"{name}.{cm.group(1)}"))
                continue
            if self._SWIFT_STORED_RE.search(body) or self._SWIFT_INIT_PARAM_RE.search(body):
                continue
            if re.search(r'(?m)^[ \t]*(?:required\s+)?init\s*\(\s*\)', body) or True:
                out.append((kind, name, f"{name}()"))
        return out

    def _inject_instance(self, code: str, donor_expr: str):
        """Host without a type to hang a conformance on: a top-level value
        of the donor's type, used once (single-file compilation treats the
        file as main.swift, so top-level statements are legal)."""
        stmt = f"let fflObj = {donor_expr}  {self._tag('declaration')}\n_ = fflObj\n"
        return code.rstrip("\n") + "\n\n" + stmt, True

    def _direction_viable(self, host: Seed, donor: Seed) -> bool:
        h, d = host.content or "", donor.content or ""
        if not self._SWIFT_TYPE_HEADER_RE.search(d):
            return False
        has_class = any(m.group('kind') == 'class' for m in self._SWIFT_TYPE_HEADER_RE.finditer(h))
        if self._SWIFT_TYPE_HEADER_RE.search(h) and self._usable_donor_decls(d, has_class):
            return True
        return bool(self._instance_donor_decls(d))

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """The donor declares a type; the host either has a type with a
        legal slot for it (protocol conformance, class inheritance) or
        can hold a value of a donor type (struct/class with defaulted
        stored properties, enum with a payload-free case). The slot-only
        gate left 70 of 300 pairs viable."""
        return self._direction_viable(parent_a, parent_b) or self._direction_viable(parent_b, parent_a)

    _SWIFT_REQ_FUNC_RE = re.compile(r'^[ \t]*((?:(?:static|mutating|class)\s+)*func\s+[A-Za-z_]\w*\s*(?:<[^>\n]*>)?\s*\([^)\n]*\)(?:\s*(?:async|throws|rethrows))*(?:\s*->\s*[^{\n]+?)?)\s*$', re.M)
    _SWIFT_REQ_VAR_RE = re.compile(r'^[ \t]*((?:static\s+)?var\s+[A-Za-z_]\w*\s*:\s*[^{\n]+?)\s*\{\s*get(\s+set)?\s*\}\s*$', re.M)
    _SWIFT_REQ_INIT_RE = re.compile(r'^[ \t]*(init\s*\([^)\n]*\))\s*$', re.M)

    def _protocol_stubs(self, donor_body: str, proto_name: str, host_kind: str):
        """Member stubs satisfying every requirement of `protocol
        proto_name` in `donor_body`, or None when a requirement is of a
        kind not stubbed here (associatedtype, subscript, a where clause).
        A conformance without them was "type X does not conform to
        protocol Y", 16 of 168 chained declaration failures."""
        pm = re.search(r'(?m)^[ \t]*(?:public\s+)?protocol\s+' + re.escape(proto_name) + r'\b([^{\n]*)\{', donor_body)
        if not pm or 'where' in pm.group(1):
            return None
        # Inherited protocols bring requirements this scan cannot see
        # (`protocol Composed: A, B`); layout constraints are fine.
        parents = [x.strip() for x in pm.group(1).lstrip(': ').split(',') if x.strip()]
        if any(x not in ('AnyObject', 'Sendable', 'class') for x in parents):
            return None
        depth, i = 1, pm.end()
        while i < len(donor_body) and depth:
            depth += (donor_body[i] == '{') - (donor_body[i] == '}')
            i += 1
        body = donor_body[pm.end():i - 1]
        stubs = []
        for line in body.splitlines():
            st = line.strip()
            if not st or st.startswith('//'):
                continue
            fm = self._SWIFT_REQ_FUNC_RE.match(line)
            vm = self._SWIFT_REQ_VAR_RE.match(line)
            im = self._SWIFT_REQ_INIT_RE.match(line)
            if fm:
                stubs.append(f"    {fm.group(1)} {{ fatalError() }}")
            elif vm:
                if vm.group(2):
                    stubs.append(f"    {vm.group(1)} {{ get {{ fatalError() }} set {{}} }}")
                else:
                    stubs.append(f"    {vm.group(1)} {{ fatalError() }}")
            elif im:
                kw = "required " if host_kind == 'class' else ""
                stubs.append(f"    {kw}{im.group(1)} {{ fatalError() }}")
            else:
                return None
        return stubs

    def _inject_conformance(self, code: str, donor_name: str, donor_body: str = ""):
        matches = list(self._SWIFT_TYPE_HEADER_RE.finditer(code))
        if not matches:
            return code, False
        m = random.choice(matches)
        brace_pos = m.end() - 1
        if m.group('conforms'):
            new_code = code[:brace_pos].rstrip() + f", {donor_name} " + code[brace_pos:]
        else:
            new_code = code[:brace_pos].rstrip() + f": {donor_name} " + code[brace_pos:]
        stubs = self._protocol_stubs(donor_body, donor_name, m.group('kind')) if donor_body else None
        if stubs:
            # Only members the host does not already declare.
            hb = new_code.find('{', m.start())
            depth, j = 1, hb + 1
            while j < len(new_code) and depth:
                depth += (new_code[j] == '{') - (new_code[j] == '}')
                j += 1
            host_members = set(re.findall(r'\b(?:func|var|let)\s+([A-Za-z_]\w*)', new_code[hb:j]))
            keep = [st for st in stubs
                    if not (re.search(r'\b(?:func|var)\s+([A-Za-z_]\w*)', st) and
                            re.search(r'\b(?:func|var)\s+([A-Za-z_]\w*)', st).group(1) in host_members)]
            if keep:
                new_code = new_code[:j - 1] + "\n" + "\n".join(keep) + "\n" + new_code[j - 1:]
        new_code = self._tag_after(new_code, m.start(), 'declaration')
        return new_code, True

    def _inject_superclass(self, code: str, donor_name: str, donor_body: str = ""):
        """`class Host: DonorClass` — the superclass must come first in
        the inheritance clause, on a class that has none yet. A host
        method that shares its name with a donor method gets `override`
        ("overriding declaration requires an 'override' keyword", 8 of
        87 chained declaration failures)."""
        # A host class whose clause already starts with a class (one
        # declared in either seed, or NSObject) has its superclass slot
        # taken: "multiple inheritance from classes".
        known_classes = {mm.group('name') for mm in self._SWIFT_TYPE_HEADER_RE.finditer(code + "\n" + (donor_body or ""))
                         if mm.group('kind') == 'class'} | {'NSObject'}
        matches = [m for m in self._SWIFT_TYPE_HEADER_RE.finditer(code)
                   if m.group('kind') == 'class'
                   and not (m.group('conforms')
                            and re.sub(r'^[:\s]+', '', m.group('conforms')).split(',')[0].strip() in known_classes)]
        if not matches:
            return code, False
        m = random.choice(matches)
        if m.group('conforms'):
            at = m.start('conforms')
            new_code = code[:at] + f": {donor_name}," + code[at:].lstrip()[1:]  # replace leading ':'
        else:
            brace_pos = m.end() - 1
            new_code = code[:brace_pos].rstrip() + f": {donor_name} " + code[brace_pos:]
        donor_funcs = set()
        dm = re.search(r'(?m)^[ \t]*(?:(?:final|public|open|internal)\s+)*class\s+' + re.escape(donor_name) + r'\b[^{]*\{', donor_body or "")
        if dm:
            depth, i = 1, dm.end()
            while i < len(donor_body) and depth:
                depth += (donor_body[i] == '{') - (donor_body[i] == '}')
                i += 1
            donor_funcs = set(re.findall(r'\bfunc\s+([A-Za-z_]\w*)\s*\(', donor_body[dm.end():i]))
            donor_has_init0 = bool(re.search(r'(?m)^[ \t]*(?:(?:public|required|convenience|internal)\s+)*init\s*\(\s*\)', donor_body[dm.end():i]))
        else:
            donor_has_init0 = False
        if donor_has_init0:
            # A host `init()` now overrides the inherited one.
            hb = new_code.find('{', m.start())
            depth, j = 1, hb + 1
            while j < len(new_code) and depth:
                depth += (new_code[j] == '{') - (new_code[j] == '}')
                j += 1
            body = re.sub(r'(?m)^([ \t]*(?:(?:public|private|internal|fileprivate|required)\s+)*)(?!override\b)((?:convenience\s+)?init\s*\(\s*\))',
                          r'\1override \2', new_code[hb:j])
            new_code = new_code[:hb] + body + new_code[j:]
        if donor_funcs:
            # only inside the host class's own body
            hb = new_code.find('{', m.start())
            depth, j = 1, hb + 1
            while j < len(new_code) and depth:
                depth += (new_code[j] == '{') - (new_code[j] == '}')
                j += 1
            body = new_code[hb:j]
            body = re.sub(r'(?m)^([ \t]*(?:(?:public|private|internal|fileprivate|final)\s+)*)(?!override\b)((?:static\s+|class\s+)?func\s+(' + '|'.join(map(re.escape, donor_funcs)) + r')\s*\()',
                          r'\1override \2', body)
            new_code = new_code[:hb] + body + new_code[j:]
        return self._tag_after(new_code, m.start(), 'declaration'), True

    def _build_declaration_fused_test(self, host: Seed, donor: Seed, direction: str) -> Seed:
        host_src, donor_src = host.content, donor.content
        host_body, host_imports = self._split_imports_and_body(host_src)
        donor_body, donor_imports = self._split_imports_and_body(donor_src)
        all_imports = sorted(set(host_imports) | set(donor_imports))
        donor_body, _ = self._dedupe_toplevel(
            host_body, donor_body, f"d{re.sub(r'[^a-zA-Z0-9]', '', donor.id)[:6]}")

        # Kind-aware slot: a protocol goes into a conformance list, a
        # class becomes a superclass; a struct/enum has no legal slot and
        # is only drawn on the 20% mismatch path. Measured with kind
        # ignored: "inheritance from non-protocol type" was 25-35% of
        # declaration-fusion failures and 9 of 106 viable pairs compiled.
        donor_decls = [(m.group('kind'), m.group('name'), bool(m.group(0).split(m.group('name'), 1)[1].lstrip().startswith('<')))
                       for m in self._SWIFT_TYPE_HEADER_RE.finditer(donor_body)]
        host_has_class = any(m.group('kind') == 'class'
                             for m in self._SWIFT_TYPE_HEADER_RE.finditer(host_body))
        fused_host, applied = host_body, False
        if donor_decls:
            donor_kind, donor_name, _generic = random.choice(donor_decls)
            # 10% (was 20%) of draws keep a kind-mismatched donor: in chained
            # mode the draw happens per step, and "inheritance from
            # non-protocol type" was 49 of 168 chained declaration failures.
            strict = random.random() < 0.9
            if strict:
                # A protocol fits any host; a class only a class host
                # without a superclass; a generic donor needs arguments
                # the host does not have ("requires arguments in <...>").
                usable = self._usable_donor_decls(donor_body, host_has_class)
                if usable:
                    donor_kind, donor_name, _generic = random.choice(usable)
                else:
                    # No protocol and no class for a class host: a
                    # struct/enum in a conformance list is "inheritance
                    # from non-protocol type" by construction (20 of 103
                    # conformance children); the instance mode below has
                    # a slot for it.
                    donor_kind = None
            if donor_kind == 'class' and host_has_class:
                fused_host, applied = self._inject_superclass(host_body, donor_name, donor_body)
                if not applied and strict:
                    # Every host class already has a superclass: a class
                    # in a struct's conformance list fails the same way.
                    protos = [d for d in self._usable_donor_decls(donor_body, False)]
                    if protos:
                        donor_kind, donor_name, _generic = random.choice(protos)
                    else:
                        donor_kind = None
            if donor_kind and not applied and self._SWIFT_TYPE_HEADER_RE.search(host_body):
                fused_host, applied = self._inject_conformance(host_body, donor_name, donor_body)
        mode_name = 'conformance'
        if not applied:
            inst = self._instance_donor_decls(donor_body)
            if inst:
                _k, _n, expr = random.choice(inst)
                fused_host, applied = self._inject_instance(host_body, expr)
                mode_name = 'instance'

        final_content = "\n".join(all_imports) + "\n\n" + donor_body + "\n" + fused_host

        return Seed(content=final_content, metadata={
            "parents": [host.id, donor.id],
            "type": "swift",
            "mode": f"decl_{mode_name if applied else 'none'}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({direction})",
        })

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        if not self._direction_viable(parent_a, parent_b) and self._direction_viable(parent_b, parent_a):
            return self._build_declaration_fused_test(parent_b, parent_a, "ba")
        return self._build_declaration_fused_test(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        out = []
        if self._direction_viable(parent_a, parent_b):
            out.append(self._build_declaration_fused_test(parent_a, parent_b, "ab"))
        if self._direction_viable(parent_b, parent_a):
            out.append(self._build_declaration_fused_test(parent_b, parent_a, "ba"))
        return out or [self._build_declaration_fused_test(parent_a, parent_b, "ab")]


# ==========================================
# MLIR Specific Fusion Strategy
# ==========================================

class MLIRFusionStrategy(FusionStrategy):
    LANGUAGE = "mlir"

    # ── Dataflow fusion hooks (see FusionStrategy.rename_across) ──

    _MLIR_SYMBOL_RE = re.compile(r'@[\w$.-]+')
    _MLIR_SSA_RE = re.compile(r'%[\w$.#-]+')

    # `func.func @f(%a: T, %b: U)` / `call @g(%x, %y)`: the arity of a
    # symbol as defined and as called.
    # The dialect of the defining/calling op (`llvm.` / `func.` / bare)
    # is captured too: an `llvm.call` redirected to a `func.func` is
    # "does not reference a valid LLVM function".
    _MLIR_FUNC_SIG_RE = re.compile(r'(?:^|\s)((?:[\w]+\.)?)func(?:\s+\w+)*\s+(@[\w$.-]+)\s*\(([^)]*)\)')
    _MLIR_CALL_RE = re.compile(r'(?:^|\s)((?:[\w]+\.)?)call(?:\s+\w+)*\s+(@[\w$.-]+)\s*\(([^)]*)\)')
    _TYPED_RENAME_SHARE = 0.9

    def rename_across(self, code_a: str, code_b: str, names_a=None, names_b=None):
        """Prefer redirecting one of B's calls to a symbol of A that takes
        the same number of operands ("incorrect number of operands for
        callee" was half of the dataflow failures once the rename always
        fired). The types may still disagree -- that is the edge the
        verifier then checks. 10% of the draws keep the untyped choice."""
        if random.random() < self._TYPED_RENAME_SHARE:
            # Count `%name:` parameters and `%name` operands: a comma
            # split miscounted `tensor<?x?xf32, #alias>` types (a 3-ary
            # callee counted as 5).
            arity_a = {}
            for m in self._MLIR_FUNC_SIG_RE.finditer(code_a):
                # `llvm.func @f(!llvm.ptr, i64)` lists types only; count
                # top-level commas then. `func.func @f(%a: T, %b: U)` lists
                # `%name:` parameters.
                params = m.group(3)
                n = len(re.findall(r'%[\w$.]+\s*:', params))
                if not n and params.strip():
                    n = len(re.sub(r'<[^<>]*>', '', re.sub(r'<[^<>]*>', '', params)).split(','))
                arity_a.setdefault(m.group(2), ((m.group(1) or 'func.'), n))
            calls_b = {}
            for m in self._MLIR_CALL_RE.finditer(code_b):
                calls_b.setdefault(m.group(2), ((m.group(1) or 'func.'), len(re.findall(r'%[\w$.]+', m.group(3)))))
            pairs = [(a, b) for b, (db, nb) in calls_b.items() for a, (da, na) in arity_a.items()
                     if a != b and na == nb and da == db]
            random.shuffle(pairs)
            for a, b in pairs[:6]:
                renamed = self._dataflow_replace(code_b, b, a)
                if renamed != code_b:
                    return code_a, self._tag_renamed_lines(code_b, renamed)
        return super().rename_across(code_a, code_b, names_a, names_b)

    # Off (measured r08f/r08g): both gate versions dropped valid symbol
    # renames (25 -> 6 -> 19 of ~60 on s1, 18 -> 9 on s2); the no-edge
    # children cost a parse each but the gate costs edges.
    _GATE_ON_VISIBLE = False
    _UNGATED_SHARE = 0.1

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """A symbol rename needs a call site on one side and a function
        definition on the other (238 of 300 dev pairs had no accepted
        use and made no edge); 10% ungated."""
        if not self._GATE_ON_VISIBLE:
            return super().is_viable_pair(parent_a, parent_b)
        a, b = parent_a.content or "", parent_b.content or ""
        # Any symbol definition on one side (func, global, module) and
        # any symbol *reference* outside a definition line on the other
        # (`call @f`, `llvm.mlir.addressof @g`, `func.constant @f`): the
        # first version required a call and a func and dropped 19 of 25
        # valid renames (r08f).
        if ((self._mlir_symbol_uses(b) and self._mlir_symbol_defs(a))
                or (self._mlir_symbol_uses(a) and self._mlir_symbol_defs(b))):
            return True
        return random.random() < self._UNGATED_SHARE

    def _mlir_symbol_defs(self, code: str) -> bool:
        for line in code.split('\n'):
            m = self._MLIR_SYMBOL_RE.search(line)
            if m and self._MLIR_SYMBOL_DEF_PREFIX_RE.search(line[:m.start()]):
                return True
        return False

    def _mlir_symbol_uses(self, code: str) -> bool:
        for line in code.split('\n'):
            if line.lstrip().startswith('//'):
                continue
            for m in self._MLIR_SYMBOL_RE.finditer(line):
                if not self._MLIR_SYMBOL_DEF_PREFIX_RE.search(line[:m.start()]):
                    return True
        return False

    def _dataflow_names(self, code: str):
        """Symbols first, SSA values only as a fallback.

        `@foo` names live in the module-level symbol table, which both
        seeds share once fused, so renaming one of B's symbol references
        to one of A's is a link the verifier accepts. `%0` names are SSA
        values scoped to their defining region: renaming across seeds
        gives a use with no dominating definition, which the verifier
        rejects. Both are offered — the second is the deliberate
        leave-it-to-chance case — but the linkable one is preferred.
        """
        symbols = list(dict.fromkeys(self._MLIR_SYMBOL_RE.findall(code)))
        return symbols or list(dict.fromkeys(self._MLIR_SSA_RE.findall(code)))

    # The op that *defines* the symbol on this line: renaming that
    # occurrence to a name A already defines is "redefinition of symbol"
    # every time (65% of dataflow failures measured on mlir/test), and a
    # definition is not a use, which is what the technique wires. Uses
    # (`call @f`, `symbol_ref`) are still renamed.
    # Any word tokens may sit between the op and the symbol: visibility,
    # linkage, a calling convention (`llvm.func spir_funccc @k(...)` --
    # renaming that bodiless declaration was "redefinition of symbol", 7
    # of 40 real-rename failures).
    _MLIR_SYMBOL_DEF_PREFIX_RE = re.compile(
        r'(?:^|\s)(?:[\w.]*func|[\w.]*global|[\w.]*module|ml_program\.[\w.]+)\s+'
        r'(?:\w+\s+)*$')

    def _dataflow_replace(self, code: str, old: str, new: str) -> str:
        # `%` and `@` are unambiguous prefixes, so no word-boundary guard
        # is needed — but the trailing boundary still matters, or renaming
        # %1 would also rewrite %10.
        pat = re.compile(re.escape(old) + r'(?![\w$.#-])')
        out, last = [], 0
        for m in pat.finditer(code):
            line_start = code.rfind('\n', 0, m.start()) + 1
            if old.startswith('@') and self._MLIR_SYMBOL_DEF_PREFIX_RE.search(code[line_start:m.start()]):
                continue
            out.append(code[last:m.start()]); out.append(new); last = m.end()
        out.append(code[last:])
        return "".join(out)

    def __init__(self, project_root="projects/mlir",
                 lightweight: bool = False):
        self.project_root = project_root
        # constants to share a scalar type (falling back to any two
        # constants — a deliberate, likely ill-typed pairing — when no
        # same-type group of >=2 exists), 10% of the time skip the
        # same-type search outright. Off by default — behavior is
        # unchanged from before this flag existed (always require same
        # scalar type, or emit no bridge at all).
        # Dataflow fusion here is already on-the-fly (mlir_extract_constants
        # scans the seed directly, no cached metadata), so this is a no-op
        # for fuse() — it only exists so MLIRStateFusionStrategy (which
        # inherits this __init__) can read self.lightweight.
        self.lightweight = lightweight

    def _bug_primitives(self):
        """
        Phase-directed bug primitives for the MLIR compiler pipeline.
        Each primitive is a self-contained func.func targeting a distinct
        error-prone area: integer overflow, type narrowing, structured control
        flow nesting, memref aliasing, vector lowering, float edge cases,
        index boundary arithmetic, and multi-result call lowering.
        All symbols are prefixed _ffl_ to avoid collisions with seed code.
        Primitives are appended inside the wrapping module block.
        """

        # P1: Integer narrowing and extension chains — stresses arith lowering
        # and the folding patterns that truncate-then-extend constant values.
        p1 = '''
  // P1: Integer overflow, narrowing, and sign-extension chain
  func.func @_ffl_p1_overflow() -> i32 {
    %c_max = arith.constant 2147483647 : i32
    %c_one = arith.constant 1 : i32
    // addi wraps on two's-complement overflow — canonical undefined behaviour bait
    %wrapped = arith.addi %c_max, %c_one : i32
    // Widen to i64 then trunci back — stresses constant folding of trunci(extsi(x))
    %wide  = arith.extsi %wrapped : i32 to i64
    %c_big = arith.constant 65537 : i64
    %wide2 = arith.addi %wide, %c_big : i64
    %narrow = arith.trunci %wide2 : i64 to i16
    %ext   = arith.extsi %narrow : i16 to i32
    return %ext : i32
  }'''

        # P2: SCF for/if nesting — stresses lowering of iter_args through
        # nested structured regions (common source of dominance bugs).
        # Note: scf.for bounds/step must be `index`; carried values can be i64.
        p2 = '''
  // P2: scf.for with iter_args nested inside scf.if — dominance stress
  func.func @_ffl_p2_scf_nested() -> i64 {
    %c0   = arith.constant 0 : index
    %c1   = arith.constant 1 : index
    %c16  = arith.constant 16 : index
    %acc0 = arith.constant 0 : i64
    %one  = arith.constant 1 : i64
    %two  = arith.constant 2 : i64
    %result = scf.for %iv = %c0 to %c16 step %c1
              iter_args(%acc = %acc0) -> (i64) {
      // Cast induction var to i64 for arithmetic
      %iv64 = arith.index_cast %iv : index to i64
      %odd  = arith.remui %iv64, %two : i64
      %cond = arith.cmpi eq, %odd, %acc0 : i64
      %next = scf.if %cond -> (i64) {
        %v = arith.muli %acc, %one : i64
        scf.yield %v : i64
      } else {
        %v = arith.addi %acc, %iv64 : i64
        scf.yield %v : i64
      }
      scf.yield %next : i64
    }
    return %result : i64
  }'''

        # P3: Memref dynamic alloc + store/load + dealloc — stresses the
        # bufferization pipeline and alias analysis when shape is unknown.
        p3 = '''
  // P3: Dynamic memref alloc/store/load — bufferization & alias stress
  func.func @_ffl_p3_memref() -> i32 {
    %c0  = arith.constant 0 : index
    %c1  = arith.constant 1 : index
    %c3  = arith.constant 3 : index
    %c4  = arith.constant 4 : index
    %mem = memref.alloc(%c4) : memref<?xi32>
    // Sequential stores: alias analysis must not reorder these
    %v0 = arith.constant 0 : i32
    %v1 = arith.constant 2147483647 : i32
    %v2 = arith.constant -2147483648 : i32
    %v3 = arith.constant -1 : i32
    memref.store %v0, %mem[%c0] : memref<?xi32>
    memref.store %v1, %mem[%c1] : memref<?xi32>
    memref.store %v2, %mem[%c3] : memref<?xi32>
    memref.store %v3, %mem[%c0] : memref<?xi32>   // overwrites index 0
    %loaded = memref.load %mem[%c0] : memref<?xi32>
    memref.dealloc %mem : memref<?xi32>
    return %loaded : i32
  }'''

        # P4: Vector broadcast + reduction — stresses VectorToLLVM lowering,
        # particularly around poison-value propagation and reduction identity.
        # Note: vector.splat was removed in LLVM 23; use vector.broadcast instead.
        p4 = '''
  // P4: Vector broadcast, arithmetic, reduction — VectorToLLVM stress
  func.func @_ffl_p4_vector() -> i32 {
    %c5    = arith.constant 5 : i32
    %cneg  = arith.constant -1 : i32
    %splat = vector.broadcast %c5   : i32 to vector<8xi32>
    %neg   = vector.broadcast %cneg : i32 to vector<8xi32>
    // Element-wise multiply — stresses vector element type lowering
    %prod = arith.muli %splat, %neg : vector<8xi32>
    // Horizontal add reduction with explicit neutral element
    %c0   = arith.constant 0 : i32
    %sum  = vector.reduction <add>, %prod, %c0 : vector<8xi32> into i32
    return %sum : i32
  }'''

        # P5: Float conversion roundtrip + NaN/Inf edge cases — stresses
        # arith constant folding for non-finite IEEE 754 values.
        p5 = '''
  // P5: Float conversion & NaN/Inf constant folding
  func.func @_ffl_p5_float() -> f64 {
    %imin = arith.constant -2147483648 : i32    // INT_MIN
    %f32  = arith.sitofp %imin : i32 to f32
    %f64  = arith.extf %f32 : f32 to f64
    // 0.0 / 0.0 produces NaN — constant folder must not crash
    %zero = arith.constant 0.0 : f64
    %nan  = arith.divf %zero, %zero : f64
    // minimumf with NaN: result must be NaN per IEEE 754-2019
    %r    = arith.minimumf %f64, %nan : f64
    // extf then truncf roundtrip: must be idempotent for finite values
    %back = arith.truncf %r : f64 to f32
    %out  = arith.extf %back : f32 to f64
    return %out : f64
  }'''

        # P6: Index/i64 interop at integer boundary — stresses index_cast
        # when the value saturates the platform word size.
        p6 = '''
  // P6: Index boundary arithmetic — index_cast at i64 max
  func.func @_ffl_p6_index_boundary() -> index {
    %large = arith.constant 9223372036854775807 : i64   // i64 MAX
    %idx   = arith.index_cast %large : i64 to index
    %c1    = arith.constant 1 : index
    // Adding 1 to max index — undefined on 32-bit targets, wraps on 64-bit
    %r     = arith.addi %idx, %c1 : index
    // Cast back and verify round-trip via i32 (lossy, stresses trunci)
    %i64   = arith.index_cast %r : index to i64
    %i32   = arith.trunci %i64 : i64 to i32
    %back  = arith.index_cast %i32 : i32 to index
    return %back : index
  }'''

        # P7: scf.while — stresses the do-while lowering to CFG and the
        # "before"/"after" region dominance requirements.
        p7 = '''
  // P7: scf.while loop — structured do-while lowering stress
  func.func @_ffl_p7_while() -> i32 {
    %c0  = arith.constant 0 : i32
    %c1  = arith.constant 1 : i32
    %c10 = arith.constant 10 : i32
    %res = scf.while (%arg = %c0) : (i32) -> i32 {
      // before region: compute condition
      %cond = arith.cmpi slt, %arg, %c10 : i32
      scf.condition(%cond) %arg : i32
    } do {
    ^bb0(%arg : i32):
      // after region: advance loop variable
      %next = arith.addi %arg, %c1 : i32
      scf.yield %next : i32
    }
    return %res : i32
  }'''

        # P8: Bitwise boundary operations — stresses arith lowering for
        # shifts with large shift amounts (shift >= bitwidth is UB in LLVM IR).
        p8 = '''
  // P8: Bitwise operations at integer boundaries — shift UB stress
  func.func @_ffl_p8_bitwise() -> i64 {
    %allones = arith.constant -1 : i64            // 0xFFFFFFFFFFFFFFFF
    %min64   = arith.constant -9223372036854775808 : i64
    %c63     = arith.constant 63 : i64
    // Arithmetic right-shift of MIN by 63 — all bits become sign bit
    %shr  = arith.shrsi %min64, %c63 : i64
    // Left-shift all-ones by 0 — identity, should fold
    %c0   = arith.constant 0 : i64
    %shl  = arith.shli %allones, %c0 : i64
    %xor  = arith.xori %shr, %shl : i64
    %and  = arith.andi %xor, %min64 : i64
    %or   = arith.ori  %and, %allones : i64
    return %or : i64
  }'''

        # P9: Multi-result func.call — stresses multi-value SSA lowering and
        # the ABI expansion of functions returning more than one scalar.
        p9 = '''
  // P9: Multi-result function & call — multi-value SSA lowering
  func.func @_ffl_p9_divmod(%a : i32, %b : i32) -> (i32, i32) {
    %q = arith.divsi %a, %b : i32
    %r = arith.remsi %a, %b : i32
    return %q, %r : i32, i32
  }

  func.func @_ffl_p9_call() -> i32 {
    %num = arith.constant 1000000007 : i32
    %den = arith.constant 998244353 : i32
    %q, %r = func.call @_ffl_p9_divmod(%num, %den) : (i32, i32) -> (i32, i32)
    %res = arith.addi %q, %r : i32
    return %res : i32
  }'''

        all_phases = [p1, p2, p3, p4, p5, p6, p7, p8, p9]
        selected = random.choice(all_phases)
        return selected


    _MLIR_SCALAR_TY_RE = re.compile(r'i\d+|index|f(?:16|32|64|80|128)')

    def _parse_signatures(self, body: str):
        """Defined functions in `body` as {name, args, ret}, where args is the
        list of declared argument types and ret the single result type (None
        when the function returns nothing or multiple values — a multi-result
        call needs result names this bridge doesn't try to synthesize)."""
        sigs = []
        for m in MLIR_FUNC_SIG_RE.finditer(body):
            arg_types = []
            for arg in mlir_split_top_level(m.group('args') or ''):
                # `%name: type` in a definition; a bare `type` shouldn't
                # appear here but is tolerated.
                arg_types.append(arg.split(':', 1)[1].strip() if ':' in arg else arg.strip())
            ret = (m.group('ret') or '').strip()
            # Trailing `attributes {...}` isn't part of the result type.
            ret = re.split(r'\battributes\b', ret)[0].strip()
            if ret.startswith('(') or ',' in ret:
                ret = None  # zero or multiple results
            sigs.append({"name": m.group('name'), "args": arg_types, "ret": ret or None})
        return sigs

    def _default_value(self, ty: str, name: str):
        """An op materializing a value of type `ty`, or None when this bridge
        can't safely build one (tensors and dynamic memrefs need shaped
        literals or allocation sizes that aren't recoverable from the type
        alone)."""
        if re.fullmatch(r'i\d+|index', ty):
            return f"{name} = arith.constant 0 : {ty}"
        if re.fullmatch(r'f(?:16|32|64|80|128)', ty):
            return f"{name} = arith.constant 0.0 : {ty}"
        if ty.startswith('memref<') and '?' not in ty:
            return f"{name} = memref.alloc() : {ty}"
        # Statically-shaped tensors/vectors take a splat constant; the literal
        # has to match the element type (`dense<0>` vs `dense<0.0>`), and a
        # dynamic dimension has no size to splat over.
        m = re.fullmatch(r'(?:tensor|vector)<([0-9x]*)([a-z]\w*)>', ty)
        if m and '?' not in ty:
            elem = m.group(2)
            if re.fullmatch(r'i\d+|index', elem):
                return f"{name} = arith.constant dense<0> : {ty}"
            if re.fullmatch(r'f(?:16|32|64|80|128)', elem):
                return f"{name} = arith.constant dense<0.0> : {ty}"
        return None



    # Patterns that indicate obviously non-MLIR content (LLM pseudo-code or old std dialect).
    _NON_MLIR_PATTERNS = [
        re.compile(r':\s*string\b'),                  # `string` is not an MLIR type
        re.compile(r'(?<!["\w])==(?![>="\w])'),       # bare == operator (Python/Java)
        re.compile(r'"std\.'),                        # ancient std dialect string ops
        re.compile(r'\bstd\.(?:constant|addi|load|store|call|return)\b'),  # old std dialect ops
        re.compile(r'\bimport\s+\w'),                 # Python/Java import statement
        re.compile(r'\bdef\s+\w+\s*\('),              # Python def
        re.compile(r'\bclass\s+\w+'),                 # OOP class keyword
        # Old std dialect ops used without dialect prefix (very common in LLM seeds)
        re.compile(r'=\s*constant\s+[\d"(+-]'),       # bare `constant` (no arith. prefix)
        re.compile(r'=\s*(?:addi|subi|muli|divi|addf|subf|mulf|divf)\s+%'),  # bare arith ops
        re.compile(r'=\s*(?:cmpi|cmpf)\s+\w'),       # bare comparison ops
        re.compile(r'=\s*(?:alloc|store|load)\s*[(%]'),  # bare memref ops
        re.compile(r'%\w+\s*=\s*type\s*\{'),          # LLVM IR type definition
        # bare alloca (LLVM IR); `memref.alloca()`/`llvm.alloca` are MLIR
        re.compile(r'(?<![\w.])alloca\b(?!\s*\()(?!\s+[^,]*memref)'),
        # Invalid arith ops (LLM hallucinations)
        re.compile(r'\barith\.divi\b'),               # divi doesn't exist (use divsi/divui)
        re.compile(r'\barith\.modi\b'),               # modi doesn't exist (use remsi/remui)
        re.compile(r'\bfunc\.constant\b'),            # func.constant doesn't exist
        # Bare control flow (LLM pseudo-code)
        re.compile(r'(?<!\w)for\s+%\w+\s+in\b'),     # Python-style `for %x in`
        re.compile(r'(?<!\w)if\s+%\w+\s*:'),         # Python-style `if %x:`
        # String literals used as SSA values: `%x = "some string" : !type`
        # Valid MLIR uses `"op.name"(args)` — without `(` it's a string value, not an op.
        re.compile(r'=\s*"[^"]*"\s*:\s*!'),          # bare string literal as SSA value
        # Invalid MLIR types that never exist in any registered dialect
        re.compile(r':\s*!(?:string|void|llvm\.str(?:ing)?|object)\b'),
    ]
    # Evidence that a body really is MLIR, used to reject LLM-generated
    # pseudo-code. The list must name every dialect a *project* using this
    # strategy can produce, not just upstream MLIR's: the Triton adapter
    # feeds in IR whose operations are all `tt.`/`ttg.`/`ttng.`, and with
    # only the upstream dialects listed every Triton module was judged
    # implausible and dropped whole — the fused output became an empty
    # shell carrying `// (seed A not plausible MLIR — omitted)`, which
    # then failed to parse because triton-opt does not register `func`.
    # Any `dialect.op` at the start of a statement (with or without
    # results) is MLIR structure: llvm.func, spirv.module, omp.private,
    # gpu.module, smt.solver, tosa.*, ... — not only the handful of
    # dialects that the first version of this list named, which rejected
    # 10-16% of the real test suite as "LLM pseudo-code".
    _HAS_MLIR_STRUCTURE = re.compile(
        r'(?m)^\s*(?:%[\w$.#-]+(?::\d+)?\s*(?:,\s*%[\w$.#-]+(?::\d+)?\s*)*=\s*)?"?[a-z_]\w*\.[a-z_][\w.]*\b'
        r'|func\.func\b|arith\.\w|scf\.\w|memref\.\w|module\s*\{|cf\.\w|linalg\.\w'
        # Triton and its GPU dialects (triton-opt --show-dialects).
        r'|tt\.\w|ttg\.\w|ttng\.\w|tti\.\w|nvws\.\w|gluon\.\w|proton\w*\.\w'
        r'|amdg\.\w|nvg\.\w'
    )

    _MLIR_COMMENT_RE = re.compile(r'/\*.*?\*/|//[^\n]*', re.S)
    _PLAUSIBLE_CACHE: dict = {}

    def _is_plausible_mlir(self, body: str) -> bool:
        """Return False if body looks like LLM-generated pseudo-code rather than MLIR.

        One sub for both comment forms instead of two, and the verdict
        cached per body: a seed's plausibility is
        asked for on every fusion it takes part in (twice per pair in
        fuse(), twice more in the state and declaration paths), and the
        answer never changes. This was 1.1 s of a 200-iteration mlir
        fusion profile."""
        cls = type(self)
        hit = cls._PLAUSIBLE_CACHE.get(body)
        if hit is not None:
            return hit
        # Comments are not evidence either way (`//===--- banner ---===//`
        # matched the bare-`==` pattern); one sub for both comment forms.
        # The 21 rejection patterns stay separate: a single alternation of
        # them measured twice as slow per miss (every position tries every
        # branch), whereas each pattern alone has a literal prefix the
        # engine can skip on.
        stripped = cls._MLIR_COMMENT_RE.sub('', body)
        ok = True
        for pat in cls._NON_MLIR_PATTERNS:
            if pat.search(stripped):
                ok = False
                break
        if ok and not cls._HAS_MLIR_STRUCTURE.search(stripped):
            ok = False
        if len(cls._PLAUSIBLE_CACHE) > 20000:
            cls._PLAUSIBLE_CACHE.clear()
        cls._PLAUSIBLE_CACHE[body] = ok
        return ok

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        a_src = parent_a.content
        b_src = parent_b.content
        a_id = parent_a.id
        b_id = parent_b.id

        # 1) Strip FileCheck / lit directives FIRST.
        #    Most MLIR test seeds start with '// RUN:' / '// CHECK:' lines.
        #    Leaving them in breaks mlir_strip_outer_module (it bails when
        #    'module' is not at position 0), which causes A/B to keep their
        #    own 'module {}' wrappers.
        a_src = mlir_isolate_sections(mlir_strip_directives(a_src))
        b_src = mlir_isolate_sections(mlir_strip_directives(b_src))

        # 1b) Upgrade bare `func @name` (LLVM <23) to `func.func @name`.
        a_src = _MLIR_BARE_FUNC_RE.sub('func.func @', a_src)
        b_src = _MLIR_BARE_FUNC_RE.sub('func.func @', b_src)

        # 2) Rename symbols and file-level aliases to avoid collisions. Both
        #    seeds share one module now, so `#map0` colliding is as fatal as
        #    `@main` colliding.
        a_ren = mlir_rename_aliases(mlir_rename_symbols(a_src, f"A_{a_id}_"), f"A_{a_id}_")
        b_ren = mlir_rename_aliases(mlir_rename_symbols(b_src, f"B_{b_id}_"), f"B_{b_id}_")

        # 2b) Lift alias definitions out before anything else touches the
        #     source: they are only legal at file scope, and
        #     mlir_strip_outer_module walks past them on its way to the
        #     module wrapper, which would drop them while the body still
        #     refers to them.
        _resource_blocks, a_ren = mlir_split_resource_blocks(a_ren)
        _rb, b_ren = mlir_split_resource_blocks(b_ren)
        _resource_blocks += _rb
        a_alias_defs, a_ren = mlir_split_alias_defs(a_ren)
        b_alias_defs, b_ren = mlir_split_alias_defs(b_ren)

        # 3) Strip outer module wrappers (now reliably works after directive strip)
        a_body = mlir_strip_outer_module(a_ren).strip()
        b_body = mlir_strip_outer_module(b_ren).strip()

        # 3b) Remove internal // ----- separators from bodies: these would be
        #     treated by --split-input-file as section boundaries, splitting the
        #     body mid-way and exposing fragments that are never valid on their own.
        a_body = re.sub(r'^\s*//\s*-{3,}.*$', '', a_body, flags=re.MULTILINE).strip()
        b_body = re.sub(r'^\s*//\s*-{3,}.*$', '', b_body, flags=re.MULTILINE).strip()

        # 3c) Replace bodies that are clearly not valid MLIR (LLM pseudo-code)
        #     with an empty comment so that section parses cleanly.
        if not self._is_plausible_mlir(a_body):
            a_body = "// (seed A not plausible MLIR — omitted)"
        if not self._is_plausible_mlir(b_body):
            b_body = "// (seed B not plausible MLIR — omitted)"

        # 4) Connect the two seeds by renaming a name in B to one from A.
        #
        # A caveat specific to MLIR: `%` values are SSA names scoped to the
        # region that defines them, so renaming one of B's `%` values to
        # one of A's produces IR that references a value not dominating
        # the use — the verifier rejects it. Only `@` symbols (functions,
        # globals) live in the module-level symbol table both seeds share
        # after fusion, so those are the renames that can actually link the
        # two programs. Symbols are therefore preferred when both seeds
        # have them, with `%` values as the fallback; the fallback is
        # expected to be rejected, which is the point of leaving validity
        # to chance.
        before_b = b_body
        _, b_body = self.rename_across(a_body, b_body)
        # No symbol of B had a use the rename accepts: the child is the
        # plain combination, reported as such (`dataflow_none`) so the
        # measurement does not count it as a fused program.
        bridge_kind = "rename" if b_body != before_b else "none"

        # 5) Bug primitives
        bug_prims = self._bug_primitives()

        def _indent(text):
            return "\n".join("  " + ln if ln.strip() else "" for ln in text.splitlines())

        def _hoist_aliases(body: str):
            """
            Split file-level attribute/type alias lines from module-level content.
            Alias lines start with '#' or '!' at the beginning (after stripping).
            Returns (aliases_block, remaining_body).
            """
            alias_lines, body_lines = [], []
            in_aliases = True
            for line in body.splitlines():
                stripped = line.strip()
                if in_aliases and (stripped.startswith('#') or stripped.startswith('!')):
                    alias_lines.append(line)
                else:
                    in_aliases = False
                    body_lines.append(line)
            return "\n".join(alias_lines), "\n".join(body_lines).strip()

        def _unwrap(body: str) -> str:
            """Body content ready to sit inside the shared module: aliases
            split off (they must stay at file scope) and any surviving
            `module { }` wrapper's contents lifted out, since nesting a
            module here would put the seed's symbols in a separate symbol
            table where the bridge couldn't call them."""
            aliases, inner = _hoist_aliases(body)
            stripped = inner.lstrip()
            if stripped.startswith("module"):
                inner = mlir_strip_outer_module(inner).strip()
            return aliases, inner

        a_aliases, a_inner = _unwrap(a_body)
        b_aliases, b_inner = _unwrap(b_body)
        a_aliases = "\n".join(x for x in (a_alias_defs, a_aliases) if x.strip())
        b_aliases = "\n".join(x for x in (b_alias_defs, b_aliases) if x.strip())

        # One shared module: both seeds' symbols live in the same symbol
        # table, which is what lets the bridge call across them. This
        # deliberately replaces the older three-`// -----`-section layout
        # (A alone, B alone, bridge alone), which scored a high validity
        # rate precisely because --split-input-file verified each seed in
        # isolation — the two halves never interacted, so nothing about the
        # pair was ever tested.
        fused_parts = [f"// FUSED MLIR (FFL)  A: {a_id}  B: {b_id}  bridge: {bridge_kind}"]
        for aliases in (a_aliases, b_aliases):
            if aliases.strip():
                fused_parts.append(aliases)
        mod_attrs = mlir_merge_module_attrs(mlir_outer_module_attrs(parent_a.content or ""),
                                            mlir_outer_module_attrs(parent_b.content or ""))
        fused_parts += ["", f"module {mod_attrs} {{" if mod_attrs else "module {",
                        "  // ===== Seed A =====", _indent(a_inner), "",
                        "  // ===== Seed B =====", _indent(b_inner), ""]
        fused_parts.append(bug_prims)
        fused_parts.append("}")
        # File-metadata (`{-# dialect_resources ... #-}`) goes after the module.
        fused_parts += list(dict.fromkeys(_resource_blocks))

        final_code = "\n".join(fused_parts) + "\n"

        return Seed(
            content=final_code,
            metadata={
                "parents": [parent_a.id, parent_b.id],
                "type": "mlir",
                "mode": f"dataflow_{bridge_kind}",
                "description": f"Fused {parent_a.id} + {parent_b.id}"
            }
        )


class MLIRStateFusionStrategy(MLIRFusionStrategy):
    """
    State fusion for MLIR (core/state_analysis.py). Unlike
    MLIRFusionStrategy's default mode — which emits seed A and seed B as
    two independent `--split-input-file` sections plus a separate bridge
    module, so each half stands alone — this strategy actually grafts
    donor ops into the host's op stream at a profiled most-complex-state
    point (right after a `memref.dealloc`, a cast op, or a `cf.assert`),
    inside one shared `module { }`, so the verifier has to resolve the
    donor's ops (SSA operands, types) in the host's context rather than
    in isolation. "most complex state" is an approximation for a
    declarative IR (see core/state_analysis.py's mlir entry) — this is
    the closest analogue to the paper's runtime-state grafting available
    without an execution model.
    """
    _GATE_ON_VISIBLE = False


    # MLIR blocks require exactly one terminator op, and it must be the
    # last op in the block — unlike brace balance, this isn't something
    # truncate_to_balanced's generic paren/brace counting can know about,
    # so a donor continuation must also be cut before its own terminator
    # to avoid producing a block with a terminator followed by more ops
    # (or two terminators) once grafted into the host's block.
    _MLIR_TERMINATOR_RE = re.compile(
        r'^\s*(?:return\b|[\w.]+\.(?:return|yield|br|cond_br|switch|terminator|condition|unreachable)\b)')

    # A `^bb1(...):` label starts a new block, which is only legal after the
    # previous block's terminator — and terminators are exactly what the cut
    # below removes. So a continuation must stop before any label too, or it
    # grafts a block header onto a host block that just falls into it.
    _MLIR_BLOCK_LABEL_RE = re.compile(r'^\s*\^[A-Za-z0-9_$.]+')

    # A continuation is grafted into a host *function body*; a module-level
    # op such as another `func.func` cannot live there ("expected
    # operation name in quotes" at the stray `}` — 22% of state failures),
    # so the continuation also stops before any function header.
    _MLIR_MODULE_LEVEL_RE = re.compile(r'^\s*(?:[\w.]*func\.func|func|llvm\.func|gpu\.module|memref\.global|llvm\.mlir\.global|module)\b')

    @classmethod
    def _truncate_before_terminator(cls, lines: List[str], start_idx: int, end_idx: int) -> int:
        for i in range(start_idx, end_idx):
            if (cls._MLIR_TERMINATOR_RE.match(lines[i])
                    or cls._MLIR_BLOCK_LABEL_RE.match(lines[i])
                    or cls._MLIR_MODULE_LEVEL_RE.match(lines[i])):
                return i
        return end_idx

    @staticmethod
    def _leading_indent(line: str) -> str:
        return re.match(r"[ \t]*", line).group(0)

    def _continuation_bounds(self, donor_body: str, donor_lines: List[str], line_idx: int):
        """(start, end) line bounds of the donor continuation that splicing
        at `line_idx` would yield, or None if that point leaves nothing
        graftable — the continuation is empty once cut to balanced braces
        and before the donor's own terminator, or holds only blanks and
        comments."""
        from .state_analysis import truncate_to_balanced

        start = line_idx + 1
        # A statement broken over lines (`: tensor<...> into tensor<...>`
        # on its own line) must not be cut mid-way: move the start past
        # continuation lines to the next line that begins a statement.
        while start < len(donor_lines) and re.match(
                r'\s*(?::|->|\)|\]|\}|to\b|into\b|iter_args\b|outs\b|ins\b|blocks\b|threads\b'
                r'|dynamic_shared_memory_size\b|attributes\b|[A-Za-z_]\w*\s*=\s*[\[#"{@%]'
                r'|"[^"]*"\s*[,\]]'
                # an operand list on its own line (`%a, %b, %c` under a
                # `vector.contract`): an SSA value that starts a line
                # without `=` is never a statement
                r'|%[A-Za-z0-9_$.]+\s*(?:,|$|:\s*[^\s=]))', donor_lines[start]):
            start += 1
        if start >= len(donor_lines):
            return None
        end = truncate_to_balanced(donor_body, start, "mlir")
        end = self._truncate_before_terminator(donor_lines, start, end)
        if end <= start:
            return None
        if not any(ln.strip() and not ln.strip().startswith("//")
                   for ln in donor_lines[start:end]):
            return None
        return start, end

    def _pick_donor_point(self, donor_body: str, donor_lines: List[str], cached):
        """Pick a donor splice point that actually leaves ops to graft.

        MLIR is SSA, so a value's scope only ever grows inside a region:
        core/state_analysis.py's live-variable count is monotonic here, so
        the highest-weighted points sit at the *end* of a block. Cutting
        the continuation before the donor's terminator then leaves nothing
        at all — taking the top-weighted point blindly makes state fusion
        emit the host verbatim. So walk the candidates in weighted random
        order (weighted_order: a point's chance of coming first is
        proportional to its live-variable count, exactly as
        pick_state_point samples) and take the first with a non-empty
        continuation; if none has one, fall back to scanning the donor's
        own lines latest-first, which keeps the "most state accumulated"
        spirit while guaranteeing something is grafted.

        Returns (StatePoint, start, end) or None when the donor has no
        graftable region at all (e.g. a body that is just a terminator).
        """
        from .state_analysis import StatePoint, find_state_points, weighted_order

        if self.lightweight:
            candidates = [StatePoint(i, "random", "", self._leading_indent(donor_lines[i]))
                          for i in range(len(donor_lines))]
        elif cached is not None:
            candidates = [StatePoint.from_dict(d) for d in cached]
        else:
            candidates = find_state_points(donor_body, "mlir", self.project_root)

        # Zero-weight candidates (the lightweight path, and donors whose
        # live-variable analysis found nothing) fall back inside
        # weighted_order to distance-to-centre weighting, which suits MLIR:
        # a point at the very end of a block has no continuation left to
        # graft, and one at the very start has no accumulated state.
        for point in weighted_order(list(candidates)):
            bounds = self._continuation_bounds(donor_body, donor_lines, point.line_idx)
            if bounds:
                return point, bounds[0], bounds[1]

        for idx in range(len(donor_lines) - 2, -1, -1):
            bounds = self._continuation_bounds(donor_body, donor_lines, idx)
            if bounds:
                point = StatePoint(idx, "scan", "", self._leading_indent(donor_lines[idx]))
                return point, bounds[0], bounds[1]

        return None

    # SSA value references. MLIR local names (%0, %c0, %arg0) are per-region,
    # so the same handful of names appears in nearly every test file — a
    # grafted continuation reusing one the host already defines is a
    # redefinition the parser rejects outright, before any pass runs.
    _MLIR_SSA_RE = re.compile(r'%[A-Za-z0-9_$.]+')
    _MLIR_SSA_DEF_RE = re.compile(r'^\s*(%[A-Za-z0-9_$.]+)\s*(?:,\s*%[A-Za-z0-9_$.]+\s*)*=')
    _MLIR_FUNC_LINE_RE = re.compile(r'\bfunc\.func\s+@')

    def _host_values_in_scope(self, host_lines: List[str], insert_at: int) -> List[str]:
        """SSA values the host has live at the graft point: block arguments
        of the enclosing func plus every value defined above it, from the
        last `func.func` line onward (values from an earlier function are
        in a different region, hence out of scope)."""
        func_start = 0
        for i in range(min(insert_at, len(host_lines)) - 1, -1, -1):
            if self._MLIR_FUNC_LINE_RE.search(host_lines[i]):
                func_start = i
                break

        values = []
        depth = 0
        # Values defined by a region-opening op (`%r = scf.for ... {`) are not
        # available *inside* that region — only once it closes. Hold them
        # until then, so a graft inside the loop body can't reference the
        # loop's own result (a dominance error that isn't the seeds' fault).
        pending = []
        for i in range(func_start, min(insert_at, len(host_lines))):
            line = host_lines[i].split('//')[0]
            if i == func_start:
                # Signature line: block args are `%name: type`
                values += re.findall(r'(%[A-Za-z0-9_$.]+)\s*:', line)
            m = self._MLIR_SSA_DEF_RE.match(line)
            defined_here = self._MLIR_SSA_RE.findall(line[:line.index('=')]) if m else []

            delta = line.count('{') - line.count('}')
            if defined_here and delta > 0:
                pending.append((defined_here, depth))
            elif defined_here:
                values += defined_here
            depth += delta
            while pending and depth <= pending[-1][1]:
                values += pending.pop()[0]
        # dict.fromkeys: dedupe, keep definition order
        return list(dict.fromkeys(values))

    def _clamp_host_point(self, host_point, host_lines: List[str]):
        """Move the host splice point back to the last line that ops can
        legally follow.

        The host's live-variable maximum sits at the end of its block (SSA
        values never leave scope), so pick_state_point lands on the
        terminator or the closing brace — and grafting after either
        produces ops after a terminator, a parse error that says nothing
        about the two seeds. Walk back over terminators, closing braces and
        blanks to the last real op. Returns None when the host has no such
        line."""
        from .state_analysis import StatePoint

        from .state_analysis import _MLIR_CONTINUATION_RE

        idx = min(host_point.line_idx, len(host_lines) - 1)
        while idx >= 0:
            stripped = host_lines[idx].strip()
            # A line whose successor continues the same op (`: types`, an
            # operand list, `ins(`/`outs(`, `{`) is the middle of an op:
            # grafting after it split `vector.contract`/`linalg.generic`
            # ("expected integer number of results", "expected '{' to
            # begin a region": 12 of 126 mlir state failures).
            mid_op = idx + 1 < len(host_lines) and _MLIR_CONTINUATION_RE.match(host_lines[idx + 1])
            if (stripped and not stripped.startswith('//')
                    and not self._MLIR_TERMINATOR_RE.match(host_lines[idx])
                    and not stripped.startswith('}')
                    and not stripped.startswith(')')
                    and not mid_op
                    and not _MLIR_CONTINUATION_RE.match(host_lines[idx])):
                return StatePoint(idx, host_point.category, host_point.matched_text,
                                  self._leading_indent(host_lines[idx]))
            idx -= 1
        return None

    def _host_value_types(self, host_lines: List[str], insert_at: int) -> Dict[str, str]:
        """Best-effort {value: type} for the host values a graft can bind
        to: block arguments from the enclosing signature, results from
        their definition line's trailing type (mlir_result_type)."""
        func_start = 0
        for i in range(min(insert_at, len(host_lines)) - 1, -1, -1):
            if self._MLIR_FUNC_LINE_RE.search(host_lines[i]):
                func_start = i
                break
        types: Dict[str, str] = {}
        for i in range(func_start, min(insert_at, len(host_lines))):
            line = host_lines[i].split('//')[0]
            if i == func_start:
                sig = line[line.find('('):]
                depth, end = 0, -1
                for k, ch in enumerate(sig):
                    depth += (ch == '(') - (ch == ')')
                    if depth == 0:
                        end = k
                        break
                for arg in _mlir_split_top(sig[1:end] if end > 0 else sig[1:]):
                    m = re.match(r'(%[A-Za-z0-9_$.]+)\s*:\s*(.+?)(?:\s*\{.*\})?$', arg)
                    if m:
                        types[m.group(1)] = m.group(2).strip()
                continue
            m = self._MLIR_SSA_DEF_RE.match(line)
            if m:
                names = self._MLIR_SSA_RE.findall(line[:line.index('=')])
                ty = mlir_result_type(line) if len(names) == 1 else None
                if ty:
                    types[names[0]] = ty
        return types

    # Share of rebindings that ignore the type match even when one exists:
    # an ill-typed edge is a verifier path the pair would otherwise never
    # exercise, so a few are kept on purpose.
    _MLIR_UNTYPED_REBIND_SHARE = 0.15
    _MLIR_FORCED_EDGE_SHARE = 0.5

    def _pull_donor_defs(self, continuation: List[str], donor_prefix: List[str],
                         free: List[str], limit: int = 12) -> List[str]:
        """Definition lines from the donor text above the continuation for
        the free values in `free`, in donor order, with their own operands'
        definitions pulled transitively (single-line, region-free ops
        only). What can't be found (block arguments, region results) stays
        free and is rebound to the host."""
        # Only the enclosing function's lines: the same `%0`/`%A` is defined
        # in every function of a test file, and a definition from another
        # region is not the one the continuation meant.
        scope_start = 0
        for i in range(len(donor_prefix) - 1, -1, -1):
            if re.search(r'\b[\w.]*func\b[^{]*@', donor_prefix[i]):
                scope_start = i + 1
                break
        defs: Dict[str, int] = {}
        extent: Dict[int, int] = {}
        i = scope_start
        while i < len(donor_prefix):
            code = donor_prefix[i].split('//')[0]
            m = self._MLIR_SSA_DEF_RE.match(code)
            if not m:
                i += 1
                continue
            # A statement may continue on following lines (`: type` on its
            # own line, an operand list broken after a comma).
            j = i
            depth = _mlir_bracket_delta(donor_prefix[j])
            while j + 1 < len(donor_prefix) and j - i < 6:
                nxt = donor_prefix[j + 1].strip()
                if depth > 0 or code.rstrip().endswith((',', '(', '[', '=', ':')) \
                        or nxt.startswith((':', '->', 'to ', ')', ']')):
                    j += 1
                    code = donor_prefix[j].split('//')[0]
                    depth += _mlir_bracket_delta(donor_prefix[j])
                else:
                    break
            whole = " ".join(l.split('//')[0] for l in donor_prefix[i:j + 1])
            if whole.count('{') > whole.count('}'):
                i = j + 1
                continue
            first = donor_prefix[i].split('//')[0]
            for v in self._MLIR_SSA_RE.findall(first[:first.index('=')]):
                defs[v] = i
            extent[i] = j
            i = j + 1
        want = list(free)
        picked: Set[int] = set()
        seen: Set[str] = set()
        while want and len(picked) < limit:
            v = want.pop(0)
            if v in seen:
                continue
            seen.add(v)
            i = defs.get(v)
            if i is None:
                continue
            picked.add(i)
            code = " ".join(l.split('//')[0] for l in donor_prefix[i:extent.get(i, i) + 1])
            want += [u for u in self._MLIR_SSA_RE.findall(code[code.index('=') + 1:]) if u not in seen]
        out = []
        for i in sorted(picked):
            out.extend(donor_prefix[i:extent.get(i, i) + 1])
        return out

    def _donor_arg_types(self, donor_prefix: List[str]) -> Dict[str, str]:
        """{%arg: type} from the enclosing donor function's signature."""
        for i in range(len(donor_prefix) - 1, -1, -1):
            line = donor_prefix[i]
            if re.search(r'\b[\w.]*func\b[^{]*@', line):
                sig = line[line.find('('):]
                depth, end = 0, -1
                for k, ch in enumerate(sig):
                    depth += (ch == '(') - (ch == ')')
                    if depth == 0:
                        end = k
                        break
                out = {}
                for arg in _mlir_split_top(sig[1:end] if end > 0 else sig[1:]):
                    m = re.match(r'(%[A-Za-z0-9_$.]+)\s*:\s*(.+?)(?:\s*\{.*\})?$', arg)
                    if m:
                        out[m.group(1)] = m.group(2).strip()
                return out
        return {}

    def _pull_defined(self, pulled: List[str], v: str) -> bool:
        for line in pulled:
            code = line.split('//')[0]
            if self._MLIR_SSA_DEF_RE.match(code) and v in self._MLIR_SSA_RE.findall(code[:code.index('=')]):
                return True
        return False

    def _rewire_continuation(self, continuation: List[str], host_values: List[str],
                             prefix: str, host_types: Dict[str, str] = None,
                             donor_prefix: List[str] = None) -> List[str]:
        """Rename the donor continuation's SSA values so it composes with the
        host instead of colliding with it.

        Values the continuation itself defines get a donor-unique prefix, so
        they can't redefine a host value (`%0`, `%c0` and friends collide
        constantly across MLIR tests). Operands the continuation does *not*
        define — its references back to donor values left behind above the
        splice point — are rebound to a host value live at that point. That
        rebinding is the actual fusion edge: host state flows into the
        donor's ops, and the verifier has to reconcile the two seeds' types
        rather than reject an undefined name. Types aren't checked (MLIR
        type syntax is op-specific and not regex-recoverable), so a rebound
        operand is often ill-typed — the same deliberate tolerance the clang
        dataflow bridge already takes. With no host value in scope, the
        reference just gets the prefix and stays undefined."""
        defined = set()
        for line in continuation:
            code = line.split('//')[0]
            m = self._MLIR_SSA_DEF_RE.match(code)
            if m:
                defined.update(self._MLIR_SSA_RE.findall(code[:code.index('=')]))
            # `affine.for %i = 0 to 4`, `iter_args(%acc = %init)`, `scf.forall
            # (%i) in (4)`: region arguments bound mid-line, not results.
            defined.update(re.findall(r'(%[A-Za-z0-9_$.]+)\s*=(?!=)', code))
            defined.update(re.findall(r'\.(?:forall|parallel)\s*\(([^)]*)\)', code) and
                           self._MLIR_SSA_RE.findall(
                               "".join(re.findall(r'\.(?:forall|parallel)\s*\(([^)]*)\)', code))))
            # Block headers (`^bb1(%a: i32, %b: f32):`) bind values too, with
            # no `=` for the def regex to see. Missing them would rebind a
            # block argument to a host value — redefining it inside the host
            # region rather than declaring the block's own parameter.
            if code.lstrip().startswith('^'):
                defined.update(re.findall(r'(%[A-Za-z0-9_$.]+)\s*:', code))

        host_types = host_types or {}
        by_type: Dict[str, List[str]] = {}
        for v in host_values:
            if v in host_types:
                by_type.setdefault(host_types[v], []).append(v)

        # Free values whose type no host value matches would be rebound
        # blind — the child is then rejected before any pass runs. Bring
        # the donor's own definitions of those along instead (the graft
        # carries the donor state it needs), keeping the rebinding for the
        # values the host can actually supply.
        if donor_prefix:
            wants_all: Dict[str, str] = {}
            free: List[str] = []
            for line in continuation:
                code = line.split('//')[0]
                wants_all.update(mlir_operand_types(code))
                for v in self._MLIR_SSA_RE.findall(code):
                    if v not in defined and v not in free:
                        free.append(v)
            unmatched = [v for v in free if not (by_type.get(wants_all.get(v)))]
            pulled = self._pull_donor_defs(continuation, donor_prefix, unmatched)
            indent = self._leading_indent(next((l for l in continuation if l.strip()), ""))
            if pulled:
                pulled = [indent + l.strip() for l in pulled]
                for line in pulled:
                    code = line.split('//')[0]
                    m = self._MLIR_SSA_DEF_RE.match(code)
                    if m:
                        defined.update(self._MLIR_SSA_RE.findall(code[:code.index('=')]))
                    # Mid-line bindings of a pulled op (`scf.for %i = ...`,
                    # `iter_args(%acc = ...)`, `^bb0(%a: T)`) are the
                    # donor's too: left out of `defined`, they kept their
                    # bare name and collided with the host's ("region
                    # entry argument '%c1s' is already in use", 8 of 126).
                    defined.update(re.findall(r'(%[A-Za-z0-9_$.]+)\s*=(?!=)', code))
                    if code.lstrip().startswith('^'):
                        defined.update(re.findall(r'(%[A-Za-z0-9_$.]+)\s*:', code))
            # Still free and unmatched — a donor block argument, or a value
            # from a region the pull does not cross. When its type is known
            # (the donor signature, or the use itself), materialise it as
            # `ub.poison : T` rather than rebinding to a host value of some
            # other type: the graft stays well-typed and the passes see a
            # poison operand, which is a state the seeds never produce.
            arg_types = self._donor_arg_types(donor_prefix)
            poisons = []
            # At least one operand keeps flowing from the host: that edge
            # is what state fusion is. If no free value has a typed match,
            # the first untyped-unmatched one is rebound to a host value
            # anyway (ill-typed, as before) and the rest are materialised.
            has_edge = any(by_type.get(wants_all.get(v)) for v in free)
            # No typed match at all: half the grafts keep one ill-typed edge
            # (the verifier path), half arrive self-contained on poison
            # inputs and reach the passes.
            force_edge = (not has_edge and host_values
                          and random.random() < self._MLIR_FORCED_EDGE_SHARE)
            for v in unmatched:
                if v in defined or self._pull_defined(pulled, v):
                    continue
                if force_edge and not has_edge:
                    has_edge = True
                    continue
                ty = wants_all.get(v) or arg_types.get(v)
                if ty:
                    poisons.append(f"{indent}{v} = ub.poison : {ty}")
                    defined.add(v)
            continuation = poisons + pulled + list(continuation)

        # One binding per donor value: the same free name used twice in
        # the continuation must map to the same host value, or the two
        # uses disagree ("expects different type than prior uses").
        bound: Dict[str, str] = {}

        def _sub(match, want=None):
            name = match.group(0)
            if name in defined:
                return f"%{prefix}{name[1:]}"
            if name in bound:
                return bound[name]
            if host_values:
                pool = by_type.get(want) if want else None
                if pool and random.random() >= self._MLIR_UNTYPED_REBIND_SHARE:
                    choice = random.choice(pool)
                else:
                    choice = random.choice(host_values)
                bound[name] = choice
                return choice
            return f"%{prefix}{name[1:]}"

        rewired = []
        for line in continuation:
            code, sep, comment = line.partition('//')
            wants = mlir_operand_types(code) if by_type else {}
            code = self._MLIR_SSA_RE.sub(lambda m: _sub(m, wants.get(m.group(0))), code)
            # A bare `call @f` resolves only where the enclosing op's
            # default dialect is `func`; grafted under another region it
            # is "Dialect `' not found for custom op 'call'". The
            # qualified spelling is valid everywhere.
            code = re.sub(r'^(\s*(?:%[\w$.]+(?:\s*,\s*%[\w$.]+)*\s*=\s*)?)call\s+@', r'\1func.call @', code)
            rewired.append(code + sep + comment)
        return rewired

    def _build_state_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
        from .state_analysis import (pick_state_point, graft_continuation, StatePoint,
                                     interleave_segments)

        host_src = mlir_isolate_sections(mlir_strip_directives(host.content))
        donor_src = mlir_isolate_sections(mlir_strip_directives(donor.content))
        host_src = _MLIR_BARE_FUNC_RE.sub('func.func @', host_src)
        donor_src = _MLIR_BARE_FUNC_RE.sub('func.func @', donor_src)

        # Aliases get the same per-seed prefix as symbols: `#map`/`!vecA`
        # are defined by both seeds of most pairs ("redefinition of alias").
        host_ren = mlir_rename_aliases(mlir_rename_symbols(host_src, f"H_{host.id}_"), f"H_{host.id}_")
        donor_ren = mlir_rename_aliases(mlir_rename_symbols(donor_src, f"D_{donor.id}_"), f"D_{donor.id}_")

        # `#alias = ...` / `!alias = ...` definitions are file-scope: left
        # inside the shared `module { }` they are a parse error, and the
        # ones written *before* a seed's own `module {` were dropped with
        # it. The dataflow path hoists them; this path did not. Multi-line
        # definitions are kept whole (mlir_split_alias_defs), and
        # `{-# ... #-}` file metadata is moved after the module.
        _tail_blocks, host_ren = mlir_split_resource_blocks(host_ren)
        _tb, donor_ren = mlir_split_resource_blocks(donor_ren)
        _tail_blocks += _tb
        _host_aliases, host_ren = mlir_split_alias_defs(host_ren)
        _donor_aliases, donor_ren = mlir_split_alias_defs(donor_ren)
        _alias_text = "\n".join(x for x in (_host_aliases, _donor_aliases) if x.strip())
        host_body = mlir_strip_outer_module(host_ren).strip()
        donor_body = mlir_strip_outer_module(donor_ren).strip()
        _mod_attrs = mlir_merge_module_attrs(mlir_outer_module_attrs(host.content or ""),
                                             mlir_outer_module_attrs(donor.content or ""))
        _mod_hdr = ((_alias_text + "\n") if _alias_text else "") + \
                   (f"module {_mod_attrs} {{" if _mod_attrs else "module {")
        _tail = ("\n".join(dict.fromkeys(_tail_blocks)) + "\n") if _tail_blocks else ""

        def _finish(body: str) -> str:
            return f"{_mod_hdr}\n{body}\n}}\n{_tail}"
        host_body = re.sub(r'^\s*//\s*-{3,}.*$', '', host_body, flags=re.MULTILINE).strip()
        donor_body = re.sub(r'^\s*//\s*-{3,}.*$', '', donor_body, flags=re.MULTILINE).strip()

        # The cached state points are line indices into the *original*
        # seed text, and everything above has rewritten it — directives
        # stripped, symbols renamed, the outer module removed. Reusing them
        # here would splice at an index that no longer means what it did.
        # See the same guard in FusionStrategy._build_state_fused.
        host_cache = (_current_pre_analysis(host).get("most_complex_states")
                      if host_body == host.content else None)
        donor_cache = (_current_pre_analysis(donor).get("most_complex_states")
                       if donor_body == donor.content else None)

        if not self._is_plausible_mlir(host_body) or not self._is_plausible_mlir(donor_body):
            # Not plausibly MLIR (e.g. LLM-authored pseudo-code seed) —
            # emit the host alone rather than grafting unparseable text.
            return Seed(content=_finish(host_body), metadata={
                "parents": [host.id, donor.id], "type": "mlir",
                "mode": f"state_fallback_{direction}",
                "description": f"State-fused (fallback, non-plausible donor) {host.id} <- {donor.id}",
            })

        host_point = pick_state_point(host_body, "mlir", self.project_root,
                                       cached=host_cache,
                                       lightweight=self.lightweight)
        host_lines = host_body.splitlines()
        if host_point is None:
            host_point = StatePoint(max(len(host_lines) - 1, 0), "fallback", "", "")

        host_point = self._clamp_host_point(host_point, host_lines)
        if host_point is None:
            # No line in the host that ops can legally follow (e.g. a body
            # that is only a terminator) — nothing to graft into.
            return Seed(content=_finish(host_body), metadata={
                "parents": [host.id, donor.id], "type": "mlir",
                "mode": f"state_nohostpoint_{direction}",
                "description": f"State-fused (no host splice point) {host.id} <- {donor.id}",
            })

        donor_lines = donor_body.splitlines()
        picked = self._pick_donor_point(
            donor_body, donor_lines,
            cached=donor_cache)

        if picked is None:
            # Donor has no graftable region (e.g. its block is just a
            # terminator) — emit the host alone rather than a child that
            # silently contains no fusion at all.
            return Seed(content=_finish(host_body), metadata={
                "parents": [host.id, donor.id], "type": "mlir",
                "mode": f"state_nocontinuation_{direction}",
                "description": f"State-fused (no donor continuation) {host.id} <- {donor.id}",
            })

        donor_point, start_idx, end_idx = picked
        # _continuation_bounds may have moved the start past statement-
        # continuation lines; graft_continuation re-slices from the point
        # itself, so the point has to move with it.
        if start_idx - 1 != donor_point.line_idx:
            donor_point = StatePoint(start_idx - 1, donor_point.category, donor_point.matched_text,
                                     self._leading_indent(donor_lines[start_idx]) if start_idx < len(donor_lines) else "")

        # Rewire the continuation's SSA names against the host state it is
        # about to be spliced into, then hand graft_continuation a donor
        # text whose line numbering is unchanged (it re-slices from
        # donor_point itself), so only the grafted region differs.
        insert_at = min(host_point.line_idx + 1, len(host_lines))
        host_values = self._host_values_in_scope(host_lines, insert_at)
        rewired = self._rewire_continuation(
            donor_lines[start_idx:end_idx], host_values, f"d{donor.id}_",
            host_types=self._host_value_types(host_lines, insert_at),
            donor_prefix=donor_lines[:start_idx])
        truncated_donor = "\n".join(donor_lines[:start_idx] + rewired)

        fused_body = graft_continuation(host_body, truncated_donor, host_point, donor_point,
                                         tag_comment=self._tag("state"))
        final_code = _finish(fused_body)

        return Seed(content=final_code, metadata={
            "parents": [host.id, donor.id],
            "type": "mlir",
            # MLIR keeps the graft path: see _build_state_fused's docstring.
            "mode": f"state_{host_point.category}_{direction}",
            "donor_point": f"{donor_point.category}@{donor_point.line_idx}",
            "description": f"State-fused {host.id} <- {donor.id} ({direction})",
        })

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_state_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [
            self._build_state_fused(parent_a, parent_b, "ab"),
            self._build_state_fused(parent_b, parent_a, "ba"),
        ]


class MLIRDeclarationFusionStrategy(MLIRFusionStrategy):
    """
    Declaration fusion for MLIR — the paper's "operand type constraints"
    instance. Swaps one declared type in a host `func.func` signature
    (an argument type or the result type) for a type token taken from a
    donor signature, while leaving the host's body untouched. The body
    still produces/consumes the *original* type, so the signature no
    longer matches what the body actually does — a pure declaration-level
    mismatch the verifier catches at parse/verify time, requiring no
    execution (MLIR is never executed by this fuzzer at all, only
    verified/compiled, so the whole domain leans declaration-fusion — see
    class docstring on MLIRStateFusionStrategy for the state-fusion
    counterpart, which grafts ops instead of swapping a type).
    """
    _GATE_ON_VISIBLE = False


    _MLIR_TYPE_TOKEN_RE = re.compile(
        r'\bi\d+\b|\bf(?:16|32|64|80|128)\b|\bindex\b'
        r'|\bmemref<[^>]*>|\btensor<[^>]*>|\bvector<[^>]*>'
    )
    _MLIR_FUNC_SIG_RE = re.compile(
        r'func\.func\s+@(?P<name>[A-Za-z_][\w.$-]*)\s*\((?P<args>[^)]*)\)'
        r'\s*(?:->\s*(?P<ret>[^\{]+?))?\s*\{'
    )

    def _donor_type_tokens(self, body: str):
        tokens = set()
        for m in self._MLIR_FUNC_SIG_RE.finditer(body):
            seg = (m.group('args') or '') + ' ' + (m.group('ret') or '')
            tokens.update(self._MLIR_TYPE_TOKEN_RE.findall(seg))
        return sorted(tokens)

    def _inject_type_swap(self, body: str, donor_type: str):
        matches = list(self._MLIR_FUNC_SIG_RE.finditer(body))
        if not matches:
            return body, False
        m = random.choice(matches)
        seg_start, seg_end = m.start(), m.end()
        segment = body[seg_start:seg_end]
        type_matches = list(self._MLIR_TYPE_TOKEN_RE.finditer(segment))
        if not type_matches:
            return body, False
        tm = random.choice(type_matches)
        new_segment = segment[:tm.start()] + donor_type + segment[tm.end():]
        new_body = body[:seg_start] + new_segment + body[seg_end:]
        new_body = self._tag_after(new_body, seg_start, 'declaration')
        return new_body, True

    _MLIR_SCALAR_TYPE_RE = re.compile(r'^(?:i\d+|si\d+|ui\d+|f16|bf16|f32|f64|index)$')

    def _callable_donor_funcs(self, body: str):
        """(name, [arg types], [result types]) for donor functions a host
        can call with constants: every argument an integer/float/index."""
        out = []
        for m in self._MLIR_FUNC_SIG_RE.finditer(body):
            ret = (m.group('ret') or '').strip()
            if 'attributes' in ret or '{' in ret:
                continue
            args = []
            for a in mlir_split_top_level(m.group('args') or ''):
                a = a.strip()
                if not a:
                    continue
                if ':' not in a:
                    args = None
                    break
                ty = a.split(':', 1)[1].strip()
                ty = re.sub(r'\s*\{.*\}$', '', ty)          # arg attributes
                if not self._MLIR_SCALAR_TYPE_RE.match(ty):
                    args = None
                    break
                args.append(ty)
            if args is None:
                continue
            if ret.startswith('(') and ret.endswith(')'):
                rets = [r.strip() for r in mlir_split_top_level(ret[1:-1]) if r.strip()]
            else:
                rets = [ret] if ret else []
            if any('(' in r or '{' in r for r in rets):
                continue
            out.append((m.group('name'), args, rets))
        return out

    def _inject_call(self, host_body: str, fn):
        """Constants for each argument and a `func.call` of the donor
        function at the top of a host function's entry block: a real
        cross-seed call, and the donor's body now runs in the host's
        module. The type swap it complements is 7% valid."""
        name, args, rets = fn
        hosts = [m for m in self._MLIR_FUNC_SIG_RE.finditer(host_body)
                 if 'attributes' not in (m.group('ret') or '')]
        if not hosts:
            return host_body, False
        m = random.choice(hosts)
        tag = random.randrange(1_000_000)
        lines, names = [], []
        for i, ty in enumerate(args):
            v = f"%ffl{tag}_a{i}"
            names.append(v)
            if ty == 'index' or ty[0] in 'isu':
                lines.append(f"    {v} = arith.constant 0 : {ty}")
            else:
                lines.append(f"    {v} = arith.constant 0.0 : {ty}")
        sig = f"({', '.join(args)}) -> ({', '.join(rets)})" if rets else f"({', '.join(args)}) -> ()"
        lhs = ""
        if rets:
            lhs = ", ".join(f"%ffl{tag}_r{i}" for i in range(len(rets))) + " = "
        lines.append(f"    {lhs}func.call @{name}({', '.join(names)}) : {sig}")
        at = m.end()                         # just after the `{`
        block = "\n" + "\n".join(lines)
        block = self._tag_after(block, 1, 'declaration')
        return host_body[:at] + block + host_body[at:], True

    def _direction_viable(self, host: Seed, donor: Seed) -> bool:
        def prep(seed):
            return _MLIR_BARE_FUNC_RE.sub('func.func @', mlir_strip_directives(seed.content or ""))
        h, d = prep(host), prep(donor)
        if self._donor_type_tokens(h) and self._donor_type_tokens(d):
            return True
        return bool(self._callable_donor_funcs(d)) and bool(self._MLIR_FUNC_SIG_RE.search(h))

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """Type swap needs a typed signature on both sides; a call needs a
        donor function with scalar arguments and any host function. The
        swap-only gate left 32 of 300 pairs viable."""
        return self._direction_viable(parent_a, parent_b) or self._direction_viable(parent_b, parent_a)

    def _build_declaration_fused_test(self, host: Seed, donor: Seed, direction: str) -> Seed:
        host_src = mlir_isolate_sections(mlir_strip_directives(host.content))
        donor_src = mlir_isolate_sections(mlir_strip_directives(donor.content))
        host_src = _MLIR_BARE_FUNC_RE.sub('func.func @', host_src)
        donor_src = _MLIR_BARE_FUNC_RE.sub('func.func @', donor_src)
        host_ren = mlir_rename_aliases(mlir_rename_symbols(host_src, f"H_{host.id}_"), f"H_{host.id}_")
        donor_ren = mlir_rename_aliases(mlir_rename_symbols(donor_src, f"D_{donor.id}_"), f"D_{donor.id}_")
        # Same file-scope handling as the state path: aliases hoisted
        # whole, `{-# #-}` metadata after the module, module attrs kept.
        _tail_blocks, host_ren = mlir_split_resource_blocks(host_ren)
        _tb, donor_ren = mlir_split_resource_blocks(donor_ren)
        _tail_blocks += _tb
        _host_aliases, host_ren = mlir_split_alias_defs(host_ren)
        _donor_aliases, donor_ren = mlir_split_alias_defs(donor_ren)
        _alias_text = "\n".join(x for x in (_host_aliases, _donor_aliases) if x.strip())
        _mod_attrs = mlir_merge_module_attrs(mlir_outer_module_attrs(host.content or ""),
                                             mlir_outer_module_attrs(donor.content or ""))
        _mod_hdr = ((_alias_text + "\n") if _alias_text else "") + \
                   (f"module {_mod_attrs} {{" if _mod_attrs else "module {")
        _tail = ("\n".join(dict.fromkeys(_tail_blocks)) + "\n") if _tail_blocks else ""
        host_body = mlir_strip_outer_module(host_ren).strip()
        donor_body = mlir_strip_outer_module(donor_ren).strip()
        host_body = re.sub(r'^\s*//\s*-{3,}.*$', '', host_body, flags=re.MULTILINE).strip()
        donor_body = re.sub(r'^\s*//\s*-{3,}.*$', '', donor_body, flags=re.MULTILINE).strip()

        if not self._is_plausible_mlir(host_body) or not self._is_plausible_mlir(donor_body):
            return Seed(content=f"{_mod_hdr}\n{host_body}\n}}\n{_tail}", metadata={
                "parents": [host.id, donor.id], "type": "mlir",
                "mode": f"decl_fallback_{direction}",
                "description": f"Declaration-fused (fallback, non-plausible donor) {host.id} <- {donor.id}",
            })

        donor_types = self._donor_type_tokens(donor_body)
        fused_host, applied, technique = host_body, False, 'swap'
        callable_fns = self._callable_donor_funcs(donor_body)
        if callable_fns and (not donor_types or random.random() < 0.5):
            fused_host, applied = self._inject_call(host_body, random.choice(callable_fns))
            technique = 'call'
        if not applied and donor_types:
            donor_type = random.choice(donor_types)
            fused_host, applied = self._inject_type_swap(host_body, donor_type)
            technique = 'swap'
        if not applied and callable_fns:
            fused_host, applied = self._inject_call(host_body, random.choice(callable_fns))
            technique = 'call'

        # Donor kept in the same module (not grafted into host — the
        # swap above is the whole point) so it's still a self-consistent
        # section the verifier can check independently.
        final_code = f"{_mod_hdr}\n{fused_host}\n\n{donor_body}\n}}\n{_tail}"

        return Seed(content=final_code, metadata={
            "parents": [host.id, donor.id],
            "type": "mlir",
            "mode": f"decl_{technique if applied else 'none'}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({direction})",
        })

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        if not self._direction_viable(parent_a, parent_b) and self._direction_viable(parent_b, parent_a):
            return self._build_declaration_fused_test(parent_b, parent_a, "ba")
        return self._build_declaration_fused_test(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        out = []
        if self._direction_viable(parent_a, parent_b):
            out.append(self._build_declaration_fused_test(parent_a, parent_b, "ab"))
        if self._direction_viable(parent_b, parent_a):
            out.append(self._build_declaration_fused_test(parent_b, parent_a, "ba"))
        return out or [self._build_declaration_fused_test(parent_a, parent_b, "ab")]


class RustLexMixin:
    """
    Literal-aware lexing helpers for Rust source text (strings, chars,
    comments, raw/byte strings), shared by every Rust fusion strategy that
    needs to find item/brace boundaries without a real parser.
    """

    _RUST_RAW_STR_START = re.compile(r'(?:b)?r(#*)"')
    _RUST_CHAR_LIT_RE = re.compile(r"'(?:\\u\{[0-9a-fA-F]+\}|\\.|[^'\\])'")

    def _rust_skip_literal(self, code: str, i: int):
        """If code[i:] starts a string/char/comment literal, return the
        index just past its end; else return None."""
        n = len(code)
        two = code[i:i + 2]
        if two == '//':
            j = code.find('\n', i)
            return j if j != -1 else n
        if two == '/*':
            j = code.find('*/', i + 2)
            return (j + 2) if j != -1 else n
        m = self._RUST_RAW_STR_START.match(code, i)
        if m:
            end_pat = '"' + m.group(1)
            j = code.find(end_pat, m.end())
            return (j + len(end_pat)) if j != -1 else n
        ch = code[i]
        if ch == '"' or two == 'b"':
            j = i + (2 if two == 'b"' else 1)
            while j < n:
                if code[j] == '\\':
                    j += 2
                    continue
                if code[j] == '"':
                    return j + 1
                j += 1
            return n
        if ch == "'":
            cm = self._RUST_CHAR_LIT_RE.match(code, i)
            if cm:
                return cm.end()
            # lifetime, e.g. 'a — no closing quote
            j = i + 1
            while j < n and (code[j].isalnum() or code[j] == '_'):
                j += 1
            return j
        return None

    def _rust_real_mask(self, code: str):
        """bool list: True where code[i] is real code, False inside a
        string/char/comment literal."""
        n = len(code)
        is_real = [False] * n
        i = 0
        while i < n:
            ch = code[i]
            prev = code[i - 1] if i > 0 else ''
            maybe_literal = (
                ch in ('"', "'") or code[i:i + 2] in ('//', '/*') or
                (ch in ('b', 'r') and not (prev.isalnum() or prev == '_'))
            )
            end = self._rust_skip_literal(code, i) if maybe_literal else None
            if end is not None:
                i = end
                continue
            is_real[i] = True
            i += 1
        return is_real

    def _rust_matching_close(self, code, is_real, open_pos, open_ch='{', close_ch='}'):
        """open_pos is the index of an open_ch; return the index of its
        matching close_ch, respecting nesting and literals."""
        depth = 0
        n = len(code)
        i = open_pos
        while i < n:
            if is_real[i]:
                if code[i] == open_ch:
                    depth += 1
                elif code[i] == close_ch:
                    depth -= 1
                    if depth == 0:
                        return i
            i += 1
        return None

    def _rust_split_top_level(self, text: str, sep: str = ','):
        """Split text on `sep` at bracket depth 0 (tracks ([{< nesting)."""
        is_real = self._rust_real_mask(text)
        parts, cur, depth = [], [], 0
        for i, ch in enumerate(text):
            if is_real[i]:
                if ch in '([{<':
                    depth += 1
                elif ch in ')]}>':
                    depth = max(0, depth - 1)
                elif ch == sep and depth == 0:
                    parts.append(''.join(cur))
                    cur = []
                    continue
            cur.append(ch)
        if ''.join(cur).strip():
            parts.append(''.join(cur))
        return [p for p in parts if p.strip()]


class RustFusionStrategy(RustLexMixin, FusionStrategy):

    # See FusionStrategy._DATAFLOW_KEYWORDS: renaming one of these rewrites
    # every declaration in the file at once, which fails deterministically
    # rather than by chance.
    _DATAFLOW_KEYWORDS = frozenset({
        "fn", "let", "mut", "if", "else", "for", "while", "loop", "return",
        "match", "struct", "enum", "impl", "trait", "use", "mod", "pub",
        "const", "static", "ref", "move", "as", "in", "where", "self", "Self",
        "crate", "super", "unsafe", "dyn", "type", "break", "continue",
        "true", "false", "i8", "i16", "i32", "i64", "u8", "u16", "u32",
        "u64", "usize", "isize", "f32", "f64", "bool", "char", "str",
        "String", "Vec", "Option", "Some", "None", "Result", "Ok", "Err",
        "println", "print", "format", "vec",
    })
    """
    Rust-Specific Fusion Strategy.

    Unlike the old "call both mains back-to-back" approach, this strategy
    inlines eligible free-function calls directly into each seed's `main`
    body (substituting the real call-site arguments — not fabricated
    values), splits both inlined bodies into statements, and interleaves
    them into ONE shared scope. That's what lets a variable that used to
    live inside a helper `fn` actually interact with a variable from the
    other seed: they now sit in the same block.

    Steps:
    1. Extract crate-level attrs / 'use' imports and hoist them.
    2. Rename 'fn main' in each parent to a unique name.
    3. Find top-level (non-method, non-generic, non-recursive, `?`-free)
       free functions and inline their call sites inside `main`, rewriting
       `return expr;` to `break 'label expr;` inside a labeled block so
       control flow still works once the function body is flattened.
    4. Split each inlined `main` body into statements (order preserved per
       seed — Rust's move/borrow rules make reordering within a seed risky)
       and riffle-interleave the two statement streams into one function.
    5. Optionally inject one type-checked cross-seed bridge: pick a later
       `let` in one seed and rebind it from an earlier, type-compatible
       `let` in the other seed (Copy direct, Clone via `.clone()`).

    Functions this can't safely flatten (generics, recursion, `?`, or that
    aren't called from `main`) are left as ordinary top-level items in the
    output — unused is harmless, a compile error is not.
    """
    LANGUAGE = "rust"

    def __init__(self, project_root="projects/rust"):
        self.project_root = project_root
        self.mut = RustMutator()
        # cross-seed `let` (falling back to any earlier cross-seed `let`
        # when none is compatible), 10% of the time skip the type filter
        # outright. Off by default — behavior is unchanged from before this
        # flag existed (always require type compatibility, as _bridge_
        # across_seeds did originally).

    _RUST_TOP_ITEM_RE = re.compile(r'^(?:pub(?:\([^)]*\))?\s+)?static\s+(?:mut\s+)?([A-Za-z_]\w*)', re.M)

    def _visible_dataflow_names(self, code: str):
        """Crate-level `static` items (a `const` cannot be assigned to)."""
        return set(self._RUST_TOP_ITEM_RE.findall(code))

    def _process_seed(self, code, uid):
        """
        Parses seed code:
        - Extracts crate-level #![...] attributes and 'use' imports separately.
        - Renames 'main' -> 'main_<uid>'.
        """
        crate_attrs = []  # #![...] lines — must be at crate top
        use_lines = []    # use ... lines
        body_lines = []

        lines = code.splitlines()
        for line in lines:
            stripped = line.strip()
            # `//!` is an inner doc comment, which is crate-level in exactly
            # the way `#![...]` is: legal only before any item. Splicing a
            # body that contains one into the middle of a fused file gives
            # "error[E0753]: expected outer doc comment", which was 175 of
            # ~1100 rejections on the rust-lang/rust corpus — second only
            # to name collisions.
            if stripped.startswith("//!"):
                # Keep the text, drop the inner-doc marker: a chained fusion
                # re-reads its own output and would hoist the line a second
                # time, after `use` lines — "expected outer doc comment".
                body_lines.append(line.replace("//!", "//", 1))
            elif stripped.startswith("#!"):
                crate_attrs.append(line)
            elif stripped.startswith("use ") or stripped.startswith("extern crate "):
                use_lines.append(line)
            elif use_lines and ";" not in use_lines[-1] and "{" in use_lines[-1]:
                # `use a::{\n  b, c\n};` — the statement continues until
                # its `;`; splitting it left `b, c\n};` in the body.
                use_lines[-1] += "\n" + line
            else:
                body_lines.append(line)

        body = "\n".join(body_lines)

        # Corpus seed ids are often derived from filenames (e.g.
        # "aapcs-unwind.rs"), which contain hyphens/dots — invalid in Rust
        # identifiers. Sanitize before using uid in any generated name.
        uid = re.sub(r'[^a-zA-Z0-9_]', '_', uid)

        # Rename main function
        main_regex = r'(fn\s+)main(\s*\()'
        if re.search(main_regex, body):
            new_main = f"main_{uid}"
            body = re.sub(main_regex, f"\\1{new_main}\\2", body, count=1)
        else:
            new_main = None

        return crate_attrs, use_lines, body, new_main

    # ------------------------------------------------------------------
    # Cross-seed name de-collision
    # ------------------------------------------------------------------

    # Top-level items, matched at column 0 — anything indented is inside a
    # function body and cannot collide at module scope. `impl` is absent
    # on purpose: it declares no name of its own, and the conflicting-impl
    # errors it causes are fixed by renaming the *type* it applies to.
    _RUST_ITEM_RES = (
        re.compile(r'^(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+|async\s+|const\s+|extern\s+"[^"]*"\s+)*'
                   r'fn\s+(\w+)', re.M),
        re.compile(r'^(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|union|trait|type|mod)\s+(\w+)', re.M),
        re.compile(r'^(?:pub(?:\([^)]*\))?\s+)?(?:const|static)\s+(?:mut\s+)?(\w+)', re.M),
        re.compile(r'^macro_rules!\s+(\w+)', re.M),
    )
    # Names that mean something to the compiler or the prelude; renaming
    # them changes what the program is rather than just what it calls things.
    _RUST_KEEP_NAMES = frozenset({
        "main", "_", "Self", "self", "crate", "super",
        "drop", "Drop", "Copy", "Clone", "Default", "Debug",
    })

    def _rust_toplevel_names(self, body):
        names = set()
        for rx in self._RUST_ITEM_RES:
            names.update(rx.findall(body))
        return names - self._RUST_KEEP_NAMES

    def _dedupe_toplevel(self, a_body, b_body, tag):
        """Rename B's module-scope items that collide with A's.

        Measured on the rust-lang/rust test corpus this is the single
        biggest validity lever: without it, `error[E0428]: the name X is
        defined multiple times` plus its relatives (E0119 conflicting trait
        impls, E0592 duplicate definitions) were about half of all
        rejections. Two files drawn from tests/ui very often both declare
        `struct Foo` or `fn helper`.

        `impl` blocks are not renamed directly — they declare no name — but
        renaming the type they apply to resolves the conflicting-impl
        errors that come with it.
        """
        collisions = self._rust_toplevel_names(a_body) & self._rust_toplevel_names(b_body)
        for name in sorted(collisions):
            b_body = rename_all_word_occurrences(b_body, name, _unique_suffixed(a_body, name, tag))
        return b_body, collisions

    # ------------------------------------------------------------------
    # Type-aware bridge helpers
    # ------------------------------------------------------------------

    # Primitive (Copy) types: bridge directly — no .clone() needed.
    _COPY_TYPES = frozenset({
        "i8", "i16", "i32", "i64", "i128", "isize",
        "u8", "u16", "u32", "u64", "u128", "usize",
        "f32", "f64", "bool", "char",
    })
    # Numeric types — two numerics are always compatible.
    _NUMERIC_TYPES = frozenset({
        "i8", "i16", "i32", "i64", "i128", "isize",
        "u8", "u16", "u32", "u64", "u128", "usize",
        "f32", "f64",
    })

    def _base_type(self, type_str: str) -> str:
        """Strip &/&mut/lifetime prefixes and generic params to get the leaf name."""
        t = re.sub(r"^&(?:'[a-z_]+\s+)?(?:mut\s+)?", "", (type_str or "").strip())
        m = re.match(r'^([a-zA-Z_][a-zA-Z0-9_]*)', t)
        return m.group(1) if m else t


    def _replace_random_identifier(self, s: str, name: str, replacement: str):
        """Word-boundary-safe replace of a weighted-random number of
        occurrences (see pick_occurrence_count) of `name` in `s` (not
        `->`/`::`-qualified). Returns None if no match — callers must not
        fall back to plain substring replace, which would also match `name`
        as a substring of unrelated identifiers (e.g. `a` inside `break`)."""
        pattern = re.compile(r'(?<![.\w:])' + re.escape(name) + r'(?!\w)')
        matches = list(pattern.finditer(s))
        if not matches:
            return None
        n = min(pick_occurrence_count(), len(matches))
        chosen = sorted(random.sample(matches, n), key=lambda m: m.start(), reverse=True)
        for m in chosen:
            s = s[:m.start()] + replacement + s[m.end():]
        return s

    # ------------------------------------------------------------------
    # Top-level free-function extraction & inlining
    # ------------------------------------------------------------------

    _RUST_FN_START_RE = re.compile(
        r'(?:pub(?:\([^)]*\))?\s+)?'
        r'(?:(?:async|unsafe|const)\s+){0,3}'
        r'fn\s+([a-zA-Z_][a-zA-Z0-9_]*)'
    )
    _RUST_PARAM_RE = re.compile(r'^\s*(?:mut\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*(.+)$', re.S)
    _LET_TYPE_RE = re.compile(r'\blet\s+(?:mut\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*([^=;\n]+?)\s*(?:=|;)')

    def _extract_top_level_fns(self, body: str):
        """Find `fn` items at brace-depth 0 (i.e. not inside impl/trait/mod
        — those are methods, not free functions, and are left alone)."""
        is_real = self._rust_real_mask(body)
        n = len(body)
        depth_before = [0] * n
        depth = 0
        for i in range(n):
            if is_real[i]:
                depth_before[i] = depth
                if body[i] == '{':
                    depth += 1
                elif body[i] == '}':
                    depth = max(0, depth - 1)

        fns = []
        for m in self._RUST_FN_START_RE.finditer(body):
            start = m.start()
            if not is_real[start] or depth_before[start] != 0:
                continue
            name = m.group(1)
            is_unsafe = 'unsafe' in m.group(0)
            pos = m.end()
            while pos < n and body[pos].isspace():
                pos += 1
            if pos < n and body[pos] == '<':
                gdepth = 0
                while pos < n:
                    if is_real[pos]:
                        if body[pos] == '<':
                            gdepth += 1
                        elif body[pos] == '>':
                            gdepth -= 1
                            if gdepth == 0:
                                pos += 1
                                break
                    pos += 1
                generics_present = True
                while pos < n and body[pos].isspace():
                    pos += 1
            else:
                generics_present = False
            if pos >= n or body[pos] != '(':
                continue
            paren_close = self._rust_matching_close(body, is_real, pos, '(', ')')
            if paren_close is None:
                continue
            params_text = body[pos + 1:paren_close]
            pos = paren_close + 1
            bdepth = 0
            while pos < n:
                if is_real[pos]:
                    ch = body[pos]
                    if ch in '([<':
                        bdepth += 1
                    elif ch in ')]>':
                        bdepth = max(0, bdepth - 1)
                    elif ch == '{' and bdepth == 0:
                        break
                pos += 1
            if pos >= n or body[pos] != '{':
                continue
            body_close = self._rust_matching_close(body, is_real, pos, '{', '}')
            if body_close is None:
                continue
            fns.append({
                'name': name,
                'start': start,
                'end': body_close + 1,
                'params_text': params_text,
                'generics': generics_present,
                'is_unsafe': is_unsafe,
                'body_text': body[pos + 1:body_close],
            })
        return fns

    def _parse_params(self, params_text: str):
        """Return [(name, type), ...] or None if unsupported (self receiver
        or a destructuring pattern we can't safely bind by name)."""
        params = []
        for p in self._rust_split_top_level(params_text, ','):
            p = p.strip()
            if not p:
                continue
            if re.match(r'^&(?:\'[a-z_]+\s+)?(?:mut\s+)?self\b', p) or p == 'self':
                return None
            m = self._RUST_PARAM_RE.match(p)
            if not m:
                return None
            params.append((m.group(1), m.group(2).strip()))
        return params

    def _fn_is_inlinable(self, fn: dict, params) -> bool:
        if fn['generics'] or params is None:
            return False
        if re.search(r'\b' + re.escape(fn['name']) + r'\s*\(', fn['body_text']):
            return False  # (mutually) recursive-looking — skip for safety
        is_real = self._rust_real_mask(fn['body_text'])
        for i, ch in enumerate(fn['body_text']):
            if ch == '?' and is_real[i]:
                return False  # `?` operator needs the enclosing fn's Result/Option type
        return True

    def _flatten_fn_call(self, fn: dict, params, args_text: str, label: str) -> str:
        args = [a.strip() for a in self._rust_split_top_level(args_text, ',') if a.strip()]
        lets = [f"let {pname}: {ptype} = {arg};" for (pname, ptype), arg in zip(params, args)]
        body = fn['body_text']
        body = re.sub(r'\breturn\s*;', f"break '{label};", body)
        body = re.sub(r'\breturn\s+([^;]+);', rf"break '{label} \1;", body)
        inner = "\n".join(lets) + "\n" + body
        if fn['is_unsafe']:
            inner = f"unsafe {{\n{inner}\n}}"
        return f"'{label}: {{\n{inner}\n}}"

    # Substituting a whole body at every call site multiplies the body once
    # per function processed, and the copies carry call sites of the functions
    # still to come — so the cost is the product of the per-function call
    # counts, not their sum. tests/ui/async-await/deep-futures-are-freeze.rs is
    # the worst case in the rust corpus: main0 calls main1 and main2, main1
    # calls main2 and main3, and so on to main40, which makes the call-site
    # count literally Fibonacci. main24 already needs 75,025 sites and 9 MB;
    # main40 needs 10^8 and never finishes. Budget the work rather than trust
    # the shape of the input.
    _INLINE_MAX_BODY = 100_000   # chars of main_body
    _INLINE_MAX_SITES = 2_000    # call sites spliced across all functions

    def _inline_calls_in_body(self, main_body: str, fn_defs: list, uid: str) -> str:
        """Replace direct calls to any inlinable fn in fn_defs with its
        flattened labeled-block body, substituting the real call arguments.

        Inlining stops early once the budget above is spent; the partially
        inlined body is still well-formed, since every splice replaces a
        complete call expression.
        """
        uid = re.sub(r'[^a-zA-Z0-9_]', '_', uid)
        counter = 0
        for fn in fn_defs:
            if len(main_body) > self._INLINE_MAX_BODY or counter >= self._INLINE_MAX_SITES:
                break
            params = self._parse_params(fn['params_text'])
            if not self._fn_is_inlinable(fn, params):
                continue
            # Compute the literal mask once per function and locate every
            # call site up front, then rebuild the body in a single forward
            # pass — avoids re-scanning the whole (growing) body from scratch
            # for every single occurrence, and keeps one pass O(len) rather
            # than O(len x sites).
            is_real = self._rust_real_mask(main_body)
            call_re = re.compile(r'\b' + re.escape(fn['name']) + r'\s*\(')
            spans = []
            for cand in call_re.finditer(main_body):
                if not is_real[cand.start()]:
                    continue
                open_paren = cand.end() - 1
                close_paren = self._rust_matching_close(main_body, is_real, open_paren, '(', ')')
                if close_paren is not None:
                    spans.append((cand.start(), open_paren, close_paren))
            if not spans:
                continue
            del spans[max(0, self._INLINE_MAX_SITES - counter):]
            out = []
            prev = 0
            grown = 0
            for start, open_paren, close_paren in spans:
                # A call nested in an outer call's arguments is already
                # carried along inside args_text; splicing it separately
                # would use offsets the outer splice has invalidated.
                if start < prev:
                    continue
                # The per-function check above bounds where this pass starts,
                # not where it ends: one pass over a body just under the cap
                # can still multiply it by the number of call sites. Stop
                # substituting once this pass has added a body's worth, and
                # leave the remaining call sites as plain calls.
                if grown > self._INLINE_MAX_BODY:
                    break
                args_text = main_body[open_paren + 1:close_paren]
                counter += 1
                label = f"ffl_{uid}_{fn['name']}_{counter}"
                replacement = self._flatten_fn_call(fn, params, args_text, label)
                grown += len(replacement) - (close_paren + 1 - start)
                out.append(main_body[prev:start])
                out.append(replacement)
                prev = close_paren + 1
            out.append(main_body[prev:])
            main_body = "".join(out)
        return main_body

    def _flatten_and_extract_main(self, body: str, main_name, uid: str):
        """Returns (statements: list[str], leftover_body: str)."""
        if not main_name:
            return [], body
        fns = self._extract_top_level_fns(body)
        main_fn = next((f for f in fns if f['name'] == main_name), None)
        if main_fn is None:
            return [], body
        other_fns = [f for f in fns if f['name'] != main_name]
        inlined = self._inline_calls_in_body(main_fn['body_text'], other_fns, uid)
        leftover = body[:main_fn['start']] + body[main_fn['end']:]
        return self._split_rust_statements(inlined), leftover

    # ------------------------------------------------------------------
    # Statement splitting & cross-seed interleave
    # ------------------------------------------------------------------

    def _split_rust_statements(self, code: str):
        """Split a function body into statement units. Compound
        blocks used in statement position (if/for/while/loop/match/unsafe/
        labeled blocks) self-terminate at their closing brace; anything
        that looks like a `let`/`const`/`static` binding keeps accumulating
        until its trailing `;`, since its value may itself be a block
        expression (`let x = match ... { ... };`)."""
        statements = []
        current = []
        brace_depth = paren_depth = bracket_depth = 0
        is_real = self._rust_real_mask(code)
        n = len(code)
        i = 0
        while i < n:
            ch = code[i]
            current.append(ch)
            if not is_real[i]:
                i += 1
                continue
            if ch == '(':
                paren_depth += 1
            elif ch == ')':
                paren_depth -= 1
            elif ch == '[':
                bracket_depth += 1
            elif ch == ']':
                bracket_depth -= 1
            elif ch == '{':
                brace_depth += 1
            elif ch == '}':
                brace_depth -= 1
                if brace_depth <= 0 and paren_depth <= 0 and bracket_depth <= 0:
                    brace_depth = 0
                    stmt_so_far = ''.join(current)
                    is_binding = bool(re.match(r'^\s*(?:let\s|const\s|static\s)', stmt_so_far))
                    if not is_binding:
                        stripped = stmt_so_far.strip()
                        if stripped:
                            statements.append(stripped)
                        current = []
                    i += 1
                    continue
            elif ch == ';' and brace_depth <= 0 and paren_depth <= 0 and bracket_depth <= 0:
                stripped = ''.join(current).strip()
                if stripped:
                    statements.append(stripped)
                current = []
                i += 1
                continue
            i += 1
        leftover = ''.join(current).strip()
        if leftover:
            statements.append(leftover)
        return statements

    def _interleave_preserving_order(self, stmts_a, stmts_b):
        """Riffle-merge two statement streams, keeping each seed's own
        relative order intact (Rust's move/borrow rules make reordering
        within a seed risky; interleaving across seeds is the safe axis)."""
        tagged = []
        ia = ib = 0
        while ia < len(stmts_a) or ib < len(stmts_b):
            if ia >= len(stmts_a):
                tagged.append(('b', stmts_b[ib])); ib += 1
            elif ib >= len(stmts_b):
                tagged.append(('a', stmts_a[ia])); ia += 1
            elif random.random() < 0.5:
                tagged.append(('a', stmts_a[ia])); ia += 1
            else:
                tagged.append(('b', stmts_b[ib])); ib += 1
        return tagged

    def _bridge_across_seeds(self, tagged_stmts):
        """Rename a later `let` in one seed to the name of an earlier `let`
        in the other — the cross-seed dataflow connection.

        Nothing is inserted and no `let` is synthesised. The two seeds'
        statements already share one scope after interleaving, so once B's
        use refers to A's binding the value really does cross; when the
        types disagree, or the binding was moved, rustc rejects it, which
        exercises type checking and borrow-check error recovery instead.

        Type compatibility and `.clone()` insertion used to be computed
        here to keep the result well-typed. Both are gone: dataflow fusion
        is a rename, and validity is left to chance on purpose.
        """
        defs = []
        for idx, (origin, stmt) in enumerate(tagged_stmts):
            m = self._LET_TYPE_RE.search(stmt)
            if m:
                defs.append((idx, origin, m.group(1)))
        if len(defs) < 2:
            return tagged_stmts

        order = list(range(len(defs)))
        random.shuffle(order)
        for k in order:
            tgt_idx, tgt_origin, tgt_name = defs[k]
            # The source must come from the other seed and be bound earlier
            # in the merged order, or the rename would refer to a binding
            # that does not exist yet.
            candidates = [d for d in defs if d[0] < tgt_idx and d[1] != tgt_origin]
            if not candidates:
                continue
            _src_idx, _src_origin, src_name = random.choice(candidates)
            if src_name == tgt_name:
                continue
            # Rewrite strictly *after* tgt's own definition line, so a later
            # use is rebound — never the `let tgt_name = ...;` line itself,
            # which would discard the binding and dangle every later use.
            for j in range(tgt_idx + 1, len(tagged_stmts)):
                o, stmt = tagged_stmts[j]
                if o == tgt_origin:
                    new_s = self._replace_random_identifier(stmt, tgt_name, src_name)
                    if new_s is not None:
                        # Statements here are single lines in a merged
                        # stream, not a whole body, so tag directly rather
                        # than via _tag_renamed_lines' line diff.
                        tagged_stmts[j] = (o, self._tag_after(new_s, 0, 'dataflow'))
                        break
            break
        return tagged_stmts

    # ------------------------------------------------------------------

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        code_a = parent_a.content
        code_b = parent_b.content

        if self.mut:
            code_a = self.mut.mutate(code_a)
            code_b = self.mut.mutate(code_b)

        # Process A and B: separate crate attrs, use lines, and body
        attrs_a, uses_a, body_a, main_a = self._process_seed(code_a, parent_a.id)
        attrs_b, uses_b, body_b, main_b = self._process_seed(code_b, parent_b.id)
        # Rust rejects a module-scope redeclaration outright, and two seeds
        # from tests/ui collide constantly — see _dedupe_toplevel.
        body_b, _collisions = self._dedupe_toplevel(
            body_a, body_b, f"b{re.sub(r'[^a-zA-Z0-9_]', '_', parent_b.id)[:6]}")

        all_attrs = _rust_merge_attrs(attrs_a, attrs_b)
        all_uses = sorted(set(uses_a + uses_b))

        # ── Inline eligible free-function calls inside each seed's main,
        #    then split into statements ──────────────────────────────────
        main_stmts_a, leftover_a = self._flatten_and_extract_main(body_a, main_a, parent_a.id)
        main_stmts_b, leftover_b = self._flatten_and_extract_main(body_b, main_b, parent_b.id)

        # ── Interleave the two statement streams into one shared scope,
        #    then attempt one type-checked cross-seed variable bridge ─────
        tagged = self._interleave_preserving_order(main_stmts_a, main_stmts_b)
        tagged = self._bridge_across_seeds(tagged)
        merged_main_body = "\n".join(stmt for _, stmt in tagged)

        new_main = (
            "fn main() {\n"
            f"{merged_main_body}\n"
            '    println!("FFL Fusion Done");\n'
            "}"
        )

        # Assemble: #![...] attrs → use lines → leftover items → new main
        parts = []
        if all_attrs:
            parts.append("\n".join(all_attrs))
        if all_uses:
            parts.append("\n".join(all_uses))
        if leftover_a.strip():
            parts.append(f"// Seed A (non-inlined items)\n{leftover_a}")
        if leftover_b.strip():
            parts.append(f"// Seed B (non-inlined items)\n{leftover_b}")
        parts.append(new_main)
        final_content = "\n\n".join(parts)

        return Seed(
            content=final_content,
            metadata={
                "parents":     [parent_a.id, parent_b.id],
                "type":        "rust",
                "description": f"Fused {parent_a.id} + {parent_b.id}",
                "fusion_mode": "stmt_inline",
            }
        )


class RustStructFusionStrategy(RustLexMixin, FusionStrategy):
    """
    "Struct fusion": item-level (struct/enum/trait/impl/fn) fusion for Rust.

    Governing idea: since we never execute the compiled binary, only the
    compiler's own static analyses (name resolution, trait solving,
    coherence checking, monomorphization, layout/discriminant computation)
    are worth stressing — runtime dataflow is irrelevant. Rust's item
    grammar is also recursively self-similar: the crate root, `mod { }`
    bodies, and `fn { }` bodies (including method bodies inside impl/
    trait) are all valid places to declare arbitrary items. So instead of
    a menu of special-case splices, most of what's interesting reduces to
    ONE primitive: take item(s) from one seed and nest them inside a
    container found in the other.

    `impl`/`trait` bodies themselves are NOT general containers (they only
    allow associated items: fn/const/type), so two more operations are
    handled separately because they aren't reducible to nesting:
      - supertrait injection — Rust's nearest analogue to inheritance
        (`trait Foo` -> `trait Foo: OtherTrait`)
      - impl grafting — make a struct/enum from one seed implement a
        trait from the other, auto-stubbing whatever the trait requires
      - generic bound injection — add an extra trait bound from one seed
        onto a generic parameter defined in the other

    This strategy does NOT do statement-level/dataflow fusion at all — it
    only rearranges item definitions.
    """
    LANGUAGE = "rust"

    def __init__(self, project_root="projects/rust"):
        self.project_root = project_root
        self.mut = RustMutator()

    # ------------------------------------------------------------------
    # Splitting a crate body into top-level items
    # ------------------------------------------------------------------

    _ITEM_KW_RE = re.compile(
        r'(?:pub(?:\([^)]*\))?\s+)?'
        r'(?:(?:async|unsafe|extern(?:\s+"[^"]*")?)\s+){0,2}'
        r'(fn|struct|enum|trait|impl|mod|union|type|static|const)\b'
    )

    _NUMERIC_TYPES = frozenset({
        "i8", "i16", "i32", "i64", "i128", "isize",
        "u8", "u16", "u32", "u64", "u128", "usize", "f32", "f64",
    })

    def _extend_for_attrs(self, body: str, start: int) -> int:
        """Walk backward from `start` over blank lines, `#[...]`
        attributes, and doc comments, so an item's span includes its own
        attributes/derives instead of orphaning them."""
        lines = body[:start].splitlines(keepends=True)
        i = len(lines)
        while i > 0:
            s = lines[i - 1].strip()
            if s == '' or s.startswith('#') or s.startswith('//'):
                i -= 1
                continue
            break
        return sum(len(l) for l in lines[:i])

    def _split_top_level_items(self, body: str):
        """Split `body` into an ordered list of dicts covering the ENTIRE
        text (so reconstruction via ''.join(it['text'] for it in items) is
        lossless). Recognized items get kind/name/header/inner; anything
        else (use lines, macro_rules!, stray text) becomes kind='other'
        and is never selected as a nest/graft/bound-inject target."""
        is_real = self._rust_real_mask(body)
        n = len(body)
        depth_before = [0] * n
        depth = 0
        for i in range(n):
            if is_real[i]:
                depth_before[i] = depth
                if body[i] == '{':
                    depth += 1
                elif body[i] == '}':
                    depth = max(0, depth - 1)

        raw_starts = sorted(
            (m.start(), m.start(1), m.group(1)) for m in self._ITEM_KW_RE.finditer(body)
            if is_real[m.start()] and depth_before[m.start()] == 0
        )

        items = []
        cursor = 0
        for start, kw_start, kind in raw_starts:
            if start < cursor:
                continue
            ext_start = self._extend_for_attrs(body, start)
            # The name follows the *keyword*, not the match start: with
            # `pub trait T` the match starts at `pub`, and anchoring the
            # name regex there left every `pub` item nameless — none of
            # them was ever collision-renamed (the E0428 remainder).
            name_m = re.match(re.escape(kind) + r'\s*!?\s+([A-Za-z_][A-Za-z0-9_]*)', body[kw_start:kw_start + 200])
            name = name_m.group(1) if name_m else None

            j = start
            found_brace = found_semi = None
            # `impl<T, const N: usize> Tr for [T; N] where ... {`: the `;`
            # inside `[T; N]` is not the item's end. Track ()/[] depth
            # (not <>, which is also a comparison) while scanning.
            bdepth = 0
            while j < n:
                if is_real[j]:
                    c = body[j]
                    if c in '([':
                        bdepth += 1
                    elif c in ')]':
                        bdepth = max(0, bdepth - 1)
                    elif c == '{' and bdepth == 0:
                        found_brace = j
                        break
                    elif c == ';' and bdepth == 0:
                        found_semi = j
                        break
                j += 1
            if found_brace is not None:
                close = self._rust_matching_close(body, is_real, found_brace, '{', '}')
                if close is None:
                    break
                end = close + 1
                header = body[ext_start:found_brace].strip()
                inner = body[found_brace + 1:close]
            elif found_semi is not None:
                end = found_semi + 1
                header = body[ext_start:found_semi].strip()
                inner = None
            else:
                break

            if ext_start > cursor:
                items.append({'kind': 'other', 'text': body[cursor:ext_start]})
            items.append({
                'kind': kind, 'name': name, 'header': header, 'inner': inner,
                'text': body[ext_start:end],
            })
            cursor = end
        if cursor < n:
            items.append({'kind': 'other', 'text': body[cursor:]})
        return items

    def _rebuild_container(self, item: dict, extra_texts: list):
        """Return new item text with `extra_texts` prepended inside its body."""
        # Trailing comment on the first line of the first moved item — same
        # physical line as (the start of) the statement being nested in.
        tagged_texts = list(extra_texts)
        tagged_texts[0] = self._tag_after(tagged_texts[0], 0, 'declaration')
        new_inner = "\n".join(tagged_texts) + "\n" + (item['inner'] or '')
        item = dict(item, inner=new_inner)
        # A header whose last line carries a `//` comment (`where F: Fn<..>,
        # //~ ERROR E0658`) would swallow the `{` into the comment:
        # "unexpected closing delimiter" (12 of 273 rust combined failures).
        sep = self._brace_sep(item['header'])
        item['text'] = f"{item['header']}{sep}{{\n{new_inner}\n}}"
        return item

    @staticmethod
    def _brace_sep(header: str) -> str:
        """`{` goes on a new line when the header's last line carries a
        `//` comment (`where F: Fn<..>, //~ ERROR E0658`), or it would be
        swallowed by the comment ("unexpected closing delimiter")."""
        return "\n" if "//" in header.rsplit("\n", 1)[-1] else " "

    # ------------------------------------------------------------------
    # Cross-seed name collision handling
    # ------------------------------------------------------------------

    _RUST_ANY_DEF_RE = re.compile(
        r'^\s*(?:pub(?:\([^)]*\))?\s+)?(?:(?:unsafe|const|async|extern\s+"[^"]*")\s+)*'
        r'(?:fn|struct|enum|trait|type|static|const|mod|union)\s+([A-Za-z_]\w*)', re.M)

    _RUST_TAG_RE = re.compile(r'\s*//\s*\w+ fusion\s*$', re.M)

    def _rename_collisions(self, items_a, items_b, uid_b):
        names_a = {it['name'] for it in items_a if it['kind'] != 'other' and it['name']}
        host_text = "\n".join(it['text'] for it in items_a)
        # A state-fused host does not always split into named items (a
        # segment boundary inside a block leaves the rest as 'other'), so
        # the definitions are also read off the raw text — including items
        # nested in a `mod` block. Chained combined mode fed the donor in
        # again and "the name X is defined multiple times" was 26 of 273
        # rust combined failures.
        names_a |= set(self._RUST_ANY_DEF_RE.findall(host_text))
        collisions = {it['name'] for it in items_b
                      if it['kind'] != 'other' and it['name'] and it['name'] in names_a}
        if not collisions:
            return items_b
        # A chained fusion has the previous round's `name_b<uid>` in A
        # already; the suffix must be new there (E0428 otherwise).
        renames = {name: _unique_suffixed(host_text, name, f"b{uid_b}")
                   for name in collisions}
        out = []
        for it in items_b:
            if it['kind'] == 'other':
                out.append(it)
                continue
            text = it['text']
            for name in sorted(collisions, key=len, reverse=True):
                text = re.sub(r'(?<![.\w:])' + re.escape(name) + r'(?!\w)', renames[name], text)
            new_name_field = renames.get(it['name'], it['name'])
            out.append(dict(it, text=text, name=new_name_field))
        return out

    # ------------------------------------------------------------------
    # Operation 1: nesting — the core primitive
    # ------------------------------------------------------------------

    def _op_nest(self, items_a, items_b):
        """Pick a container (fn/mod item with a body) from either seed's
        item list, and move 1-2 whole items from either seed's top-level
        list into it. Moving (not copying) means we never end up with the
        same definition both nested AND still visible at crate root."""
        pools = [('a', items_a), ('b', items_b)]
        containers = [(tag, idx, it) for tag, lst in pools for idx, it in enumerate(lst)
                      if it['kind'] in ('fn', 'mod') and it['inner'] is not None]
        # `fn main` stays at crate level: nested inside another item it is
        # no entry point, and the "add a main" fallback still sees it
        # ("`main` function not found in crate", 17 of the declaration
        # strategy's failures on the dev sample).
        movable = [(tag, idx, it) for tag, lst in pools for idx, it in enumerate(lst)
                   if it['kind'] in ('fn', 'struct', 'enum', 'trait', 'impl', 'mod', 'union')
                   and not (it['kind'] == 'fn' and it.get('name') == 'main')]
        if not containers or len(movable) < 2:
            return items_a, items_b
        c_tag, c_idx, container = random.choice(containers)
        candidates = [m for m in movable if not (m[0] == c_tag and m[1] == c_idx)]
        if not candidates:
            return items_a, items_b
        # An item whose name other items refer to cannot be nested without
        # stranding them ("cannot find trait/type in this scope", the two
        # largest declaration classes). Prefer items nothing else names;
        # one draw in ten keeps the unconstrained choice.
        all_items = items_a + items_b
        def referenced_elsewhere(m):
            name = m[2].get('name')
            if not name:
                return False
            rx = re.compile(r'(?<![\w])' + re.escape(name) + r'(?![\w])')
            return any(rx.search(it['text']) for it in all_items if it is not m[2])
        free = [m for m in candidates if not referenced_elsewhere(m)]
        if free and random.random() < 0.9:
            candidates = free
        chosen = random.sample(candidates, min(random.randint(1, 2), len(candidates)))

        # Remove chosen units from their origin lists (mark for deletion by identity).
        remove_a = {idx for tag, idx, _ in chosen if tag == 'a'}
        remove_b = {idx for tag, idx, _ in chosen if tag == 'b'}
        new_a = [it for i, it in enumerate(items_a) if i not in remove_a]
        new_b = [it for i, it in enumerate(items_b) if i not in remove_b]

        # Re-locate the container in its (possibly shrunk) list by identity.
        target_list = new_a if c_tag == 'a' else new_b
        for i, it in enumerate(target_list):
            if it is container:
                target_list[i] = self._rebuild_container(it, [u['text'] for _, _, u in chosen])
                break
        return new_a, new_b

    # ------------------------------------------------------------------
    # Operation 2: supertrait injection (the "inheritance" analogue)
    # ------------------------------------------------------------------

    def _op_supertrait(self, items_a, items_b):
        traits_a = [it for it in items_a if it['kind'] == 'trait']
        traits_b = [it for it in items_b if it['kind'] == 'trait']
        pool = [('a', items_a, it, traits_b) for it in traits_a if traits_b] + \
               [('b', items_b, it, traits_a) for it in traits_b if traits_a]
        if not pool:
            return items_a, items_b
        tag, lst, target, other_traits = random.choice(pool)
        super_name = random.choice(other_traits)['name']
        if not super_name:
            return items_a, items_b
        header = target['header']
        header_wo_generics = re.sub(r'<[^<>]*>', '', header)
        if 'where' in header_wo_generics:
            pre, _, post = header.partition('where')
            has_bound = ':' in re.sub(r'<[^<>]*>', '', pre)
            sep = ' + ' if has_bound else ': '
            new_header = f"{pre.rstrip()}{sep}{super_name} where{post}"
        else:
            has_bound = ':' in header_wo_generics
            sep = ' + ' if has_bound else ': '
            new_header = f"{header}{sep}{super_name}"
        new_target = dict(target, header=new_header,
                          text=f"{new_header}{self._brace_sep(new_header)}{{  {self._tag('declaration')}\n{target['inner']}\n}}")
        new_lst = [new_target if it is target else it for it in lst]
        return (new_lst, items_b) if tag == 'a' else (items_a, new_lst)

    # ------------------------------------------------------------------
    # Operation 3: impl grafting
    # ------------------------------------------------------------------

    _REQ_FN_RE = re.compile(
        r'\bfn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*(<[^>]*>)?\s*\(([^)]*)\)(?:\s*->\s*([^;{]+?))?\s*;'
    )
    _REQ_TYPE_RE = re.compile(r'\btype\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=;]+)?\s*;')
    _REQ_CONST_RE = re.compile(r'\bconst\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^=;]+);')

    def _filler_for_type(self, ty: str) -> str:
        ty = ty.strip()
        base = re.sub(r"^&(?:'[a-z_]+\s+)?(?:mut\s+)?", "", ty)
        if base in self._NUMERIC_TYPES:
            return "0"
        if base == "bool":
            return "false"
        if base in ("str",) or ty in ("&str", "&'static str"):
            return '""'
        return "Default::default()"

    def _stub_impl_body(self, trait_inner: str) -> str:
        members = []
        for m in self._REQ_FN_RE.finditer(trait_inner):
            name, generics, params, ret = m.group(1), m.group(2) or '', m.group(3), m.group(4)
            ret_ty = (ret or '').strip()
            body = "todo!()" if not ret_ty or ret_ty == '()' else "todo!()"
            members.append(f"fn {name}{generics}({params}) -> {ret_ty or '()'} {{ {body} }}"
                            if ret_ty else f"fn {name}{generics}({params}) {{ {body} }}")
        for m in self._REQ_TYPE_RE.finditer(trait_inner):
            members.append(f"type {m.group(1)} = ();")
        for m in self._REQ_CONST_RE.finditer(trait_inner):
            ty = m.group(2).strip()
            members.append(f"const {m.group(1)}: {ty} = {self._filler_for_type(ty)};")
        return "\n".join(members)

    def _op_impl_graft(self, items_a, items_b):
        types_a = [it for it in items_a if it['kind'] in ('struct', 'enum')]
        types_b = [it for it in items_b if it['kind'] in ('struct', 'enum')]
        traits_a = [it for it in items_a if it['kind'] == 'trait' and '<' not in it['header']]
        traits_b = [it for it in items_b if it['kind'] == 'trait' and '<' not in it['header']]
        pool = [('a', items_a, t, tr) for t in types_a for tr in traits_b] + \
               [('b', items_b, t, tr) for t in types_b for tr in traits_a]
        if not pool:
            return items_a, items_b
        tag, lst, target_type, trait_item = random.choice(pool)
        if not target_type['name'] or not trait_item['name']:
            return items_a, items_b
        stub_body = self._stub_impl_body(trait_item['inner'] or '')
        impl_text = f"impl {trait_item['name']} for {target_type['name']} {{\n{stub_body}\n}}"
        new_impl = {'kind': 'impl', 'name': None, 'header': impl_text.split('{', 1)[0].strip(),
                    'inner': stub_body, 'text': self._tag_after(impl_text, 0, 'declaration')}
        new_lst = lst + [new_impl]
        return (new_lst, items_b) if tag == 'a' else (items_a, new_lst)

    # ------------------------------------------------------------------
    # Operation 4: generic bound injection
    # ------------------------------------------------------------------

    def _op_bound_inject(self, items_a, items_b):
        traits_a = [it for it in items_a if it['kind'] == 'trait']
        traits_b = [it for it in items_b if it['kind'] == 'trait']
        candidates_a = [it for it in items_a
                        if it['kind'] in ('fn', 'struct', 'trait', 'impl') and re.search(r'<[A-Z]\w*', it['header'])]
        candidates_b = [it for it in items_b
                        if it['kind'] in ('fn', 'struct', 'trait', 'impl') and re.search(r'<[A-Z]\w*', it['header'])]
        pool = [('a', items_a, it, traits_b) for it in candidates_a if traits_b] + \
               [('b', items_b, it, traits_a) for it in candidates_b if traits_a]
        if not pool:
            return items_a, items_b
        tag, lst, target, other_traits = random.choice(pool)
        trait_name = random.choice(other_traits)['name']
        if not trait_name:
            return items_a, items_b
        m = re.search(r'<([A-Z]\w*)(\s*:\s*[^,<>]+)?([,>])', target['header'])
        if not m:
            return items_a, items_b
        if m.group(2):
            new_header = target['header'][:m.end(2)] + f" + {trait_name}" + target['header'][m.end(2):]
        else:
            new_header = target['header'][:m.end(1)] + f": {trait_name}" + target['header'][m.end(1):]
        new_target = dict(target, header=new_header)
        if target['inner'] is not None:
            new_target['text'] = f"{new_header}{self._brace_sep(new_header)}{{  {self._tag('declaration')}\n{target['inner']}\n}}"
        else:
            # semicolon item — reconstruct from the original text's tail
            tail = target['text'][len(target['header']):]
            new_target['text'] = self._tag_after(new_header + tail, 0, 'declaration')
        new_lst = [new_target if it is target else it for it in lst]
        return (new_lst, items_b) if tag == 'a' else (items_a, new_lst)

    # ------------------------------------------------------------------

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        code_a = parent_a.content
        code_b = parent_b.content
        if self.mut:
            code_a = self.mut.mutate(code_a)
            code_b = self.mut.mutate(code_b)

        uid_a = re.sub(r'[^a-zA-Z0-9_]', '_', parent_a.id)
        uid_b = re.sub(r'[^a-zA-Z0-9_]', '_', parent_b.id)

        # Separate crate-level attrs / use-imports from the rest, same as
        # RustFusionStrategy — these must be hoisted above everything else.
        crate_attrs_a, crate_attrs_b = [], []
        use_lines, body_lines_a, body_lines_b = [], [], []
        for code, body_lines, crate_attrs in ((code_a, body_lines_a, crate_attrs_a),
                                              (code_b, body_lines_b, crate_attrs_b)):
            for line in code.splitlines():
                stripped = line.strip()
                if stripped.startswith("//!"):
                    body_lines.append(line.replace("//!", "//", 1))  # see RustFusionStrategy._process_seed
                elif stripped.startswith("#!"):
                    crate_attrs.append(line)
                elif stripped.startswith("use ") or stripped.startswith("extern crate "):
                    use_lines.append(line)
                elif use_lines and ";" not in use_lines[-1] and "{" in use_lines[-1]:
                    use_lines[-1] += "\n" + line     # multi-line `use a::{ ... };`
                else:
                    body_lines.append(line)
        all_attrs = _rust_merge_attrs(crate_attrs_a, crate_attrs_b)
        all_uses = sorted(set(use_lines))

        # Two `fn main`s is E0428 every time (11% of chained children):
        # the donor's becomes an ordinary function, as the other Rust
        # strategies do.
        text_a = "\n".join(body_lines_a)
        text_b = "\n".join(body_lines_b)
        if re.search(r'\bfn\s+main\s*\(', text_a) and re.search(r'\bfn\s+main\s*\(', text_b):
            new_main = _unique_suffixed(text_a, "main", uid_b)
            text_b = re.sub(r'\bfn\s+main(\s*\()', lambda m: f"fn {new_main}{m.group(1)}", text_b, count=1)
        items_a = self._split_top_level_items(text_a)
        items_b = self._split_top_level_items(text_b)
        # Chained fusion: a donor item the host already contains verbatim
        # (tags stripped) is dropped rather than renamed — the host's copy
        # serves the donor's remaining code just as well.
        host_plain = self._RUST_TAG_RE.sub('', text_a)
        items_b = [it for it in items_b
                   if it['kind'] == 'other'
                   or self._RUST_TAG_RE.sub('', it['text']).strip() not in host_plain]
        items_b = self._rename_collisions(items_a, items_b, uid_b)

        # Apply a random combination of the 4 operations — at least one,
        # since that's the whole point of this strategy.
        ops = [self._op_nest, self._op_supertrait, self._op_impl_graft, self._op_bound_inject]
        applied_any = False
        for op in ops:
            if random.random() < 0.5:
                items_a, items_b = op(items_a, items_b)
                applied_any = True
        if not applied_any:
            items_a, items_b = self._op_nest(items_a, items_b)

        body = "\n".join(it['text'] for it in items_a) + "\n" + "\n".join(it['text'] for it in items_b)

        if not re.search(r'^\s*(?:pub\s+)?(?:async\s+)?fn\s+main\s*\(', body, re.M) \
                or not any(it['kind'] == 'fn' and it.get('name') == 'main' for it in items_a + items_b):
            if not re.search(r'^(?:pub\s+)?fn\s+main\s*\(', body, re.M):
                body += "\nfn main() {}\n"

        parts = []
        if all_attrs:
            parts.append("\n".join(all_attrs))
        if all_uses:
            parts.append("\n".join(all_uses))
        parts.append(body)
        final_content = "\n\n".join(parts)

        return Seed(
            content=final_content,
            metadata={
                "parents":     [parent_a.id, parent_b.id],
                "type":        "rust",
                "description": f"Struct-fused {parent_a.id} + {parent_b.id}",
                "fusion_mode": "struct",
            }
        )


class HaskellFusionStrategy(FusionStrategy):

    # See FusionStrategy._DATAFLOW_KEYWORDS: renaming one of these rewrites
    # every declaration in the file at once, which fails deterministically
    # rather than by chance.
    _DATAFLOW_KEYWORDS = frozenset({
        "module", "where", "import", "data", "newtype", "type", "class",
        "instance", "deriving", "let", "in", "case", "of", "if", "then",
        "else", "do", "return", "main", "IO", "Int", "Integer", "Double",
        "Float", "Bool", "Char", "String", "True", "False", "Maybe", "Just",
        "Nothing", "Either", "Left", "Right", "putStrLn", "print", "show",
    })
    """
    Haskell-Specific Fusion Strategy.

    `self.dataflow_fusion` is the only mode `fuse()`/`fuse_bidirectional()`
    pick (dataflow fusion, below). A second, concurrent-racing mode
    ('state_ab'/'state_ba') is also implemented in `_build_fused_test()`
    but has no caller anymore — kept for reference/reuse, not currently
    wired to any CLI flag or entry point. See HaskellStateFusionStrategy
    below for the actual `--state-fusion` strategy, which is a different
    mechanism entirely: it grafts a donor's continuation into a profiled
    most-complex-state point rather than racing two whole programs
    concurrently.

    - Dataflow fusion ('df_ab'/'df_ba'): a value harvested from the source
      seed is written into a shared top-level CAF (an `unsafePerformIO`'d
      IORef) and spliced into a numeric-literal position in the
      destination seed via `fromInteger`, so the splice type-unifies with
      almost any Num context. Exercises GHC's constant folding, CAF
      sharing, and unsafePerformIO duplication-under-optimization paths.

    - Concurrent-racing mode ('state_ab'/'state_ba', currently unreachable):
      builds a harness where both seeds' entry actions would run
      *concurrently* via forkIO, racing on one shared top-level
      IORef/MVar/TVar cell (kind picked from whichever stateful
      construct, if any, the seeds themselves already use).
      NOTE: projects/haskell/driver.py is compile-only (`ghc -fno-code`,
      never links or runs the program), so today this harness is only
      ever type-checked — it exercises GHC's handling of concurrent-
      looking code (closures captured by forkIO, CAF/unsafePerformIO
      typing, MVar/STM API usage), not actual runtime races. The fused
      program is still shaped for real races (forkIO + shared cell + a
      System.Timeout-bounded join) in case the driver ever switches back
      to executing.

    Both modes: strip module headers, merge imports/pragmas, rename `main`
    to a unique per-seed entry point (synthesizing one if a seed had none),
    rename colliding top-level declarations in B, and wrap each entry
    action in `try` so one seed's ordinary runtime exception doesn't
    prevent the other from running (relevant if the driver ever executes
    fused output; harmless dead code under compile-only fuzzing).
    """

    _HS_KEYWORDS = frozenset({
        'data', 'newtype', 'type', 'class', 'instance', 'where', 'let', 'in',
        'do', 'if', 'then', 'else', 'case', 'of', 'import', 'module',
        'deriving', 'infixl', 'infixr', 'infix', 'foreign', 'default',
        'family', 'forall', 'main', 'True', 'False', 'Nothing', 'Just',
        'Left', 'Right',
    })

    # Typeclass methods / Prelude staples — never rename these even if a
    # seed happens to define a same-named top-level binding, since renaming
    # inside an `instance ... where` block would break the instance.
    _HS_SKIP_RENAME = frozenset({
        'show', 'showsPrec', 'showList', 'read', 'readsPrec',
        'compare', 'max', 'min', 'fmap', 'pure', 'return',
        'mempty', 'mappend', 'toEnum', 'fromEnum', 'succ', 'pred',
        'minBound', 'maxBound', 'foldr', 'foldl', 'foldMap', 'traverse',
        'sequence', 'id', 'const', 'map', 'filter', 'length', 'head',
        'tail', 'init', 'last', 'div', 'mod', 'quot', 'rem', 'negate',
        'abs', 'signum', 'fromInteger', 'toInteger', 'fromRational',
        'toRational',
    })

    # MULTILINE: without it `^` only matched at the very start of the
    # file, so any seed opening with a comment (`-- |`, a licence block)
    # kept its `module X where` and the fused file had two — "parse error
    # on input 'module'" was 25-38% of every strategy's failures.
    _MODULE_HEADER_RE = re.compile(r'^\s*module\s+.*?\bwhere\b[ \t]*\n?', re.DOTALL | re.MULTILINE)
    _IMPORT_LINE_RE = re.compile(r'^\s*import\s+.*$', re.MULTILINE)
    # Only file-header pragmas are hoisted above `module Main where`. An
    # INLINE/UNPACK/SPECIALIZE pragma belongs where it stands, and moved
    # to the top it is a parse error.
    _PRAGMA_RE = re.compile(r'\{-#\s*(?:LANGUAGE|OPTIONS_GHC|OPTIONS)\b.*?#-\}', re.DOTALL)
    _MAIN_DEF_RE = re.compile(r'^main\s*(?:::|=)', re.MULTILINE)
    # The value alternative must not swallow a declaration keyword: with
    # `data Fun = Fun Int` the first branch captured `data` (dropped as a
    # keyword) and the type name never reached the collision set —
    # "Multiple declarations of 'Fun'" was 31% of Haskell's combined
    # failures, every chained donor type coming in twice.
    _TOPLEVEL_RE = re.compile(
        r"^(?:data|newtype|type)\s+(?:family\s+|instance\s+)?([A-Z][A-Za-z0-9_']*)"
        r"|^class\s+(?:.*=>\s*)?([A-Z][A-Za-z0-9_']*)"
        r"|^(?!(?:data|newtype|type|class|instance|import|module|infix[lr]?|deriving|default|foreign|pattern)\b)"
        r"([a-z_][A-Za-z0-9_']*)\s*(?:::|[^=\n]*=)",
        re.MULTILINE,
    )
    _INT_LIT_RE = re.compile(r"(?<![A-Za-z0-9_.'])[0-9]+(?![A-Za-z0-9_.'])")

    # Per-kind templates for the shared mutable cell used by state fusion
    # (and, fixed to 'ioref', by dataflow fusion). Kept generic over
    # IORef/MVar/TVar so `state_handles` metadata can steer which
    # primitive gets exercised.
    _STATE_KIND_INFO = {
        'ioref': {
            'type': 'IORef Integer',
            'create': 'unsafePerformIO (newIORef 0)',
            'write': lambda shared, v: f"writeIORef {shared} ({v})",
            'read': lambda shared: f"readIORef {shared}",
            'import': "import Data.IORef",
        },
        'mvar': {
            'type': 'MVar Integer',
            'create': 'unsafePerformIO (newMVar 0)',
            'write': lambda shared, v: f"modifyMVar_ {shared} (\\_ -> return ({v}))",
            'read': lambda shared: f"readMVar {shared}",
            'import': "import Control.Concurrent.MVar",
        },
        'tvar': {
            'type': 'TVar Integer',
            'create': 'unsafePerformIO (newTVarIO 0)',
            'write': lambda shared, v: f"atomically (writeTVar {shared} ({v}))",
            'read': lambda shared: f"readTVarIO {shared}",
            'import': "import Control.Concurrent.STM",
        },
    }

    _HS_IDENT_RE = re.compile(r"\b[a-z_][A-Za-z0-9_']*\b")

    LANGUAGE = "haskell"

    def __init__(self, project_root="projects/haskell",
                 lightweight: bool = False):
        self.project_root = project_root
        self.mut = HaskellMutator()
        self.dataflow_fusion = True
        self.state_fusion = False
        self.all_fusion = False
        # literal site as before (always type-safe via `fromInteger`),
        # falling back to a random identifier when body has none; 10% of
        # the time, skip straight to substituting a random identifier's
        # occurrences with the raw bridge expression — deliberately risking
        # a type mismatch to stress GHC's type-checker diagnostics. Off by
        # default — behavior is unchanged from before this flag existed
        # (always the type-safe integer-literal splice, or no-op).
        # Dataflow fusion here is already on-the-fly (_harvest_int_literal
        # scans the seed directly, no cached metadata), so this is a no-op
        # for fuse() — it only exists so HaskellStateFusionStrategy (which
        # inherits this __init__) can read self.lightweight.
        self.lightweight = lightweight

    # ------------------------------------------------------------------
    # Seed processing
    # ------------------------------------------------------------------

    _HS_TOP_DEF_RE = re.compile(r"^([a-z_][\w']*)(?:\s+[\w'()\[\],_]+)*\s*(?:=(?!=)|::|\|)", re.M)

    def _visible_dataflow_names(self, code: str):
        """Top-level bindings (column 0, `name args = ...` / `name ::`):
        what another top-level definition can refer to; a `where`/`let`
        local is not ("Variable not in scope")."""
        # The entry action (`main`, renamed `fflMain_<uid>` by
        # _process_seed) is IO () and never a dataflow target; counting
        # it made a main-only seed look like it had a donor name.
        return {n for n in self._HS_TOP_DEF_RE.findall(code)
                if n not in self._HS_KEYWORDS and not n.startswith("fflMain_")}

    # Top-level type signatures: `name :: Type` at column 0.
    _HS_SIG_RE = re.compile(r"^([a-z_][\w']*)\s*::\s*(.+?)\s*$", re.M)
    _TYPED_RENAME_SHARE = 0.9

    def _filter_dataflow_names(self, code: str, names):
        """Values only: a capitalised name is a constructor, type or class
        (`Show` drawn as a value: "Data constructor out of scope"), and the
        generated `fflMain_<uid>` entry actions have type IO () and never
        fit an expression slot."""
        return [n for n in names if n and n[0].islower() and not n.startswith("fflMain_")]

    def _dataflow_replace(self, code: str, old: str, new: str, allow_head: bool = False) -> str:
        """Rename *uses* of `old`, never its definition or signature line
        (both start at column 0 in Haskell): renaming the binding without
        its signature is "type signature lacks an accompanying binding" by
        construction, the largest dataflow failure class. A name with no
        use sites is left untouched. `allow_head`: the typed branches pass
        it when both names are functions of the same arity -- redirecting
        `old x y` to `new x y` is then a real call edge."""
        def _is_use(mm):
            ls = code.rfind('\n', 0, mm.start()) + 1
            before = code[ls:mm.start()]
            after = code[mm.end():code.find('\n', mm.end()) if code.find('\n', mm.end()) != -1 else len(code)]
            if '--' in before or '{-#' in before:
                return False                # comment / pragma (`{-# NOINLINE x #-}`)
            if before.endswith('`') and code[mm.end():mm.end() + 1] == '`':
                return False                # infix application head (x `seq` y)
            if re.match(r'\s*(?:[\w\'\s(),_\[\]]*?)::', after):
                return False                                   # signature
            # Type-level positions: a `type`/`data`/`class`/`instance`
            # line, an annotation after `::`/`forall`, or the continuation
            # of a multi-line signature (previous line ends in `->`, `=>`
            # or `::`) -- a value name there is "Not in scope: type
            # variable" (4% of the dataflow failures).
            if re.match(r'(?:type|data|newtype|class|instance|deriving|pattern)\b', before.lstrip()):
                return False
            if '::' in before or re.search(r'\bforall\b', before):
                return False
            if not before.strip():
                prev = code[:ls].rstrip()
                prev_line = prev[prev.rfind('\n') + 1:].strip()
                if prev_line.endswith(('->', '=>', '::')):
                    return False
                if prev_line.endswith('.') and re.search(r'\bforall\b', code[max(0, ls - 400):ls]):
                    return False                               # `forall a b.` continuation
            head = before.strip()
            # Equation head at any depth (`f a b =`, `let loop a b =`,
            # `where go x =`), a bind (`x <- act`) or a guard head: the
            # occurrence is the function or one of its argument patterns.
            if (re.match(r"^(?:(?:let|where)\s+)?[\w'()\[\],_@:\s]*$", head)
                    and re.match(r'(?:\s+[\w\'()\[\],_@:]+)*\s*(?:=(?!=)|\||<-)', after)):
                return False
            # Case-alternative or lambda pattern (`Left e ->`, `\e ->`):
            # renaming the binder leaves its body's uses unbound
            # ("Variable not in scope: e :: SomeException").
            if (re.match(r'(?:\s+[\w\'()\[\],_@]+)*\s*->', after)
                    and re.match(r'^[\\\w\'()\[\],_@:\s]*$', head)):
                return False
            # Applied to an argument (`old x`, `old (y)`): the head of an
            # application is a function use; a value put there is
            # "Couldn't match expected type" (29% of the dataflow failures).
            if (not allow_head and re.match(r'[ \t]+(?:[a-z_(\[\d"\'][\w\'"]*|\(|\[)', after)
                    and not re.match(r'[ \t]+(?:`|[-+*/<>=!&|.$]|::|then|else|of|in|where|do\b)', after)):
                return False
            return True

        uses = [mm for mm in re.finditer(rf'(?<![\w\'])' + re.escape(old) + r'(?![\w\'])', code)
                if _is_use(mm)]
        if not uses:
            # Only a definition and its signature: renaming those makes a
            # duplicate of A's binding, never an edge. Leave B alone.
            return code
        k = min(pick_occurrence_count(), len(uses))
        original = code
        for mm in sorted(random.sample(uses, k), key=lambda x: x.start(), reverse=True):
            code = code[:mm.start()] + new + code[mm.end():]
        return self._realign_layout(original, code)

    # Only the dataflow strategy is gated; the state/declaration
    # subclasses set this to False (same pattern as Swift/WGSL).
    _GATE_ON_VISIBLE = True
    _UNGATED_SHARE = 0.1

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """A dataflow rename needs a top-level binding to donate on at
        least one side; two main-only seeds (the LLM-translated corpus)
        have none, and every draw was "Variable not in scope". Such pairs
        go to state/declaration fusion, with a 10% allowance kept for the
        error paths."""
        if not self._GATE_ON_VISIBLE:
            return super().is_viable_pair(parent_a, parent_b)
        if (self._visible_dataflow_names(parent_a.content or "")
                or self._visible_dataflow_names(parent_b.content or "")):
            return True
        return random.random() < self._UNGATED_SHARE

    def rename_across(self, code_a: str, code_b: str, names_a=None, names_b=None):
        """Dataflow rename with the type signatures in view: when A and B
        both give `name :: T` for candidates with the *same* T, prefer
        that pair — the renamed use then type-checks, and the edge is a
        real value flow rather than an immediate type error (the partial
        rename of a binding without its signature was most of Haskell's
        dataflow failures). 10% of the draws keep the untyped choice."""
        names_a = self._filter_dataflow_names(code_a, names_a or self._dataflow_names(code_a))
        names_b = self._filter_dataflow_names(code_b, names_b or self._dataflow_names(code_b))
        # The co-occurrence group of A is every token on a line, imported
        # library functions included (`readIORef`, `hSetBuffering`, `try`:
        # "applied to too few arguments" / "Couldn't match expected type",
        # 15% of the dataflow failures). When the group holds none of A's
        # own top-level bindings, draw from those bindings instead -- the
        # base class's visible-name preference has nothing to prefer
        # otherwise. 5% of the draws keep the raw group (error paths).
        visible = self._visible_dataflow_names(code_a)
        if not visible:
            # A has no top-level binding of its own (the LLM-translated
            # seeds keep everything inside `main`): any name it donates
            # is a `let`/`where` local, out of scope beside B ("Variable
            # not in scope", 39% of the dataflow failures). Donate in the
            # other direction when B has one -- the edge then runs from
            # B's binding into A's use, which is just as much a fusion.
            # 10% of such draws keep the raw pool for the error paths.
            if self._visible_dataflow_names(code_b):
                if random.random() < self._VISIBLE_RENAME_SHARE:
                    new_b, new_a = self.rename_across(code_b, code_a, names_b, names_a)
                    return new_a, new_b
            elif random.random() < self._VISIBLE_RENAME_SHARE:
                return code_a, code_b     # neither side has a legal donor: no edge to make
        elif not any(n in visible for n in names_a) and random.random() < self._VISIBLE_RENAME_SHARE:
            names_a = self._filter_dataflow_names(code_a, sorted(visible)) or names_a
        # B candidates must be *used* somewhere (a bare definition gives
        # nothing to rewire).
        used_b = [n for n in names_b if self._dataflow_replace(code_b, n, n + "_probe") != code_b]
        names_b = used_b or names_b
        sig_a = {k: re.sub(r'\s+', ' ', v) for k, v in self._HS_SIG_RE.findall(code_a)}
        sig_b = {k: re.sub(r'\s+', ' ', v) for k, v in self._HS_SIG_RE.findall(code_b)}
        # Signed top-level names on both sides (not only the group's
        # names, which are mostly locals without a signature: the
        # identical-signature path fired for 0 of 167 renames).
        signed_b = [n for n in sig_b if n in set(names_b) or self._dataflow_replace(code_b, n, n + "_probe", allow_head=True) != code_b]
        signed_a = sorted(set(names_a) | (set(sig_a) & set(visible or [])))
        pairs = [(a, b) for a in signed_a for b in signed_b
                 if a != b and a in sig_a and b in sig_b and sig_a[a] == sig_b[b]]
        if pairs and random.random() < self._TYPED_RENAME_SHARE:
            random.shuffle(pairs)
            for var_a, var_b in pairs[:6]:
                renamed = self._dataflow_replace(code_b, var_b, var_a, allow_head=True)
                if renamed != code_b:
                    return code_a, self._tag_renamed_lines(code_b, renamed)
        # No identical signatures: at least keep the *kind* -- a function
        # (`->` in its signature) for a function, a value for a value. A
        # function dropped into `print x` / `show x` is "No instance for
        # Show (a -> b)" (12% of the dataflow failures); the untyped draw
        # stays for names without a signature.
        def _is_fn(name, sig, code):
            if sig is not None:
                return bool(re.search(r'->', re.sub(r'\([^()]*\)|\[[^\[\]]*\]', '', sig)))
            # No signature: a definition head with argument patterns
            # (`name x y = ...`) is a function, `name = ...` a value; an
            # imported name (no definition at all) stays unknown.
            m = re.search(r'^' + re.escape(name) + r'([^\n=]*?)=(?!=)\s*([^\n]*)', code, re.M)
            if not m:
                return None
            if m.group(1).strip():
                return True
            # A value: its literal kind when it has one (`x = 3`, `s = "a"`,
            # `xs = [..]`), so 3 pairs with 3 and "a" with "b".
            init = m.group(2).strip()
            if re.match(r'^-?\d+$', init):
                return 'num'
            if re.match(r'^-?\d+\.\d+', init):
                return 'frac'
            if init.startswith('"'):
                return 'str'
            if init.startswith('['):
                return 'list'
            if init in ('True', 'False'):
                return 'bool'
            return False
        # Pools for the kinded stage: the group names (measured: widening
        # them to every top-level binding of A and every used name of B
        # took dataflow 21.6/18.9 -> 15.6/15.8 (r08m/r08n) -- the extra
        # pairs were mostly locals of B whose kind the head heuristic
        # misreads).
        # Plus B's signed top-level names: their kind comes from the
        # signature, which is reliable (the reverted widening added
        # locals whose kind the head heuristic misreads).
        pool_a = list(dict.fromkeys(list(names_a) + [n for n in signed_a if n in sig_a]))
        pool_b = list(dict.fromkeys(list(names_b) + signed_b))
        kind_a = {a: _is_fn(a, sig_a.get(a), code_a) for a in pool_a}
        kind_b = {b: _is_fn(b, sig_b.get(b), code_b) for b in pool_b}
        kinded = [(a, b) for a in pool_a for b in pool_b
                  if a != b and kind_a[a] is not None and kind_a[a] == kind_b[b]]
        def _arity(sig):
            return len(re.findall(r'->', re.sub(r'\([^()]*\)|\[[^\[\]]*\]', '', sig or '')))
        if kinded and random.random() < self._TYPED_RENAME_SHARE:
            random.shuffle(kinded)
            for var_a, var_b in kinded[:6]:
                # Two functions of the same arity: the call itself may be
                # redirected (`f x y` -> `g x y`).
                both_fn = (kind_a[var_a] is True and var_a in sig_a and var_b in sig_b
                           and _arity(sig_a[var_a]) == _arity(sig_b[var_b]))
                renamed = self._dataflow_replace(code_b, var_b, var_a, allow_head=both_fn)
                if renamed != code_b:
                    return code_a, self._tag_renamed_lines(code_b, renamed)
        return super().rename_across(code_a, code_b, names_a, names_b)


    # A layout keyword with the block's first item on the same line: the
    # block's indentation is the column of that item, so any rename that
    # changes the length of the text before it (`main = do print foo` ->
    # `fflMain_<uid> = do print foo`) moves the column while the block's
    # remaining lines stay put -- "Unexpected do block in function
    # application" / parse errors on every one-line-`do` main (3% of the
    # dataflow failures, the seeds' commonest `main` shape after `main = do`).
    _HS_LAYOUT_OPEN_RE = re.compile(r'(?<![\w\'])(?:do|mdo|where|let|of)[ \t]+(?=\S)|\\case[ \t]+(?=\S)')

    @classmethod
    def _realign_layout(cls, before: str, after: str) -> str:
        """`after` is `before` with some same-line-count substitutions;
        shift the continuation lines of every layout block opened on a
        changed line by the amount its first item moved."""
        old_lines = before.split('\n')
        new_lines = after.split('\n')
        if len(old_lines) != len(new_lines):
            return after
        i = 0
        while i < len(new_lines):
            old, new = old_lines[i], new_lines[i]
            if old != new:
                mo = cls._HS_LAYOUT_OPEN_RE.search(old)
                mn = cls._HS_LAYOUT_OPEN_RE.search(new)
                delta = (mn.end() - mo.end()) if (mo and mn) else 0
                head = len(new) - len(new.lstrip())
                if delta:
                    j = i + 1
                    while j < len(new_lines):
                        ln = new_lines[j]
                        if not ln.strip():
                            j += 1
                            continue
                        ind = len(ln) - len(ln.lstrip())
                        if ind <= head:
                            break
                        if delta > 0:
                            new_lines[j] = ' ' * delta + ln
                        else:
                            new_lines[j] = ln[min(-delta, ind - head - 1):]
                        j += 1
                    i = j
                    continue
            i += 1
        return '\n'.join(new_lines)

    def _process_seed(self, code: str, uid: str) -> dict:
        pragmas = [p.strip() for p in self._PRAGMA_RE.findall(code)]
        code = self._PRAGMA_RE.sub('', code)
        code = self._MODULE_HEADER_RE.sub('', code, count=1)

        imports = [ln.strip() for ln in self._IMPORT_LINE_RE.findall(code)]
        code = self._IMPORT_LINE_RE.sub('', code)

        had_main = bool(self._MAIN_DEF_RE.search(code))
        main_name = f"fflMain_{uid}"
        code = self._realign_layout(code, re.sub(r'\bmain\b', main_name, code))

        toplevel = set()
        for m in self._TOPLEVEL_RE.finditer(code):
            name = m.group(1) or m.group(2) or m.group(3)
            if name:
                toplevel.add(name)
        toplevel -= self._HS_KEYWORDS
        toplevel.discard(main_name)

        return {
            "pragmas": pragmas,
            "imports": imports,
            "body": code.strip(),
            "had_main": had_main,
            "main_name": main_name,
            "toplevel_names": toplevel,
        }

    _HS_TAG_RE = re.compile(r"\s*--\s*\w+ fusion\s*$", re.M)
    _HS_DECL_HEAD_RE = re.compile(r"^(?:data|newtype)\s+(?:instance\s+)?([A-Z][\w']*)[^\n]*", re.M)

    def _hs_top_blocks(self, body: str):
        """(start, end) of each top-level block: a column-0 line plus its
        indented continuation lines."""
        spans, start, pos = [], None, 0
        for line in body.splitlines(keepends=True):
            if line.strip() and not line[:1].isspace():
                if start is not None:
                    spans.append((start, pos))
                start = pos
            pos += len(line)
        if start is not None:
            spans.append((start, pos))
        return spans

    def _drop_verbatim_hs_blocks(self, host_body: str, body_b: str) -> str:
        """Chained fusion: a donor block the host already holds verbatim
        (tags stripped) is dropped instead of renamed — renaming the type
        left its constructors and record fields duplicated ("Multiple
        declarations of 'Red'", 38 of 191 combined failures)."""
        dropped = set()
        if not host_body:
            return body_b, dropped
        host = self._HS_TAG_RE.sub('', host_body)
        out, cut = [], 0
        for a, b in self._hs_top_blocks(body_b):
            text = self._HS_TAG_RE.sub('', body_b[a:b]).strip()
            if len(text) >= 12 and re.match(r"(?:data|newtype|type|class|instance)\b", text) and text in host:
                out.append(body_b[cut:a])
                cut = b
                m = re.match(r"(?:data|newtype|type|class)\s+(?:family\s+|instance\s+)?(?:.*=>\s*)?([A-Z][\w']*)", text)
                if m:
                    dropped.add(m.group(1))
                    dropped |= self._hs_type_members(text + "\n", m.group(1))
        out.append(body_b[cut:])
        return "".join(out), dropped

    def _hs_type_members(self, body: str, type_name: str):
        """Constructors and record fields declared by `data/newtype
        type_name` in `body`."""
        members = set()
        for a, b in self._hs_top_blocks(body):
            block = body[a:b]
            m = self._HS_DECL_HEAD_RE.match(block)
            if not m or m.group(1) != type_name or '=' not in block:
                continue
            rhs = block.split('=', 1)[1]
            rhs = re.sub(r"\bderiving\b.*", "", rhs, flags=re.S)
            for con in re.finditer(r"(?:^|\||=)\s*([A-Z][\w']*)", rhs):
                members.add(con.group(1))
            for fld in re.finditer(r"(?:\{|,)\s*([a-z_][\w']*)\s*::", rhs):
                members.add(fld.group(1))
        return members

    def _rename_collisions(self, names_a: set, body_b: str, names_b: set, uid_b: str,
                           host_body: str = "") -> str:
        body_b, dropped = self._drop_verbatim_hs_blocks(host_body, body_b)
        # A dropped block's names now mean the host's copy: renaming B's
        # remaining uses of them would point at nothing ("Not in scope:
        # type constructor", 29 of 198 after the first version of this).
        collisions = (names_b & names_a) - self._HS_SKIP_RENAME - self._HS_KEYWORDS - dropped
        # A colliding type drags its constructors and record fields along
        # when the host declares the same ones (`data Color = Red | Blue`
        # in both seeds: renaming `Color` alone leaves two `Red`s).
        for t in [c for c in collisions if c[:1].isupper()]:
            for mem in self._hs_type_members(body_b, t):
                if host_body and re.search(r"(?<![\w'])" + re.escape(mem) + r"(?![\w'])", host_body):
                    collisions.add(mem)
        collisions -= self._HS_SKIP_RENAME | self._HS_KEYWORDS | dropped
        if not collisions:
            return body_b
        uid_safe = re.sub(r'[^a-zA-Z0-9]', '_', uid_b)
        for name in sorted(collisions, key=len, reverse=True):
            # Chained fusion feeds the same donor in again: `foo_b<uid>` is
            # then already a host name, so the suffix must be new there too.
            new = f"{name}_b{uid_safe}"
            k = 2
            while host_body and re.search(r'\b' + re.escape(new) + r'\b', host_body):
                new = f"{name}_b{uid_safe}{k}"
                k += 1
            body_b = re.sub(r'\b' + re.escape(name) + r'\b', new, body_b)
        return self._rename_operator_collisions(host_body, body_b)

    # Top-level operator definitions: `(.~) :: ...`, `(.~) a b = ...` and
    # the infix form `a .~ b = ...`. Identifier-based collision renaming
    # cannot see them ("Multiple declarations of `.~`", 3 of 36 in the
    # combined-mode sample).
    _HS_OP_CHARS = r"!#$%&*+./<=>?@\\^|\-~:"
    _HS_OP_DEF_RE = re.compile(r"^(?:\(([" + _HS_OP_CHARS + r"]+)\)\s*(?:::|[\w'\s]*=(?!=))"
                               r"|[a-z_][\w']*\s+([" + _HS_OP_CHARS + r"]+)\s+[a-z_][\w']*\s*=(?!=))", re.M)
    _HS_RESERVED_OPS = {"=", "|", "->", "<-", "::", "=>", "..", "@", "~", "\\", "-", "!"}

    @classmethod
    def _hs_top_operators(cls, body: str) -> set:
        ops = set()
        for m in cls._HS_OP_DEF_RE.finditer(body):
            op = m.group(1) or m.group(2)
            if op and op not in cls._HS_RESERVED_OPS and not op.startswith("--"):
                ops.add(op)
        return ops

    @classmethod
    def _rename_operator_collisions(cls, host_body: str, body_b: str) -> str:
        if not host_body:
            return body_b
        shared = cls._hs_top_operators(host_body) & cls._hs_top_operators(body_b)
        for op in sorted(shared, key=len, reverse=True):
            bound = r"(?<![" + cls._HS_OP_CHARS + r"])" + re.escape(op) + r"(?![" + cls._HS_OP_CHARS + r"])"
            k = 1
            while True:
                new = op + ("~" if op[-1] != "~" else "+") * k
                if new not in host_body and new not in body_b:
                    break
                k += 1
            body_b = re.sub(bound, new, body_b)
        return body_b

    def _uniquify_main(self, host_body: str, proc: dict) -> None:
        """Give the donor's `fflMain_<uid>` a new name when the host (a
        child of an earlier fusion with the same donor) has it already."""
        name = proc['main_name']
        if not re.search(r'\b' + re.escape(name) + r'\b', host_body):
            return
        k = 2
        while re.search(r'\b' + re.escape(f"{name}_{k}") + r'\b', host_body):
            k += 1
        proc['body'] = self._realign_layout(
            proc['body'], re.sub(r'\b' + re.escape(name) + r'\b', f"{name}_{k}", proc['body']))
        proc['main_name'] = f"{name}_{k}"

    def _build_entry_action(self, name: str, had_main: bool, nullary_bindings: list) -> str:
        """
        Return an extra top-level decl (possibly empty) providing
        `name :: IO ()`. If the seed already declared `main`, it was
        already renamed to `name` by _process_seed and nothing more is
        needed. Otherwise synthesize a small IO action that forces one of
        the seed's pure top-level bindings (if any) through `show`, so GHC
        still exercises the seed's declarations even without an original
        `main`.
        """
        if had_main:
            return ""
        if nullary_bindings:
            probe = random.choice(nullary_bindings)
            return (
                f"{name} :: IO ()\n"
                f"{name} = do\n"
                f"  r <- try (evaluate (length (show ({probe})))) :: IO (Either SomeException Int)\n"
                f"  case r of\n"
                f"    Left e -> putStrLn (\"probe error: \" ++ show (e :: SomeException))\n"
                f"    Right n -> putStrLn (\"probe len: \" ++ show n)\n"
            )
        return f"{name} :: IO ()\n{name} = return ()\n"

    # ------------------------------------------------------------------
    # Bridge helpers
    # ------------------------------------------------------------------

    def _harvest_int_literal(self, body: str, default: str = "1") -> str:
        matches = self._INT_LIT_RE.findall(body)
        return random.choice(matches) if matches else default


    def _pick_shared_kind(self, meta_a: dict, meta_b: dict) -> str:
        for meta in (meta_a, meta_b):
            handles = meta.get('state_handles') or []
            if handles:
                return handles[0].get('kind', 'ioref')
        return random.choice(['ioref', 'mvar', 'tvar'])

    # ------------------------------------------------------------------
    # Fusion build
    # ------------------------------------------------------------------

    def _build_fused_test(self, parent_a: Seed, parent_b: Seed, mode: str) -> Seed:
        code_a, code_b = parent_a.content, parent_b.content
        meta_a, meta_b = parent_a.metadata, parent_b.metadata

        if self.mut:
            code_a = self.mut.mutate(code_a)
            code_b = self.mut.mutate(code_b)

        uid_a = re.sub(r'[^a-zA-Z0-9]', '_', str(parent_a.id))
        uid_b = re.sub(r'[^a-zA-Z0-9]', '_', str(parent_b.id))

        proc_a = self._process_seed(code_a, uid_a)
        proc_b = self._process_seed(code_b, uid_b)

        body_a = proc_a['body']
        self._uniquify_main(body_a, proc_b)
        self._uniquify_main(proc_b['body'], proc_a)
        body_a = proc_a['body']
        body_b = self._rename_collisions(proc_a['toplevel_names'], proc_b['body'], proc_b['toplevel_names'], uid_b,
                                         host_body=body_a)

        entry_a = self._build_entry_action(proc_a['main_name'], proc_a['had_main'], meta_a.get('nullary_bindings', []))
        entry_b = self._build_entry_action(proc_b['main_name'], proc_b['had_main'], meta_b.get('nullary_bindings', []))

        pragmas = sorted(set(proc_a['pragmas']) | set(proc_b['pragmas']))
        seed_imports = sorted(set(proc_a['imports']) | set(proc_b['imports']))
        base_imports = ["import Control.Exception (SomeException, evaluate, try)"]

        is_state = mode.startswith('state_')
        src_first = mode.endswith('_ab')  # True: A is the bridge/state "source"

        src_body, dst_body = (body_a, body_b) if src_first else (body_b, body_a)
        src_name = proc_a['main_name'] if src_first else proc_b['main_name']
        dst_name = proc_b['main_name'] if src_first else proc_a['main_name']
        meta_src = meta_a if src_first else meta_b

        if is_state:
            base_imports += [
                "import Control.Concurrent (forkIO)",
                "import Control.Concurrent.MVar (newEmptyMVar, putMVar, takeMVar)",
                "import System.Timeout (timeout)",
                "import System.IO.Unsafe (unsafePerformIO)",
            ]
            kind = self._pick_shared_kind(meta_a, meta_b)
            info = self._STATE_KIND_INFO[kind]
            base_imports.append(info['import'])

            shared = f"fflShared_{uid_a}_{uid_b}"
            shared_decl = (
                f"{{-# NOINLINE {shared} #-}}\n"
                f"{shared} :: {info['type']}\n"
                f"{shared} = {info['create']}\n"
            )
            seed_val = self._harvest_int_literal(src_body)
            dst_lit = self._harvest_int_literal(dst_body, seed_val)
            write_src = info['write'](shared, seed_val)
            read_expr = info['read'](shared)

            main_body = (
                "main :: IO ()\n"
                "main = do\n"
                f"  {write_src}\n"
                "  doneA <- newEmptyMVar\n"
                "  doneB <- newEmptyMVar\n"
                "  _ <- forkIO (do\n"
                f"    _ <- (try ({src_name}) :: IO (Either SomeException ()))\n"
                "    putMVar doneA ())\n"
                "  _ <- forkIO (do\n"
                f"    v <- {read_expr}\n"
                f"    {info['write'](shared, f'v + ({dst_lit})')}\n"
                f"    _ <- (try ({dst_name}) :: IO (Either SomeException ()))\n"
                "    putMVar doneB ())\n"
                "  _ <- timeout (3 * 1000000) (takeMVar doneA)\n"
                "  _ <- timeout (3 * 1000000) (takeMVar doneB)\n"
                f"  finalVal <- {read_expr}\n"
                "  putStrLn (\"FFL shared state final: \" ++ show finalVal)\n"
            )
        else:
            # Dataflow fusion: rename a name in the destination body to one
            # from the source body. Both bodies land in the same `module
            # Main`, so a top-level name from the source really is in scope
            # at the destination's use site — when the types line up the
            # value crosses; when they do not, GHC rejects it, which drives
            # type checking and error recovery instead.
            #
            # This replaced a shared `IORef Integer` written before the two
            # seeds ran and read back through `unsafePerformIO` spliced
            # into a pure expression position. That construction was the
            # Haskell spelling of the bridge variable every other language
            # also had; all of them are gone (see
            # FusionStrategy.rename_across).
            shared_decl = ""
            before = (src_body, dst_body)
            src_body, dst_body = self.rename_across(src_body, dst_body)
            if (src_body, dst_body) == before:
                # No legal donor on either side (main-only seeds): the
                # child is the plain combination, reported as such so the
                # measurement does not count it as a fused program.
                mode = mode.replace('df_', 'df_none_', 1) if mode.startswith('df_') else f"{mode}_none"
            if src_first:
                body_a, body_b = src_body, dst_body
            else:
                body_a, body_b = dst_body, src_body

            main_body = (
                "main :: IO ()\n"
                "main = do\n"
                f"  r1 <- (try ({src_name}) :: IO (Either SomeException ()))\n"
                "  case r1 of\n"
                "    Left e -> putStrLn (\"A: \" ++ show (e :: SomeException))\n"
                "    Right _ -> return ()\n"
                f"  r2 <- (try ({dst_name}) :: IO (Either SomeException ()))\n"
                "  case r2 of\n"
                "    Left e -> putStrLn (\"B: \" ++ show (e :: SomeException))\n"
                "    Right _ -> return ()\n"
            )

        all_imports = sorted(set(base_imports) | set(seed_imports))

        sections = ["module Main where"]
        if pragmas:
            # LANGUAGE pragmas must appear before the module header.
            sections.insert(0, "\n".join(pragmas))
        sections.append("\n".join(all_imports))
        sections.append(shared_decl)
        sections.append(f"-- === Seed A: {parent_a.id} ===\n{body_a}")
        if entry_a:
            sections.append(entry_a)
        sections.append(f"-- === Seed B: {parent_b.id} ===\n{body_b}")
        if entry_b:
            sections.append(entry_b)
        sections.append(main_body)

        final_content = "\n\n".join(s for s in sections if s.strip())

        return Seed(
            content=final_content,
            metadata={
                "parents": [parent_a.id, parent_b.id],
                "type": "haskell",
                "mode": mode,
                "description": f"Fused {parent_a.id} + {parent_b.id} ({mode})",
            },
        )

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        if self.state_fusion:
            mode = random.choice(['state_ab', 'state_ba'])
        else:
            mode = random.choice(['df_ab', 'df_ba'])
        return self._build_fused_test(parent_a, parent_b, mode)

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        """Produce both A->B and B->A variants for the active fusion kind."""
        if self.state_fusion:
            return [
                self._build_fused_test(parent_a, parent_b, 'state_ab'),
                self._build_fused_test(parent_a, parent_b, 'state_ba'),
            ]
        return [
            self._build_fused_test(parent_a, parent_b, 'df_ab'),
            self._build_fused_test(parent_a, parent_b, 'df_ba'),
        ]


class HaskellStateFusionStrategy(HaskellFusionStrategy):
    """
    State fusion for Haskell using core/state_analysis.py's profiled
    splice points (`hClose`, `fromIntegral`, a `catch`/`throw`
    boundary), distinct from HaskellFusionStrategy's own 'state_ab'/
    'state_ba' modes (a *concurrent* forkIO race on a shared cell — see
    that class's docstring). This strategy instead grafts the donor's
    continuation directly into the host's body as text, at the host's
    splice point, then runs the fused single action —
    structurally closer to how the other languages' state fusion works.

    Splice-point selection: unlike the other languages (a live-
    variable-count analysis, see core/state_analysis.py), Haskell always
    just picks any random line — pattern-bound names (function arguments,
    case alternatives, do-binds) are Haskell's real equivalent of "many
    variables," but its layout-based scoping (where/let-in/do blocks
    scoped by indentation, not braces) makes tracking where those go out
    of scope too unreliable to be worth it, so this doesn't try; it's
    independent of --pre-analysis (no richer analysis to fall back to
    here regardless of the flag).

    CAVEAT: this is the least-verified of the state-fusion strategies —
    no local `ghc` was available to check the grafted output against
    Haskell's indentation-sensitive layout rule (unlike Clang, which was
    checked against real g++). It's built on the same reindent-to-host-
    column mechanism that's structurally sound for Python's layout rule,
    but Haskell's layout algorithm has more edge cases (e.g. `where`
    clauses, multi-equation function definitions) that a donor
    continuation could still trip. Also, projects/haskell/driver.py is
    compile-only (`ghc -fno-code`), so even a successful run here only
    exercises the type-checker, not actual execution.
    """
    _GATE_ON_VISIBLE = False


    #: Haskell's layout-based scoping doesn't fit the live-variable model,
    #: so its splice point is a uniformly random line regardless of
    #: --pre-analysis (see the class docstring).
    STATE_FORCE_LIGHTWEIGHT = True

    def _state_prepare(self, host: Seed, donor: Seed):
        host_code, donor_code = host.content, donor.content
        if self.mut:
            host_code = self.mut.mutate(host_code)
            donor_code = self.mut.mutate(donor_code)

        uid_host = re.sub(r'[^a-zA-Z0-9]', '_', str(host.id))
        uid_donor = re.sub(r'[^a-zA-Z0-9]', '_', str(donor.id))
        proc_host = self._process_seed(host_code, uid_host)
        proc_donor = self._process_seed(donor_code, uid_donor)

        body_host = proc_host['body']
        self._uniquify_main(body_host, proc_donor)
        # A main-less seed's synthesized `fflMain_<uid>` entry lives in
        # the child; when that seed comes back as the *host* of a later
        # step its entry is synthesized again under the same name.
        self._uniquify_main(proc_donor['body'], proc_host)
        body_host = proc_host['body']
        body_donor = self._rename_collisions(proc_host['toplevel_names'], proc_donor['body'],
                                             proc_donor['toplevel_names'], uid_donor,
                                             host_body=body_host)
        context = {
            "pragmas": sorted(set(proc_host['pragmas']) | set(proc_donor['pragmas'])),
            "imports": sorted({"import Control.Exception (SomeException, evaluate, try)"}
                              | set(proc_host['imports']) | set(proc_donor['imports'])),
            "entry": self._build_entry_action(proc_host['main_name'], proc_host['had_main'],
                                              host.metadata.get('nullary_bindings', [])),
            "main_name": proc_host['main_name'],
        }
        return body_host, body_donor, context

    def _state_assemble(self, context, fused_body, host, donor, direction, host_point):
        main_body = (
            "main :: IO ()\n"
            "main = do\n"
            f"  r <- (try ({context['main_name']}) :: IO (Either SomeException ()))\n"
            "  case r of\n"
            "    Left e -> putStrLn (\"error: \" ++ show (e :: SomeException))\n"
            "    Right _ -> return ()\n"
        )
        sections = ["module Main where"]
        if context["pragmas"]:
            sections.insert(0, "\n".join(context["pragmas"]))
        sections.append("\n".join(context["imports"]))
        sections.append(f"-- === State-fused: host {host.id} <- donor {donor.id} "
                        f"({host_point.category}) ===\n{fused_body}")
        if context["entry"]:
            sections.append(context["entry"])
        sections.append(main_body)
        return "\n\n".join(sec for sec in sections if sec.strip())

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_state_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [
            self._build_state_fused(parent_a, parent_b, "ab"),
            self._build_state_fused(parent_b, parent_a, "ba"),
        ]


class HaskellDeclarationFusionStrategy(HaskellFusionStrategy):
    """
    Declaration fusion for Haskell: injects a donor-declared typeclass as
    an extra superclass constraint on a host typeclass
    (`class Foo a where` -> `class DonorClass a => Foo a where`) — the
    Haskell analogue of Rust's supertrait injection. GHC's instance
    resolution and superclass-satisfaction checking is a purely static,
    declare-time process (no call needed): a class with an unsatisfiable
    or self-referential superclass context fails to even be accepted,
    independent of whether anything ever uses it.
    """
    _GATE_ON_VISIBLE = False


    _HS_CLASS_HEADER_RE = re.compile(
        r'^(?P<indent>[ \t]*)class\s+'
        r'(?P<ctx>\([^)]*\)\s*=>\s*)?'
        r'(?P<name>[A-Za-z_]\w*)\s+(?P<tyvar>[a-z]\w*)\b'
        r'[^\n]*?\bwhere\b',
        re.MULTILINE,
    )

    def _inject_superclass(self, code: str, donor_class_name: str):
        matches = list(self._HS_CLASS_HEADER_RE.finditer(code))
        if not matches:
            return code, False
        m = random.choice(matches)
        tyvar = m.group('tyvar')
        if m.group('ctx'):
            ctx = m.group('ctx')
            close_paren = ctx.rfind(')')
            if close_paren == -1:
                return code, False
            new_ctx = ctx[:close_paren] + f", {donor_class_name} {tyvar}" + ctx[close_paren:]
            new_code = code[:m.start('ctx')] + new_ctx + code[m.end('ctx'):]
        else:
            insert_pos = m.start('name')
            new_code = code[:insert_pos] + f"{donor_class_name} {tyvar} => " + code[insert_pos:]
        new_code = self._tag_after(new_code, m.start(), 'declaration')
        return new_code, True

    # `data T a b = ...` / `newtype T = ...` at column 0.
    _HS_DATA_RE = re.compile(r'^(?:data|newtype)\s+([A-Z]\w*)((?:\s+[a-z]\w*)*)\s*(?:=|where|$)', re.M)

    def _derive_donor_class(self, code: str, donor_class_name: str):
        """Second injection slot: a host `data`/`newtype` type gets a
        standalone `deriving anyclass instance DonorClass (T a ..)` — the
        host type now has to satisfy the donor class's superclasses and
        kind, which GHC checks at declaration time (DeriveAnyClass,
        DerivingStrategies and StandaloneDeriving pragmas are added by the
        caller)."""
        types = list(self._HS_DATA_RE.finditer(code))
        if not types:
            return code, False
        m = random.choice(types)
        head = m.group(1) + m.group(2).rstrip()
        inst = f"({head})" if m.group(2).strip() else head
        line = f"deriving anyclass instance {donor_class_name} {inst}  {self._tag('declaration')}"
        return code.rstrip("\n") + "\n" + line + "\n", True

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """One seed must declare a typeclass (the donor); the other must
        have a slot for it — a class header that receives the superclass
        constraint, or a `data`/`newtype` type that derives the class.
        Without a gate 65% of default-run iterations produced a
        `decl_none` child (the two seeds merely concatenated); with the
        class-only gate one pair in 300 was viable."""
        return self._direction_viable(parent_a, parent_b) or self._direction_viable(parent_b, parent_a)

    # `data T = C | D ...` with no type parameter and a nullary first
    # constructor: a value of it can be written without knowing anything
    # else about the type.
    _HS_NULLARY_DATA_RE = re.compile(r"^data\s+([A-Z][\w']*)\s*=\s*([A-Z][\w']*)\s*(?=\||$|deriving\b|--)", re.M)

    def _value_donor_types(self, body: str):
        return [(m.group(1), m.group(2)) for m in self._HS_NULLARY_DATA_RE.finditer(body)]

    def _inject_value(self, body_host: str, type_name: str, con: str, uid: str):
        """Third slot, for a host with neither a class nor a data type: a
        top-level value of the donor's type, forced with `seq` so the
        host's module type-checks against the donor's declaration. The
        class-only gate left 3% of pairs viable (6% of seeds declare a
        class); 11% declare a nullary-constructor data type."""
        v = f"fflVal_{uid}"
        lines = (f"{v} :: {type_name}  {self._tag('declaration')}\n{v} = {con}\n"
                 f"fflUse_{uid} :: ()\nfflUse_{uid} = {v} `seq` ()\n")
        return body_host.rstrip("\n") + "\n\n" + lines, True

    def _direction_viable(self, host: Seed, donor: Seed) -> bool:
        h, d = host.content or "", donor.content or ""
        has_class = lambda t: bool(self._HS_CLASS_HEADER_RE.search(t))
        has_slot = lambda t: has_class(t) or bool(self._HS_DATA_RE.search(t))
        return (has_class(d) and has_slot(h)) or bool(self._value_donor_types(d))

    def _build_declaration_fused_test(self, host: Seed, donor: Seed, direction: str) -> Seed:
        host_code, donor_code = host.content, donor.content
        if self.mut:
            host_code = self.mut.mutate(host_code)
            donor_code = self.mut.mutate(donor_code)

        uid_host = re.sub(r'[^a-zA-Z0-9]', '_', str(host.id))
        uid_donor = re.sub(r'[^a-zA-Z0-9]', '_', str(donor.id))

        proc_host = self._process_seed(host_code, uid_host)
        proc_donor = self._process_seed(donor_code, uid_donor)

        body_host = proc_host['body']
        # The other two paths pass the host body; without it there is no
        # verbatim-block drop and no constructor/field renaming, so a
        # chained donor's `data Color = Red | Blue` came in a second time
        # with only the type suffixed ("Multiple declarations of `Red`",
        # the largest combined-mode class at 20%).
        self._uniquify_main(body_host, proc_donor)
        self._uniquify_main(proc_donor['body'], proc_host)
        body_host = proc_host['body']
        body_donor = self._rename_collisions(proc_host['toplevel_names'], proc_donor['body'],
                                              proc_donor['toplevel_names'], uid_donor,
                                              host_body=body_host)

        donor_class_names = [m.group('name') for m in self._HS_CLASS_HEADER_RE.finditer(body_donor)]
        fused_host, applied, how = body_host, False, 'none'
        if donor_class_names:
            donor_name = random.choice(donor_class_names)
            if self._HS_CLASS_HEADER_RE.search(body_host) and random.random() < 0.5:
                fused_host, applied = self._inject_superclass(body_host, donor_name)
                how = 'superclass'
            if not applied:
                fused_host, applied = self._derive_donor_class(body_host, donor_name)
                how = 'anyclass' if applied else 'none'
            if not applied:
                fused_host, applied = self._inject_superclass(body_host, donor_name)
                how = 'superclass' if applied else 'none'
        if not applied:
            value_types = self._value_donor_types(body_donor)
            if value_types:
                t, con = random.choice(value_types)
                fused_host, applied = self._inject_value(body_host, t, con, uid_donor[:8])
                how = 'value' if applied else 'none'

        entry_host = self._build_entry_action(proc_host['main_name'], proc_host['had_main'],
                                               host.metadata.get('nullary_bindings', []))

        pragmas = sorted(set(proc_host['pragmas']) | set(proc_donor['pragmas']))
        if how == 'anyclass':
            pragmas = sorted(set(pragmas) | {"{-# LANGUAGE DeriveAnyClass #-}",
                                             "{-# LANGUAGE DerivingStrategies #-}",
                                             "{-# LANGUAGE StandaloneDeriving #-}"})
        seed_imports = sorted(set(proc_host['imports']) | set(proc_donor['imports']))
        base_imports = ["import Control.Exception (SomeException, evaluate, try)"]
        all_imports = sorted(set(base_imports) | set(seed_imports))

        main_body = (
            "main :: IO ()\n"
            "main = do\n"
            f"  r <- (try ({proc_host['main_name']}) :: IO (Either SomeException ()))\n"
            "  case r of\n"
            "    Left e -> putStrLn (\"error: \" ++ show (e :: SomeException))\n"
            "    Right _ -> return ()\n"
        )

        sections = ["module Main where"]
        if pragmas:
            sections.insert(0, "\n".join(pragmas))
        sections.append("\n".join(all_imports))
        sections.append(f"-- === Donor typeclasses: {donor.id} ===\n{body_donor}")
        sections.append(f"-- === Declaration-fused host: {host.id} ===\n{fused_host}")
        if entry_host:
            sections.append(entry_host)
        sections.append(main_body)

        final_content = "\n\n".join(s for s in sections if s.strip())

        return Seed(content=final_content, metadata={
            "parents": [host.id, donor.id],
            "type": "haskell",
            "mode": f"decl_{how}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({direction})",
        })

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        if not self._direction_viable(parent_a, parent_b) and self._direction_viable(parent_b, parent_a):
            return self._build_declaration_fused_test(parent_b, parent_a, "ba")
        return self._build_declaration_fused_test(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        out = []
        if self._direction_viable(parent_a, parent_b):
            out.append(self._build_declaration_fused_test(parent_a, parent_b, "ab"))
        if self._direction_viable(parent_b, parent_a):
            out.append(self._build_declaration_fused_test(parent_b, parent_a, "ba"))
        return out or [self._build_declaration_fused_test(parent_a, parent_b, "ab")]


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

class ClangDeclarationFusionStrategy(ClangFusionStrategy):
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
        Mirrors exactly what _build_declaration_fused_test checks before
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

    def _build_declaration_fused_test(self, host: Seed, donor: Seed, direction: str) -> Seed:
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

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        if not self._direction_viable(parent_a, parent_b) and self._direction_viable(parent_b, parent_a):
            return self._build_declaration_fused_test(parent_b, parent_a, 'ba')
        return self._build_declaration_fused_test(parent_a, parent_b, 'ab')

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        """A hosts a declaration referring into B, and vice versa — for the
        directions that have a slot."""
        out = []
        if self._direction_viable(parent_a, parent_b):
            out.append(self._build_declaration_fused_test(parent_a, parent_b, 'ab'))
        if self._direction_viable(parent_b, parent_a):
            out.append(self._build_declaration_fused_test(parent_b, parent_a, 'ba'))
        return out or [self._build_declaration_fused_test(parent_a, parent_b, 'ab')]


class ClangStateFusionStrategy(ClangFusionStrategy):
    _GATE_ON_VISIBLE = False
    """
    State fusion for C/C++ (core/state_analysis.py): grafts one seed's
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
        from .state_analysis import truncate_to_balanced
        lines = donor_body.splitlines()
        start = (donor_point.line_idx + 1) if donor_point else 0
        return "\n".join(lines[:truncate_to_balanced(donor_body, start, "clang")])

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        ext, seed_type = self._result_lang(host.metadata, donor.metadata)
        return {"type": seed_type, "extension": ext}

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_state_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [
            self._build_state_fused(parent_a, parent_b, "ab"),
            self._build_state_fused(parent_b, parent_a, "ba"),
        ]


# ==========================================
# Naga / WGSL Specific Fusion Strategy
# ==========================================

class NagaFusionStrategy(ClangFusionStrategy):
    """
    WGSL fusion for Naga. Reuses ClangFusionStrategy's literal/comment-aware
    statement splitter and dependency interleaver, but swaps in WGSL syntax
    for identifiers, declarations, bridge variables, and top-level symbols.
    """
    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """WGSL keeps the one-sided gate: the either-side version (r08c)
        added valid dataflow children (tint 27 -> 43, naga 27/29 -> 40/45)
        but the swapped step inside chains cost combined -8 to -9
        (naga 82.7/83.0 -> 74.0/74.7, tint 68.0 -> 60.0)."""
        if not self._GATE_ON_VISIBLE:
            return FusionStrategy.is_viable_pair(self, parent_a, parent_b)
        if self._visible_dataflow_names(parent_a.content or ""):
            return True
        return random.random() < self._UNGATED_SHARE

    # _FIRST_DRAW_VISIBLE_FALLBACK: measured both ways on WGSL (r08a/r08b):
    # naga 40/49 vs 42/49, tint 21/27 vs 22/23 -- no difference, base default kept.
    # Typed pairing (ClangFusionStrategy.rename_across) is off for WGSL:
    # three typed-pairing variants were measured and reverted here
    # (report 07: tint 43 -> 22, "cannot assign" doubled).
    _TYPED_RENAME_SHARE = 0.0


    LANGUAGE = "naga"

    _C_KEYWORDS = frozenset({
        "alias", "array", "atomic", "bitcast", "bool", "break", "case",
        "const", "const_assert", "continue", "continuing", "default",
        "diagnostic", "discard", "else", "enable", "false", "fn", "for",
        "function", "if", "let", "loop", "override", "private", "ptr",
        "requires", "return", "select", "storage", "struct", "switch",
        "true", "type", "var", "while", "workgroup", "read", "write",
        "read_write", "i32", "u32", "f32", "f16", "bool",
    })
    _C_CONTROL_KW = frozenset({"if", "for", "while", "switch", "loop"})
    _C_VAR_ASSIGN_RE = re.compile(r'\b([A-Za-z_]\w*)\s*=(?!=)')
    _C_FUNC_DEF_RE = re.compile(r'\bfn\s+([A-Za-z_]\w*)\s*\([^)]*\)\s*(?:->\s*[^{]+)?\{')
    _C_TYPE_DEF_RE = re.compile(r'\b(?:struct|alias)\s+([A-Za-z_]\w*)')
    _C_IDENT_RE = re.compile(r'\b([A-Za-z_]\w*)\b')
    _C_BLOCK_HEAD_RE = re.compile(
        r'^\s*(?:@[\w(),\s]*\s*)*(?:fn\s+\w+\s*\(|struct\s+\w+\s*\{|'
        r'if\s*\(|for\s*\(|while\s*\(|loop\s*\{|switch\s*\()'
    )
    _CONTINUATION_RE = re.compile(r'^\s*(?:else\b|continuing\b)')
    _C_VAR_DECL_RE = re.compile(
        r'\b(?:var(?:\s*<[^>]+>)?|let|const|override)\s+([A-Za-z_]\w*)'
        r'\s*(?::\s*([^=;]+))?'
    )
    _WGSL_TOPLEVEL_NAME_RE = re.compile(
        r'\b(?:fn|struct|alias)\s+([A-Za-z_]\w*)'
        r'|\b(?:var(?:\s*<[^>]+>)?|const|override)\s+([A-Za-z_]\w*)'
    )

    _WGSL_MODULE_VAR_RE = re.compile(
        r'^(?:var(?:\s*<[^>]+>)?|const|override)\s+([A-Za-z_]\w*)', re.M)

    def _visible_dataflow_names(self, code: str):
        """Module-scope `var<...>`/`const`/`override` names: a function
        of the other seed can name those; a `let` inside some other
        function it cannot ("no definition in scope for identifier" was
        76% of naga's combined failures)."""
        return set(self._WGSL_MODULE_VAR_RE.findall(code))

    _GATE_ON_VISIBLE = True

    def _filter_dataflow_names(self, code: str, names):
        """WGSL: attribute names (`@workgroup_size`), struct members and
        swizzles (`pos.x`, `mw: vec4<f32>` inside a struct) read as
        identifiers but are not values a rename can join ("expected
        attribute" 22%, "unresolved value" 33% of tint's dataflow
        failures)."""
        names = super()._filter_dataflow_names(code, names)
        out = []
        for n in names:
            occ = [m for m in re.finditer(r'(?<![\w])' + re.escape(n) + r'(?![\w])', code)]
            if not occ:
                continue
            if all(m.start() > 0 and code[m.start() - 1] in '@.' for m in occ):
                continue
            if all(re.match(r'\s*:', code[m.end():m.end() + 2]) and code[m.start() - 1] != '(' for m in occ):
                continue                       # only ever declared as a member
            out.append(n)
        return out

    def _dataflow_replace(self, code: str, old: str, new: str) -> str:
        """Rename occurrences that are values: not attributes (`@old`),
        not member accesses (`.old`), not member declarations (`old:` in
        a struct)."""
        # ...and not the declaration itself (`let old = `, `var<private> old`,
        # `fn f(old: T)`): renaming a definition leaves B's own uses of it
        # dangling ("unresolved value", 24% of tint's combined failures).
        uses = [m for m in re.finditer(r'(?<![\w])' + re.escape(old) + r'(?![\w])', code)
                if not (m.start() > 0 and code[m.start() - 1] in '@.')
                and not re.match(r'\s*:', code[m.end():m.end() + 2])
                and not re.search(r'(?:\b(?:let|const|override|var)(?:\s*<[^>]*>)?\s+)$', code[max(0, m.start() - 40):m.start()])]
        if not uses:
            return code
        k = min(pick_occurrence_count(), len(uses))
        for m in sorted(random.sample(uses, k), key=lambda x: x.start(), reverse=True):
            code = code[:m.start()] + new + code[m.end():]
        return code

    def __init__(self, project_root="projects/naga",
                 lightweight: bool = False):
        super().__init__(project_root=project_root,                          lightweight=lightweight)

    def _infer_c_var_types(self, code: str) -> Dict[str, str]:
        types = {}
        for m in self._C_VAR_DECL_RE.finditer(code):
            name, ty = m.group(1), m.group(2)
            types[name] = re.sub(r'\s+', ' ', ty.strip()) if ty else ""
        return types

    def _extract_top_level_names(self, code: str):
        names = set()
        for m in self._WGSL_TOPLEVEL_NAME_RE.finditer(code):
            name = m.group(1) or m.group(2)
            if name and name not in self._C_KEYWORDS:
                names.add(name)
        return names

    def _resolve_name_conflicts(self, code_a: str, code_b: str) -> str:
        names_a = self._extract_top_level_names(code_a)
        conflicts = names_a & self._extract_top_level_names(code_b)
        result = code_b
        for name in sorted(conflicts, key=len, reverse=True):
            # A chained fusion fuses the same donor twice, so `name_ffl`
            # may already exist in the host — "redefinition of" was a
            # third of combined-mode failures. First free suffix wins.
            new_name, k = name + "_ffl", 2
            while new_name in names_a or re.search(rf'\b{re.escape(new_name)}\b', code_a):
                new_name = f"{name}_ffl{k}"
                k += 1
            result = re.sub(rf'\b{re.escape(name)}\b', new_name, result)
        return result

    def _metadata(self, parent_a: Seed, parent_b: Seed, mode: str) -> Dict[str, Any]:
        return {
            "parents": [parent_a.id, parent_b.id],
            "type": "wgsl",
            "extension": ".wgsl",
            "mode": mode,
            "description": f"Fused {parent_a.id} + {parent_b.id} ({mode})",
        }

    # `enable f16;`, `requires ...;`, `diagnostic(off, ...);` are global
    # directives and must precede every declaration; left in the middle
    # of a fused shader they are "expected global declaration, but found
    # a global directive". Hoisted like C's #includes.
    _WGSL_DIRECTIVE_RE = re.compile(r'^[ \t]*(?:enable|requires|diagnostic)\b[^;\n]*;[ \t]*\n?', re.M)

    @classmethod
    def _split_directives(cls, code: str):
        directives = [m.group(0).strip() for m in cls._WGSL_DIRECTIVE_RE.finditer(code)]
        return directives, cls._WGSL_DIRECTIVE_RE.sub("", code)

    @staticmethod
    def _with_directives(directives, body: str) -> str:
        uniq = list(dict.fromkeys(directives))
        return ("\n".join(uniq) + "\n" + body) if uniq else body

    def _build_fused_test(self, parent_a: Seed, parent_b: Seed, mode: str) -> Seed:
        d_a, code_a = self._split_directives(parent_a.content)
        d_b, code_b = self._split_directives(parent_b.content)
        pa = Seed(content=code_a, id=parent_a.id, metadata=parent_a.metadata)
        pb = Seed(content=code_b, id=parent_b.id, metadata=parent_b.metadata)
        seed = super()._build_fused_test(pa, pb, mode)
        seed.content = self._with_directives(d_a + d_b, seed.content)
        seed.metadata.update(self._metadata(parent_a, parent_b, mode))
        return seed


class NagaStateFusionStrategy(NagaFusionStrategy):
    _GATE_ON_VISIBLE = False
    """State fusion for WGSL: graft one shader's continuation into another."""

    def _state_prepare(self, host: Seed, donor: Seed):
        d_h, host_code = self._split_directives(host.content)
        d_d, donor_code = self._split_directives(donor.content)
        if self.mutation:
            host_code = self.mut.mutate(host_code)
            donor_code = self.mut.mutate(donor_code)
        return host_code, self._resolve_name_conflicts(host_code, donor_code), d_h + d_d

    def _state_assemble(self, context, fused_body, host, donor, direction, host_point):
        return self._with_directives(context or [], fused_body)

    def _state_graft_donor(self, donor_body: str, donor_point) -> str:
        from .state_analysis import truncate_to_balanced
        lines = donor_body.splitlines()
        start = (donor_point.line_idx + 1) if donor_point else 0
        return "\n".join(lines[:truncate_to_balanced(donor_body, start, "naga")])

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        return {"type": "wgsl", "extension": ".wgsl"}

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_state_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [
            self._build_state_fused(parent_a, parent_b, "ab"),
            self._build_state_fused(parent_b, parent_a, "ba"),
        ]


class NagaDeclarationFusionStrategy(NagaFusionStrategy):
    _GATE_ON_VISIBLE = False
    """
    Declaration fusion for WGSL: inject donor struct/type declarations or
    donor type references into host structs/functions.
    """

    _STRUCT_HEADER_RE = re.compile(r'\bstruct\s+([A-Za-z_]\w*)\s*\{')
    _ALIAS_RE = re.compile(r'\balias\s+([A-Za-z_]\w*)\s*=')
    _FN_SIG_RE = re.compile(r'\bfn\s+([A-Za-z_]\w*)\s*\(([^)]*)\)')

    @classmethod
    def _extract_type_names(cls, code: str):
        return set(cls._STRUCT_HEADER_RE.findall(code)) | set(cls._ALIAS_RE.findall(code))

    @classmethod
    def has_injectable_declaration(cls, code: str) -> bool:
        return bool(cls._extract_type_names(code) or cls._donor_type_items(code))

    _WGSL_FN_RE = re.compile(r'(?m)^\s*(?:@[^\n]*\s+)*fn\s+[A-Za-z_]\w*\s*\(')

    def _has_decl(self, seed: Seed) -> bool:
        meta = seed.metadata or {}
        if "has_declaration" in meta:
            return bool(meta["has_declaration"])
        return self.has_injectable_declaration(seed.content)

    def _direction_viable(self, host: Seed, donor: Seed) -> bool:
        """The donor must declare a struct/alias; the host either has one
        (struct member slot) or any function (`fn_param`/`item_nest`
        slots). The both-sides gate left 10–16% of pairs viable although
        99% of seeds declare a function."""
        if not self._has_decl(donor):
            return False
        return self._has_decl(host) or bool(self._WGSL_FN_RE.search(host.content or ""))

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        return self._direction_viable(parent_a, parent_b) or self._direction_viable(parent_b, parent_a)

    @classmethod
    def _donor_type_items(cls, code: str):
        items = []
        for stmt in cls._split_statements(code):
            head = stmt.lstrip()[:120]
            if re.match(r'(?:alias|struct)\b', head):
                fixed = stmt if stmt.rstrip().endswith(';') or head.startswith("struct") else stmt.rstrip() + ";"
                items.append(fixed)
        return items

    def _inject_struct_member(self, stmt: str, donor_type: str):
        matches = list(self._STRUCT_HEADER_RE.finditer(stmt))
        if not matches:
            return stmt, False
        m = random.choice(matches)
        span = self._find_outermost_brace_body(stmt)
        if not span:
            return stmt, False
        _, body_end = span
        member = f"\n  ffl_decl_{random.randrange(1_000_000)} : {donor_type},"
        new_stmt = stmt[:body_end] + member + "\n" + stmt[body_end:]
        # Remembered so the host's constructor calls of this struct can get
        # a value for the new member ("Composing expects 3 components but
        # 2 were given", 13 of 19 naga declaration failures).
        self._last_member_host = (m.group('name') if 'name' in m.groupdict() else
                                  re.search(r'struct\s+([A-Za-z_]\w*)', stmt).group(1))
        return self._tag_after(new_stmt, m.start(), "declaration"), True

    @staticmethod
    def _append_ctor_arg(text: str, struct_name: str, donor_type: str) -> str:
        """`S(a, b)` -> `S(a, b, Donor())` for every constructor call of
        the host struct outside its own declaration."""
        out, i = [], 0
        rx = re.compile(r'(?<![\w.])' + re.escape(struct_name) + r'\s*\(')
        for m in rx.finditer(text):
            if m.start() < i:
                continue
            before = text[max(0, m.start() - 8):m.start()]
            if re.search(r'(?:struct|fn)\s*$', before):
                continue
            depth, j = 1, m.end()
            while j < len(text) and depth:
                depth += (text[j] == '(') - (text[j] == ')')
                j += 1
            if depth:
                break
            close = j - 1
            args = text[m.end():close].strip()
            extra = f"{donor_type}()" if not args else f", {donor_type}()"
            out.append(text[i:close]); out.append(extra); i = close
        out.append(text[i:])
        return "".join(out)

    _WGSL_ENTRY_ATTR_RE = re.compile(r'@(?:vertex|fragment|compute)\b')

    def _inject_fn_param(self, stmt: str, donor_type: str):
        # An entry point may only take builtin/location-attributed
        # parameters, so a plain `x: DonorType` there is "Entry point main
        # at Compute is invalid" (7% of declaration failures); ordinary
        # functions take anything.
        if self._WGSL_ENTRY_ATTR_RE.search(stmt):
            return stmt, False
        matches = list(self._FN_SIG_RE.finditer(stmt))
        if not matches:
            return stmt, False
        m = random.choice(matches)
        params = m.group(2).strip()
        insert_at = m.end(2)
        prefix = ", " if params else ""
        new_stmt = stmt[:insert_at] + f"{prefix}ffl_decl_{random.randrange(1_000_000)} : {donor_type}" + stmt[insert_at:]
        # Remembered so the host's calls of this function get an argument
        # for the new parameter ("too few arguments in call", 5 of 10 tint
        # declaration failures).
        self._last_param_host = m.group(1)
        return self._tag_after(new_stmt, m.start(), "declaration"), True

    def _nest_declaration(self, host_stmts: List[str], donor_item: str):
        # The donor's own text is already part of the child, so a verbatim
        # copy is "redefinition of X" every time (8% of declaration
        # failures). The nested copy gets a fresh name and stays a
        # declaration the host half can refer to.
        m = re.match(r'\s*(alias|struct)\s+([A-Za-z_]\w*)', donor_item)
        if m:
            name = m.group(2)
            donor_item = donor_item[:m.start(2)] + f"{name}_ffl_nest" + donor_item[m.end(2):]
        tagged = self._tag_after(donor_item, 0, "declaration")
        return [tagged] + host_stmts, True

    def _build_declaration_fused_test(self, host: Seed, donor: Seed, direction: str) -> Seed:
        d_h, host_code = self._split_directives(host.content)
        d_d, donor_code = self._split_directives(donor.content)
        if self.mutation:
            host_code = self.mut.mutate(host_code)
            donor_code = self.mut.mutate(donor_code)
        donor_code = self._resolve_name_conflicts(host_code, donor_code)

        donor_types = list(self._extract_type_names(donor_code))
        host_stmts = self._split_statements(host_code)
        technique = random.choice(["struct_member", "fn_param", "item_nest"])
        applied = False

        if donor_types and technique in ("struct_member", "fn_param"):
            donor_type = random.choice(donor_types)
            targets = list(range(len(host_stmts)))
            random.shuffle(targets)
            for idx in targets:
                if technique == "struct_member":
                    new_stmt, ok = self._inject_struct_member(host_stmts[idx], donor_type)
                else:
                    new_stmt, ok = self._inject_fn_param(host_stmts[idx], donor_type)
                if ok:
                    host_stmts[idx] = new_stmt
                    applied = True
                    hn = (self._last_member_host if technique == "struct_member"
                          else getattr(self, "_last_param_host", None))
                    if hn:
                        host_stmts = [st if k == idx else self._append_ctor_arg(st, hn, donor_type)
                                      for k, st in enumerate(host_stmts)]
                    break

        if not applied:
            donor_items = self._donor_type_items(donor_code)
            if donor_items:
                host_stmts, applied = self._nest_declaration(host_stmts, random.choice(donor_items))
                technique = "item_nest"

        fused = self._with_directives(d_h + d_d, donor_code + "\n" + "\n".join(host_stmts))
        return Seed(content=fused, metadata={
            "parents": [host.id, donor.id],
            "type": "wgsl",
            "extension": ".wgsl",
            "mode": f"decl_{technique}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({direction})",
        })

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        if not self._direction_viable(parent_a, parent_b) and self._direction_viable(parent_b, parent_a):
            return self._build_declaration_fused_test(parent_b, parent_a, "ba")
        return self._build_declaration_fused_test(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        out = []
        if self._direction_viable(parent_a, parent_b):
            out.append(self._build_declaration_fused_test(parent_a, parent_b, "ab"))
        if self._direction_viable(parent_b, parent_a):
            out.append(self._build_declaration_fused_test(parent_b, parent_a, "ba"))
        return out or [self._build_declaration_fused_test(parent_a, parent_b, "ab")]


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


class FlangStateFusionStrategy(FlangFusionStrategy):
    """
    State fusion for Fortran (core/state_analysis.py): grafts one seed's
    continuation into the other's state at a profiled most complex state
    (CLOSE/DEALLOCATE, an INT/REAL/DBLE conversion, an ERROR STOP/STAT=
    boundary). Fortran has no brace delimiters, so the continuation is
    truncated at the next program-unit boundary (bare END, or a fresh
    PROGRAM/SUBROUTINE/FUNCTION header) using the same keyword-based
    classifier _split_statements already uses, instead of
    core/state_analysis.py's generic brace-balance truncation.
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

        The generic four-segment weave in core/state_analysis.py cuts on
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

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_state_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [
            self._build_state_fused(parent_a, parent_b, "ab"),
            self._build_state_fused(parent_b, parent_a, "ba"),
        ]


class FlangDeclarationFusionStrategy(FlangFusionStrategy):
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

    def _build_declaration_fused_test(self, host: Seed, donor: Seed, direction: str) -> Seed:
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

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        if not self._direction_viable(parent_a, parent_b) and self._direction_viable(parent_b, parent_a):
            return self._build_declaration_fused_test(parent_b, parent_a, "ba")
        return self._build_declaration_fused_test(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        # Only the directions that can inject: the other one produced a
        # `decl_none` concatenation (41–48 of 300 pairs on the dev sample).
        out = []
        if self._direction_viable(parent_a, parent_b):
            out.append(self._build_declaration_fused_test(parent_a, parent_b, "ab"))
        if self._direction_viable(parent_b, parent_a):
            out.append(self._build_declaration_fused_test(parent_b, parent_a, "ba"))
        return out or [self._build_declaration_fused_test(parent_a, parent_b, "ab")]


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




# Crate-environment attributes that only make sense when *every* part of
# the fused crate was written for them: `#![no_std]` from one seed makes
# the other seed's `use std::...` "can't find crate for `std`".
_RUST_ENV_ATTR_RE = re.compile(r'#!\[\s*(?:no_std|no_core|no_main|no_implicit_prelude)\b')


def _rust_merge_attrs(attrs_a: List[str], attrs_b: List[str]) -> List[str]:
    env_a = {a for a in attrs_a if _RUST_ENV_ATTR_RE.match(a.strip())}
    env_b = {a for a in attrs_b if _RUST_ENV_ATTR_RE.match(a.strip())}
    keep = env_a & env_b
    return [a for a in dict.fromkeys(attrs_a + attrs_b)
            if not _RUST_ENV_ATTR_RE.match(a.strip()) or a in keep]



class RustStateFusionStrategy(RustFusionStrategy):
    """
    State fusion for Rust (core/state_analysis.py): interleaves the two
    seeds' segments at a profiled most-complex state, rather than merging
    their `main` bodies statement by statement the way RustFusionStrategy
    does.

    Rust had no state-fusion strategy before this; the registry entry was
    `None`. The pieces were already present — LIVE_VAR_CONFIGS has a
    brace-mode entry for Rust, and `let` bindings are exactly what the
    live-variable model counts — so what was missing was only the four
    hooks below.

    Those hooks are all about Rust's crate structure. `#![...]` inner
    attributes are only legal at the top of the crate, so splicing two
    bodies together without hoisting them first produces a hard error
    ("an inner attribute is not permitted in this context") before any of
    the compiler this fuzzer aims at gets to run.
    """

    def _state_prepare(self, host: Seed, donor: Seed):
        attrs_h, uses_h, body_h, _ = self._process_seed(host.content, host.id)
        attrs_d, uses_d, body_d, _ = self._process_seed(donor.content, donor.id)
        body_d, _ = self._dedupe_toplevel(
            body_h, body_d, f"d{re.sub(r'[^a-zA-Z0-9_]', '_', donor.id)[:6]}")
        # _process_seed already renames each side's `main` apart, which is
        # what keeps the splice from producing two of them.
        context = (_rust_merge_attrs(attrs_h, attrs_d),
                   sorted(set(uses_h) | set(uses_d)))
        return body_h, body_d, context

    def _state_graft_donor(self, donor_body: str, donor_point) -> str:
        from .state_analysis import truncate_to_balanced
        lines = donor_body.splitlines()
        start = (donor_point.line_idx + 1) if donor_point else 0
        return "\n".join(lines[:truncate_to_balanced(donor_body, start, "rust")])

    def _state_assemble(self, context, fused_body, host, donor, direction, host_point):
        attrs, uses = context
        parts = [ln for ln in attrs if ln.strip()]
        parts.extend(ln for ln in uses if ln.strip())
        parts.append(fused_body)
        # Neither seed's `main` survives under its own name (see
        # _state_prepare), so the crate needs one or it will not link.
        # `--emit=metadata` would not care, but the driver also builds and
        # runs some children.
        if not re.search(r'\bfn\s+main\s*\(', fused_body):
            parts.append("fn main() {}")
        return "\n".join(parts) + "\n"

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        return {"type": "rust", "extension": ".rs"}

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_state_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [self._build_state_fused(parent_a, parent_b, "ab"),
                self._build_state_fused(parent_b, parent_a, "ba")]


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


class GoStateFusionStrategy(GoFusionStrategy):
    """
    State fusion for Go (core/state_analysis.py): interleaves the two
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
        from .state_analysis import truncate_to_balanced
        lines = donor_body.splitlines()
        start = (donor_point.line_idx + 1) if donor_point else 0
        return "\n".join(lines[:truncate_to_balanced(donor_body, start, "go")])

    def _state_assemble(self, context, fused_body, host, donor, direction, host_point):
        package, imports = context
        return assemble_go_file(package, imports, fused_body)

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        return {"type": "go", "extension": ".go"}

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_state_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [self._build_state_fused(parent_a, parent_b, "ab"),
                self._build_state_fused(parent_b, parent_a, "ba")]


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


# ==========================================
# Strategy Factory (Updated)
# ==========================================

@dataclass(frozen=True)
class _StrategySet:
    """The three fusion strategies a project provides, plus where it lives.

    `state` is None for projects that have none. `struct_alias` marks the
    one project (Rust) whose declaration strategy is also reachable via
    --struct-fusion, its original name for the same technique — the flag
    must stay a no-op everywhere else, or it silently enables declaration
    fusion for languages the user never asked about.
    """
    project_root: str
    dataflow: type = None
    declaration: type = None
    state: type = None
    struct_alias: bool = False


def _instantiate(cls, project_root: str, lightweight: bool):
    """Construct a strategy, passing `lightweight` only to those that take
    it — declaration strategies don't (they require --pre-analysis and are
    disabled without it)."""
    import inspect
    if "lightweight" in inspect.signature(cls.__init__).parameters:
        return cls(project_root=project_root, lightweight=lightweight)
    return cls(project_root=project_root)


# Which strategies each project offers. Adding a language means adding its
# classes and one row here — previously it meant appending another branch
# to a ten-way if-chain that all ten rows duplicated verbatim.
# ---------------------------------------------------------------------------
# JavaScript / V8
# ---------------------------------------------------------------------------

# mjsunit tests declare the flags they need in a leading comment. The line
# has to survive fusion and stay at the top: projects/v8/driver.py reads it
# to decide how to run the child, and a test written around
# %OptimizeFunctionOnNextCall does nothing without --allow-natives-syntax.
_JS_FLAGS_RE = re.compile(r'^//\s*Flags:\s*(.+)$', re.M)

# A directive prologue ("use strict") is only a directive when it is the
# first statement. Concatenating two files buries the second one's, which
# silently changes that half's semantics — so it is hoisted, not left.
_JS_DIRECTIVE_RE = re.compile(r'^\s*(["\'])use (?:strict|asm)\1\s*;?\s*$', re.M)

# Top-level declarations, anchored at column 0. JavaScript has no top-level
# marker the way Go has `func` at package scope, so indentation is the only
# cheap signal — and it is a good one for this corpus, which is machine-
# checked, uniformly formatted test code.
#
# The split between these two groups is the whole point:
#   let/const/class  redeclaring one is a SyntaxError, thrown at parse time
#                    for the *entire* script. One collision and neither
#                    half of the fused program runs.
#   var/function     redeclaration is explicitly legal. Renaming them would
#                    be churn that changes nothing.
_JS_LEXICAL_DECL_RE = re.compile(
    r'^(?:let|const)\s+([A-Za-z_$][\w$]*)', re.M)
_JS_CLASS_DECL_RE = re.compile(r'^class\s+([A-Za-z_$][\w$]*)', re.M)

# Matched at a known top-level position by js_toplevel_names, so it is not
# anchored with ^ itself.
_JS_TOPLEVEL_DECL_RE = re.compile(r'(?:let|const|class)\s+([A-Za-z_$][\w$]*)')


def split_js_file(content):
    """Split a JS file into (flag_comments, directives, body).

    Both preambles are pulled out so the caller can put them back at the
    top of the fused file, where they are the only place they mean
    anything.
    """
    flags = [m.group(0).strip() for m in _JS_FLAGS_RE.finditer(content)]
    body = _JS_FLAGS_RE.sub("", content)
    directives = [m.group(0).strip() for m in _JS_DIRECTIVE_RE.finditer(body)]
    body = _JS_DIRECTIVE_RE.sub("", body)
    return flags, directives, body.strip("\n")


def js_toplevel_names(body):
    """Top-level names whose redeclaration is a SyntaxError.

    Deliberately only let/const/class: `var` and `function` may legally be
    declared twice, so renaming them would change the program without
    fixing anything.

    Brace depth, not column, decides what counts as top level. Column
    alone over-collects badly on this corpus: mjsunit tests routinely wrap
    a section in a bare `{ ... }` block or an IIFE and leave the contents
    unindented, and a `const` inside one of those is block-scoped — two of
    them in one file is perfectly legal. Counting those as top-level names
    would make the strategy rename bindings that never collided.

    Strings and comments are masked out first, so a brace inside a
    template literal or a comment does not shift the depth for everything
    after it.
    """
    from .state_analysis import _lexical_mask
    mask = _lexical_mask(body, "javascript")

    names = set()
    depth = 0
    at_line_start = True
    i, n = 0, len(body)
    while i < n:
        ch = body[i]
        real = mask[i] if i < len(mask) else True
        if ch == "\n":
            at_line_start = True
            i += 1
            continue
        if real:
            if ch in "{([":
                depth += 1
            elif ch in "})]":
                depth = max(0, depth - 1)
            elif depth == 0 and at_line_start and not ch.isspace():
                m = _JS_TOPLEVEL_DECL_RE.match(body, i)
                if m:
                    names.add(m.group(1))
        if not ch.isspace():
            at_line_start = False
        i += 1
    return names




def assemble_js_file(flags, directives, *bodies):
    """Build one script from merged parts.

    Flags are merged rather than dropped: they are what makes each half
    reach the tier or the GC state its test was written for, and dropping
    one silently turns that half into a script that runs in the
    interpreter and tests nothing.

    The output is exactly what the fusion techniques produced. The
    execution harness that makes a fused program reach V8's optimising
    compilers lives in projects/v8/driver.py and is wrapped around the
    script at run time, deliberately not baked in here: a fused child can
    be fused again, so a harness in the text would compound across a
    chain and - worse - offer its own identifiers to the dataflow rename,
    which was observed renaming a seed's variable to the harness's `ARGS`.
    """
    parts = []
    merged = []
    for line in flags:
        for tok in line.split(":", 1)[1].split():
            if tok not in merged:
                merged.append(tok)
    if merged:
        parts.append("// Flags: " + " ".join(merged))
    if directives:
        parts.append(directives[0])

    parts.extend(b for b in bodies if b and b.strip())
    return "\n\n".join(parts) + "\n"


class V8FusionStrategy(GenericDataflowStrategy):
    """
    JavaScript (V8/d8) fusion strategy.

    Dataflow fusion is the shared rename (FusionStrategy.rename_across):
    a name from A replaces a name in B. JavaScript suits it well — both
    bodies land in one script's top-level scope, so A's names really are
    visible where B uses them, and the language's dynamic typing means a
    renamed binding usually still *runs* rather than failing to compile.
    That matters here in a way it does not for a static language: the
    point of running V8 is to reach the optimising tiers, and a program
    that does not execute never reaches them at all.
    """

    LANGUAGE = "javascript"

    def __init__(self, project_root="projects/v8", lightweight: bool = False):
        super().__init__(mutator=BaseMutator(), lightweight=lightweight)
        self.project_root = project_root
        self.mutation = True
        self.dataflow_fusion = True

    # JS identifiers are bare, so a substring replace would corrupt
    # unrelated names — the same reason ClangFusionStrategy overrides this.
    def _lightweight_replace(self, code: str, var: str, bridge: str) -> str:
        return replace_word_occurrences(code, var, bridge)

    _JS_DECL_RE = re.compile(
        r'\b(?:let|const|var)\s+([A-Za-z_$][\w$]*)')

    def _lightweight_vars(self, code: str) -> List[str]:
        """Declared bindings, rather than every identifier.

        Property names and global built-ins read the same as variables
        lexically, and renaming `Array` or `Math` is a guaranteed
        ReferenceError rather than an interesting one — the same argument
        FusionStrategy._DATAFLOW_KEYWORDS makes about keywords.
        """
        names = self._JS_DECL_RE.findall(code)
        return list(dict.fromkeys(n for n in names if n))

    def _dedupe_toplevel(self, a_body: str, b_body: str, tag: str):
        """Rename B's top-level let/const/class names that collide with A's.

        A redeclared lexical binding is a SyntaxError raised while parsing,
        before a single line of either half executes. With two seeds that
        both open `let a = ...` — ordinary in a machine-generated test
        corpus — that would reject a large share of fused pairs at the
        parser, never reaching the engine this is aimed at.
        """
        collisions = js_toplevel_names(a_body) & js_toplevel_names(b_body)
        for name in sorted(collisions):
            b_body = rename_all_word_occurrences(b_body, name, f"{name}_{tag}")
        return b_body, collisions

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        # Split before mutating, and mutate only the body. A `// Flags:`
        # line is configuration, not program text — it is passed to d8 on
        # the command line — but to a mutator it is just a comment with
        # integers in it. Mutating it rewrote `--stack-size=100` into
        # `--stack-size=2147483647`, which makes V8 fail a DCHECK while
        # setting up the stack guard, before a line of JavaScript runs.
        # Two of the campaign's first findings were that, not engine bugs.
        flags_a, dirs_a, body_a = split_js_file(parent_a.content)
        flags_b, dirs_b, body_b = split_js_file(parent_b.content)
        if self.mutation and self.mut:
            body_a = self.mut.mutate(body_a)
            body_b = self.mut.mutate(body_b)

        body_a, body_b = self.interleave_code_blocks(
            body_a, body_b,
            (parent_a.metadata or {}).get("dataflows"),
            (parent_b.metadata or {}).get("dataflows"))

        # After the dataflow rename, never before. The rename's whole job
        # is to make a name from A appear in B, so running it second would
        # reintroduce exactly the top-level collision the dedupe just
        # removed — and a redeclared `let`/`const` is a SyntaxError raised
        # while parsing, which takes down both halves before either runs.
        tag = f"b{parent_b.id[:6]}"
        body_b, collisions = self._dedupe_toplevel(body_a, body_b, tag)

        content = assemble_js_file(flags_a + flags_b, dirs_a + dirs_b,
                                   body_a, body_b)

        return Seed(content=content, metadata={
            "parents": [parent_a.id, parent_b.id],
            "type": "javascript",
            "extension": ".js",
            "renamed": sorted(collisions),
            "description": f"Fused {parent_a.id} + {parent_b.id}",
        })


class V8StateFusionStrategy(V8FusionStrategy):
    """
    State fusion for JavaScript (core/state_analysis.py): interleaves the
    two seeds' segments at a profiled most-complex state rather than
    joining them end to end.

    This is the technique that matters most for an executing target. Joined
    end to end, two scripts simply run in sequence and the engine sees
    nothing it would not have seen running them separately. Spliced into
    each other's live state, the second half's code runs against bindings
    and object shapes its author never wrote it for — which is how a
    function gets an argument of an unexpected shape, the inline caches go
    polymorphic, and the optimising compiler is asked to specialise
    something it has no good specialisation for.
    """

    def _state_prepare(self, host: Seed, donor: Seed):
        flags_h, dirs_h, body_h = split_js_file(host.content)
        flags_d, dirs_d, body_d = split_js_file(donor.content)
        body_d, _ = self._dedupe_toplevel(body_h, body_d, f"d{donor.id[:6]}")
        return body_h, body_d, (flags_h + flags_d, dirs_h + dirs_d)

    def _state_graft_donor(self, donor_body: str, donor_point) -> str:
        from .state_analysis import truncate_to_balanced
        lines = donor_body.splitlines()
        start = (donor_point.line_idx + 1) if donor_point else 0
        return "\n".join(lines[:truncate_to_balanced(donor_body, start,
                                                     "javascript")])

    def _state_assemble(self, context, fused_body, host, donor, direction,
                        host_point):
        flags, directives = context
        return assemble_js_file(flags, directives, fused_body)

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        return {"type": "javascript", "extension": ".js"}

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_state_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [self._build_state_fused(parent_a, parent_b, "ab"),
                self._build_state_fused(parent_b, parent_a, "ba")]


class V8DeclarationFusionStrategy(V8FusionStrategy):
    """
    Declaration fusion for JavaScript: takes a class the donor declares and
    makes one of the host's `new` expressions construct it instead.

    JavaScript has no type declarations to inject, so the analogue of Go's
    donated struct is a donated *class*. It targets the same thing V8's
    optimiser is built around: object shape. Every JS object carries a
    hidden class (a Map, in V8's terms), and the inline caches and the
    optimising compiler's type feedback are entirely built on the
    assumption that a given site sees a small, stable set of them.
    Swapping in a differently-shaped object at one construction site is
    the cheapest way to violate that assumption — the site goes
    polymorphic or megamorphic, and the engine has to deoptimise and
    re-specialise code it had already committed to.
    """

    # Two donor forms, because JavaScript has two ways of writing a
    # constructor and the corpus uses both. `class` is only 4% of these
    # seeds on its own; the pre-ES6 form — a function that assigns to
    # `this` — is roughly as common, and V8 treats objects from the two
    # identically. Restricting to `class` would leave most of the corpus
    # unable to donate.
    _JS_CLASS_BODY_RE = re.compile(
        r'^\s*class\s+([A-Za-z_$][\w$]*)(?:\s+extends\s+[\w$.]+)?\s*\{', re.M)
    _JS_CTOR_FN_RE = re.compile(
        r'^\s*function\s+([A-Za-z_$][\w$]*)\s*\([^)]*\)\s*\{'
        r'(?:[^{}]|\{[^{}]*\})*?\bthis\.\w+\s*=', re.M | re.S)

    _JS_NEW_RE = re.compile(r'\bnew\s+([A-Za-z_$][\w$]*)\s*\(')
    # The other host site: an object-literal initialiser. Replacing one
    # with a donor construction is the same operation as retargeting a
    # `new` — the binding ends up holding a differently-shaped object —
    # and it nearly doubles how many seeds can act as host.
    _JS_OBJ_LIT_RE = re.compile(
        r'\b(?:let|const|var)\s+[A-Za-z_$][\w$]*\s*=\s*(\{\s*\})')

    def is_viable_pair(self, seed_a: Seed, seed_b: Seed) -> bool:
        """Only pairs where the donor declares a class and the host builds
        something.

        Without this the strategy silently degrades to plain concatenation
        and the run reports declaration fusions that never injected
        anything.
        """
        donor, host = seed_b.content or "", seed_a.content or ""
        has_donor = (self._JS_CLASS_BODY_RE.search(donor)
                     or self._JS_CTOR_FN_RE.search(donor))
        has_site = (self._JS_NEW_RE.search(host)
                    or self._JS_OBJ_LIT_RE.search(host))
        return bool(has_donor and has_site)

    def _donor_class(self, donor_body: str):
        """A constructible name the donor declares. Only the name is
        needed: the declaration stays where it is, in the donor's half of
        the script."""
        decls = [m.group(1) for m in self._JS_CLASS_BODY_RE.finditer(donor_body)]
        decls += [m.group(1) for m in self._JS_CTOR_FN_RE.finditer(donor_body)]
        return random.choice(decls) if decls else None

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        flags_a, dirs_a, body_a = split_js_file(parent_a.content)
        flags_b, dirs_b, body_b = split_js_file(parent_b.content)

        tag = f"b{parent_b.id[:6]}"
        body_b, collisions = self._dedupe_toplevel(body_a, body_b, tag)

        injected = None
        donor_cls = self._donor_class(body_b)
        if donor_cls:
            # Never retarget a construction of the donor's own class: that
            # is a no-op that would still be reported as an injection.
            sites = [(m.start(), m.end(), m.group(1))
                     for m in self._JS_NEW_RE.finditer(body_a)
                     if m.group(1) != donor_cls]
            # An empty object literal is the other site: `let x = {}`
            # becomes `let x = new Donor()`, giving x the donor's shape.
            sites += [(m.start(1), m.end(1), "{}")
                      for m in self._JS_OBJ_LIT_RE.finditer(body_a)]
            if sites:
                start, end, replaced = random.choice(sites)
                body_a = body_a[:start] + f"new {donor_cls}(" + (
                    ")" if replaced == "{}" else "") + body_a[end:]
                injected = (replaced, donor_cls)

        # The donor's declaration has to precede the host's use of it:
        # `class` bindings are hoisted but sit in the temporal dead zone,
        # so constructing one before its declaration is a ReferenceError
        # rather than the shape confusion this is aiming at.
        content = assemble_js_file(flags_a + flags_b, dirs_a + dirs_b,
                                   body_b, body_a)

        meta = {
            "parents": [parent_a.id, parent_b.id],
            "type": "javascript",
            "extension": ".js",
            "renamed": sorted(collisions),
            "description": f"Fused {parent_a.id} + {parent_b.id}",
        }
        if injected:
            meta["injected_class"] = injected[1]
            meta["replaced_class"] = injected[0]
        return Seed(content=content, metadata=meta)


# ==========================================
# Ruby Specific Fusion Strategy
# ==========================================

class RubyFusionStrategy(FusionStrategy):
    """Ruby (projects/ruby). Seeds are *executed*, so "valid" means the
    fused script ran to completion (projects/ruby/config.yaml).

    Scoping decides what a rename can reach. A top-level local is visible
    to the top-level code and blocks that follow it, but not inside a
    `def`; constants, classes, top-level `def`s and `$globals` are visible
    everywhere. So A donates its column-0 assignments, constants,
    classes/modules, `def`s and globals; B's targets are the locals it
    assigns and the bare names it reads. A B use inside a `def` renamed to
    one of A's locals becomes a method call there — NameError, one of the
    error paths kept on purpose.

    Kinded draw (85%): a name B *calls* is replaced by one of A's `def`s,
    a constant by one of A's constants/classes, a value by one of A's
    top-level locals or globals. Ruby's own rule makes the value case the
    real edge: a bare name that was assigned earlier in the same scope is
    a local, so B's reads of A's top-level local read A's value.
    """

    LANGUAGE = "ruby"

    _DATAFLOW_KEYWORDS = frozenset({
        "BEGIN", "END", "alias", "and", "begin", "break", "case", "class",
        "def", "defined?", "do", "else", "elsif", "end", "ensure", "false",
        "for", "if", "in", "module", "next", "nil", "not", "or", "redo",
        "rescue", "retry", "return", "self", "super", "then", "true",
        "undef", "unless", "until", "when", "while", "yield", "__method__",
        "__FILE__", "__LINE__", "__dir__", "lambda", "proc", "loop", "puts",
        "print", "p", "pp", "require", "require_relative", "raise", "new",
        "attr_accessor", "attr_reader", "attr_writer", "include", "extend",
        "prepend", "private", "public", "protected", "module_function",
        "each", "map", "call", "to_s", "to_a", "to_i", "inspect", "size",
        "length", "freeze", "dup", "clone", "class", "send", "block_given?",
        "catch", "throw", "format", "sprintf", "Integer", "Float", "String",
        "Array", "Hash", "Object", "Kernel", "Comparable", "Enumerable",
        "Struct", "Proc", "Symbol", "Range", "Regexp", "Exception",
        "StandardError", "RuntimeError", "ArgumentError", "TypeError",
        "NameError", "NoMethodError", "GC", "ObjectSpace", "Marshal",
        "RubyVM", "Module", "Class", "BasicObject", "Method", "Encoding",
        "Time", "Math", "Rational", "Complex", "IO", "File", "Data",
    })

    _RB_ASSIGN_OP = r'\s*(?:\|\||&&|\*\*|<<|>>|[-+*/%|&^])?=(?![=~>])'
    _RB_TOP_LOCAL_RE = re.compile(r'^([a-z_]\w*)' + _RB_ASSIGN_OP, re.M)
    _RB_ANY_LOCAL_RE = re.compile(r'^\s*([a-z_]\w*)' + _RB_ASSIGN_OP, re.M)
    _RB_MULTI_ASSIGN_RE = re.compile(r'^\s*([a-z_]\w*(?:\s*,\s*\*?[a-z_]\w*)+)\s*=(?![=~>])', re.M)
    _RB_BLOCK_PARAM_RE = re.compile(r'(?:\bdo|\{)\s*\|([^|\n]*)\|')
    _RB_CONST_RE = re.compile(r'^([A-Z]\w*)\s*=(?![=~>])', re.M)
    # A method name may start with an uppercase letter — unusual, but
    # this corpus leans on it (`def S(*args)` as a constructor helper is
    # in every String test). Requiring lowercase left A with no callable
    # pool at all for those seeds, which was the largest single cause of
    # a pair getting no dataflow edge.
    _RB_DEF_RE = re.compile(r'^def\s+(?:self\.)?([A-Za-z_]\w*[?!]?)', re.M)
    _RB_CLASS_RE = re.compile(r'^(?:class|module)\s+([A-Z]\w*)', re.M)
    _RB_GVAR_RE = re.compile(r'(\$[a-z_]\w*)\s*=(?![=~>])')
    _RB_IVAR_ASSIGN_RE = re.compile(r'^\s*(@[a-z_]\w*)' + _RB_ASSIGN_OP, re.M)
    _RB_TOP_IVAR_RE = re.compile(r'^(@[a-z_]\w*)' + _RB_ASSIGN_OP, re.M)
    _RB_CALL_RE = re.compile(r'(?<![\w.:@$])([A-Za-z_]\w*[?!]?)\s*\(([^()\n]*)\)')
    # A command call: `assert_equal 3, 15 / 5`, `p x` -- a bare name at
    # statement start followed by an argument (not an operator, block
    # or assignment).
    _RB_CMD_CALL_RE = re.compile(r'^\s*([a-z_]\w*[?!]?)[ \t]+(?![-+*/%|&<>!?:.=]|do\b|\{|if\b|unless\b|while\b|until\b|rescue\b|and\b|or\b)([^\n]*\S)', re.M)
    _RB_DEF_SIG_RE = re.compile(r'^def\s+(?:self\.)?([A-Za-z_]\w*[?!]?)\s*(?:\(([^)]*)\))?', re.M)
    _RB_PREAMBLE_RE = re.compile(
        r'^(?:require(?:_relative)?\s+[\'"][^\'"\n]+[\'"]\s*'
        r'|#\s*(?:frozen_string_literal|coding|encoding|-\*-)[^\n]*)$')
    _RB_MAGIC_RE = re.compile(r'^#\s*(?:frozen_string_literal|coding|encoding|-\*-)')
    _KIND_AWARE_SHARE = 0.85
    _UNGATED_SHARE = 0.1

    def __init__(self, project_root="projects/ruby", lightweight: bool = False):
        self.project_root = project_root
        self.mutation = True
        self.mut = BaseMutator()
        self.lightweight = lightweight

    # ── preamble ─────────────────────────────────────────────────────

    def _split_preamble(self, code):
        """(body, preamble_lines): `require`s and magic comments go to the
        top of the fused file; a magic comment only works on line 1."""
        pre, body = [], []
        # The byte-order mark is legal only at the very start of a file;
        # concatenating two seeds that carry one puts it mid-file, where
        # Ruby reports it as an unexpected character.
        for line in code.replace("\ufeff", "").splitlines():
            if self._RB_PREAMBLE_RE.match(line.strip()) and line.strip():
                pre.append(line.strip())
            else:
                body.append(line)
        return "\n".join(body), pre

    def _merge_preambles(self, *pres):
        magic, reqs = [], []
        for pre in pres:
            for line in pre:
                if self._RB_MAGIC_RE.match(line):
                    # One frozen_string_literal directive; the first wins.
                    key = line.split(":")[0]
                    if not any(m.split(":")[0] == key for m in magic):
                        magic.append(line)
                elif line not in reqs:
                    reqs.append(line)
        return magic + reqs

    # ── dataflow hooks ───────────────────────────────────────────────

    def _dataflow_names(self, code: str) -> List[str]:
        code = self._strip_comments(code)
        names = []
        names += self._RB_ANY_LOCAL_RE.findall(code)
        for grp in self._RB_MULTI_ASSIGN_RE.findall(code):
            names += re.findall(r'[a-z_]\w*', grp)
        for grp in self._RB_BLOCK_PARAM_RE.findall(code):
            names += re.findall(r'(?<![\w=])[a-z_]\w*(?!\s*[=:])', grp)
        names += self._RB_IVAR_ASSIGN_RE.findall(code)
        names += self._RB_CONST_RE.findall(code)
        # Names B calls: `assert_equal(a, b)` renamed to one of A's `def`s
        # calls A's method with B's arguments (a real edge; arity-matched
        # in rename_across where A has a def of that arity).
        names += [n for n, _ in self._RB_CALL_RE.findall(code)]
        names += [n for n, _ in self._RB_CMD_CALL_RE.findall(code)]
        return [n for n in dict.fromkeys(names) if n not in self._DATAFLOW_KEYWORDS]

    def _toplevel_locals(self, code: str):
        """Local (and instance) variables assigned in top-level code.

        Not just column zero. Ruby scopes a local to its method or to the
        top level, *not* to the `if`/`while`/`begin` block it was
        assigned in, so `if c\n  x = 1\nend` leaves `x` visible to
        everything after it — including a second program concatenated
        below. Only a `def`/`class`/`module` body (a new scope) and a
        block parameter (local to its block) are excluded. Restricting
        this to column zero left A with no pool to donate on most of the
        bootstraptest half of the corpus, where the whole program is one
        indented block.
        """
        clean = self._strip_comments(code)
        spans = self._def_spans(clean)
        binders = [m.span() for m in self._RB_BINDER_RE.finditer(clean)]
        out = set()
        for rx in (self._RB_ANY_LOCAL_RE, self._RB_IVAR_ASSIGN_RE):
            for m in rx.finditer(clean):
                pos = m.start(1)
                if any(a <= pos < b for a, b in spans) or any(a <= pos < b for a, b in binders):
                    continue
                out.add(m.group(1))
        return out

    def _visible_dataflow_names(self, code: str):
        clean = self._strip_comments(code)
        vis = self._toplevel_locals(code)
        vis |= set(self._RB_CONST_RE.findall(clean))
        vis |= set(self._RB_CLASS_RE.findall(clean))
        vis |= set(self._RB_DEF_RE.findall(clean))
        vis |= set(self._RB_GVAR_RE.findall(clean))
        return {n for n in vis if n not in self._DATAFLOW_KEYWORDS}

    _RB_BINDER_RE = re.compile(r'(?:\bdo|\{)\s*\|[^|\n]*\||^\s*def\s+[\w.?!]+\s*\([^)\n]*\)', re.M)

    @staticmethod
    def _def_spans(code):
        """Character spans of `def ... end` bodies: a top-level local or
        instance variable of A is not visible inside them."""
        from .state_analysis import _lexical_mask, _ruby_line_state
        lines = code.splitlines()
        if not lines:
            return []
        mask = _lexical_mask(code, "ruby")
        offsets, off = [], 0
        for ln in lines:
            offsets.append(off)
            off += len(ln) + 1
        depths, _ = _ruby_line_state(lines, mask, offsets)
        spans, i = [], 0
        while i < len(lines):
            if re.match(r'^\s*def\b', lines[i]) and not re.match(r'^\s*def\s+[\w.?!]+(?:\s*\([^)]*\))?\s*=(?!=)', lines[i]):
                base = depths[i - 1] if i > 0 else 0
                j = i
                while j < len(lines) and depths[j] > base:
                    j += 1
                spans.append((offsets[i], offsets[j] if j < len(lines) else len(code)))
                i = j + 1
            else:
                i += 1
        return spans

    def _dataflow_replace(self, code: str, old: str, new: str) -> str:
        """Rename use sites only: not after `.`/`::` (a method or a scoped
        constant), not a `:sym`, not a `key:` argument, not the name in a
        `def`, not a block or method parameter binder, and not on a
        comment line. A local or instance variable target is not visible
        inside a `def`, so uses there are taken only when B has no other."""
        if old[:1] in "$@":
            pat = re.compile(re.escape(old) + r'(?![\w?!])')
        else:
            pat = re.compile(r'(?<![\w.:@$])' + re.escape(old) + r'(?![\w?!])(?!\s*:(?!:))')
        binders = [m.span() for m in self._RB_BINDER_RE.finditer(code)]
        scoped = new[:1] == "@" or (new[:1].islower() and not new.endswith(("?", "!"))
                                    and not re.search(r'^def\s+(?:self\.)?' + re.escape(new) + r'\b', code, re.M))
        def_spans = self._def_spans(code) if scoped else []
        matches, lhs, in_def = [], [], []
        for m in pat.finditer(code):
            ls = code.rfind("\n", 0, m.start()) + 1
            line_head = code[ls:m.start()]
            if line_head.lstrip().startswith("#") or re.search(r'\bdef\s+(?:self\.)?$', line_head):
                continue
            if any(a <= m.start() < b for a, b in binders):
                continue
            if any(a <= m.start() < b for a, b in def_spans):
                in_def.append(m)
                continue
            # An assignment's left side is a definition, not a use:
            # renaming it leaves B's later reads dangling ("uninitialized
            # constant", NameError). Uses first; the LHS only when B
            # never reads the name.
            if re.match(r'\s*(?:\|\||&&|\*\*|<<|>>|[-+*/%|&^])?=(?![=~>])', code[m.end():m.end() + 4]):
                lhs.append(m)
            else:
                matches.append(m)
        matches = matches or lhs or in_def
        if not matches:
            return code
        n = min(pick_occurrence_count(), len(matches))
        chosen = sorted(random.sample(matches, n), key=lambda m: m.start(), reverse=True)
        for m in chosen:
            code = code[:m.start()] + new + code[m.end():]
        return code

    def _kind(self, name, code):
        if name[:1] == "@":
            return "ivar"
        # An uppercase name followed by `(` is a method call, not a
        # constant reference: `S('x')` calls `def S`, and pairing it with
        # one of A's constants would be a "wrong number of arguments" or
        # a "not a class" error rather than an edge.
        if re.search(r'(?<![\w.:@$])' + re.escape(name) + r'\s*\(', code):
            return "callable"
        if name[:1].isupper():
            return "const"
        if re.search(r'^\s*' + re.escape(name) + r'[ \t]+(?![-+*/%|&<>!?:.=]|do\b|\{)\S', code, re.M):
            return "callable"
        return "value"

    @staticmethod
    def _arity(arglist):
        arglist = arglist.strip()
        if not arglist:
            return 0
        depth, n = 0, 1
        for ch in arglist:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            elif ch == "," and depth == 0:
                n += 1
        return n

    # What a name was assigned, where the right-hand side says so
    # plainly. Ruby is dynamically typed, so this is the same trick the C
    # adapter's _infer_c_var_types plays: pair like with like where the
    # corpus makes the type obvious ("undefined method for an instance of
    # Array/String/Hash" was the largest group of real-edge failures),
    # and fall back to any value when it does not.
    _RB_TYPE_PATTERNS = (
        ("string", re.compile(r'^\s*(?:["\']|%[qQwWi]?[\[({<]|<<[~-]?["\'A-Z]|'
                              r'String\.new|\.to_s\b|sprintf\(|format\()')),
        ("symbol", re.compile(r'^\s*:(?![:=])')),
        ("array", re.compile(r'^\s*(?:\[|Array\.new|%[wWi][\[({<]|\.to_a\b|'
                             r'\.map\b|\.select\b|\.sort\b|\.each_slice\b)')),
        ("hash", re.compile(r'^\s*(?:\{\s*(?:["\':]|\w+:)|Hash\.new|\.to_h\b)')),
        ("range", re.compile(r'^\s*(?:\(?\s*[\d\'"][^\n]*\.\.\.?|Range\.new)')),
        ("integer", re.compile(r'^\s*-?\d+(?![.\d])')),
        ("float", re.compile(r'^\s*-?\d+\.\d')),
        ("proc", re.compile(r'^\s*(?:->|lambda\b|proc\b|Proc\.new)')),
        ("class", re.compile(r'^\s*(?:Class\.new|Struct\.new|Data\.define|Module\.new)')),
    )
    _TYPED_RENAME_SHARE = 0.9

    def _infer_rb_types(self, code):
        """{name: type} for names whose assignment gives the type away."""
        clean = self._strip_comments(code)
        out = {}
        for m in self._RB_ANY_LOCAL_RE.finditer(clean):
            nl = clean.find("\n", m.end())
            rhs = clean[m.end():nl if nl != -1 else len(clean)]
            for tname, rx in self._RB_TYPE_PATTERNS:
                if rx.match(rhs):
                    out[m.group(1)] = tname
                    break
        return out

    def rename_across(self, code_a: str, code_b: str, names_a=None, names_b=None):
        names_a = names_a or self._dataflow_names(code_a)
        names_b = names_b or self._dataflow_names(code_b)
        names_a = [n for n in names_a if n not in self._DATAFLOW_KEYWORDS]
        names_b = [n for n in names_b if n not in self._DATAFLOW_KEYWORDS]
        if names_b and random.random() < self._KIND_AWARE_SHARE:
            clean_a = self._strip_comments(code_a)
            types_a, types_b = self._infer_rb_types(code_a), self._infer_rb_types(code_b)
            # Several B names are tried: a callable B name has no partner
            # in an A without `def`s, and the plain draw would then pair
            # it with an ivar or a local ("undefined method '@verbose'",
            # the largest dataflow failure class of the first measurement).
            for var_b in random.sample(names_b, min(len(names_b), 8)):
                kind = self._kind(var_b, code_b)
                if kind == "const":
                    pool = self._RB_CONST_RE.findall(clean_a) + self._RB_CLASS_RE.findall(clean_a)
                elif kind == "ivar":
                    pool = [n for n in self._toplevel_locals(code_a) if n.startswith("@")]
                elif kind == "callable":
                    defs = self._RB_DEF_SIG_RE.findall(clean_a)
                    call = re.search(r'(?<![\w.:@$])' + re.escape(var_b) + r'\s*\(([^()\n]*)\)', code_b) \
                        or re.search(r'^\s*' + re.escape(var_b) + r'[ \t]+(?![-+*/%|&<>!?:.=]|do\b|\{)([^\n]*\S)', code_b, re.M)
                    want = self._arity(call.group(1)) if call else None
                    # Same arity, else a def whose parameter list can
                    # absorb the call (splat / optional / keyword rest):
                    # "wrong number of arguments" was 22% of the combined
                    # failures when any def would do.
                    pool = [n for n, params in defs if want is None or self._arity(params) == want] \
                        or [n for n, params in defs if re.search(r'\*|=|\.\.\.', params)]
                else:
                    # A value read becomes a call of one of A's argument-
                    # less methods: B consumes what A's method returns.
                    pool = (sorted(self._toplevel_locals(code_a))
                            + self._RB_GVAR_RE.findall(clean_a)
                            + [n for n, params in self._RB_DEF_SIG_RE.findall(clean_a)
                               if not params.strip() and not n.endswith(("?", "!"))])
                pool = [n for n in dict.fromkeys(pool) if n != var_b and n not in self._DATAFLOW_KEYWORDS]
                if kind in ("value", "ivar"):
                    want = types_b.get(var_b)
                    if want and random.random() < self._TYPED_RENAME_SHARE:
                        pool = [n for n in pool if types_a.get(n) == want] or pool
                if not pool:
                    continue
                var_a = random.choice(pool)
                renamed = self._dataflow_replace(code_b, var_b, var_a)
                if renamed != code_b:
                    return code_a, self._tag_renamed_lines(code_b, renamed)
            # No kinded partner for any B name: the plain draw below can
            # only pair a call with a value or a value with a method, so
            # only the ungated share proceeds.
            if random.random() >= self._UNGATED_SHARE:
                return code_a, code_b
        return super().rename_across(code_a, code_b, names_a, names_b)

    # ── instrumentation ─────────────────────────────────────────────

    def _instrumentation_ruby(self, names):
        """Phase-directed probes appended after the fused body, each
        wrapped so it cannot fail the child on its own: object-graph
        stress (compaction, full GC) over whatever the two programs left
        behind, and round trips of a fused value through Marshal / dup /
        freeze — the paths where a VM invariant broken earlier shows."""
        if not names or random.random() < 0.5:
            return ""
        v = random.choice(names)
        # Aimed at the subsystems that carry Ruby's invariants rather than
        # at the value itself: the object-shape transitions an instance
        # variable write drives, the global method cache that a singleton
        # class or a `define_method` invalidates, compaction moving an
        # object under a live reference, and the frozen/refinement checks.
        # The first finding on this target was exactly a method-cache
        # invariant, reached through `Method#to_s`.
        primitives = [
            "GC.start(full_mark: true, immediate_sweep: true)",
            "GC.compact if GC.respond_to?(:compact)",
            f"Marshal.load(Marshal.dump({v}))",
            f"{v}.dup.freeze; {v}.clone(freeze: false)",
            f"ObjectSpace.each_object({v}.class).first(50).each(&:inspect)",
            f"{v}.frozen? || {v}.instance_variables.each {{ |iv| {v}.instance_variable_get(iv) }}",
            f"RubyVM::InstructionSequence.compile({v}.to_s).to_a rescue nil",
            f"{v}.method(:inspect).owner; {v}.singleton_methods",
        ]
        picks = random.sample(primitives, random.randint(1, 3))
        # One physical line, deliberately. In a strategy chain this block
        # is appended to the dataflow child and *then* state fusion cuts
        # that child in two, and a cut inside a multi-line
        # `begin ... end` would leave half of it on each side of the
        # other program's text. Worth 0.6 of a point on the combined
        # column, measured on one sample with the same 300 pairs.
        body = "; ".join(picks)
        return f"\nbegin {body}; rescue Exception; end  {self._tag('dataflow')}\n"

    # ── fuse ─────────────────────────────────────────────────────────

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        sa, sb = parent_a.content, parent_b.content
        if self.mutation:
            sa, sb = self.mut.mutate(sa), self.mut.mutate(sb)
        a_body, a_pre = self._split_preamble(sa)
        b_body, b_pre = self._split_preamble(sb)

        # Ruby runs a file top to bottom, so a name is only defined for
        # the code below its definition. The side that donates the name
        # therefore goes first: when A has nothing at file scope and B
        # has, B donates and B's text leads (the same order rule as the
        # C adapter after its direction swap).
        swapped = False
        if not self._visible_dataflow_names(a_body) and self._visible_dataflow_names(b_body) \
                and random.random() < self._VISIBLE_RENAME_SHARE:
            swapped = True
            a_body, b_body = b_body, a_body
            a_pre, b_pre = b_pre, a_pre
        before_a, before_b = a_body, b_body
        a_body, b_body = self.rename_across(a_body, b_body)
        renamed_any = a_body != before_a or b_body != before_b

        pre = self._merge_preambles(a_pre, b_pre)
        content = ("\n".join(pre) + "\n\n" if pre else "") + a_body.rstrip("\n") + "\n\n" + b_body.rstrip("\n") + "\n"
        content += self._instrumentation_ruby(sorted(self._toplevel_locals(a_body)))
        return Seed(content=content, metadata={
            "parents": [parent_a.id, parent_b.id],
            "type": "ruby",
            "extension": ".rb",
            "mode": ("df_ba" if swapped else "df_ab") if renamed_any else "df_none_ab",
            "description": f"Fused {parent_a.id} + {parent_b.id}",
        })


class RubyStateFusionStrategy(RubyFusionStrategy):
    """State fusion for Ruby (core/state_analysis.py): the four-segment
    interleave over `end`-delimited blocks. Segment boundaries are the
    lines after which every `def`/`class`/`if`/`do`…`end` and every
    bracket is closed and no heredoc is open (see
    _compute_segment_boundaries's ruby branch)."""

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_state_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [self._build_state_fused(parent_a, parent_b, "ab"),
                self._build_state_fused(parent_b, parent_a, "ba")]

    def _state_prepare(self, host: Seed, donor: Seed):
        host_src, donor_src = host.content, donor.content
        if self.mutation:
            host_src, donor_src = self.mut.mutate(host_src), self.mut.mutate(donor_src)
        host_body, host_pre = self._split_preamble(host_src)
        donor_body, donor_pre = self._split_preamble(donor_src)
        return host_body, donor_body, self._merge_preambles(host_pre, donor_pre)

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        return {"type": "ruby", "extension": ".rb"}


class RubyDeclarationFusionStrategy(RubyFusionStrategy):
    """Declaration fusion for Ruby: a class or module the donor declares
    is copied to the front of the host and wired into one of the host's
    class declarations — as its superclass, or through `include` /
    `prepend` / `extend` for a module. Ruby resolves all of that when the
    `class` statement (or `Class.new`) runs: ancestor linearisation, the
    `inherited` / `included` / `prepended` hooks, method-cache
    invalidation and the "superclass mismatch" check happen before a
    single method is called — the interpreter-side analogue of a
    compile-time-only declaration check.

    Donors: `class X` / `module X` at any nesting, and `X = Class.new`,
    `Module.new`, `Struct.new`, `Data.define` assigned to a constant.
    Hosts: a `class X` header, a `Class.new` expression, or a block-less
    `Struct.new(...)`.
    """

    _RB_DECL_HEAD_RE = re.compile(
        r'^(\s*)(?:(class|module)\s+([A-Z]\w*(?:::[A-Z]\w*)*)(\s*<\s*[A-Z][\w:.()]*)?'
        r'|([A-Z]\w*)\s*=\s*(Class|Module|Struct|Data)\.(?:new|define)\b)')
    _RB_CLASS_NEW_RE = re.compile(r'\bClass\.new\b(\s*\(([^()\n]*)\))?(\s*(\{|do\b[^\n]*))?')
    _RB_STRUCT_NEW_RE = re.compile(r'\bStruct\.new\s*\([^()\n]*\)(?!\s*(?:\{|do\b))')

    @classmethod
    def _decl_blocks(cls, code):
        """[(kind, name, start, end)] — kind is "class" or "module"; the
        block spans the declaration to the line where its keyword depth
        and bracket depth return to what they were before it."""
        from .state_analysis import _lexical_mask, _paren_depth_prefix, _ruby_line_state
        lines = code.splitlines()
        if not lines:
            return []
        mask = _lexical_mask(code, "ruby")
        offsets, off = [], 0
        for ln in lines:
            offsets.append(off)
            off += len(ln) + 1
        depths, unsafe = _ruby_line_state(lines, mask, offsets)
        paren = _paren_depth_prefix(code, mask)
        out = []
        for i, line in enumerate(lines):
            m = cls._RB_DECL_HEAD_RE.match(line)
            if not m or line.lstrip().startswith("class <<"):
                continue
            if m.group(2):
                kind, name = m.group(2), m.group(3)
            else:
                kind = "module" if m.group(6) == "Module" else "class"
                name = m.group(5)
            base_depth = depths[i - 1] if i > 0 else 0
            base_paren = paren[offsets[i]]
            for j in range(i, len(lines)):
                end_off = min(offsets[j] + len(lines[j]), len(paren) - 1)
                if depths[j] == base_depth and paren[end_off] == base_paren and not unsafe[j]:
                    out.append((kind, name.split("::")[-1], i, j))
                    break
        return out

    # `obj = Foo.new` / `@obj = Foo.new`: the host binds an instance of
    # some class. Two declaration-time operations attach a donor to it —
    # `obj.extend(M)` builds a singleton class with M in its ancestry,
    # and reopening the class it names splices the donor into the real
    # ancestor chain. Both run their checks (ancestor linearisation,
    # `extended`/`included` hooks, method-cache invalidation) the moment
    # the statement is reached, before any method of either program is
    # called.
    _RB_OBJ_ASSIGN_RE = re.compile(
        r'^(\s*)((?:@@|@)?[a-z_]\w*)\s*=\s*([A-Z]\w*(?:::[A-Z]\w*)*)\.new\b')
    #: How often a donor that *does* declare a class or module donates a
    #: module built from its methods instead. Both are declarations; the
    #: built one reaches the six pairs in seven where the donor declares
    #: nothing at all.
    _DEFS_MODULE_SHARE = 0.5

    def _host_sites(self, code):
        sites = []
        for i, line in enumerate(code.splitlines()):
            m = self._RB_DECL_HEAD_RE.match(line)
            if m and m.group(2) == "class" and not line.lstrip().startswith("class <<"):
                sites.append(("class", i))
            elif self._RB_CLASS_NEW_RE.search(line):
                sites.append(("Class.new", i))
            elif self._RB_STRUCT_NEW_RE.search(line):
                sites.append(("Struct.new", i))
            elif self._RB_OBJ_ASSIGN_RE.match(line):
                sites.append(("obj_assign", i))
        return sites

    # A top-level `def` at column zero, to its column-zero `end` (or the
    # end of a one-line `def f; ...; end`).
    _RB_TOP_DEF_RE = re.compile(r'^def\s+([a-z_]\w*[?!=]?)')

    @classmethod
    def _defs_module(cls, code, tag):
        """(module_text, module_name) built from the donor's top-level
        method definitions, or (None, None).

        Only 13% of this corpus opens a `class` or `module` — it is
        mostly expression-level test scripts — so a strategy that needs a
        declared type to donate has nothing to work with for six pairs in
        seven. A module built from the donor's own methods is still a
        *declaration*: including it runs ancestor linearisation, the
        `included` hook and the method-cache invalidation at the moment
        the `include` statement is reached, before either program's code
        calls anything. The same widening the Fortran adapter's
        decl_component and the PHP adapter's decl_instantiate made.
        """
        lines = code.splitlines()
        picked, i = [], 0
        while i < len(lines):
            if cls._RB_TOP_DEF_RE.match(lines[i]):
                one_line = re.match(r'^(def\s.*?\bend)\b', lines[i].rstrip())
                if one_line:
                    # `def f; ...; end; f(5)` — the call after the `end`
                    # is top-level code, and carrying it into the module
                    # body runs it at module-definition time against an
                    # instance method that has no receiver there.
                    picked.append([one_line.group(1)])
                    i += 1
                    continue
                if lines[i].rstrip().endswith("end"):
                    picked.append(lines[i:i + 1])
                    i += 1
                    continue
                for j in range(i + 1, len(lines)):
                    if lines[j].rstrip() == "end":
                        picked.append(lines[i:j + 1])
                        i = j + 1
                        break
                else:
                    i += 1
            else:
                i += 1
        if not picked:
            return None, None
        name = f"FflMod_{tag}"
        body = []
        for block in picked[:6]:
            body += ["  " + l for l in block]
        return "\n".join([f"module {name}"] + body + ["end"]), name

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        host = self._host_sites(self._split_preamble(parent_a.content)[0])
        if not host:
            return False
        donor = self._split_preamble(parent_b.content)[0]
        return bool(self._decl_blocks(donor)) or bool(self._defs_module(donor, "x")[0])

    def _wire(self, line, kind_host, donor_kind, donor_name):
        """The host line with the donor wired into its declaration.
        Returns (new_lines, applied) or (None, None)."""
        tag = self._tag("declaration")
        if kind_host == "class":
            if donor_kind == "class":
                m = self._RB_DECL_HEAD_RE.match(line)
                if m.group(4):
                    new = self._RB_DECL_HEAD_RE.sub(
                        lambda mm: f"{mm.group(1)}class {mm.group(3)} < {donor_name}", line, count=1)
                    return [f"{new}  {tag}"], "superclass_replaced"
                new = re.sub(r'^(\s*class\s+[A-Z][\w:]*)', rf'\1 < {donor_name}', line, count=1)
                return [f"{new}  {tag}"], "superclass"
            # A one-line class (`class Foo; def x; end; end`) closes on
            # this same line, so a mixin appended below it would land at
            # top level — where `include` mixes into Object instead, a
            # different operation from the one this mode reports.
            if re.search(r'(?<![\w.:@$])end\b', re.sub(r'#[^\n]*', '', line)):
                return None, None
            verb = random.choices(["include", "prepend", "extend"], weights=(6, 2, 2))[0]
            indent = line[:len(line) - len(line.lstrip())]
            return [line, f"{indent}  {verb} {donor_name}  {tag}"], verb
        if kind_host == "Class.new":
            m = self._RB_CLASS_NEW_RE.search(line)
            if donor_kind == "class":
                new = line[:m.start()] + f"Class.new({donor_name})" + (m.group(3) or "") + line[m.end():]
                return [f"{new}  {tag}"], "class_new_superclass"
            verb = random.choice(["include", "prepend"])
            if m.group(4) == "{":
                new = line[:m.end()] + f" {verb} {donor_name};" + line[m.end():]
                return [f"{new}  {tag}"], f"class_new_{verb}"
            if m.group(4):                                  # `do ...` block
                indent = line[:len(line) - len(line.lstrip())]
                return [line, f"{indent}  {verb} {donor_name}  {tag}"], f"class_new_{verb}"
            new = line[:m.end()] + f" {{ {verb} {donor_name} }}" + line[m.end():]
            return [f"{new}  {tag}"], f"class_new_{verb}"
        if kind_host == "Struct.new" and donor_kind == "module":
            m = self._RB_STRUCT_NEW_RE.search(line)
            new = line[:m.end()] + f" {{ include {donor_name} }}" + line[m.end():]
            return [f"{new}  {tag}"], "struct_include"
        if kind_host == "obj_assign":
            m = self._RB_OBJ_ASSIGN_RE.match(line)
            indent, var, cls = m.group(1), m.group(2), m.group(3)
            if donor_kind == "module":
                if random.random() < 0.5:
                    # Singleton class: the object alone gains the donor.
                    return [line, f"{indent}{var}.extend({donor_name})  {tag}"], "extend_object"
                # Reopening the class puts the donor in the ancestry of
                # every instance, and re-runs the linearisation.
                return [f"{indent}class {cls}; include {donor_name}; end  {tag}",
                        line], "reopen_include"
            # A class donor cannot be mixed in, but a subclass of it
            # declared here still runs the inheritance checks and the
            # `inherited` hook, and the host's binding then holds one.
            return [f"{indent}class FflSub_{donor_name} < {donor_name}; end  {tag}",
                    line, f"{indent}{var} = FflSub_{donor_name}.allocate  {tag}"], "subclass"
        return None, None

    def _build_declaration_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
        host_src, donor_src = host.content, donor.content
        if self.mutation:
            host_src, donor_src = self.mut.mutate(host_src), self.mut.mutate(donor_src)
        host_body, host_pre = self._split_preamble(host_src)
        donor_body, donor_pre = self._split_preamble(donor_src)
        pre = self._merge_preambles(host_pre, donor_pre)
        applied = None
        lines = host_body.splitlines()
        sites = self._host_sites(host_body)
        blocks = self._decl_blocks(donor_body)
        mod_text, mod_name = (None, None)
        if not blocks or random.random() < self._DEFS_MODULE_SHARE:
            mod_text, mod_name = self._defs_module(donor_body, donor.id[:6])
        if sites and (blocks or mod_text):
            if mod_text and (not blocks or random.random() < self._DEFS_MODULE_SHARE):
                dkind, dname = "module", mod_name
                donor_lines = mod_text.splitlines()
            else:
                dkind, dname, ds, de = random.choice(blocks)
                donor_lines = donor_body.splitlines()[ds:de + 1]
                indent = len(donor_lines[0]) - len(donor_lines[0].lstrip())
                donor_lines = [l[indent:] if l[:indent].strip() == "" else l.lstrip()
                               for l in donor_lines]
            hkind, hi = random.choice(sites)
            new_lines, applied = self._wire(lines[hi], hkind, dkind, dname)
            if new_lines:
                if applied and dkind == "module" and mod_text and dname == mod_name:
                    applied = f"defs_{applied}"
                lines[hi:hi + 1] = new_lines
                # The donor's *whole half* goes first, not just the
                # declaration that was wired in. Copying the block alone
                # left the child holding 31% of the donor's lines on
                # average — the lowest retention of any strategy here —
                # and any name the block referred to from elsewhere in
                # its own file was gone. The TypeScript adapter made the
                # same change for the same reason and its declaration
                # column rose 17 points; V8's has always assembled
                # donor-then-host. The declaration must still precede
                # the host's use of it, which this ordering gives.
                if mod_text and dname == mod_name:
                    head = donor_body.splitlines() + [""] + list(donor_lines)
                else:
                    head = list(donor_body.splitlines())
                    if 0 <= ds < len(head):
                        head[ds] = f"{head[ds]}  {self._tag('declaration')}"
                lines[0:0] = head + [""]
        fused = "\n".join(lines)
        content = ("\n".join(pre) + "\n\n" if pre else "") + fused.rstrip("\n") + "\n"
        return Seed(content=content, metadata={
            "parents": [host.id, donor.id],
            "type": "ruby",
            "extension": ".rb",
            "mode": f"decl_{applied or 'none'}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({direction})",
        })

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_declaration_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [self._build_declaration_fused(parent_a, parent_b, "ab"),
                self._build_declaration_fused(parent_b, parent_a, "ba")]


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


class TypeScriptStateFusionStrategy(TypeScriptFusionStrategy):
    """State fusion for TypeScript (core/state_analysis.py): the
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

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_state_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [self._build_state_fused(parent_a, parent_b, "ab"),
                self._build_state_fused(parent_b, parent_a, "ba")]


class TypeScriptDeclarationFusionStrategy(TypeScriptFusionStrategy):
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

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_declaration_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [self._build_declaration_fused(parent_a, parent_b, "ab"),
                self._build_declaration_fused(parent_b, parent_a, "ba")]


# ==========================================
# R Specific Fusion Strategy
# ==========================================

class RFusionStrategy(FusionStrategy):
    """R (projects/r). Seeds are *executed*, so "valid" means the fused
    script ran to completion (projects/r/config.yaml).

    R has one scope rule that decides what a rename can reach: an
    assignment anywhere in top-level code creates a global, including
    inside an `if`/`for`/`while` body, because R scopes to the function
    and not to the block. Only a `function(...) { ... }` body is a new
    scope. So A donates every name it assigns outside a function body,
    and B's uses of it really do read A's value once the two halves are
    concatenated.

    The kinded draw (85%) is CPython's: a name B *calls* is replaced by
    one of A's functions, a name B uses as a value by one of A's values.
    "attempt to apply non-function" is R's version of "'X' object is not
    callable", and it is raised before the call's arguments are even
    evaluated.
    """

    LANGUAGE = "r"

    _DATAFLOW_KEYWORDS = frozenset({
        "if", "else", "for", "while", "repeat", "function", "return",
        "break", "next", "in", "TRUE", "FALSE", "NULL", "NA", "Inf", "NaN",
        "NA_integer_", "NA_real_", "NA_character_", "Recall", "on.exit",
        "library", "require", "requireNamespace", "invisible", "print",
        "cat", "paste", "paste0", "c", "list", "vector", "matrix", "array",
        "data.frame", "length", "names", "dim", "nrow", "ncol", "sum",
        "mean", "seq", "seq_len", "seq_along", "rep", "which", "sapply",
        "lapply", "vapply", "mapply", "apply", "Reduce", "Filter", "Map",
        "do.call", "stopifnot", "identical", "all.equal", "is.null",
        "class", "attr", "attributes", "structure", "inherits", "setClass",
        "setGeneric", "setMethod", "setValidity", "new", "slot", "methods",
        "UseMethod", "NextMethod", "standardGeneric", "suppressWarnings",
        "tryCatch", "try", "stop", "warning", "message", "quote", "eval",
        "parse", "deparse", "substitute", "match.arg", "missing", "nargs",
        "Sys.time", "set.seed", "options", "environment", "globalenv",
        "T", "F", "pi", "letters", "LETTERS", "x", "i",
    })

    _R_ASSIGN_RE = re.compile(
        r'^(\s*)([A-Za-z._][\w._]*)\s*(<<?-|=(?!=))', re.M)
    _R_FUN_ASSIGN_RE = re.compile(
        r'^\s*([A-Za-z._][\w._]*)\s*(?:<<?-|=(?!=))\s*function\s*\(', re.M)
    _R_ARROW_RIGHT_RE = re.compile(r'->>?\s*([A-Za-z._][\w._]*)')
    _R_CALL_RE = re.compile(r'(?<![\w._$@])([A-Za-z._][\w._]*)\s*\(')
    _KIND_AWARE_SHARE = 0.85
    _UNGATED_SHARE = 0.1

    def __init__(self, project_root="projects/r", lightweight: bool = False):
        self.project_root = project_root
        self.mutation = True
        self.mut = BaseMutator()
        self.lightweight = lightweight

    # ── scope ────────────────────────────────────────────────────────

    @staticmethod
    def _function_spans(code):
        """Character spans of `function(...) { ... }` bodies — R's only
        block that introduces a scope. An assignment inside one is local
        to the call, so it is not a name A can donate."""
        spans = []
        for m in re.finditer(r'\bfunction\s*\(', code):
            i, depth = m.end() - 1, 0
            n = len(code)
            while i < n:                       # skip the formals
                if code[i] == "(":
                    depth += 1
                elif code[i] == ")":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
            while i < n and code[i] in " \t\n":
                i += 1
            if i < n and code[i] == "{":
                depth, start = 0, i
                while i < n:
                    if code[i] == "{":
                        depth += 1
                    elif code[i] == "}":
                        depth -= 1
                        if depth == 0:
                            spans.append((start, i + 1))
                            break
                    i += 1
            elif i < n:                        # one-expression body
                nl = code.find("\n", i)
                spans.append((i, nl if nl != -1 else n))
        return spans

    def _toplevel_names(self, code):
        """Names assigned in top-level code (any indentation, outside a
        function body) — R's globals."""
        clean = self._strip_comments(code)
        spans = self._function_spans(clean)
        out = set()
        for m in self._R_ASSIGN_RE.finditer(clean):
            if not any(a <= m.start(2) < b for a, b in spans):
                out.add(m.group(2))
        for m in self._R_ARROW_RIGHT_RE.finditer(clean):
            if not any(a <= m.start(1) < b for a, b in spans):
                out.add(m.group(1))
        return {n for n in out if n not in self._DATAFLOW_KEYWORDS}

    def _toplevel_functions(self, code):
        clean = self._strip_comments(code)
        spans = self._function_spans(clean)
        return {m.group(1) for m in self._R_FUN_ASSIGN_RE.finditer(clean)
                if not any(a <= m.start(1) < b for a, b in spans)
                and m.group(1) not in self._DATAFLOW_KEYWORDS}

    # ── dataflow hooks ───────────────────────────────────────────────

    def _dataflow_names(self, code: str) -> List[str]:
        clean = self._strip_comments(code)
        names = [m.group(2) for m in self._R_ASSIGN_RE.finditer(clean)]
        names += self._R_ARROW_RIGHT_RE.findall(clean)
        names += self._R_CALL_RE.findall(clean)
        return [n for n in dict.fromkeys(names) if n not in self._DATAFLOW_KEYWORDS]

    def _visible_dataflow_names(self, code: str):
        return self._toplevel_names(code)

    def _dataflow_replace(self, code: str, old: str, new: str) -> str:
        """Rename use sites: never after `$`, `@` or `::` (a component or
        a namespaced name), never a `name =` argument label, never the
        left side of the assignment that defines it, and never in a
        comment."""
        pat = re.compile(r'(?<![\w._$@])' + re.escape(old) + r'(?![\w._])')
        matches, lhs = [], []
        for m in pat.finditer(code):
            ls = code.rfind("\n", 0, m.start()) + 1
            head = code[ls:m.start()]
            if head.lstrip().startswith("#"):
                continue
            if re.match(r'\s*::', code[m.end():]):
                continue
            tail = code[m.end():m.end() + 4]
            # `f(name = value)` is an argument label, not a use of `name`.
            if re.match(r'\s*=(?!=)', tail) and not re.match(r'^\s*$', head) \
                    and head.rstrip().endswith((",", "(")):
                continue
            if re.match(r'\s*(?:<<?-|=(?!=))', tail):
                lhs.append(m)
            else:
                matches.append(m)
        matches = matches or lhs
        if not matches:
            return code
        n = min(pick_occurrence_count(), len(matches))
        for m in sorted(random.sample(matches, n), key=lambda x: x.start(), reverse=True):
            code = code[:m.start()] + new + code[m.end():]
        return code

    def _kind(self, name, code):
        if re.search(r'(?<![\w._$@])' + re.escape(name) + r'\s*\(', code):
            return "callable"
        return "value"

    # What a name was assigned, when the right-hand side says so plainly.
    # R is dynamically typed, so this is the same trick the C adapter's
    # _infer_c_var_types plays: pair like with like where the corpus
    # makes the type obvious, and fall back to any value otherwise.
    _R_TYPE_PATTERNS = (
        ("character", re.compile(r'^\s*(?:["\']|c\s*\(\s*["\']|paste0?\s*\(|'
                                 r'sprintf\s*\(|format\s*\(|letters\b|LETTERS\b|month\.name\b)')),
        ("logical", re.compile(r'^\s*(?:TRUE\b|FALSE\b|T\b|F\b|is\.\w+\s*\(|'
                               r'c\s*\(\s*(?:TRUE|FALSE)\b|!)')),
        ("list", re.compile(r'^\s*(?:list\s*\(|data\.frame\s*\(|as\.list\s*\(|'
                            r'split\s*\(|lapply\s*\(|strsplit\s*\()')),
        ("function", re.compile(r'^\s*function\s*\(')),
        ("numeric", re.compile(r'^\s*(?:-?\d|c\s*\(\s*-?[\d.]|seq\w*\s*\(|rep\s*\(|'
                               r'r(?:norm|unif|pois|binom|exp|gamma|beta|cauchy|t|chisq)\s*\(|'
                               r'numeric\s*\(|1:|matrix\s*\(|array\s*\(|sum\s*\(|mean\s*\(|'
                               r'length\s*\(|sample\s*\(|apply\s*\(|colSums\s*\(|rowSums\s*\(|'
                               r'sapply\s*\(|vapply\s*\(|nchar\s*\(|which\s*\(|round\s*\()')),
        # The four kinds this corpus is actually made of, past the
        # primitives: R's documentation examples are statistics, and 40%
        # of top-level names had no inferred type at all — the misses
        # were dominated by fitted models (lm/glm/nls and everything
        # derived from them), factors, graphics objects and connections.
        # Pairing a model with a model keeps `coef(x)`/`predict(x)`
        # working in the other half; pairing one with a number does not.
        ("model", re.compile(r'^\s*(?:lm|glm|nls|aov|loess|lqs|rlm|gam|arima|princomp|'
                             r'prcomp|kmeans|hclust|dist|density|ecdf|smooth\.spline|'
                             r'update|anova|summary|predict|fitted|resid(?:uals)?|coef)\s*\(')),
        ("factor", re.compile(r'^\s*(?:factor|as\.factor|cut|gl|interaction|droplevels)\s*\(')),
        ("grob", re.compile(r'^\s*(?:\w*[Gg]rob|gpar|unit|viewport|par|trellis\.\w+)\s*\(')),
        ("connection", re.compile(r'^\s*(?:file|tempfile|url|gzfile|bzfile|textConnection|'
                                  r'rawConnection|pipe|socketConnection)\s*\(')),
        ("s4", re.compile(r'^\s*(?:new|methods::new)\s*\(')),
        ("environment", re.compile(r'^\s*(?:new\.env|globalenv|emptyenv|environment|as\.environment)\s*\(')),
        ("formula", re.compile(r'^\s*(?:~|as\.formula\s*\(|formula\s*\()')),
        ("date", re.compile(r'^\s*(?:Sys\.time|Sys\.Date|as\.Date|as\.POSIXct|as\.POSIXlt|strptime)\s*\(')),
    )
    _TYPED_RENAME_SHARE = 0.9

    def _infer_r_types(self, code):
        """{name: type} for names whose assignment gives the type away."""
        clean = self._strip_comments(code)
        spans = self._function_spans(clean)
        out = {}
        for m in self._R_ASSIGN_RE.finditer(clean):
            if any(a <= m.start(2) < b for a, b in spans):
                continue
            rhs = clean[m.end():clean.find("\n", m.end()) if clean.find("\n", m.end()) != -1 else len(clean)]
            for tname, rx in self._R_TYPE_PATTERNS:
                if rx.match(rhs):
                    out[m.group(2)] = tname
                    break
        return out

    def rename_across(self, code_a: str, code_b: str, names_a=None, names_b=None):
        names_a = [n for n in (names_a or self._dataflow_names(code_a))
                   if n not in self._DATAFLOW_KEYWORDS]
        names_b = [n for n in (names_b or self._dataflow_names(code_b))
                   if n not in self._DATAFLOW_KEYWORDS]
        if names_b and random.random() < self._KIND_AWARE_SHARE:
            funs_a = self._toplevel_functions(code_a)
            vals_a = self._toplevel_names(code_a) - funs_a
            usable = [n for n in names_b
                      if self._dataflow_replace(code_b, n, n + ".fflprobe") != code_b] or names_b
            types_a = self._infer_r_types(code_a)
            types_b = self._infer_r_types(code_b)
            for var_b in random.sample(usable, min(len(usable), 8)):
                pool = funs_a if self._kind(var_b, code_b) == "callable" else vals_a
                pool = [n for n in sorted(pool) if n != var_b]
                want = types_b.get(var_b)
                if want and random.random() < self._TYPED_RENAME_SHARE:
                    same = [n for n in pool if types_a.get(n) == want]
                    pool = same or pool
                if not pool:
                    continue
                renamed = self._dataflow_replace(code_b, var_b, random.choice(pool))
                if renamed != code_b:
                    return code_a, self._tag_renamed_lines(code_b, renamed)
            if random.random() >= self._UNGATED_SHARE:
                return code_a, code_b
        return super().rename_across(code_a, code_b, names_a, names_b)

    # ── instrumentation ─────────────────────────────────────────────

    def _instrumentation_r(self, names):
        """Probes over whatever the two halves left behind, each wrapped
        so it cannot fail the child on its own: a garbage collection with
        the write barrier active, a serialize/unserialize round trip, and
        a forced byte-compilation of a value's deparse — the paths where
        an object the fusion built wrongly shows up."""
        if not names or random.random() < 0.5:
            return ""
        v = random.choice(sorted(names))
        primitives = [
            "gc(verbose = FALSE, full = TRUE)",
            f"invisible(unserialize(serialize({v}, NULL)))",
            f"invisible(capture.output(str({v})))",
            f"invisible(identical({v}, {v}))",
            f"invisible(tryCatch(compiler::compile(quote({v})), error = function(e) NULL))",
            f"invisible(attributes({v}))",
            f"invisible(format({v}))",
        ]
        body = "\n".join(f"  {p}" for p in random.sample(primitives, random.randint(1, 3)))
        return (f"\ntry({{  {self._tag('dataflow')}\n{body}\n}}, silent = TRUE)\n")

    # ── fuse ─────────────────────────────────────────────────────────

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        a_body, b_body = parent_a.content, parent_b.content
        if self.mutation:
            a_body, b_body = self.mut.mutate(a_body), self.mut.mutate(b_body)
        # A donates, so A's half runs first. When A assigns nothing at
        # top level and B does, the two swap: R reads a global only after
        # the assignment that created it has run.
        swapped = False
        if not self._toplevel_names(a_body) and self._toplevel_names(b_body) \
                and random.random() < self._VISIBLE_RENAME_SHARE:
            swapped = True
            a_body, b_body = b_body, a_body
        before_b = b_body
        a_body, b_body = self.rename_across(a_body, b_body)
        renamed_any = b_body != before_b
        if not renamed_any and not swapped:
            # Nothing in A could stand in for anything B uses — almost
            # always because B's names are calls and A defines no
            # function of its own (78 of 84 no-edge pairs). The reverse
            # direction is a different question with a different answer,
            # so it is asked before giving up: B donates, and B's half
            # goes first because R resolves a name only once the
            # assignment that created it has run.
            swapped_a, swapped_b = b_body, a_body
            before = swapped_b
            swapped_a, swapped_b = self.rename_across(swapped_a, swapped_b)
            if swapped_b != before:
                a_body, b_body = swapped_a, swapped_b
                renamed_any, swapped = True, True
        content = a_body.rstrip("\n") + "\n\n" + b_body.rstrip("\n") + "\n"
        content += self._instrumentation_r(self._toplevel_names(a_body))
        return Seed(content=content, metadata={
            "parents": [parent_a.id, parent_b.id],
            "type": "r",
            "extension": ".R",
            "mode": ("df_ba" if swapped else "df_ab") if renamed_any else "df_none_ab",
            "description": f"Fused {parent_a.id} + {parent_b.id}",
        })


class RStateFusionStrategy(RFusionStrategy):
    """State fusion for R (core/state_analysis.py): the four-segment
    interleave. R's globals make this the strongest of the three here —
    B's continuation runs against every binding A's prefix created, and
    R resolves a name at *use* time, so the second half sees whatever the
    first half last assigned rather than what its author wrote."""

    def _state_prepare(self, host: Seed, donor: Seed):
        host_body, donor_body = host.content, donor.content
        if self.mutation:
            host_body, donor_body = self.mut.mutate(host_body), self.mut.mutate(donor_body)
        return host_body, donor_body, []

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        return {"type": "r", "extension": ".R"}

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_state_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [self._build_state_fused(parent_a, parent_b, "ab"),
                self._build_state_fused(parent_b, parent_a, "ba")]


class RDeclarationFusionStrategy(RFusionStrategy):
    """Declaration fusion for R, through the S4 class system.

    `setClass`, `setGeneric` and `setMethod` are ordinary function calls,
    but what they do is declaration work and they do all of it when the
    call is reached: `setClass` resolves `contains=`, linearises the
    superclass chain, builds and validates the prototype;  `setMethod`
    checks the method's formal arguments against the generic's and
    inserts it into the method table. None of that needs the class to be
    instantiated or the method to be called, which is what makes it R's
    analogue of a compile-time-only declaration check.

    Two modes, because only 27 of this corpus's seeds call `setClass` at
    all:
      * `contains` — the donor declares a class, the host's own
        `setClass` gains it as a superclass;
      * `generic` — the donor declares a plain function, which becomes
        the method of a new generic whose formals must match it.
    """

    _R_SETCLASS_RE = re.compile(
        r'^\s*(?:([A-Za-z._][\w._]*)\s*(?:<<?-|=)\s*)?set(?:Class|RefClass)\s*\(\s*'
        r'(["\'])([A-Za-z._][\w._]*)\2', re.M)
    _R_FUN_DEF_RE = re.compile(
        r'^([A-Za-z._][\w._]*)\s*(?:<<?-|=(?!=))\s*function\s*\(([^)]*)\)', re.M)

    def _donor_classes(self, code):
        return [m.group(3) for m in self._R_SETCLASS_RE.finditer(self._strip_comments(code))]

    def _donor_functions(self, code):
        """[(name, formals)] for top-level `f <- function(...)`, formals
        free of defaults that name other things the donor declares."""
        clean = self._strip_comments(code)
        spans = self._function_spans(clean)
        out = []
        for m in self._R_FUN_DEF_RE.finditer(clean):
            if any(a <= m.start(1) < b for a, b in spans):
                continue
            raw = m.group(2)
            # Names only, defaults dropped, `...` noted separately.
            # `setMethod` matches the method's formals against the
            # generic's and neither a default nor `...` survives that
            # comparison — "Error in matchSignature(signature, fdef)" was
            # every one of this mode's failures. Rather than skip such a
            # donor (which halved how often the strategy fired), the
            # method is a plain-formals wrapper that forwards to it.
            dots = "..." in raw
            formals = []
            for part in raw.split(","):
                name = part.split("=")[0].strip()
                if re.fullmatch(r'[A-Za-z._][\w._]*', name or ""):
                    formals.append(name)
            if formals:
                out.append((m.group(1), formals, dots))
        return out

    def _host_setclass_lines(self, code):
        return [i for i, line in enumerate(code.splitlines())
                if self._R_SETCLASS_RE.match(line) and "contains" not in line]

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        donor = parent_b.content
        if self._donor_classes(donor) and self._host_setclass_lines(parent_a.content):
            return True
        return bool(self._donor_functions(donor))

    def _build_declaration_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
        host_body, donor_body = host.content, donor.content
        if self.mutation:
            host_body, donor_body = self.mut.mutate(host_body), self.mut.mutate(donor_body)
        tag = self._tag("declaration")
        applied = None
        lines = host_body.splitlines()

        classes = self._donor_classes(donor_body)
        sites = self._host_setclass_lines(host_body)
        if classes and sites:
            cls = random.choice(classes)
            hi = random.choice(sites)
            line = lines[hi]
            # Insert `contains=` as the last argument of the setClass call
            # on this line; a call that spans lines is left alone.
            k = line.rfind(")")
            if k != -1:
                lines[hi] = f'{line[:k]}, contains = "{cls}"{line[k:]}  {tag}'
                applied = "contains"
        if applied is None:
            funs = self._donor_functions(donor_body)
            if funs:
                name, formals, dots = random.choice(funs)
                gen = f"ffl.g{abs(hash(name)) % 9973}"
                sig = ", ".join('"ANY"' for _ in formals)
                arglist = ", ".join(formals) + (", ..." if dots else "")
                call = ", ".join(formals) + (", ..." if dots else "")
                # Both calls on one physical line. They are two separate
                # top-level statements, so a state cut in a chain may
                # legally land between them — and a `setMethod` for a
                # generic that the other program's text now separates
                # from its `setGeneric` fails. Chains beginning with
                # declaration measured 14% valid against state's 95%.
                # A wrapper, not the donor itself: the donor may carry
                # defaults or `...` that setMethod's formals check
                # rejects, and forwarding still runs the donor's body
                # under the generic's dispatch.
                block = [
                    f'setGeneric("{gen}", function({arglist}) standardGeneric("{gen}")); '
                    f'setMethod("{gen}", signature({sig}), '
                    f'function({arglist}) {name}({call}))  {tag}',
                ]
                lines = lines + [""] + block
                applied = "generic"

        content = donor_body.rstrip("\n") + "\n\n" + "\n".join(lines).rstrip("\n") + "\n"
        return Seed(content=content, metadata={
            "parents": [host.id, donor.id],
            "type": "r",
            "extension": ".R",
            "mode": f"decl_{applied or 'none'}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({direction})",
        })

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_declaration_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [self._build_declaration_fused(parent_a, parent_b, "ab"),
                self._build_declaration_fused(parent_b, parent_a, "ba")]


# ==========================================
# Julia Specific Fusion Strategy
# ==========================================

class JuliaFusionStrategy(FusionStrategy):
    """Julia (projects/julia). Seeds are *executed*, and Julia compiles
    as it runs: a single script goes through the parser, lowering, type
    inference, the optimiser and LLVM before any of its own work
    happens, so a fused program exercises a compiler and a runtime at
    once.

    Scope decides what a rename can reach, and Julia's rule is stricter
    than Ruby's or R's: a `for`, `while` or `let` body at top level is
    its own scope, so an assignment inside one is *not* a global. Only
    an assignment at top level outside every block donates a name that
    B's half can read. Functions, `struct`s and `abstract type`s are
    global wherever they are declared.

    The kinded draw (85%) has three namespaces rather than two: a name B
    *calls* is replaced by one of A's functions, a name B uses in a type
    position (after `::`, `<:`, or inside `{}`) by one of A's types, and
    a plain value by one of A's globals. Julia reports the mismatches as
    `MethodError` and `UndefVarError` — before running anything, since
    the call is resolved by dispatch.
    """

    LANGUAGE = "julia"

    _DATAFLOW_KEYWORDS = frozenset({
        "function", "end", "if", "else", "elseif", "for", "while", "begin",
        "let", "do", "try", "catch", "finally", "return", "break", "continue",
        "struct", "mutable", "abstract", "type", "primitive", "module",
        "using", "import", "export", "const", "global", "local", "quote",
        "macro", "where", "in", "isa", "true", "false", "nothing", "missing",
        "Inf", "NaN", "Any", "Nothing", "Missing", "Union", "Tuple", "Vector",
        "Matrix", "Array", "Dict", "Set", "String", "Symbol", "Int", "Int8",
        "Int16", "Int32", "Int64", "UInt", "UInt8", "Float16", "Float32",
        "Float64", "Bool", "Char", "Number", "Real", "Integer", "AbstractArray",
        "AbstractString", "Base", "Core", "Main", "Test", "print", "println",
        "push!", "length", "size", "zeros", "ones", "rand", "collect", "map",
        "filter", "reduce", "sum", "typeof", "eltype", "convert", "error",
        "throw", "@test", "@testset", "@test_throws", "@inferred",
        # The corpus's own value digest (projects/julia/setup.py
        # _DIGEST_LINE). Renaming it would break the child on the probe
        # rather than on the program.
        "FFLD", "fflv", "fflx", "fflk",
    })

    _JL_ASSIGN_RE = re.compile(
        r'^(?P<indent>[ \t]*)(?:const\s+|global\s+)?(?P<name>[A-Za-z_][\w!]*)'
        r'\s*(?:::[^=\n]+)?=(?![=>])', re.M)
    _JL_FUNC_RE = re.compile(
        r'^[ \t]*function\s+([A-Za-z_][\w!]*)|^[ \t]*([A-Za-z_][\w!]*)\s*\([^)\n]*\)\s*=(?![=>])',
        re.M)
    _JL_TYPE_RE = re.compile(
        r'^[ \t]*(?:mutable\s+)?struct\s+([A-Za-z_]\w*)|'
        r'^[ \t]*abstract\s+type\s+([A-Za-z_]\w*)|'
        r'^[ \t]*primitive\s+type\s+([A-Za-z_]\w*)', re.M)
    _JL_CALL_RE = re.compile(r'(?<![\w.!@])([A-Za-z_][\w!]*)\s*\(')
    # A type position: after `::`, after `<:`, or inside `{...}`.
    _JL_TYPE_POS_RE = re.compile(r'(?:::\s*|<:\s*|\{\s*|,\s*(?=[^()]*\})|\bisa\s+)$')
    _KIND_AWARE_SHARE = 0.85
    _UNGATED_SHARE = 0.1

    def __init__(self, project_root="projects/julia", lightweight: bool = False):
        self.project_root = project_root
        self.mutation = True
        self.mut = BaseMutator()
        self.lightweight = lightweight

    # ── scope ────────────────────────────────────────────────────────

    def _global_names(self, code):
        """Names a fused second half can actually read: assignments at
        top level (column zero, outside every block) plus every function
        and type, which are global wherever they are written."""
        clean = self._strip_comments(code)
        out = {m.group("name") for m in self._JL_ASSIGN_RE.finditer(clean)
               if not m.group("indent")}
        out |= self._function_names(code) | self._type_names(code)
        return {n for n in out if n not in self._DATAFLOW_KEYWORDS}

    def _function_names(self, code):
        clean = self._strip_comments(code)
        return {g for m in self._JL_FUNC_RE.finditer(clean) for g in m.groups()
                if g and g not in self._DATAFLOW_KEYWORDS}

    def _type_names(self, code):
        clean = self._strip_comments(code)
        return {g for m in self._JL_TYPE_RE.finditer(clean) for g in m.groups()
                if g and g not in self._DATAFLOW_KEYWORDS}

    # ── dataflow hooks ───────────────────────────────────────────────

    def _dataflow_names(self, code: str) -> List[str]:
        clean = self._strip_comments(code)
        names = [m.group("name") for m in self._JL_ASSIGN_RE.finditer(clean)]
        names += [g for m in self._JL_FUNC_RE.finditer(clean) for g in m.groups() if g]
        names += [g for m in self._JL_TYPE_RE.finditer(clean) for g in m.groups() if g]
        names += self._JL_CALL_RE.findall(clean)
        return [n for n in dict.fromkeys(names) if n not in self._DATAFLOW_KEYWORDS]

    def _visible_dataflow_names(self, code: str):
        return self._global_names(code)

    def _dataflow_replace(self, code: str, old: str, new: str) -> str:
        """Rename use sites: never after `.` (a field or a module member),
        never after `@` (a macro), never the name being defined, and
        never on a comment line."""
        pat = re.compile(r'(?<![\w.!@])' + re.escape(old) + r'(?![\w!])')
        decl = re.compile(r'(?:function|struct|abstract\s+type|primitive\s+type|macro)\s+$')
        matches, lhs = [], []
        for m in pat.finditer(code):
            ls = code.rfind("\n", 0, m.start()) + 1
            head = code[ls:m.start()]
            if head.lstrip().startswith("#") or decl.search(head):
                continue
            if re.match(r'\s*=(?![=>])', code[m.end():m.end() + 3]):
                lhs.append(m)
            else:
                matches.append(m)
        matches = matches or lhs
        if not matches:
            return code
        n = min(pick_occurrence_count(), len(matches))
        for m in sorted(random.sample(matches, n), key=lambda x: x.start(), reverse=True):
            code = code[:m.start()] + new + code[m.end():]
        return code

    def _use_kind(self, name, code):
        if name in self._type_names(code):
            return "type"
        for m in re.finditer(r'(?<![\w.!@])' + re.escape(name) + r'(?![\w!])', code):
            ls = code.rfind("\n", 0, m.start()) + 1
            if self._JL_TYPE_POS_RE.search(code[ls:m.start()]):
                return "type"
        if re.search(r'(?<![\w.!@])' + re.escape(name) + r'\s*\(', code):
            return "callable"
        return "value"

    def rename_across(self, code_a: str, code_b: str, names_a=None, names_b=None):
        names_a = [n for n in (names_a or self._dataflow_names(code_a))
                   if n not in self._DATAFLOW_KEYWORDS]
        names_b = [n for n in (names_b or self._dataflow_names(code_b))
                   if n not in self._DATAFLOW_KEYWORDS]
        if names_b and random.random() < self._KIND_AWARE_SHARE:
            globals_a = self._global_names(code_a)
            funs_a = self._function_names(code_a) & globals_a
            types_a = self._type_names(code_a) & globals_a
            values_a = globals_a - funs_a - types_a
            usable = [n for n in names_b
                      if self._dataflow_replace(code_b, n, n + "_fflprobe") != code_b] or names_b
            for var_b in random.sample(usable, min(len(usable), 8)):
                kind = self._use_kind(var_b, code_b)
                pool = types_a if kind == "type" else funs_a if kind == "callable" else values_a
                pool = [n for n in sorted(pool) if n != var_b]
                if not pool:
                    continue
                renamed = self._dataflow_replace(code_b, var_b, random.choice(pool))
                if renamed != code_b:
                    return code_a, self._tag_renamed_lines(code_b, renamed)
            if random.random() >= self._UNGATED_SHARE:
                return code_a, code_b
        return super().rename_across(code_a, code_b, names_a, names_b)

    # ── instrumentation ─────────────────────────────────────────────

    def _instrumentation_julia(self, names):
        """Probes over what the two halves left behind, on one physical
        line so a later state cut cannot split them, and inside a `try`
        so they cannot fail the child on their own. Aimed at the parts
        that carry Julia's invariants: the garbage collector, type
        inference over a value whose type the fusion changed, and the
        code generator asked to specialise for it."""
        if not names or random.random() < 0.5:
            return ""
        v = random.choice(sorted(names))
        primitives = [
            "GC.gc(true)",
            "GC.gc(false); GC.safepoint()",
            f"typeof({v}); Base.summarysize({v})",
            f"sprint(show, {v})",
            f"deepcopy({v})",
            f"hash({v}); objectid({v})",
            f"Base.return_types(identity, (typeof({v}),))",
            f"code_typed(identity, (typeof({v}),); optimize=true)",
            f"isbits({v}) || isstructtype(typeof({v}))",
        ]
        body = "; ".join(random.sample(primitives, random.randint(1, 3)))
        return f"\ntry; {body}; catch; end  {self._tag('dataflow')}\n"

    # ── fuse ─────────────────────────────────────────────────────────

    # `using`/`import`, and the corpus's own value-digest line, which
    # defines `fflv`. Both parents carry a digest line and the callers
    # deduplicate the preamble, so a fused child gets exactly one, at
    # the top — where it has to be: a state cut can put a half that
    # *calls* `fflv` ahead of the half that defines it, and the child
    # would then die with `UndefVarError: fflv` on the instrumentation
    # rather than on the program.
    _JL_PREAMBLE_RE = re.compile(
        r'^\s*(?:using|import)\s+[\w.,: ]+$|^const FFLD = Base\.Ref\(')

    def _split_preamble(self, code):
        """(body, preamble). `using`/`import` belong at the top of the
        fused file; Julia allows them anywhere at top level, but a
        `using` after the code that needs it is a name error."""
        pre, body = [], []
        for line in code.splitlines():
            (pre if self._JL_PREAMBLE_RE.match(line) else body).append(line)
        return "\n".join(body), pre

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        a_body, a_pre = self._split_preamble(parent_a.content)
        b_body, b_pre = self._split_preamble(parent_b.content)
        if self.mutation:
            a_body, b_body = self.mut.mutate(a_body), self.mut.mutate(b_body)
        swapped = False
        if not self._global_names(a_body) and self._global_names(b_body) \
                and random.random() < self._VISIBLE_RENAME_SHARE:
            swapped = True
            a_body, b_body = b_body, a_body
            a_pre, b_pre = b_pre, a_pre
        before_b = b_body
        a_body, b_body = self.rename_across(a_body, b_body)
        renamed_any = b_body != before_b
        if not renamed_any and not swapped:
            # Nothing of A's could stand in for anything B uses — most
            # often because B's names are calls and A defines no
            # function of its own. The reverse direction is a different
            # question with a different answer, so it is asked before
            # giving up (the R adapter does the same).
            sa, sb = b_body, a_body
            before = sb
            sa, sb = self.rename_across(sa, sb)
            if sb != before:
                a_body, b_body = sa, sb
                a_pre, b_pre = b_pre, a_pre
                renamed_any, swapped = True, True
        pre = list(dict.fromkeys([p.strip() for p in a_pre + b_pre if p.strip()]))
        content = ("\n".join(pre) + "\n\n" if pre else "") + \
                  a_body.rstrip("\n") + "\n\n" + b_body.rstrip("\n") + "\n"
        content += self._instrumentation_julia(self._global_names(a_body))
        return Seed(content=content, metadata={
            "parents": [parent_a.id, parent_b.id],
            "type": "julia",
            "extension": ".jl",
            "mode": ("df_ba" if swapped else "df_ab") if renamed_any else "df_none_ab",
            "description": f"Fused {parent_a.id} + {parent_b.id}",
        })


class JuliaStateFusionStrategy(JuliaFusionStrategy):
    """State fusion for Julia (core/state_analysis.py): the four-segment
    interleave. What makes it worth more here than in a purely
    interpreted language is that Julia specialises code on the types it
    sees: B's continuation running against A's bindings asks type
    inference and the optimiser to specialise a function for an argument
    type its author never wrote it for."""

    def _state_prepare(self, host: Seed, donor: Seed):
        host_body, host_pre = self._split_preamble(host.content)
        donor_body, donor_pre = self._split_preamble(donor.content)
        if self.mutation:
            host_body, donor_body = self.mut.mutate(host_body), self.mut.mutate(donor_body)
        pre = list(dict.fromkeys([p.strip() for p in host_pre + donor_pre if p.strip()]))
        return host_body, donor_body, pre

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        return {"type": "julia", "extension": ".jl"}

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_state_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [self._build_state_fused(parent_a, parent_b, "ab"),
                self._build_state_fused(parent_b, parent_a, "ba")]


class JuliaDeclarationFusionStrategy(JuliaFusionStrategy):
    """Declaration fusion for Julia, through the type system.

    Julia does its declaration work when the definition is *evaluated*:
    `struct H <: D` checks that D is an abstract type and not a concrete
    one, computes the layout and the `isbits`-ness, and registers the
    subtype relation; a new method definition updates the method table
    and invalidates whatever was specialised on the old one. None of it
    needs an instance or a call, which is what makes it the Julia
    analogue of a compile-time-only declaration check.

    Two modes, because a donor that declares an abstract type is the
    minority:
      * `subtype` — the donor declares `abstract type D`, and one of the
        host's own type declarations gains it as a supertype;
      * `method` — the donor declares a function, and a method of it is
        added for one of the host's types, which is a method-table
        update checked against the existing signatures.
    """

    _JL_ABSTRACT_RE = re.compile(r'^[ \t]*abstract\s+type\s+([A-Za-z_]\w*)', re.M)
    _JL_STRUCT_HEAD_RE = re.compile(
        r'^(?P<pre>[ \t]*(?:mutable\s+)?struct\s+(?P<name>[A-Za-z_]\w*)'
        r'(?P<params>\{[^{}]*\})?)(?P<sup>\s*<:\s*[\w.{}, ]+)?\s*$')
    _JL_ABSTRACT_HEAD_RE = re.compile(
        r'^(?P<pre>[ \t]*abstract\s+type\s+(?P<name>[A-Za-z_]\w*)'
        r'(?P<params>\{[^{}]*\})?)(?P<sup>\s*<:\s*[\w.{}, ]+)?\s*(?P<end>end)?\s*$')

    def _donor_abstracts(self, code):
        return [m.group(1) for m in self._JL_ABSTRACT_RE.finditer(self._strip_comments(code))]

    def _donor_functions(self, code):
        return sorted(self._function_names(code))

    def _host_type_lines(self, code):
        """[(kind, line_index)] for a host type declaration with no
        supertype of its own — Julia allows one supertype only, and
        replacing the host's own would delete its hierarchy."""
        out = []
        for i, line in enumerate(code.splitlines()):
            m = self._JL_STRUCT_HEAD_RE.match(line)
            if m and not m.group("sup"):
                out.append(("struct", i))
                continue
            m = self._JL_ABSTRACT_HEAD_RE.match(line)
            if m and not m.group("sup"):
                out.append(("abstract", i))
        return out

    # Concrete types a host is likely to actually pass: the ones it
    # annotates with, then the ones its literals imply.
    _JL_ANNOT_RE = re.compile(r'::\s*([A-Z][\w.]*(?:\{[^{}]*\})?)')

    def _host_types(self, code):
        """Type names the host mentions, best first: its own
        declarations, then what it annotates with, then `Int` — a method
        has to be added *for* something, and a type the host never
        touches would leave the new method unreachable."""
        own = sorted(self._type_names(code))
        annot = [t for t in dict.fromkeys(self._JL_ANNOT_RE.findall(self._strip_comments(code)))
                 if t not in ("Any",)]
        return own + annot + ["Int"]

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        host = self._split_preamble(parent_a.content)[0]
        donor = self._split_preamble(parent_b.content)[0]
        if self._host_type_lines(host) and self._donor_abstracts(donor):
            return True
        # A method of a donor function, added for a type the host uses.
        # Only 89 of 4,037 seeds declare a type and none declares an
        # abstract one, so requiring both sides to declare types made
        # this strategy fire on 0 of 300 pairs; a donor function and any
        # host is the widening that makes it real, and adding a method
        # is still declaration-time work — the method table is updated
        # and whatever was specialised on the old table is invalidated.
        return bool(self._donor_functions(donor))

    def _build_declaration_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
        host_body, host_pre = self._split_preamble(host.content)
        donor_body, donor_pre = self._split_preamble(donor.content)
        if self.mutation:
            host_body, donor_body = self.mut.mutate(host_body), self.mut.mutate(donor_body)
        tag = self._tag("declaration")
        applied = None
        lines = host_body.splitlines()

        sites = self._host_type_lines(host_body)
        abstracts = self._donor_abstracts(donor_body)
        if sites and abstracts:
            kind, hi = random.choice(sites)
            sup = random.choice(abstracts)
            rx = self._JL_STRUCT_HEAD_RE if kind == "struct" else self._JL_ABSTRACT_HEAD_RE
            m = rx.match(lines[hi])
            tail = " end" if (kind == "abstract" and m.groupdict().get("end")) else ""
            lines[hi] = f"{m.group('pre')} <: {sup}{tail}  {tag}"
            applied = "subtype"
        if applied is None:
            funs = self._donor_functions(donor_body)
            types = self._host_types(host_body)
            if funs and types:
                fname = random.choice(funs)
                tname = random.choice(types[:4])
                # A method of the donor's function for a type the host
                # uses: the method table is updated and checked against
                # the signatures already there, at definition time, and
                # anything already specialised on the old table is
                # invalidated. When the donor's own code then calls the
                # function with that type, it reaches this method.
                lines = lines + ["", f"{fname}(::{tname}) = nothing  {tag}"]
                applied = "method"

        # The donor's whole half goes first: a supertype must exist when
        # the host's declaration is evaluated, and a method needs its
        # function to be defined.
        pre = list(dict.fromkeys([p.strip() for p in donor_pre + host_pre if p.strip()]))
        content = ("\n".join(pre) + "\n\n" if pre else "") + \
                  donor_body.rstrip("\n") + "\n\n" + "\n".join(lines).rstrip("\n") + "\n"
        return Seed(content=content, metadata={
            "parents": [host.id, donor.id],
            "type": "julia",
            "extension": ".jl",
            "mode": f"decl_{applied or 'none'}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({direction})",
        })

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_declaration_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [self._build_declaration_fused(parent_a, parent_b, "ab"),
                self._build_declaration_fused(parent_b, parent_a, "ba")]


# ---------------------------------------------------------------------------
# XLA / HLO
# ---------------------------------------------------------------------------
#
# HLO is XLA's IR: a module is a set of computations, one of them the
# ENTRY, each a straight-line list of SSA instructions
# `name = shape opcode(operands), attrs`. Every instruction carries its
# result shape in the text, and the verifier checks operand shapes against
# what the opcode expects, so a fusion that wires two modules together by
# *shape* is accepted by the verifier and reaches the compiler, while one
# that ignores shapes is rejected at the verifier — the deliberate
# leave-it-to-chance minority.
#
# All three techniques share one operation, merging the donor's entry into
# the host's entry (core/hlo_text.py does the reading and writing):
#
#   dataflow     the donor's entry instructions are appended after the
#                host's, and one donor input — a parameter, or any
#                operand — is rewired to a host value of the same shape:
#                a value the host computed now feeds the donor's graph.
#   state        the donor's entry instructions are spliced *into* the
#                host's at a random point, and every donor parameter is
#                rewired to a host value that is live there (defined
#                before the splice point) with a matching shape. The
#                donor's program continues from the host's state.
#   declaration  a donor computation (a reducer, a while body, a fusion
#                body) is imported and *called* from the host entry with
#                host values whose shapes fit its parameters — or
#                substituted for a host computation of the same
#                signature in a `to_apply=` / `calls=` / `body=` slot.
#
# In every case the merged entry's ROOT becomes a tuple of the host's root
# and the donor's, so both halves stay live through DCE and both are
# compiled and (under run_hlo_module) executed; the header's
# `entry_computation_layout` and `is_scheduled` are dropped because the
# entry's parameters and result changed. Donor computation and instruction
# names are made unique against the host's. HLO requires definition
# before use in text order, which the placement rules above respect.

from core import hlo_text as _hlo


class XLAFusionStrategy(FusionStrategy):
    LANGUAGE = "xla"

    #: How a dataflow edge is chosen: a donor *parameter* rewired to a
    #: same-shape host value (the typed link the verifier accepts), any
    #: donor operand rewired by shape, or an untyped rewire left to chance.
    _DATAFLOW_PARAM_SHARE = 0.6
    _DATAFLOW_OPERAND_SHARE = 0.3
    #: Merged entries beyond this many instructions are slow to compile
    #: under the evaluator and rarely say anything a smaller one does not.
    _MAX_ENTRY_INSTRS = 600

    def __init__(self, project_root="projects/xla", lightweight: bool = False):
        self.project_root = project_root
        self.lightweight = lightweight

    # ── seeds → modules ──────────────────────────────────────────────

    def _module(self, seed: Seed):
        try:
            mod = _hlo.parse_module(seed.content or "")
        except Exception:
            return None
        if not mod or not mod.computations:
            return None
        entry = mod.entry()
        if entry is None or not entry.instrs:
            return None
        return mod

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        ma, mb = self._module(parent_a), self._module(parent_b)
        if ma is None or mb is None:
            return False
        return (len(ma.entry().instrs) + len(mb.entry().instrs)) <= self._MAX_ENTRY_INSTRS

    # ── the merge ───────────────────────────────────────────────────

    @staticmethod
    def _shape_index(instrs):
        """{type_shape: [instr names]} over instructions with a shape."""
        idx = {}
        for ins in instrs:
            idx.setdefault(ins.type_shape(), []).append(ins.name)
        return idx

    def _import_donor(self, host, donor):
        """Donor computations renamed to be unique in the host module, with
        their references rewritten; returns (non_entry_comps, entry_instrs,
        comp_map). The donor entry's instructions are renamed against the
        host entry's names."""
        taken = {c.name for c in host.computations}
        cmap = {}
        for c in donor.computations:
            if c is donor.entry():
                continue
            new = _hlo.unique_name(c.name if c.name not in taken else c.name + ".d", taken)
            taken.add(new)
            cmap[c.name] = new
        comps = []
        for c in donor.non_entry():
            instrs = [_hlo.rename_computation_refs(i, cmap) for i in c.instrs]
            comps.append(_hlo.HloComputation(name=cmap[c.name], is_entry=False,
                                             signature=c.signature, instrs=instrs))
        host_names = set(host.entry().names())
        dmap = {}
        for ins in donor.entry().instrs:
            new = _hlo.unique_name(ins.name if ins.name not in host_names else ins.name + ".d",
                                   host_names)
            host_names.add(new)
            dmap[ins.name] = new
        entry_instrs = [_hlo.rename_operands(_hlo.rename_computation_refs(i, cmap), dmap)
                        for i in donor.entry().instrs]
        for ins in entry_instrs:
            ins.is_root = False
        return comps, entry_instrs, dmap

    def _header_attrs(self, host):
        attrs = host.header_attrs
        for key in ("entry_computation_layout", "is_scheduled"):
            attrs = _hlo.strip_header_attr(attrs, key)
        return attrs

    def _rewire(self, instrs, old, new, tag=None):
        """Replace every operand use of `old` with `new` in `instrs`
        (in place); tag the first rewritten line."""
        hit = False
        for k, ins in enumerate(instrs):
            if old in ins.operand_names():
                instrs[k] = _hlo.rename_operands(ins, {old: new})
                if tag and not hit:
                    instrs[k].comment = tag
                hit = True
        return hit

    def _renumber_params(self, host_instrs, donor_instrs, dropped):
        """Give the donor's surviving parameters indices after the host's."""
        host_params = [i for i in host_instrs if i.opcode == "parameter"]
        next_idx = 1 + max([p.param_index() or 0 for p in host_params], default=-1)
        out = []
        for ins in donor_instrs:
            if ins.opcode == "parameter":
                if ins.name in dropped:
                    continue
                ins = _hlo.set_param_index(ins, next_idx)
                next_idx += 1
            out.append(ins)
        return out

    def _finish(self, host, comps, entry_instrs, host_root_name, donor_root_name,
                tag_kind, mode, host_seed, donor_seed, description):
        """Assemble the merged module text and the child seed."""
        names = set(i.name for i in entry_instrs)
        for ins in entry_instrs:
            ins.is_root = False
        root_name = _hlo.unique_name("ffl.root", names)
        hr = next((i for i in entry_instrs if i.name == host_root_name), None)
        dr = next((i for i in entry_instrs if i.name == donor_root_name), None)
        if hr is None:
            return None
        if dr is None or dr is hr:
            hr.is_root = True
        else:
            # Flatten: a host root that is itself one of our tuples (a
            # chained fusion) contributes its elements rather than nesting.
            # PJRT's stream-executor client declines nested tuple results
            # outright (267 of the first batch's 431 bundles), so a flat
            # tuple is what keeps a chained child executable.
            operands, shapes = [], []
            for src in (hr, dr):
                if src.opcode == "tuple" and src.name.startswith("ffl.root"):
                    operands.extend(src.operands)
                    shapes.extend(_hlo.split_top_level(src.shape.strip()[1:-1]))
                else:
                    operands.append(f"%{src.name}")
                    shapes.append(src.shape)
            root = _hlo.HloInstr(name=root_name, shape="(" + ", ".join(shapes) + ")",
                                 opcode="tuple", operands=operands,
                                 attrs="", is_root=True, comment=self._tag(tag_kind))
            entry_instrs.append(root)
        entry = _hlo.HloComputation(name=host.entry().name, is_entry=True,
                                    signature=None, instrs=entry_instrs)
        merged = _hlo.HloModule(name=host.name, header_attrs=self._header_attrs(host),
                                computations=host.non_entry() + comps + [entry],
                                preamble=[])
        text = merged.render()
        return Seed(content=text, metadata={
            "type": "hlo", "extension": ".hlo", "mode": mode,
            "parents": [host_seed.id, donor_seed.id],
            "description": description,
        })

    # ── dataflow ────────────────────────────────────────────────────

    def _fuse_dataflow(self, host_seed: Seed, donor_seed: Seed, direction: str):
        host, donor = self._module(host_seed), self._module(donor_seed)
        if host is None or donor is None:
            return None
        comps, d_instrs, dmap = self._import_donor(host, donor)
        h_instrs = [ _hlo.HloInstr(**vars(i)) for i in host.entry().instrs ]
        host_root = host.entry().root().name
        donor_root = dmap[donor.entry().root().name]
        h_by_shape = self._shape_index(h_instrs)
        tag = self._tag("dataflow")
        dropped = set()
        edge = "none"
        r = random.random()
        d_params = [i for i in d_instrs if i.opcode == "parameter"]
        if r < self._DATAFLOW_PARAM_SHARE:
            # A donor parameter fed by a same-shape host value: the host
            # now supplies one of the donor's inputs.
            cands = [(p, h_by_shape[p.type_shape()]) for p in d_params
                     if p.type_shape() in h_by_shape]
            if cands:
                p, srcs = random.choice(cands)
                src = random.choice(srcs)
                self._rewire(d_instrs, p.name, src, tag)
                dropped.add(p.name)
                edge = f"param {p.name} <- {src}"
        if edge == "none" and r < self._DATAFLOW_PARAM_SHARE + self._DATAFLOW_OPERAND_SHARE:
            uses = [(ins, n) for ins in d_instrs for n in ins.operand_names()
                    if n in dmap.values()]
            random.shuffle(uses)
            for ins, n in uses:
                defn = next((i for i in d_instrs if i.name == n), None)
                if defn is None:
                    continue
                srcs = h_by_shape.get(defn.type_shape())
                if srcs:
                    src = random.choice(srcs)
                    k = d_instrs.index(ins)
                    d_instrs[k] = _hlo.rename_operands(ins, {n: src})
                    d_instrs[k].comment = tag
                    edge = f"operand {n} of {ins.name} <- {src}"
                    break
        if edge == "none":
            # Untyped: any donor operand to any host value. Usually rejected
            # by the verifier; sometimes exactly the ill-formed input a
            # pass mishandles.
            uses = [(ins, n) for ins in d_instrs for n in ins.operand_names()]
            if uses and h_instrs:
                ins, n = random.choice(uses)
                src = random.choice(h_instrs).name
                k = d_instrs.index(ins)
                d_instrs[k] = _hlo.rename_operands(ins, {n: src})
                d_instrs[k].comment = tag
                edge = f"untyped {n} of {ins.name} <- {src}"
        d_instrs = self._renumber_params(h_instrs, d_instrs, dropped)
        return self._finish(host, comps, h_instrs + d_instrs, host_root, donor_root,
                            "dataflow", f"dataflow_{direction}", host_seed, donor_seed,
                            f"Dataflow-fused {host_seed.id} <- {donor_seed.id} ({direction}; {edge})")

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._fuse_dataflow(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [c for c in (self._fuse_dataflow(parent_a, parent_b, "ab"),
                            self._fuse_dataflow(parent_b, parent_a, "ba")) if c]


class XLAStateFusionStrategy(XLAFusionStrategy):
    """State fusion for HLO: the donor's entry is spliced into the host's
    at a random point, and the donor's parameters are fed from the host
    values live at that point (defined before it, same shape). The donor's
    graph then runs on intermediate results of the host's — values with
    layouts, sharding and fusion decisions the donor's author never
    wrote — which is what exercises the layout assignment, fusion and
    scheduling passes on shapes they did not expect."""

    def _fuse_state(self, host_seed: Seed, donor_seed: Seed, direction: str):
        host, donor = self._module(host_seed), self._module(donor_seed)
        if host is None or donor is None:
            return None
        comps, d_instrs, dmap = self._import_donor(host, donor)
        h_instrs = [ _hlo.HloInstr(**vars(i)) for i in host.entry().instrs ]
        host_root = host.entry().root().name
        donor_root = dmap[donor.entry().root().name]
        # Splice after the host's parameters at least, so there is state.
        n_params = sum(1 for i in h_instrs if i.opcode == "parameter")
        lo = min(n_params, len(h_instrs))
        k = random.randint(lo, len(h_instrs))
        live = self._shape_index(h_instrs[:k])
        tag = self._tag("state")
        dropped, wired = set(), 0
        for p in [i for i in d_instrs if i.opcode == "parameter"]:
            srcs = live.get(p.type_shape())
            if srcs:
                self._rewire(d_instrs, p.name, random.choice(srcs), tag if not wired else None)
                dropped.add(p.name)
                wired += 1
        d_instrs = self._renumber_params(h_instrs, d_instrs, dropped)
        if not wired and d_instrs:
            d_instrs[0].comment = tag
        merged = h_instrs[:k] + d_instrs + h_instrs[k:]
        return self._finish(host, comps, merged, host_root, donor_root, "state",
                            f"state_{direction}", host_seed, donor_seed,
                            f"State-fused {host_seed.id} <- {donor_seed.id} ({direction}; "
                            f"spliced at {k}/{len(h_instrs)}, {wired} inputs wired)")

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._fuse_state(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [c for c in (self._fuse_state(parent_a, parent_b, "ab"),
                            self._fuse_state(parent_b, parent_a, "ba")) if c]


class XLADeclarationFusionStrategy(XLAFusionStrategy):
    """Declaration fusion for HLO: the donor's non-entry computations —
    reducers, while bodies and conditions, fusion bodies, conditional
    branches — are what HLO has for declarations. One of them is imported
    and either *called* from the host entry with host values that fit
    its parameter shapes, or substituted for a host computation of the
    same parameter shapes in an instruction's `to_apply=`/`calls=`/
    `body=`/`condition=` slot, so a host reduce runs the donor's reducer,
    a host while loop runs the donor's body."""

    _SWAP_SHARE = 0.4

    @staticmethod
    def _param_shapes(comp):
        return [p.type_shape() for p in comp.params()]

    def _fuse_declaration(self, host_seed: Seed, donor_seed: Seed, direction: str):
        host, donor = self._module(host_seed), self._module(donor_seed)
        if host is None or donor is None or not donor.non_entry():
            return None
        comps, _d_instrs, _dmap = self._import_donor(host, donor)
        h_instrs = [ _hlo.HloInstr(**vars(i)) for i in host.entry().instrs ]
        host_root = host.entry().root().name
        h_by_shape = self._shape_index(h_instrs)
        tag = self._tag("declaration")
        applied = None
        # (a) substitute a same-signature donor computation into a host slot
        if random.random() < self._SWAP_SHARE:
            slots = []
            for k, ins in enumerate(h_instrs):
                for ref in ins.computation_refs():
                    hc = host.get(ref)
                    if hc is None:
                        continue
                    sig = self._param_shapes(hc)
                    for dc in comps:
                        if self._param_shapes(dc) == sig and dc.root() and hc.root() and \
                                dc.root().type_shape() == hc.root().type_shape():
                            slots.append((k, ref, dc.name))
            if slots:
                k, ref, new = random.choice(slots)
                h_instrs[k] = _hlo.rename_computation_refs(h_instrs[k], {ref: new})
                h_instrs[k].comment = tag
                applied = f"swap {ref} -> {new} in {h_instrs[k].name}"
        # (b) call a donor computation with host values of the right shapes
        if applied is None:
            cands = []
            for dc in comps:
                shapes = self._param_shapes(dc)
                if not shapes or not dc.root():
                    continue
                if all(s in h_by_shape for s in shapes):
                    cands.append(dc)
            if cands:
                dc = random.choice(cands)
                args = [f"%{random.choice(h_by_shape[s])}" for s in self._param_shapes(dc)]
                name = _hlo.unique_name("ffl.call", set(i.name for i in h_instrs))
                call = _hlo.HloInstr(name=name, shape=dc.root().shape, opcode="call",
                                     operands=args, attrs=f", to_apply=%{dc.name}",
                                     comment=tag)
                h_instrs.append(call)
                applied = f"call {dc.name}"
                return self._finish(host, comps, h_instrs, host_root, name, "declaration",
                                    f"decl_{direction}", host_seed, donor_seed,
                                    f"Declaration-fused {host_seed.id} <- {donor_seed.id} "
                                    f"({direction}; {applied})")
        if applied is None:
            # Untyped call: the shapes do not fit, the verifier decides.
            dc = random.choice(comps)
            n = len(self._param_shapes(dc))
            if dc.root() and h_instrs:
                args = [f"%{random.choice(h_instrs).name}" for _ in range(n)]
                name = _hlo.unique_name("ffl.call", set(i.name for i in h_instrs))
                h_instrs.append(_hlo.HloInstr(name=name, shape=dc.root().shape, opcode="call",
                                              operands=args, attrs=f", to_apply=%{dc.name}",
                                              comment=tag))
                applied = f"untyped call {dc.name}"
                return self._finish(host, comps, h_instrs, host_root, name, "declaration",
                                    f"decl_{direction}", host_seed, donor_seed,
                                    f"Declaration-fused {host_seed.id} <- {donor_seed.id} "
                                    f"({direction}; {applied})")
            return None
        return self._finish(host, comps, h_instrs, host_root, host_root, "declaration",
                            f"decl_{direction}", host_seed, donor_seed,
                            f"Declaration-fused {host_seed.id} <- {donor_seed.id} "
                            f"({direction}; {applied})")

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        if not super().is_viable_pair(parent_a, parent_b):
            return False
        ma, mb = self._module(parent_a), self._module(parent_b)
        return bool(ma.non_entry() or mb.non_entry())

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._fuse_declaration(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [c for c in (self._fuse_declaration(parent_a, parent_b, "ab"),
                            self._fuse_declaration(parent_b, parent_a, "ba")) if c]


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


class MojoFusionStrategy(FusionStrategy):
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

    def _fuse_dataflow(self, host: Seed, donor: Seed, direction: str):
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

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._fuse_dataflow(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [c for c in (self._fuse_dataflow(parent_a, parent_b, "ab"),
                            self._fuse_dataflow(parent_b, parent_a, "ba")) if c]


class MojoStateFusionStrategy(MojoFusionStrategy):
    """Donor main body spliced into the host main at a statement boundary."""

    def _fuse_state(self, host: Seed, donor: Seed, direction: str):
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

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._fuse_state(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [c for c in (self._fuse_state(parent_a, parent_b, "ab"),
                            self._fuse_state(parent_b, parent_a, "ba")) if c]


class MojoDeclarationFusionStrategy(MojoFusionStrategy):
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

    def _fuse_decl(self, host: Seed, donor: Seed, direction: str):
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

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._fuse_decl(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [c for c in (self._fuse_decl(parent_a, parent_b, "ab"),
                            self._fuse_decl(parent_b, parent_a, "ba")) if c]


# ---------------------------------------------------------------------------
# TVM (TVMScript)
# ---------------------------------------------------------------------------
#
# A seed is a Python file: imports, then one `@I.ir_module class Module:`
# whose body holds `@T.prim_func` (TIR) and `@R.function` (Relax)
# functions. Python's `ast` parses it, but the units of fusion are the
# functions inside the class and their typed parameters, so the text model
# reuses the Mojo chunker on the dedented class body.
#
# Types are what make a bridge legal: a TIR parameter is
# `A: T.Buffer((16, 16), "float32")` (or a `T.handle` bound by
# `A = T.match_buffer(a, (16, 16), "float32")`), a Relax parameter is
# `x: R.Tensor((2, 3), "float32")`. A donor buffer is mapped to a host
# buffer of identical shape and dtype; unmatched donor parameters are
# appended to the host signature so the result still verifies.
#
#   dataflow     merged module; the donor's main body appended to the
#                host's with buffers mapped (TIR), or the donor Relax
#                function called on matching host tensors (Relax).
#   state        donor TIR body spliced at a statement boundary of the
#                host body, buffers mapped, allocations and block names
#                suffixed.
#   declaration  merged module with the host calling a donor function:
#                `Module.f_d(A, B)` from TIR, `R.call_tir` from Relax.

_TVM_CLASS_RE = re.compile(r'^(@I\.ir_module[^\n]*\n(?:@[^\n]*\n)*)class\s+(\w+)\s*(?:\([^)]*\))?\s*:\s*\n', re.M)
_TVM_PARAM_RE = re.compile(r'([A-Za-z_]\w*)\s*:\s*(T\.Buffer\(\s*(\([^)]*\)|\[[^\]]*\])\s*,\s*"([a-z0-9]+)"[^)]*\)|T\.handle|R\.Tensor\(\s*(\([^)]*\)|\[[^\]]*\])\s*,\s*"([a-z0-9]+)"\s*\)|[A-Za-z_][\w.]*(?:\([^)]*\))?)')
_TVM_MATCH_BUF_RE = re.compile(r'^\s*([A-Za-z_]\w*)\s*=\s*T\.match_buffer\(\s*([A-Za-z_]\w*)\s*,\s*(\([^)]*\)|\[[^\]]*\])\s*,\s*"([a-z0-9]+)"')
_TVM_DEF_RE = re.compile(r'^def\s+([A-Za-z_]\w*)\s*\((.*?)\)\s*(->\s*[^:]+)?\s*:\s*$', re.S)
_TVM_ALLOC_RE = re.compile(r'^(\s*)([A-Za-z_]\w*)\s*=\s*T\.(?:alloc_buffer|decl_buffer|match_buffer|alloc_shared)\(')
_TVM_BLOCK_RE = re.compile(r'T\.block\(\s*"([^"]*)"')


def _tvm_norm_shape(s):
    return re.sub(r'\s+', '', s).replace("[", "(").replace("]", ")")


class _TVMFunc:
    __slots__ = ("kind", "name", "chunk", "params", "body_lines", "header_idx", "body_indent")

    def __init__(self, kind, name, chunk):
        self.kind, self.name, self.chunk = kind, name, chunk
        self.header_idx = chunk.header_idx
        lines = chunk.lines
        # join a multi-line signature
        j = self.header_idx
        sig = lines[j]
        while j + 1 < len(lines) and not re.search(r'\)\s*(->\s*[^:]+)?\s*:\s*$', sig):
            j += 1
            sig += " " + lines[j].strip()
        self.body_lines = lines[j + 1:]
        m = _TVM_DEF_RE.match(sig.strip())
        raw = m.group(2) if m else ""
        self.params = []
        for pm in _TVM_PARAM_RE.finditer(raw):
            pname, ptype = pm.group(1), pm.group(2)
            if pm.group(3):
                self.params.append((pname, "buffer", _tvm_norm_shape(pm.group(3)), pm.group(4)))
            elif ptype == "T.handle":
                self.params.append((pname, "handle", None, None))
            elif pm.group(5):
                self.params.append((pname, "tensor", _tvm_norm_shape(pm.group(5)), pm.group(6)))
            else:
                self.params.append((pname, "other", None, ptype))
        indents = [len(l) - len(l.lstrip()) for l in self.body_lines if l.strip()]
        self.body_indent = min(indents) if indents else 8

    def buffers(self):
        """[(buffer name, shape, dtype, param name)] for TIR: Buffer params
        plus handles bound by match_buffer."""
        out = []
        handles = {p[0] for p in self.params if p[1] == "handle"}
        for p in self.params:
            if p[1] == "buffer":
                out.append((p[0], p[2], p[3], p[0]))
        for l in self.body_lines:
            m = _TVM_MATCH_BUF_RE.match(l)
            if m and m.group(2) in handles:
                out.append((m.group(1), _tvm_norm_shape(m.group(3)), m.group(4), m.group(2)))
        return out

    def statements(self):
        """Indices of body lines starting a statement at the body's base
        indent, skipping match_buffer/func_attr preludes and else-branches."""
        starts, depth = [], 0
        for i, l in enumerate(self.body_lines):
            s = l.strip()
            if s and (len(l) - len(l.lstrip())) == self.body_indent and depth == 0 and \
                    not re.match(r'(else|elif|except|finally)\b', s) and not s.startswith("#") and \
                    "T.match_buffer" not in s and "T.func_attr" not in s and "T.evaluate(0)" not in s:
                starts.append(i)
            code = re.sub(r'#.*$', '', l)
            code = re.sub(r'"(?:[^"\\]|\\.)*"', '', code)
            depth = max(0, depth + code.count("(") + code.count("[") + code.count("{")
                        - code.count(")") - code.count("]") - code.count("}"))
        return starts


class _TVMModule:
    def __init__(self, code):
        m = _TVM_CLASS_RE.search(code)
        if not m:
            raise ValueError("no @I.ir_module class")
        self.preamble = code[:m.start()]
        self.decorators = m.group(1)
        self.class_name = m.group(2)
        body = code[m.end():]
        ded = textwrap.dedent(body)
        self.body_chunks = _mojo_chunks(ded)
        self.funcs = []
        for c in self.body_chunks:
            if c.kind == "def":
                text = c.text()
                kind = "prim" if "@T.prim_func" in text else ("relax" if "@R.function" in text else "other")
                self.funcs.append(_TVMFunc(kind, c.name, c))

    def render(self, extra_chunks_text=None, replace=None):
        parts = []
        for c in self.body_chunks:
            t = c.text()
            if replace and c in replace:
                t = replace[c]
            parts.append(t)
        if extra_chunks_text:
            parts.extend(extra_chunks_text)
        body = "\n\n".join(p for p in parts if p.strip())
        return self.preamble + self.decorators + "class Module:\n" + textwrap.indent(body, "    ") + "\n"


def _tvm_map_buffers(host_bufs, donor_bufs):
    """donor buffer name -> host buffer name for identical (shape, dtype);
    each host buffer used at most once."""
    free = list(host_bufs)
    mapping = {}
    for dn, ds, dt, _dp in donor_bufs:
        for hb in free:
            if hb[1] == ds and hb[2] == dt:
                mapping[dn] = hb[0]
                free.remove(hb)
                break
    return mapping


def _tvm_rename_words(text, mapping):
    if not mapping:
        return text
    rx = re.compile(r'\b(' + "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True)) + r')\b')
    return rx.sub(lambda m: mapping[m.group(1)], text)


class TVMFusionStrategy(FusionStrategy):
    LANGUAGE = "tvm"
    _SUFFIX = "_d"
    _MAX_LINES = 900

    def __init__(self, project_root="projects/tvm", lightweight: bool = False):
        self.project_root = project_root
        self.lightweight = lightweight

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        if parent_a.content.count("\n") + parent_b.content.count("\n") > self._MAX_LINES:
            return False
        return "@I.ir_module" in parent_a.content and "@I.ir_module" in parent_b.content

    # ── shared ─────────────────────────────────────────────────────────

    def _load(self, host, donor):
        try:
            hm, dm = _TVMModule(host.content), _TVMModule(donor.content)
        except ValueError:
            return None, None
        # donor function names get a suffix everywhere in the donor text;
        # one that would still collide with a host name (a child of a
        # child already carries `_d`) gets a numbered one
        host_names = {f.name for f in hm.funcs}
        ren = {}
        for n in {f.name for f in dm.funcs}:
            cand, k = n + self._SUFFIX, 2
            while cand in host_names or cand in ren.values():
                cand, k = f"{n}{self._SUFFIX}{k}", k + 1
            ren[n] = cand
        renamed = _tvm_rename_words(donor.content, ren)
        renamed = renamed.replace(f"{dm.class_name}.", "Module.")
        # a function's exported name lives in a string attribute too, and
        # two functions with the same global_symbol are one ICHECK away
        renamed = re.sub(r'("global_symbol"\s*:\s*")(\w+)(")',
                         lambda m: m.group(1) + ren.get(m.group(2), m.group(2) + self._SUFFIX) + m.group(3),
                         renamed)
        try:
            dm = _TVMModule(renamed)
        except ValueError:
            return None, None
        return hm, dm

    def _donor_body(self, df, mapping, host_locals):
        """Donor body lines re-indented to `indent`, buffers mapped, local
        allocations/blocks suffixed to avoid host collisions."""
        lines = df.body_lines
        # drop the match_buffer lines of mapped handles (the host buffer
        # already exists) and rename the rest
        keep = []
        for l in lines:
            m = _TVM_MATCH_BUF_RE.match(l)
            if m and m.group(1) in mapping:
                continue
            if "T.func_attr" in l:
                continue
            keep.append(l)
        text = "\n".join(keep)
        locs = {m.group(2) for l in keep for m in [_TVM_ALLOC_RE.match(l)] if m}
        ren = dict(mapping)
        for n in locs:
            if n not in ren:
                ren[n] = n + self._SUFFIX
        for hl in host_locals:
            if hl not in ren and re.search(r'\b' + re.escape(hl) + r'\b', text):
                ren.setdefault(hl, hl + self._SUFFIX)
        text = _tvm_rename_words(text, ren)
        text = _TVM_BLOCK_RE.sub(lambda m: f'T.block("{m.group(1)}{self._SUFFIX}"', text)
        out = textwrap.dedent(text).split("\n")
        return out

    def _extend_signature(self, hf, df, mapping):
        """Host header with the donor's unmapped buffer/handle params
        appended; returns (new header line, extra match_buffer lines)."""
        header = hf.chunk.lines[hf.header_idx]
        # find the signature span across lines
        j = hf.header_idx
        sig_lines = [header]
        while not re.search(r'\)\s*(->\s*[^:]+)?\s*:\s*$', " ".join(sig_lines)) and j + 1 < len(hf.chunk.lines):
            j += 1
            sig_lines.append(hf.chunk.lines[j])
        sig = " ".join(s.strip() for s in sig_lines)
        extra, extra_mb = [], []
        donor_bufs = {b[0]: b for b in df.buffers()}
        for pname, pkind, pshape, pdtype in df.params:
            if pkind == "buffer" and pname not in mapping:
                extra.append(f'{pname}: T.Buffer({pshape}, "{pdtype}")')
            elif pkind == "handle":
                bound = [b for b in df.buffers() if b[3] == pname]
                if bound and bound[0][0] in mapping:
                    continue
                extra.append(f"{pname}: T.handle")
                for b in bound:
                    extra_mb.append(f'{b[0]} = T.match_buffer({pname}, {b[1]}, "{b[2]}")')
            elif pkind in ("other", "tensor") and pname not in mapping:
                extra.append(f"{pname}: {pdtype}" if pkind == "other" else f'{pname}: R.Tensor({pshape}, "{pdtype}")')
        if extra:
            sig = re.sub(r'\)\s*(->\s*[^:]+)?\s*:\s*$', lambda m: (", " if "()" not in sig else "") + ", ".join(extra) + ")" + (m.group(1) or "") + ":", sig, count=1) if not sig.rstrip().endswith("():") else sig.replace("()", "(" + ", ".join(extra) + ")", 1)
        return sig, extra_mb, (hf.header_idx, j)

    def _rebuild_func(self, hf, new_sig, span, new_body):
        lines = hf.chunk.lines
        head = lines[:span[0]] + [new_sig]
        ind = " " * hf.body_indent
        body = [ind + l if l.strip() else l for l in new_body]
        return "\n".join(head + body)

    def _child(self, code, host, donor, mode, desc):
        return Seed(content=code, metadata={"parents": [host.id, donor.id], "type": "tvm",
                                            "extension": ".py", "mode": mode, "description": desc})

    def _merged_module(self, hm, dm, replace=None):
        extra = [c.text() for c in dm.body_chunks if c.kind == "def" or "module_attrs" not in c.text()]
        return hm.render(extra_chunks_text=extra, replace=replace)

    # ── TIR body combination shared by dataflow and state ─────────────

    def _combine_tir(self, hm, dm, hf, df, cut):
        host_bufs = hf.buffers()
        mapping = _tvm_map_buffers(host_bufs, df.buffers())
        host_locals = {m.group(2) for l in hf.body_lines for m in [_TVM_ALLOC_RE.match(l)] if m}
        d_body = self._donor_body(df, mapping, host_locals)
        new_sig, extra_mb, span = self._extend_signature(hf, df, mapping)
        h_body = [l[hf.body_indent:] if l.strip() else l for l in hf.body_lines]
        stmts = hf.statements()
        # keep match_buffer/func_attr prelude before any insertion point
        prelude_end = 0
        for i, l in enumerate(h_body):
            if "T.match_buffer" in l or "T.func_attr" in l:
                prelude_end = i + 1
        if cut is None:
            cut = len(h_body)
        else:
            cut = max(cut, prelude_end)
        tag = self._tag("state" if cut < len(h_body) else "dataflow")
        body = h_body[:prelude_end] + extra_mb + h_body[prelude_end:cut] + [tag] + d_body + h_body[cut:]
        new_text = self._rebuild_func(hf, new_sig, span, body)
        return new_text, mapping

    # ── dataflow ───────────────────────────────────────────────────────

    def _fuse_dataflow(self, host, donor, direction):
        hm, dm = self._load(host, donor)
        if hm is None:
            return None
        h_prims = [f for f in hm.funcs if f.kind == "prim"]
        d_prims = [f for f in dm.funcs if f.kind == "prim"]
        h_relax = [f for f in hm.funcs if f.kind == "relax"]
        d_relax = [f for f in dm.funcs if f.kind == "relax"]
        if h_prims and d_prims and (not h_relax or random.random() < 0.5):
            hf, df = random.choice(h_prims), random.choice(d_prims)
            new_text, mapping = self._combine_tir(hm, dm, hf, df, None)
            extra = [c.text() for c in dm.body_chunks if c.kind == "def" and c is not df.chunk]
            code = hm.render(extra_chunks_text=extra, replace={hf.chunk: new_text})
            return self._child(code, host, donor, f"df_{direction}",
                               f"TVM dataflow {host.id}+{donor.id}: {df.name} appended to {hf.name}, {len(mapping)} buffers shared")
        if h_relax and d_relax:
            hf = random.choice(h_relax)
            df = random.choice(d_relax)
            call = self._relax_call(hf, df)
            code = self._merged_module(hm, dm, replace=({hf.chunk: call[0]} if call else None))
            return self._child(code, host, donor, f"df_{direction}",
                               f"TVM dataflow {host.id}+{donor.id}: relax {df.name} {'called from' if call else 'merged into'} {hf.name}")
        code = self._merged_module(hm, dm)
        return self._child(code, host, donor, f"df_{direction}", f"TVM module merge {host.id}+{donor.id}")

    def _relax_call(self, hf, df):
        """Host relax body with `lv = Module.df(args)` inserted, args being
        host params of identical R.Tensor signature; None if not typable."""
        host_params = [(n, s, d) for n, k, s, d in hf.params if k == "tensor"]
        args = []
        for n, k, s, d in df.params:
            if k != "tensor":
                return None
            cands = [hp for hp in host_params if hp[1] == s and hp[2] == d]
            if not cands:
                return None
            args.append(random.choice(cands)[0])
        ind = " " * hf.body_indent
        stmt = f"{ind}ffl_call{self._SUFFIX} = Module.{df.name}({', '.join(args)})  {self._tag('dataflow')}"
        lines = hf.chunk.lines
        # insert after the signature, before the body (dataflow blocks are
        # fine to precede: the call is a plain binding)
        j = hf.header_idx
        while j + 1 < len(lines) and not re.search(r'\)\s*(->\s*[^:]+)?\s*:\s*$', " ".join(lines[hf.header_idx:j + 1])):
            j += 1
        new = lines[:j + 1] + [stmt] + lines[j + 1:]
        return ("\n".join(new),)

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._fuse_dataflow(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [c for c in (self._fuse_dataflow(parent_a, parent_b, "ab"),
                            self._fuse_dataflow(parent_b, parent_a, "ba")) if c]


class TVMStateFusionStrategy(TVMFusionStrategy):
    def _fuse_state(self, host, donor, direction):
        hm, dm = self._load(host, donor)
        if hm is None:
            return None
        h_prims = [f for f in hm.funcs if f.kind == "prim"]
        d_prims = [f for f in dm.funcs if f.kind == "prim"]
        if not h_prims or not d_prims:
            return None
        hf, df = random.choice(h_prims), random.choice(d_prims)
        stmts = hf.statements()
        if not stmts:
            return None
        cut = random.choice(stmts)
        new_text, mapping = self._combine_tir(hm, dm, hf, df, cut)
        extra = [c.text() for c in dm.body_chunks if c.kind == "def" and c is not df.chunk]
        code = hm.render(extra_chunks_text=extra, replace={hf.chunk: new_text})
        return self._child(code, host, donor, f"state_{direction}",
                           f"TVM state {host.id}+{donor.id}: {df.name} spliced into {hf.name} at {cut}, {len(mapping)} buffers shared")

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._fuse_state(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [c for c in (self._fuse_state(parent_a, parent_b, "ab"),
                            self._fuse_state(parent_b, parent_a, "ba")) if c]


class TVMDeclarationFusionStrategy(TVMFusionStrategy):
    def _fuse_decl(self, host, donor, direction):
        hm, dm = self._load(host, donor)
        if hm is None:
            return None
        d_prims = [f for f in dm.funcs if f.kind == "prim"]
        h_prims = [f for f in hm.funcs if f.kind == "prim"]
        h_relax = [f for f in hm.funcs if f.kind == "relax"]
        if not d_prims:
            return None
        df = random.choice(d_prims)
        dbufs = df.buffers()
        if h_relax and random.random() < 0.6:
            hf = random.choice(h_relax)
            host_t = [(n, s, d) for n, k, s, d in hf.params if k == "tensor"]
            if len(dbufs) < 2 or [p for p in df.params if p[1] not in ("buffer", "handle")]:
                return None
            ins, out = dbufs[:-1], dbufs[-1]
            args = []
            for _bn, s, d, _p in ins:
                c = [hp for hp in host_t if hp[1] == s and hp[2] == d]
                if not c:
                    return None
                args.append(random.choice(c)[0])
            ind = " " * hf.body_indent
            stmt = (f"{ind}ffl_tir{self._SUFFIX} = R.call_tir(Module.{df.name}, ({', '.join(args)},), "
                    f'out_sinfo=R.Tensor({out[1]}, "{out[2]}"))  {self._tag("declaration")}')
            lines = hf.chunk.lines
            j = hf.header_idx
            while j + 1 < len(lines) and not re.search(r'\)\s*(->\s*[^:]+)?\s*:\s*$', " ".join(lines[hf.header_idx:j + 1])):
                j += 1
            new = "\n".join(lines[:j + 1] + [stmt] + lines[j + 1:])
            code = self._merged_module(hm, dm, replace={hf.chunk: new})
            return self._child(code, host, donor, f"decl_{direction}",
                               f"TVM declaration {host.id}+{donor.id}: R.call_tir(Module.{df.name})")
        if not h_prims:
            return None
        hf = random.choice(h_prims)
        mapping = _tvm_map_buffers(hf.buffers(), dbufs)
        if [p for p in df.params if p[1] not in ("buffer", "handle")]:
            return None
        args = []
        for pname, pkind, _s, _d in df.params:
            bn = pname if pkind == "buffer" else next((b[0] for b in dbufs if b[3] == pname), None)
            if bn is None or bn not in mapping:
                return None
            args.append(mapping[bn])
        stmts = hf.statements()
        h_body = [l[hf.body_indent:] if l.strip() else l for l in hf.body_lines]
        cut = random.choice(stmts + [len(h_body)]) if stmts else len(h_body)
        call = f"Module.{df.name}({', '.join(args)})  {self._tag('declaration')}"
        body = h_body[:cut] + [call] + h_body[cut:]
        header = hf.chunk.lines[hf.header_idx]
        new_sig, _mb, span = self._extend_signature(hf, df, {b[0]: b[0] for b in dbufs})
        new_text = self._rebuild_func(hf, header if span[1] == span[0] else " ".join(s.strip() for s in hf.chunk.lines[span[0]:span[1] + 1]), span, body)
        extra = [c.text() for c in dm.body_chunks if c.kind == "def"]
        code = hm.render(extra_chunks_text=extra, replace={hf.chunk: new_text})
        return self._child(code, host, donor, f"decl_{direction}",
                           f"TVM declaration {host.id}+{donor.id}: {call[:50]}")

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._fuse_decl(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [c for c in (self._fuse_decl(parent_a, parent_b, "ab"),
                            self._fuse_decl(parent_b, parent_a, "ba")) if c]


# ---------------------------------------------------------------------------
# Lean 4
# ---------------------------------------------------------------------------
#
# A Lean file is a header (`module`/`import`) and a flat sequence of
# commands; core/lean_text.py reads one (commands, scopes, declarations,
# `by`/`do` blocks). All three techniques put both parents in one file
# under one merged header, and all of them first rename every donor
# declaration whose name the host already declares: the orchestrator
# chains techniques with the same donor, so without that a chained child
# declares the donor's names twice and fails on "already declared" before
# anything interesting runs.
#
#   dataflow     the donor follows the host, and some of the donor's uses
#                of its own names (a declaration, or a binder of the
#                declaration it sits in) are pointed at a host declaration
#                instead — preferably one with the same declared type, so
#                the edge type-checks and a host value really flows into
#                the donor's computation.
#   state        the four-segment interleave at three granularities: the
#                file's command sequence (closing and reopening the
#                namespaces/sections open at each cut), a tactic proof
#                (the donor's tactics run on the host's goal — the proof
#                state is Lean's program state — each segment under `try`
#                so a tactic that does not apply is a no-op, and the
#                kernel re-checks whatever proof comes out), and a `do`
#                block of two `IO Unit` programs.
#   declaration  a host declaration is made to depend on a donor one:
#                `extends` a donor structure, a constructor taking a donor
#                type, a new inductive/structure over both with derived
#                instances, a host and a donor definition in one `mutual`
#                block, or a host theorem registered with an attribute
#                (`simp`, `grind`) the donor's proofs then use.

from core import lean_text as _lean


class LeanFusionStrategy(FusionStrategy):
    """Dataflow fusion for Lean 4 (projects/lean)."""

    LANGUAGE = "lean"
    _TYPED_SHARE = 0.6
    _KINDED_SHARE = 0.85
    _PROBE_SHARE = 0.5

    def __init__(self, project_root="projects/lean", lightweight: bool = False):
        self.project_root = project_root
        self.mutation = True
        self.mut = BaseMutator()
        self.lightweight = lightweight

    # ── shared helpers ──────────────────────────────────────────────

    def _strip_comments(self, code: str) -> str:
        return _lean.mask(code)

    def _split(self, seed: Seed):
        header, body = _lean.split_header(seed.content)
        if self.mutation:
            body = self.mut.mutate(body)
        return header, body

    @staticmethod
    def _closed(body: str) -> str:
        """`body` with the namespaces/sections it leaves open closed, so
        that whatever follows it is at the root again."""
        stack = _lean.open_scopes_at_end(body)
        return body.rstrip("\n") + ("\n" + "\n".join(_lean.close_scopes(stack)) if stack else "")

    def _meta(self, extra: dict) -> dict:
        return {"type": "lean", "extension": ".lean", **extra}

    # ── dataflow ────────────────────────────────────────────────────

    @staticmethod
    def _norm(t: str) -> str:
        return " ".join(t.replace("(", " ( ").replace(")", " ) ").split())

    def _host_pool(self, code_a: str):
        out = []
        for d in _lean.declarations(code_a):
            if d.kind == "example" or not d.fqname:
                continue
            out.append(d)
        return out

    def _donor_targets(self, code_b: str):
        """[(name, kind_class, signature, (lo, hi) offsets or None)]: names
        the donor uses that it declares itself — its declarations (renamed
        file-wide) and the explicit binders of each declaration (renamed
        inside that declaration only)."""
        lines = code_b.split("\n")
        offs = [0]
        for ln in lines:
            offs.append(offs[-1] + len(ln) + 1)
        cmds = _lean.split_commands(code_b)
        masked_lines = _lean.mask(code_b).split("\n")
        targets = []
        for d in _lean.declarations(code_b, cmds):
            sig = self._norm(d.binders + " : " + d.type) if d.type else None
            targets.append((d.name.split(".")[-1], _lean.kind_class(d.kind), sig, None, d))
        # Binders are renamed inside their own command only: those of every
        # declaration, and of every `example` (most of the test suite is
        # examples, which declare no name a host could stand in for).
        for cmd in cmds:
            if cmd.keyword not in _lean.DECL_KEYWORDS:
                continue
            head = "\n".join(masked_lines[cmd.head_line:cmd.end])
            cut = re.search(r":=|\bwhere\b|\n\|", head)
            binders = head[:cut.start()] if cut else head
            lo, hi = offs[cmd.start], offs[min(cmd.end, len(lines))]
            for grp, typ in _lean._BINDER_RE.findall(binders):
                for nm in grp.split():
                    if re.match(r"^[A-Za-z_][\w']*$", nm) and nm not in _lean.KEYWORDS:
                        targets.append((nm, "term", self._norm(" : " + typ), (lo, hi), None))
        return targets

    def _use_sites(self, code: str, name: str, span, decl_heads):
        m = _lean.mask(code)
        pat = _lean.ident_pattern(name)
        out = []
        for x in pat.finditer(m):
            if span and not (span[0] <= x.start() < span[1]):
                continue
            if x.start() in decl_heads:
                continue
            # a binder occurrence `(name :` / `fun name =>` is a definition
            tail = m[x.end():x.end() + 4]
            head = m[max(0, x.start() - 4):x.start()]
            if re.match(r"\s*:(?!=)", tail) and re.search(r"[({\[⦃]\s*$|\s$", head) and \
                    re.search(r"[({\[⦃]", m[max(0, x.start() - 40):x.start()]):
                continue
            out.append(x.start())
        return out

    def _decl_heads(self, code: str):
        m = _lean.mask(code)
        heads = set()
        for x in _lean._NAME_AFTER_KW_RE.finditer(m):
            heads.add(x.start("name"))
            # `def Ns.name`: the last component is what a rename matches
            nm = x.group("name")
            if "." in nm:
                heads.add(x.start("name") + nm.rfind(".") + 1)
        return heads

    def rename_across(self, code_a: str, code_b: str, names_a=None, names_b=None):
        pool = self._host_pool(code_a)
        if not pool:
            return code_a, code_b
        targets = self._donor_targets(code_b)
        heads = self._decl_heads(code_b)
        usable = []
        for t in targets:
            sites = self._use_sites(code_b, t[0], t[3], heads)
            if sites:
                usable.append((t, sites))
        if not usable:
            return code_a, code_b
        r = random.random()
        choice = None
        tier = "any"
        if r < self._TYPED_SHARE:
            by_sig = collections.defaultdict(list)
            for d in pool:
                if d.type:
                    by_sig[self._norm((d.binders + " : " if d.binders else " : ") + d.type)].append(d)
                    if not d.binders:
                        by_sig[self._norm(" : " + d.type)].append(d)
            typed = [(t, s, by_sig[t[2]]) for t, s in usable if t[2] and by_sig.get(t[2])]
            # A host function `f (x : T) : T` (or `f : T → T`) can take
            # any donor value of type T: the use `y` becomes `(f y)`, and
            # the donor computes on what the host function made of its
            # value.
            endo = collections.defaultdict(list)
            for d in pool:
                if d.kind not in ("def", "abbrev") or re.search(r"[{\[⦃]", d.binders):
                    continue
                bs = _lean._BINDER_RE.findall(d.binders)
                if len(bs) == 1 and len(bs[0][0].split()) == 1 and \
                        self._norm(bs[0][1]) == self._norm(d.type):
                    endo[self._norm(" : " + d.type)].append(d)
                elif not d.binders and "→" in d.type:
                    parts = [self._norm(x) for x in d.type.split("→")]
                    if len(parts) == 2 and parts[0] == parts[1]:
                        endo[self._norm(" : " + parts[0])].append(d)
            wraps = [(t, s, endo[t[2]]) for t, s in usable if t[2] and endo.get(t[2])]
            if wraps and (not typed or random.random() < 0.5):
                (name, _k, _sig, _span, _d), sites, cands = random.choice(wraps)
                f = random.choice(cands)
                n = min(pick_occurrence_count(), len(sites))
                chosen = sorted(random.sample(sites, n), reverse=True)
                out = code_b
                for pos in chosen:
                    out = out[:pos] + f"({f.fqname} {name})" + out[pos + len(name):]
                if out != code_b:
                    self._last_edge = (name, f.fqname, "through")
                    return code_a, self._tag_renamed_lines(code_b, out)
            if typed:
                t, s, cands = random.choice(typed)
                choice = (t, s, random.choice(cands))
                tier = "typed"
        if choice is None and r < self._KINDED_SHARE:
            kinded = []
            for t, s in usable:
                same = [d for d in pool if _lean.kind_class(d.kind) == t[1]]
                if same:
                    kinded.append((t, s, same))
            if kinded:
                t, s, cands = random.choice(kinded)
                choice = (t, s, random.choice(cands))
                tier = "kinded"
        if choice is None:
            t, s = random.choice(usable)
            choice = (t, s, random.choice(pool))
        (name, _k, _sig, _span, _d), sites, target = choice
        if target.fqname.split(".")[-1] == name and target.fqname == name:
            return code_a, code_b
        n = min(pick_occurrence_count(), len(sites))
        chosen = set(random.sample(sites, n))
        renamed = _lean.replace_ident(code_b, name, target.fqname, positions=chosen)
        if renamed == code_b:
            return code_a, code_b
        self._last_edge = (name, target.fqname, tier)
        return code_a, self._tag_renamed_lines(code_b, renamed)

    def _resists_tagging(self, line: str) -> bool:
        # A `--` tag after an unterminated string or block comment would
        # land inside it; masking the line alone tells us.
        s = line.rstrip()
        return s.endswith("\\") or s.count('"') % 2 == 1 or "/-" in s and "-/" not in s

    def _probes(self, code: str, names):
        """Commands that push a fused name through more of the system than
        its definition did: the delaborator (`#print`), the kernel's axiom
        traversal (`#print axioms`), the compiler and the interpreter
        (`#eval`), and definitional unfolding checked by the kernel
        (`example ... := rfl`)."""
        if not names or random.random() >= self._PROBE_SHARE:
            return ""
        decls = {d.fqname: d for d in _lean.declarations(code)}
        out = []
        for nm in random.sample(sorted(names), min(2, len(names))):
            d = decls.get(nm)
            opts = [f"#print {nm}", f"#print axioms {nm}", f"#check @{nm}"]
            if d is not None and d.kind in ("def", "abbrev") and not d.binders and \
                    d.type and not re.search(r"\bProp\b|\bType\b|→|∀", d.type):
                opts += [f"#eval {nm}", f"example : {nm} = {nm} := rfl",
                         f"#reduce {nm}"]
            out.append(random.choice(opts))
        tag = self._tag("dataflow")
        return "\n".join(f"{c}  {tag}" for c in out)

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        ha, body_a = self._split(parent_a)
        hb, body_b = self._split(parent_b)
        body_b, _ = _lean.rename_collisions(body_b, body_a)
        body_a = self._closed(body_a)
        body_b = self._closed(body_b)
        self._last_edge = None
        direction = "ab"
        before = body_b
        body_a, body_b = self.rename_across(body_a, body_b)
        renamed = body_b != before
        if not renamed and not self._host_pool(body_a) and self._host_pool(body_b):
            # The host declares nothing a donor use could be pointed at
            # (a file of `example`s): ask the reverse question, with the
            # donor's declarations first so they are in scope.
            before = body_a
            body_b, body_a = self.rename_across(body_b, body_a)
            renamed = body_a != before
            if renamed:
                body_a, body_b = body_b, body_a
                direction = "ba"
        probes = self._probes(body_a, {self._last_edge[1]} if renamed and self._last_edge else
                              {d.fqname for d in self._host_pool(body_a)[:5]})
        content = _lean.assemble(_lean.merge_headers(ha, hb), body_a, body_b, probes)
        tier = self._last_edge[2] if renamed and self._last_edge else "none"
        return Seed(content=content, metadata=self._meta({
            "parents": [parent_a.id, parent_b.id],
            "mode": f"df_{tier}_{direction}",
            "description": f"Fused {parent_a.id} + {parent_b.id}",
        }))


class LeanStateFusionStrategy(LeanFusionStrategy):
    """State fusion for Lean 4: command-level, tactic-level or `do`-level
    four-segment interleave (see the section comment)."""

    _TACTIC_SHARE = 0.45
    _DO_SHARE = 0.5

    # ── command level ───────────────────────────────────────────────

    def _cut(self, body: str):
        """(prefix_lines, suffix_lines) of `body` at a state point, with the
        scopes open there closed at the end of the prefix and reopened at
        the start of the suffix."""
        from .state_analysis import pick_state_point, split_at_point
        point = pick_state_point(body, "lean", self.project_root,
                                 lightweight=getattr(self, "lightweight", False))
        res = split_at_point(body, point, "lean")
        if res is None:
            lines = body.split("\n")
            return lines, [], point
        prefix, suffix, split = res
        cmds = _lean.split_commands(body)
        k = next((i for i, c in enumerate(cmds) if c.start >= split), len(cmds))
        stack = _lean.scope_stack_before(cmds, k, body.split("\n"))
        if stack and suffix:
            prefix = list(prefix) + _lean.close_scopes(stack)
            suffix = _lean.reopen_scopes(stack) + list(suffix)
        return list(prefix), list(suffix), point

    def _tagged(self, seg):
        seg = list(seg)
        idx = next((i for i, ln in enumerate(seg) if ln.strip() and not self._resists_tagging(ln)
                    and not ln.lstrip().startswith(("/-", "--"))), None)
        if idx is not None:
            seg[idx] = f"{seg[idx]}  {self._tag('state')}"
        return seg

    def _command_level(self, hbody, dbody):
        hp, hs, hpt = self._cut(hbody)
        dp, ds, _ = self._cut(dbody)
        fused = "\n".join(hp + [""] + self._tagged(dp) + [""] + hs + [""] + self._tagged(ds))
        return fused, f"cmd_{hpt.category if hpt else 'end'}"

    # ── block level ─────────────────────────────────────────────────

    def _decl_of_line(self, cmds, line):
        for c in cmds:
            if c.start <= line < c.end:
                return c
        return None

    def _pick_block(self, body, kind, min_stmts):
        cmds = _lean.split_commands(body)
        out = []
        for b in _lean.blocks(body):
            if b.kind != kind or len(b.stmt_lines) < min_stmts:
                continue
            c = self._decl_of_line(cmds, b.opener_line)
            if c is None or c.keyword not in _lean.DECL_KEYWORDS:
                continue
            if kind == "do":
                head = "\n".join(body.split("\n")[c.start:b.opener_line + 1])
                if ":=" not in head or not re.search(r"\bIO\s+(?:P?Unit|Unit)\b", head):
                    continue
            out.append((b, c))
        return out

    def _live(self, body_lines, cmd, block, cut_line):
        d_binders = ""
        for d in _lean.declarations("\n".join(body_lines[cmd.start:cmd.end])):
            d_binders = d.binders
            break
        names = _lean.binder_names(d_binders)
        names += _lean.hypotheses(body_lines[block.start:cut_line])
        return list(dict.fromkeys(names))

    def _block_level(self, hbody, dbody, kind):
        hcands = self._pick_block(hbody, kind, 1)
        dcands = self._pick_block(dbody, kind, 1)
        if not hcands or not dcands:
            return None
        hb, hc = random.choice(hcands)
        db, dc = random.choice(dcands)
        hl = hbody.split("\n")
        dl = dbody.split("\n")
        # Host cut: before one of its statements, or at the end of the
        # block, weighted by how many hypotheses/locals are live there.
        cuts = hb.stmt_lines[1:] + [hb.end]
        weights = [1 + len(self._live(hl, hc, hb, c)) for c in cuts]
        hcut = random.choices(cuts, weights=weights, k=1)[0]
        dcuts = db.stmt_lines[1:] + [db.end]
        dcut = random.choice(dcuts)
        dpre = dl[db.start:dcut]
        dsuf = dl[dcut:db.end]
        # Bridge: some of the donor's local names become host ones live at
        # the cut, so a donor tactic `simp at h` / `exact h` acts on a host
        # hypothesis instead of failing on an unknown name.
        host_live = self._live(hl, hc, hb, hcut)
        donor_live = self._live(dl, dc, db, db.end)
        mapping = {}
        if host_live:
            for n in donor_live:
                if random.random() < 0.5:
                    mapping[n] = random.choice(host_live)
        def bridge(seg):
            text = "\n".join(seg)
            for old, new in mapping.items():
                if old != new:
                    text = _lean.replace_ident(text, old, new)
            return text.split("\n") if text else []
        dpre, dsuf = bridge(dpre), bridge(dsuf)
        tag = self._tag("state")
        ind = " " * hb.indent

        def wrap(seg):
            if not any(s.strip() for s in seg):
                return []
            body = _lean.reindent(seg, db.indent, hb.indent + (2 if kind == "by" else 0))
            if kind == "by":
                return [f"{ind}try  {tag}"] + body
            return self._tagged(body)

        new_lines = (hl[:hcut] + wrap(dpre) + hl[hcut:hb.end] + wrap(dsuf) + hl[hb.end:])
        fused_host = "\n".join(new_lines)
        return fused_host, f"{kind}_{len(host_live)}live"

    # ── fuse ────────────────────────────────────────────────────────

    def _build_state_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
        hh, hbody = self._split(host)
        dh, dbody = self._split(donor)
        dbody, _ = _lean.rename_collisions(dbody, hbody)
        mode = None
        fused = None
        # The granularity is drawn among those this pair supports: most
        # pairs have no `do` program on both sides, and drawing the share
        # blind would almost never reach it.
        for kind, share in (("do", self._DO_SHARE), ("by", self._TACTIC_SHARE)):
            if random.random() >= share:
                continue
            res = self._block_level(hbody, dbody, kind)
            if res:
                # the donor's whole program goes first: its tactics and
                # statements name its own lemmas and definitions
                fused = self._closed(dbody) + "\n\n" + res[0]
                mode = res[1]
                break
        if fused is None:
            fused, mode = self._command_level(hbody, dbody)
        content = _lean.assemble(_lean.merge_headers(hh, dh), fused)
        return Seed(content=content, metadata=self._meta({
            "parents": [host.id, donor.id],
            "mode": f"state_{mode}_{direction}",
            "description": f"State-fused {host.id} <- {donor.id} ({direction})",
        }))

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_state_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [self._build_state_fused(parent_a, parent_b, "ab"),
                self._build_state_fused(parent_b, parent_a, "ba")]


class LeanDeclarationFusionStrategy(LeanFusionStrategy):
    """Declaration fusion for Lean 4 (see the section comment). Every mode
    makes a *host* declaration's elaboration depend on a *donor*
    declaration, which is what puts the two programs' declarations through
    the same checks: structure elaboration with inherited fields,
    inductive positivity and recursor/`noConfusion`/`sizeOf` generation,
    the deriving handlers, mutual-recursion elaboration and termination
    checking, and simp/grind lemma registration."""

    DERIVINGS = ["Repr", "BEq", "Hashable", "DecidableEq", "Ord", "Inhabited",
                 "Nonempty", "ReflBEq", "LawfulBEq"]
    ATTRIBUTES = ["simp", "grind =", "grind", "grind →", "grind ←", "grind _=_",
                  "local simp", "simp ←", "simp ↓"]
    DEF_ATTRIBUTES = ["simp", "grind", "grind =", "irreducible", "reducible", "semireducible",
                      "inline", "noinline", "specialize", "macro_inline", "instance",
                      "local simp", "match_pattern", "always_inline", "implicit_reducible"]

    def _type_ref(self, d):
        """A closed type expression for type declaration `d`, or None:
        explicit `(α : Type ...)`/`(α : Sort ...)` parameters are
        instantiated with `Nat`, anything else is not attempted."""
        if d.params_free:
            return d.fqname
        params = _lean._BINDER_RE.findall(d.binders)
        if re.search(r"[{\[⦃]", d.binders):
            return None
        args = []
        for grp, typ in params:
            if not re.match(r"^\s*(?:Type|Sort)\b", typ):
                return None
            args += ["Nat"] * len(grp.split())
        return f"({d.fqname} {' '.join(args)})" if args else d.fqname

    def _types(self, body):
        return [(d, self._type_ref(d)) for d in _lean.declarations(body)
                if d.kind in ("structure", "inductive", "class") and self._type_ref(d)]

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        a = _lean.split_header(parent_a.content)[1]
        b = _lean.split_header(parent_b.content)[1]
        da, db = _lean.declarations(a), _lean.declarations(b)
        return bool(da) and bool(db)

    # each mode returns (content_body, mode) or None

    def _mode_extends(self, hbody, dbody):
        hs = [d for d in _lean.declarations(hbody) if d.kind in ("structure", "class")]
        ds = [d for d in _lean.declarations(dbody) if d.kind in ("structure", "class")]
        if not hs or not ds:
            return None
        h = random.choice(hs)
        d = random.choice(ds)
        ref = d.fqname if d.params_free else None
        if ref is None:
            hparams = _lean.binder_names(h.binders)
            if d.explicit_arity == 1 and hparams:
                ref = f"{d.fqname} {hparams[0]}"
            else:
                return None
        cmds = _lean.split_commands(hbody)
        cmd = cmds[h.command_index]
        lines = hbody.split("\n")
        tag = self._tag("declaration")
        for i in range(cmd.head_line, cmd.end):
            ln = lines[i]
            m = re.search(r"\bextends\b", ln)
            if m:
                lines[i] = ln[:m.end()] + f" {ref}," + ln[m.end():] + f"  {tag}"
                break
            m = re.search(r"\s(where|:=)\s*$|\swhere\s", ln)
            if m:
                lines[i] = ln[:m.start()] + f" extends {ref}" + ln[m.start():] + f"  {tag}"
                break
        else:
            lines[cmd.head_line] = lines[cmd.head_line].rstrip() + f" extends {ref}  {tag}"
        return self._closed(dbody) + "\n\n" + "\n".join(lines), "extends"

    def _mode_ctor(self, hbody, dbody):
        hs = [d for d in _lean.declarations(hbody) if d.kind == "inductive" and
              (not d.type or re.match(r"^(?:Type|Prop|Sort)\b[\w\s]*$", d.type))]
        ds = self._types(dbody)
        if not hs or not ds:
            return None
        h = random.choice(hs)
        d, dref = random.choice(ds)
        hself = h.fqname.split(".")[-1]
        hargs = _lean.binder_names(h.binders)
        hty = f"({hself} {' '.join(hargs)})" if hargs else hself
        arg = random.choice([dref, f"List {dref}", f"Option {dref}", f"{dref} → {hty}",
                             f"Array {hty}", f"{hty} → {dref}", f"{dref} × {hty}"])
        cmds = _lean.split_commands(hbody)
        cmd = cmds[h.command_index]
        lines = hbody.split("\n")
        # after the last constructor line (before `deriving`)
        last = None
        m = _lean.mask(hbody).split("\n")
        for i in range(cmd.head_line, cmd.end):
            if re.match(r"^\s*\|", m[i]):
                last = i
        if last is None:
            return None
        j = last + 1
        while j < cmd.end and m[j].strip() and not re.match(r"^\s*(?:\||deriving\b)", m[j]) \
                and (len(m[j]) - len(m[j].lstrip())) > (len(m[last]) - len(m[last].lstrip())):
            j += 1
        indent = re.match(r"^\s*", lines[last]).group(0)
        cname = f"fflCtor{random.randint(0, 9999)}"
        lines.insert(j, f"{indent}| {cname} (x : {arg})  {self._tag('declaration')}")
        return self._closed(dbody) + "\n\n" + "\n".join(lines), "ctor"

    def _mode_mix(self, hbody, dbody):
        hs, ds = self._types(hbody), self._types(dbody)
        if not hs or not ds:
            return None
        (_h, href), (_d, dref) = random.choice(hs), random.choice(ds)
        k = random.randint(0, 99999)
        der = random.sample(self.DERIVINGS, random.randint(1, 3))
        tag = self._tag("declaration")
        if random.random() < 0.5:
            decl = (f"inductive FflMix{k} where  {tag}\n"
                    f"  | host : {href} → FflMix{k}\n"
                    f"  | donor : {dref} → FflMix{k}\n"
                    f"  | both : {href} → {dref} → List FflMix{k} → FflMix{k}\n"
                    f"  deriving {', '.join(der)}")
        else:
            decl = (f"structure FflPair{k} where  {tag}\n"
                    f"  host : {href}\n"
                    f"  donor : {dref}\n"
                    f"  deriving {', '.join(der)}")
        return self._closed(dbody) + "\n\n" + self._closed(hbody) + "\n\n" + decl, "mix"

    def _mode_mutual(self, hbody, dbody):
        hd = [d for d in _lean.declarations(hbody) if d.kind == "def" and d.depth == 0]
        dd = [d for d in _lean.declarations(dbody) if d.kind == "def" and d.depth == 0]
        if not hd or not dd:
            return None
        h, d = random.choice(hd), random.choice(dd)
        hcmds, dcmds = _lean.split_commands(hbody), _lean.split_commands(dbody)
        hc, dc = hcmds[h.command_index], dcmds[d.command_index]
        hl, dl = hbody.split("\n"), dbody.split("\n")
        dpre = "\n".join(dl[:dc.start])
        dpost = "\n".join(dl[dc.end:])
        tag = self._tag("declaration")
        block = ([f"mutual  {tag}"] + hl[hc.start:hc.end] + [""] + dl[dc.start:dc.end] + ["end"])
        new_host = "\n".join(hl[:hc.start] + block + hl[hc.end:])
        return "\n\n".join(p for p in (dpre, new_host, dpost) if p.strip()), "mutual"

    def _mode_attr(self, hbody, dbody):
        cands = [d for d in _lean.declarations(hbody) if d.kind in ("theorem", "lemma", "def", "abbrev")]
        if not cands:
            return None
        t = random.choice(cands)
        # On a definition, `simp`/`grind` register its equation lemmas
        # (generated on demand — structural and well-founded recursion
        # each have their own generator); the transparency and compiler
        # attributes change how the donor's `rfl`/`decide`/`simp` and the
        # code generator see it.
        attr = random.choice(self.ATTRIBUTES if t.kind in ("theorem", "lemma") else self.DEF_ATTRIBUTES)
        line = f"attribute [{attr}] {t.fqname}  {self._tag('declaration')}"
        return self._closed(hbody) + "\n\n" + line + "\n\n" + dbody, "attr"

    def _build_declaration_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
        hh, hbody = self._split(host)
        dh, dbody = self._split(donor)
        dbody, _ = _lean.rename_collisions(dbody, hbody)
        modes = [self._mode_extends, self._mode_ctor, self._mode_mix,
                 self._mode_mutual, self._mode_attr]
        random.shuffle(modes)
        res = None
        for m in modes:
            res = m(hbody, dbody)
            if res:
                break
        if res is None:
            # Nothing of the donor's fits the host (a host of `example`s
            # declares nothing to extend or register): the dependency can
            # still run the other way between the same two programs.
            hbody2, _ = _lean.rename_collisions(hbody, dbody)
            for m in modes:
                res = m(dbody, hbody2)
                if res:
                    direction = f"{direction}r"
                    break
        if res is None:
            body, mode = self._closed(hbody) + "\n\n" + dbody, "none"
        else:
            body, mode = res
        content = _lean.assemble(_lean.merge_headers(hh, dh), body)
        return Seed(content=content, metadata=self._meta({
            "parents": [host.id, donor.id],
            "mode": f"decl_{mode}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({direction})",
        }))

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._build_declaration_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [self._build_declaration_fused(parent_a, parent_b, "ab"),
                self._build_declaration_fused(parent_b, parent_a, "ba")]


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


# ---------------------------------------------------------------------------
# WebAssembly text (wabt / wasmedge / wamr)
# ---------------------------------------------------------------------------
#
# All three work on core/wat_text.py's canonical form, where every
# reference is by name, so a merge is a rename and a concatenation (see
# that module's docstring). What the three add on top of the merge:
#
#   dataflow     a value the host computes reaches the donor: right after a
#                host `local.set $x` (type T) the value is also written to a
#                fresh global, and one donor instruction that pushed a T out
#                of nothing (`T.const`, `local.get`, `global.get`) reads the
#                global instead. `_start` runs the host, then the donor, so
#                the donor really sees the host's value.
#   state        a donor function's body is spliced into a host function at
#                a random instruction boundary, its parameters becoming
#                locals initialised from host locals of the same type that
#                are live there. The donor's computation then continues
#                from the host's state, in the host's frame, on the host's
#                memory.
#   declaration  a donor function is called from inside a host function
#                with host values for its arguments, or substituted for a
#                host callee of the same signature.
#
# Every insertion is a stack-neutral instruction sequence placed between
# two instructions, which is valid anywhere an instruction is: the operand
# stack below it is untouched. A spliced body that returns is wrapped in a
# block whose result type is the donor function's, so `return` becomes
# `br` to that block.

from core import wat_text as _wat


class WATFusionStrategy(FusionStrategy):
    LANGUAGE = "wat"
    #: A merged module above this is slow to run under the sanitized
    #: engines and says nothing a smaller one would not.
    _MAX_BYTES = 60_000

    def __init__(self, project_root="projects/wabt", lightweight: bool = False):
        self.project_root = project_root
        self.lightweight = lightweight

    # ── seeds → modules ──────────────────────────────────────────────

    def _module(self, seed: Seed):
        text = seed.content or ""
        meta = seed.metadata or {}
        mod = None
        # Corpus seeds and our own children are canonical already; an
        # injected translation is whatever the LLM wrote.
        if meta.get("type") == "wat" or meta.get("wat_canonical"):
            mod = _wat.parse_module(text)
            if mod is not None and mod.entry() is None:
                mod = None
        if mod is None:
            mod = _wat.canonical_module(text)
        if mod is None or mod.entry() is None:
            return None
        return mod

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        if len(parent_a.content or "") + len(parent_b.content or "") > self._MAX_BYTES:
            return False
        ma, mb = self._module(parent_a), self._module(parent_b)
        return ma is not None and mb is not None and _wat.memories_compatible(ma, mb)

    # ── shared helpers ───────────────────────────────────────────────

    @staticmethod
    def _reachable(mod, entry_name):
        """Functions reachable from `entry_name` through direct calls and
        function references, entry excluded; the code a run executes."""
        seen, todo = set(), [entry_name]
        while todo:
            fn = mod.func(todo.pop())
            if fn is None:
                continue
            for ln in fn.body:
                for m in re.finditer(r"\b(?:return_)?call\s+(\$\S+)|ref\.func\s+(\$\S+)", ln):
                    n = m.group(1) or m.group(2)
                    if n not in seen:
                        seen.add(n)
                        todo.append(n)
        for f in mod.of("elem"):
            for m in re.finditer(r"\$\S+?(?=[\s)])", f.text):
                n = m.group(0)
                if mod.func(n) is not None and n not in seen:
                    seen.add(n)
        seen.discard(entry_name)
        return [n for n in seen if mod.func(n) is not None
                and not n.startswith("$ffl_start")]

    def _pick_func(self, mod, names, fallback=(), need_body=False):
        """A function from `names`, else from `fallback` — never any other:
        a "host" function picked from the donor's half turns the fusion
        into a donor-on-donor splice and collides the donor's names."""
        for group in (names, fallback):
            pool = [mod.func(n) for n in group]
            pool = [f for f in pool if f is not None and (f.body or not need_body)
                    and not f.name.startswith("$ffl_start")]
            if pool:
                return random.choice(pool)
        return None

    def _child(self, merged, mode, host_seed, donor_seed, description):
        text = merged.render()
        return Seed(content=text, metadata={
            "type": "wat", "extension": ".wat", "wat_canonical": True,
            "mode": mode, "parents": [host_seed.id, donor_seed.id],
            "description": description,
        })

    def _tagged(self, line, kind):
        return f"{line}  {self._tag(kind)}"

    @staticmethod
    def _live_locals(fn, k):
        """{type: [local]} for params and the locals written before `k`."""
        types = fn.local_types()
        live = {}
        for n, t in fn.params:
            live.setdefault(t, []).append(n)
        for ln in fn.body[:k]:
            x = _wat.local_set_target(ln)
            if x and x in types and x not in live.get(types[x], []):
                live.setdefault(types[x], []).append(x)
        return live

    # ── dataflow ─────────────────────────────────────────────────────

    def _fuse_dataflow(self, host_seed, donor_seed, direction):
        host, donor = self._module(host_seed), self._module(donor_seed)
        if host is None or donor is None:
            return None
        mg = _wat.merge(host, donor, entry="both")
        if mg is None:
            return None
        mod = mg.module
        gtypes = mod.globals()
        # Host producers: (func, index after which to insert, local, type).
        sources = []
        for n in self._reachable(mod, mg.host_entry) + [mg.host_entry]:
            fn = mod.func(n)
            if fn is None:
                continue
            types = fn.local_types()
            for i, ln in enumerate(fn.body):
                x = _wat.local_set_target(ln)
                if x and types.get(x) in _wat.NUMERIC:
                    sources.append((fn, i + 1, x, types[x]))
            for p, t in fn.params:
                if t in _wat.NUMERIC:
                    sources.append((fn, 0, p, t))
        # Donor consumers: (func, line index, type).
        sinks = []
        for n in self._reachable(mod, mg.donor_entry) if mg.donor_entry else []:
            fn = mod.func(n)
            if fn is None:
                continue
            types = fn.local_types()
            for j, ln in enumerate(fn.body):
                t = _wat.producer_type(ln, types, gtypes)
                if t in _wat.NUMERIC:
                    sinks.append((fn, j, t))
        random.shuffle(sources)
        edge = "none"
        by_type = {}
        for s in sinks:
            by_type.setdefault(s[2], []).append(s)
        for fn, i, x, t in sources:
            if t not in by_type:
                continue
            dfn, j, _ = random.choice(by_type[t])
            g = _wat.unique_id("$ffl.df", mod.names())
            mod.fields.insert(0, _wat.Field(kind="global", name=g,
                                            text=f"(global {g} (mut {t}) ({_wat.zero_value(t)}))"))
            # Replace first: when source and sink share a function, the
            # insertion would shift the sink's index.
            old = dfn.body[j]
            dfn.body[j] = self._tagged(f"global.get {g}", "dataflow")
            fn.body[i:i] = [f"local.get {x}", self._tagged(f"global.set {g}", "dataflow")]
            edge = f"{x}:{t} in {fn.name} -> {old.strip()} in {dfn.name}"
            break
        return self._child(mod, f"dataflow_{direction}", host_seed, donor_seed,
                           f"Dataflow-fused {host_seed.id} <- {donor_seed.id} ({direction}; {edge})")

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._fuse_dataflow(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [c for c in (self._fuse_dataflow(parent_a, parent_b, "ab"),
                            self._fuse_dataflow(parent_b, parent_a, "ba")) if c]


class WATStateFusionStrategy(WATFusionStrategy):
    """A donor function's body spliced into a host function at a random
    instruction boundary, its parameters fed from the host's live locals."""

    @staticmethod
    def _defaultable(t):
        return _wat.zero_value(t) != "unreachable"

    def _fuse_state(self, host_seed, donor_seed, direction):
        host, donor = self._module(host_seed), self._module(donor_seed)
        if host is None or donor is None:
            return None
        mg = _wat.merge(host, donor, entry="both")
        if mg is None:
            return None
        mod = mg.module
        hf = self._pick_func(mod, self._reachable(mod, mg.host_entry), mg.host_funcs + [mg.host_entry])
        dnames = self._reachable(mod, mg.donor_entry) if mg.donor_entry else []
        cands = [mod.func(n) for n in dnames]
        cands = [f for f in cands if f is not None and f.body and f is not hf
                 and all(self._defaultable(t) for _, t in f.params + f.locals)]
        if hf is None or not cands:
            return None
        df = random.choice(cands)
        k = random.randint(0, len(hf.body))
        live = self._live_locals(hf, k)
        taken = mod.names()
        label = _wat.unique_id("$ffl.st", taken)
        # The donor's params and locals join the host frame. Their names
        # carry the donor suffix already, so they cannot collide.
        hf.locals.extend(df.params + df.locals)
        init, wired = [], 0
        for n, t in df.params:
            src = live.get(t)
            if src:
                init += [f"local.get {random.choice(src)}", f"local.set {n}"]
                wired += 1
        result = f" (result {' '.join(df.results)})" if df.results else ""
        body = _wat.tail_calls_to_calls(df.body, label)
        splice = ([self._tagged(f"block {label}{result}", "state")] + init + body
                  + ["end"] + ["drop"] * len(df.results))
        hf.body[k:k] = splice
        return self._child(mod, f"state_{direction}", host_seed, donor_seed,
                           f"State-fused {host_seed.id} <- {donor_seed.id} ({direction}; "
                           f"{df.name} into {hf.name} at {k}/{len(hf.body) - len(splice)}, "
                           f"{wired}/{len(df.params)} params wired)")

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._fuse_state(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [c for c in (self._fuse_state(parent_a, parent_b, "ab"),
                            self._fuse_state(parent_b, parent_a, "ba")) if c]


class WATDeclarationFusionStrategy(WATFusionStrategy):
    """A donor function, imported as a declaration, called from inside a
    host function with host values — or substituted for a host callee of
    the same signature, so the host's own call sites run the donor."""

    _SWAP_SHARE = 0.35

    @staticmethod
    def _sig(fn):
        return ([t for _, t in fn.params], list(fn.results))

    def _fuse_declaration(self, host_seed, donor_seed, direction):
        host, donor = self._module(host_seed), self._module(donor_seed)
        if host is None or donor is None:
            return None
        mg = _wat.merge(host, donor, entry="host")
        if mg is None:
            return None
        mod = mg.module
        dfuncs = [mod.func(n) for n in mg.donor_funcs]
        dfuncs = [f for f in dfuncs if f is not None and not f.name.startswith("$ffl_start")]
        if not dfuncs:
            return None
        tag = "declaration"
        hreach = self._reachable(mod, mg.host_entry) + [mg.host_entry]
        if random.random() < self._SWAP_SHARE:
            sites = []
            for n in hreach:
                fn = mod.func(n)
                if fn is None:
                    continue
                for i, ln in enumerate(fn.body):
                    m = re.match(r"\s*((?:return_)?call)\s+(\$\S+)\s*$", ln.split(";;")[0])
                    if not m:
                        continue
                    callee = mod.func(m.group(2))
                    if callee is None:
                        continue
                    for d in dfuncs:
                        if self._sig(d) == self._sig(callee) and d is not callee:
                            sites.append((fn, i, m.group(1), m.group(2), d))
            if sites:
                fn, i, op, old, d = random.choice(sites)
                fn.body[i] = self._tagged(f"{op} {d.name}", tag)
                return self._child(mod, f"decl_swap_{direction}", host_seed, donor_seed,
                                   f"Declaration-fused {host_seed.id} <- {donor_seed.id} "
                                   f"({direction}; {old} -> {d.name} in {fn.name})")
        hf = self._pick_func(mod, hreach, mg.host_funcs)
        if hf is None:
            return None
        d = random.choice(dfuncs)
        k = random.randint(0, len(hf.body))
        live = self._live_locals(hf, k)
        gtypes = mod.globals()
        by_gtype = {}
        for g, t in gtypes.items():
            by_gtype.setdefault(t, []).append(g)
        args, wired = [], 0
        for _, t in d.params:
            if live.get(t) and random.random() < 0.8:
                args.append(f"local.get {random.choice(live[t])}")
                wired += 1
            elif by_gtype.get(t) and random.random() < 0.5:
                args.append(f"global.get {random.choice(by_gtype[t])}")
                wired += 1
            else:
                args.append(_wat.zero_value(t))
        call = args + [self._tagged(f"call {d.name}", tag)] + ["drop"] * len(d.results)
        hf.body[k:k] = call
        return self._child(mod, f"decl_call_{direction}", host_seed, donor_seed,
                           f"Declaration-fused {host_seed.id} <- {donor_seed.id} "
                           f"({direction}; call {d.name} in {hf.name} at {k}, "
                           f"{wired}/{len(d.params)} args from host)")

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        return self._fuse_declaration(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [c for c in (self._fuse_declaration(parent_a, parent_b, "ab"),
                            self._fuse_declaration(parent_b, parent_a, "ba")) if c]


STRATEGY_REGISTRY = {
    "haskell":  _StrategySet("projects/haskell",  HaskellFusionStrategy,
                             HaskellDeclarationFusionStrategy, HaskellStateFusionStrategy),
    "php":      _StrategySet("projects/php",      PHPFusionStrategy,
                             PHPDeclarationFusionStrategy, PHPStateFusionStrategy),
    "clang":    _StrategySet("projects/clang",    ClangFusionStrategy,
                             ClangDeclarationFusionStrategy, ClangStateFusionStrategy),
    # GCC consumes the same languages as clang (C/C++), so it reuses clang's
    # three strategies verbatim rather than cloning them. The strategies are
    # source-to-source and never invoke a compiler, so nothing in them is
    # clang-specific; what differs between the two targets is the driver and
    # the crash oracle, which are per-project files already.
    "gcc":      _StrategySet("projects/gcc",      ClangFusionStrategy,
                             ClangDeclarationFusionStrategy, ClangStateFusionStrategy),
    # CUDA is C++ with attributes; the clang strategies apply as they are,
    # except that every child must stay a .cu file (the clang extension
    # logic would file it as .c): CUDA* below pin the result language.
    "cuda":     _StrategySet("projects/cuda",     CUDAFusionStrategy,
                             CUDADeclarationFusionStrategy, CUDAStateFusionStrategy),
    "flang":    _StrategySet("projects/flang",    FlangFusionStrategy,
                             FlangDeclarationFusionStrategy, FlangStateFusionStrategy),
    "lfortran": _StrategySet("projects/lfortran", LFortranFusionStrategy,
                             LFortranDeclarationFusionStrategy, LFortranStateFusionStrategy),
    "cpython":  _StrategySet("projects/cpython",  CPythonFusionStrategy,
                             CPythonDeclarationFusionStrategy, CPythonStateFusionStrategy),
    "ruby":     _StrategySet("projects/ruby",     RubyFusionStrategy,
                             RubyDeclarationFusionStrategy, RubyStateFusionStrategy),
    "typescript": _StrategySet("projects/typescript", TypeScriptFusionStrategy,
                               TypeScriptDeclarationFusionStrategy,
                               TypeScriptStateFusionStrategy),
    "r":        _StrategySet("projects/r",        RFusionStrategy,
                             RDeclarationFusionStrategy, RStateFusionStrategy),
    "julia":    _StrategySet("projects/julia",    JuliaFusionStrategy,
                             JuliaDeclarationFusionStrategy, JuliaStateFusionStrategy),
    "mlir":     _StrategySet("projects/mlir",     MLIRFusionStrategy,
                             MLIRDeclarationFusionStrategy, MLIRStateFusionStrategy),
    # Triton's triton-opt is an MLIR pass driver reading and writing the
    # same textual IR, so it reuses MLIR's three strategies verbatim — the
    # arrangement GCC has with clang's and tint has with naga's. The
    # strategies are source-to-source and never invoke a compiler; nothing
    # in them is specific to a dialect. What differs between the two
    # targets is the driver (which pass pipeline to run) and the crash
    # oracle.
    "triton":   _StrategySet("projects/triton",   MLIRFusionStrategy,
                             MLIRDeclarationFusionStrategy, MLIRStateFusionStrategy),
    "swift":    _StrategySet("projects/swift",    SwiftFusionStrategy,
                             SwiftDeclarationFusionStrategy, SwiftStateFusionStrategy),
    "naga":     _StrategySet("projects/naga",     NagaFusionStrategy,
                             NagaDeclarationFusionStrategy, NagaStateFusionStrategy),
    # tint is Dawn's WGSL compiler — the same language naga handles — so it
    # reuses naga's three strategies verbatim, the way GCC reuses clang's
    # and SpiderMonkey reuses V8's. The strategies are source-to-source and
    # never invoke a compiler; nothing in them is naga-specific. What
    # differs between the two targets is the driver and the crash oracle.
    "tint":     _StrategySet("projects/tint",     NagaFusionStrategy,
                             NagaDeclarationFusionStrategy, NagaStateFusionStrategy),
    # Rust has no state-fusion strategy; --struct-fusion is its own name for
    # the declaration technique.
    "rust":     _StrategySet("projects/rust",     RustFusionStrategy,
                             RustStructFusionStrategy, RustStateFusionStrategy,
                             struct_alias=True),
    "v8":       _StrategySet("projects/v8",       V8FusionStrategy,
                             V8DeclarationFusionStrategy, V8StateFusionStrategy),
    # SpiderMonkey consumes the same language as V8, so it reuses the same
    # three strategies verbatim rather than cloning them — the same
    # arrangement GCC has with clang's. The strategies are source-to-source
    # and never invoke an engine: nothing in split_js_file,
    # js_toplevel_names or assemble_js_file is V8-specific. What differs
    # between the two targets is the driver, the execution harness and the
    # crash oracle, which are per-project files already.
    "spidermonkey": _StrategySet("projects/spidermonkey", V8FusionStrategy,
                                 V8DeclarationFusionStrategy,
                                 V8StateFusionStrategy),
    "go":       _StrategySet("projects/go",       GoFusionStrategy,
                             GoDeclarationFusionStrategy, GoStateFusionStrategy),
    # XLA consumes HLO text modules; core/hlo_text.py reads and writes them.
    "tvm":      _StrategySet("projects/tvm",      TVMFusionStrategy,
                             TVMDeclarationFusionStrategy, TVMStateFusionStrategy),
    "mojo":     _StrategySet("projects/mojo",     MojoFusionStrategy,
                             MojoDeclarationFusionStrategy, MojoStateFusionStrategy),
    "lean":     _StrategySet("projects/lean",     LeanFusionStrategy,
                             LeanDeclarationFusionStrategy, LeanStateFusionStrategy),
    "xla":      _StrategySet("projects/xla",      XLAFusionStrategy,
                             XLADeclarationFusionStrategy, XLAStateFusionStrategy),
    # wabt, WasmEdge and WAMR all consume WebAssembly text (WasmEdge and
    # WAMR via wabt's wat2wasm), so they share one set of strategies, as
    # tint shares naga's. What differs is the driver: wabt's own tools,
    # WasmEdge's interpreter/AOT/WAT loader, WAMR's interpreters and JIT.
    "wabt":     _StrategySet("projects/wabt",     WATFusionStrategy,
                             WATDeclarationFusionStrategy, WATStateFusionStrategy),
    "wasmedge": _StrategySet("projects/wasmedge", WATFusionStrategy,
                             WATDeclarationFusionStrategy, WATStateFusionStrategy),
    "wamr":     _StrategySet("projects/wamr",     WATFusionStrategy,
                             WATDeclarationFusionStrategy, WATStateFusionStrategy),
}


def get_strategies(project_name=None, dataflow_fusion=False,
                    struct_fusion=False, declaration_fusion=False, state_fusion=False,
                    pre_analysis_enabled=True,
                    clang_langs=None):
    """
    Build the pool of fusion strategies for `project_name`. Each of
    dataflow_fusion/state_fusion/declaration_fusion independently adds its
    matching strategy (where the project has one) to the pool.
    core/orchestrator.py's process_iteration then *combines* techniques
    from that pool on the same parent pair instead of picking just one:
    each technique in the pool independently has an 80% chance of being
    applied (falling back to one uniformly-random technique if every draw
    comes up empty, so a pair is never left untouched). Pass any
    subset of the flags to restrict the pool (e.g. --dataflow-fusion
    alone always yields a chain of length 1, same as before); pass none
    to get the default, which is now every technique the project
    supports (so combined fusion is on by default) rather than dataflow
    fusion alone.

    pre_analysis_enabled (--pre-analysis) gates the richer per-seed
    metadata every strategy would otherwise prefer to consume. When False:
      - dataflow fusion falls back to a very lightweight, on-the-fly rule
        for every project: scan each side's variables directly from its
        source text (no parse-time dataflow graph, no dependency-graph
        grouping) and connect one uniformly random pair. (cpython, swift,
        rust, mlir, haskell already work this way regardless of this flag
        — they never depended on cached metadata to begin with; only php/
        clang/flang/lfortran's default dataflow mode normally consumes a
        parse-time dataflow graph, and this flag makes them bypass it.)
      - state fusion falls back to picking any uniformly random line as
        the splice point, instead of core/state_analysis.py's live-
        variable-count analysis (or Haskell's category scan).
      - declaration fusion is disabled outright (not considered feasible
        without --pre-analysis) — a warning is logged if it would
        otherwise have been requested (explicitly or via the "no flags"
        default).
    """
    # Default: if no technique is explicitly requested, enable every
    # technique the project has — process_iteration's chaining is what
    # actually varies how many of them apply to a given child.
    if not dataflow_fusion and not declaration_fusion and not state_fusion and not struct_fusion:
        dataflow_fusion = True
        declaration_fusion = True
        state_fusion = True

    lightweight = not pre_analysis_enabled
    if lightweight and (declaration_fusion or struct_fusion):
        logger.warning(
            "--pre-analysis is not enabled: declaration fusion isn't "
            "feasible without its richer per-seed metadata, so "
            "--declaration-fusion/--struct-fusion is being disabled for "
            "this run. Dataflow fusion falls back to a lightweight, "
            "on-the-fly random-variable-connect rule, and state fusion "
            "falls back to picking any random line, for every project."
        )
        declaration_fusion = False
        struct_fusion = False

    strategies = []

    entry = STRATEGY_REGISTRY.get(project_name)
    if entry is not None:
        if not os.path.exists(entry.project_root):
            return strategies
        want_declaration = declaration_fusion or (struct_fusion and entry.struct_alias)
        wanted = [(dataflow_fusion, entry.dataflow),
                  (want_declaration, entry.declaration),
                  (state_fusion, entry.state)]
        for requested, cls in wanted:
            if requested and cls is not None:
                strategies.append(_instantiate(cls, entry.project_root, lightweight))
        return strategies

    # Fallback / Legacy behavior — only for the "no project specified" case;
    # an unrecognized (or removed) project_name falls through to here too if
    # we don't guard it, and would otherwise silently get an arbitrary mix
    # of other languages' strategies instead of the empty pool the caller
    # should see (main.py fails fast on an empty pool).
    if project_name is None:
        if os.path.exists("projects/php"):
            strategies.append(PHPFusionStrategy(project_root="projects/php"))
        if os.path.exists("projects/cpython"):
            strategies.append(CPythonFusionStrategy(project_root="projects/cpython"))
        if os.path.exists("projects/mlir"):
            strategies.append(MLIRFusionStrategy(project_root="projects/mlir"))
        if os.path.exists("projects/rust"):
            strategies.append(RustFusionStrategy(project_root="projects/rust"))
    return strategies
