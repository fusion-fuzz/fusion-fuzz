"""The language-independent half of program fusion: the `Seed` type, the
`FusionStrategy` base class with the generic dataflow, state and
declaration algorithms every language plugs its hooks into, and the
text helpers those algorithms share."""

import abc
import random
import re
import uuid
from dataclasses import dataclass, field
from typing import List, Dict

from core.fusion.mutation import BaseMutator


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
        "java": "//", "csharp": "//", "kotlin": "//",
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
        from core.fusion.state_analysis import (pick_state_point, graft_continuation, StatePoint,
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

# ── fuse / fuse_bidirectional: one template for every technique ──
#
# Each technique is a directed operation: fuse `donor` into `host`, with
# `direction` ("ab" or "ba") recorded in the child's mode. `fuse` makes one
# child; `fuse_bidirectional` makes one per direction, skips a direction the
# strategy reports as not viable, and drops a direction that produced
# nothing. A strategy chooses its technique by listing StateFusion,
# DeclarationFusion or DataflowFusion before its language base class; the
# mixin names the builder the language implements (or, for state fusion,
# inherits from FusionStrategy).

class DirectedFusion:
    """fuse / fuse_bidirectional in terms of one directed builder."""

    def _fuse_directed(self, host: Seed, donor: Seed, direction: str) -> Seed:
        raise NotImplementedError

    def _direction_viable(self, host: Seed, donor: Seed) -> bool:
        """Whether fusing `donor` into `host` can change anything. Default:
        always. Declaration strategies override it to require that the
        donor offers a declaration (from cached pre-analysis)."""
        return True

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        if not self._direction_viable(parent_a, parent_b) and self._direction_viable(parent_b, parent_a):
            return self._fuse_directed(parent_b, parent_a, "ba")
        return self._fuse_directed(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        out = []
        if self._direction_viable(parent_a, parent_b):
            out.append(self._fuse_directed(parent_a, parent_b, "ab"))
        if self._direction_viable(parent_b, parent_a):
            out.append(self._fuse_directed(parent_b, parent_a, "ba"))
        if not out:
            return [self._fuse_directed(parent_a, parent_b, "ab")]
        return [c for c in out if c]


class StateFusion(DirectedFusion):
    """State fusion. The builder is FusionStrategy._build_state_fused, the
    shared skeleton driven by the _state_* hooks, unless the language
    replaces it (MLIR, Fortran, Lean and the structured-IR languages)."""

    def _fuse_directed(self, host: Seed, donor: Seed, direction: str) -> Seed:
        return self._build_state_fused(host, donor, direction)


class DeclarationFusion(DirectedFusion):
    """Declaration fusion: the language implements _build_declaration_fused,
    which makes a host declaration depend on a donor one."""

    def _fuse_directed(self, host: Seed, donor: Seed, direction: str) -> Seed:
        return self._build_declaration_fused(host, donor, direction)


class DataflowFusion(DirectedFusion):
    """Dataflow fusion for languages whose dataflow builder is directed
    (the structured-IR languages): the language implements
    _build_dataflow_fused. The other languages keep their own fuse."""

    def _fuse_directed(self, host: Seed, donor: Seed, direction: str) -> Seed:
        return self._build_dataflow_fused(host, donor, direction)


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
        from core.dryrun import PRE_ANALYSIS_VERSION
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
