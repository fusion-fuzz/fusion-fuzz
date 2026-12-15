"""
core/fusion/state_analysis.py — State-Point Profiling & Safe Splice

Implements the "state" half of state fusion: a *state* is the point in a
seed's execution immediately following a given statement. Rather than
fusing only at a seed's final state (what dataflow fusion effectively
does — it links one whole program to another via a single bridge
variable), state fusion selects an *intermediate* program point from each
seed and grafts one seed's continuation into the other's state there —
richer search space, deeper interactions.

Two things make a point usable:

1. It should be a *complex* state — the more live variables (declared,
   and still in scope) a point has, the richer the surface of names a
   donor continuation can collide with, and the more likely the graft
   interacts meaningfully. Unified rule across all supported languages
   except Haskell: every safe point is eligible, and points are sampled
   *proportionally to their live-variable count* (find_state_points
   collects them, pick_state_point / weighted_order draw from them), so
   a below-maximum point is still reachable, just less often. Counts are
   computed per-language via a small (declare/decrement/reset-or-brace-
   scope) regex config below — a static best-effort approximation, not a
   real dataflow/liveness analysis. When no line has any live variables
   at all there is no count to be proportional to, so the weights fall
   back to distance-to-centre (_center_weights: 5 points -> 1, 2, 3, 2,
   1), preferring the middle of the program — a splice near the top has
   almost no preceding state to interact with, one at the very bottom
   leaves nothing to continue into. Haskell instead just
   picks a uniformly random line (HaskellStateFusionStrategy in
   core/fusion/langs/haskell.py) unconditionally — its layout-based scoping doesn't fit
   this model, and simplicity won out over trying to make it fit.
2. It must be *safe* to splice at — inserting statements there can't
   break the enclosing syntactic/structural integrity (an unterminated
   string, a line mid-expression, wrong indentation for Python). This
   module checks structural safety; it does not (and does not try to)
   guarantee the grafted program is semantically valid — a donor
   continuation referencing the donor's own earlier variables is exactly
   the kind of "reach into an unfamiliar state" case state fusion is
   for, and it is expected to sometimes fail. core/orchestrator.py's
   FuseValidRate tracks how often that happens per language.
"""

import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional

# seed metadata "type"/language strings that map onto LIVE_VAR_CONFIGS keys.
LANGUAGE_ALIASES: Dict[str, str] = {
    "python": "cpython", "py": "cpython", "cpython": "cpython",
    "rust": "rust", "rs": "rust",
    "php": "php", "phpt": "php",
    "go": "go",
    "c": "clang", "cpp": "clang", "cxx": "clang", "clang": "clang",
    "objc": "clang", "objcpp": "clang", "m": "clang", "mm": "clang",
    "cuda": "clang", "cu": "clang",
    "swift": "swift",
    "haskell": "haskell", "hs": "haskell", "ghc": "haskell",
    "flang": "flang", "fortran": "flang", "f90": "flang",
    "mlir": "mlir",
    "triton": "mlir",
    "xla": "xla", "hlo": "xla",
    "mojo": "mojo", "tvm": "cpython", "tvmscript": "cpython",
    "naga": "naga", "wgsl": "naga",
    "tint": "naga",
    "ruby": "ruby", "rb": "ruby",
    "r": "r", "rscript": "r",
    "julia": "julia", "jl": "julia",
    "lean": "lean", "lean4": "lean",
    "javascript": "javascript", "js": "javascript",
    # TypeScript is JavaScript plus type annotations: the comment and
    # string tokens are identical, and a type annotation never changes
    # brace/paren nesting, so the JavaScript lexicon, live-variable
    # config and segment rules apply unchanged.
    "typescript": "javascript", "ts": "javascript", "tsx": "javascript",
    "mjs": "javascript", "v8": "javascript",
    "spidermonkey": "javascript", "sm": "javascript",
    "java": "java", "openjdk": "java",
    "csharp": "csharp", "cs": "csharp", "dotnet": "csharp",
    "kotlin": "kotlin", "kt": "kotlin",
}


# ---------------------------------------------------------------------------
# Per-language live-variable-count config
# ---------------------------------------------------------------------------
#
# Two scoping modes, chosen per language by how it actually scopes names:
#
# "flat"  — the language doesn't scope variables to ordinary control-flow
#           blocks (if/for/while/DO), only to function/subroutine
#           boundaries (cpython, php) or not at all within one program
#           unit (flang) — so a single running set, reset at each new
#           top-level unit, is already an accurate model, not a
#           simplification.
# "brace" — the language closes a variable's scope at `}` (rust, clang,
#           swift) or, for mlir, an SSA value's scope ends at its
#           enclosing region's `}` — modeled as a stack of scope frames,
#           pushed on `{` and popped (subtracting its names) on `}`.
#
# `declare`/`decrement` regexes each have exactly one capturing group: the
# variable name introduced/removed. `reset` (flat mode only) marks a line
# that starts a new top-level unit, clearing the live set. `multi_name`
# splits the declare group on commas (Fortran's `TYPE :: a, b, c`).
# `case_insensitive` folds names to uppercase before set membership
# (Fortran identifiers are case-insensitive).

@dataclass
class LiveVarConfig:
    mode: str
    declare: List[str]
    decrement: List[str] = field(default_factory=list)
    reset: List[str] = field(default_factory=list)
    multi_name: bool = False
    case_insensitive: bool = False


LIVE_VAR_CONFIGS: Dict[str, LiveVarConfig] = {
    "cpython": LiveVarConfig(
        mode="flat",
        declare=[r'^\s*([A-Za-z_]\w*)\s*=(?!=)',
                 r'\bfor\s+([A-Za-z_]\w*)\s+in\b',
                 r'\bwith\b.*\bas\s+([A-Za-z_]\w*)\s*:'],
        decrement=[r'\bdel\s+([A-Za-z_]\w*)'],
        reset=[r'^(?:def|class)\s+\w+'],
    ),
    # Ruby scopes locals to def/class/module bodies (and shares them into
    # blocks), never to if/while/case — flat, reset at each new unit.
    # Block parameters and `rescue => e` bind names too. No decrement:
    # nothing in Ruby ends a local's scope early.
    # Julia scopes a `for`/`while`/`let`/`function` body, so an
    # assignment inside one is local — but the live-variable count is a
    # measure of how much state is in flight at a point, and the flat
    # model (reset at each new top-level unit) tracks that well enough
    # without a scope stack. `const`/`global` are counted like any other
    # assignment.
    "julia": LiveVarConfig(
        mode="flat",
        declare=[r'^\s*(?:const\s+|global\s+|local\s+)?([A-Za-z_][\w!]*)\s*(?:::[^=\n]+)?=(?![=>])',
                 r'\bfor\s+([A-Za-z_][\w!]*)\s*(?:=|in\b)',
                 r'^\s*(?:mutable\s+)?struct\s+([A-Za-z_]\w*)',
                 r'^\s*function\s+([A-Za-z_][\w!]*)'],
        reset=[r'^\s*(?:function|module|macro)\s+\w'],
    ),
    # R has no block scope: an assignment inside an `if`/`for`/`while`
    # body at top level creates a global, and only a `function(...)`
    # body is a new scope. Flat, reset at each function definition.
    # Lean: a file is a flat sequence of commands and every declaration
    # stays in the environment for the rest of it, so the state at a
    # command boundary is everything declared so far — cumulative, never
    # reset. Locals (`let`, `have`, `intro`) are counted too, which
    # weights a point after a long proof or `do` block a little higher.
    "lean": LiveVarConfig(
        mode="flat",
        declare=[r'^(?:@\[[^\]]*\]\s*)?(?:(?:private|protected|public|noncomputable|partial|'
                 r'unsafe|nonrec)\s+)*(?:def|theorem|abbrev|instance|structure|class|inductive|'
                 r'axiom|opaque)\s+([^\s(:{\[⦃]+)',
                 r'^variable\s*[({\[]\s*([A-Za-z_][\w\']*)',
                 r'\blet\s+(?:mut\s+)?([A-Za-z_][\w\']*)',
                 r'\bhave\s+([A-Za-z_][\w\']*)\s*:',
                 r'\bintro\s+([A-Za-z_][\w\']*)',
                 r'^\s*([A-Za-z_][\w\']*)\s*←'],
    ),
    "r": LiveVarConfig(
        mode="flat",
        declare=[r'^\s*([A-Za-z._][\w._]*)\s*(?:<<?-|=(?!=))',
                 r'->>?\s*([A-Za-z._][\w._]*)',
                 r'\bfor\s*\(\s*([A-Za-z._][\w._]*)\s+in\b'],
        decrement=[r'\brm\s*\(\s*([A-Za-z._][\w._]*)'],
        reset=[r'^\s*[A-Za-z._][\w._]*\s*(?:<<?-|=)\s*function\s*\('],
    ),
    "ruby": LiveVarConfig(
        mode="flat",
        declare=[r'^\s*((?:@@|@|\$)?[a-z_]\w*)\s*(?:\|\||&&|\*\*|<<|>>|[-+*/%|&^])?=(?![=~>])',
                 r'\bfor\s+([a-z_]\w*)\s+in\b',
                 r'(?:\bdo|\{)\s*\|\s*\*?([a-z_]\w*)',
                 r'\brescue\b[^\n]*=>\s*([a-z_]\w*)'],
        reset=[r'^\s*(?:def|class|module)\s+\w'],
    ),
    "php": LiveVarConfig(
        mode="flat",
        declare=[r'\$([A-Za-z_]\w*)\s*=(?!=)',
                 r'\bas\s+&?\$([A-Za-z_]\w*)\b'],
        decrement=[r'\bunset\s*\(\s*\$([A-Za-z_]\w*)'],
        reset=[r'^\s*function\s+\w+\s*\('],
    ),
    "flang": LiveVarConfig(
        mode="flat",
        declare=[r'(?i)\b(?:integer|real|double\s+precision|complex|logical|character)\b'
                 r'\s*(?:\([^)]*\)|\*\d+)?\s*(?:,[^:]*)?::\s*(.+)$'],
        reset=[r'(?i)^\s*(?:program|subroutine|function)\s+\w+'],
        multi_name=True,
        case_insensitive=True,
    ),
    # Go isn't covered by any FusionStrategy's state fusion today (no
    # GoFusionStrategy exists), so it's intentionally omitted here — add a
    # config if/when Go state fusion is implemented.
    "rust": LiveVarConfig(
        mode="brace",
        declare=[r'\blet\s+(?:mut\s+)?([A-Za-z_]\w*)'],
        # `drop(x)` genuinely ends x's lifetime in Rust (a move) — unlike
        # clang's free()/swift's deinit, this one is safe to model as a
        # real decrement rather than relying on scope-exit alone.
        decrement=[r'\bdrop\s*\(\s*([A-Za-z_]\w*)\s*\)'],
    ),
    "clang": LiveVarConfig(
        mode="brace",
        declare=[r'\b(?:_Bool|bool|char|short(?:\s+int)?|int|long(?:\s+long)?(?:\s+int)?|'
                 r'float|double|long\s+double|unsigned(?:\s+\w+)?|signed(?:\s+\w+)?|'
                 r'size_t|ssize_t|u?int(?:8|16|32|64)_t)\b'
                 r'\s*\*{0,2}\s*([A-Za-z_]\w*)\s*(?:=(?!=)|;|,|\))'],
        # free() invalidates the pointee, not the pointer variable itself —
        # it stays in scope (and in the count) until its enclosing `}`.
    ),
    "swift": LiveVarConfig(
        mode="brace",
        declare=[r'\b(?:var|let)\s+([A-Za-z_]\w*)'],
    ),
    # JavaScript scopes `let`/`const` to the enclosing `{}`, so the
    # brace-stack model applies to them exactly. `var` is the exception —
    # it is function-scoped and hoisted, so a var declared inside a block
    # is dropped at that block's `}` when it is really still live. That is
    # a known over-count rather than an oversight: modelling hoisting
    # properly needs a parse, and `var` is the minority form in the mjsunit
    # corpus. No decrement — JavaScript's `delete` removes an object
    # property, not a binding.
    "javascript": LiveVarConfig(
        mode="brace",
        declare=[
            r'\b(?:let|const|var)\s+([A-Za-z_$][\w$]*)',
            r'\bfunction\s*\*?\s*([A-Za-z_$][\w$]*)',
            r'\bclass\s+([A-Za-z_$][\w$]*)',
            r'\bfor\s*\(\s*(?:let|const|var)\s+([A-Za-z_$][\w$]*)',
            r'\bcatch\s*\(\s*([A-Za-z_$][\w$]*)\s*\)',
        ],
        multi_name=False,
    ),
    # Go scopes names to their enclosing `{}`, so the brace-stack model
    # applies. `:=` is the dominant declaration form by a wide margin;
    # `var` and the range/type-switch binders cover the rest. No decrement:
    # Go has no `del`/`free` that ends a name's scope early — an unused one
    # is a compile error instead, which is a fact about validity, not
    # liveness.
    "go": LiveVarConfig(
        mode="brace",
        declare=[
            r'\bvar\s+([A-Za-z_]\w*)',
            r'^\s*([A-Za-z_]\w*)\s*:=(?!=)',
            r'\bfor\s+([A-Za-z_]\w*)\s*(?::=|,)',
            r'\brange\s+([A-Za-z_]\w*)\b',
            r'\bswitch\s+([A-Za-z_]\w*)\s*:=\s*\w+\.\(type\)',
        ],
        multi_name=False,
    ),
    # Java scopes locals to their enclosing `{}` and forbids shadowing one
    # local with another, so the brace-stack model applies exactly. The
    # declare patterns cover typed locals (primitive, `var`, or a
    # capitalised reference type with optional generics/arrays), the
    # enhanced-for and catch binders, and instanceof patterns.
    "java": LiveVarConfig(
        mode="brace",
        declare=[
            r'(?:^\s*|[;{(,]\s*|\bfinal\s+)(?:byte|short|int|long|float|double|boolean|char|var|'
            r'[A-Z][\w$]*(?:\s*<[^;(){}=]*>)?)(?:\s*\[\s*\])*\s+([a-z_$][\w$]*)\s*(?:=(?!=)|;|:|,)',
            r'\bcatch\s*\(\s*(?:final\s+)?[\w$.|\s]+?\s([a-z_$][\w$]*)\s*\)',
            r'\binstanceof\s+[A-Z][\w$.<>]*\s+([a-z_$][\w$]*)\b',
        ],
        multi_name=False,
    ),
    # C# scopes locals to `{}` and, like Java, forbids shadowing one local
    # with another (CS0136): the brace-stack model applies exactly.
    "csharp": LiveVarConfig(
        mode="brace",
        declare=[
            r'(?:^\s*|[;{(,]\s*)(?:bool|byte|sbyte|short|ushort|int|uint|long|ulong|nint|nuint|'
            r'float|double|decimal|char|string|object|var|[A-Z]\w*(?:\s*<[^;(){}=]*>)?)'
            r'(?:\s*\?)?(?:\s*\[\s*,*\s*\]|\s*\*)*\s+([a-z_@]\w*)\s*(?:=(?![=>])|;|,|\bin\b)',
            r'\bcatch\s*\(\s*[\w.]+\s+([a-z_]\w*)\s*\)',
            r'\bout\s+(?:var|[\w.<>\[\]]+)\s+([a-z_]\w*)',
        ],
        multi_name=False,
    ),
    # Kotlin scopes locals to `{}` (lambdas included) and, unlike Java,
    # allows shadowing — a redeclaration is an error only within one scope.
    # The declare patterns cover `val`/`var`, the for-loop binder, catch
    # parameters and single lambda parameters (`{ x -> ...}`).
    "kotlin": LiveVarConfig(
        mode="brace",
        declare=[
            r'\b(?:val|var)\s+([a-z_]\w*)\b(?!\s*\.)',
            r'\bfor\s*\(\s*([a-z_]\w*)\s+in\b',
            r'\bcatch\s*\(\s*([a-z_]\w*)\s*:',
            r'\{\s*([a-z_]\w*)\s*(?::\s*[\w.<>?]+\s*)?->',
        ],
        multi_name=False,
    ),
    # MLIR is SSA: a %value's scope is exactly its enclosing region, so the
    # brace-stack model is exact here, not a heuristic — no decrement
    # needed since SSA values are never undefined once in scope.
    "mlir": LiveVarConfig(
        mode="brace",
        declare=[r'(%[A-Za-z0-9_$.]+)\s*='],
    ),
    "naga": LiveVarConfig(
        mode="brace",
        declare=[
            r'\b(?:var(?:\s*<[^>]+>)?|let|const|override)\s+([A-Za-z_]\w*)',
            r'\bfn\s+\w+\s*\([^)]*\b([A-Za-z_]\w*)\s*:',
        ],
    ),
    # HLO is SSA like MLIR: `[ROOT] name = shape op(...)` defines a value
    # scoped to its computation's braces; names may or may not carry `%`.
    # Mojo: Python-shaped; `var x = ...`, plain assignment, `for x in`.
    "mojo": LiveVarConfig(
        mode="flat",
        declare=[r'^\s*(?:var\s+)?([A-Za-z_]\w*)\s*(?::[^=]+)?=(?!=)',
                 r'\bfor\s+([A-Za-z_]\w*)\s+in\b'],
        decrement=[],
        reset=[r'^(?:def|struct|trait)\s+\w+'],
    ),
    "xla": LiveVarConfig(
        mode="brace",
        declare=[r'^\s*(?:ROOT\s+)?%?([A-Za-z0-9_.\-]+)\s*='],
    ),
}

# ---------------------------------------------------------------------------
# Lexical masking (string/comment aware), shared across languages
# ---------------------------------------------------------------------------

_LEXICON = {
    "rust":    {"line": ["//"], "block": [("/*", "*/")], "quotes": ['"']},
    "php":     {"line": ["//", "#"], "block": [("/*", "*/")], "quotes": ['"', "'"]},
    "cpython": {"line": ["#"], "block": [], "quotes": ['"""', "'''", '"', "'"]},
    "go":      {"line": ["//"], "block": [("/*", "*/")], "quotes": ['"', "`"]},
    # Template literals make the backtick a string delimiter in JS, and
    # regex literals are deliberately not modelled: telling `/` division
    # from a regex needs parse context, and treating it as a quote would
    # swallow arbitrary code.
    "javascript": {"line": ["//"], "block": [("/*", "*/")],
                   "quotes": ['"', "'", "`"]},
    "clang":   {"line": ["//"], "block": [("/*", "*/")], "quotes": ['"', "'"]},
    # Text blocks (`"""`) first, so the longest-first alternation does not
    # read one as an empty string followed by a quote.
    "java":    {"line": ["//"], "block": [("/*", "*/")], "quotes": ['"""', '"', "'"]},
    # C#: raw strings (`"""`) first; verbatim strings (`@"..."`, `""`
    # escapes) are approximated by the backslash-aware scan.
    "csharp":  {"line": ["//"], "block": [("/*", "*/")], "quotes": ['"""', '"', "'"]},
    # Kotlin: raw strings (`"""`) first. String templates (`"${...}"`)
    # stay inside the quote, which keeps their braces out of the depth.
    "kotlin":  {"line": ["//"], "block": [("/*", "*/")], "quotes": ['"""', '"', "'"]},
    # `=begin`/`=end` comment blocks; heredocs and %q literals are not
    # modelled here (the ruby segment-boundary scan tracks heredocs itself).
    "ruby":    {"line": ["#"], "block": [("\n=begin", "\n=end")], "quotes": ['"', "'", "`"]},
    # R: no block comments; backticks quote a non-syntactic name.
    "r":       {"line": ["#"], "block": [], "quotes": ['"', "'", "`"]},
    # Julia: `#= ... =#` nests (not modelled; the outermost pair wins),
    # `"""` is a docstring, a backtick is a command literal.
    "julia":   {"line": ["#"], "block": [("#=", "=#")],
                "quotes": ['"""', '"', "'", "`"]},
    "swift":   {"line": ["//"], "block": [("/*", "*/")], "quotes": ['"']},
    "haskell": {"line": ["--"], "block": [("{-", "-}")], "quotes": ['"']},
    # Lean's block comments nest; the outermost pair wins here (the
    # segment rule itself uses core/syntax/lean.py's nesting-aware scan).
    "lean":    {"line": ["--"], "block": [("/-", "-/")], "quotes": ['"']},
    # Fortran uses doubled-quote escaping ('' / "") rather than backslash
    # escaping; the generic backslash-aware scanner below is a reasonable
    # approximation (worst case: it closes a string one quote earlier than
    # a doubled escape would), not exact — fine for a heuristic safety gate.
    "flang":   {"line": ["!"], "block": [], "quotes": ['"', "'"]},
    "mlir":    {"line": ["//"], "block": [], "quotes": ['"']},
    "naga":    {"line": ["//"], "block": [("/*", "*/")], "quotes": ['"']},
    "xla":     {"line": ["//"], "block": [("/*", "*/")], "quotes": ['"']},
    "mojo":    {"line": ["#"], "block": [], "quotes": ['"""', '"', "'"]},
}


_LEX_SCANNERS: Dict[str, tuple] = {}


def _lex_scanner(language: str):
    """(lexicon, compiled alternation of every token start) per language,
    built once. Alternation order is the order the per-character loop
    tested candidates at a position: block-comment starts, then
    line-comment starts, then quotes longest-first."""
    key = LANGUAGE_ALIASES.get(language, language)
    hit = _LEX_SCANNERS.get(key)
    if hit is None:
        lex = _LEXICON.get(key, _LEXICON["clang"])
        quotes = sorted(lex["quotes"], key=len, reverse=True)
        starts = [b for b, _ in lex["block"]] + list(lex["line"]) + quotes
        rx = re.compile("|".join(re.escape(t) for t in starts)) if starts else None
        hit = _LEX_SCANNERS[key] = (lex, rx)
    return hit


def _masked_text(content: str, language: str) -> str:
    """`content` with every character inside a string or comment replaced
    by a space — exactly `c if mask[i] else " "` for the mask
    _lexical_mask would return, built from the scanner's spans with slices
    rather than one character at a time. Five call sites used to rebuild
    this per line with a generator, which added a whole-file Python pass
    to every segment-boundary computation."""
    lex, rx = _lex_scanner(language)
    n = len(content)
    if rx is None:
        return content
    block_end = dict(lex["block"])
    line_starts = lex["line"]
    parts = []
    keep_from = 0
    pos = 0
    while True:
        m = rx.search(content, pos)
        if m is None:
            break
        i = m.start()
        tok = m.group(0)
        end_tok = block_end.get(tok)
        if end_tok is not None:
            j = content.find(end_tok, i + len(tok))
            j = n if j == -1 else j + len(end_tok)
        elif tok in line_starts:
            j = content.find("\n", i)
            j = n if j == -1 else j
        else:
            j = i + len(tok)
            while j < n:
                if content[j] == "\\":
                    j += 2
                    continue
                if content.startswith(tok, j):
                    j += len(tok)
                    break
                j += 1
            else:
                j = n
            j = min(j, n)
        if j > i:
            parts.append(content[keep_from:i])
            parts.append(" " * (j - i))
            keep_from = j
        pos = j if j > i else i + 1
    parts.append(content[keep_from:])
    return "".join(parts)


def _lexical_mask(content: str, language: str) -> List[bool]:
    """bool per character: True where content[i] is real code (outside
    strings/comments). Same purpose as the ad hoc `is_real` masks already
    used by individual fusion strategies (e.g. RustLexMixin), generalized
    across languages via a small per-language token table instead of a
    bespoke scanner per strategy.

    The scanner jumps from one candidate token start to the next with one
    compiled regex and blanks each span with a slice assignment. The
    previous version advanced one character at a time in Python, testing
    every token with startswith at every position: 15 million startswith
    calls per 300 clang fusions, the single largest item in the
    fusion-side profile, and it runs under the GIL in every worker
    thread. Output is identical (2,700 real seeds across 17 corpora)."""
    lex, rx = _lex_scanner(language)
    n = len(content)
    mask = [True] * n
    if rx is None:
        return mask
    block_end = dict(lex["block"])
    line_starts = lex["line"]
    pos = 0
    while True:
        m = rx.search(content, pos)
        if m is None:
            break
        i = m.start()
        tok = m.group(0)
        end_tok = block_end.get(tok)
        if end_tok is not None:
            j = content.find(end_tok, i + len(tok))
            j = n if j == -1 else j + len(end_tok)
        elif tok in line_starts:
            j = content.find("\n", i)
            j = n if j == -1 else j
        else:                                   # a quote
            j = i + len(tok)
            while j < n:
                if content[j] == "\\":
                    j += 2
                    continue
                if content.startswith(tok, j):
                    j += len(tok)
                    break
                j += 1
            else:
                j = n
            j = min(j, n)
        if j > i:
            mask[i:j] = [False] * (j - i)
        pos = j if j > i else i + 1
    return mask


_BRACKET_RE = re.compile(r"[()\[\]{}]")
_BRACE_RE = re.compile(r"[{}]")


def _paren_depth_prefix(content: str, mask: List[bool]) -> List[int]:
    """Running paren/bracket/brace depth after each prefix of `content` —
    prefix[i] is the depth after content[:i]. Built once in O(n).
    Both callers (find_state_points's _is_safe, and
    truncate_to_balanced) probe the depth at O(n) increasing offsets while
    walking a file line by line. The previous approach called a
    _paren_depth_at(content, mask, upto) helper that rescanned from
    position 0 on every probe, making a single find_state_points /
    truncate_to_balanced call O(n^2) in content length — cheap on typical
    seeds but a multi-minute stall (and, since this runs inside a
    ThreadPoolExecutor worker holding the GIL, a full stall of every
    worker thread) on the corpus's larger outliers. Precomputing the
    prefix once turns every probe into an O(1) lookup.

    The depth only changes at a bracket, so the prefix is filled in runs
    between the brackets a regex finds, rather than one character at a
    time in Python (identical output on 1,200 real seeds)."""
    n = len(content)
    prefix = [0] * (n + 1)
    depth = 0
    last = 0
    for m in _BRACKET_RE.finditer(content):
        i = m.start()
        if not mask[i]:
            continue
        if i > last:
            prefix[last + 1:i + 1] = [depth] * (i - last)
        depth += 1 if content[i] in "([{" else -1
        prefix[i + 1] = depth
        last = i + 1
    if n > last:
        prefix[last + 1:n + 1] = [depth] * (n - last)
    return prefix


_LIVE_CATEGORY_RE = re.compile(r"^live(\d+)$")


@dataclass
class StatePoint:
    line_idx: int            # 0-based line index whose END is the state
    category: str
    matched_text: str
    indent: str = ""
    live_count: int = 0      # sampling weight: live variables at this point

    def to_dict(self) -> dict:
        return {"line_idx": self.line_idx, "category": self.category,
                "matched_text": self.matched_text, "indent": self.indent,
                "live_count": self.live_count}

    @staticmethod
    def from_dict(d: dict) -> "StatePoint":
        live = d.get("live_count")
        if live is None:
            # Metadata cached before live_count existed. The count was
            # encoded in the category ("live7"), so recover it from there
            # and fall back to 0 (which pick_state_point treats as
            # unweighted) only when even that is absent.
            m = _LIVE_CATEGORY_RE.match(str(d.get("category", "")))
            live = int(m.group(1)) if m else 0
        return StatePoint(d["line_idx"], d["category"], d.get("matched_text", ""),
                          d.get("indent", ""), int(live))


# Haskell is deliberately NOT in LIVE_VAR_CONFIGS and has no dedicated
# find_state_points path: its real "many variables" equivalent
# (function-argument/case-alternative/do-bind pattern names, not let/
# where) is abundant enough to count, but its layout-based scoping
# (where/let-in/do blocks scoped by indentation, not braces) makes
# tracking where those go out of scope unreliable enough that it isn't
# worth it — HaskellStateFusionStrategy just always picks a random line
# instead (pick_state_point(..., lightweight=True), unconditionally,
# independent of --pre-analysis).


def _add_name(live: set, name: str, cfg: LiveVarConfig) -> None:
    name = name.strip()
    if not name:
        return
    live.add(name.upper() if cfg.case_insensitive else name)


def _match_pos_ok(mask: List[bool], abs_pos: int) -> bool:
    """A declare/decrement match only counts if its name starts in real
    code (not inside a string/comment)."""
    return abs_pos >= len(mask) or mask[abs_pos]


def _count_live_flat(lines: List[str], line_starts: List[int], mask: List[bool],
                      cfg: LiveVarConfig) -> List[int]:
    """Per-line live-variable count for languages that only scope names to
    a top-level unit (function/subroutine), not to inner control-flow
    blocks — see LiveVarConfig's mode docs."""
    declare_res = [re.compile(p) for p in cfg.declare]
    decrement_res = [re.compile(p) for p in cfg.decrement]
    reset_res = [re.compile(p) for p in cfg.reset]

    live: set = set()
    counts = []
    for idx, line in enumerate(lines):
        start = line_starts[idx]
        if any(r.match(line) for r in reset_res):
            live = set()

        for r in decrement_res:
            for m in r.finditer(line):
                if _match_pos_ok(mask, start + m.start(1)):
                    live.discard(m.group(1).upper() if cfg.case_insensitive else m.group(1))

        for r in declare_res:
            for m in r.finditer(line):
                if not _match_pos_ok(mask, start + m.start(1)):
                    continue
                if cfg.multi_name:
                    for name in m.group(1).split(','):
                        _add_name(live, re.split(r'[\s(]', name.strip(), 1)[0], cfg)
                else:
                    _add_name(live, m.group(1), cfg)

        counts.append(len(live))
    return counts


def _count_live_brace(lines: List[str], line_starts: List[int], mask: List[bool],
                       cfg: LiveVarConfig) -> List[int]:
    """Per-line live-variable count for languages that close a name's
    scope at its enclosing `}` — a stack of scope frames, live count is
    the size of their union."""
    declare_res = [re.compile(p) for p in cfg.declare]
    decrement_res = [re.compile(p) for p in cfg.decrement]

    stack: List[set] = [set()]
    counts = []
    mask_len = len(mask)
    for idx, line in enumerate(lines):
        start = line_starts[idx]

        for r in decrement_res:
            for m in r.finditer(line):
                if _match_pos_ok(mask, start + m.start(1)):
                    name = m.group(1)
                    for frame in stack:
                        frame.discard(name)

        for r in declare_res:
            for m in r.finditer(line):
                if _match_pos_ok(mask, start + m.start(1)):
                    stack[-1].add(m.group(1))

        counts.append(sum(len(f) for f in stack))

        # Only the braces matter, so only the braces are visited.
        for m in _BRACE_RE.finditer(line):
            abs_k = start + m.start()
            if abs_k < mask_len and mask[abs_k]:
                if m.group(0) == '{':
                    stack.append(set())
                elif len(stack) > 1:
                    stack.pop()

    return counts


def _center_weights(n: int) -> List[int]:
    """Triangular weights over n positions, peaking in the middle:
    n=5 -> [1, 2, 3, 2, 1]; n=4 -> [1, 2, 2, 1].

    Used when live-variable counts give nothing to weight by. The middle
    of a program is the better place to splice on structural grounds
    alone: a point near the top has almost no preceding state for the
    donor continuation to interact with, and one at the very bottom
    leaves the host almost nothing to continue into. Weighting by
    distance-to-centre keeps the extremes reachable while preferring the
    middle, instead of treating every line as equally good.
    """
    return [min(i + 1, n - i) for i in range(n)]


def _sampling_weights(points: List[StatePoint]) -> List[int]:
    """Weight per point: its live-variable count, or — when no point has
    any live variable at all — its distance-to-centre weight."""
    weights = [max(0, p.live_count) for p in points]
    return weights if any(weights) else _center_weights(len(points))


def weighted_order(points: List[StatePoint],
                   rng: Optional[random.Random] = None) -> List[StatePoint]:
    """`points` permuted so that each point's chance of coming first is
    proportional to its live-variable count.

    Uses the Efraimidis-Spirakis key u**(1/w): sorting by that key
    descending is exactly weighted sampling without replacement, so the
    whole permutation — not just its head — is weighted. Callers that
    scan for the first *usable* point (MLIR's donor-point search) get the
    same proportional preference as callers that just take the first.

    Points with no live variables keep a chance of being reached (they
    sort last) but are never preferred; when *every* count is zero there
    is nothing to be proportional to and _center_weights takes over, so
    the order prefers points near the middle of the program.
    """
    rng = rng or random
    if not points:
        return []
    weights = _sampling_weights(points)
    keyed = []
    for point, weight in zip(points, weights):
        # rng.random() is in [0,1); the u==0 corner would make every
        # positive weight tie at 0.0, so nudge it into (0,1].
        key = (rng.random() or 1e-12) ** (1.0 / weight) if weight > 0 else -1.0
        keyed.append((key, point))
    keyed.sort(key=lambda kp: kp[0], reverse=True)
    return [point for _, point in keyed]


def find_state_points(content: str, language: str, project_root: Optional[str] = None,
                      max_points: int = 100,
                      rng: Optional[random.Random] = None) -> List[StatePoint]:
    """Scan `content` for every safe-to-splice state point, each tagged
    with its live-variable count so callers can sample *proportionally*
    to that count (see pick_state_point / weighted_order).

    Every line is a candidate — there is no up-front "is this line safe"
    filter; where the text can actually be cut is decided separately by
    segment_boundaries. Every line is returned — points below the file's maximum live-variable
    count are eligible too, just less likely to be drawn, and when the
    file has no live variables at all every safe line comes back with
    weight 0 so the caller's distance-to-centre fallback picks among
    them. `project_root`
    is accepted for call-site compatibility but unused — there's no more
    per-project pattern override to load.

    At most `max_points` come back. The cap exists to bound the cached
    metadata: without one, a 9000-line seed caches 9000 points and the
    clang corpus.db grows to ~488 MB. 100 is comfortably above the
    corpus's median (26 points/seed), so only the long tail is trimmed.

    When there are more, the list is cut down by a *uniform* random
    subsample rather than by keeping the highest counts or the first N.
    Uniform is the right choice precisely because the caller weights
    afterwards: it preserves the relative weights among the survivors,
    whereas subsampling by weight would apply the weighting twice and
    positional truncation would bias the cache toward the top of the file.

    When there's at least one safe line but none of them declare any live
    variable (best == 0 — e.g. a trivial file, or one whose declare/
    decrement patterns just never matched), falls back to a single
    uniformly-random safe line instead of coming back empty, so state
    fusion still gets a splice point rather than degenerating to whatever
    fixed fallback the caller applies for []. Only returns [] when there
    is no safe line at all (empty content, or every line is unsafe).

    Returns [] outright for languages with no LIVE_VAR_CONFIGS entry
    (currently just Haskell — see the note above this function's
    neighboring comment block — which always uses
    pick_state_point(..., lightweight=True) instead of calling this at
    all).
    """
    rng = rng or random
    lang = LANGUAGE_ALIASES.get(language, language)
    cfg = LIVE_VAR_CONFIGS.get(lang)
    if cfg is None:
        return []

    mask = _lexical_mask(content, language)
    lines = content.splitlines()
    line_starts = []
    off = 0
    for ln in lines:
        line_starts.append(off)
        off += len(ln) + 1

    counts = (_count_live_flat if cfg.mode == "flat" else _count_live_brace)(
        lines, line_starts, mask, cfg)

    # Every line is a candidate anchor. There used to be an "is this line
    # safe to anchor at" filter here (real code rather than string/comment
    # interior, and non-negative running delimiter depth); it was dropped
    # deliberately. Structural integrity of the *result* is enforced where
    # the text is actually divided — segment_boundaries, which requires
    # depth exactly zero — and an anchor landing somewhere odd produces an
    # ill-formed child, which is a legitimate thing to feed a compiler
    # rather than something to filter out up front.
    safe_idxs = list(range(len(lines)))
    if not safe_idxs:
        return []

    best = max(counts[idx] for idx in safe_idxs)

    points: List[StatePoint] = []
    for idx in safe_idxs:
        indent_m = re.match(r"[ \t]*", lines[idx])
        # best <= 0: nothing in this file declares a live variable, so
        # every safe line is returned with weight 0 and the caller's
        # _center_weights fallback decides between them — preferring the
        # middle of the program. (Previously this branch collapsed to a
        # single pre-chosen line, which meant a cached seed spliced at
        # the very same line on every fusion for the rest of its life.)
        category = f"live{counts[idx]}" if best > 0 else "nolive"
        points.append(StatePoint(idx, category, "",
                                 indent_m.group(0), counts[idx]))
    if len(points) > max_points:
        points = sorted(rng.sample(points, max_points), key=lambda p: p.line_idx)
    return points


# Pre-rename alias. The old name described the old behaviour (return only
# the maximum-live-variable points); selection is proportional now, so the
# name is kept only so out-of-tree callers don't break.
find_most_complex_state = find_state_points


# ---------------------------------------------------------------------------
# Graft primitive
# ---------------------------------------------------------------------------

_PHP_OPEN_RE = re.compile(r'^\s*<\?php\b')
_PHP_CLOSE_RE = re.compile(r'\?>\s*$')



def _tag_line(line: str, tag_comment: str) -> str:
    """Append the fusion tag to `line`, or put it on its own line before
    it when a trailing comment would change the statement: a PHP
    heredoc/nowdoc opener (`<<<'EOD'  // tag` is a parse error), a
    backslash line continuation, or a raw-string opener."""
    if re.search(r'<<<[\'"]?\w+[\'"]?\s*$', line) or line.rstrip().endswith('\\'):
        indent = line[:len(line) - len(line.lstrip())]
        return f"{indent}{tag_comment}\n{line}"
    # A line that opens a block comment it does not close (`/* This test
    # ICEd because ...` continued on the next lines): a `/* tag */`
    # appended there closes the comment at the tag, and the rest of the
    # prose becomes code ("'between' does not name a type" — 4 of 6 gcc
    # "does not name a type" children). The tag goes on its own line
    # before it. Same for a line inside such a comment, which the tag's
    # `*/` would also terminate; there the tag cannot be placed at all.
    stripped_closed = re.sub(r'/\*.*?\*/', '', line)
    if '/*' in stripped_closed and '*/' not in stripped_closed.split('/*', 1)[1]:
        indent = line[:len(line) - len(line.lstrip())]
        return f"{indent}{tag_comment}\n{line}"
    return f"{line}  {tag_comment}"


def graft_continuation(host_content: str, donor_content: str,
                        host_point: StatePoint, donor_point: Optional[StatePoint],
                        reindent: bool = True, tag_comment: Optional[str] = None) -> str:
    """Splice `donor_content`'s continuation (from `donor_point` onward, or
    its whole body if `donor_point` is None) into `host_content` right
    after `host_point` — grafting one seed's continuation into the other's
    intermediate state, per the state-fusion design. Reindents the donor
    continuation to the host point's indentation when `reindent` is set
    (needed for indentation-sensitive hosts like Python; harmless no-op
    risk for brace languages, so left on by default).

    `tag_comment`, when given (a full comment, e.g. "// state fusion", in
    the host language's own syntax — callers own picking that syntax), is
    appended as a trailing same-line comment onto the first non-blank line
    of the grafted continuation — deliberately NOT its own standalone
    comment line, so a line-based test-case reducer can't strip the tag
    without also removing the statement it marks. Only applied when
    there's actually a continuation to graft, so an empty splice doesn't
    leave a dangling comment with nothing under it."""
    host_lines = host_content.splitlines()
    donor_lines = donor_content.splitlines()

    donor_start = donor_point.line_idx + 1 if donor_point else 0
    # Plain slicing already yields [] when donor_start >= len(donor_lines)
    # (e.g. truncation cut the continuation down to nothing) — do NOT fall
    # back to the whole donor in that case, that would silently re-include
    # everything *before* the point too (including its own container
    # header), which is exactly the kind of structural break this module
    # exists to prevent.
    continuation = donor_lines[donor_start:]

    if reindent and host_point.indent:
        reindented = []
        for ln in continuation:
            stripped = ln.lstrip()
            reindented.append(host_point.indent + stripped if stripped else ln)
        continuation = reindented

    if tag_comment and continuation:
        idx = next((i for i, ln in enumerate(continuation) if ln.strip()), 0)
        continuation[idx] = _tag_line(continuation[idx], tag_comment)

    insert_at = min(host_point.line_idx + 1, len(host_lines))
    fused_lines = host_lines[:insert_at] + continuation + host_lines[insert_at:]
    return "\n".join(fused_lines)


@dataclass
class FusionSegments:
    """The four pieces a state fusion is composed from, plus where each
    input was cut. `a_split`/`b_split` are exclusive end indices of the
    respective prefixes, i.e. prefix == lines[:split], suffix == lines[split:].
    """
    a_prefix: List[str]
    a_suffix: List[str]
    b_prefix: List[str]
    b_suffix: List[str]
    a_split: int
    b_split: int
    a_point: int
    b_point: int

    def to_metadata(self) -> dict:
        """Segment ranges for the fused Seed's metadata, so a saved
        reproducer records exactly how it was assembled."""
        return {
            "a_point": self.a_point, "b_point": self.b_point,
            "a_split": self.a_split, "b_split": self.b_split,
            "segment_lines": {
                "a_prefix": len(self.a_prefix), "b_prefix": len(self.b_prefix),
                "a_suffix": len(self.a_suffix), "b_suffix": len(self.b_suffix),
            },
        }


@lru_cache(maxsize=1024)
def _segment_boundaries_cached(content: str, language: str) -> tuple:
    return tuple(_compute_segment_boundaries(content, language))


def segment_boundaries(content: str, language: str) -> List[int]:
    """Line indices after which `content` can be cut into two independently
    well-formed statement sequences. Memoized — see
    _compute_segment_boundaries for the rule and the cost this avoids."""
    return list(_segment_boundaries_cached(content, language))


# Keywords that *continue* a compound statement rather than starting one.
# A cut immediately before any of them separates the clause from its
# header, which is a syntax error in every language here — Python's
# `elif`/`else`/`except`/`finally`/`case`, and the brace languages'
# `else`/`catch`/`finally`/`while` (the tail of a do-while).
_CONTINUATION_RE = re.compile(
    r'^(?:\}\s*)?(?:elif|else|except|finally|case|catch|while)\b'
    r'|^\}\s*(?:else|catch|finally|while)?\s*[;{]?\s*$')


_C_LINE_COMMENT_RE = re.compile(r'//.*$|/\*.*?\*/')


def _c_line_may_end_segment(line: str) -> bool:
    """True when a C-family line, comments removed, is empty, a preprocessor
    line, or ends with `;`, `{`, `}`, `:` or `)` (a bare macro invocation
    such as `B (ceil)`; a K&R declarator is kept with its `{` by the
    Allman rule). A line ending in an identifier, a `>` or a `,` is the
    middle of a declaration."""
    code = _C_LINE_COMMENT_RE.sub('', line).strip()
    if not code or code.startswith('#'):
        return True
    if '/*' in code:            # an unterminated block comment opens here
        code = code.split('/*', 1)[0].strip()
        if not code:
            return True
    return code[-1] in ';{}:)'


def _java_line_may_end_segment(line: str) -> bool:
    """True when a Java line, comments removed, is empty or ends a
    statement or block (`;`, `{` is excluded by depth, `}`)."""
    code = _C_LINE_COMMENT_RE.sub('', line).strip()
    if not code:
        return True
    if '/*' in code:
        code = code.split('/*', 1)[0].strip()
        if not code:
            return True
    return code[-1] in ';}'


# Kotlin has no statement terminator: a statement ends at a newline unless
# the line ends mid-expression, or the next line continues it (a chained
# call, an elvis, a boolean operator). A control-flow header whose body is
# on the next line (`if (c)` / `else`) and an annotation line bind to what
# follows them.
_KT_TRAILING_CONT_RE = re.compile(
    r'(?:[-+*/%=<>!&|^,(\[.:?]|->|\b(?:else|in|is|as|return|throw|val|var|fun|class|object|interface))\s*$')
_KT_HEADER_RE = re.compile(r'^\s*(?:\}\s*)?(?:(?:else\s+)?if|while|for|when)\s*\(.*\)\s*$')
_KT_CONTINUATION_RE = re.compile(
    r'^\s*(?:\.|\?\.|\?:|!!|&&|\|\||[-+*/%]|==|!=|<|>|\bas\b|\bis\b|\bin\b|->|:|\(|\[|\bwhere\b|\bby\b|=)')


def _kotlin_line_may_end_segment(line: str, nxt: Optional[str]) -> bool:
    code = _C_LINE_COMMENT_RE.sub('', line).strip()
    if '/*' in code:
        code = code.split('/*', 1)[0].strip()
    if not code:
        return True
    if code.startswith('@') and not re.match(r'@\w+(?:\([^)]*\))?\s+\S', code):
        return False                 # annotation on the next line's declaration
    if _KT_TRAILING_CONT_RE.search(code) or _KT_HEADER_RE.match(code):
        return False
    return not (nxt is not None and _KT_CONTINUATION_RE.match(nxt))


_R_TRAILING_CONT_RE = re.compile(
    r'(?:[-+*/^<>=!&|~?,([{]|%[\w.]*%|<-|<<-|->|\bin\b|\belse\b)\s*$')
_R_CONTINUATION_RE = re.compile(
    r'^\s*(?:else\b|\)|\]|\}|,|\+|\||&|%[\w.]*%|\.\.\.)')


# Ruby: blocks are `end`-delimited, so bracket depth alone says nothing
# about whether a line closes every `def`/`if`/`do` it opened. The scan
# below keeps a keyword depth per line: openers at statement start (or
# after `=`, `(`, `,`, `[`, `|`, `then`) and `do` at the end of a line,
# `end` tokens closing them. Modifier forms (`x if y`) do not match the
# opener position; `while ... do` counts once; an endless `def f = 1`
# opens nothing. Heredoc bodies are skipped by their terminator.
# Julia: `end`-delimited like Ruby, with its own opener set. A cut is
# legal only where every block is closed; the modifier forms (`x = y for
# i in z`, `a[end]`) must not count as openers or closers.
_JULIA_OPENER_RE = re.compile(
    r'(?:^|[=({,]|\bdo\b)\s*'
    r'(?:function|begin|if|for|while|let|try|quote|macro|module|'
    r'mutable\s+struct|struct)\b')
_JULIA_END_RE = re.compile(r'(?<![\w.\[])end\b(?!\s*[\]\)])')
_JULIA_TRAILING_BEGIN_RE = re.compile(r'(?<![\w.])begin\s*$')
_JULIA_ONELINE_RE = re.compile(r'^\s*(?:abstract|primitive)\s+type\b[^\n]*\bend\b')
_JULIA_TRAILING_CONT_RE = re.compile(
    r'(?:[-+*/^<>=!&|~?,([{]|\.\.|::|<:|\bwhere\b|\bdo\b)\s*$')
_JULIA_CONTINUATION_RE = re.compile(
    r'^\s*(?:else\b|elseif\b|catch\b|finally\b|end\b|\)|\]|\}|,|\.|\|>)')


def _julia_line_state(lines, mask, offsets, masked=None):
    """(depth_after_line, unsafe) per line for Julia's `end` blocks."""
    depths, unsafe = [], []
    depth = 0
    for i, line in enumerate(lines):
        off = offsets[i]
        code = (masked[off:off + len(line)] if masked is not None else
                "".join(c if (off + k < len(mask) and mask[off + k]) else " "
                        for k, c in enumerate(line)))
        if not _JULIA_ONELINE_RE.match(code):
            depth += len(_JULIA_OPENER_RE.findall(code))
            # A trailing `begin` always opens a block, whatever precedes
            # it — `@testset "name" begin` is the corpus's commonest
            # opener and the pattern above cannot see it, because what
            # comes before is a macro call and a string.
            if _JULIA_TRAILING_BEGIN_RE.search(code):
                depth += 1
            depth -= len(_JULIA_END_RE.findall(code))
        depth = max(depth, 0)
        depths.append(depth)
        unsafe.append(False)
    return depths, unsafe


_RUBY_OPENER_RE = re.compile(
    r'(?:^|[=(,\[|]|\bthen\b|\band\b|\bor\b|\bnot\b)\s*'
    r'(?:if|unless|while|until|case|begin|for|def|class|module)\b')
_RUBY_DO_RE = re.compile(r'\bdo\b\s*(?:\|[^|]*\|)?\s*$')
_RUBY_LOOP_DO_RE = re.compile(r'\b(?:while|until|for)\b')
_RUBY_END_RE = re.compile(r'(?<![\w.:@$])end\b(?!\s*:(?!:))(?![?!])')
_RUBY_ENDLESS_DEF_RE = re.compile(r'^\s*def\s+[\w.?!]+(?:\s*\([^)]*\))?\s*=(?!=)')
_RUBY_HEREDOC_RE = re.compile(r'<<[~-]?(?:([\'"`])([^\'"`\n]+)\1|([A-Za-z_]\w*))')
_RUBY_TRAILING_CONT_RE = re.compile(r'(?:[-+*/%<>=!&|^,.\\(\[{]|\b(?:and|or|not|then|do|else))\s*$')
_RUBY_CONTINUATION_RE = re.compile(
    r'^\s*(?:\.|&\.|&&|\|\||\)|\]|\}|(?:elsif|else|when|in|rescue|ensure|end|then|and|or)\b)')


def _ruby_line_state(lines, mask, offsets, masked=None):
    """(depth_after_line, unsafe) per line: keyword block depth after the
    line, and whether the line sits inside a heredoc body."""
    depths, unsafe = [], []
    depth = 0
    heredoc_end = None
    for i, line in enumerate(lines):
        off = offsets[i]
        code = (masked[off:off + len(line)] if masked is not None else
                "".join(c if (off + k < len(mask) and mask[off + k]) else " "
                        for k, c in enumerate(line)))
        if heredoc_end is not None:
            unsafe.append(True)
            depths.append(depth)
            if line.strip() == heredoc_end:
                heredoc_end = None
            continue
        if not _RUBY_ENDLESS_DEF_RE.match(code):
            depth += len(_RUBY_OPENER_RE.findall(code))
        if _RUBY_DO_RE.search(code) and not _RUBY_LOOP_DO_RE.search(code):
            depth += 1
        depth -= len(_RUBY_END_RE.findall(code))
        depth = max(depth, 0)
        # The terminator is looked for in the raw line: a quoted one
        # (`<<-"begin;"`) sits inside the string mask.
        m = _RUBY_HEREDOC_RE.search(line)
        if m:
            heredoc_end = m.group(2) or m.group(3)
        depths.append(depth)
        unsafe.append(False)
    return depths, unsafe


_MLIR_CONTINUATION_RE = re.compile(
    r'\s*(?::|->|\)|\]|\{|\}|to\b|into\b|iter_args\b|outs\b|ins\b|blocks\b|threads\b'
    r'|dynamic_shared_memory_size\b|attributes\b|[A-Za-z_]\w*\s*=\s*[\[#"{@%]'
    r'|"[^"]*"\s*[,\]]|%[A-Za-z0-9_$.]+\s*(?:,|$|:\s*[^\s=]))')

_DIRECTIVE_LINE_RE = re.compile(r'(?://go:\w|#\[|#!\[|#\s*pragma\b)|@\w')  # `@compute @workgroup_size(1)` (WGSL), `@main` (Swift), `@decorator` (Python): the line belongs to the declaration below


def _compute_segment_boundaries(content: str, language: str) -> List[int]:
    """Line indices after which `content` can be cut into two independently
    well-formed statement sequences.

    A cut is legal only where the running delimiter depth is back to zero —
    otherwise the prefix leaves an unclosed brace/paren that the suffix,
    now separated from it by another program's text, no longer closes. For
    indentation-scoped languages (Python) the next non-blank line must also
    start at column zero, or the cut would separate a compound statement's
    header from its body.

    This is *additional* to find_state_points' eligibility filtering, not a
    replacement for it: that decides which points are interesting, this
    decides where the text can actually be divided.
    """
    lines = content.splitlines()
    if not lines:
        return []
    if LANGUAGE_ALIASES.get(str(language).lower(), language) == "lean":
        # A Lean file is cut between commands only, and a command boundary
        # is a fact about the command grammar (doc comments, attributes and
        # `... in` prefixes bind to the next command; `mutual` blocks do
        # not split), not about delimiter depth.
        from core.syntax import lean as lean_text
        return lean_text.segment_boundaries(content)
    mask = _lexical_mask(content, language)
    offsets, off = [], 0
    for ln in lines:
        offsets.append(off)
        off += len(ln) + 1
    depth = _paren_depth_prefix(content, mask)
    lang = LANGUAGE_ALIASES.get(str(language).lower(), language)
    # Python's blocks and Haskell's layout rule both continue a
    # declaration on the following indented lines: a cut before such a
    # line separates a header from its body ("parse error on input '='"
    # was 17% of Haskell's state-fusion failures).
    indentation_scoped = lang in ("cpython", "haskell")
    # One masked copy of the file for the languages whose per-line rules
    # look at code outside strings and comments; sliced per line below.
    masked = _masked_text(content, language) if lang in ("ruby", "julia", "r") else None
    rb_depths, rb_unsafe = _ruby_line_state(lines, mask, offsets, masked) if lang == "ruby" else (None, None)
    jl_depths, _jl_unsafe = _julia_line_state(lines, mask, offsets, masked) if lang == "julia" else (None, None)

    def _next_nonblank(i):
        for j in range(i + 1, len(lines)):
            if lines[j].strip():
                return lines[j]
        return None

    out = []
    # Objective-C class/protocol blocks (`@interface ... @end`) are not
    # brace-delimited: a cut between them split the block ("'@end' must
    # appear in an Objective-C context", 7% of clang's combined failures).
    objc_depth = 0
    for i, line in enumerate(lines):
        stripped_l = line.lstrip()
        if re.match(r'@(?:interface|implementation|protocol)\b', stripped_l):
            objc_depth += 1
        elif stripped_l.startswith('@end'):
            objc_depth = max(0, objc_depth - 1)
        end = min(offsets[i] + len(line), len(depth) - 1)
        if depth[end] != 0 or objc_depth != 0:
            continue
        # The cut must not land inside a string or comment. `mask` already
        # records that (it is what keeps parens inside strings out of the
        # depth count), but it was only ever consulted for the depth.
        #
        # A triple-quoted string does not change paren depth and its prose
        # is often unindented, so every line of a docstring or of embedded
        # test data satisfied both tests above and was offered as a legal
        # boundary. Cutting there ends the prefix mid-literal and leaves
        # the suffix's prose as bare code — "unterminated string literal",
        # or an email header parsed as an expression. On the CPython corpus
        # this was the whole of the remaining syntax failures once
        # continuation clauses were handled.
        if end < len(mask) and not mask[end]:
            continue
        if indentation_scoped:
            nxt = _next_nonblank(i)
            if nxt is not None and nxt[:1].isspace():
                continue
        # A continuation clause is at the same indentation (and, for brace
        # languages, the same delimiter depth) as the header it belongs to,
        # so neither test above rejects it — yet cutting here severs
        # `elif`/`else`/`except` from the `if`/`try` that owns it. On the
        # CPython corpus this was 58 of 66 remaining parse failures: the
        # four-segment interleave kept splitting top-level if/elif chains.
        nxt = _next_nonblank(i)
        if nxt is not None and _CONTINUATION_RE.match(nxt.lstrip()):
            continue
        # Allman-style braces: `class A` / `function f()` on one line and
        # its `{` on the next. The header line is at depth zero, so it
        # passed every test above, yet cutting there separates a
        # declaration from its body — "unexpected token, expecting '{'".
        if nxt is not None and nxt.lstrip().startswith("{"):
            continue
        # C family: a declaration can span lines at depth zero without any
        # delimiter (`_Float16` on one line, `f1 (_Float16 x)` on the
        # next; `template <typename T>` above its class). A cut after such
        # a line leaves a return type with no declarator on one side and a
        # function with no return type on the other ("two or more data
        # types in declaration specifiers", "does not name a type"). Only
        # a line whose code part ends a statement, opens/closes a block,
        # or is a bare macro invocation / label may end a segment.
        if lang == "clang" and not _c_line_may_end_segment(line):
            continue
        # Java: the same rule, stricter. A statement ends with `;` or a
        # closing `}`; a line ending in `)` is an `if (...)`/`for (...)`
        # header whose body is on the next line, and one ending in an
        # identifier is an annotation or a split declaration.
        if lang in ("java", "csharp") and not _java_line_may_end_segment(line):
            continue
        if lang == "kotlin" and not _kotlin_line_may_end_segment(line, nxt):
            continue
        # MLIR: a multi-line op continues on lines that start with `:`,
        # `->`, `ins(`/`outs(`, `{`, an operand list (`%a, %b, %c`) or an
        # attribute; cutting before one leaves half an op on each side
        # ("expected integer number of results", "expected '{' to begin
        # a region": 12 of 126 mlir state failures).
        if lang == "mlir" and i + 1 < len(lines) and _MLIR_CONTINUATION_RE.match(lines[i + 1]):
            continue
        # R: a line that ends mid-expression continues on the next one,
        # and R (unlike C) will not accept a top-level `else` that opens
        # its own line — cutting before one turns a valid if/else into
        # "unexpected 'else'". The generic continuation rule below
        # catches `else`; this catches the operator case.
        if lang == "r":
            code_part = masked[offsets[i]:offsets[i] + len(line)]
            if _R_TRAILING_CONT_RE.search(code_part):
                continue
            if nxt is not None and _R_CONTINUATION_RE.match(nxt):
                continue
        # Julia: every `end`-delimited block closed, the line does not
        # end mid-expression, and the next line does not continue this
        # one (`else`, `catch`, `end`, a chained `.` or `|>`).
        if lang == "julia":
            if jl_depths[i] != 0:
                continue
            code_part = masked[offsets[i]:offsets[i] + len(line)]
            if _JULIA_TRAILING_CONT_RE.search(code_part):
                continue
            if nxt is not None and _JULIA_CONTINUATION_RE.match(nxt):
                continue
        # Ruby: every `end`-delimited block closed, no heredoc open, the
        # line does not end mid-expression, and the next line does not
        # continue this one (`.method`, `elsif`, `rescue`, `end`).
        if lang == "ruby":
            if rb_depths[i] != 0 or rb_unsafe[i]:
                continue
            code_part = masked[offsets[i]:offsets[i] + len(line)]
            if _RUBY_TRAILING_CONT_RE.search(code_part):
                continue
            if nxt is not None and _RUBY_CONTINUATION_RE.match(nxt):
                continue
        # A compiler directive or attribute belongs to the declaration
        # that follows it: Go's `//go:noinline`, Rust's `#[derive(..)]`,
        # C's `#pragma`. Cutting between them yields "misplaced compiler
        # directive" (25% of Go's state-fusion failures) or an attribute
        # on nothing.
        if lang not in ("ruby", "julia") and _DIRECTIVE_LINE_RE.match(line.lstrip()):
            continue
        # ...and not after the blank line(s) that may follow it either:
        # Go's `//go:noescape` must be *immediately* above its `func`.
        if not line.strip():
            j = i - 1
            while j >= 0 and not lines[j].strip():
                j -= 1
            if j >= 0 and lang not in ("ruby", "julia") and _DIRECTIVE_LINE_RE.match(lines[j].lstrip()):
                continue
        out.append(i)
    return out


def split_at_point(content: str, point: Optional[StatePoint], language: str,
                   boundaries: Optional[List[int]] = None):
    """Cut `content` into (prefix, suffix, split_idx) around `point`.

    The point's own line goes to the *prefix*: a StatePoint denotes the
    state immediately **after** that line has executed (see StatePoint's
    docstring), so the prefix is exactly the code that produced that state
    and the suffix is the continuation from it.

    When the point does not sit on a legal boundary (see
    segment_boundaries) the cut moves to the nearest legal line at or
    after it, so the state the point represents is still contained in the
    prefix; failing that, to the nearest one before it. Returns None when
    `content` has no legal boundary at all.
    """
    lines = content.splitlines()
    if not lines:
        return None
    # `boundaries` comes from --pre-analysis when available: computing it
    # means two O(n) character scans (_lexical_mask + _paren_depth_prefix)
    # per seed per fusion, ~20% of the fusion loop's Python time. Line
    # numbering survives both mutation and include hoisting (measured at
    # 100% on the clang corpus), so an index computed once up front stays
    # valid for every later fusion of that seed.
    if boundaries is None:
        boundaries = segment_boundaries(content, language)
    if not boundaries:
        return None

    target = point.line_idx if point else len(lines) - 1
    at_or_after = [b for b in boundaries if b >= target]
    chosen = at_or_after[0] if at_or_after else boundaries[-1]

    split = chosen + 1
    return lines[:split], lines[split:], split


def interleave_segments(a_content: str, b_content: str,
                        a_point: Optional[StatePoint], b_point: Optional[StatePoint],
                        language: str, tag_comment: Optional[str] = None,
                        a_boundaries: Optional[List[int]] = None,
                        b_boundaries: Optional[List[int]] = None):
    """Four-segment state fusion: A_prefix + B_prefix + A_suffix + B_suffix.

    Both programs are cut at their own fusion point and *all four* pieces
    appear in the result, each keeping its own internal statement order.
    A's prefix runs first, then B's prefix builds B's state on top of it,
    then A's continuation resumes — now with B's names in scope — and
    finally B's continuation runs against whatever A left behind. Every
    segment therefore executes in a state the other program produced,
    which is the point of fusing them.

    This replaces the earlier suffix-grafting scheme (A_prefix + B_suffix +
    A_suffix), which dropped B's prefix entirely: B's continuation ran
    without the code that set up the state it expects, and B's own setup
    never interacted with A at all.

    Returns (fused_text, FusionSegments) or None when either side has no
    legal split boundary.
    """
    a_split_res = split_at_point(a_content, a_point, language, a_boundaries)
    b_split_res = split_at_point(b_content, b_point, language, b_boundaries)
    if a_split_res is None or b_split_res is None:
        return None

    a_prefix, a_suffix, a_split = a_split_res
    b_prefix, b_suffix, b_split = b_split_res

    def _tagged(seg):
        """Mark the first real line of a B segment, so a reader (and a
        line-based reducer) can see which statements came from B."""
        if not tag_comment or not seg:
            return seg
        seg = list(seg)
        idx = next((i for i, ln in enumerate(seg) if ln.strip()), None)
        if idx is not None:
            seg[idx] = _tag_line(seg[idx], tag_comment)
        return seg

    fused_lines = (list(a_prefix) + _tagged(b_prefix)
                   + list(a_suffix) + _tagged(b_suffix))
    segments = FusionSegments(
        a_prefix=a_prefix, a_suffix=a_suffix,
        b_prefix=b_prefix, b_suffix=b_suffix,
        a_split=a_split, b_split=b_split,
        a_point=a_point.line_idx if a_point else -1,
        b_point=b_point.line_idx if b_point else -1,
    )
    return "\n".join(fused_lines), segments


def truncate_to_balanced(content: str, start_line_idx: int, language: str) -> int:
    """Return the exclusive end line index for a continuation starting at
    `start_line_idx` such that running paren/bracket/brace depth (relative
    to the depth at the start point) never goes negative — i.e. the
    continuation never emits a stray closing token that would prematurely
    close a scope it didn't open (e.g. donor's own function-closing `}`
    terminating the host function it was grafted into). Brace/paren-based,
    so it's a real safety gate for C-like/MLIR-like languages; indentation-
    based languages (Python) don't need it since graft_continuation's
    reindent already folds the continuation into the host's block instead
    of relying on matched delimiters."""
    lines = content.splitlines()
    if start_line_idx >= len(lines):
        return len(lines)
    mask = _lexical_mask(content, language)
    offsets = []
    off = 0
    for ln in lines:
        offsets.append(off)
        off += len(ln) + 1
    paren_prefix = _paren_depth_prefix(content, mask)
    baseline = paren_prefix[offsets[start_line_idx]]
    for i in range(start_line_idx, len(lines)):
        end_off = min(offsets[i] + len(lines[i]), len(mask))
        depth = paren_prefix[end_off]
        if depth - baseline < 0:
            return i
    return len(lines)


def pick_state_point(content: str, language: str, project_root: Optional[str] = None,
                      cached: Optional[List[dict]] = None,
                      lightweight: bool = False,
                      rng: Optional[random.Random] = None) -> Optional[StatePoint]:
    """Draw one state point, sampled *proportionally to its live-variable
    count* among all eligible points — a point with 6 live variables is
    drawn twice as often as one with 3, and a below-maximum point is
    still drawn, just less often. Reuses a cached points list (e.g.
    seed.metadata['most_complex_states'] written during --pre-analysis)
    when available, else computes fresh.

    Zero-weight fallback: when no eligible point has any live variable
    (a trivial file, or a stale cache whose entries predate live_count
    and carry no recoverable category), there is nothing to be
    proportional to, so the weights come from _center_weights instead —
    points near the middle of the program are preferred, the first and
    last lines least (5 points -> weights 1, 2, 3, 2, 1).

    `rng` defaults to the `random` module, so a caller that seeds it
    (`random.seed(...)`) still gets deterministic selection; pass an
    explicit random.Random for an independent stream.

    lightweight (no --pre-analysis): skip the live-variable-count analysis
    (and any cache) entirely and just pick a uniformly random line — no
    per-language config, no scanning, no safety filtering. Deliberately
    the cheapest possible choice of splice point, not a best-effort
    approximation of the real rule.

    `cached` uses `is not None` rather than truthiness: an explicit `[]`
    means pre-analysis already ran and confirmed zero state points for
    this content, which is a cache hit (no points, don't recompute) —
    treating it the same as "never analyzed" (key absent, `None`) would
    force a full rescan on every fusion attempt for exactly the seeds
    that always come up empty.
    """
    rng = rng or random
    if lightweight:
        lines = content.splitlines()
        if not lines:
            return None
        idx = rng.randrange(len(lines))
        indent_m = re.match(r"[ \t]*", lines[idx])
        return StatePoint(idx, "random", "", indent_m.group(0), 0)
    if cached is not None:
        points = [StatePoint.from_dict(d) for d in cached]
    else:
        points = find_state_points(content, language, project_root, rng=rng)
    if not points:
        return None
    return rng.choices(points, weights=_sampling_weights(points), k=1)[0]
