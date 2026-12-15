"""R fusion strategies."""

import random
import re
from typing import List

from core.fusion.mutation import BaseMutator
from core.fusion.base import (
    FusionStrategy, Seed, pick_occurrence_count, DeclarationFusion, StateFusion,
)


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


class RStateFusionStrategy(StateFusion, RFusionStrategy):
    """State fusion for R (core/fusion/state_analysis.py): the four-segment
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


class RDeclarationFusionStrategy(DeclarationFusion, RFusionStrategy):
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
