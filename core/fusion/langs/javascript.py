"""JavaScript (v8, spidermonkey) fusion strategies."""

import random
import re
from typing import List

from core.fusion.mutation import BaseMutator
from core.fusion.base import (
    GenericDataflowStrategy, Seed, rename_all_word_occurrences,
    replace_word_occurrences, StateFusion,
)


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
    from core.fusion.state_analysis import _lexical_mask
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


class V8StateFusionStrategy(StateFusion, V8FusionStrategy):
    """
    State fusion for JavaScript (core/fusion/state_analysis.py): interleaves the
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
        from core.fusion.state_analysis import truncate_to_balanced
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
