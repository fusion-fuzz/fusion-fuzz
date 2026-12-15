"""Julia fusion strategies."""

import random
import re
from typing import List

from core.fusion.mutation import BaseMutator
from core.fusion.base import (
    FusionStrategy, Seed, pick_occurrence_count, DeclarationFusion, StateFusion,
)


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


class JuliaStateFusionStrategy(StateFusion, JuliaFusionStrategy):
    """State fusion for Julia (core/fusion/state_analysis.py): the four-segment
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


class JuliaDeclarationFusionStrategy(DeclarationFusion, JuliaFusionStrategy):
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
