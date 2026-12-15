"""Ruby fusion strategies."""

import random
import re
from typing import List

from core.fusion.mutation import BaseMutator
from core.fusion.base import (
    FusionStrategy, Seed, pick_occurrence_count, DeclarationFusion, StateFusion,
)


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
        from core.fusion.state_analysis import _lexical_mask, _ruby_line_state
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


class RubyStateFusionStrategy(StateFusion, RubyFusionStrategy):
    """State fusion for Ruby (core/fusion/state_analysis.py): the four-segment
    interleave over `end`-delimited blocks. Segment boundaries are the
    lines after which every `def`/`class`/`if`/`do`…`end` and every
    bracket is closed and no heredoc is open (see
    _compute_segment_boundaries's ruby branch)."""

    def _state_prepare(self, host: Seed, donor: Seed):
        host_src, donor_src = host.content, donor.content
        if self.mutation:
            host_src, donor_src = self.mut.mutate(host_src), self.mut.mutate(donor_src)
        host_body, host_pre = self._split_preamble(host_src)
        donor_body, donor_pre = self._split_preamble(donor_src)
        return host_body, donor_body, self._merge_preambles(host_pre, donor_pre)

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        return {"type": "ruby", "extension": ".rb"}


class RubyDeclarationFusionStrategy(DeclarationFusion, RubyFusionStrategy):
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
        from core.fusion.state_analysis import _lexical_mask, _paren_depth_prefix, _ruby_line_state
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
