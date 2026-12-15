"""Rust fusion strategies."""

import random
import re
from typing import List

from core.fusion.mutation import RustMutator
from core.fusion.base import (
    FusionStrategy, Seed, _unique_suffixed, pick_occurrence_count,
    rename_all_word_occurrences, StateFusion,
)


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



class RustStateFusionStrategy(StateFusion, RustFusionStrategy):
    """
    State fusion for Rust (core/fusion/state_analysis.py): interleaves the two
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
        from core.fusion.state_analysis import truncate_to_balanced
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
