"""WGSL (naga, tint) fusion strategies."""

import random
import re
from typing import List, Dict, Any

from core.fusion.base import (
    FusionStrategy, Seed, pick_occurrence_count, DeclarationFusion, StateFusion,
)
from core.fusion.langs.clang import ClangFusionStrategy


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


class NagaStateFusionStrategy(StateFusion, NagaFusionStrategy):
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
        from core.fusion.state_analysis import truncate_to_balanced
        lines = donor_body.splitlines()
        start = (donor_point.line_idx + 1) if donor_point else 0
        return "\n".join(lines[:truncate_to_balanced(donor_body, start, "naga")])

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        return {"type": "wgsl", "extension": ".wgsl"}


class NagaDeclarationFusionStrategy(DeclarationFusion, NagaFusionStrategy):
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

    def _build_declaration_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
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
