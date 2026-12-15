"""MLIR (mlir, triton) fusion strategies."""

import random
import re
from typing import List, Dict, Set

from core.fusion.base import (
    FusionStrategy, Seed, _current_pre_analysis, DeclarationFusion, StateFusion,
)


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


class MLIRStateFusionStrategy(StateFusion, MLIRFusionStrategy):
    """
    State fusion for MLIR (core/fusion/state_analysis.py). Unlike
    MLIRFusionStrategy's default mode — which emits seed A and seed B as
    two independent `--split-input-file` sections plus a separate bridge
    module, so each half stands alone — this strategy actually grafts
    donor ops into the host's op stream at a profiled most-complex-state
    point (right after a `memref.dealloc`, a cast op, or a `cf.assert`),
    inside one shared `module { }`, so the verifier has to resolve the
    donor's ops (SSA operands, types) in the host's context rather than
    in isolation. "most complex state" is an approximation for a
    declarative IR (see core/fusion/state_analysis.py's mlir entry) — this is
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
        from core.fusion.state_analysis import truncate_to_balanced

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
        core/fusion/state_analysis.py's live-variable count is monotonic here, so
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
        from core.fusion.state_analysis import StatePoint, find_state_points, weighted_order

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
        from core.fusion.state_analysis import StatePoint

        from core.fusion.state_analysis import _MLIR_CONTINUATION_RE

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
        from core.fusion.state_analysis import (pick_state_point, graft_continuation, StatePoint,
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


class MLIRDeclarationFusionStrategy(DeclarationFusion, MLIRFusionStrategy):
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

    def _build_declaration_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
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
