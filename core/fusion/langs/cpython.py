"""Python (CPython) fusion strategies."""

import ast
import keyword
import random
import re
from typing import List

from core.fusion.mutation import CPythonMutator
from core.fusion.base import FusionStrategy, Seed, pick_occurrence_count, StateFusion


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


class CPythonStateFusionStrategy(StateFusion, CPythonFusionStrategy):
    """
    State fusion for CPython (core/fusion/state_analysis.py): grafts one seed's
    continuation into the other's state at a profiled most complex state
    (a `.close()`/`del`/context-manager exit, a type-coercion call, an
    `except`/`finally` boundary) instead of CPythonFusionStrategy's
    single-bridge-variable substitution. Complements it rather than
    replacing it — this class is opted into separately.
    """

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

    def _build_declaration_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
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
        return self._build_declaration_fused(parent_a, parent_b, "ab")

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        return [
            self._build_declaration_fused(parent_a, parent_b, "ab"),
            self._build_declaration_fused(parent_b, parent_a, "ba"),
        ]
