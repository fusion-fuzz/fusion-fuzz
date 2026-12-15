"""Swift fusion strategies."""

import random
import re

from core.fusion.base import (
    FusionStrategy, Seed, _unique_suffixed, pick_occurrence_count,
    rename_all_word_occurrences, DeclarationFusion, StateFusion,
)


# ==========================================
# Swift Specific Fusion Strategy
# ==========================================

class SwiftFusionStrategy(FusionStrategy):

    # See FusionStrategy._DATAFLOW_KEYWORDS: renaming one of these rewrites
    # every declaration in the file at once, which fails deterministically
    # rather than by chance.
    _DATAFLOW_KEYWORDS = frozenset({
        "func", "var", "let", "if", "else", "for", "while", "return", "in",
        "class", "struct", "enum", "protocol", "extension", "import", "init",
        "self", "super", "guard", "defer", "do", "try", "catch", "throw",
        "throws", "switch", "case", "default", "break", "continue", "where",
        "as", "is", "nil", "true", "false", "public", "private", "internal",
        "static", "final", "override", "some", "any", "inout", "typealias",
        "Int", "Double", "String", "Bool", "Float", "Any", "Void", "print",
    })
    """
    Swift-Specific Fusion Strategy.
    Ensures correct structure by strictly ordering imports and bodies,
    and attempting simple type-safe bridging of values.
    """
    LANGUAGE = "swift"

    def __init__(self, project_root="projects/swift",
                 lightweight: bool = False):
        self.project_root = project_root
        # variable with the same inferred type as the chosen A-side variable
        # 90% of the time (falling back to a random B variable when none
        # match), and pick purely at random the other 10%. Off by default —
        # behavior is unchanged from before this flag existed.
        # Dataflow fusion here is already on-the-fly (_extract_vars scans
        # the seed directly, no cached metadata), so this is a no-op for
        # fuse() — it only exists so SwiftStateFusionStrategy (which
        # inherits this __init__) can read self.lightweight.
        self.lightweight = lightweight

    _SWIFT_MAIN_TYPE_RE = re.compile(
        r'^\s*(?:(?:public|internal|private|fileprivate|final)\s+)*'
        r'(?:struct|class|enum|actor)\s+([A-Za-z_]\w*)')

    def _split_imports_and_body(self, code):
        """Extracts imports to ensure they can be hoisted.

        Also lifts `@main`: a fused file always carries top-level code
        (the other seed's, or a bug primitive), and Swift rejects `@main`
        in a module that has any ("'@main' attribute cannot be used in a
        module that contains top-level code" — 7% of every strategy's
        failures, 441 seeds carry it). The attribute goes; the entry
        point it named is called explicitly at the end of the body, so
        the program still runs what it ran before.
        """
        imports = []
        body_lines = []
        main_types = []
        pending_main = False
        for line in code.splitlines():
            stripped = line.strip()
            if stripped.startswith("import "):
                imports.append(stripped)
                continue
            if stripped == "@main" or stripped.startswith("@main "):
                pending_main = True
                rest = stripped[len("@main"):].strip()
                if not rest:
                    continue
                line = line.replace("@main", "", 1)
                stripped = rest
            if pending_main:
                m = self._SWIFT_MAIN_TYPE_RE.match(stripped)
                if m:
                    main_types.append(m.group(1))
                    pending_main = False
                elif stripped and not stripped.startswith(("@", "//")):
                    pending_main = False
            body_lines.append(line)
        body = "\n".join(body_lines)
        for name in main_types:
            body += f"\n{name}.main()  // entry point, was @main\n"
        return body, imports

    # Top-level declarations at column 0. Swift has no redeclaration
    # allowance at file scope: two seeds both declaring `struct Foo` or
    # `func test()` fail with "invalid redeclaration" (28% of combined-
    # mode failures) before anything else is checked.
    _SWIFT_TOPLEVEL_DECL_RE = re.compile(
        r'^(?:(?:public|internal|private|fileprivate|open|final|indirect|'
        r'dynamic|static|nonisolated|mutating|@\w+(?:\([^)]*\))?)\s+)*'
        r'(?:struct|class|enum|protocol|actor|func|typealias|let|var|macro)\s+'
        r'([A-Za-z_]\w*)', re.M)

    _SWIFT_TOP_VAR_RE = re.compile(r'^(?:public\s+|private\s+|internal\s+|fileprivate\s+)?(?:let|var)\s+([A-Za-z_]\w*)', re.M)

    def _visible_dataflow_names(self, code: str):
        """Top-level `let`/`var` bindings (column 0): visible to every
        other top-level declaration in the file."""
        return set(self._SWIFT_TOP_VAR_RE.findall(code))

    # Top-level `let name: T = init` / `let name = init`: the kind of a
    # value, from the annotation or the literal.
    _SWIFT_VAR_INIT_RE = re.compile(r'^(?:(?:public|private|internal|fileprivate)\s+)?(?:let|var)\s+([A-Za-z_]\w*)'
                                    r'\s*(?::\s*([^=\n]+?))?\s*=\s*([^\n]+?)\s*$', re.M)
    _TYPED_RENAME_SHARE = 0.9

    @classmethod
    def _swift_value_kinds(cls, code: str) -> dict:
        kinds = {}
        for m in cls._SWIFT_VAR_INIT_RE.finditer(code):
            name, ann, init = m.group(1), m.group(2), m.group(3)
            if ann:
                kinds[name] = re.sub(r'\s+', '', ann)
            elif re.match(r'^-?\d+$', init):
                kinds[name] = 'Int'
            elif re.match(r'^-?\d+\.\d+$', init):
                kinds[name] = 'Double'
            elif init.startswith('"'):
                kinds[name] = 'String'
            elif init in ('true', 'false'):
                kinds[name] = 'Bool'
            elif re.match(r'^[A-Z]\w*\(', init):
                kinds[name] = init.split('(', 1)[0]
        return kinds

    def rename_across(self, code_a: str, code_b: str, names_a=None, names_b=None):
        """Prefer a rename between values of the same kind (annotation or
        literal): a renamed use keeps its members and operators ("value of
        type X has no member Y", a quarter of the gated dataflow failures).
        10% of the draws keep the untyped choice."""
        names_a = names_a or self._dataflow_names(code_a)
        names_b = names_b or self._dataflow_names(code_b)
        ka, kb = self._swift_value_kinds(code_a), self._swift_value_kinds(code_b)
        pairs = [(a, b) for a in names_a for b in names_b
                 if a != b and a in ka and b in kb and ka[a] == kb[b]]
        if pairs and random.random() < self._TYPED_RENAME_SHARE:
            var_a, var_b = random.choice(pairs)
            renamed = self._dataflow_replace(code_b, var_b, var_a)
            if renamed != code_b:
                return code_a, self._tag_renamed_lines(code_b, renamed)
        return super().rename_across(code_a, code_b, names_a, names_b)

    # Only the dataflow strategy is gated; state/declaration subclasses
    # set this to False.
    _GATE_ON_VISIBLE = True
    _UNGATED_SHARE = 0.1

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """A rename into a host with no top-level `let`/`var` cannot
        resolve ("cannot find in scope": 51% of swift's dataflow
        failures); such pairs go to state/declaration fusion, with a 10%
        allowance for the resolver's error path."""
        if not self._GATE_ON_VISIBLE:
            return super().is_viable_pair(parent_a, parent_b)
        if self._visible_dataflow_names(parent_a.content or ""):
            return True
        return random.random() < self._UNGATED_SHARE

    def _dataflow_names(self, code: str):
        """Bare identifiers of the code without its comments: the seeds'
        `// RUN:` / doc-comment lines put `the`, `test`, `not` into the
        pool (21 of 52 viable pairs then found no use site)."""
        return FusionStrategy._dataflow_names(self, self._strip_comments(code))

    def _filter_dataflow_names(self, code: str, names):
        """Drop names that only occur as members (`p.x`), argument labels
        (`f(x: 1)`) or after `@`/`#`: renaming those is "value of type has
        no member" (23% of swift's dataflow failures)."""
        # Swift types and protocols are UpperCamelCase: a rename of
        # `init(x: T)` / `struct S: P` is "cannot find type in scope"
        # (13 of 45 renames drawn from the bare scan of B).
        cands = [n for n in names if not n[:1].isupper()]
        if not cands:
            return []
        # One pass over the file for every candidate at once, grouped by
        # name, instead of a full scan per name: this function was 13 ms
        # of swift's 20 ms fusion cost per iteration. Same answers — the
        # per-name test only looks at that name's own matches.
        alt = '|'.join(re.escape(n) for n in sorted(set(cands), key=len, reverse=True))
        occ_by_name = {}
        for m in re.finditer(r'(?<![\w])(' + alt + r')(?![\w])', code):
            occ_by_name.setdefault(m.group(1), []).append(m)
        out = []
        for n in cands:
            occ = occ_by_name.get(n)
            if not occ:
                continue
            if all((m.start() > 0 and code[m.start() - 1] in '.@#$')
                   or self._SWIFT_LABEL_TAIL_RE.match(code, m.end()) for m in occ):
                continue
            out.append(n)
        return out

    _SWIFT_DECL_KW_RE = re.compile(r'\b(?:func|let|var|class|struct|enum|protocol|typealias|case|actor|extension|associatedtype|init|subscript|operator)\s+$')
    _SWIFT_LABEL_TAIL_RE = re.compile(r'\s*:')       # `name:` argument label, matched at an offset

    def _dataflow_replace(self, code: str, old: str, new: str) -> str:
        """Rename value occurrences only: not `.old` member accesses, not
        `old:` argument labels, not comments (`// CHECK: old`), not the
        declaration itself (`func old(`, `let old`) — those were half of
        the remaining "cannot find in scope" failures."""
        def _is_use(m):
            ls = code.rfind('\n', 0, m.start()) + 1
            before = code[ls:m.start()]
            if '//' in before:
                return False
            if m.start() > 0 and code[m.start() - 1] in '.@#$':
                return False
            if re.match(r'\s*:', code[m.end():m.end() + 2]):
                return False
            if self._SWIFT_DECL_KW_RE.search(before):
                return False
            if re.match(r'\s*\(', code[m.end():m.end() + 3]):
                return False              # callee position ("cannot call value of non-function type")
            return True
        uses = [m for m in re.finditer(r'(?<![\w])' + re.escape(old) + r'(?![\w])', code) if _is_use(m)]
        if not uses:
            return code
        k = min(pick_occurrence_count(), len(uses))
        for m in sorted(random.sample(uses, k), key=lambda x: x.start(), reverse=True):
            code = code[:m.start()] + new + code[m.end():]
        return code

    def _swift_toplevel_names(self, body):
        return {m.group(1) for m in self._SWIFT_TOPLEVEL_DECL_RE.finditer(body)} - {"main"}

    def _dedupe_toplevel(self, a_body, b_body, tag):
        """Rename B's top-level names that A also declares (same idea as
        GoFusionStrategy._dedupe_toplevel; the rename covers every
        occurrence so declaration and uses stay consistent)."""
        collisions = self._swift_toplevel_names(a_body) & self._swift_toplevel_names(b_body)
        for name in sorted(collisions, key=len, reverse=True):
            b_body = rename_all_word_occurrences(b_body, name, _unique_suffixed(a_body, name, tag))
        return b_body, collisions

    def _extract_vars(self, code):
        """
        Naive extraction of top-level variable definitions like 'var x = ...' or 'let x = ...'
        Returns a list of (var_name, inferred_type_hint) tuples.
        """
        # Matches: var x = 10, let y: Int = 20, var s = "string"
        # Group 2 is name, Group 3 is optional type hint, Group 4 is value
        # Column 0 only (an indented `let` is a function's local: "cannot
        # find in scope" when donated), modifiers allowed (`public let`),
        # any type up to the `=` (`[Int]`, `Foo<T>`): with the old pattern
        # 37 of 95 viable pairs found no donor and made no rename.
        regex = (r'^(?:(?:public|private|internal|fileprivate|open|static|final|lazy|weak|unowned|nonisolated)\s+)*'
                 r'(var|let)\s+([a-zA-Z0-9_]+)(\s*:\s*[^=\n]+?)?\s*=\s*(.+)')
        vars_found = []
        for line in code.splitlines():
            match = re.match(regex, line)
            if match:
                name = match.group(2)
                val_str = match.group(4).strip()
                
                # Simple type inference based on value structure
                inferred_type = "Any"
                if val_str.isdigit():
                    inferred_type = "Int"
                elif val_str.startswith('"'):
                    inferred_type = "String"
                elif val_str == "true" or val_str == "false":
                    inferred_type = "Bool"
                elif val_str.startswith("["):
                    inferred_type = "Array"
                
                vars_found.append((name, inferred_type))
        return vars_found

    _SWIFT_ANY_LITERAL_RE = re.compile(
        r'(?<![a-zA-Z0-9_."])\d+(?![a-zA-Z0-9_."])|"[^"]*"|\b(?:true|false)\b')



    def _bug_primitives(self, bridge_var: str, bridge_type: str) -> list:
        """
        Phase-directed bug primitives for the Swift compiler pipeline.
        Each primitive targets a distinct stress area: type inference,
        SIL verification, generics monomorphization, existentials, closures,
        ownership, concurrency, dynamic casting, and property wrappers.

        All symbols are prefixed _ffl_ to avoid collisions with seed code.
        The bridge_var is woven into each primitive so the constraint solver
        must reason about a cross-seed value of unknown-to-it provenance,
        amplifying the chance of triggering edge-case assertion failures.

        'bridge_type' drives which Swift type annotation is used for the
        bridge slot — Int, String, Bool, or Any (erased to protocol).
        """
        # Map inferred bridge type to Swift annotation used inside primitives
        _type_ann = {"Int": "Int", "String": "String", "Bool": "Bool"}.get(bridge_type, "Any")
        # A safe cast expression that works for all bridge types
        _as_int  = f"(Int(exactly: {bridge_var} as AnyObject as! NSObject as? Int ?? 0) ?? 0)" \
                   if bridge_type == "Any" else \
                   f"(Int(exactly: {bridge_var}) ?? 0)" if bridge_type == "Int" else "0"
        _bv = bridge_var  # shorthand

        # --- P1: Generic type-inference & constraint-solver stress ---
        # Targets: ConstraintSystem, associated-type deduction, where-clause
        # checking, and the generic specialisation pipeline.
        # Feeding a cross-seed bridge value into a deeply nested generic forces
        # the constraint solver to reason about a type it has no context for.
        p1 = f"""
// P1: Generic constraint solver & associated-type stress
protocol _FflEquatable {{
    associatedtype Value
    func value() -> Value
}}
struct _FflBox<T>: _FflEquatable {{
    private let _v: T
    init(_ v: T) {{ self._v = v }}
    func value() -> T {{ return _v }}
}}
struct _FflNested<Outer: _FflEquatable, Inner: _FflEquatable>
    where Outer.Value == Inner.Value {{
    let outer: Outer
    let inner: Inner
    func merged() -> Outer.Value {{ outer.value() }}
}}
func _ffl_p1_infer<T>(_ a: T, _ b: T) -> [T] {{ [a, b] }}
do {{
    let _ffl_box1 = _FflBox({_bv})
    let _ffl_box2 = _FflBox({_bv})
    let _ffl_nest = _FflNested(outer: _ffl_box1, inner: _ffl_box2)
    let _ffl_arr  = _ffl_p1_infer(_ffl_nest.merged(), _ffl_nest.outer.value())
    _ = _ffl_arr
}}
"""

        # --- P2: Existential boxing & protocol metatype stress ---
        # Targets: existential containers (type erasure), protocol metatypes,
        # and the `any`/`some` split introduced in Swift 5.7.
        # Repeated any↔concrete round-trips exercise open-existential SIL
        # lowering and protocol witness table lookup.
        p2 = f"""
// P2: Existential boxing / any-Protocol metatype stress
protocol _FflShape {{
    func area() -> Double
    var tag: String {{ get }}
}}
struct _FflCircle: _FflShape {{
    let r: Double
    func area() -> Double {{ .pi * r * r }}
    var tag: String {{ "circle" }}
}}
struct _FflRect: _FflShape {{
    let w, h: Double
    func area() -> Double {{ w * h }}
    var tag: String {{ "rect" }}
}}
func _ffl_p2_sum(_ shapes: [any _FflShape]) -> Double {{
    shapes.reduce(0.0) {{ $0 + $1.area() }}
}}
do {{
    let _ffl_r = Double(String(describing: {_bv}).count)
    let _ffl_shapes: [any _FflShape] = [_FflCircle(r: _ffl_r), _FflRect(w: _ffl_r, h: 2.0)]
    _ = _ffl_p2_sum(_ffl_shapes)
    let _ffl_meta: any _FflShape.Type = _FflCircle.self
    _ = _ffl_meta.init(r: _ffl_r)
}}
"""

        # --- P3: Opaque result types (`some`) & reverse type inference ---
        # Targets: reverse-inference of opaque return types, primary associated
        # types, and the SIL opaque-type lowering pass.
        # Returning a bridge-value-dependent concrete type through `some Protocol`
        # forces the compiler to prove type identity at the call site.
        p3 = f"""
// P3: Opaque result type (some) reverse-inference stress
protocol _FflProducer {{
    associatedtype Output
    func produce() -> Output
}}
struct _FflIntProducer: _FflProducer {{
    let seed: Int
    func produce() -> Int {{ seed &* 6364136223846793005 &+ 1442695040888963407 }}
}}
struct _FflStrProducer: _FflProducer {{
    let seed: String
    func produce() -> String {{ seed + seed }}
}}
func _ffl_p3_make(_ flag: Bool) -> some _FflProducer {{
    if flag {{ return _FflIntProducer(seed: 42) as! any _FflProducer as! _FflIntProducer }}
    return _FflIntProducer(seed: 0)
}}
do {{
    let _ffl_flag = String(describing: {_bv}).isEmpty
    let _ffl_prod = _ffl_p3_make(_ffl_flag)
    _ = _ffl_prod.produce()
}}
"""

        # --- P4: Closure capture, @escaping, and ownership stress ---
        # Targets: capture-list lowering, @escaping vs noescape ABI, and
        # the SIL ownership verifier's tracking of captured value lifetimes.
        # Capturing a bridge variable in nested closures of mixed escaping-ness
        # forces SIL to generate both stack and heap closures in the same function.
        p4 = f"""
// P4: Closure capture / @escaping / ownership stress
func _ffl_p4_apply<T>(_ f: () -> T) -> T {{ f() }}
func _ffl_p4_escape<T>(_ f: @escaping () -> T) -> () -> T {{ f }}
do {{
    var _ffl_cap = {_bv}
    // noescape: bridge captured by reference on the stack
    let _ffl_local = _ffl_p4_apply {{ _ffl_cap }}
    // @escaping: bridge promoted to heap box
    let _ffl_esc   = _ffl_p4_escape {{ _ffl_cap }}
    // nested closure capturing both outer and inner captures
    let _ffl_nest: () -> String = {{
        let inner = _ffl_esc()
        return "\\(inner) \\(_ffl_local)"
    }}
    _ = _ffl_nest()
    // mutation after escape — probes copy-on-write / exclusive-access
    _ffl_cap = {_bv}
    _ = _ffl_esc()
}}
"""

        # --- P5: Dynamic casting chain (as?, as!, type(of:)) ---
        # Targets: dynamic_cast SIL instruction, bridging conversions between
        # Swift and ObjC/Foundation types, and the metadata lookup machinery.
        # Chaining casts through protocol existentials and concrete types
        # exercises paths in the runtime that the type checker cannot fully
        # evaluate statically.
        p5 = f"""
// P5: Dynamic casting chain stress
protocol _FflCastable: AnyObject {{}}
class _FflBase: _FflCastable {{
    var v: Int = 0
}}
class _FflDerived: _FflBase {{
    var extra: String = ""
}}
func _ffl_p5_cast(_ obj: AnyObject) -> String {{
    if let d = obj as? _FflDerived {{ return "derived:\\(d.extra)" }}
    if let b = obj as? _FflBase    {{ return "base:\\(b.v)" }}
    if let s = obj as? CustomStringConvertible {{ return s.description }}
    return "unknown:\\(type(of: obj))"
}}
do {{
    let _ffl_seed = String(describing: {_bv}).count
    let _ffl_obj: AnyObject = _ffl_seed % 2 == 0
        ? _FflDerived() as AnyObject
        : _FflBase()    as AnyObject
    _ = _ffl_p5_cast(_ffl_obj)
    // Force-cast through Any — stresses value-witness metadata path
    let _ffl_any: Any = {_bv}
    _ = _ffl_any as? Int
    _ = _ffl_any as? String
    _ = _ffl_any as? Bool
    _ = type(of: _ffl_any)
}}
"""

        # --- P6: Non-copyable (~Copyable) ownership & consume/borrow ---
        # Targets: the move-only type verifier, consume/borrow operator
        # lowering, and the SIL ownership SSA verifier.
        # Move-only types must never be copied — the compiler must insert
        # explicit consumes and verify no path aliases a consumed value.
        p6 = f"""
// P6: Non-copyable (~Copyable) consume/borrow stress
struct _FflMoveOnly: ~Copyable {{
    var payload: Int
    init(_ v: Int) {{ payload = v }}
    consuming func consume() -> Int {{ payload }}
    borrowing func inspect() -> Int {{ payload }}
}}
func _ffl_p6_transfer(_ v: consuming _FflMoveOnly) -> Int {{
    v.consume()
}}
do {{
    var _ffl_mo = _FflMoveOnly(String(describing: {_bv}).count)
    _ = _ffl_mo.inspect()           // borrow — ownership retained
    let _ffl_result = _ffl_p6_transfer(_ffl_mo) // consume — ownership transferred
    _ = _ffl_result
    // Re-init after consume
    _ffl_mo = _FflMoveOnly(0)
    _ = _ffl_mo.inspect()
}}
"""

        # --- P7: Actor isolation & Sendable conformance ---
        # Targets: actor isolation checker, @MainActor, Sendable inference,
        # and the concurrency diagnostics pass in the Swift compiler.
        # Crossing actor isolation boundaries with a bridge value stresses
        # the data-race safety analysis without requiring actual concurrency.
        p7 = f"""
// P7: Actor isolation / Sendable / @MainActor stress
actor _FflCounter {{
    var count: Int = 0
    func increment(by n: Int) {{ count += n }}
    func get() -> Int {{ count }}
}}
@MainActor
func _ffl_p7_main_work(_ v: Int) -> String {{
    return "main:\\(v)"
}}
struct _FflSendableVal: Sendable {{
    let data: Int
}}
func _ffl_p7_drive() async {{
    let _ffl_actor = _FflCounter()
    let _ffl_n     = String(describing: {_bv}).count
    await _ffl_actor.increment(by: _ffl_n)
    let _ffl_c = await _ffl_actor.get()
    let _ffl_sv = _FflSendableVal(data: _ffl_c)
    _ = _ffl_sv
}}
"""

        # --- P8: Property wrapper composition & synthesised members ---
        # Targets: property wrapper type-checking, synthesised _storage
        # access paths, init(wrappedValue:) overload resolution, and
        # the SIL lowering of composed @propertyWrapper chains.
        p8 = f"""
// P8: Property wrapper composition stress
@propertyWrapper
struct _FflClamped<T: Comparable> {{
    private var _v: T
    let lo: T, hi: T
    init(wrappedValue: T, lo: T, hi: T) {{
        _v = min(max(wrappedValue, lo), hi)
        self.lo = lo; self.hi = hi
    }}
    var wrappedValue: T {{
        get {{ _v }}
        set {{ _v = min(max(newValue, lo), hi) }}
    }}
    var projectedValue: (T, T) {{ (lo, hi) }}
}}
@propertyWrapper
struct _FflLogged<T: CustomStringConvertible> {{
    var wrappedValue: T
    init(wrappedValue: T) {{ self.wrappedValue = wrappedValue }}
    var projectedValue: String {{ "logged:\\(wrappedValue)" }}
}}
struct _FflSettings {{
    @_FflClamped(lo: 0, hi: 100) var volume: Int = 50
    @_FflLogged var name: String = "default"
}}
do {{
    var _ffl_s = _FflSettings()
    _ffl_s.volume = String(describing: {_bv}).count % 200  // may exceed hi → clamped
    _ffl_s.name   = String(describing: {_bv})
    _ = _ffl_s.$name
    _ = _ffl_s.$volume
}}
"""

        # --- P9: Result builder & control-flow desugaring ---
        # Targets: @resultBuilder transform, buildBlock/buildOptional/
        # buildEither overload resolution, and the SIL lowering of
        # builder-transformed closures with complex control flow.
        p9 = f"""
// P9: @resultBuilder control-flow desugaring stress
@resultBuilder
struct _FflHTML {{
    static func buildBlock(_ parts: String...) -> String {{ parts.joined() }}
    static func buildOptional(_ part: String?) -> String {{ part ?? "" }}
    static func buildEither(first:  String) -> String {{ "<first>\\(first)</first>" }}
    static func buildEither(second: String) -> String {{ "<second>\\(second)</second>" }}
    static func buildArray(_ parts: [String]) -> String {{ parts.joined(separator: "\\n") }}
}}
func _ffl_p9_render(_ flag: Bool, items: [String]) -> String {{
    @_FflHTML var body: String {{
        "<root>"
        if flag {{
            "<active/>"
        }} else {{
            "<inactive/>"
        }}
        for item in items {{
            "<item>\\(item)</item>"
        }}
        if items.isEmpty {{
            "<empty/>"
        }}
        "</root>"
    }}
    return body
}}
do {{
    let _ffl_desc  = String(describing: {_bv})
    let _ffl_items = _ffl_desc.split(separator: " ").map(String.init)
    _ = _ffl_p9_render(_ffl_items.isEmpty, items: _ffl_items)
}}
"""

        return [p1, p2, p3, p4, p5, p6, p7, p8, p9]

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        sa = parent_a.content
        sb = parent_b.content

        # 1. Separate Structure
        a_body, a_imports = self._split_imports_and_body(sa)
        b_body, b_imports = self._split_imports_and_body(sb)
        all_imports = sorted(list(set(a_imports + b_imports)))

        # 2. Analyze Variables in A
        a_vars = self._extract_vars(a_body)
        if not a_vars:
            # `let x =` with the initializer on the next line, a tuple
            # pattern, a computed property: the viability gate saw a
            # top-level binding that the extractor cannot type. Donate it
            # untyped rather than making no rename at all.
            a_vars = [(n, "Any") for n in sorted(self._visible_dataflow_names(a_body))]

        # 3. Create Bridge
        # Pick a variable from A to inject into B
        # 4. Rename one of B's names to one of A's. A's declarations are
        # top-level, so the name really is in scope where B's body runs;
        # when the types disagree the child is ill-typed, which still
        # drives Swift's type checker and diagnostics.
        donor_var = None
        donor_type = "Any"
        final_b_body = b_body
        renamed_any = False
        b_first = False
        if a_vars:
            donor_var, donor_type = random.choice(a_vars)
            new_a, final_b_body = self.rename_across(a_body, b_body,
                                                     names_a=[donor_var])
            renamed_any = final_b_body != b_body or new_a != a_body
        else:
            # A has no top-level binding (the ungated 10%): the base rule
            # donates from B into A when B has one -- an edge in the
            # other direction rather than none.
            new_a, final_b_body = self.rename_across(a_body, b_body)
            renamed_any = final_b_body != b_body or new_a != a_body
            if new_a != a_body:
                # The base rename donated from B into A: keep the renamed
                # A (it was discarded before) and emit B first -- a
                # top-level `let` must precede its use in main.swift.
                a_body, b_first = new_a, True
        # After the rename, as in Go: the rename may put a colliding
        # name back, and Swift rejects the redeclaration outright.
        final_b_body, _ = self._dedupe_toplevel(
            a_body, final_b_body, f"b{re.sub(r'[^a-zA-Z0-9]', '', parent_b.id)[:6]}")

        # 5. Pick one bug primitive and append it
        # Use a sentinel var if A contributed no name, so primitives still compile
        prim_var  = donor_var or "_ffl_sentinel"
        prim_type = donor_type
        sentinel_decl = "" if donor_var else "var _ffl_sentinel: Int = 0\n"

        primitives  = self._bug_primitives(prim_var, prim_type)
        chosen_prim = random.choice(primitives)

        # 6. Assemble: Imports -> A -> B -> Primitive
        # A's variables are visible to B because they are top-level.
        final_content = "\n".join(all_imports) + "\n\n"
        if b_first:
            final_content += f"// --- Seed B ---\n{final_b_body}\n"
            final_content += f"// --- Seed A ---\n{a_body}\n"
        else:
            final_content += f"// --- Seed A ---\n{a_body}\n"
            final_content += f"// --- Seed B ---\n{final_b_body}\n"
        final_content += f"{sentinel_decl}"
        final_content += f"// --- Bug Primitive ---\n{chosen_prim}\n"

        return Seed(
            content=final_content,
            metadata={
                "parents": [parent_a.id, parent_b.id],
                "type": "swift",
                # `df_none`: no rename applied (no use site for any
                # candidate) -- the plain combination, reported as such.
                "mode": "df_ab" if renamed_any else "df_none_ab",
                "description": f"Fused {parent_a.id} + {parent_b.id}"
            }
        )


class SwiftStateFusionStrategy(StateFusion, SwiftFusionStrategy):
    _GATE_ON_VISIBLE = False
    """
    State fusion for Swift (core/fusion/state_analysis.py): grafts one seed's
    continuation into the other's state at a profiled most complex state
    (`deinit`/`.close()`, an `as`/`as!`/`as?` cast, a `do`/`catch`
    boundary) instead of SwiftFusionStrategy's single-literal bridge +
    phase-directed bug primitive. Complements it rather than replacing it.
    """

    def _state_prepare(self, host: Seed, donor: Seed):
        host_body, host_imports = self._split_imports_and_body(host.content)
        donor_body, donor_imports = self._split_imports_and_body(donor.content)
        donor_body, _ = self._dedupe_toplevel(
            host_body, donor_body, f"d{re.sub(r'[^a-zA-Z0-9]', '', donor.id)[:6]}")
        return host_body, donor_body, sorted(set(host_imports) | set(donor_imports))

    def _state_graft_donor(self, donor_body: str, donor_point) -> str:
        from core.fusion.state_analysis import truncate_to_balanced
        lines = donor_body.splitlines()
        start = (donor_point.line_idx + 1) if donor_point else 0
        return "\n".join(lines[:truncate_to_balanced(donor_body, start, "swift")])


class SwiftDeclarationFusionStrategy(DeclarationFusion, SwiftFusionStrategy):
    _GATE_ON_VISIBLE = False
    """
    Declaration fusion for Swift: injects a donor-declared type/protocol
    into a host type's inheritance/conformance clause
    (`class Foo: Bar, DonorProto { ... }`). Swift resolves top-level
    declarations across the whole file in a first pass before checking
    bodies, so declaration order doesn't matter the way it does in
    PHP/Python — but a class/struct/enum claiming to conform to a
    protocol it doesn't fully implement, or a class trying to inherit
    from a struct/enum/protocol (only classes support superclass
    inheritance), is a pure declare/typecheck-time error, no call needed.
    """

    # `class func` / `class var` are static members, not type headers.
    _SWIFT_TYPE_HEADER_RE = re.compile(
        r'\b(?P<kind>class|struct|enum|protocol)\s+(?!(?:func|var|let|init|subscript)\b)(?P<name>[A-Za-z_]\w*)'
        r'(?:\s*<[^>]*>)?'
        r'(?P<conforms>\s*:\s*[^{]+)?'
        r'\s*\{'
    )

    def _usable_donor_decls(self, code: str, host_has_class: bool):
        """Donor declarations with a legal slot in the host: a non-generic
        protocol, or a non-generic class when the host has a class."""
        out = []
        for m in self._SWIFT_TYPE_HEADER_RE.finditer(code):
            generic = m.group(0).split(m.group('name'), 1)[1].lstrip().startswith('<')
            if generic:
                continue
            if m.group('kind') == 'protocol':
                # Only protocols whose every requirement can be stubbed
                # (no associatedtype/subscript/where, no inherited
                # protocols): "does not conform" was 16 of 103 conformance
                # children, all of these shapes.
                if self._protocol_stubs(code, m.group('name'), 'struct') is None:
                    continue
                out.append((m.group('kind'), m.group('name'), False))
            elif m.group('kind') == 'class' and host_has_class:
                line_start = code.rfind('\n', 0, m.start()) + 1
                if re.search(r'\bfinal\b', code[line_start:m.start()]):
                    continue              # "inheritance from a final class"
                out.append((m.group('kind'), m.group('name'), False))
        return out

    _SWIFT_STORED_RE = re.compile(r'(?m)^[ \t]*(?:(?:public|private|internal|fileprivate|final|static|lazy|weak|unowned)\s+)*(?:var|let)\s+[A-Za-z_]\w*\s*:\s*[^=\n{]+$')
    _SWIFT_INIT_PARAM_RE = re.compile(r'\binit\s*[?!]?\s*\(\s*[^)\s]')   # `init?(coder:)` too
    _SWIFT_CASE_RE = re.compile(r'(?m)^[ \t]*case\s+([A-Za-z_]\w*)\s*(?:,|$|//)')

    def _instance_donor_decls(self, code: str):
        """(kind, name, expression) for donor types a host can hold a value
        of without knowing more: a non-generic struct/class whose stored
        properties all have defaults and that declares no parameterised
        `init`, or an enum with a payload-free case."""
        out = []
        for m in self._SWIFT_TYPE_HEADER_RE.finditer(code):
            kind, name = m.group('kind'), m.group('name')
            if kind == 'protocol' or m.group(0).split(name, 1)[1].lstrip().startswith('<'):
                continue
            # Top-level only: a type nested in another type or extension
            # is not in scope at the top level ("cannot find X in scope").
            line_start = code.rfind('\n', 0, m.start()) + 1
            if code[line_start:m.start()].strip() not in ('', 'public', 'private', 'internal', 'fileprivate', 'final', 'public final', 'open', 'indirect'):
                continue
            if code[line_start:m.start()] and code[line_start] in ' \t':
                continue
            body_start = m.end()
            depth, i = 1, body_start
            while i < len(code) and depth:
                depth += (code[i] == '{') - (code[i] == '}')
                i += 1
            body = code[body_start:i - 1]
            if kind == 'enum':
                cm = self._SWIFT_CASE_RE.search(body)
                if cm:
                    out.append((kind, name, f"{name}.{cm.group(1)}"))
                continue
            if self._SWIFT_STORED_RE.search(body) or self._SWIFT_INIT_PARAM_RE.search(body):
                continue
            if re.search(r'(?m)^[ \t]*(?:required\s+)?init\s*\(\s*\)', body) or True:
                out.append((kind, name, f"{name}()"))
        return out

    def _inject_instance(self, code: str, donor_expr: str):
        """Host without a type to hang a conformance on: a top-level value
        of the donor's type, used once (single-file compilation treats the
        file as main.swift, so top-level statements are legal)."""
        stmt = f"let fflObj = {donor_expr}  {self._tag('declaration')}\n_ = fflObj\n"
        return code.rstrip("\n") + "\n\n" + stmt, True

    def _direction_viable(self, host: Seed, donor: Seed) -> bool:
        h, d = host.content or "", donor.content or ""
        if not self._SWIFT_TYPE_HEADER_RE.search(d):
            return False
        has_class = any(m.group('kind') == 'class' for m in self._SWIFT_TYPE_HEADER_RE.finditer(h))
        if self._SWIFT_TYPE_HEADER_RE.search(h) and self._usable_donor_decls(d, has_class):
            return True
        return bool(self._instance_donor_decls(d))

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """The donor declares a type; the host either has a type with a
        legal slot for it (protocol conformance, class inheritance) or
        can hold a value of a donor type (struct/class with defaulted
        stored properties, enum with a payload-free case). The slot-only
        gate left 70 of 300 pairs viable."""
        return self._direction_viable(parent_a, parent_b) or self._direction_viable(parent_b, parent_a)

    _SWIFT_REQ_FUNC_RE = re.compile(r'^[ \t]*((?:(?:static|mutating|class)\s+)*func\s+[A-Za-z_]\w*\s*(?:<[^>\n]*>)?\s*\([^)\n]*\)(?:\s*(?:async|throws|rethrows))*(?:\s*->\s*[^{\n]+?)?)\s*$', re.M)
    _SWIFT_REQ_VAR_RE = re.compile(r'^[ \t]*((?:static\s+)?var\s+[A-Za-z_]\w*\s*:\s*[^{\n]+?)\s*\{\s*get(\s+set)?\s*\}\s*$', re.M)
    _SWIFT_REQ_INIT_RE = re.compile(r'^[ \t]*(init\s*\([^)\n]*\))\s*$', re.M)

    def _protocol_stubs(self, donor_body: str, proto_name: str, host_kind: str):
        """Member stubs satisfying every requirement of `protocol
        proto_name` in `donor_body`, or None when a requirement is of a
        kind not stubbed here (associatedtype, subscript, a where clause).
        A conformance without them was "type X does not conform to
        protocol Y", 16 of 168 chained declaration failures."""
        pm = re.search(r'(?m)^[ \t]*(?:public\s+)?protocol\s+' + re.escape(proto_name) + r'\b([^{\n]*)\{', donor_body)
        if not pm or 'where' in pm.group(1):
            return None
        # Inherited protocols bring requirements this scan cannot see
        # (`protocol Composed: A, B`); layout constraints are fine.
        parents = [x.strip() for x in pm.group(1).lstrip(': ').split(',') if x.strip()]
        if any(x not in ('AnyObject', 'Sendable', 'class') for x in parents):
            return None
        depth, i = 1, pm.end()
        while i < len(donor_body) and depth:
            depth += (donor_body[i] == '{') - (donor_body[i] == '}')
            i += 1
        body = donor_body[pm.end():i - 1]
        stubs = []
        for line in body.splitlines():
            st = line.strip()
            if not st or st.startswith('//'):
                continue
            fm = self._SWIFT_REQ_FUNC_RE.match(line)
            vm = self._SWIFT_REQ_VAR_RE.match(line)
            im = self._SWIFT_REQ_INIT_RE.match(line)
            if fm:
                stubs.append(f"    {fm.group(1)} {{ fatalError() }}")
            elif vm:
                if vm.group(2):
                    stubs.append(f"    {vm.group(1)} {{ get {{ fatalError() }} set {{}} }}")
                else:
                    stubs.append(f"    {vm.group(1)} {{ fatalError() }}")
            elif im:
                kw = "required " if host_kind == 'class' else ""
                stubs.append(f"    {kw}{im.group(1)} {{ fatalError() }}")
            else:
                return None
        return stubs

    def _inject_conformance(self, code: str, donor_name: str, donor_body: str = ""):
        matches = list(self._SWIFT_TYPE_HEADER_RE.finditer(code))
        if not matches:
            return code, False
        m = random.choice(matches)
        brace_pos = m.end() - 1
        if m.group('conforms'):
            new_code = code[:brace_pos].rstrip() + f", {donor_name} " + code[brace_pos:]
        else:
            new_code = code[:brace_pos].rstrip() + f": {donor_name} " + code[brace_pos:]
        stubs = self._protocol_stubs(donor_body, donor_name, m.group('kind')) if donor_body else None
        if stubs:
            # Only members the host does not already declare.
            hb = new_code.find('{', m.start())
            depth, j = 1, hb + 1
            while j < len(new_code) and depth:
                depth += (new_code[j] == '{') - (new_code[j] == '}')
                j += 1
            host_members = set(re.findall(r'\b(?:func|var|let)\s+([A-Za-z_]\w*)', new_code[hb:j]))
            keep = [st for st in stubs
                    if not (re.search(r'\b(?:func|var)\s+([A-Za-z_]\w*)', st) and
                            re.search(r'\b(?:func|var)\s+([A-Za-z_]\w*)', st).group(1) in host_members)]
            if keep:
                new_code = new_code[:j - 1] + "\n" + "\n".join(keep) + "\n" + new_code[j - 1:]
        new_code = self._tag_after(new_code, m.start(), 'declaration')
        return new_code, True

    def _inject_superclass(self, code: str, donor_name: str, donor_body: str = ""):
        """`class Host: DonorClass` — the superclass must come first in
        the inheritance clause, on a class that has none yet. A host
        method that shares its name with a donor method gets `override`
        ("overriding declaration requires an 'override' keyword", 8 of
        87 chained declaration failures)."""
        # A host class whose clause already starts with a class (one
        # declared in either seed, or NSObject) has its superclass slot
        # taken: "multiple inheritance from classes".
        known_classes = {mm.group('name') for mm in self._SWIFT_TYPE_HEADER_RE.finditer(code + "\n" + (donor_body or ""))
                         if mm.group('kind') == 'class'} | {'NSObject'}
        matches = [m for m in self._SWIFT_TYPE_HEADER_RE.finditer(code)
                   if m.group('kind') == 'class'
                   and not (m.group('conforms')
                            and re.sub(r'^[:\s]+', '', m.group('conforms')).split(',')[0].strip() in known_classes)]
        if not matches:
            return code, False
        m = random.choice(matches)
        if m.group('conforms'):
            at = m.start('conforms')
            new_code = code[:at] + f": {donor_name}," + code[at:].lstrip()[1:]  # replace leading ':'
        else:
            brace_pos = m.end() - 1
            new_code = code[:brace_pos].rstrip() + f": {donor_name} " + code[brace_pos:]
        donor_funcs = set()
        dm = re.search(r'(?m)^[ \t]*(?:(?:final|public|open|internal)\s+)*class\s+' + re.escape(donor_name) + r'\b[^{]*\{', donor_body or "")
        if dm:
            depth, i = 1, dm.end()
            while i < len(donor_body) and depth:
                depth += (donor_body[i] == '{') - (donor_body[i] == '}')
                i += 1
            donor_funcs = set(re.findall(r'\bfunc\s+([A-Za-z_]\w*)\s*\(', donor_body[dm.end():i]))
            donor_has_init0 = bool(re.search(r'(?m)^[ \t]*(?:(?:public|required|convenience|internal)\s+)*init\s*\(\s*\)', donor_body[dm.end():i]))
        else:
            donor_has_init0 = False
        if donor_has_init0:
            # A host `init()` now overrides the inherited one.
            hb = new_code.find('{', m.start())
            depth, j = 1, hb + 1
            while j < len(new_code) and depth:
                depth += (new_code[j] == '{') - (new_code[j] == '}')
                j += 1
            body = re.sub(r'(?m)^([ \t]*(?:(?:public|private|internal|fileprivate|required)\s+)*)(?!override\b)((?:convenience\s+)?init\s*\(\s*\))',
                          r'\1override \2', new_code[hb:j])
            new_code = new_code[:hb] + body + new_code[j:]
        if donor_funcs:
            # only inside the host class's own body
            hb = new_code.find('{', m.start())
            depth, j = 1, hb + 1
            while j < len(new_code) and depth:
                depth += (new_code[j] == '{') - (new_code[j] == '}')
                j += 1
            body = new_code[hb:j]
            body = re.sub(r'(?m)^([ \t]*(?:(?:public|private|internal|fileprivate|final)\s+)*)(?!override\b)((?:static\s+|class\s+)?func\s+(' + '|'.join(map(re.escape, donor_funcs)) + r')\s*\()',
                          r'\1override \2', body)
            new_code = new_code[:hb] + body + new_code[j:]
        return self._tag_after(new_code, m.start(), 'declaration'), True

    def _build_declaration_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
        host_src, donor_src = host.content, donor.content
        host_body, host_imports = self._split_imports_and_body(host_src)
        donor_body, donor_imports = self._split_imports_and_body(donor_src)
        all_imports = sorted(set(host_imports) | set(donor_imports))
        donor_body, _ = self._dedupe_toplevel(
            host_body, donor_body, f"d{re.sub(r'[^a-zA-Z0-9]', '', donor.id)[:6]}")

        # Kind-aware slot: a protocol goes into a conformance list, a
        # class becomes a superclass; a struct/enum has no legal slot and
        # is only drawn on the 20% mismatch path. Measured with kind
        # ignored: "inheritance from non-protocol type" was 25-35% of
        # declaration-fusion failures and 9 of 106 viable pairs compiled.
        donor_decls = [(m.group('kind'), m.group('name'), bool(m.group(0).split(m.group('name'), 1)[1].lstrip().startswith('<')))
                       for m in self._SWIFT_TYPE_HEADER_RE.finditer(donor_body)]
        host_has_class = any(m.group('kind') == 'class'
                             for m in self._SWIFT_TYPE_HEADER_RE.finditer(host_body))
        fused_host, applied = host_body, False
        if donor_decls:
            donor_kind, donor_name, _generic = random.choice(donor_decls)
            # 10% (was 20%) of draws keep a kind-mismatched donor: in chained
            # mode the draw happens per step, and "inheritance from
            # non-protocol type" was 49 of 168 chained declaration failures.
            strict = random.random() < 0.9
            if strict:
                # A protocol fits any host; a class only a class host
                # without a superclass; a generic donor needs arguments
                # the host does not have ("requires arguments in <...>").
                usable = self._usable_donor_decls(donor_body, host_has_class)
                if usable:
                    donor_kind, donor_name, _generic = random.choice(usable)
                else:
                    # No protocol and no class for a class host: a
                    # struct/enum in a conformance list is "inheritance
                    # from non-protocol type" by construction (20 of 103
                    # conformance children); the instance mode below has
                    # a slot for it.
                    donor_kind = None
            if donor_kind == 'class' and host_has_class:
                fused_host, applied = self._inject_superclass(host_body, donor_name, donor_body)
                if not applied and strict:
                    # Every host class already has a superclass: a class
                    # in a struct's conformance list fails the same way.
                    protos = [d for d in self._usable_donor_decls(donor_body, False)]
                    if protos:
                        donor_kind, donor_name, _generic = random.choice(protos)
                    else:
                        donor_kind = None
            if donor_kind and not applied and self._SWIFT_TYPE_HEADER_RE.search(host_body):
                fused_host, applied = self._inject_conformance(host_body, donor_name, donor_body)
        mode_name = 'conformance'
        if not applied:
            inst = self._instance_donor_decls(donor_body)
            if inst:
                _k, _n, expr = random.choice(inst)
                fused_host, applied = self._inject_instance(host_body, expr)
                mode_name = 'instance'

        final_content = "\n".join(all_imports) + "\n\n" + donor_body + "\n" + fused_host

        return Seed(content=final_content, metadata={
            "parents": [host.id, donor.id],
            "type": "swift",
            "mode": f"decl_{mode_name if applied else 'none'}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({direction})",
        })
