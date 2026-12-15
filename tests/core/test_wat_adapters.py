"""
Tests for the WebAssembly text family: core/syntax/wat.py (the module model
the three WAT strategies fuse on), the wabt / WasmEdge / WAMR drivers'
oracle, and the registry wiring that makes `--project wabt|wasmedge|wamr`
reach all of it.

CI has no wabt build. Everything above the `needs_wabt` marker is pure
Python and runs everywhere; the round-trip and fusion-validity tests at the
bottom need wat2wasm/wasm2wat and skip without them (they run locally once
`projects/wabt/setup.py` has built wabt, or with FFL_WABT_BIN set).
"""

import importlib.util
import os
import random
import shutil
import sys
from unittest import mock

import pytest
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from core.syntax import wat as wat  # noqa: E402
from core.fusion import (Seed, STRATEGY_REGISTRY, WATDeclarationFusionStrategy,  # noqa: E402
                         WATFusionStrategy, WATStateFusionStrategy, get_strategies)

PROJECTS = ("wabt", "wasmedge", "wamr")


def _load_driver(project):
    """The project's driver class and an instance that skipped __init__
    (which resolves engine binaries that CI does not have)."""
    path = os.path.join(ROOT, "projects", project, "driver.py")
    name = f"ffl_test_{project}_driver"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    cls = {"wabt": "WabtDriver", "wasmedge": "WasmEdgeDriver", "wamr": "WAMRDriver"}[project]
    inst = getattr(mod, cls).__new__(getattr(mod, cls))
    # the real config: its crash_patterns are half of the oracle
    with open(os.path.join(ROOT, "projects", project, "config.yaml")) as f:
        inst.config = yaml.safe_load(f)
    return mod, inst


# Canonical text as `canonicalize` emits it (wasm2wat --generate-names, the
# import lowered to a definition, `_start` synthesised). Frozen here so the
# model tests do not need wabt.
HOST = """(module
  (type $t0 (func (param i32) (result i32)))
  (type $t1 (func (result i32)))
  (func $env.h (type $t0) (param $ffl.p0 i32) (result i32)
    i32.const 0)
  (func $f (type $t1) (result i32)
    (local $l0 i32)
    i32.const 2
    local.set $l0
    local.get $l0
    call $env.h)
  (func $g (type $t0) (param $p0 i32) (result i32)
    local.get $p0)
  (memory $M0 1)
  (global $g0 (mut i32) (i32.const 7))
  (export "f" (func $f))
  (export "g" (func $g))
  (func $ffl_start
    call $f
    drop)
  (export "_start" (func $ffl_start)))
"""

DONOR = """(module
  (type $t0 (func (param i32) (result i32)))
  (func $f (type $t0) (param $p0 i32) (result i32)
    local.get $p0
    i32.const 1
    i32.add)
  (memory $M0 1)
  (export "f" (func $f))
  (func $ffl_start
    i32.const 3
    call $f
    drop)
  (export "_start" (func $ffl_start)))
"""


# ---------------------------------------------------------------------------
# s-expression scanning
# ---------------------------------------------------------------------------

def test_matching_paren_skips_strings_and_comments():
    s = '(data "(((" (; ) ;) ;; )\n "x")'
    assert wat.matching_paren(s, 0) == len(s) - 1


def test_top_level_forms_are_the_module_fields():
    module, = wat.top_level_forms(HOST)
    inner = module[1:-1].split(None, 1)[1]
    kinds = [f.split()[0].lstrip("(") for f in wat.top_level_forms(inner)]
    assert kinds.count("func") == 4 and kinds.count("export") == 3
    assert "memory" in kinds and "global" in kinds


def test_rename_ids_leaves_strings_and_comments_alone():
    src = '(export "$f" (func $f)) ;; $f\n(call $f) (call $fg)'
    out = wat.rename_ids(src, {"$f": "$f.d"})
    assert out == '(export "$f" (func $f.d)) ;; $f\n(call $f.d) (call $fg)'


def test_suffix_id_keeps_quoted_ids_quoted():
    assert wat.suffix_id("$f", ".d") == "$f.d"
    assert wat.suffix_id('$"a b"', ".d") == '$"a b.d"'


# ---------------------------------------------------------------------------
# the module model
# ---------------------------------------------------------------------------

def test_parse_module_finds_functions_exports_and_entry():
    mod = wat.parse_module(HOST)
    assert [f.name for f in mod.funcs()] == ["$env.h", "$f", "$g", "$ffl_start"]
    assert mod.exports()["g"] == ("func", "$g")
    assert mod.entry().name == "$ffl_start"
    f = mod.func("$f")
    assert f.locals == [("$l0", "i32")] and f.results == ["i32"]
    assert mod.func("$g").params == [("$p0", "i32")]


def test_render_round_trips_the_parse():
    mod = wat.parse_module(HOST)
    again = wat.parse_module(mod.render())
    assert [f.name for f in again.funcs()] == [f.name for f in mod.funcs()]
    assert again.func("$f").body == mod.func("$f").body


def test_func_render_does_not_let_a_line_comment_eat_the_paren():
    """A strategy tags the lines it inserts with `;; ffl:...`. On the last
    line of a body that comment used to swallow the function's `)`."""
    fn = wat.parse_module(HOST).func("$g")
    fn.body[-1] = fn.body[-1] + "  ;; ffl:tag"
    text = fn.render()
    assert text.rstrip().endswith(")")
    assert text.splitlines()[-1].split(";;")[0].count(")") == 1


def test_lower_imports_turns_a_func_import_into_a_definition():
    src = """(module
  (type $t0 (func (param i32 f64) (result i64)))
  (import "env" "h" (func $h (type $t0)))
  (func $f (type $t0) (param $p0 i32) (param $p1 f64) (result i64)
    local.get $p0
    local.get $p1
    call $h))
"""
    mod = wat.parse_module(src)
    assert wat.lower_imports(mod)
    assert not mod.of("import")
    h = mod.func("$h")
    assert h.params == [("$ffl.p0", "i32"), ("$ffl.p1", "f64")]
    assert h.results == ["i64"] and h.body == ["i64.const 0"]


def test_ensure_start_calls_zero_parameter_exports_only():
    src = """(module
  (func $a (result i32) i32.const 1)
  (func $b (param $x i32))
  (export "a" (func $a))
  (export "b" (func $b)))
"""
    mod = wat.parse_module(src)
    assert wat.ensure_start(mod)
    entry = mod.entry()
    assert entry.body == ["call $a", "drop"]


def test_ensure_start_moves_an_unusable_start_out_of_the_way():
    src = """(module
  (func $s (param $x i32))
  (func $a)
  (export "_start" (func $s))
  (export "a" (func $a)))
"""
    mod = wat.parse_module(src)
    assert wat.ensure_start(mod)
    assert mod.exports()["_start.orig"] == ("func", "$s")
    assert mod.entry().name != "$s" and mod.entry().body == ["call $a"]


def test_merge_suffixes_the_donor_and_calls_both_entries():
    host, donor = wat.parse_module(HOST), wat.parse_module(DONOR)
    m = wat.merge(host, donor)
    assert m is not None
    names = [f.name for f in m.module.funcs()]
    assert len(names) == len(set(names)), names
    # the donor's `$f` no longer collides with the host's
    assert m.donor_map["$f"] != "$f" and m.donor_map["$f"] in names
    # one shared memory, one `_start`, calling host then donor
    assert len(m.module.of("memory")) == 1
    assert list(m.module.exports()).count("_start") == 1
    body = m.module.entry().body
    assert body == [f"call {m.host_entry}", f"call {m.donor_entry}"]
    # the inputs are untouched
    assert [f.name for f in donor.funcs()] == ["$f", "$ffl_start"]


def test_merge_entry_host_keeps_only_the_host_entry():
    m = wat.merge(wat.parse_module(HOST), wat.parse_module(DONOR), entry="host")
    assert m.module.entry().body == [f"call {m.host_entry}"]


def test_merge_refuses_incompatible_memories():
    shared = DONOR.replace("(memory $M0 1)", "(memory $M0 1 2 shared)")
    assert not wat.memories_compatible(wat.parse_module(HOST), wat.parse_module(shared))
    assert wat.merge(wat.parse_module(HOST), wat.parse_module(shared)) is None


def test_tail_calls_become_block_exits():
    body = ["local.get $p0", "return_call $f", "return", "return_call_indirect $T0 (type $t0)"]
    assert wat.tail_calls_to_calls(body, "$ffl.ret") == [
        "local.get $p0",
        "call $f", "br $ffl.ret",
        "br $ffl.ret",
        "call_indirect $T0 (type $t0)", "br $ffl.ret",
    ]


@pytest.mark.parametrize("line,expected", [
    ("i64.const -1", "i64"),
    ("local.get $l0", "i32"),
    ("global.get $g0", "f32"),
    ("local.get $unknown", None),
    ("i32.add", None),
    ("f64.const 1  ;; ffl:tag", "f64"),
])
def test_producer_type(line, expected):
    assert wat.producer_type(line, {"$l0": "i32"}, {"$g0": "f32"}) == expected


@pytest.mark.parametrize("t,zero", [
    ("i32", "i32.const 0"), ("f64", "f64.const 0"), ("funcref", "ref.null func"),
])
def test_zero_value(t, zero):
    assert wat.zero_value(t) == zero


# ---------------------------------------------------------------------------
# the oracle: a wasm trap is the module's specified behaviour, not a bug
# ---------------------------------------------------------------------------

ASAN = """=================================================================
==1==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x6020 at pc 0x55
    #0 0x55 in __asan_memcpy /src/compiler-rt/lib/asan/asan_interceptors.cpp:22:3
    #1 0x56 in wasm_loader_find_block_addr /w/core/iwasm/interpreter/wasm_loader.c:7619:13
    #2 0x57 in wasm_interp_call_func_bytecode /w/core/iwasm/interpreter/wasm_interp_classic.c:1500:5
SUMMARY: AddressSanitizer: heap-buffer-overflow
"""


@pytest.mark.parametrize("project", PROJECTS)
def test_asan_signature_names_the_first_frame_in_the_target(project):
    _, d = _load_driver(project)
    assert d._check_crash("", ASAN, 1)
    assert d.extract_crash_signature("", ASAN, 1) == \
        "heap-buffer-overflow in wasm_loader_find_block_addr wasm_loader.c:7619"


def test_cxx_frames_with_argument_lists_are_parsed():
    _, d = _load_driver("wabt")
    text = ("==1==ERROR: AddressSanitizer: SEGV on unknown address\n"
            "    #0 0x5 in wabt::(anonymous namespace)::Foo::Bar(wabt::Expr const&, int) "
            "/w/src/ir-util.cc:167:9\n")
    assert d.extract_crash_signature("", text, -11) == \
        "SEGV in wabt::(anonymous namespace)::Foo::Bar ir-util.cc:167"


def test_ubsan_signature_ignores_the_values():
    _, d = _load_driver("wamr")
    a = "/w/core/iwasm/fast-jit/jit_ir.c:700:22: runtime error: -1.4e+09 is outside the range of representable values of type 'unsigned int'\n"
    b = a.replace("-1.4e+09", "5e+10")
    sa = d.extract_crash_signature("", a, 1)
    assert sa == d.extract_crash_signature("", b, 1)
    assert sa.startswith("UBSan jit_ir.c:700:")


def test_wamr_bh_assert_is_a_crash_with_its_condition():
    _, d = _load_driver("wamr")
    text = "ASSERTION FAILED: frame_csp < frame->csp_boundary, at file /w/wasm_interp_classic.c, line 2126\n"
    assert d._check_crash("", text, -6)
    assert d.extract_crash_signature("", text, -6).startswith(
        "assertion frame_csp < frame->csp_boundary")


@pytest.mark.parametrize("rc,name", [(-11, "SIGSEGV"), (139, "SIGSEGV"), (-8, "SIGFPE")])
def test_death_by_signal_is_a_crash(rc, name):
    _, d = _load_driver("wabt")
    assert d._check_crash("", "", rc)
    assert d.extract_crash_signature("", "", rc) == name


def test_wasmedge_trap_exit_134_is_not_a_crash():
    """WasmEdge exits 128+SIGABRT on every trap; read as death by signal,
    every assert_trap seed was a 'crash'."""
    _, d = _load_driver("wasmedge")
    err = "[2026-12-01 10:00:00.000] [error] execution failed: unreachable, Code: 0x89\n"
    assert not d._check_crash("", err, 134)
    assert d._trapped("", err)


def test_wasmedge_134_with_a_sanitizer_report_is_still_a_crash():
    _, d = _load_driver("wasmedge")
    err = "[error] execution failed: unreachable\n" + ASAN
    assert d._check_crash("", err, 134)


def test_wamr_exception_is_a_trap_not_a_crash():
    _, d = _load_driver("wamr")
    out = "Exception: out of bounds memory access\n"
    assert not d._check_crash(out, "", 1)
    assert d._trapped(out, "")


def test_harness_memory_exhaustion_is_not_a_crash():
    _, d = _load_driver("wabt")
    err = "==1==ERROR: AddressSanitizer: hard rss limit exhausted (4096Mb vs 4100Mb)\n"
    assert not d._check_crash("", err, 1)


def test_frontend_rejection_is_neither_crash_nor_trap():
    _, d = _load_driver("wamr")
    out = "FRONTEND-REJECTED\nException: unreachable\n"
    assert not d._check_crash(out, "", 1)
    assert not d._trapped(out, "")


@pytest.mark.parametrize("project", ["wasmedge", "wamr"])
def test_execute_reports_a_trap_as_a_run(project, tmp_path):
    """The corpus and the valid rate count a trapping run as rc 0
    (`res.trapped` keeps the distinction). wasm-interp already exits 0 on
    a trap, so wabt has no trap patterns."""
    mod, d = _load_driver(project)
    trap_out = {"wasmedge": "[error] execution failed: unreachable\n",
                "wamr": "Exception: unreachable\n"}[project]
    rc = 134 if project == "wasmedge" else 1
    d.prepare_text = lambda t: t
    d.build_command = lambda seed, workdir, wat_path: ("true", "")
    d._make_workdir = lambda: str(tmp_path)
    d._run_command = lambda cmd, cwd=None: (rc, trap_out, "")
    res = d.execute(Seed(content="(module)", metadata={}))
    assert res.return_code == 0 and res.trapped and not res.crashed


def test_wamr_runs_start_under_another_name():
    """iwasm treats an exported `_start` as a WASI command and refuses it
    without WASI imports; the module is run with `-f ffl_main`."""
    _, d = _load_driver("wamr")
    out = d.prepare_text('(export "_start" (func $ffl_start))')
    assert out == '(export "ffl_main" (func $ffl_start))'


@pytest.mark.parametrize("text,build", [
    ("(func i32.const 1 return_call $f)", {"fast", "jit", "gc"}),
    ("(func v128.const i32x4 0 0 0 0 drop)", {"fast"}),
    ("(type $s (struct (field i32))) (func struct.new $s drop)", {"gc"}),
])
def test_wamr_build_matches_the_seed_features(text, build):
    mod, d = _load_driver("wamr")
    d.iwasm = {b: f"/nonexistent/{b}/iwasm" for b in mod._SUPPORTS}
    with mock.patch.object(mod.os.path, "exists", return_value=True):
        seen = {d._build_for(text) for _ in range(40)}
    assert seen == build


# ---------------------------------------------------------------------------
# registry wiring
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("project", PROJECTS)
def test_registry_gives_every_wat_project_all_three_techniques(project):
    entry = STRATEGY_REGISTRY[project]
    assert entry.project_root == f"projects/{project}"
    for flag, cls in (("dataflow_fusion", WATFusionStrategy),
                      ("state_fusion", WATStateFusionStrategy),
                      ("declaration_fusion", WATDeclarationFusionStrategy)):
        strategies = get_strategies(project, pre_analysis_enabled=True, **{flag: True})
        assert [type(s) for s in strategies] == [cls], (project, flag)


@pytest.mark.parametrize("project", PROJECTS)
def test_get_driver_loads_the_project_driver_not_the_shared_base(project, monkeypatch):
    """core.driver.get_driver instantiates the first BaseDriver subclass
    in name order; the shared base is `_WATDriverBase` so that it sorts
    after the real one. Renaming it to e.g. `WATDriver` silently ran every
    seed through the base, whose build_command raises."""
    from core import driver as core_driver
    mod, d = _load_driver(project)
    monkeypatch.chdir(ROOT)
    with mock.patch.object(type(d), "__init__", lambda self, config: None):
        got = core_driver.get_driver({"project_name": project})
    assert type(got).__name__ == type(d).__name__


@pytest.mark.parametrize("project", PROJECTS)
def test_strategies_decline_rather_than_raise_without_a_canonical_form(project):
    """Without wabt (CI) or on text wabt rejects, `canonical_module` is
    None and the strategy declines with None, which the orchestrator
    skips. It must not raise."""
    random.seed(4)
    bad = [Seed(content="(module (func $f%d (result i32) i32.const))" % i,
                metadata={"filename": f"s{i}"}) for i in range(2)]
    for flag in ("dataflow_fusion", "state_fusion", "declaration_fusion"):
        for s in get_strategies(project, pre_analysis_enabled=True, **{flag: True}):
            assert s.fuse(*bad) is None
            assert not s.is_viable_pair(*bad)


# ---------------------------------------------------------------------------
# needs wabt
# ---------------------------------------------------------------------------

def _have_wabt():
    return all(os.path.isfile(wat.wabt_tool(t)) or shutil.which(wat.wabt_tool(t))
               for t in ("wat2wasm", "wasm2wat"))


needs_wabt = pytest.mark.skipif(not _have_wabt(), reason="wabt not built (projects/wabt/setup.py)")


def _valid(text):
    data, _ = wat.wat_to_wasm(text)
    return data is not None


SRC_HOST = """(module
  (import "env" "h" (func $h (param i32) (result i32)))
  (memory 1)
  (global $g (mut i32) (i32.const 7))
  (func (export "f") (result i32)
    (local i32)
    i32.const 2
    local.set 0
    local.get 0
    call $h)
  (func (export "g") (param i32) (result i32)
    local.get 0
    i32.const 3
    i32.mul))
"""

SRC_DONOR = """(module
  (memory 1)
  (func $k (param i32) (result i32)
    local.get 0
    i32.load
    local.get 0
    i32.add)
  (func (export "run") (result i32)
    i32.const 8
    call $k
    return))
"""


@needs_wabt
def test_canonicalize_gives_a_valid_module_with_a_start():
    c = wat.canonicalize(SRC_HOST)
    assert c is not None and _valid(c)
    mod = wat.parse_module(c)
    assert not mod.of("import")
    assert mod.entry() is not None and mod.entry().body[0] == "call $f"


@needs_wabt
def test_canonicalize_rejects_invalid_text():
    assert wat.canonicalize("(module (func (result i32)))") is None


@needs_wabt
def test_merge_of_canonical_modules_validates():
    h = wat.canonical_module(SRC_HOST)
    d = wat.canonical_module(SRC_DONOR)
    m = wat.merge(h, d)
    assert _valid(m.module.render()), m.module.render()


@needs_wabt
@pytest.mark.parametrize("project", PROJECTS)
@pytest.mark.parametrize("flag", ["dataflow_fusion", "state_fusion", "declaration_fusion"])
def test_fused_children_validate(project, flag):
    """The strategies construct well-typed children by design (fresh
    globals, block-wrapped splices, signature-matched calls). Some
    children are expected to fail on the seeds' own account, never ours
    on these two plain seeds."""
    random.seed(11)
    a = Seed(content=SRC_HOST, metadata={"filename": "a.wat"})
    b = Seed(content=SRC_DONOR, metadata={"filename": "b.wat"})
    strategy, = get_strategies(project, pre_analysis_enabled=True, **{flag: True})
    assert strategy.is_viable_pair(a, b)
    children = []
    for _ in range(10):
        children += [c for c in strategy.fuse_bidirectional(a, b) if c]
    assert children, "no child at all"
    bad = [c for c in children if not _valid(c.content)]
    assert not bad, f"{len(bad)}/{len(children)} invalid, e.g.:\n{bad[0].content}"
    # the child is a connection of the two, not their concatenation
    assert all(c.metadata["mode"] for c in children)
    assert any(".d" in c.content or "ffl" in c.content for c in children)
