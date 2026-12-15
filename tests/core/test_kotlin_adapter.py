"""
Tests for the Kotlin adapter: the compiler and bytecode oracles, the seed
filter, the launcher, and the file shape Kotlin fusion has to produce.

A Kotlin file has one package clause and its imports before any
declaration; the two halves of a child share that package, so every
top-level name both declare is renamed on one side, `box` included (the
driver's launcher calls `box` and every `box_*`).
"""

import importlib.util
import os
import random
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from core.fusion import Seed, get_strategies  # noqa: E402
from core.fusion.langs.kotlin import (  # noqa: E402
    KotlinDeclarationFusionStrategy, KotlinFusionStrategy, KotlinStateFusionStrategy,
    box_fun, drop_final_return, merge_directives, prepare_pair, split_kt_file, top_decls,
)
from core.fusion.state_analysis import segment_boundaries  # noqa: E402


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, relpath))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


analyzer = _load("ffl_kotlin_analyzer_test", "projects/kotlin/analyzer.py")
setup = _load("ffl_kotlin_setup_test", "projects/kotlin/setup.py")


HOST = '''// WITH_STDLIB
// LANGUAGE: +ContextParameters
package host

import kotlin.test.assertEquals

val counter: Int = 3

class Box(val v: Int)

fun helper(x: Int) = x + counter

fun box(): String {
    val b = Box(helper(1))
    assertEquals(4, b.v)
    return "OK"
}
'''

DONOR = '''// LANGUAGE: -ContextParameters +WhenGuards
package donor

import donor.Box
import kotlin.collections.List

open class Base

class Box(val s: String) : Base()

object Holder { val x = 1 }

fun helper(s: String) = s.length

fun box(): String {
    val v = 2
    val n = helper("ab") + v
    return if (Box("x").s == "x" && n == 4) "OK" else "fail"
}
'''


def _seed(content, sid):
    return Seed(content=content, metadata={}, id=sid)


# -- file shape ---------------------------------------------------------------------

def test_split_reads_directives_package_and_imports():
    u = split_kt_file(HOST)
    assert u.package == "host"
    assert u.directives == ["// WITH_STDLIB", "// LANGUAGE: +ContextParameters"]
    assert u.imports == [("kotlin.test.assertEquals", None)]
    assert u.body.startswith("val counter")


def test_top_decls_finds_names_kinds_and_extensions():
    body = "fun <T> List<T>.second(): T = this[1]\nval Int.twice get() = this * 2\n" \
           "data class P(val x: Int)\nfun interface F { fun f() }\nclass C { fun inner() = 1 }\n"
    decls = {d.name: d for d in top_decls(body)}
    assert decls["second"].extension and decls["twice"].extension
    assert decls["P"].kind == "type" and decls["F"].kind == "type"
    assert "inner" not in decls


def test_collisions_are_renamed_on_one_side_and_donor_package_imports_dropped():
    p = prepare_pair(HOST, DONOR, "bdonor")
    assert set(p.renamed) >= {"Box", "helper", "box"}
    assert "fun box_bdonor()" in p.donor.body
    assert "class Box_bdonor(" in p.donor.body and 'Box_bdonor("x")' in p.donor.body
    # The donor's own package is gone; an import of it would not resolve.
    assert not any("donor." in i for i in p.imports)
    assert "import kotlin.collections.List" in p.imports


def test_member_access_is_not_renamed():
    p = prepare_pair("fun size() = 1\nfun box(): String = \"OK\"\n",
                     "fun size() = 2\nfun box(): String = if (listOf(1).size == 1) \"OK\" else \"f\"\n",
                     "bx")
    assert "listOf(1).size ==" in p.donor.body


def test_language_directives_merge_with_the_host_winning():
    merged = merge_directives(["// LANGUAGE: +A -B"], ["// LANGUAGE: -A +C -D", "// WITH_REFLECT"])
    assert merged[0] == "// LANGUAGE: +A -B +C"
    assert "// WITH_REFLECT" in merged


def test_dataflow_child_keeps_both_boxes_under_the_host_package():
    random.seed(0)
    c = KotlinFusionStrategy(lightweight=True).fuse(_seed(HOST, "host01"), _seed(DONOR, "donor1"))
    text = c.content
    assert text.count("\npackage ") + text.startswith("package ") == 1
    assert re.search(r'^package host$', text, re.M)
    assert re.search(r'^fun box\(\)', text, re.M) and re.search(r'^fun box_b\w+\(\)', text, re.M)


LOCAL_HOST = """fun box(): String {
    val n = 40
    val label = "x"
    if (label != "x") return "fail"
    return "OK"
}
"""

LOCAL_DONOR = """fun box(): String {
    val k = 2
    val m = k + k * k
    return if (m == 6) "OK" else "fail: $m"
}
"""


def test_dataflow_without_top_level_values_reroutes_box_locals():
    # No top-level property on either side: the donor's box body runs
    # after the host's, and its reads of `k` become the host's `n`.
    for s in range(20):
        random.seed(s)
        c = KotlinFusionStrategy(lightweight=True).fuse(_seed(LOCAL_HOST, "host01"), _seed(LOCAL_DONOR, "donor1"))
        assert c.metadata["mode"] == "df_local_ab"
        text = c.content
        assert len(re.findall(r'^fun box\w*\(', text, re.M)) == 1
        assert "val k = 2" in text and re.search(r'val m = .*\bn\b', text)
        assert text.index("val n = 40") < text.index("val m =")
        assert "return \"OK\"\n}" in text and 'if (label != "x") return "fail"' in text


def test_state_child_interleaves_into_the_host_box_only():
    random.seed(1)
    c = KotlinStateFusionStrategy(lightweight=True).fuse(_seed(HOST, "host01"), _seed(DONOR, "donor1"))
    text = c.content
    assert c.metadata["mode"].startswith("state")
    assert len(re.findall(r'^fun box\w*\(', text, re.M)) == 1
    u = split_kt_file(text)
    start, ob, close, block = box_fun(u.body)
    body = u.body[ob:close + 1]
    # Both bodies; the donor's `v` renamed away from nothing it collides
    # with, its `helper` and `Box` following the top-level renames.
    assert "Box(helper(1))" in body and "helper_ddonor1(" in body and "Box_ddonor1(" in body
    assert body.endswith('return "OK"\n}')


def test_drop_final_return_keeps_a_value_statement():
    assert drop_final_return('    f()\n    return "OK"\n').strip() == "f()"
    out = drop_final_return("    f()\n    return {\n        1\n    } or { 2 }\n")
    assert "val _ = {" in out
    # A return inside a nested block is not the final one.
    assert drop_final_return("    if (x) {\n        return \"a\"\n    }\n") .count("return") == 1


def test_expression_box_is_found():
    bf = box_fun('fun box() = if (f()) "OK" else "fail"\n\nfun f() = true\n')
    assert bf is not None and bf[3] is False


def test_declaration_child_uses_a_donor_type():
    random.seed(2)
    c = KotlinDeclarationFusionStrategy(lightweight=True).fuse(_seed(HOST, "host01"), _seed(DONOR, "donor1"))
    assert c.metadata["donated_type"] is not None
    assert "declaration fusion" in c.content


def test_constructor_arguments_are_synthesised_for_simple_types():
    args = KotlinDeclarationFusionStrategy._ctor_args
    assert args("(val x: Int, s: String?, l: List<Int>)") == "0, null, emptyList()"
    assert args("(x: Int, y: Int = 2)") == "0"
    assert args("(f: (Int) -> Unit)") is None


def test_registry_has_kotlin():
    assert get_strategies("kotlin")


def test_segment_rule_keeps_chained_calls_and_headers_together():
    body = "val x = listOf(1)\n    .map { it + 1 }\nif (x.isEmpty())\n    println()\nval y = 1\n"
    cuts = segment_boundaries(body, "kotlin")
    assert 0 not in cuts          # before `.map`
    assert 2 not in cuts          # after `if (...)`, its body on the next line


# -- oracles ------------------------------------------------------------------------

INTERNAL = """exception: java.lang.IllegalStateException: Unexpected IR element: CALL 'x_bab12cd'
\tat org.jetbrains.kotlin.utils.exceptions.KotlinExceptionWithAttachments.<init>(Foo.kt:1)
\tat org.jetbrains.kotlin.backend.jvm.lower.SomeLowering.visitCall(SomeLowering.kt:42)
\tat org.jetbrains.kotlin.backend.common.Phase.invoke(Phase.kt:9)
"""


def test_internal_error_is_a_bug_named_by_exception_and_frame():
    v = analyzer.classify_compile(INTERNAL, 2)
    assert v["is_bug"]
    assert v["signature"].startswith("KOTLINC: IllegalStateException at SomeLowering.visitCall")
    assert "<id>" in v["signature"]


def test_backend_root_cause_is_used_when_present():
    out = ("error: Backend Internal error: Exception during IR lowering\nFile being compiled: t.kt\n"
           "The root cause java.lang.AssertionError was thrown at: "
           "org.jetbrains.kotlin.codegen.inline.MethodInliner.doInline(MethodInliner.kt:120): boom\n")
    v = analyzer.classify_compile(out, 2)
    assert v["is_bug"] and "AssertionError at MethodInliner.doInline" in v["signature"]


def test_resource_exhaustion_and_rejections_are_not_bugs():
    assert not analyzer.classify_compile("exception: java.lang.StackOverflowError\n", 2)["is_bug"]
    assert not analyzer.classify_compile("t.kt:1:1: error: unresolved reference 'x'.\n", 1)["is_bug"]
    assert analyzer.classify_compile("", 1)["kind"] == "rejected"


def test_ir_validation_failure_is_a_bug():
    v = analyzer.classify_compile("error: [IR VALIDATION] JvmIrValidationBeforeLoweringPhase: "
                                  "Duplicate IR node: FUN name:foo\n", 1)
    assert v["is_bug"] and v["signature"].startswith("KOTLINC-IR-VALIDATION:")


def test_bytecode_linkage_errors_are_bugs():
    v = analyzer.classify_run("java.lang.VerifyError: Bad type on operand stack\n", 0)
    assert v["is_bug"] and v["signature"].startswith("KOTLIN-BYTECODE: VerifyError")
    assert not analyzer.classify_run("FFL-RESULT box ret=fail\nFFL-DONE\n", 0)["is_bug"]
    assert not analyzer.classify_run(
        "java.lang.NoSuchMethodError: 'void kotlin.collections.CollectionsKt.newApi()'", 0)["is_bug"]


def test_differential_compares_box_results():
    ref = "FFL-RESULT box ret=OK\nFFL-RESULT box_b12 ret=A@1f2e3d\nFFL-DONE\n"
    same = "FFL-RESULT box ret=OK\nFFL-RESULT box_b12 ret=A@99aa77\nFFL-DONE\n"
    diff = "FFL-RESULT box ret=fail\nFFL-RESULT box_b12 ret=A@99aa77\nFFL-DONE\n"
    assert analyzer.compare_runs(ref, same) is None
    lam_a = "FFL-RESULT box ret=TKt$$Lambda/0x00007f6978001c08@6996db8\nFFL-DONE\n"
    lam_b = "FFL-RESULT box ret=TKt$$Lambda/0x00007fb7e8001c08@12ab34\nFFL-DONE\n"
    assert analyzer.compare_runs(lam_a, lam_b) is None
    d = analyzer.compare_runs(ref, diff)
    assert d and d["signature"] == "KOTLIN-DIFF: ret vs ret"
    d = analyzer.compare_runs(ref, "FFL-RESULT box exc=java.lang.NullPointerException\nFFL-RESULT box_b12 ret=A@1\nFFL-DONE\n")
    assert d["signature"] == "KOTLIN-DIFF: ret vs NullPointerException"


# -- seeds and launcher ----------------------------------------------------------------

def test_seed_filter():
    ok = "// WITH_STDLIB\nfun box(): String = \"OK\"\n"
    assert setup.seed_skip_reason(ok) is None
    assert setup.seed_skip_reason("// FILE: a.kt\n" + ok) == "multi-file"
    assert setup.seed_skip_reason("// TARGET_BACKEND: JS\n" + ok) == "not run on the JVM"
    assert setup.seed_skip_reason("// IGNORE_BACKEND: JVM_IR\n" + ok) == "not run on the JVM"
    assert setup.seed_skip_reason("// WITH_COROUTINES\n" + ok) == "unsupported directive"
    assert "@JvmInline" in setup.prepare_seed("OPTIONAL_JVM_INLINE_ANNOTATION\nvalue class V(val x: Int)\n")


def test_launcher_calls_every_public_box():
    driver = _load("ffl_kotlin_driver_test", "projects/kotlin/driver.py")
    src, pkg, boxes = driver.launcher_source(
        "package a.b\nfun box(): String = \"OK\"\nfun box_bx1(): String = \"OK\"\nprivate fun box_d2() = \"x\"\n")
    assert pkg == "a.b" and boxes == ["box", "box_bx1"]
    assert '@file:JvmName("FflLauncher")' in src and "package a.b" in src
