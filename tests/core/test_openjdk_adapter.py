"""
Tests for the OpenJDK adapter: the crash oracle, the jtreg tag reader,
and the compilation-unit rules Java fusion has to respect.

Java's structure is rigid in the way Go's is: one `package` clause, one
import list, and statements only inside methods. Concatenating two seeds
fails in javac's parser, so these tests pin the shape every strategy
must produce: one package, one entry `main`, the donor's types nested
as static members of the host's main class.
"""

import importlib.util
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from core.fusion import Seed, get_strategies  # noqa: E402
from core.fusion.langs.java import (  # noqa: E402
    JavaDeclarationFusionStrategy, JavaFusionStrategy, JavaStateFusionStrategy,
    find_main, local_names, main_type, merge_imports, nest_type_text, rename_code_ident,
    split_java_file,
)


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, relpath))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


analyzer = _load("ffl_openjdk_analyzer_test", "projects/openjdk/analyzer.py")


# ---------------------------------------------------------------------------
# The oracle
# ---------------------------------------------------------------------------

ASSERT = """#
# A fatal error has been detected by the Java Runtime Environment:
#
#  Internal Error (/home/fuzz/jdk-src/src/hotspot/share/opto/loopnode.cpp:2345), pid=4242, tid=4243
#  assert(is_valid()) failed: must be valid 0x00007f1234567890
#
# JRE version: OpenJDK Runtime Environment (29.0) (fastdebug build 29-internal)
# Problematic frame:
# V  [libjvm.so+0x1a2b3c]  PhaseIdealLoop::build_loop_late_post_work(Node*, bool)+0x5c
#
"""

SIGNAL = """#
# A fatal error has been detected by the Java Runtime Environment:
#
#  SIGSEGV (0xb) at pc=0x00007f3c2d1e0c41, pid=99, tid=100
#
# JRE version: OpenJDK Runtime Environment (29.0) (fastdebug build 29-internal)
# Problematic frame:
# V  [libjvm.so+0x9f1c41]  ConnectionGraph::split_unique_types(GrowableArray<Node*>&)+0x31
#
"""

JAVAC = """An exception has occurred in the compiler (29-internal). Please file a bug ...
java.lang.NullPointerException: Cannot invoke "com.sun.tools.javac.code.Type.isErroneous()" because "t" is null
\tat jdk.compiler/com.sun.tools.javac.comp.Attr.visitSelect(Attr.java:4512)
\tat jdk.compiler/com.sun.tools.javac.tree.JCTree$JCFieldAccess.accept(JCTree.java:2581)
"""


def test_hotspot_assert_is_a_bug_named_by_file_line_and_message():
    v = analyzer.classify(ASSERT)
    assert v["is_bug"] and v["kind"] == "assert"
    assert v["signature"].startswith("HOTSPOT: share/opto/loopnode.cpp:2345 assert(is_valid()) failed")
    assert "0x00007f" not in v["signature"]


def test_signal_is_named_by_the_problematic_frame():
    v = analyzer.classify(SIGNAL)
    assert v["is_bug"] and v["kind"] == "signal"
    assert v["signature"] == "HOTSPOT: SIGSEGV in V ConnectionGraph::split_unique_types"


def test_signal_in_a_program_using_unsafe_is_not_a_bug():
    assert not analyzer.classify(SIGNAL, {"uses_unsafe": True})["is_bug"]


def test_heap_check_in_a_program_using_unsafe_is_not_a_bug():
    gc = ASSERT.replace("share/opto/loopnode.cpp:2345", "share/gc/shenandoah/shenandoahBarrierSet.cpp:206") \
               .replace("assert(is_valid()) failed: must be valid 0x00007f1234567890",
                        "Error: Shenandoah assert_correct failed; Object should be in active region area")
    assert analyzer.classify(gc)["is_bug"]
    assert not analyzer.classify(gc, {"uses_unsafe": True})["is_bug"]
    bounds = ASSERT.replace("share/opto/loopnode.cpp:2345", "share/prims/unsafe.cpp:135") \
                   .replace("assert(is_valid()) failed: must be valid 0x00007f1234567890",
                            "assert(byte_offset < p_size) failed: Unsafe access: offset 24 > object's size 16")
    assert not analyzer.classify(bounds, {"uses_unsafe": True})["is_bug"]
    # Any check under an Unsafe entry point: an alignment assert while
    # decoding what Unsafe_GetReference read at a fused-in offset.
    align = ASSERT.replace("share/opto/loopnode.cpp:2345", "share/oops/compressedOops.inline.hpp:57") \
                  .replace("assert(is_valid()) failed: must be valid 0x00007f1234567890",
                           "assert(is_object_aligned(result)) failed: address not aligned: 0x00000000deadbeef")
    align += "V  [libjvm.so+0x21fd260]  Unsafe_GetReference(JNIEnv_*, _jobject*, _jobject*, long)+0x200\n"
    assert analyzer.classify(align)["is_bug"]
    assert not analyzer.classify(align, {"uses_unsafe": True})["is_bug"]
    # A compiler assert stays a finding.
    assert analyzer.classify(ASSERT, {"uses_unsafe": True})["is_bug"]


def test_javac_crash_is_a_bug_named_by_exception_and_frame():
    v = analyzer.classify(JAVAC)
    assert v["is_bug"] and v["kind"] == "javac"
    assert v["signature"].startswith("JAVAC: NullPointerException:")
    assert v["signature"].endswith("at com.sun.tools.javac.comp.Attr.visitSelect")


@pytest.mark.parametrize("output", [
    "# There is insufficient memory for the Java Runtime Environment to continue.\n"
    "# Native memory allocation (mmap) failed to map 1234 bytes",
    'Exception in thread "main" java.lang.OutOfMemoryError: Java heap space',
    "An exception has occurred in the compiler (29). \n"
    "The system is out of resources.\njava.lang.StackOverflowError",
    "T.java:3: error: cannot find symbol",
    'Exception in thread "main" java.lang.ArithmeticException: / by zero',
    "TIMEOUT",
])
def test_resource_exhaustion_and_ordinary_failures_are_not_bugs(output):
    assert not analyzer.classify(output)["is_bug"]


def test_verify_error_is_a_bug_only_when_the_program_made_no_bytecode():
    out = 'Exception in thread "main" java.lang.VerifyError: Bad type on operand stack'
    assert analyzer.classify(out, {"generates_bytecode": False})["is_bug"]
    assert not analyzer.classify(out, {"generates_bytecode": True})["is_bug"]


# ---------------------------------------------------------------------------
# jtreg tags
# ---------------------------------------------------------------------------

TAGGED = """/*
 * @test
 * @modules java.base/jdk.internal.misc:+open
 *          jdk.incubator.vector
 * @run main/othervm -Xbatch -XX:+UnlockDiagnosticVMOptions
 *                   -XX:CompileCommand=compileonly,T::test -XX:+PrintCompilation
 *                   -XX:LoopUnrollLimit=0 T
 * @run main T
 */
public class T { public static void main(String[] args) { } }
"""


def test_run_options_keep_vm_flags_and_drop_what_the_driver_controls():
    facts = analyzer.analyze_seed(TAGGED)
    assert facts["run_options"][0] == ["-Xbatch", "-XX:+UnlockDiagnosticVMOptions",
                                       "-XX:LoopUnrollLimit=0"]
    assert facts["run_options"][1] == []
    # Node limits belong to the test's CompileOnly scope, which is dropped.
    limits = analyzer.analyze_seed("/*\n * @test\n * @run main/othervm -Xcomp -XX:MaxNodeLimit=1000 "
                                   "-XX:NodeLimitFudgeFactor=25 -XX:-TieredCompilation T\n */\n"
                                   "public class T { public static void main(String[] a) {} }\n")
    assert limits["run_options"][0] == ["-Xcomp", "-XX:-TieredCompilation"]


def test_modules_tag_gives_exports_and_whole_modules():
    facts = analyzer.analyze_seed(TAGGED)
    assert ("java.base", "jdk.internal.misc", True) in facts["exports"]
    assert ("jdk.incubator.vector", None, False) in facts["exports"]


# ---------------------------------------------------------------------------
# Compilation-unit structure
# ---------------------------------------------------------------------------

HOST = """/*
 * @test
 * @run main/othervm -Xcomp p.Host
 */
package p;

import java.util.List;
import java.util.ArrayList;

public class Host {
    static int counter = 3;
    static String label = "host { not a brace }";

    static int twice(int x) { return 2 * x; }

    public static void main(String[] args) {
        int a = counter + 1;
        List<Integer> xs = new ArrayList<>();
        for (int i = 0; i < 10; i++) {
            xs.add(twice(i));
        }
        System.out.println(a + xs.size());
    }
}

class Helper {
    int k;
}
"""

DONOR = """/*
 * @test
 * @run main Test
 */
import java.util.List;

public class Test {
    static int twice = 9;

    static class Box { int v; Box() { v = 1; } }

    interface Marker { }

    public static void main(String[] argv) throws Exception {
        int a = 5;
        int n = argv.length + a;
        Box b = new Box();
        System.out.println(n + b.v + twice);
    }
}
"""


def _seed(text, name):
    return Seed(content=text, metadata={"filename": name})


def test_split_finds_package_imports_and_top_level_types():
    u = split_java_file(HOST)
    assert u.package == "p"
    assert u.imports == ["import java.util.List;", "import java.util.ArrayList;"]
    assert [t.name for t in u.types] == ["Host", "Helper"]
    assert "@test" in u.preamble
    m = find_main(u, main_type(u))
    assert m.param == "args"


def test_braces_in_strings_do_not_end_a_type():
    u = split_java_file(HOST)
    assert u.type_text(u.types[0]).rstrip().endswith("}")
    assert "class Helper" not in u.type_text(u.types[0])


def test_rename_skips_strings_qualified_members_and_imports():
    src = 'import a.x.Y;\nint x = 1; String s = "x"; o.x = x;'
    out = rename_code_ident(src, "x", "z", members_only=True)
    assert out == 'import a.x.Y;\nint z = 1; String s = "x"; o.x = z;'


def test_local_names_cover_lambda_catch_and_pattern_binders():
    body = ("int a = 1; for (String s : xs) {} Runnable r = () -> {}; "
            "xs.forEach(e -> {}); try {} catch (Exception ex) {} "
            "if (o instanceof Integer n) {}")
    assert {"a", "s", "r", "e", "ex", "n"} <= local_names(body)


def test_merge_imports_drops_a_clashing_single_type_import():
    out = merge_imports(["import java.util.List;"], ["import java.awt.List;", "import java.io.File;"], set())
    assert out == ["import java.util.List;", "import java.io.File;"]


def _check_shape(content):
    u = split_java_file(content)
    assert len(re.findall(r"(?m)^package\s", content)) <= 1
    top = [t.name for t in u.types]
    assert len(top) == len(set(top)), top
    entry = main_type(u)
    assert entry is not None
    return u, entry


@pytest.mark.parametrize("cls", [JavaFusionStrategy, JavaStateFusionStrategy,
                                 JavaDeclarationFusionStrategy])
def test_every_strategy_nests_the_donor_and_keeps_one_entry(cls):
    random.seed(7)
    child = cls().fuse(_seed(HOST, "p_Host.java"), _seed(DONOR, "Test.java"))
    u, entry = _check_shape(child.content)
    assert entry.name == "Host"
    assert re.search(r"\bstatic\s+class\s+Test\b", child.content)
    assert child.content.count("import java.util.List;") == 1
    assert child.metadata["type"] == "java"


def test_dataflow_wrapper_runs_host_then_donor():
    random.seed(1)
    child = JavaFusionStrategy().fuse(_seed(HOST, "p_Host.java"), _seed(DONOR, "Test.java"))
    assert re.search(r"void ffl\$hostMain\w*\(String\[\] args\)", child.content)
    assert "Test.main(args)" in child.content


def test_state_fusion_puts_both_bodies_in_the_donor_main():
    random.seed(3)
    child = JavaStateFusionStrategy().fuse(_seed(HOST, "p_Host.java"), _seed(DONOR, "Test.java"))
    body = child.content
    # host main delegates; donor main holds both programs' statements
    assert re.search(r"Test\.main\(args\);", body)
    assert "xs.add(twice(i))" in body or "xs.add(twice_" in body
    assert "System.out.println(n + b.v" in body
    # both declared `a`: the donor's is renamed
    assert re.search(r"int a_\w+ = 5;", body)
    # the donor's parameter became the host's
    assert "args.length" in body and "argv" not in body.split("static class Test")[1]
    # the host's static method `twice` collides with the donor's field
    assert re.search(r"static int twice_\w+\(int x\)", body)


def test_declaration_fusion_points_a_host_class_at_a_donor_type():
    hits = set()
    for s in range(30):
        random.seed(s)
        child = JavaDeclarationFusionStrategy().fuse(_seed(HOST, "p_Host.java"), _seed(DONOR, "Test.java"))
        hits.add(child.metadata["mode"].split("_")[1])
        if "extends Host." in child.content:
            assert re.search(r"class Helper extends Host\.(?:Box|Test)", child.content)
    assert {"extends", "implements", "field"} & hits


def test_openjdk_is_registered_with_all_three_techniques():
    names = {type(s).__name__ for s in get_strategies("openjdk")}
    assert names == {"JavaFusionStrategy", "JavaStateFusionStrategy",
                     "JavaDeclarationFusionStrategy"}


def test_java_segment_boundaries_only_between_statements():
    from core.fusion.state_analysis import segment_boundaries
    body = ("int x = 1;\nif (x > 0)\n    x++;\nfor (;;) {\n    break;\n}\n"
            "try {\n} catch (Exception e) {\n}\n")
    assert segment_boundaries(body, "java") == [0, 2, 5, 8]


def test_parser_emits_the_keys_fusion_and_dryrun_need():
    parser = _load("ffl_openjdk_parser_test", "projects/openjdk/parser.py")
    meta = parser.OpenJDKParser(os.path.join(ROOT, "projects/openjdk/parser.py")).parse_content(TAGGED)
    assert meta["type"] == "java" and meta["extension"] == ".java"
    for key in ("variables", "dataflows", "run_options", "exports"):
        assert key in meta


# ---------------------------------------------------------------------------
# End to end, when a JDK is runnable here
# ---------------------------------------------------------------------------

def _javac():
    home = os.environ.get("FFL_JDK_HOME") or os.path.join(
        ROOT, "projects", "openjdk", "jdk-src", "build", "fastdebug", "images", "jdk")
    javac = os.path.join(home, "bin", "javac")
    if not os.path.isfile(javac):
        return None
    try:
        if subprocess.run([javac, "-version"], capture_output=True, timeout=60).returncode != 0:
            return None
    except Exception:
        return None
    return javac


@pytest.mark.skipif(_javac() is None, reason="no runnable javac")
@pytest.mark.parametrize("cls", [JavaFusionStrategy, JavaStateFusionStrategy,
                                 JavaDeclarationFusionStrategy])
def test_fused_children_compile(cls):
    """Most children of two compatible seeds compile. Not all: dataflow
    fusion's untyped share renames across types on purpose."""
    ok, errors = 0, []
    for s in range(6):
        random.seed(s)
        child = cls().fuse(_seed(HOST, "p_Host.java"), _seed(DONOR, "Test.java"))
        d = tempfile.mkdtemp()
        try:
            path = os.path.join(d, "Host.java")
            with open(path, "w") as f:
                f.write(child.content)
            r = subprocess.run([_javac(), "-d", d, path], capture_output=True, text=True, timeout=120)
            if r.returncode == 0:
                ok += 1
            else:
                errors.append(r.stderr)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    assert ok >= 4, "\n".join(errors)


def test_nesting_keeps_a_value_class_a_value_class():
    # Dropping `value` left an identity class holding @NullRestricted
    # fields: ClassFormatError at load, reported as a bytecode finding.
    assert nest_type_text("value class V implements I {}\n", "class") == "static value class V implements I {}\n"
    assert nest_type_text("public abstract value class A {}\n", "class") == "public abstract static value class A {}\n"
    assert nest_type_text("final class B {}\n", "class") == "final static class B {}\n"
    names = [t.name for t in split_java_file("value class V {}\npublic class T { int value = 1; }\n").types]
    assert names == ["V", "T"]
