"""
Tests for the .NET adapter: the crash and miscompilation oracle, the seed
facts, and the file shape C# fusion has to produce.

C# allows several top-level types and namespaces per file, but usings
must precede every member, `#define` must precede every token, and an
extension method must live in a top-level static class. These tests pin
the shape every strategy produces: one using block, the donor's types
nested in the host's entry class, extension holders left at top level.
"""

import importlib.util
import os
import random
import re
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from core.fusion import Seed, get_strategies  # noqa: E402
from core.fusion.langs.csharp import (  # noqa: E402
    CSharpDeclarationFusionStrategy, CSharpFusionStrategy, CSharpStateFusionStrategy,
    entry_type, local_names, rename_code_ident, split_cs_file,
)


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, relpath))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


analyzer = _load("ffl_dotnet_analyzer_test", "projects/dotnet/analyzer.py")


# ---------------------------------------------------------------------------
# The oracle
# ---------------------------------------------------------------------------

JIT_ASSERT = """
Assert failure(PID 4242 [0x00001092], Thread: 4242 [0x1092]): Assertion failed 'varDsc->lvTracked' in 'Program:Test_d1a2b3c(int):int' during 'Morph - Global' (IL size 1234; hash 0x1a2b3c4d; FullOpts)

    File: /home/fuzz/runtime-src/src/coreclr/jit/morph.cpp:5678
    Image: /home/fuzz/Core_Root/corerun
"""

VM_ASSERT = """
Assert failure(PID 7 [0x00000007], Thread: 7 [0x0007]): CONSISTENCY CHECK FAILED: pMT->Validate()

    File: /src/runtime-src/src/coreclr/vm/methodtable.cpp:812
    Image: /x/corerun
"""


def test_jit_assert_is_named_by_file_line_condition_and_phase():
    v = analyzer.classify(JIT_ASSERT)
    assert v["is_bug"] and v["kind"] == "jit_assert"
    assert v["signature"] == "RYUJIT: jit/morph.cpp:5678 'varDsc->lvTracked' during 'Morph - Global'"


def test_vm_assert_is_named_by_file_and_expression():
    v = analyzer.classify(VM_ASSERT)
    assert v["is_bug"] and v["signature"].startswith("CLR: vm/methodtable.cpp:812 CONSISTENCY CHECK")


def test_pal_assert_is_named_by_location_and_expression():
    out = ("ASSERT FAILED\n\tExpression: !Path::IsRelative(path)\n"
           "\tLocation:   /x/runtime-src/src/coreclr/vm/nativelibrary.cpp:420\n"
           "\tFunction:   LoadFromPInvokeAssemblyDirectory\n\tProcess:    87542\n")
    v = analyzer.classify(out)
    assert v["is_bug"] and v["signature"] == "CLR: vm/nativelibrary.cpp:420 !Path::IsRelative(path)"
    # A runtime check failing in a program with pointers is where an
    # out-of-bounds write shows (a stackalloc overrun corrupting the
    # frame chain): not a finding. A JIT assert in the same program is.
    assert not analyzer.classify(out, {"uses_unsafe": True})["is_bug"]
    assert not analyzer.classify(VM_ASSERT, {"uses_unsafe": True})["is_bug"]
    assert analyzer.classify(JIT_ASSERT, {"uses_unsafe": True})["is_bug"]


def test_access_violation_is_a_bug_only_in_safe_code():
    out = "Fatal error.\nSystem.AccessViolationException: Attempted to read or write protected memory.\n"
    assert analyzer.classify(out)["is_bug"]
    assert not analyzer.classify(out, {"uses_unsafe": True})["is_bug"]


def test_internal_clr_error_is_a_bug():
    v = analyzer.classify("Fatal error.\nInternal CLR error. (0x80131506)\n")
    assert v["is_bug"] and "Internal CLR error" in v["signature"]


def test_bad_il_from_csc_is_a_bug_unless_the_program_emits_il():
    out = "FFE-RESULT P.TestEntryPoint exc=System.InvalidProgramException\nFFE-DONE 1\n"
    assert analyzer.classify(out)["is_bug"]
    assert not analyzer.classify(out, {"emits_il": True})["is_bug"]


@pytest.mark.parametrize("output", [
    "Stack overflow.\n   at P.F()\n",
    "Process terminated. Something\n",
    "FFE-RESULT P.T exc=Xunit.Sdk.EqualException\nFFE-DONE 1\n",
    "Fatal error.\nSystem.OutOfMemoryException: ...\n",
    "t.cs(3,5): error CS0103: The name 'x' does not exist in the current context\n",
])
def test_ordinary_outcomes_are_not_bugs(output):
    assert not analyzer.classify(output)["is_bug"]


def test_roslyn_crash_is_a_bug():
    out = ("Unhandled exception. System.InvalidOperationException: Unexpected value\n"
           "   at Microsoft.CodeAnalysis.CSharp.LocalRewriter.VisitCall(BoundCall node)\n")
    v = analyzer.classify_compile(out, 134)
    assert v["is_bug"] and v["signature"].startswith("ROSLYN: InvalidOperationException at "
                                                     "Microsoft.CodeAnalysis.CSharp.LocalRewriter")
    assert analyzer.classify_compile("error CS8751: Internal error in the C# compiler.", 1)["is_bug"]
    assert not analyzer.classify_compile("t.cs(1,1): error CS1002: ; expected", 1)["is_bug"]


def test_differential_reports_a_different_result_and_ignores_stack_frames():
    ref = "x=1\n   at P.F() in t.cs:line 3\nFFE-RESULT P.T ret=100\nFFE-DONE 1\n"
    same = "x=1\n   at P.G()\nFFE-RESULT P.T ret=100\nFFE-DONE 1\n"
    assert analyzer.compare_runs(ref, same) is None
    d = analyzer.compare_runs(ref, "x=1\nFFE-RESULT P.T exc=System.NullReferenceException\nFFE-DONE 1\n")
    assert d["is_bug"] and d["signature"] == "RYUJIT-DIFF: ret vs NullReferenceException"
    d = analyzer.compare_runs(ref, "x=2\nFFE-RESULT P.T ret=100\nFFE-DONE 1\n")
    assert d["signature"] == "RYUJIT-DIFF: stdout"
    # A frame the optimised run inlined away is one fewer line, not a
    # different one.
    two = "e\n   at P.Inner()\n   at P.F()\nPassed.\nFFE-RESULT P.T ret=100\nFFE-DONE 1\n"
    one = "e\n   at P.F()\nPassed.\nFFE-RESULT P.T ret=100\nFFE-DONE 1\n"
    assert analyzer.compare_runs(two, one) is None


def test_differential_skips_nondeterministic_and_unfinished_runs():
    a = "FFE-RESULT P.T ret=1\nFFE-DONE 1\n"
    b = "FFE-RESULT P.T ret=2\nFFE-DONE 1\n"
    assert analyzer.compare_runs(a, b, {"nondeterministic": True}) is None
    assert analyzer.compare_runs(a, "FFE-RESULT P.T ret=2\n") is None


def test_seed_facts():
    f = analyzer.analyze_seed("unsafe { int* p = &x; }")
    assert f["uses_unsafe"] and not f["nondeterministic"]
    assert analyzer.analyze_seed("var s = Stopwatch.StartNew();")["nondeterministic"]
    assert analyzer.analyze_seed("var r = Vector128.ShuffleNative(a, b);")["nondeterministic"]
    assert analyzer.analyze_seed("ILGenerator il = m.GetILGenerator();")["emits_il"]
    assert not analyzer.analyze_seed("Console.WriteLine(Environment.NewLine);")["nondeterministic"]
    # beforefieldinit: when a side-effecting static initialiser runs
    # differs between MinOpts and optimised code.
    assert analyzer.analyze_seed("public class G { public static int Value = ++Counter; }")["nondeterministic"]
    assert not analyzer.analyze_seed("static int Value = 3;")["nondeterministic"]
    assert analyzer.analyze_seed("static int V(int a, __arglist) => a;")["emits_il"]


# ---------------------------------------------------------------------------
# Fusion shape
# ---------------------------------------------------------------------------

HOST = """// Licensed to the .NET Foundation.
using System;
using System.Runtime.CompilerServices;
using Xunit;

namespace HostNs
{
    public class Program
    {
        static int s_count = 3;

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Twice(int x) => x * 2;

        [Fact]
        public static int TestEntryPoint()
        {
            int total = 0;
            for (int i = 0; i < s_count; i++)
            {
                total += Twice(i);
            }
            Console.WriteLine(total);
            return total == 6 ? 100 : 101;
        }
    }

    public struct Box { public int Value; }
}
"""

DONOR = """#define TRACE
using System;
using Xunit;

namespace DonorNs
{
    using System.Collections.Generic;

    public static class Ext
    {
        public static int Sq(this int x) => x * x;
    }

    public class Box
    {
        public List<int> Items = new List<int>();
    }

    public class Test
    {
        static long s_acc;

        [Fact]
        public static void TestEntryPoint()
        {
            var b = new Box();
            b.Items.Add(4.Sq());
            s_acc += b.Items[0];
            Assert.Equal(16L, s_acc);
        }
    }
}
"""


def _seed(content, name, sid):
    from projects.clang.parser import CFastDataflow
    v, d = CFastDataflow().analyze(content)
    return Seed(content=content, id=sid, metadata={"filename": name, "variables": v, "dataflows": d})


def test_split_finds_usings_namespaces_and_types():
    u = split_cs_file(DONOR)
    assert [t.name for t in u.types] == ["Ext", "Box", "Test"]
    assert {t.namespace for t in u.types} == {"DonorNs"}
    # The using inside the namespace block is file-scope material once the
    # namespace dissolves.
    assert "using System.Collections.Generic;" in u.usings
    assert u.defines == ["#define TRACE"]
    assert entry_type(split_cs_file(HOST)).name == "Program"


def test_rename_skips_strings_usings_and_namespace_qualified_names():
    text = ('using Runtime = System.Runtime;\nclass Runtime { string s = "Runtime"; '
            'System.Runtime.Loader.AssemblyLoadContext c; Runtime r; }\n')
    out = rename_code_ident(text, "Runtime", "Runtime_h1")
    assert "class Runtime_h1" in out and "Runtime_h1 r;" in out
    assert '"Runtime"' in out and "System.Runtime.Loader" in out
    assert out.startswith("using Runtime = System.Runtime;")


def test_local_names_cover_declarations_out_vars_and_catch():
    body = "int a = 1; var (b, c) = (1, 2); if (int.TryParse(s, out var d)) {} try {} catch (Exception e) {}"
    names = local_names(body)
    assert {"a", "d", "e"} <= names


@pytest.mark.parametrize("cls", [CSharpFusionStrategy, CSharpStateFusionStrategy,
                                 CSharpDeclarationFusionStrategy])
def test_every_strategy_nests_the_donor_and_hoists_the_preamble(cls):
    for s in range(4):
        random.seed(s)
        child = cls().fuse(_seed(HOST, "Host.cs", "aaaaaaaa"), _seed(DONOR, "Donor.cs", "bbbbbbbb"))
        c = child.content
        # `#define` first, then usings, then everything else.
        assert c.startswith("#define TRACE\n")
        first_member = re.search(r"^(?!\s*(?:#define|using\b|//|$)).*\S", c, re.M)
        last_using = max(m.start() for m in re.finditer(r"^using\b", c, re.M))
        assert last_using < first_member.start()
        assert "using System.Collections.Generic;" in c
        assert "namespace DonorNs" not in c
        assert c.count("namespace HostNs") == 1
        # The extension holder stays a top-level type: after the host
        # namespace's closing brace, at column 0.
        assert re.search(r"^public static class Ext\b", c, re.M)
        # The two Box types, renamed apart (the host's, which collides
        # with a name the donor uses).
        assert re.search(r"struct Box_\w+", c) and re.search(r"class Box\b", c)


def test_state_fusion_interleaves_both_bodies_into_one_entry():
    random.seed(1)
    child = CSharpStateFusionStrategy().fuse(_seed(HOST, "Host.cs", "aaaaaaaa"),
                                             _seed(DONOR, "Donor.cs", "bbbbbbbb"))
    assert child.metadata["mode"].startswith("state")
    assert "Twice(i)" in child.content and "Sq()" in child.content


def test_dotnet_is_registered_with_all_three_techniques():
    names = {type(s).__name__ for s in get_strategies("dotnet")}
    assert names == {"CSharpFusionStrategy", "CSharpStateFusionStrategy",
                     "CSharpDeclarationFusionStrategy"}


def test_csharp_segment_boundaries_only_between_statements():
    from core.fusion.state_analysis import segment_boundaries
    body = ("int x = 1;\nif (x > 0)\n    x++;\nforeach (var y in xs) {\n    x += y;\n}\n"
            "try {\n} catch (Exception e) {\n}\n")
    assert segment_boundaries(body, "csharp") == [0, 2, 5, 8]


def test_parser_emits_the_keys_fusion_and_dryrun_need():
    parser = _load("ffl_dotnet_parser_test", "projects/dotnet/parser.py")
    meta = parser.DotnetParser(os.path.join(ROOT, "projects/dotnet/parser.py")).parse_content(HOST)
    assert meta["type"] == "csharp" and meta["extension"] == ".cs"
    for key in ("variables", "dataflows", "uses_unsafe", "nondeterministic"):
        assert key in meta


def test_missing_native_library_is_not_a_miscompile():
    # [SuppressGCTransition] P/Invokes bind when the caller is compiled:
    # MinOpts binds a dead call (and throws), the optimiser removes it.
    ref = "FFE-RESULT C.TestEntryPoint exc=System.DllNotFoundException\nFFE-DONE 1\n"
    opt = "FFE-RESULT C.TestEntryPoint ret=100\nFFE-DONE 1\n"
    assert analyzer.compare_runs(ref, opt, {}) is None
    assert analyzer.compare_runs(opt, ref, {}) is None
