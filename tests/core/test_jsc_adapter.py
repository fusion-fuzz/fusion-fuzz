"""
Tests for the JavaScriptCore adapter: the crash oracle and the JSTests
directive reader. Fusion itself is V8's (registered for "jsc" with the
same strategies), so the JavaScript fusion tests cover it.
"""

import importlib.util
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from core.fusion import get_strategies  # noqa: E402


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, relpath))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


analyzer = _load("ffl_jsc_analyzer_test", "projects/jsc/analyzer.py")

ASSERT = """ASSERTION FAILED: node->child1().useKind() == Int32Use
/home/fuzz/webkit-src/Source/JavaScriptCore/dfg/DFGSpeculativeJIT.cpp(1234) : void JSC::DFG::SpeculativeJIT::compileFoo(Node*)
1   0x559ee7af6534 /x/jsc(+0x2279534) [0x559ee7af6534]
"""


def test_assert_is_named_by_file_line_and_expression():
    v = analyzer.classify(ASSERT, 139)
    assert v["is_bug"] and v["signature"] == (
        "ASSERT: JavaScriptCore/dfg/DFGSpeculativeJIT.cpp:1234 node->child1().useKind() == Int32Use")


def test_dfg_assert_and_validators():
    out = "DFG ASSERTION FAILED: !node->hasResult()\n/x/Source/JavaScriptCore/dfg/DFGPhase.cpp(56) : f\n"
    assert analyzer.classify(out, 139)["signature"].startswith("DFG_ASSERT: JavaScriptCore/dfg/DFGPhase.cpp:56")
    out = ("B3 VALIDATION FAILURE\n    value->type() == Int32 (/x/Source/JavaScriptCore/b3/B3Validate.cpp:321)\n"
           "    Value: @12\n    After lowerMacros\n")
    v = analyzer.classify(out, 139)
    assert v["signature"] == ("B3_VALIDATE: JavaScriptCore/b3/B3Validate.cpp:321 "
                              "value->type() == Int32 after lowerMacros")
    out = "\n\n\nAt @12: validation failed: node->op() == Phi (/x/Source/JavaScriptCore/dfg/DFGValidate.cpp:345).\n"
    assert analyzer.classify(out, 139)["signature"] == (
        "DFG_VALIDATE: JavaScriptCore/dfg/DFGValidate.cpp:345 node->op() == Phi")


def test_bare_signal_is_named_by_signal():
    assert analyzer.classify("", 139)["signature"] == "SIGNAL: SIGSEGV"
    assert analyzer.classify("", -5)["signature"] == "SIGNAL: SIGTRAP"


def test_not_bugs():
    for out, rc in [
        ("Exception: TypeError: undefined is not an object\n", 3),
        ("Exception: JavaScript execution terminated.\n", 3),
        ("Exception: RangeError: Maximum call stack size exceeded.\n", 3),
        ("ERROR: invalid option: --bogus=1\n", 0),
        ("ASSERTION FAILED: Options::thresholdForOptimizeAfterLongWarmUp() >= "
         "Options::thresholdForOptimizeAfterWarmUp()\n/x/Source/JavaScriptCore/runtime/Options.cpp(1057) : "
         "static void JSC::Options::notifyOptionsChanged()\n", 134),
        ("", 0), ("", 124),
    ]:
        assert not analyzer.classify(out, rc)["is_bug"], out


def test_directives_give_options_and_skips():
    f = analyzer.analyze_seed('//@ runDefault("--useConcurrentJIT=false", "--jitPolicyScale=0")\nfoo();\n')
    assert f["options"] == ["--useConcurrentJIT=false", "--jitPolicyScale=0"] and not f["skip"]
    assert analyzer.analyze_seed('//@ skip if $architecture != "arm64"\n')["skip"]
    assert analyzer.analyze_seed('load("./resources/x.js");\n')["needs_load"]


def test_jsc_uses_the_javascript_strategies():
    names = {type(s).__name__ for s in get_strategies("jsc")}
    assert names == {"V8FusionStrategy", "V8StateFusionStrategy", "V8DeclarationFusionStrategy"}


def test_rejected_option_abort_is_not_a_bug():
    out = "ERROR: invalid option: --useRegExpBufferBoundaries=-2147483648\nAborted (core dumped)\n"
    assert not analyzer.classify(out, 134)["is_bug"]
    assert analyzer.classify("Aborted (core dumped)\n", 134)["is_bug"]


def test_two_fuzzer_agents_are_an_option_clash_not_a_bug():
    out = ("ASSERTION FAILED: Only one FuzzerAgent can be specified at a time.\n!m_fuzzerAgent\n"
           "/x/Source/JavaScriptCore/runtime/VMInlines.h(103) : void JSC::VM::setFuzzerAgent()\n"
           "Aborted (core dumped)\n")
    assert not analyzer.classify(out, 134)["is_bug"]
    driver = _load("ffl_jsc_driver_test", "projects/jsc/driver.py")
    d = driver.JSCDriver.__new__(driver.JSCDriver)
    d.watchdog_ms, d.heap_mb = 8000, 2048
    opts = d._choose_options({"options": ["--useRandomizingFuzzerAgent=1",
                                          "--useWideningNumberPredictionFuzzerAgent=1"]})
    agents = [o for o in opts if "FuzzerAgent=" in o and "seed" not in o]
    assert agents == ["--useWideningNumberPredictionFuzzerAgent=1"]
