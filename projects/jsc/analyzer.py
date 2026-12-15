"""
projects/jsc/analyzer.py — the JavaScriptCore-specific analysis half of
the adapter.

Two kinds of analysis, both consumed by projects/jsc/driver.py:

  * Output analysis (classify) — decide whether what the `jsc` shell
    printed, and how it exited, is a bug, and what to call it.
  * Seed analysis (analyze_seed) — the facts about a JSTests/stress file
    that determine how it must be run.

Like V8 and SpiderMonkey this is an executing target: a fused program
throws far more often than not, and an uncaught exception ("Exception:
TypeError: ...", exit status 3) says the fusion produced nonsense, not
that the engine is broken.

What a JavaScriptCore failure looks like
----------------------------------------
Taken from the pinned checkout's source, not from memory:

    ASSERTION FAILED: expr
    /path/Source/JavaScriptCore/dfg/DFGFoo.cpp(123) : void JSC::DFG::f()
        ASSERT / RELEASE_ASSERT (WTF/wtf/Assertions.cpp,
        WTFReportAssertionFailure). Present because setup.py builds
        CMAKE_BUILD_TYPE=Debug; most findings arrive through it.
        "SHOULD NEVER BE REACHED" and "NOT IMPLEMENTED YET" are the
        same reporter without an expression.

    DFG ASSERTION FAILED: expr
    /path/...(123) : function
        DFG_ASSERT (dfg/DFGGraph.cpp), followed by a dump of the graph.

    At @12: validation failed: cond (/path/dfg/DFGValidate.cpp:345).
    B3 VALIDATION FAILURE / AIR VALIDATION FAILURE
        cond (/path/b3/B3Validate.cpp:123)
        The IR validators (--validateGraph and the always-on B3/Air ones).

    A bare signal: CRASH() writes to 0xbbadbeef (SIGSEGV) and then traps.
        It prints nothing, so the exit status is the only evidence.

What is not a finding: running out of memory or stack, the watchdog
ending a long run, an option the shell rejects, an uncaught exception,
a timeout.
"""

import re

# ---------------------------------------------------------------------------
# Output analysis
# ---------------------------------------------------------------------------

_RESOURCE_RE = re.compile(
    r"out of memory|Out of memory|OutOfMemory|Crash due to OOM"
    r"|Maximum call stack size exceeded"
    r"|JavaScript execution terminated|Watchdog"
    r"|CRASHING in WTF::fastMalloc|FastMalloc: allocation failed"
    r"|^Killed$", re.M)
_OPTION_RE = re.compile(r"^ERROR: invalid option", re.M)

_ASSERT_RE = re.compile(
    r"^(?:CONJECTURE )?ASSERTION FAILED: ([^\n]*)\n(?:[^\n]*\n){0,3}?"
    r"(\S+?)\((\d+)\) : ([^\n]*)", re.M)
_NOT_REACHED_RE = re.compile(
    r"^(SHOULD NEVER BE REACHED|NOT IMPLEMENTED YET)\n(\S+?)\((\d+)\) : ([^\n]*)", re.M)
_DFG_ASSERT_RE = re.compile(r"^DFG ASSERTION FAILED: ([^\n]*)\n(\S+?)\((\d+)\) :", re.M)
_VALIDATE_RE = re.compile(r"validation failed: (.*?) \((\S+?):(\d+)\)\.?$", re.M)
_IR_VALIDATE_RE = re.compile(
    r"^(B3|AIR) VALIDATION FAILURE\n\s+(.*?) \((\S+?):(\d+)\)\n(?:[^\n]*\n)?\s+After ([^\n]*)", re.M)
_EXCEPTION_RE = re.compile(r"^Exception: (\w*Error|\w+)", re.M)

_SIGNALS = {132: "SIGILL", 133: "SIGTRAP", 134: "SIGABRT", 135: "SIGBUS",
            136: "SIGFPE", 139: "SIGSEGV", -4: "SIGILL", -5: "SIGTRAP",
            -6: "SIGABRT", -7: "SIGBUS", -8: "SIGFPE", -11: "SIGSEGV"}

_VOLATILE = [
    (re.compile(r"0x[0-9a-fA-F]{4,}"), "0xADDR"),
    (re.compile(r"@\d+"), "@N"),
    (re.compile(r"\bD@\d+"), "D@N"),
    (re.compile(r"#\w{6}"), "#HASH"),
    (re.compile(r"\b\d{5,}\b"), "N"),
    (re.compile(r"\s+"), " "),
]


def _normalize(text, limit=140):
    text = text or ""
    for rx, repl in _VOLATILE:
        text = rx.sub(repl, text)
    return text.strip()[:limit]


def _short(path):
    path = path.replace("\\", "/")
    for root in ("Source/JavaScriptCore/", "Source/WTF/", "Source/bmalloc/"):
        i = path.find(root)
        if i >= 0:
            return path[i + len("Source/"):]
    return path.rsplit("/", 2)[-1]


def is_resource_exhaustion(output):
    return bool(_RESOURCE_RE.search(output or ""))


def classify(output, rc=0, facts=None):
    """Categorise the shell's combined stdout+stderr and exit status.

    Returns {kind, signature, is_bug}; kind is one of "assert",
    "dfg_assert", "validate", "not_reached", "signal", "resource",
    "shell_option", "exception", "clean".
    """
    text = output or ""

    def hit(kind, sig):
        return {"kind": kind, "signature": sig, "is_bug": True}

    def no(kind):
        return {"kind": kind, "signature": None, "is_bug": False}

    # The asserts first: an assert that fires while the engine is out of
    # memory is still about the engine's state, and the resource text
    # (an exception message the program caught, say) can sit anywhere.
    m = _DFG_ASSERT_RE.search(text)
    if m:
        return hit("dfg_assert", f"DFG_ASSERT: {_short(m.group(2))}:{m.group(3)} {_normalize(m.group(1), 100)}")
    m = _IR_VALIDATE_RE.search(text)
    if m:
        return hit("validate", f"{m.group(1)}_VALIDATE: {_short(m.group(3))}:{m.group(4)} "
                               f"{_normalize(m.group(2), 90)} after {m.group(5).strip()}")
    m = _VALIDATE_RE.search(text)
    if m:
        return hit("validate", f"DFG_VALIDATE: {_short(m.group(2))}:{m.group(3)} {_normalize(m.group(1), 100)}")
    m = _ASSERT_RE.search(text)
    if m:
        expr = m.group(1)
        if "OutOfMemory" in expr or "outOfMemory" in expr:
            return no("resource")
        # Options::notifyOptionsChanged checks the command line's
        # consistency (a seed's own threshold against a drawn EAGER one)
        # before any JavaScript runs.
        if _short(m.group(2)).startswith("JavaScriptCore/runtime/Options"):
            return no("shell_option")
        # Two `//@` lines (one per parent) enabling different fuzzer agents.
        if expr.startswith("Only one FuzzerAgent"):
            return no("shell_option")
        return hit("assert", f"ASSERT: {_short(m.group(2))}:{m.group(3)} {_normalize(expr, 100)}")
    m = _NOT_REACHED_RE.search(text)
    if m:
        return hit("not_reached", f"{m.group(1).replace(' ', '_')}: {_short(m.group(2))}:{m.group(3)}")
    if is_resource_exhaustion(text):
        return no("resource")
    # Before the bare signal: with --validateOptions=true the shell
    # aborts (SIGABRT) on an option it rejects, here a `//@` option whose
    # value the mutator rewrote.
    if _OPTION_RE.search(text):
        return no("shell_option")
    if rc in _SIGNALS:
        return hit("signal", f"SIGNAL: {_SIGNALS[rc]}")
    if _EXCEPTION_RE.search(text):
        return no("exception")
    return no("clean")


# ---------------------------------------------------------------------------
# Seed analysis
# ---------------------------------------------------------------------------

# JSTests/stress directives, read by Tools/Scripts/run-jsc-stress-tests:
#   //@ runDefault("--useConcurrentJIT=false")
#   //@ requireOptions("--useBigInt=true")
#   //@ skip if $architecture != "x86_64"
_DIRECTIVE_RE = re.compile(r"^//@\s*(\w+)(.*)$", re.M)
_OPTION_TOKEN_RE = re.compile(r'"(--[A-Za-z0-9]+=[\w.,:-]+)"')
# Option values that name files or sizes too large to be safe here.
_MAX_OPTION_VALUE = 10 ** 8
_LOAD_RE = re.compile(r"\bload\s*\(")
_JIT_RE = re.compile(r"\b(?:noInline|optimizeNextInvocation|numberOfDFGCompiles|noDFG|noFTL|"
                     r"neverInlineFunction|reoptimizationRetryCount|noOSRExitFuzzing)\s*\(")


def analyze_seed(content, filename=""):
    """Facts about a JSTests seed that the driver and oracle need.

    Returns a dict:
        options     shell options from the seed's run/requireOptions
                    directives (the test exercises what it asks for)
        skip        a directive says the test does not run as-is
        needs_load  load()s a sibling file that the corpus does not carry
        jit_score   how much of the shell's JIT-control surface it uses
        is_module   an ES module (needs -m)
    """
    text = content or ""
    options, skip = [], False
    for m in _DIRECTIVE_RE.finditer(text):
        name, rest = m.group(1), m.group(2)
        if name in ("skip", "slow", "memoryHog", "exclusive", "crashOK"):
            skip = True
        for opt in _OPTION_TOKEN_RE.findall(rest):
            value = opt.split("=", 1)[1]
            if value.isdigit() and int(value) > _MAX_OPTION_VALUE:
                continue
            if opt not in options:
                options.append(opt)
    return {
        "options": options,
        "skip": skip,
        "needs_load": bool(_LOAD_RE.search(text)),
        "jit_score": len(_JIT_RE.findall(text)),
        "is_module": bool(re.search(r"(?m)^\s*(?:import|export)\s+(?:\{|\*|default\b|[\w$]+\s+from)", text)),
    }
