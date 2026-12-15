"""
projects/dotnet/analyzer.py — the .NET-specific analysis half of the adapter.

Two kinds of analysis, both consumed by projects/dotnet/driver.py:

  * Output analysis (classify, compare_runs): decide whether what csc and
    the runtime printed is a bug, and what to call it.
  * Seed analysis (analyze_seed): the facts about a .cs file that decide
    how its output may be judged.

They are pure functions of text, kept apart from driver.py so they can be
tested without a runtime.

What a finding looks like
-------------------------
Checked against the source of the pinned checkout, not written from memory:

  RyuJIT assert (src/coreclr/jit/error.cpp, assertAbort, through
  utilcode/debug.cpp's DbgAssertDialog), on stderr:

      Assert failure(PID 12 [0x0000000c], Thread: 12 [0x000c]): Assertion failed
      'cond' in 'Ns.Type:Method():int' during 'Morph - Global' (IL size 42; hash 0x..; Tier1)
          File: /.../src/coreclr/jit/morph.cpp:1234
          Image: /.../corerun

  A VM assert has the same header with the bare expression after it, or
  the PAL's own format ("ASSERT FAILED", "Expression:", "Location:"). The
  runtime is a Checked build, so both are compiled in; that is where most
  findings come from.

  Fatal runtime errors (vm/eepolicy.cpp): "Fatal error." and then the
  reason — "Internal CLR error. (0x80131506)" for an ExecutionEngine
  failure (heap corruption, a GC hole the JIT left), or an unhandled
  System.AccessViolationException from compiled code.

  Code csc produced that the runtime rejects: InvalidProgramException or
  BadImageFormatException out of a test — a finding unless the program
  emits IL itself (Reflection.Emit, DynamicMethod).

  Roslyn crash: "error CS8751: Internal error in the C# compiler", or an
  unhandled exception out of csc itself (Microsoft.CodeAnalysis frames).

  Miscompilation (compare_runs): the same child, run once with every
  method at MinOpts and once optimised under drawn JIT stress modes, ends
  its entry points differently — a different return value, or an
  exception in one run and not the other.

What is not a finding: a stack overflow ("Stack overflow.", fused
recursion), running out of memory, an ordinary compile error, an
exception out of a test (fused tests fail their asserts), a timeout,
Environment.FailFast ("Process terminated."), an access violation in a
program with unsafe code.
"""

import re

# ---------------------------------------------------------------------------
# Output analysis
# ---------------------------------------------------------------------------

_ASSERT_RE = re.compile(
    r"Assert failure\(PID \d+ \[0x[0-9a-fA-F]+\], Thread: \d+ \[0x[0-9a-fA-F]+\]\):\s*(.*?)\n"
    r"\s*File: ([^\n]*?):(\d+)", re.S)
# The PAL's _ASSERTE (src/coreclr/pal/inc/pal_assert.h), used where the
# utilcode assert machinery is not available:
#     ASSERT FAILED
#     \tExpression: e
#     \tLocation:   file:line
_PAL_ASSERT_RE = re.compile(r"ASSERT FAILED\n\s*Expression: ([^\n]*)\n\s*Location:\s+([^\n]*?):(\d+)")
# RyuJIT's own detail inside the assert expression.
_JIT_ASSERT_RE = re.compile(
    r"Assertion failed '(.*)' in '.*' during '([^']*)' \(IL size", re.S)
_FATAL_RE = re.compile(r"^Fatal error\.\s*\n\s*(.*)$", re.M)
_AV_RE = re.compile(r"System\.AccessViolationException")
_STACK_OVERFLOW_RE = re.compile(r"^Stack overflow\.", re.M)
_RESOURCE_RE = re.compile(
    r"System\.OutOfMemoryException|InsufficientExecutionStackException"
    r"|Failed to create CoreCLR, HRESULT: 0x8007000E"
    r"|GC heap initialization failed|Cannot allocate memory"
    r"|error CS8078", re.IGNORECASE)
_BADIL_RE = re.compile(r"^FFE-RESULT \S+ exc=(System\.InvalidProgramException|System\.BadImageFormatException)$",
                       re.M)
_ROSLYN_INTERNAL_RE = re.compile(r"error CS8751: (.*)")
_ROSLYN_UNHANDLED_RE = re.compile(r"Unhandled exception\. ([\w.]+(?:Exception|Error))(?::\s*([^\n]*))?")
_ROSLYN_FRAME_RE = re.compile(r"^\s+at (Microsoft\.CodeAnalysis\.[\w.`<>]+)", re.M)

_VOLATILE = [
    (re.compile(r"0x[0-9a-fA-F]+"), "0xADDR"),
    # Fusion's rename suffixes: `Test_d1a2b3`, `s_fflDecl_d1a2b3`.
    (re.compile(r"_h?[bd][0-9A-Za-z_]{6}\d*\b"), "_TAG"),
    (re.compile(r"V\d{2,}\b"), "Vnn"),
    (re.compile(r"\b\d{3,}\b"), "N"),
    (re.compile(r"\s+"), " "),
]


def _normalize(text, limit=160):
    text = text or ""
    for rx, repl in _VOLATILE:
        text = rx.sub(repl, text)
    return text.strip()[:limit]


def _src(path):
    for root in ("/src/coreclr/", "/src/native/", "/src/libraries/"):
        if root in path:
            return path.split(root, 1)[1]
    return path.rsplit("/", 2)[-1]


def classify(output, facts=None):
    """Categorise the runtime's (or csc's) output.

    Returns {kind, signature, is_bug}; kind is one of "jit_assert",
    "vm_assert", "fatal", "access_violation", "bad_il", "roslyn",
    "resource", "stack_overflow", "clean".
    """
    text = output or ""
    facts = facts or {}

    def hit(kind, sig):
        return {"kind": kind, "signature": sig, "is_bug": True}

    def no(kind):
        return {"kind": kind, "signature": None, "is_bug": False}

    m = _ASSERT_RE.search(text)
    if m:
        expr, path, line = m.group(1), m.group(2), m.group(3)
        j = _JIT_ASSERT_RE.search(expr)
        if j:
            return hit("jit_assert", f"RYUJIT: {_src(path)}:{line} '{_normalize(j.group(1), 120)}' "
                                     f"during '{j.group(2)}'")
        if facts.get("uses_unsafe"):
            # The runtime's own consistency checks (frame chains, GC
            # refs) are where an out-of-bounds write through a pointer
            # shows; fusion readily turns a loop bound into one. A JIT
            # assert above stays a finding: no program input excuses it.
            return no("unsafe_vm_assert")
        return hit("vm_assert", f"CLR: {_src(path)}:{line} {_normalize(expr, 120)}")
    m = _PAL_ASSERT_RE.search(text)
    if m:
        if facts.get("uses_unsafe"):
            return no("unsafe_vm_assert")
        return hit("vm_assert", f"CLR: {_src(m.group(2))}:{m.group(3)} {_normalize(m.group(1), 120)}")
    if _STACK_OVERFLOW_RE.search(text):
        return no("stack_overflow")
    if _RESOURCE_RE.search(text):
        return no("resource")
    m = _ROSLYN_INTERNAL_RE.search(text)
    if m:
        return hit("roslyn", "ROSLYN: CS8751 " + _normalize(m.group(1), 120))
    m = _FATAL_RE.search(text)
    if m:
        reason = m.group(1)
        if _AV_RE.search(reason):
            if facts.get("uses_unsafe"):
                return no("unsafe_access_violation")
            return hit("access_violation", "CLR: AccessViolationException in safe code")
        if "System." in reason and "Exception" in reason and "Internal CLR error" not in reason:
            # An ordinary unhandled exception reaching the fatal path
            # (thrown from a finalizer or a thread the runner did not own).
            return no("unhandled")
        return hit("fatal", "CLR: Fatal error " + _normalize(reason, 100))
    m = _BADIL_RE.search(text)
    if m and not facts.get("emits_il"):
        return hit("bad_il", f"ROSLYN/JIT: {m.group(1).rsplit('.', 1)[-1]} from compiled C#")
    return no("clean")


def classify_compile(output, rc):
    """csc's own crash (it ran, and something other than a diagnostic
    came out)."""
    text = output or ""
    m = _ROSLYN_INTERNAL_RE.search(text)
    if m:
        return {"kind": "roslyn", "signature": "ROSLYN: CS8751 " + _normalize(m.group(1), 120), "is_bug": True}
    m = _ROSLYN_UNHANDLED_RE.search(text)
    if m and (_ROSLYN_FRAME_RE.search(text) or rc not in (0, 1)):
        if _RESOURCE_RE.search(text) or "StackOverflow" in text or "InsufficientExecutionStack" in text:
            return {"kind": "resource", "signature": None, "is_bug": False}
        frames = _ROSLYN_FRAME_RE.findall(text)
        top = frames[0] if frames else "?"
        name = m.group(1).rsplit(".", 1)[-1]
        return {"kind": "roslyn", "signature": f"ROSLYN: {name} at {top}", "is_bug": True}
    if _STACK_OVERFLOW_RE.search(text):
        return {"kind": "stack_overflow", "signature": None, "is_bug": False}
    return {"kind": "clean", "signature": None, "is_bug": False}


_RESULT_RE = re.compile(r"^FFE-RESULT (\S+) (\S+)$", re.M)
# Stack frames: optimised code inlines, so a printed stack trace differs
# legitimately between the two runs.
_STACKLINE_RE = re.compile(r"^\s+at .*$|^\s*--- End of .*$", re.M)


def results(stdout):
    """{entry label: outcome} from the runner's FFE-RESULT lines."""
    return dict(_RESULT_RE.findall(stdout or ""))


_NATIVE_MISSING_RE = re.compile(r"\b(?:DllNotFound|EntryPointNotFound)Exception\b")


def compare_runs(ref_out, test_out, facts=None):
    """A miscompilation verdict from a MinOpts run's and an optimised
    run's stdout, or None. Both runs must have finished (FFE-DONE)."""
    facts = facts or {}
    if facts.get("nondeterministic") or facts.get("uses_unsafe"):
        return None
    if "FFE-DONE" not in (ref_out or "") or "FFE-DONE" not in (test_out or ""):
        return None
    # The tests' native libraries are not built. A missing one is raised
    # when the P/Invoke is bound, and a [SuppressGCTransition] P/Invoke is
    # bound when its *caller* is compiled: by MinOpts always, by the
    # optimiser only if the call survives dead-code elimination. So where
    # the exception surfaces, and whether it does, follows the JIT
    # configuration without anything being miscompiled.
    if _NATIVE_MISSING_RE.search(ref_out) or _NATIVE_MISSING_RE.search(test_out):
        return None
    ra, rb = results(ref_out), results(test_out)
    for label, a in ra.items():
        b = rb.get(label)
        if b is None or a == b or "timeout" in (a, b):
            continue
        # An exception both runs agree is an exception is not compared by
        # type when it is a resource failure.
        if any(x in a + b for x in ("OutOfMemory", "InsufficientExecutionStack", "StackOverflow")):
            continue
        return {"kind": "miscompile", "is_bug": True,
                "signature": f"RYUJIT-DIFF: {_kind(a)} vs {_kind(b)}",
                "detail": f"{label}: minopts {a} / opt {b}"}
    # Line lists, not the substituted text: a frame line removed by the
    # substitution left a blank line in its place, so a frame the
    # optimised run inlined away shifted every later line.
    la = [l for l in _STACKLINE_RE.sub("", _RESULT_RE.sub("", ref_out)).splitlines() if l.strip()]
    lb = [l for l in _STACKLINE_RE.sub("", _RESULT_RE.sub("", test_out)).splitlines() if l.strip()]
    if la != lb:
        i = next((k for k in range(min(len(la), len(lb))) if la[k] != lb[k]), min(len(la), len(lb)))
        return {"kind": "miscompile", "is_bug": True, "signature": "RYUJIT-DIFF: stdout",
                "detail": f"line {i + 1}: minopts {la[i] if i < len(la) else '<eof>'!r} / "
                          f"opt {lb[i] if i < len(lb) else '<eof>'!r}"}
    return None


def _kind(outcome):
    return outcome.split("=", 1)[0] if outcome.startswith("ret=") else outcome.rsplit(".", 1)[-1]


# ---------------------------------------------------------------------------
# Seed analysis
# ---------------------------------------------------------------------------

_UNSAFE_RE = re.compile(r"\bunsafe\b|\bUnsafe\.|\bMarshal\.|\bNativeMemory\b|\bMemoryMarshal\b"
                        r"|\bdelegate\s*\*|\bSkipLocalsInit\b|\bfixed\s*\(|\bGCHandle\b")
# Also `__arglist`: the vararg calling convention exists only on Windows,
# and CoreCLR on Unix rejects a method using it with InvalidProgram (its
# tests gate on PlatformDetection.IsVarArgSupported, which the runner does
# not evaluate).
_EMIT_RE = re.compile(r"System\.Reflection\.Emit|\bILGenerator\b|\bDynamicMethod\b|\bInlineIL\b"
                      r"|\b__arglist\b")
# What makes two runs of one program differ without a miscompilation:
# time, threads, the GC, identity hash codes, unseeded randomness, stack
# shape (inlining), the JIT's own counters, and operations whose result is
# explicitly platform- or implementation-defined (…Native, …Unsafe,
# …Estimate), which the JIT's constant folding may resolve differently
# from the instruction.
_NONDET_RE = re.compile(
    r"\bStopwatch\b|\bDateTime\b|\bTickCount|\bThread\b|\bTask\.(?:Run|Delay|Factory)\b|\bParallel\b"
    r"|\bThreadPool\b|\bTimer\b|\bGC\.|\bWeakReference\b|\bConditionalWeakTable\b|~\s*\w+\s*\(\s*\)"
    r"|\bGetHashCode\b|\bHashCode\b|\bnew\s+Random\s*\(\s*\)|\bRandom\.Shared\b|\bGuid\.NewGuid\b"
    r"|\bStackTrace\b|\bStackFrame\b|\bJitInfo\b|\bEnvironment\.(?!NewLine\b)\w+|\bProcess\b"
    r"|\b\w+(?:Native|Unsafe|Estimate)\s*\(|\bIsHardwareAccelerated\b|\bRuntimeFeature\b"
    r"|\bDebugger\b|\bAppDomain\b|\bAssemblyLoadContext\b"
    # A static field initialiser with a side effect (`= ++Counter`): in a
    # class without a static constructor (beforefieldinit) the runtime may
    # run it at any point before the first access, and optimised code
    # runs it at a different point than MinOpts does.
    r"|\bstatic\s+(?:readonly\s+)?[\w.<>\[\],?]+\s+\w+\s*=\s*(?:\+\+|--)\s*\w"
    r"|\bstatic\s+(?:readonly\s+)?[\w.<>\[\],?]+\s+\w+\s*=\s*[\w.]+\s*(?:\+\+|--)\s*;")


def analyze_seed(content, filename=""):
    """Facts about a .cs file that decide how its output is judged."""
    text = content or ""
    return {
        "uses_unsafe": bool(_UNSAFE_RE.search(text)),
        "emits_il": bool(_EMIT_RE.search(text)),
        "nondeterministic": bool(_NONDET_RE.search(text)),
        "line_count": text.count("\n") + 1,
    }
