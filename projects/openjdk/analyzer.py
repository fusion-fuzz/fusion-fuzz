"""
projects/openjdk/analyzer.py — the OpenJDK-specific analysis half of the
adapter.

Two kinds of analysis, both consumed by projects/openjdk/driver.py:

  * Output analysis (classify): decide whether what javac and the JVM
    printed is a bug, and what to call it.
  * Seed analysis (analyze_seed): the facts about a .java file that
    decide how it must be compiled and run, chiefly what its jtreg tags
    ask for.

They are pure functions of text, kept apart from driver.py so they can be
tested without a JDK.

What a finding looks like
-------------------------
Every one of these was checked against the source of the pinned checkout,
not written from memory:

  HotSpot fatal error (src/hotspot/share/utilities/vmError.cpp), printed
  to stdout and to the hs_err file:

      # A fatal error has been detected by the Java Runtime Environment:
      #
      #  Internal Error (/.../src/hotspot/share/opto/loopnode.cpp:1234), pid=1, tid=2
      #  assert(cond) failed: message

  `assert`/`guarantee`/`fatal`/`ShouldNotReachHere` (utilities/debug.hpp)
  all arrive as "Internal Error (file:line)" followed by a one-line
  detail. A signal arrives as `#  SIGSEGV (0xb) at pc=...` with the frame
  it happened in under "# Problematic frame:". The build is fastdebug,
  so asserts are compiled in; that is where most findings come from.

  javac crash (com.sun.tools.javac.main.Main, compiler.properties'
  `msg.bug`): "An exception has occurred in the compiler (VERSION).",
  then the Java stack. javac exits 4 (Main.Result.ABNORMAL).

  Bytecode javac produced that the JVM rejects: java.lang.VerifyError or
  ClassFormatError. A finding only when the program did not generate
  bytecode itself — the runtime test suite does so on purpose.

What is not a finding: the JVM running out of memory, threads or code
cache ("There is insufficient memory", OutOfMemoryError,
StackOverflowError), an ordinary compile error, a Java exception, a
timeout, an option the VM rejects.
"""

import re

# ---------------------------------------------------------------------------
# Output analysis
# ---------------------------------------------------------------------------

_FATAL_HEADER = "# A fatal error has been detected by the Java Runtime Environment"

# Shapes that mean the machine (or our own cap) ran out of something.
_RESOURCE_RE = re.compile(
    r"There is insufficient memory for the Java Runtime Environment"
    r"|Native memory allocation \((?:mmap|malloc)\) failed"
    r"|java\.lang\.OutOfMemoryError"
    r"|Out of Memory Error"
    r"|OutOfMemory encountered"
    r"|unable to create native thread"
    r"|pthread_create failed"
    r"|Cannot create worker GC thread"
    r"|CodeCache is full"
    r"|The system is out of resources"
    r"|java\.lang\.StackOverflowError"
    r"|failed to map \d+ bytes"
    r"|Could not reserve enough space"
    r"|Too small (?:new|initial) heap",
    re.IGNORECASE)

#  Internal Error (/path/src/hotspot/share/opto/node.cpp:123), pid=1, tid=2
_INTERNAL_RE = re.compile(r"^#\s+Internal Error \(([^)]*?):(\d+)\)", re.M)
#  assert(x) failed: msg   /  guarantee(x) failed: msg  /  fatal error: msg
#  Error: ShouldNotReachHere()
# The line right after it is `#  <message>: <detail>` (vmError.cpp,
# "printing error message").
_DETAIL_RE = re.compile(r"^#\s+(\S.*)$", re.M)
#  SIGSEGV (0xb) at pc=0x00007f..., pid=1, tid=2
# A heap-verification failure: a GC's own consistency checks, or the oop
# and klass sanity checks every GC barrier runs, and Unsafe's own bounds
# assert on an offset applied to the wrong base.
_HEAP_CHECK_RE = re.compile(r"^share/gc/|^share/prims/unsafe\.cpp|\boop\b|[Oo]bject should be|klass|not in heap|is_oop|"
                            r"assert_correct|marked|forwarded")
# Any VM check failing under an Unsafe entry point (an alignment assert
# while decoding the reference Unsafe_GetReference read at a fused-in
# offset, say) is about the address the program passed.
_UNSAFE_FRAME_RE = re.compile(r"^V\s+\[libjvm\.so\+0x[0-9a-f]+\]\s+Unsafe_\w+\(", re.M)
_SIGNAL_RE = re.compile(r"^#\s+(SIG[A-Z]+) \(0x[0-9a-f]+\) at pc=", re.M)
# # Problematic frame:
# # V  [libjvm.so+0x1234]  PhaseIdealLoop::build_loop_late(...)+0x56
# # J 123 c2 Foo.bar(I)I (12 bytes) @ 0x... [0x...+0x...]
_FRAME_RE = re.compile(r"^# Problematic frame:\s*\n#\s+(.+)$", re.M)

_JAVAC_CRASH_RE = re.compile(r"An exception has occurred in the compiler")
_JAVAC_EXC_RE = re.compile(r"^((?:java|jdk|com\.sun)\.[\w.$]+(?:Exception|Error))(?::\s*([^\n]*))?$", re.M)
_JAVAC_FRAME_RE = re.compile(r"^\s+at (jdk\.compiler/[\w.$/]+\.[\w$<>]+)\(", re.M)

_VERIFY_RE = re.compile(r"java\.lang\.(VerifyError|ClassFormatError)(?::\s*([^\n]*))?")

_VOLATILE = [
    (re.compile(r"0x[0-9a-fA-F]+"), "0xADDR"),
    (re.compile(r"\+0x\w+"), ""),
    (re.compile(r"\bpid=\d+, tid=\d+"), ""),
    # Fusion's rename suffixes: `Test_d1a2b3c`, `ffl$decl_d1a2b3`.
    (re.compile(r"_h?[bd][0-9a-f]{6}\d*\b"), "_TAG"),
    (re.compile(r"\b\d{3,}\b"), "N"),
    (re.compile(r"\s+"), " "),
]


def _normalize(text):
    text = text or ""
    for rx, repl in _VOLATILE:
        text = rx.sub(repl, text)
    return text.strip()[:180]


def _frame(text):
    m = _FRAME_RE.search(text)
    if not m:
        return None
    frame = m.group(1)
    # `V  [libjvm.so+0x..]  Func(args)+0x..` -> Func; `J 12 c2 Foo.bar(I)I ...`
    # -> the compiled method, which is per-input: keep only the kind.
    mm = re.match(r"V\s+\[[^\]]*\]\s+([^(]+)", frame)
    if mm:
        return "V " + mm.group(1).strip()
    mm = re.match(r"([JjAvC])\s+(?:\d+\s+)?(c1|c2|jvmci)?", frame)
    if mm:
        return " ".join(x for x in (mm.group(1), mm.group(2)) if x) + " (compiled Java)"
    return _normalize(frame)[:80]


def is_resource_exhaustion(output):
    return bool(_RESOURCE_RE.search(output or ""))


def classify(output, facts=None):
    """Categorise javac's and the JVM's combined output.

    Returns {kind, signature, is_bug}. kind is one of "assert", "signal",
    "javac", "verify", "resource", "clean".
    """
    text = output or ""
    facts = facts or {}

    def hit(kind, sig):
        return {"kind": kind, "signature": sig, "is_bug": True}

    if _FATAL_HEADER in text:
        # An hs_err for running out of native memory is the JVM reporting
        # the machine, not a defect.
        if re.search(r"^#\s+(?:There is insufficient memory|Native memory allocation)", text, re.M) \
                or "OutOfMemory encountered" in text:
            return {"kind": "resource", "signature": None, "is_bug": False}
        m = _INTERNAL_RE.search(text)
        if m:
            path = m.group(1)
            src = path.split("/src/hotspot/", 1)[-1] if "/src/hotspot/" in path else path.rsplit("/", 2)[-1]
            nl = text.find("\n", m.end())
            d = _DETAIL_RE.match(text, nl + 1) if nl != -1 else None
            detail = _normalize(d.group(1)) if d else ""
            if facts.get("uses_unsafe") and (_HEAP_CHECK_RE.search(f"{src} {detail}")
                                             or _UNSAFE_FRAME_RE.search(text)):
                # Unsafe writes a reference at an offset into whatever
                # base it is given, and fusion hands it the other seed's
                # objects: the heap verifier then reports corruption the
                # program made itself (seen: Shenandoah's "Object should
                # be in active region area" after dataflow fusion passed a
                # host object as a CAS test's base).
                return {"kind": "unsafe_heap", "signature": None, "is_bug": False}
            return hit("assert", f"HOTSPOT: {src}:{m.group(2)} {detail}".strip())
        m = _SIGNAL_RE.search(text)
        if m and facts.get("uses_unsafe"):
            # Unsafe takes raw addresses and offsets; a fused program
            # passes whatever value the other seed had, and the VM is
            # entitled to fault on it.
            return {"kind": "unsafe_signal", "signature": None, "is_bug": False}
        if m:
            frame = _frame(text) or "?"
            return hit("signal", f"HOTSPOT: {m.group(1)} in {frame}")
        return hit("assert", "HOTSPOT: fatal error " + _normalize(text.split(_FATAL_HEADER, 1)[1][:200]))

    if _JAVAC_CRASH_RE.search(text):
        if is_resource_exhaustion(text):
            return {"kind": "resource", "signature": None, "is_bug": False}
        exc = _JAVAC_EXC_RE.search(text)
        frames = _JAVAC_FRAME_RE.findall(text)
        top = frames[0].split("/", 1)[-1] if frames else "?"
        name = exc.group(1).rsplit(".", 1)[-1] if exc else "Exception"
        msg = _normalize(exc.group(2)) if exc and exc.group(2) else ""
        return hit("javac", f"JAVAC: {name}: {msg[:80]} at {top}".replace(":  at", ": at"))

    m = _VERIFY_RE.search(text)
    if m and not facts.get("generates_bytecode"):
        return hit("verify", f"VERIFY: {m.group(1)}: {_normalize(m.group(2) or '')[:120]}")

    if is_resource_exhaustion(text):
        return {"kind": "resource", "signature": None, "is_bug": False}
    return {"kind": "clean", "signature": None, "is_bug": False}


# ---------------------------------------------------------------------------
# Seed analysis
# ---------------------------------------------------------------------------

# `@run main/othervm -XX:+Foo -Dx=y pkg.Class arg1` and the other launch
# actions. Tags continue across ` * ` comment lines until the next `@`.
_TAG_RE = re.compile(r"@(run|modules|requires|library|compile|build|enablePreview)\b([^@]*)", re.S)

# VM options a seed's @run line may carry that this driver must not pass.
_DENY_OPT_RE = re.compile(
    r"^-(?:XX:[+-]?(?:CompileCommand|CompileOnly|CompileCommandFile|ErrorFile|"
    r"CrashOnOutOfMemoryError|HeapDumpOnOutOfMemoryError|HeapDumpPath|"
    r"(?:Print|Trace|Log)\w*|WhiteBoxAPI|SharedArchiveFile|ArchiveClassesAtExit|"
    r"DumpLoadedClassList|SharedClassListFile|StartFlightRecording|FlightRecorder\w*|"
    r"ReplayDataFile|ReplayCompiles|ShowMessageBoxOnError|OnError|OnOutOfMemoryError|"
    r"Abort\w*|CICrashAt|StopInterpreterAt|CIStart\w*|CIStop\w*|ErrorHandlerTest|"
    r"TestCrashInErrorHandler|TestSafeFetchInErrorHandler|SuppressFatalErrorMessage|"
    r"ErrorLogTimeout|UseOSErrorReporting|MallocLimit|DieOnSafepointTimeout|"
    r"CrashGCForDumpingJavaThread|VMThreadStackSize|ThreadStackSize|CompilerThreadStackSize|"
    r"MaxRAM\w*|InitialRAM\w*|MaxHeapSize|InitialHeapSize|MinHeapSize|MaxDirectMemorySize|"
    r"NativeMemoryTracking|ExitOnOutOfMemoryError|DisableAttachMechanism|"
    # Node limits come paired with the test's own CompileOnly scope, which
    # is dropped above: applied to the whole JDK, MaxNodeLimit=1000 makes
    # C2 assert in JDK internals (JDK-8387067 and its siblings) whatever
    # the program is.
    r"MaxNodeLimit|NodeLimitFudgeFactor)\b"
    r"|X(?:mx|ms|mn|ss|bootclasspath\S*|share:dump|log\S*|check\S*|debug|runjdwp\S*|verify\S*)"
    r"|agentlib\S*|agentpath\S*|javaagent\S*|Djava\.security\.manager\S*"
    r"|Djava\.library\.path\S*|Dtest\.\S*|-add-modules|-patch-module|-upgrade-module-path"
    r"|-module-path|p\b|cp\b|classpath\b|-class-path|-enable-native-access\S*|-limit-modules"
    r"|showversion|version|verbose\S*|-show-version)")

_GENERATES_BYTECODE_RE = re.compile(
    r"\b(?:defineClass|defineHiddenClass|ClassWriter|ClassFile\b|ClassReader|"
    r"jdk\.internal\.org\.objectweb|java\.lang\.classfile|ByteCodeLoader|"
    r"InMemoryJavaCompiler|ClassBuilder|CodeBuilder|\.jasm\b|\.jcod\b|"
    r"VerifyError|ClassFormatError)")


def _clean_tag_body(body):
    # Drop the ` * ` comment gutter and fold continuation lines.
    lines = [re.sub(r"^\s*\*+\s?", "", ln) for ln in body.splitlines()]
    return " ".join(ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("*/")).split("*/")[0].strip()


def run_options(body):
    """VM options of one `@run main[/othervm][/timeout=N] ... Class args`
    action, up to the class name, minus what the driver must control."""
    parts = body.split()
    if not parts or not parts[0].startswith("main"):
        return None
    opts = []
    for tok in parts[1:]:
        if not tok.startswith("-"):
            break
        if "${" in tok or _DENY_OPT_RE.match(tok):
            continue
        opts.append(tok)
    return opts


def module_exports(body):
    """`@modules java.base/jdk.internal.misc:+open jdk.incubator.vector` ->
    [("java.base", "jdk.internal.misc", True), ("jdk.incubator.vector",
    None, False)]; a whole-module entry becomes --add-modules."""
    out = []
    for tok in body.split():
        mm = re.match(r"([\w.]+)/([\w.]+)(?::(\+?open))?$", tok)
        if mm:
            out.append((mm.group(1), mm.group(2), bool(mm.group(3))))
        elif re.match(r"(?:java|jdk)(?:\.[a-z][a-z0-9_]*)+$", tok):
            out.append((tok, None, False))       # a whole module
    return out


def analyze_seed(content, filename=""):
    """Facts the driver needs about one .java file (seed or fused child)."""
    text = content or ""
    runs, exports, enable_preview = [], [], False
    requires = []
    for m in _TAG_RE.finditer(text):
        tag, body = m.group(1), _clean_tag_body(m.group(2))
        if tag == "run":
            opts = run_options(body)
            if opts is not None:
                runs.append(opts)
                if "--enable-preview" in body:
                    enable_preview = True
        elif tag == "modules":
            exports.extend(module_exports(body))
        elif tag == "enablePreview":
            enable_preview = True
        elif tag == "requires":
            requires.append(body)
        elif tag == "compile" and "--enable-preview" in body:
            enable_preview = True
    return {
        "run_options": runs,
        "exports": list(dict.fromkeys(exports)),
        "enable_preview": enable_preview,
        "requires": requires,
        "generates_bytecode": bool(_GENERATES_BYTECODE_RE.search(text)),
        "uses_unsafe": "Unsafe" in text,
        "line_count": len(text.splitlines()),
    }
