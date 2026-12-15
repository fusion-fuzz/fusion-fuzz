"""
projects/kotlin/analyzer.py — decide whether a kotlinc or JVM run is a bug.

Three oracles, in the order the driver meets them:

  * The compiler failed internally. kotlinc maps an exception escaping the
    frontend or backend to ExitCode.INTERNAL_ERROR (rc 2), and reports it
    as `exception: <Throwable>` with the stack, or, from the JVM backend,
    as "Backend Internal error: Exception during IR lowering" naming the
    root cause and the frame that threw it. The JVM the compiler runs on
    has assertions on (-ea), so the compiler's own `assert`/`check` calls
    count. Running out of memory or stack is not a finding: a fused
    program can nest deeply enough to exhaust either legitimately.
  * The compiler's IR validator (-Xverify-ir=error) rejected the IR it
    built: "[IR VALIDATION]" errors are the backend's invariants failing.
  * The class files kotlinc wrote do not link: the JVM's verifier rejects
    them (VerifyError, ClassFormatError), or a call or field access names
    a member that does not exist as written (the IncompatibleClassChange
    family), or an invokedynamic's bootstrap fails. A program cannot
    cause these from source; the bytecode is wrong.

compare_runs adds a fourth: the same child compiled with and without the
backend's bytecode optimisations must return the same thing from every
`box`.

This module only judges. Running things is projects/kotlin/driver.py.
"""

import re

# -- compiler -----------------------------------------------------------------

_RESOURCE_RE = re.compile(r'java\.lang\.(?:OutOfMemoryError|StackOverflowError)|'
                          r'GC overhead limit exceeded|Java heap space|Metaspace')
_EXCEPTION_RE = re.compile(r'^(?:exception|error): ((?:[\w$]+\.)+[\w$]*(?:Exception|Error|Throwable)'
                           r'[\w$]*)(?::\s*(.*))?$', re.M)
_ROOT_CAUSE_RE = re.compile(r'The root cause ((?:[\w$]+\.)+[\w$]+) was thrown at: ([\w$.<>]+)'
                            r'(?:\(([\w.]+):\d+\))?(?::\s*(.*))?')
_FRAME_RE = re.compile(r'^\s+at ((?:[\w$]+\.)+[\w$<>]+)\(([^)]*)\)', re.M)
_IR_VALIDATION_RE = re.compile(r'\[IR VALIDATION\][^\n]*?:\s*(.*)')
_BACKEND_RE = re.compile(r'Backend Internal error: (.*)')

# Frames that report an error rather than detect it: the signature names
# the first frame below them.
_HELPER_FRAME_RE = re.compile(
    r'^(?:java\.|kotlin\.(?!.*jetbrains)|jdk\.|sun\.|'
    r'org\.jetbrains\.kotlin\.utils\.(?:exceptions|ExceptionUtils|addToStdlib)|'
    r'org\.jetbrains\.kotlin\.util\.(?:Exception|SourceCodeAnalysisException)|'
    r'org\.jetbrains\.kotlin\.(?:utils\.)?(?:\w+\.)*\w*(?:Exceptions?Kt|AttachmentsKt|ErrorUtilsKt)\.|'
    r'org\.jetbrains\.kotlin\.(?:\w+\.)*(?:KotlinExceptionWithAttachments|ExceptionAttachmentBuilder))')


def _normalize(msg):
    """Keep what names the failure; drop what names this child."""
    msg = (msg or "").strip()
    msg = re.sub(r'\b(?:file|File)://\S+|/\S+\.kt\b', '<file>', msg)
    msg = re.sub(r'\b[\w$]*_[bdh][A-Za-z0-9_]{1,8}\b', '<id>', msg)
    msg = re.sub(r'@[0-9a-f]{5,}', '@<h>', msg)
    msg = re.sub(r'\b\d+\b', 'N', msg)
    msg = re.sub(r'\s+', ' ', msg)
    return msg[:160]


def _first_compiler_frame(text, start=0):
    for m in _FRAME_RE.finditer(text, start):
        frame = m.group(1)
        if frame.startswith("org.jetbrains.kotlin") and not _HELPER_FRAME_RE.match(frame):
            return frame
    for m in _FRAME_RE.finditer(text, start):
        if m.group(1).startswith("org.jetbrains.kotlin"):
            return m.group(1)
    return ""


def classify_compile(output, rc):
    """Verdict on one kotlinc invocation: {kind, signature, is_bug}."""
    text = output or ""
    m = _IR_VALIDATION_RE.search(text)
    if m:
        return {"kind": "ir_validation", "is_bug": True,
                "signature": f"KOTLINC-IR-VALIDATION: {_normalize(m.group(1))}"}
    if rc == 0:
        return {"kind": "clean", "signature": None, "is_bug": False}
    if rc == 137 or _RESOURCE_RE.search(text):
        return {"kind": "resource", "signature": None, "is_bug": False}
    if rc == 2 or _BACKEND_RE.search(text) or re.search(r'^exception: ', text, re.M):
        rc_m = _ROOT_CAUSE_RE.search(text)
        if rc_m:
            exc = rc_m.group(1).rsplit(".", 1)[-1]
            frame = rc_m.group(2)
            detail = _normalize(rc_m.group(4))
        else:
            em = _EXCEPTION_RE.search(text)
            exc = em.group(1).rsplit(".", 1)[-1] if em else "InternalError"
            detail = _normalize(em.group(2)) if em else ""
            frame = _first_compiler_frame(text, em.start() if em else 0)
        frame = ".".join(frame.split(".")[-2:]) if frame else "?"
        sig = f"KOTLINC: {exc} at {frame}" + (f": {detail}" if detail else "")
        return {"kind": "compiler_crash", "signature": sig, "is_bug": True}
    return {"kind": "rejected", "signature": None, "is_bug": False}


# -- the compiled program ---------------------------------------------------------

_LINKAGE = (r'VerifyError|ClassFormatError|IncompatibleClassChangeError|AbstractMethodError|'
            r'NoSuchMethodError|NoSuchFieldError|IllegalAccessError|InstantiationError|'
            r'BootstrapMethodError|LambdaConversionException|WrongMethodTypeException|'
            r'UnsupportedClassVersionError|ClassCircularityError')
_LINKAGE_RE = re.compile(r'(?:^|\s|:)((?:java\.lang\.(?:invoke\.)?)(' + _LINKAGE + r'))(?::\s*([^\n]*))?', re.M)
_JVM_CRASH_RE = re.compile(r'^# A fatal error has been detected by the Java Runtime Environment', re.M)
_PROBLEM_FRAME_RE = re.compile(r'^# Problematic frame:\n#\s*(.*)$', re.M)


def classify_run(output, rc, facts=None):
    """Verdict on running the child's box functions."""
    text = output or ""
    if _JVM_CRASH_RE.search(text):
        fm = _PROBLEM_FRAME_RE.search(text)
        return {"kind": "jvm_crash", "is_bug": True,
                "signature": f"JVM-CRASH: {_normalize(fm.group(1)) if fm else 'unknown frame'}"}
    m = _LINKAGE_RE.search(text)
    if m:
        name, detail = m.group(2), m.group(3) or ""
        # The child's own code throws none of these, but the stdlib on
        # the runtime classpath can be older than what the compiler
        # targets: a missing stdlib member is a setup mismatch.
        if name == "NoSuchMethodError" and re.search(r"kotlin[./](?:collections|text|ranges|io|"
                                                     r"sequences|comparisons|time|random)", detail):
            return {"kind": "stdlib_mismatch", "signature": None, "is_bug": False}
        return {"kind": "linkage", "is_bug": True,
                "signature": f"KOTLIN-BYTECODE: {name}: {_normalize(_strip_types(detail))}"}
    if rc == 137 or _RESOURCE_RE.search(text):
        return {"kind": "resource", "signature": None, "is_bug": False}
    return {"kind": "clean", "signature": None, "is_bug": False}


def _strip_types(detail):
    """Drop the child's own class names (they carry the seed ids)."""
    return re.sub(r"'[^']*'", "'<sig>'", detail) if len(detail) > 80 else detail


# -- differential ---------------------------------------------------------------

_RESULT_RE = re.compile(r'^FFL-RESULT (\S+) (.*)$', re.M)


def results(output):
    # An object's default toString carries its identity hash, and a
    # lambda's class name the address of its hidden class
    # (`TKt$$Lambda/0x00007f6978001c08`).
    def norm(v):
        v = re.sub(r'@[0-9a-f]{4,}\b', '@<h>', v.strip())
        return re.sub(r'/0x[0-9a-f]+\b', '/0x<a>', v)
    return {m.group(1): norm(m.group(2)) for m in _RESULT_RE.finditer(output or "")}


def _outcome_kind(v):
    """`ret` for a returned value, the exception's simple name otherwise."""
    return "ret" if v.startswith("ret=") else v.split("=", 1)[-1].rsplit(".", 1)[-1]


def compare_runs(ref_out, test_out, facts=None):
    """A box function that returns or throws differently between the two
    compilations is a miscompilation in one of them."""
    ref, test = results(ref_out), results(test_out)
    if not ref or not test or "FFL-DONE" not in (ref_out or "") or "FFL-DONE" not in (test_out or ""):
        return None
    for name in sorted(set(ref) & set(test)):
        if ref[name] != test[name]:
            return {"kind": "miscompile", "is_bug": True,
                    "signature": f"KOTLIN-DIFF: {_outcome_kind(ref[name])} vs {_outcome_kind(test[name])}",
                    "detail": f"{name}: {ref[name]!r} (reference) vs {test[name]!r}"}
    return None


# -- seed facts -------------------------------------------------------------------

_NONDET_RE = re.compile(
    r'\bSystem\.(?:nanoTime|currentTimeMillis|identityHashCode|getProperty|getenv)\b|'
    r'\bRandom\b|\bhashCode\s*\(|\bThread\b|\bWeakReference\b|\bSoftReference\b|\bSystem\.gc\b|'
    r'\bRuntime\b|\bstackTrace\b|\bStackTrace|\bLocalDate|\bInstant\b|\bClock\b|\bUUID\b|'
    r'===|!==|\bdeclaredMethods\b|\bdeclaredFields\b|\bassert\s*\(')
_DIRECTIVE_RE = re.compile(r'^//\s*([A-Z][A-Z0-9_]+)\s*(?::\s*(.*))?$', re.M)


def directives(content):
    out = {}
    for m in _DIRECTIVE_RE.finditer(content or ""):
        out.setdefault(m.group(1), []).append((m.group(2) or "").strip())
    return out


def analyze_seed(content, filename=""):
    content = content or ""
    d = directives(content)
    return {
        "directives": d,
        "with_reflect": "WITH_REFLECT" in d or "FULL_JDK" in d and "kotlin.reflect" in content,
        "nondeterministic": bool(_NONDET_RE.search(content)),
        "line_count": content.count("\n") + 1,
    }
