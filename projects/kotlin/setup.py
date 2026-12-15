"""
projects/kotlin/setup.py — build the Kotlin compiler and collect seeds.

The target is kotlinc, the K2 frontend and the JVM IR backend, built from
JetBrains/kotlin master with `./gradlew dist` (kotlin-src/dist/kotlinc).
Until that build exists, a released distribution unpacked into
dl/kotlinc stands in for it; FFL_KOTLIN_HOME overrides both.

Compiling a child with a fresh kotlinc costs 6-7 s of JVM start-up and
class loading per file, so the driver keeps one warm compiler per worker:
server/KcServer.java, built here, loads K2JVMCompiler once and compiles
each request in the same process (0.5-1 s each).

Seeds are the compiler's own JVM box tests, compiler/testData/codegen/box:
one file each, top-level declarations and a `fun box(): String` that
returns "OK". Multi-file and multi-module tests, coroutine tests (they
need the test suite's helper library), tests for other backends and tests
the JVM backend ignores are skipped.

Environment knobs:
  FFL_KOTLIN_REPO / FFL_KOTLIN_BRANCH   where to clone from
  FFL_KOTLIN_HOME                       a kotlinc distribution to use instead
"""

import os
import re
import shutil
import subprocess

REPO = os.environ.get("FFL_KOTLIN_REPO", "https://github.com/JetBrains/kotlin.git")
BRANCH = os.environ.get("FFL_KOTLIN_BRANCH", "master")


def _run(cmd, cwd=None, env=None):
    print(f"[run] {cmd[:300]}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd, env=env)


def kotlin_home(project_root):
    """The kotlinc distribution: FFL_KOTLIN_HOME, the master build, or the
    downloaded release, in that order."""
    env = os.environ.get("FFL_KOTLIN_HOME")
    if env:
        return env
    for cand in (os.path.join(project_root, "kotlin-src", "dist", "kotlinc"),
                 os.path.join(project_root, "dl", "kotlinc")):
        if os.path.isfile(os.path.join(cand, "lib", "kotlin-compiler.jar")):
            return cand
    return os.path.join(project_root, "dl", "kotlinc")


def server_dir(project_root):
    return os.path.join(project_root, "server", "bin")


def java_bin(version="21"):
    home = os.environ.get(f"JDK_{version}_0") or os.environ.get("JAVA_HOME")
    return os.path.join(home, "bin", "java") if home else "java"


def _build_server(project_root, home):
    out = server_dir(project_root)
    os.makedirs(out, exist_ok=True)
    javac = java_bin("21")[:-len("java")] + "javac" if os.sep in java_bin("21") else "javac"
    _run(f"{javac} -cp {home}/lib/kotlin-compiler.jar -d {out} "
         f"{os.path.join(project_root, 'server', 'KcServer.java')}")


# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------

_BOX_RE = re.compile(r'^(?:@\w+\s+)*fun\s+box\s*\(\s*\)', re.M)
# A test made of several files or modules: its parts only compile together.
_MULTI_RE = re.compile(r'^//\s*(?:FILE|MODULE)\s*:', re.M)
# Backends: a test runs on the JVM unless it names other targets only, or
# the JVM (IR) backend is listed as ignoring it.
_TARGET_RE = re.compile(r'^//\s*TARGET_BACKEND\s*:\s*(.*)$', re.M)
_IGNORE_RE = re.compile(r'^//\s*(?:IGNORE_BACKEND|IGNORE_BACKEND_K2|DONT_TARGET_EXACT_BACKEND|'
                        r'IGNORE_BACKEND_K2_MULTI_MODULE|IGNORE_INLINER)\s*:\s*(.*)$', re.M)
# Directives naming test-infrastructure state the driver does not
# reproduce: the coroutine helper library, compiler configuration keys,
# old language/API versions, JDK preview features.
_UNSUPPORTED_RE = re.compile(
    r'^//\s*(?:WITH_COROUTINES|KOTLIN_CONFIGURATION_FLAGS|LANGUAGE_VERSION|API_VERSION|'
    r'ENABLE_JVM_PREVIEW|ASSERTIONS_MODE|WITH_HELPERS|JVM_ABI_K1_K2_DIFF_EXPECTED|'
    r'USE_JAVAC|CHECK_STATE_MACHINE|NO_STDLIB|STDLIB_COMPILED|'
    r'SKIP_KT_DUMP|MODULE_KIND|DUMP_EXTERNAL_CLASS|COMPILER_ARGUMENTS|JAVAC_OPTIONS|'
    r'FOREIGN_ANNOTATIONS|PLATFORM_DEPENDANT_METADATA)\b', re.M)
_HELPERS_RE = re.compile(r'^import\s+helpers\.|\bfun\s+main\s*\(|\bsuspend\s+fun\s+box\b', re.M)
_MAX_SEED_BYTES = 40_000


def _jvm_runs(content):
    for m in _TARGET_RE.finditer(content):
        if not re.search(r'\bJVM(?:_IR)?\b', m.group(1)):
            return False
    for m in _IGNORE_RE.finditer(content):
        if re.search(r'\b(?:JVM|JVM_IR|ANY)\b', m.group(1)):
            return False
    return True


# The value-class tests are written once for the JVM and the other
# backends: the test runner puts `@JvmInline` where this placeholder is.
_JVM_INLINE_PLACEHOLDER = "OPTIONAL_JVM_INLINE_ANNOTATION"


def prepare_seed(content):
    return content.replace(_JVM_INLINE_PLACEHOLDER, "@JvmInline")


def seed_skip_reason(content):
    if not _BOX_RE.search(content):
        return "no top-level box()"
    if _MULTI_RE.search(content):
        return "multi-file"
    if not _jvm_runs(content):
        return "not run on the JVM"
    if _UNSUPPORTED_RE.search(content):
        return "unsupported directive"
    if _HELPERS_RE.search(content):
        return "needs a test helper"
    return None


def _collect_seeds(project_root, src):
    seeds = os.path.join(project_root, "seeds")
    shutil.rmtree(seeds, ignore_errors=True)
    os.makedirs(seeds)
    box = os.path.join(src, "compiler", "testData", "codegen", "box")
    copied, skipped = 0, {}
    for dirpath, _dirs, files in os.walk(box):
        for name in files:
            if not name.endswith(".kt"):
                continue
            path = os.path.join(dirpath, name)
            try:
                if os.path.getsize(path) > _MAX_SEED_BYTES:
                    skipped["too large"] = skipped.get("too large", 0) + 1
                    continue
                content = open(path, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            content = prepare_seed(content)
            why = seed_skip_reason(content)
            if why:
                skipped[why] = skipped.get(why, 0) + 1
                continue
            flat = os.path.relpath(path, box).replace(os.sep, "_")
            with open(os.path.join(seeds, flat), "w", encoding="utf-8") as f:
                f.write(content)
            copied += 1
    print(f"Collected {copied} Kotlin seeds into {seeds}; skipped: {skipped}")
    return copied


def _build_corpus(project_root):
    db = os.path.join(project_root, "corpus.db")
    if os.path.exists(db):
        os.remove(db)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ffl_kotlin_parser_setup", os.path.join(project_root, "parser.py"))
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    parser.collect_seeds(os.path.join(project_root, "seeds"))


# ---------------------------------------------------------------------------

def setup(project_root):
    project_root = os.path.abspath(project_root)
    src = os.path.join(project_root, "kotlin-src")
    if not os.path.isfile(os.path.join(src, "gradlew")):
        _run(f"git clone --depth=1 --filter=blob:none -b {BRANCH} {REPO} {src}")
    dist = os.path.join(src, "dist", "kotlinc", "lib", "kotlin-compiler.jar")
    if not os.environ.get("FFL_KOTLIN_HOME") and not os.path.isfile(dist):
        # The JDKs the build asks for by name (JDK_1_8, JDK_17_0, JDK_21_0)
        # are set by the Dockerfile.
        _run("./gradlew dist -Pkotlin.build.isObsoleteJdkOverrideEnabled=true "
             "--no-daemon -Dorg.gradle.jvmargs=-Xmx6g", cwd=src)
    home = kotlin_home(project_root)
    if not os.path.isfile(os.path.join(home, "lib", "kotlin-compiler.jar")):
        raise RuntimeError(f"no kotlinc distribution at {home}")
    print(f"kotlinc: {home}")
    _build_server(project_root, home)
    _collect_seeds(project_root, src)
    _build_corpus(project_root)
    print("Kotlin setup complete.")


def setup_cov(project_root):
    setup(project_root)
