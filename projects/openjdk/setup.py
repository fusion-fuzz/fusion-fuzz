"""
projects/openjdk/setup.py — fetch and build OpenJDK (javac + HotSpot).

Called by main.py as setup(project_root). Leaves a JDK image at
projects/openjdk/jdk-src/build/fastdebug/images/jdk plus a seed corpus
taken from OpenJDK's own jtreg tests.

The boot JDK
------------
Building OpenJDK needs a previous release's JDK. Which one is not fixed:
master accepts the versions listed in make/conf/version-numbers.conf, and
make/conf/github-actions.conf names the exact archive (with its sha256)
that OpenJDK's own CI builds with. That is what this downloads, so the
adapter keeps working when master moves to a new feature release.

Bug oracles, and why these
--------------------------
  --with-debug-level=fastdebug
      The whole point. An optimised build that keeps HotSpot's
      assert()/guarantee()/ShouldNotReachHere() checks and the develop
      flags the C2 stress modes live behind (-XX:+StressGCM and
      friends). A broken compiler invariant then stops the VM with
      `Internal Error (file.cpp:line) ... assert(cond) failed` in an
      hs_err report instead of silently miscompiling.

  --with-toolchain-type=clang
      core/toolchain.py's rule: every adapter builds with clang.

  ASan (FFL_JDK_ASAN=1, off by default)
      configure's --enable-asan. Off by default because the fastdebug
      asserts are where HotSpot's JIT bugs surface, and HotSpot relies
      on deliberate SIGSEGVs (implicit null checks, safepoint polls)
      that ASan's signal handling has to be told to leave alone.
"""

import hashlib
import multiprocessing
import os
import re
import shutil
import subprocess
import tarfile
import urllib.request

JDK_REPO = os.environ.get("FFL_JDK_REPO", "https://github.com/openjdk/jdk.git")
JDK_BRANCH = os.environ.get("FFL_JDK_BRANCH", "master")
CONF = "fastdebug"


def _run(cmd, cwd=None, env=None):
    print(f"[run] {cmd[:300]}")
    subprocess.run(["bash", "-c", cmd], check=True, cwd=cwd, env=env)


def _jobs():
    env = os.environ.get("FFL_JDK_JOBS")
    if env and env.isdigit() and int(env) > 0:
        return int(env)
    return max(1, min(multiprocessing.cpu_count() - 2, 16))


def jdk_home(project_root):
    return os.path.join(project_root, "jdk-src", "build", CONF, "images", "jdk")


# ---------------------------------------------------------------------------
# Boot JDK
# ---------------------------------------------------------------------------

def _boot_jdk_spec(src):
    """(url, sha256) of the Linux x64 boot JDK the checkout's CI uses."""
    conf = open(os.path.join(src, "make", "conf", "github-actions.conf")).read()
    url = re.search(r"^LINUX_X64_BOOT_JDK_URL=(\S+)", conf, re.M)
    sha = re.search(r"^LINUX_X64_BOOT_JDK_SHA256=(\S+)", conf, re.M)
    if not url or not sha:
        raise RuntimeError("make/conf/github-actions.conf names no Linux x64 boot JDK")
    return url.group(1), sha.group(1)


def _ensure_boot_jdk(project_root, src):
    url, sha = _boot_jdk_spec(src)
    root = os.path.join(project_root, "bootjdk")
    marker = os.path.join(root, ".sha256")
    if os.path.exists(marker) and open(marker).read().strip() == sha:
        homes = [d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "bin", "javac"))]
        if homes:
            return os.path.join(root, homes[0])
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    archive = os.path.join(root, "bootjdk.tar.gz")
    print(f"Downloading boot JDK {url}")
    urllib.request.urlretrieve(url, archive)
    h = hashlib.sha256()
    with open(archive, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != sha:
        raise RuntimeError(f"boot JDK checksum mismatch: {h.hexdigest()} != {sha}")
    with tarfile.open(archive) as t:
        t.extractall(root, filter="data")
    os.remove(archive)
    with open(marker, "w") as f:
        f.write(sha + "\n")
    homes = [d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "bin", "javac"))]
    if not homes:
        raise RuntimeError("boot JDK archive has no bin/javac")
    return os.path.join(root, homes[0])


def configure_args(boot_jdk):
    """The configure flags. See the module docstring for the reasoning."""
    args = [
        f"--with-boot-jdk={boot_jdk}",
        f"--with-debug-level={CONF}",
        "--with-toolchain-type=clang",
        "--with-jvm-variants=server",
        # A fuzzer never opens a window; this drops the X11 runtime
        # dependency of the built JDK (the headers are still needed).
        "--enable-headless-only",
        # Symbols in libjvm.so itself, so an hs_err report names the
        # frames rather than printing offsets.
        "--with-native-debug-symbols=internal",
        # A newer clang than OpenJDK's CI warns about new things; a
        # warning is no reason to stop a fuzzing build.
        "--disable-warnings-as-errors",
        f"--with-jobs={_jobs()}",
    ]
    if os.environ.get("FFL_JDK_ASAN", "0") == "1":
        args.append("--enable-asan")
    return " ".join(args)


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

# OpenJDK's own regression tests. hotspot/compiler is the JIT's suite and
# the most important; runtime and gc exercise the rest of the VM;
# langtools/javac is javac's; jdk/java/{lang,util} are the core library's,
# which is where most real Java code spends its time. Only standalone
# programs are kept (parser.py records what each one needs; config.yaml
# excludes the ones that need jtreg's test library).
CORPUS_DIRS = [
    "test/hotspot/jtreg/compiler",
    "test/hotspot/jtreg/runtime",
    "test/hotspot/jtreg/gc",
    "test/langtools/tools/javac",
    "test/jdk/java/lang",
    "test/jdk/java/util",
]

_MAX_SEED_BYTES = 128 * 1024
_MAIN_RE = re.compile(r"\bstatic\s+(?:public\s+)?void\s+main\s*\(")


def _collect_seeds(project_root, src):
    seeds = os.path.join(project_root, "seeds")
    shutil.rmtree(seeds, ignore_errors=True)
    os.makedirs(seeds, exist_ok=True)
    copied = skipped = 0
    for rel in CORPUS_DIRS:
        root = os.path.join(src, rel)
        n = 0
        for dirpath, _dirs, files in os.walk(root):
            for name in files:
                if not name.endswith(".java"):
                    continue
                path = os.path.join(dirpath, name)
                try:
                    if os.path.getsize(path) > _MAX_SEED_BYTES:
                        skipped += 1
                        continue
                    content = open(path, encoding="utf-8", errors="ignore").read()
                except OSError:
                    skipped += 1
                    continue
                # A program the JVM can start. Files without a main are
                # helpers of a multi-file test.
                if not _MAIN_RE.search(content):
                    skipped += 1
                    continue
                flat = os.path.relpath(path, src).replace(os.sep, "_")
                with open(os.path.join(seeds, flat), "w", encoding="utf-8") as f:
                    f.write(content)
                n += 1
        print(f"  {rel:32s} -> {n} files")
        copied += n
    print(f"Collected {copied} Java seeds into {seeds} ({skipped} skipped)")
    return copied


# The jtreg test library (test/lib: jdk.test.lib.Asserts, Utils, ...),
# compiled once so a seed that imports it compiles in the time of the seed
# alone. jtreg does the same per test run. The packages left out need
# internals of security providers or JFR that no fused program uses, and
# would each need their own --add-exports.
_TESTLIB_EXCLUDE = re.compile(r"/lib/(?:security|jfr|containers|SecurityTools)")
_TESTLIB_EXPORTS = [
    "java.base/jdk.internal.misc", "java.base/jdk.internal.access",
    "java.base/jdk.internal.vm", "java.base/jdk.internal.util",
    "java.base/sun.nio.ch", "java.base/jdk.internal.module",
    "java.base/jdk.internal.classfile.impl", "java.management/sun.management",
    "jdk.management/com.sun.management.internal", "java.base/jdk.internal.platform",
    "java.base/jdk.internal.foreign", "jdk.internal.jvmstat/sun.jvmstat.monitor",
    "java.base/sun.security.util",
]


def _build_testlib(project_root, src):
    out = os.path.join(project_root, "testlib-classes")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    files = []
    for dirpath, _dirs, names in os.walk(os.path.join(src, "test", "lib")):
        for n in names:
            path = os.path.join(dirpath, n)
            if n.endswith(".java") and not _TESTLIB_EXCLUDE.search(path):
                files.append(path)
    argfile = os.path.join(out, "sources.txt")
    with open(argfile, "w") as f:
        f.write("\n".join(files) + "\n")
    exports = " ".join(f"--add-exports {e}=ALL-UNNAMED" for e in _TESTLIB_EXPORTS)
    javac = os.path.join(jdk_home(project_root), "bin", "javac")
    _run(f"{javac} -nowarn -d {out} {exports} --add-modules jdk.internal.jvmstat @{argfile}")
    os.remove(argfile)


def _build_corpus(project_root):
    seeds = os.path.join(project_root, "seeds")
    db = os.path.join(project_root, "corpus.db")
    if os.path.exists(db):
        os.remove(db)      # derived entirely from the checkout
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ffl_openjdk_parser_setup", os.path.join(project_root, "parser.py"))
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    parser.collect_seeds(seeds)


# ---------------------------------------------------------------------------

def setup(project_root):
    project_root = os.path.abspath(project_root)
    src = os.path.join(project_root, "jdk-src")
    home = jdk_home(project_root)

    if not os.path.isfile(os.path.join(src, "make", "conf", "github-actions.conf")):
        print("Cloning OpenJDK")
        _run(f"git clone --depth=1 -b {JDK_BRANCH} {JDK_REPO} {src}")

    if not os.path.isfile(os.path.join(home, "bin", "java")):
        boot = _ensure_boot_jdk(project_root, src)
        args = configure_args(boot)
        print(f"configure args: {args}")
        _run(f"bash configure {args} --with-conf-name={CONF}", cwd=src)
        _run(f"make CONF={CONF} images", cwd=src)

    java = os.path.join(home, "bin", "java")
    if not os.path.isfile(java):
        raise RuntimeError(f"OpenJDK build failed: {java} not found")
    ver = subprocess.run([java, "-version"], capture_output=True, text=True, errors="replace")
    print((ver.stderr or ver.stdout).strip())

    _build_testlib(project_root, src)
    _collect_seeds(project_root, src)
    _build_corpus(project_root)
    print(f"OpenJDK setup complete. JDK: {home}")


def setup_cov(project_root):
    """Coverage build (--setup-cov): not provided; the JIT's code is
    generated at run time, so block coverage of libjvm.so measures
    little of it."""
    setup(project_root)
