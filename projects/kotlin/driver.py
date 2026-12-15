"""
projects/kotlin/driver.py — compile a fused Kotlin box test with kotlinc,
run its box functions on the JVM, and report whether what came back is a
bug.

This file owns execution: the warm compiler servers, the launcher, the
compiler flags, the runs. Judgement lives in projects/kotlin/analyzer.py.

A warm compiler
---------------
A fresh kotlinc spends 6-7 s per file starting and warming the compiler,
which would leave the fuzzer measuring JVM start-up. Each compilation
borrows a server/KcServer.java process from a pool instead: K2JVMCompiler loaded
once, one compilation per request (0.5-1 s). A server is restarted after
a timeout, after RESTART_AFTER requests, and whenever it dies. A compiler
crash in a warm server is confirmed by compiling the child again in a
fresh JVM (the command test.sh then reproduces), so state a previous
compilation left behind cannot pass for a bug.

The compiler runs with assertions on (-ea) and with the IR validator
turned into an error (-Xverify-ir=error), so a backend invariant failing
is caught where it fails, not when its consequence reaches bytecode.

Running a test
--------------
A box test is a `fun box(): String`; the child holds the host's `box` and
the donor's `box_<tag>`. A launcher, FflLauncher.kt in the child's
package, is compiled with it and calls every one, printing
`FFL-RESULT <name> ret=<value>` or `exc=<class>`, then `FFL-DONE`.

Flags
-----
Each child is compiled with the `// LANGUAGE:` features and `// OPT_IN:`
markers its seeds declare, and a draw of backend options: JVM target,
lambda and SAM-conversion codegen (invokedynamic or classes), string
concatenation strategy, JVM default-method mode, assertion and null-check
codegen, and the backend's optimisation passes on or off.

Differential run
----------------
When the child is deterministic (analyzer.analyze_seed) and every box
ran, it is compiled again with the bytecode optimisations toggled and
run again; a box that returns or throws differently is a miscompilation
(analyzer.compare_runs).

What the driver reports
-----------------------
rc 1 exactly when kotlinc rejected the program; 0 when it compiled,
whatever the boxes then returned. A finding carries the tool's exit code.
"""

import atexit
import importlib.util
import os
import random
import re
import select
import shlex
import shutil
import signal
import subprocess
import threading
import time

from core.driver import BaseDriver, ExecutionResult

try:
    from projects.kotlin.analyzer import analyze_seed, classify_compile, classify_run, compare_runs
    from projects.kotlin.setup import java_bin, kotlin_home, server_dir
except ImportError:  # pragma: no cover - direct-load fallback
    _here = os.path.dirname(os.path.abspath(__file__))

    def _load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    _a = _load("ffl_kotlin_analyzer", os.path.join(_here, "analyzer.py"))
    _s = _load("ffl_kotlin_setup", os.path.join(_here, "setup.py"))
    analyze_seed, classify_compile, classify_run, compare_runs = (
        _a.analyze_seed, _a.classify_compile, _a.classify_run, _a.compare_runs)
    java_bin, kotlin_home, server_dir = _s.java_bin, _s.kotlin_home, _s.server_dir


class _ServerTimeout(Exception):
    pass


class _Server:
    """One warm kotlinc (server/KcServer.java)."""

    def __init__(self, argv, ready_timeout=120):
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, start_new_session=True)
        self.served = 0
        self._buf = b""
        self._read_until(b"<<FFL-READY>>\n", ready_timeout)
        self._buf = b""

    def _read_until(self, marker, timeout):
        deadline = time.time() + timeout
        fd = self.proc.stdout.fileno()
        while marker not in self._buf:
            left = deadline - time.time()
            if left <= 0:
                raise _ServerTimeout()
            r, _, _ = select.select([fd], [], [], left)
            if not r:
                continue
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                raise _ServerTimeout()        # the server died
            self._buf += chunk

    _END_RE = re.compile(rb"<<FFL-END rc=(-?\d+)>>\n")

    def compile(self, args, timeout):
        line = "\t".join(args) + "\n"
        self.proc.stdin.write(line.encode("utf-8"))
        self.proc.stdin.flush()
        deadline = time.time() + timeout
        while True:
            m = self._END_RE.search(self._buf)
            if m:
                break
            self._read_until(b"<<FFL-END rc=", max(0.1, deadline - time.time()))
            self._read_until(b">>\n", max(0.1, deadline - time.time()))
        body = self._buf[:m.start()]
        self._buf = self._buf[m.end():]
        body = body.split(b"<<FFL-BEGIN>>\n", 1)[-1]
        self.served += 1
        return int(m.group(1)), body.decode("utf-8", errors="replace")

    def alive(self):
        return self.proc.poll() is None

    def close(self):
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            pass


_LAUNCHER_NAME = "FflLauncher"
_BOX_DECL_RE = re.compile(
    r'^((?:@[\w.]+(?:\([^()\n]*\))?\s+|(?:public|private|internal|inline|tailrec|operator)\s+)*)'
    r'fun\s+(box(?:_[A-Za-z0-9_]+)?)\s*\(\s*\)', re.M)
_PACKAGE_RE = re.compile(r'^package\s+([\w.`]+)', re.M)
_LANGUAGE_RE = re.compile(r'^//\s*LANGUAGE\s*:\s*(.*)$', re.M)
_OPT_IN_RE = re.compile(r'^//\s*OPT_IN\s*:\s*(.*)$', re.M)
_JVM_TARGET_RE = re.compile(r'^//\s*JVM_TARGET\s*:\s*([\d.]+)', re.M)
_LAMBDAS_RE = re.compile(r'^//\s*LAMBDAS\s*:\s*(CLASS|INDY)', re.M)
_SAM_RE = re.compile(r'^//\s*SAM_CONVERSIONS\s*:\s*(CLASS|INDY)', re.M)
_JVM_DEFAULT_RE = re.compile(r'^//\s*JVM_DEFAULT_MODE\s*:\s*([\w-]+)', re.M)
_TEST_ONLY_RE = re.compile(r"language feature '(\w+)' is test-only")
_FLAG_DIRECTIVES = {
    "ALLOW_KOTLIN_PACKAGE": "-Xallow-kotlin-package",
    "EMIT_JVM_TYPE_ANNOTATIONS": "-Xemit-jvm-type-annotations",
    "JVM_INDY_ALLOW_LAMBDAS_WITH_ANNOTATIONS": "-Xindy-allow-annotated-lambdas",
    "JVM_EXPOSE_BOXED": "-Xjvm-expose-boxed",
}


def launcher_source(content):
    """FflLauncher.kt for `content`: every non-private `box`/`box_*`."""
    pkg = _PACKAGE_RE.search(content)
    boxes = []
    for m in _BOX_DECL_RE.finditer(content):
        if "private" in (m.group(1) or "") or m.group(2) in boxes:
            continue
        boxes.append(m.group(2))
    lines = [f'@file:JvmName("{_LAUNCHER_NAME}")']
    if pkg:
        lines.append(f"package {pkg.group(1)}")
    lines += ["", "fun main() {"]
    lines += [f'    fflRun("{b}") {{ {b}() }}' for b in boxes]
    lines += ['    println("FFL-DONE")', "}", "",
              "private fun fflRun(name: String, f: () -> Any?) {",
              "    val r = try { \"ret=\" + f() } catch (t: Throwable) { t.printStackTrace(); \"exc=\" + t.javaClass.name }",
              '    println("FFL-RESULT $name " + r.replace("\\n", "\\\\n"))',
              "}", ""]
    return "\n".join(lines), (pkg.group(1) if pkg else None), boxes


class KotlinDriver(BaseDriver):
    """Drives the kotlinc distribution projects/kotlin/setup.py provides."""

    JVM_TARGETS = ["1.8", "11", "17", "21"]
    JVM_TARGET_WEIGHTS = [40, 15, 20, 25]
    # Each an independent draw; (flag, probability).
    OPTIONAL_FLAGS = [
        ("-Xlambdas=class", 0.25),
        ("-Xsam-conversions=class", 0.2),
        ("-Xno-optimize", 0.15),
        ("-Xno-param-assertions", 0.15),
        ("-Xno-call-assertions", 0.15),
        ("-Xno-receiver-assertions", 0.1),
        ("-Xno-unified-null-checks", 0.1),
        ("-Xdebug", 0.1),
        ("-Xuse-inline-scopes-numbers", 0.1),
        ("-Xno-source-debug-extension", 0.05),
        ("-Xemit-jvm-type-annotations", 0.1),
        ("-Xuse-type-table", 0.1),
        ("-Xassertions=jvm", 0.1),
        ("-Xjvm-expose-boxed", 0.1),
        ("-Xindy-allow-annotated-lambdas", 0.1),
    ]
    JVM_DEFAULT = [None, "-jvm-default=disable", "-jvm-default=no-compatibility"]
    JVM_DEFAULT_WEIGHTS = [70, 15, 15]
    STRING_CONCAT = [None, "-Xstring-concat=inline", "-Xstring-concat=indy"]
    STRING_CONCAT_WEIGHTS = [70, 20, 10]
    RESTART_AFTER = 300
    _pools = {}
    _pools_lock = threading.Lock()

    def __init__(self, config):
        super().__init__(config)
        exec_cfg = config.get("execution", {})
        self.run_timeout = int(exec_cfg.get("run_timeout", 10))
        self.heap_mb = int(exec_cfg.get("heap_mb", 1024))
        self.diff_prob = float(exec_cfg.get("differential_probability", 0.4))
        self.max_idle = int(exec_cfg.get("concurrency", 6))
        root = os.path.join(self.ffl_root, "projects", "kotlin")
        self.root = root
        self.home = os.path.abspath(kotlin_home(root))
        self.lib = os.path.join(self.home, "lib")
        self.java = java_bin("21")
        self.server_cp = f"{self.lib}/kotlin-compiler.jar:{server_dir(root)}"
        self.extra_cp = f"{self.lib}/kotlin-test.jar"
        self.run_cp = ":".join(f"{self.lib}/{j}" for j in
                               ("kotlin-stdlib.jar", "kotlin-reflect.jar", "kotlin-test.jar"))
        # One pool per process, shared by every driver instance (the
        # orchestrator makes one per worker for the pre-run pass and
        # another for the campaign; per-instance pools left idle JVMs
        # behind).
        key = (self.java, self.home, self.heap_mb)
        with KotlinDriver._pools_lock:
            pool = KotlinDriver._pools.get(key)
            if pool is None:
                pool = KotlinDriver._pools[key] = ([], [], threading.Lock())
                atexit.register(self._close_all)
        self._servers, self._idle, self._servers_lock = pool

    # -- servers -----------------------------------------------------------------

    def _jvm_opts(self):
        return ["-ea", f"-Xmx{self.heap_mb}m", "-XX:+UseSerialGC", "-Xss8m",
                f"-Dkotlin.home={self.home}"]

    def _acquire(self):
        """An idle server, or a new one. Servers are pooled rather than
        kept per thread: callers run execute() from short-lived thread
        pools, and a thread's server would outlive the thread."""
        while True:
            with self._servers_lock:
                s = self._idle.pop() if self._idle else None
            if s is None:
                argv = [self.java] + self._jvm_opts() + ["-cp", self.server_cp, "KcServer"]
                s = _Server(argv)
                with self._servers_lock:
                    self._servers.append(s)
                return s
            if s.alive() and s.served < self.RESTART_AFTER:
                return s
            self._drop_server(s)

    def _release(self, s):
        """Back to the pool, unless the pool already holds as many idle
        servers as there are workers: a burst (the pre-run pass handing
        over to the campaign) would otherwise leave JVMs idle for good,
        since the most recently released server is reused first."""
        with self._servers_lock:
            if s in self._servers and len(self._idle) < self.max_idle:
                self._idle.append(s)
                return
        self._drop_server(s)

    def _drop_server(self, s):
        s.close()
        with self._servers_lock:
            if s in self._servers:
                self._servers.remove(s)
            if s in self._idle:
                self._idle.remove(s)

    def _close_all(self):
        with self._servers_lock:
            for s in list(self._servers):
                s.close()
            self._servers.clear()
            self._idle.clear()

    def _compile_warm(self, args):
        """(rc, output); rc 124 on a timeout."""
        for attempt in range(2):
            try:
                s = self._acquire()
            except (_ServerTimeout, OSError):
                return 124, "kotlinc server did not start"
            try:
                out = s.compile(args, self.timeout)
                self._release(s)
                return out
            except _ServerTimeout:
                alive = s.alive()
                self._drop_server(s)
                if alive:
                    return 124, "kotlinc TIMEOUT"
                # the server died under the request: start one and retry
            except (BrokenPipeError, OSError):
                self._drop_server(s)
        return 124, "kotlinc server died"

    def cold_command(self, args):
        """The same compilation in a fresh JVM, as a shell command."""
        argv = [self.java] + self._jvm_opts() + ["-cp", f"{self.lib}/kotlin-compiler.jar",
                                                 "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler"] + args
        return " ".join(shlex.quote(a) for a in argv)

    # -- flags -------------------------------------------------------------------

    def _directive_flags(self, content):
        flags = []
        feats = {}
        for m in _LANGUAGE_RE.finditer(content):
            for f in m.group(1).split():
                if f[:1] in "+-" and f[1:] not in feats:
                    feats[f[1:]] = f[0]
        flags += [f"-XXLanguage:{s}{f}" for f, s in feats.items()]
        for m in _OPT_IN_RE.finditer(content):
            for marker in re.split(r'[\s,]+', m.group(1).strip()):
                if marker:
                    flags.append(f"-opt-in={marker}")
        for name, flag in _FLAG_DIRECTIVES.items():
            if re.search(r'^//\s*' + name + r'\b', content, re.M):
                flags.append(flag)
        return list(dict.fromkeys(flags))

    def _draw_flags(self, rng, content):
        flags = []
        m = _JVM_TARGET_RE.search(content)
        target = m.group(1) if m else rng.choices(self.JVM_TARGETS, weights=self.JVM_TARGET_WEIGHTS, k=1)[0]
        flags += ["-jvm-target", target]
        lm, sm = _LAMBDAS_RE.search(content), _SAM_RE.search(content)
        for flag, p in self.OPTIONAL_FLAGS:
            if flag == "-Xlambdas=class" and lm:
                continue
            if flag == "-Xsam-conversions=class" and sm:
                continue
            if rng.random() < p:
                flags.append(flag)
        if lm:
            flags.append(f"-Xlambdas={lm.group(1).lower()}")
        if sm:
            flags.append(f"-Xsam-conversions={sm.group(1).lower()}")
        jd = _JVM_DEFAULT_RE.search(content)
        if jd:
            flags.append(f"-jvm-default={jd.group(1).lower().replace('_', '-')}")
        else:
            d = rng.choices(self.JVM_DEFAULT, weights=self.JVM_DEFAULT_WEIGHTS, k=1)[0]
            if d:
                flags.append(d)
        if target != "1.8":
            c = rng.choices(self.STRING_CONCAT, weights=self.STRING_CONCAT_WEIGHTS, k=1)[0]
            if c:
                flags.append(c)
        return flags

    def _args(self, flags, out_dir, sources):
        return (["-kotlin-home", self.home, "-cp", self.extra_cp, "-d", out_dir,
                 "-Xverify-ir=error", "-nowarn", "-Xsuppress-version-warnings"]
                + flags + sources)

    def _run(self, cmd, cwd, timeout):
        old, self.timeout = self.timeout, timeout
        try:
            return self._run_command(cmd, cwd=cwd)
        finally:
            self.timeout = old

    def _run_cmd(self, out_dir, pkg):
        main = (pkg + "." if pkg else "") + _LAUNCHER_NAME
        return (f"{shlex.quote(self.java)} -Xmx512m -XX:+UseSerialGC -XX:TieredStopAtLevel=1 -Xss8m "
                f"-cp {shlex.quote(out_dir)}:{shlex.quote(self.run_cp)} {shlex.quote(main)}")

    @staticmethod
    def _repro(cmd, workdir, launcher):
        """`cmd` with the workdir replaced by a fresh temporary directory
        that holds the launcher: test.sh then runs on its own."""
        return ("D=$(mktemp -d) && printf '%s' " + shlex.quote(launcher)
                + f' > "$D"/{_LAUNCHER_NAME}.kt && ' + cmd.replace(workdir, '"$D"'))

    # -- execution ---------------------------------------------------------------

    def execute(self, seed):
        start = time.time()
        workdir = self._make_workdir()
        cmd, phase = "unknown", "kotlinc"
        rc, stdout, stderr = 1, "", ""
        verdict = {"kind": "clean", "signature": None, "is_bug": False}
        rng = random.Random()
        launcher = ""
        try:
            content = seed.content or ""
            facts = analyze_seed(content)
            src = os.path.join(workdir, "t.kt")
            launcher, pkg, boxes = launcher_source(content)
            lsrc = os.path.join(workdir, f"{_LAUNCHER_NAME}.kt")
            with open(src, "w", encoding="utf-8") as f:
                f.write(content)
            with open(lsrc, "w", encoding="utf-8") as f:
                f.write(launcher)
            flags = self._directive_flags(content) + self._draw_flags(rng, content)
            out = os.path.join(workdir, "out")
            args = self._args(flags, out, [src, lsrc])
            crc, cout = self._compile_warm(args)
            refused = set(_TEST_ONLY_RE.findall(cout)) if crc == 1 else set()
            if refused:
                # A seed's `// LANGUAGE:` can name a feature the test
                # runner may enable and the command line may not.
                flags = [f for f in flags if not (f.startswith("-XXLanguage:") and f[13:] in refused)]
                args = self._args(flags, out, [src, lsrc])
                crc, cout = self._compile_warm(args)
            cmd = self.cold_command(args)
            verdict = classify_compile(cout, crc)
            if verdict["is_bug"]:
                # Confirm in a fresh compiler.
                frc, fout, ferr = self._run(cmd, workdir, max(self.timeout, 90))
                fv = classify_compile(f"{fout}\n{ferr}", frc)
                if fv["is_bug"]:
                    verdict, rc, stdout, stderr = fv, frc, fout, ferr
                else:
                    verdict = {"kind": "server_state", "signature": None, "is_bug": False}
                    rc, stdout, stderr = (0 if frc == 0 else 1), fout, ferr
            elif crc == 124:
                rc, stdout, stderr = 0, cout, "kotlinc TIMEOUT"
            elif crc != 0:
                rc, stdout, stderr = 1, cout, ""
            else:
                phase = "run"
                cmd = self.cold_command(args) + " && " + self._run_cmd(out, pkg)
                rrc, rout, rerr = self._run(self._run_cmd(out, pkg), workdir, self.run_timeout)
                verdict = classify_run(f"{rout}\n{rerr}", rrc, facts)
                if verdict["is_bug"]:
                    rc, stdout, stderr = rrc, rout, rerr
                else:
                    rc, stdout, stderr = 0, rout + ("\n" + rerr if rerr else ""), ""
                    if (rrc == 0 and "FFL-DONE" in rout and boxes
                            and not facts["nondeterministic"] and rng.random() < self.diff_prob):
                        phase = "diff"
                        ref_flags = ([f for f in flags if f != "-Xno-optimize"]
                                     if "-Xno-optimize" in flags else flags + ["-Xno-optimize"])
                        out2 = os.path.join(workdir, "out2")
                        args2 = self._args(ref_flags, out2, [src, lsrc])
                        c2, o2 = self._compile_warm(args2)
                        v2 = classify_compile(o2, c2)
                        if v2["is_bug"]:
                            cmd2 = self.cold_command(args2)
                            frc, fout, ferr = self._run(cmd2, workdir, max(self.timeout, 90))
                            fv = classify_compile(f"{fout}\n{ferr}", frc)
                            if fv["is_bug"]:
                                verdict, rc, stdout, stderr, cmd = fv, frc, fout, ferr, cmd2
                        elif c2 == 0:
                            frc, fout, ferr = self._run(self._run_cmd(out2, pkg), workdir, self.run_timeout)
                            rv = classify_run(f"{fout}\n{ferr}", frc, facts)
                            ref_cmd = self.cold_command(args2) + " && " + self._run_cmd(out2, pkg)
                            if rv["is_bug"]:
                                verdict, rc, stdout, stderr, cmd = rv, frc, fout, ferr, ref_cmd
                            elif frc == 0:
                                d = compare_runs(fout, rout, facts)
                                if d:
                                    verdict = d
                                    rc, stdout = 0, rout
                                    stderr = (f"{d['detail']}\n--- reference ({ref_cmd})\n{fout}"
                                              f"\n--- test ({cmd})\n{rout}")
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        if cmd != "unknown":
            cmd = self._repro(cmd, workdir, launcher)

        result = ExecutionResult(
            return_code=rc, stdout=stdout, stderr=stderr,
            time=time.time() - start,
            crashed=verdict["is_bug"], signature=verdict["signature"])
        result.command = cmd
        result.seed_file = '"$D"/t.kt'
        result.phase = phase
        return result
