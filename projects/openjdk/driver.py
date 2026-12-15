"""
projects/openjdk/driver.py — compile a fused Java program with the built
javac and run it on the built HotSpot, and report whether what came back
is a bug.

This file owns execution: writing the file, choosing flags, running the
two tools, cleaning up. Judgement lives in projects/openjdk/analyzer.py.

Two targets in one execution
----------------------------
javac is the first target: every child is compiled by the javac that was
just built, so a crash in attribution, flow analysis, lowering or code
generation is a finding on its own. A program javac accepts is then run on
the fastdebug HotSpot, whose asserts are where the second target's bugs
show: C2's and C1's, the interpreter's, the GCs'.

Reaching the JIT
----------------
A short program never gets hot enough for C2 to compile it, so most runs
force the issue: `-Xcomp` compiles every method at first invocation,
`-Xbatch` makes compilation synchronous so the compiled code is what runs,
`-XX:-TieredCompilation` sends everything straight to C2. On top of that,
the fastdebug build carries C2's stress modes (`-XX:+StressGCM`,
`-XX:+StressIGVN`, ...), which randomise the order of the optimiser's own
work so that an ordering assumption breaks under a seed's code instead of
waiting for the one input that happens to trigger it.

Every flag is checked once against `-XX:+PrintFlagsFinal` of the built VM
(_known_flags); `-XX:+IgnoreUnrecognizedVMOptions` covers the seeds' own
@run options, which may name a flag this build does not have.

What the driver reports
-----------------------
Validity means "javac accepted it": the return code is 1 exactly when
javac rejected the program (its diagnostics, with their "error:", go to
stderr), 0 when it compiled, whatever the program then did — an uncaught
exception, a non-zero exit or a timeout is the program's business, not a
rejected child. A finding carries the tool's own exit code.
"""

import glob
import os
import random
import re
import shutil
import subprocess
import threading
import time

from core.driver import BaseDriver, ExecutionResult

try:
    from projects.openjdk.analyzer import analyze_seed, classify
except ImportError:  # pragma: no cover - direct-load fallback
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location(
        "ffl_openjdk_analyzer",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyzer.py"))
    _analyzer = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_analyzer)
    analyze_seed, classify = _analyzer.analyze_seed, _analyzer.classify

from core.fusion.langs.java import main_type, split_java_file


class OpenJDKDriver(BaseDriver):
    """Drives the JDK image built by projects/openjdk/setup.py."""

    # How the compiled code gets run. Mostly forced compilation; sometimes
    # the default tiered pipeline, which is what most users run and where
    # OSR and tier transitions happen; rarely the interpreter alone.
    #
    # `{ONLY}` is replaced by a compileonly filter naming the program's own
    # types. -Xcomp without it spends 11-13 s of every run compiling the
    # JDK's own start-up code with a fastdebug C2 (measured), before a line
    # of the program runs; with it, start-up is 0.15 s and the methods
    # compiled are the program's — with the library code they call still
    # inlined into them. Unfiltered -Xcomp is kept, rarely, for the
    # library methods compiled as roots of their own.
    TIER_FLAGS = [
        ["-Xcomp", "{ONLY}"],
        ["-Xcomp", "-XX:-TieredCompilation", "{ONLY}"],
        ["-Xcomp", "-XX:TieredStopAtLevel=1", "{ONLY}"],
        ["-Xcomp", "-XX:TieredStopAtLevel=1"],
        ["-Xbatch"],
        ["-Xbatch", "-XX:-TieredCompilation"],
        ["-Xbatch", "-XX:CompileThresholdScaling=0.01"],
        ["-XX:CompileThresholdScaling=0.05"],
        ["-XX:-BackgroundCompilation", "-XX:Tier4InvocationThreshold=100"],
        ["-Xint"],
        ["-Xcomp"],
    ]
    TIER_WEIGHTS = [26, 18, 6, 4, 12, 8, 8, 8, 6, 2, 2]

    # C2/C1 stress and verification modes (develop/diagnostic flags,
    # available because the build is fastdebug).
    STRESS_FLAGS = [
        "-XX:+StressGCM", "-XX:+StressLCM", "-XX:+StressIGVN", "-XX:+StressCCP",
        "-XX:+StressMacroExpansion", "-XX:+StressIncrementalInlining",
        "-XX:+StressArrayCopyMacroNode", "-XX:+StressReflectiveCode",
        "-XX:+StressMethodHandleLinkerInlining", "-XX:+StressUnstableIfTraps",
        "-XX:+StressLoopPeeling", "-XX:+StressMacroElimination",
        "-XX:+StressCountedLoop", "-XX:+StressPrunedExceptionHandlers",
        "-XX:+AlwaysIncrementalInline", "-XX:+DeoptimizeALot",
        "-XX:+DeoptimizeRandom", "-XX:+StressLinearScan",
        "-XX:+StressLoopInvariantCodeMotion", "-XX:+StressRangeCheckElimination",
        "-XX:+StressSecondarySupers", "-XX:+StressBailout",
        "-XX:-PartialPeelLoop", "-XX:-DoEscapeAnalysis", "-XX:-EliminateAllocations",
        "-XX:-UseSuperWord", "-XX:LoopUnrollLimit=0", "-XX:LoopUnrollLimit=200",
        "-XX:-UseLoopPredicate", "-XX:-RangeCheckElimination", "-XX:-UseOnStackReplacement",
        "-XX:+UseCountedLoopSafepoints", "-XX:LoopStripMiningIter=1",
        "-XX:PerMethodTrapLimit=0", "-XX:-OptimizeFill", "-XX:+OptimizeFill",
        "-XX:MaxVectorSize=16", "-XX:UseAVX=0", "-XX:UseAVX=2", "-XX:-UseVectorCmov",
        "-XX:+UseVectorCmov", "-XX:-EliminateLocks", "-XX:-EliminateNestedLocks",
        "-XX:+VerifyIterativeGVN", "-XX:+VerifyGraphEdges", "-XX:+VerifyStack",
        "-XX:+VerifyOops", "-XX:+SafepointALot", "-XX:+ZapUnusedHeapArea",
        "-XX:-InlineSynchronizedMethods", "-XX:MaxInlineSize=100", "-XX:InlineSmallCode=4000",
        "-XX:-Inline", "-XX:+StressCodeAging", "-XX:+UseProfiledLoopPredicate",
        "-XX:-UseProfiledLoopPredicate", "-XX:AutoBoxCacheMax=20000",
        "-XX:+AggressiveUnboxing", "-XX:-SplitIfBlocks", "-XX:+UseCMoveUnconditionally",
    ]

    GC_FLAGS = [
        ["-XX:+UseSerialGC"], ["-XX:+UseParallelGC"], ["-XX:+UseG1GC"],
        ["-XX:+UseZGC"], ["-XX:+UseShenandoahGC"],
        ["-XX:+UseG1GC", "-XX:+VerifyAfterGC"],
        ["-XX:+UseShenandoahGC", "-XX:+ShenandoahVerify"],
        ["-XX:-UseCompressedOops"], ["-XX:+UseCompactObjectHeaders"],
        ["-XX:-UseTLAB"], ["-XX:ObjectAlignmentInBytes=16"],
    ]

    # Always passed. -XX:+IgnoreUnrecognizedVMOptions: a seed's @run line
    # may name a flag this build lacks, and the VM would otherwise refuse
    # to start. Core dumps off; the hs_err file goes in the workdir.
    BASE_FLAGS = [
        "-XX:+UnlockDiagnosticVMOptions", "-XX:+UnlockExperimentalVMOptions",
        "-XX:+IgnoreUnrecognizedVMOptions", "-XX:-CreateCoredumpOnCrash",
        "-XX:-UsePerfData", "-XX:ActiveProcessorCount=2",
        "-XX:MaxMetaspaceSize=512m", "-XX:ReservedCodeCacheSize=256m",
    ]

    # javac runs on the same fastdebug VM, interpreted: a fastdebug JIT
    # costs more than it saves over one short compilation (1.4 s with
    # -Xint, 2.4 s with C1, measured), and with the class-data archive
    # _ensure_javac_archive makes, 1.0 s. javac is the target here, not
    # the VM it runs on. -Xlog:disable keeps the VM's own log lines (CDS
    # notices) out of javac's diagnostics.
    JAVAC_VM_FLAGS = ["-J-Xint", "-J-XX:-UsePerfData", "-J-Xmx1g",
                      "-J-XX:+UseSerialGC", "-J-Xlog:disable"]

    _flags_lock = threading.Lock()
    _known = None

    def __init__(self, config):
        super().__init__(config)
        exec_cfg = config.get("execution", {})
        self.heap_mb = int(exec_cfg.get("heap_mb", 768))
        self.run_timeout = int(exec_cfg.get("run_timeout", self.timeout))
        root = os.path.join(self.ffl_root, "projects", "openjdk")
        self.jdk = os.environ.get("FFL_JDK_HOME") or os.path.join(
            root, "jdk-src", "build", "fastdebug", "images", "jdk")
        self.javac = os.path.join(self.jdk, "bin", "javac")
        self.java = os.path.join(self.jdk, "bin", "java")
        self.testlib = os.path.join(root, "testlib-classes")
        src = os.path.join(root, "jdk-src", "test")
        # Same-package helpers of a jtreg test (compiler/c2/Helper.java next
        # to compiler/c2/TestX.java) are found through the test roots.
        self.javac_archive = os.path.join(root, "javac.jsa")
        self.sourcepath = ":".join(p for p in (
            os.path.join(src, "hotspot", "jtreg"),
            os.path.join(src, "jdk"),
        ) if os.path.isdir(p))

    _archive_lock = threading.Lock()
    _archive_ok = None

    def _javac_vm_flags(self):
        """JAVAC_VM_FLAGS, plus the class-data archive once it exists.

        The archive is dumped once, by one javac run, before any worker
        uses it: AutoCreateSharedArchive re-dumps at exit whenever the
        file is stale, and ten workers racing to write it is not safe.
        """
        with self._archive_lock:
            if OpenJDKDriver._archive_ok is None:
                OpenJDKDriver._archive_ok = False
                try:
                    import tempfile
                    with tempfile.TemporaryDirectory(dir=self.fused_base if os.path.isdir(self.fused_base) else None) as td:
                        src = os.path.join(td, "Dump.java")
                        with open(src, "w") as f:
                            f.write("import java.util.*;\npublic class Dump { public static void main(String[] a)"
                                    " { List<String> l = new ArrayList<>(); l.add(\"x\"); System.out.println(l); } }\n")
                        for _ in range(2):
                            subprocess.run([self.javac, "-J-Xint", "-J-Xlog:disable",
                                            f"-J-XX:SharedArchiveFile={self.javac_archive}",
                                            "-J-XX:+AutoCreateSharedArchive", "-d", td, src],
                                           capture_output=True, timeout=120)
                    OpenJDKDriver._archive_ok = os.path.isfile(self.javac_archive)
                except Exception:
                    OpenJDKDriver._archive_ok = False
        flags = list(self.JAVAC_VM_FLAGS)
        if OpenJDKDriver._archive_ok:
            flags.append(f"-J-XX:SharedArchiveFile={self.javac_archive}")
        return flags

    # -- flags -------------------------------------------------------------

    def _known_flags(self):
        """Names of every -XX flag the built VM has."""
        with self._flags_lock:
            if OpenJDKDriver._known is None:
                try:
                    out = subprocess.run(
                        [self.java, "-XX:+UnlockDiagnosticVMOptions",
                         "-XX:+UnlockExperimentalVMOptions", "-XX:+PrintFlagsFinal", "-version"],
                        capture_output=True, text=True, timeout=60).stdout
                    OpenJDKDriver._known = set(re.findall(r"^\s*\S+\s+(\w+)\s+[:]?=", out, re.M))
                except Exception:
                    OpenJDKDriver._known = set()
            return OpenJDKDriver._known

    def _ok(self, flag):
        known = self._known_flags()
        if not known or not flag.startswith("-XX:"):
            return True
        name = re.sub(r"^-XX:[+-]?", "", flag).split("=", 1)[0]
        return name in known

    def _choose_vm_flags(self, facts, only=()):
        """One run's VM flags. `only` are the compileonly patterns for the
        program's own types (see TIER_FLAGS)."""
        flags = list(self.BASE_FLAGS)
        flags.append(f"-Xmx{self.heap_mb}m")
        runs = facts.get("run_options") or []
        if runs and random.random() < 0.6:
            flags.extend(random.choice(runs))
        tier = random.choices(self.TIER_FLAGS, weights=self.TIER_WEIGHTS)[0]
        for f in tier:
            if f == "{ONLY}":
                if only:
                    flags.append("-XX:CompileCommand=quiet")
                    flags.extend(f"-XX:CompileCommand=compileonly,{p}*::*" for p in only)
            else:
                flags.append(f)
        if "-Xint" not in tier:
            pool = [f for f in self.STRESS_FLAGS if self._ok(f)]
            k = random.choices([0, 1, 2, 3], weights=[25, 35, 25, 15])[0]
            flags.extend(random.sample(pool, min(k, len(pool))))
            if any(f.startswith("-XX:+Stress") for f in flags):
                flags.append(f"-XX:StressSeed={random.randrange(1 << 30)}")
        if random.random() < 0.35:
            flags.extend(f for f in random.choice(self.GC_FLAGS) if self._ok(f))
        return flags

    @staticmethod
    def _module_flags(facts, for_javac):
        out, mods = [], []
        for mod, pkg, opens in facts.get("exports") or []:
            if pkg is None:
                # A whole module: an incubator or internal module is not in
                # the default root set and must be added by name.
                if mod not in mods and not mod.startswith(("java.", "jdk.compiler")):
                    mods.append(mod)
                continue
            out += ["--add-exports", f"{mod}/{pkg}=ALL-UNNAMED"]
            if opens and not for_javac:
                out += ["--add-opens", f"{mod}/{pkg}=ALL-UNNAMED"]
            if mod not in mods and mod != "java.base":
                mods.append(mod)
        if mods:
            out += ["--add-modules", ",".join(mods)]
        if facts.get("enable_preview"):
            # --source, not --release: --release refuses --add-exports
            # of a system module's package.
            out += (["--enable-preview", "--source", str(_feature_version())] if for_javac
                    else ["--enable-preview"])
        return out

    # -- execution ---------------------------------------------------------

    @staticmethod
    def _q(args):
        return " ".join("'" + a.replace("'", "'\\''") + "'" for a in args)

    def _entry(self, content):
        """(file name, fully qualified main class or None, compileonly
        patterns for every top-level type)."""
        unit = split_java_file(content)
        pub = next((t for t in unit.types if re.search(r"\bpublic\b", t.modifiers)), None)
        fname = (pub.name if pub else "Main") + ".java"
        prefix = unit.package + "." if unit.package else ""
        only = [prefix + t.name for t in unit.types]
        mt = main_type(unit, fname)
        if mt is None:
            return fname, None, only
        return fname, prefix + mt.name, only

    def execute(self, seed):
        start = time.time()
        workdir = self._make_workdir()
        cmd, phase = "unknown", "javac"
        rc, stdout, stderr = 1, "", ""
        hs_err = ""
        try:
            content = seed.content or ""
            facts = analyze_seed(content)
            fname, main_class, only = self._entry(content)
            src = os.path.join(workdir, fname)
            out_dir = os.path.join(workdir, "classes")
            os.makedirs(out_dir)
            with open(src, "w", encoding="utf-8") as f:
                f.write(content)
            cp = [out_dir] + ([self.testlib] if os.path.isdir(self.testlib) else [])
            javac = ([self.javac] + self._javac_vm_flags()
                     + ["-nowarn", "-Xlint:none", "-proc:none", "-encoding", "UTF-8",
                        "-Xmaxerrs", "20", "-implicit:class", "-d", out_dir,
                        "-cp", ":".join(cp)]
                     + (["-sourcepath", self.sourcepath] if self.sourcepath else [])
                     + self._module_flags(facts, True) + [src])
            cmd = self._q(javac)
            jrc, jout, jerr = self._run_command(cmd, cwd=workdir)
            compile_out = f"{jout}\n{jerr}"
            verdict = classify(compile_out, facts)
            if verdict["is_bug"] or jrc != 0:
                rc, stdout, stderr = (jrc if verdict["is_bug"] else 1), jout, jerr
                if jrc == 124 and not verdict["is_bug"]:
                    rc = 0          # javac hung: not a rejection
                    stderr = "javac TIMEOUT"
            elif main_class is None:
                rc, stdout, stderr, verdict = 0, jout, "", verdict
            else:
                phase = "run"
                java = ([self.java] + self._choose_vm_flags(facts, only)
                        + [f"-XX:ErrorFile={workdir}/hs_err_pid%p.log"]
                        + self._module_flags(facts, False)
                        + ["-cp", ":".join(cp), main_class])
                cmd = self._q(java)
                old_timeout, self.timeout = self.timeout, self.run_timeout
                try:
                    rrc, rout, rerr = self._run_command(cmd, cwd=workdir)
                finally:
                    self.timeout = old_timeout
                verdict = classify(f"{rout}\n{rerr}", facts)
                if verdict["is_bug"]:
                    for path in glob.glob(os.path.join(workdir, "hs_err_pid*.log")):
                        with open(path, errors="replace") as f:
                            hs_err = f.read(200_000)
                        break
                    rc, stdout, stderr = rrc, rout, rerr + ("\n" + _hs_err_excerpt(hs_err) if hs_err else "")
                else:
                    # The program's own stderr is not javac's: keep it out of
                    # the stream the validity check reads for "error:".
                    rc, stdout, stderr = 0, rout + ("\n" + rerr if rerr else ""), ""
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

        result = ExecutionResult(
            return_code=rc, stdout=stdout, stderr=stderr,
            time=time.time() - start,
            crashed=verdict["is_bug"], signature=verdict["signature"])
        result.command = cmd
        result.phase = phase
        return result


def _hs_err_excerpt(text, limit=250):
    """The header and native/Java frames of an hs_err file."""
    lines = text.splitlines()
    out = []
    for ln in lines:
        if ln.startswith("---------------  P R O C E S S"):
            break
        out.append(ln)
        if len(out) >= limit:
            break
    return "\n".join(out)


_FEATURE = None


def _feature_version():
    """The JDK's feature release (for --release with --enable-preview)."""
    global _FEATURE
    if _FEATURE is None:
        _FEATURE = 29
        root = os.path.dirname(os.path.abspath(__file__))
        conf = os.path.join(root, "jdk-src", "make", "conf", "version-numbers.conf")
        try:
            m = re.search(r"^DEFAULT_VERSION_FEATURE=(\d+)", open(conf).read(), re.M)
            if m:
                _FEATURE = int(m.group(1))
        except OSError:
            pass
    return _FEATURE
