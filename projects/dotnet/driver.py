"""
projects/dotnet/driver.py — compile a fused C# test with Roslyn and run it
on the Checked CoreCLR, and report whether what came back is a bug.

This file owns execution: writing the file, choosing JIT configurations,
running the tools, cleaning up. Judgement lives in projects/dotnet/analyzer.py.

Two targets in one execution
----------------------------
Roslyn is the first target: every child is compiled by the SDK's csc.dll,
so a crash in binding, lowering or emit is a finding on its own. A child
Roslyn accepts is then run on the Checked runtime built by setup.py, whose
JIT asserts are where the second target's bugs show.

Running a test
--------------
The JIT test suite's tests are xunit methods, not programs; the child is
compiled as a library against the real xunit assemblies and the test
suite's CoreCLRTestLibrary, and projects/dotnet/runner/Runner.cs, run by
corerun, invokes every entry point it finds (both parents' tests) by
reflection, each in its own try/catch.

Reaching the optimiser
----------------------
A test runs each method once, which under the default tiered pipeline
means Tier0 code only, so most runs change that: TieredCompilation=0
sends every method straight to full optimisation; tiering with call-count
and OSR thresholds of 1 makes loops transition into optimised code (OSR)
on their first iteration. On top of that the Checked JIT's stress modes
(JitStress, JitStressRegs, JitStressModeNames, random guarded
devirtualisation, optimisation repetition, phases switched off one by
one) perturb the optimiser's choices so an assumption breaks on a seed's
code instead of waiting for the one input that happens to trigger it.

Differential run
----------------
When the child is deterministic (analyzer.analyze_seed), a run whose
tests all finished is repeated with every method at MinOpts, the JIT's
unoptimised mode, under the same ISA settings; a different return value
or exception from any test, or different output, is a miscompilation in
one of the two (analyzer.compare_runs).

What the driver reports
-----------------------
Validity means "Roslyn accepted it": the return code is 1 exactly when
csc rejected the program (it exits 1 with "error CS…" diagnostics), 0
when it compiled, whatever the tests then did. A finding carries the
tool's own exit code.
"""

import glob
import importlib.util
import os
import random
import shlex
import shutil
import threading
import time

from core.driver import BaseDriver, ExecutionResult

try:
    from projects.dotnet.analyzer import analyze_seed, classify, classify_compile, compare_runs
    from projects.dotnet.setup import core_root, find_csc, ref_dir, runner_dir
except ImportError:  # pragma: no cover - direct-load fallback
    _here = os.path.dirname(os.path.abspath(__file__))

    def _load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    _a = _load("ffl_dotnet_analyzer", os.path.join(_here, "analyzer.py"))
    _s = _load("ffl_dotnet_setup", os.path.join(_here, "setup.py"))
    analyze_seed, classify, classify_compile, compare_runs = (
        _a.analyze_seed, _a.classify, _a.classify_compile, _a.compare_runs)
    core_root, find_csc, ref_dir, runner_dir = _s.core_root, _s.find_csc, _s.ref_dir, _s.runner_dir


class DotnetDriver(BaseDriver):
    """Drives the Checked CoreCLR built by projects/dotnet/setup.py."""

    # How methods reach the optimiser (see the module docstring).
    TIER_ENVS = [
        {"TieredCompilation": "0"},
        {"TieredCompilation": "0", "TieredPGO": "0"},
        {"TC_CallCountThreshold": "1", "TC_CallCountingDelayMs": "0",
         "TC_BackgroundWorkerTimeoutMs": "0",
         "TC_OnStackReplacement_InitialCounter": "1", "OSR_HitLimit": "1"},
        {"TC_OnStackReplacement_InitialCounter": "1", "OSR_HitLimit": "1",
         "OSR_CounterBump": "1", "TC_QuickJitForLoops": "1"},
        {"TC_CallCountThreshold": "1", "TC_CallCountingDelayMs": "0",
         "TieredPGO": "1", "JitRandomGuardedDevirtualization": "1",
         "JitRandomEdgeCounts": "1", "JitRandomPartialCompilation": "1"},
        {"JitRandomOnStackReplacement": "15", "OSR_HitLimit": "1",
         "TC_OnStackReplacement_InitialCounter": "1"},
        {"JITMinOpts": "1"},
        {},
    ]
    TIER_WEIGHTS = [30, 6, 16, 10, 10, 6, 3, 4]

    # Checked-only stress knobs (jitconfigvalues.h); 0-3 are drawn per run.
    STRESS_ENVS = [
        {"JitStress": "1"}, {"JitStress": "2"},
        {"JitStressRegs": "1"}, {"JitStressRegs": "2"}, {"JitStressRegs": "3"},
        {"JitStressRegs": "4"}, {"JitStressRegs": "8"}, {"JitStressRegs": "0x10"},
        {"JitStressRegs": "0x80"}, {"JitStressRegs": "0x1000"},
        {"JitStressProcedureSplitting": "1"},
        {"JitOptRepeat": "*", "JitOptRepeatCount": "2"},
        {"JitEnablePhysicalPromotion": "0"},
        {"JitEnableCrossBlockLocalAssertionProp": "0"},
        {"JitDoAssertionProp": "0"}, {"JitDoCopyProp": "0"},
        {"JitDoLoopHoisting": "0"}, {"JitDoRangeAnalysis": "0"},
        {"JitDoEarlyProp": "0"}, {"JitEnableInductionVariableOpts": "0"},
        {"JitEnableStrengthReduction": "0"}, {"JitEnableEarlyLivenessRange": "0"},
        {"JitObjectStackAllocation": "0"},
        {"JitObjectStackAllocationConditionalEscape": "1"},
        {"JitInlinePolicyRandom": "1"}, {"JitAggressiveInlining": "1"},
        {"JitNoInline": "1"}, {"JitConstCSE": "3"}, {"JitConstCSE": "4"},
        {"JitRLCSEGreedy": "1"}, {"JitCSEHash": "0"},
        {"JitEnableGuardedDevirtualization": "0"},
    ]
    # JitStressModeNames: individual stress modes (compiler.h STRESS_MODE).
    # Every one was run on a hello-world program first; STRESS_GENERIC_CHECK
    # is left out because it asserts there ('op1 != nullptr ||
    # NullOp1Legal()' in Morph) whatever the program, so every child that
    # draws it would report the same thing. JitStress=1/2 never select it.
    STRESS_MODES = [
        "REGS", "DBL_ALN", "LCL_FLDS", "UNROLL_LOOPS", "MAKE_CSE", "LEGACY_INLINE",
        "CLONE_EXPR", "FOLD", "MERGED_RETURNS", "BB_PROFILE", "OPT_BOOLS_GC",
        "OPT_BOOLS_COMPARE_CHAIN_COST", "REMORPH_TREES", "64RSLT_MUL", "DO_WHILE_LOOPS",
        "REVERSE_FLAG", "TAILCALL", "CATCH_ARG", "UNSAFE_BUFFER_CHECKS", "NULL_OBJECT_CHECK",
        "RANDOM_INLINE", "SWITCH_CMP_BR_EXPANSION", "GENERIC_VARN", "BYREF_PROMOTION",
        "PROMOTE_FEWER_STRUCTS", "VN_BUDGET", "SSA_INFO", "SPLIT_TREES_RANDOMLY",
        "SPLIT_TREES_REMOVE_COMMAS", "NO_OLD_PROMOTION", "PHYSICAL_PROMOTION",
        "PHYSICAL_PROMOTION_COST", "OPT_REPEAT", "INITIAL_PARAM_REG",
        "DOWNWARDS_COUNTED_LOOPS", "STRENGTH_REDUCTION", "STRENGTH_REDUCTION_PROFITABILITY",
        "FORCE_INLINE", "CHK_REIMPORT", "IF_CONVERSION_COST",
        "IF_CONVERSION_INNER_LOOPS", "POISON_IMPLICIT_BYREFS", "THREE_OPT_LAYOUT",
        "GET_RANGE", "KNOWNBITS_BUDGET", "KNOWNBITS_RELOPS",
    ]

    # Instruction sets switched off; applied to both runs of a differential
    # pair (an `IsSupported` check legitimately changes the output).
    ISA_ENVS = [{"EnableAVX2": "0"}, {"EnableAVX": "0"}, {"EnableHWIntrinsic": "0"}, {}]
    ISA_WEIGHTS = [8, 4, 4, 84]

    GC_ENVS = [{"GCgen0size": "0x80000"}, {"GCStress": "0x4"}, {"GCStress": "0xC"}, {}]
    GC_WEIGHTS = [10, 2, 1, 87]

    # Always set. Server GC and the concurrent GC thread off (fewer
    # threads per process, ten processes at once); the heap capped; no
    # dumps.
    BASE_ENV = {
        "gcServer": "0", "gcConcurrent": "0", "DbgEnableMiniDump": "0",
        "EnableCrashReport": "0", "TieredCompilation_BackgroundWorkerTimeoutMs": "0",
    }

    def __init__(self, config):
        super().__init__(config)
        exec_cfg = config.get("execution", {})
        self.heap_mb = int(exec_cfg.get("heap_mb", 768))
        self.run_timeout = int(exec_cfg.get("run_timeout", self.timeout))
        self.diff_prob = float(exec_cfg.get("differential_probability", 0.6))
        self.debug_prob = float(exec_cfg.get("debug_compile_probability", 0.25))
        root = os.path.join(self.ffl_root, "projects", "dotnet")
        self.root = root
        self.core_root = os.environ.get("FFL_DOTNET_CORE_ROOT") or core_root(root)
        self.corerun = os.path.join(self.core_root, "corerun")
        self.dotnet = os.path.join(root, "runtime-src", ".dotnet", "dotnet")
        self.csc = find_csc(root)
        self.runner = os.path.join(runner_dir(root), "Runner.dll")
        self._rsp = None

    _rsp_lock = threading.Lock()

    def _refs_rsp(self):
        """A response file with every reference, written once."""
        with self._rsp_lock:
            if self._rsp and os.path.isfile(self._rsp):
                return self._rsp
            base = os.path.join(self.fused_base, self.project_name)
            os.makedirs(base, exist_ok=True)
            path = os.path.join(base, "refs.rsp")
            refs = sorted(glob.glob(os.path.join(ref_dir(self.root), "*.dll")))
            refs += sorted(p for p in glob.glob(os.path.join(runner_dir(self.root), "*.dll"))
                           if not p.endswith("Runner.dll"))
            with open(path, "w") as f:
                f.write("\n".join(f'-r:"{r}"' for r in refs) + "\n")
            self._rsp = path
            return path

    def _choose_env(self, rng, facts):
        env = dict(rng.choices(self.TIER_ENVS, weights=self.TIER_WEIGHTS, k=1)[0])
        if env.get("JITMinOpts") != "1":
            for s in rng.sample(self.STRESS_ENVS, rng.choice([0, 0, 1, 1, 2, 3])):
                env.update(s)
            if rng.random() < 0.15:
                env["JitStressModeNames"] = " ".join(
                    "STRESS_" + m for m in rng.sample(self.STRESS_MODES, rng.randint(1, 3)))
        env.update(rng.choices(self.GC_ENVS, weights=self.GC_WEIGHTS, k=1)[0])
        if rng.random() < 0.1:
            env["ReadyToRun"] = "0"
        isa = dict(rng.choices(self.ISA_ENVS, weights=self.ISA_WEIGHTS, k=1)[0])
        env.update(isa)
        return env, isa

    def _env_prefix(self, env):
        full = dict(self.BASE_ENV)
        full["GCHeapHardLimit"] = hex(self.heap_mb * 1024 * 1024)
        full.update(env)
        parts = [f"CORE_ROOT={shlex.quote(self.core_root)}"]
        parts += [f"DOTNET_{k}={shlex.quote(v)}" for k, v in full.items()]
        return "env " + " ".join(parts)

    def _run(self, cmd, cwd, timeout):
        old, self.timeout = self.timeout, timeout
        try:
            return self._run_command(cmd, cwd=cwd)
        finally:
            self.timeout = old

    def execute(self, seed):
        start = time.time()
        workdir = self._make_workdir()
        cmd, phase = "unknown", "csc"
        rc, stdout, stderr = 1, "", ""
        verdict = {"kind": "clean", "signature": None, "is_bug": False}
        rng = random.Random()
        try:
            content = seed.content or ""
            facts = analyze_seed(content)
            src = os.path.join(workdir, "t.cs")
            dll = os.path.join(workdir, "t.dll")
            with open(src, "w", encoding="utf-8") as f:
                f.write(content)
            opt = "-optimize-" if rng.random() < self.debug_prob else "-optimize+"
            csc = (f"{shlex.quote(self.dotnet)} {shlex.quote(self.csc)} -nologo -noconfig -nostdlib+ "
                   f"-t:library -unsafe+ -langversion:preview {opt} -warn:0 -deterministic "
                   f"@{shlex.quote(self._refs_rsp())} -out:{shlex.quote(dll)} {shlex.quote(src)}")
            cmd = "env DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_gcServer=0 " + csc
            crc, cout, cerr = self._run(cmd, workdir, self.timeout)
            verdict = classify_compile(f"{cout}\n{cerr}", crc)
            if verdict["is_bug"]:
                rc, stdout, stderr = crc, cout, cerr
            elif crc != 0 or not os.path.isfile(dll):
                rc, stdout, stderr = 1, cout, cerr
                if crc == 124:
                    rc, stderr = 0, "csc TIMEOUT"
            else:
                phase = "run"
                env, isa = self._choose_env(rng, facts)
                run = f"{shlex.quote(self.corerun)} {shlex.quote(self.runner)} {shlex.quote(dll)}"
                cmd = f"{self._env_prefix(env)} {run}"
                rrc, rout, rerr = self._run(cmd, workdir, self.run_timeout)
                verdict = classify(f"{rout}\n{rerr}", facts)
                if verdict["is_bug"]:
                    rc, stdout, stderr = rrc, rout, rerr
                else:
                    rc, stdout, stderr = 0, rout + ("\n" + rerr if rerr else ""), ""
                    if (rrc == 0 and "FFE-DONE" in rout and env.get("JITMinOpts") != "1"
                            and not facts["nondeterministic"] and not facts["uses_unsafe"]
                            and rng.random() < self.diff_prob):
                        phase = "diff"
                        ref_env = dict(isa, JITMinOpts="1", TieredCompilation="0")
                        ref_cmd = f"{self._env_prefix(ref_env)} {run}"
                        frc, fout, ferr = self._run(ref_cmd, workdir, self.run_timeout)
                        rv = classify(f"{fout}\n{ferr}", facts)
                        if rv["is_bug"]:
                            verdict, rc, stdout, stderr, cmd = rv, frc, fout, ferr, ref_cmd
                        elif frc == 0:
                            d = compare_runs(fout, rout, facts)
                            if d:
                                verdict = d
                                rc = 0
                                stdout = rout
                                stderr = (f"{d['detail']}\n--- minopts run ({ref_cmd})\n{fout}"
                                          f"\n--- optimised run\n{rout}")
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

        result = ExecutionResult(
            return_code=rc, stdout=stdout, stderr=stderr,
            time=time.time() - start,
            crashed=verdict["is_bug"], signature=verdict["signature"])
        result.command = cmd
        result.phase = phase
        return result
