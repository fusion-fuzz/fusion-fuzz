"""
projects/jsc/driver.py — run a fused JavaScript program under the
JavaScriptCore `jsc` shell and report whether what came back is a bug.

This file owns execution: writing the script, choosing options, cleaning
up. Judgement lives in projects/jsc/analyzer.py.

Reaching the JIT
----------------
JSC has four tiers — LLInt, Baseline, DFG, FTL — and a function only
climbs them when it gets hot. The option sets here are the ones JSC's own
stress runner uses (Tools/Scripts/run-jsc-stress-tests): EAGER_OPTIONS
drop the tier-up thresholds to 10-20 executions, NO_CJIT turns concurrent
compilation off so the optimised code is what runs, and the remaining
modes pin or skip a tier. On top of that the Debug build's validators
(--validateGraph, --validateBytecode, the B3/Air validators that are
always on in a Debug build) and the GC's stress modes
(--collectContinuously, --verifyGC, --scribbleFreeCells) turn a broken
invariant into an assert rather than a wrong answer later.

The harness is SpiderMonkey's (projects/spidermonkey/driver.py): the body
wrapped in a try/catch so one throw does not end the script, and an
epilogue that calls every top-level function with arguments of mixed
type, which is what drives the tiers up. JSC's watchdog option bounds the
run instead of SpiderMonkey's timeout() shell function.

Every option below was checked against runtime/OptionsList.h of the
pinned checkout: the shell prints "ERROR: invalid option" for an unknown
one and runs on without it, so a misspelt option would silently cost
every run that draws it.
"""

import os
import re
import random
import shlex
import shutil
import time

from core.driver import BaseDriver, ExecutionResult

try:
    from projects.jsc.analyzer import analyze_seed, classify
    from projects.spidermonkey.driver import _EPILOGUE, _guard, _toplevel_callables
except ImportError:  # pragma: no cover - direct-load fallback
    import importlib.util as _ilu
    _here = os.path.dirname(os.path.abspath(__file__))

    def _load(name, path):
        spec = _ilu.spec_from_file_location(name, path)
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    _a = _load("ffl_jsc_analyzer", os.path.join(_here, "analyzer.py"))
    _sm = _load("ffl_jsc_sm_driver", os.path.join(os.path.dirname(_here), "spidermonkey", "driver.py"))
    analyze_seed, classify = _a.analyze_seed, _a.classify
    _EPILOGUE, _guard, _toplevel_callables = _sm._EPILOGUE, _sm._guard, _sm._toplevel_callables


JS_HEAT = os.environ.get("FFL_JSC_HEAT", "1") != "0"


_FUZZER_AGENT_RE = re.compile(r"--use\w+FuzzerAgent=(?:true|1)$")


def apply_harness(source):
    """The program, guarded, followed by the call-everything epilogue."""
    if not JS_HEAT:
        return source
    head, body = [], []
    for line in source.splitlines():
        s = line.strip()
        if not body and s in ('"use strict";', "'use strict';", '"use strict"', "'use strict'"):
            head.append(line)
        else:
            body.append(line)
    text = "\n".join(body)
    names = _toplevel_callables(text)
    if not names:
        return source
    decl = "var __FFL_NAMES = [" + ",".join('"%s"' % n for n in names[:200]) + "];"
    return "\n".join(head + [decl, _guard(text), _EPILOGUE]) + "\n"


# run-jsc-stress-tests' EAGER_OPTIONS and NO_CJIT_OPTIONS, verbatim.
EAGER = ["--thresholdForJITAfterWarmUp=10", "--thresholdForJITSoon=10",
         "--thresholdForOptimizeAfterWarmUp=20", "--thresholdForOptimizeAfterLongWarmUp=20",
         "--thresholdForOptimizeSoon=20", "--thresholdForFTLOptimizeAfterWarmUp=20",
         "--thresholdForFTLOptimizeSoon=20", "--maximumEvalCacheableSourceLength=150000",
         "--useEagerCodeBlockJettisonTiming=true", "--repatchBufferingCountdown=0"]
NO_CJIT = ["--useConcurrentJIT=false", "--thresholdForJITAfterWarmUp=100", "--scribbleFreeCells=true"]


class JSCDriver(BaseDriver):
    """Drives the shell built by projects/jsc/setup.py."""

    TIER_OPTIONS = [
        EAGER,
        EAGER + ["--useConcurrentJIT=false"],
        NO_CJIT,
        EAGER + ["--useFTLJIT=false"],
        EAGER + ["--useDFGJIT=false"],
        EAGER + ["--useLLInt=false"],
        EAGER + ["--forceUnlinkedDFG=true"],
        ["--useJIT=false"],
        [],
    ]
    TIER_WEIGHTS = [36, 22, 10, 6, 3, 5, 6, 2, 10]

    # Verification and perturbation modes; 0-2 drawn per run.
    EXTRA_OPTIONS = [
        "--validateGraph=true", "--validateBytecode=true", "--validateGraphAtEachPhase=true",
        "--forceOSRExitToLLInt=true", "--forcePolyProto=true", "--alwaysHaveABadTime=true",
        "--validateFTLOSRExitLiveness=true", "--validateBCE=true",
        "--useB3HoistLoopInvariantValues=true", "--maximumInliningDepth=1",
        "--useAccessInlining=false", "--usePutStackSinking=false",
        "--useArrayAllocationProfiling=false", "--allowDoubleShape=false",
        "--useOSREntryToDFG=false", "--useOSREntryToFTL=false",
        "--useRandomizingExecutableIslandAllocation=true", "--useZombieMode=true",
    ]
    GC_OPTIONS = [
        ["--collectContinuously=true", "--useGenerationalGC=false"],
        ["--verifyGC=true"],
        ["--useConcurrentGC=false"],
        ["--useGenerationalGC=false"],
        ["--scribbleFreeCells=true"],
    ]

    # Always present: the stress runner's BASE_OPTIONS minus $vm (its
    # functions take raw cells and crash by design on wrong arguments,
    # which fused code hands them), a watchdog well inside the subprocess
    # timeout, and a cap on the GC heap (`ulimit -v` cannot be used: the
    # Gigacage reserves tens of GB of address space at startup).
    BASE_OPTIONS = ["--validateOptions=true", "--useFunctionDotArguments=true",
                    "--validateExceptionChecks=true", "--maxPerThreadStackUsage=1572864"]

    def __init__(self, config):
        super().__init__(config)
        exec_cfg = config.get("execution", {})
        self.watchdog_ms = int(exec_cfg.get("watchdog_ms", 8000))
        self.heap_mb = int(exec_cfg.get("heap_mb", 2048))
        root = os.path.join(self.ffl_root, "projects", "jsc")
        self.jsc = os.environ.get("FFL_JSC") or os.path.join(
            root, "webkit-src", "WebKitBuild", "Debug", "bin", "jsc")

    def _choose_options(self, facts):
        opts = list(self.BASE_OPTIONS)
        opts += [f"--watchdog={self.watchdog_ms}", f"--gcMaxHeapSize={self.heap_mb * 1024 * 1024}"]
        opts += random.choices(self.TIER_OPTIONS, weights=self.TIER_WEIGHTS, k=1)[0]
        opts += random.sample(self.EXTRA_OPTIONS, random.choice([0, 0, 1, 1, 2]))
        if random.random() < 0.25:
            opts += random.choice(self.GC_OPTIONS)
        # The seed's own options last: they are what the test is about,
        # and the later of two settings wins.
        opts += facts.get("options") or []
        seen, out = {}, []
        for o in opts:
            seen[o.split("=", 1)[0]] = o
        for o in opts:
            k = o.split("=", 1)[0]
            if seen.get(k) == o:
                out.append(o)
                seen.pop(k)
        # The VM takes one FuzzerAgent (VM::setFuzzerAgent asserts it);
        # two parents' `//@` lines can each enable a different one. The
        # last, as for any other option, wins.
        agents = [o for o in out if _FUZZER_AGENT_RE.match(o)]
        return [o for o in out if o not in agents[:-1]]

    def execute(self, seed):
        start = time.time()
        workdir = self._make_workdir()
        cmd = "unknown"
        rc, stdout, stderr = 1, "", ""
        try:
            facts = analyze_seed(seed.content)
            script = os.path.join(workdir, "test.js")
            with open(script, "w", encoding="utf-8") as f:
                f.write(apply_harness(seed.content or ""))
            module = " -m" if facts.get("is_module") else ""
            cmd = (f"{shlex.quote(self.jsc)} {' '.join(self._choose_options(facts))}{module} "
                   f"{shlex.quote(script)}")
            rc, stdout, stderr = self._run_command(cmd, cwd=workdir)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        verdict = classify(f"{stdout}\n{stderr}", rc, facts)
        result = ExecutionResult(
            return_code=rc, stdout=stdout, stderr=stderr,
            time=time.time() - start,
            crashed=verdict["is_bug"], signature=verdict["signature"])
        result.command = cmd
        return result
