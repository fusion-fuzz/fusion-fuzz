"""Which fusion strategies each project offers, and `get_strategies`, which
builds a run's strategy pool from the command-line flags."""

import logging
import os
from dataclasses import dataclass

from core.fusion.langs.clang import (
    CUDADeclarationFusionStrategy, CUDAFusionStrategy, CUDAStateFusionStrategy,
    ClangDeclarationFusionStrategy, ClangFusionStrategy, ClangStateFusionStrategy,
)
from core.fusion.langs.cpython import (
    CPythonDeclarationFusionStrategy, CPythonFusionStrategy,
    CPythonStateFusionStrategy,
)
from core.fusion.langs.csharp import (
    CSharpDeclarationFusionStrategy, CSharpFusionStrategy, CSharpStateFusionStrategy,
)
from core.fusion.langs.kotlin import (
    KotlinDeclarationFusionStrategy, KotlinFusionStrategy, KotlinStateFusionStrategy,
)
from core.fusion.langs.fortran import (
    FlangDeclarationFusionStrategy, FlangFusionStrategy, FlangStateFusionStrategy,
    LFortranDeclarationFusionStrategy, LFortranFusionStrategy,
    LFortranStateFusionStrategy,
)
from core.fusion.langs.go import (
    GoDeclarationFusionStrategy, GoFusionStrategy, GoStateFusionStrategy,
)
from core.fusion.langs.haskell import (
    HaskellDeclarationFusionStrategy, HaskellFusionStrategy,
    HaskellStateFusionStrategy,
)
from core.fusion.langs.java import (
    JavaDeclarationFusionStrategy, JavaFusionStrategy, JavaStateFusionStrategy,
)
from core.fusion.langs.javascript import (
    V8DeclarationFusionStrategy, V8FusionStrategy, V8StateFusionStrategy,
)
from core.fusion.langs.julia import (
    JuliaDeclarationFusionStrategy, JuliaFusionStrategy, JuliaStateFusionStrategy,
)
from core.fusion.langs.lean import (
    LeanDeclarationFusionStrategy, LeanFusionStrategy, LeanStateFusionStrategy,
)
from core.fusion.langs.mlir import (
    MLIRDeclarationFusionStrategy, MLIRFusionStrategy, MLIRStateFusionStrategy,
)
from core.fusion.langs.mojo import (
    MojoDeclarationFusionStrategy, MojoFusionStrategy, MojoStateFusionStrategy,
)
from core.fusion.langs.naga import (
    NagaDeclarationFusionStrategy, NagaFusionStrategy, NagaStateFusionStrategy,
)
from core.fusion.langs.php import (
    PHPDeclarationFusionStrategy, PHPFusionStrategy, PHPStateFusionStrategy,
)
from core.fusion.langs.r import (
    RDeclarationFusionStrategy, RFusionStrategy, RStateFusionStrategy,
)
from core.fusion.langs.ruby import (
    RubyDeclarationFusionStrategy, RubyFusionStrategy, RubyStateFusionStrategy,
)
from core.fusion.langs.rust import (
    RustFusionStrategy, RustStateFusionStrategy, RustStructFusionStrategy,
)
from core.fusion.langs.swift import (
    SwiftDeclarationFusionStrategy, SwiftFusionStrategy, SwiftStateFusionStrategy,
)
from core.fusion.langs.tvm import (
    TVMDeclarationFusionStrategy, TVMFusionStrategy, TVMStateFusionStrategy,
)
from core.fusion.langs.typescript import (
    TypeScriptDeclarationFusionStrategy, TypeScriptFusionStrategy,
    TypeScriptStateFusionStrategy,
)
from core.fusion.langs.wat import (
    WATDeclarationFusionStrategy, WATFusionStrategy, WATStateFusionStrategy,
)
from core.fusion.langs.xla import (
    XLADeclarationFusionStrategy, XLAFusionStrategy, XLAStateFusionStrategy,
)

logger = logging.getLogger("FFL.Fusion")


# ==========================================
# Strategy Factory (Updated)
# ==========================================

@dataclass(frozen=True)
class _StrategySet:
    """The three fusion strategies a project provides, plus where it lives.

    `state` is None for projects that have none. `struct_alias` marks the
    one project (Rust) whose declaration strategy is also reachable via
    --struct-fusion, its original name for the same technique — the flag
    must stay a no-op everywhere else, or it silently enables declaration
    fusion for languages the user never asked about.
    """
    project_root: str
    dataflow: type = None
    declaration: type = None
    state: type = None
    struct_alias: bool = False


def _instantiate(cls, project_root: str, lightweight: bool):
    """Construct a strategy, passing `lightweight` only to those that take
    it — declaration strategies don't (they require --pre-analysis and are
    disabled without it)."""
    import inspect
    if "lightweight" in inspect.signature(cls.__init__).parameters:
        return cls(project_root=project_root, lightweight=lightweight)
    return cls(project_root=project_root)


# Which strategies each project offers. Adding a language means adding its
# classes and one row here — previously it meant appending another branch
# to a ten-way if-chain that all ten rows duplicated verbatim.
STRATEGY_REGISTRY = {
    "haskell":  _StrategySet("projects/haskell",  HaskellFusionStrategy,
                             HaskellDeclarationFusionStrategy, HaskellStateFusionStrategy),
    "php":      _StrategySet("projects/php",      PHPFusionStrategy,
                             PHPDeclarationFusionStrategy, PHPStateFusionStrategy),
    "clang":    _StrategySet("projects/clang",    ClangFusionStrategy,
                             ClangDeclarationFusionStrategy, ClangStateFusionStrategy),
    # GCC consumes the same languages as clang (C/C++), so it reuses clang's
    # three strategies verbatim rather than cloning them. The strategies are
    # source-to-source and never invoke a compiler, so nothing in them is
    # clang-specific; what differs between the two targets is the driver and
    # the crash oracle, which are per-project files already.
    "gcc":      _StrategySet("projects/gcc",      ClangFusionStrategy,
                             ClangDeclarationFusionStrategy, ClangStateFusionStrategy),
    # CUDA is C++ with attributes; the clang strategies apply as they are,
    # except that every child must stay a .cu file (the clang extension
    # logic would file it as .c): CUDA* below pin the result language.
    "cuda":     _StrategySet("projects/cuda",     CUDAFusionStrategy,
                             CUDADeclarationFusionStrategy, CUDAStateFusionStrategy),
    "flang":    _StrategySet("projects/flang",    FlangFusionStrategy,
                             FlangDeclarationFusionStrategy, FlangStateFusionStrategy),
    "lfortran": _StrategySet("projects/lfortran", LFortranFusionStrategy,
                             LFortranDeclarationFusionStrategy, LFortranStateFusionStrategy),
    "cpython":  _StrategySet("projects/cpython",  CPythonFusionStrategy,
                             CPythonDeclarationFusionStrategy, CPythonStateFusionStrategy),
    "ruby":     _StrategySet("projects/ruby",     RubyFusionStrategy,
                             RubyDeclarationFusionStrategy, RubyStateFusionStrategy),
    "typescript": _StrategySet("projects/typescript", TypeScriptFusionStrategy,
                               TypeScriptDeclarationFusionStrategy,
                               TypeScriptStateFusionStrategy),
    "r":        _StrategySet("projects/r",        RFusionStrategy,
                             RDeclarationFusionStrategy, RStateFusionStrategy),
    "julia":    _StrategySet("projects/julia",    JuliaFusionStrategy,
                             JuliaDeclarationFusionStrategy, JuliaStateFusionStrategy),
    "mlir":     _StrategySet("projects/mlir",     MLIRFusionStrategy,
                             MLIRDeclarationFusionStrategy, MLIRStateFusionStrategy),
    # Triton's triton-opt is an MLIR pass driver reading and writing the
    # same textual IR, so it reuses MLIR's three strategies verbatim — the
    # arrangement GCC has with clang's and tint has with naga's. The
    # strategies are source-to-source and never invoke a compiler; nothing
    # in them is specific to a dialect. What differs between the two
    # targets is the driver (which pass pipeline to run) and the crash
    # oracle.
    "triton":   _StrategySet("projects/triton",   MLIRFusionStrategy,
                             MLIRDeclarationFusionStrategy, MLIRStateFusionStrategy),
    "swift":    _StrategySet("projects/swift",    SwiftFusionStrategy,
                             SwiftDeclarationFusionStrategy, SwiftStateFusionStrategy),
    "naga":     _StrategySet("projects/naga",     NagaFusionStrategy,
                             NagaDeclarationFusionStrategy, NagaStateFusionStrategy),
    # tint is Dawn's WGSL compiler — the same language naga handles — so it
    # reuses naga's three strategies verbatim, the way GCC reuses clang's
    # and SpiderMonkey reuses V8's. The strategies are source-to-source and
    # never invoke a compiler; nothing in them is naga-specific. What
    # differs between the two targets is the driver and the crash oracle.
    "tint":     _StrategySet("projects/tint",     NagaFusionStrategy,
                             NagaDeclarationFusionStrategy, NagaStateFusionStrategy),
    # Rust has no state-fusion strategy; --struct-fusion is its own name for
    # the declaration technique.
    "rust":     _StrategySet("projects/rust",     RustFusionStrategy,
                             RustStructFusionStrategy, RustStateFusionStrategy,
                             struct_alias=True),
    "v8":       _StrategySet("projects/v8",       V8FusionStrategy,
                             V8DeclarationFusionStrategy, V8StateFusionStrategy),
    # SpiderMonkey consumes the same language as V8, so it reuses the same
    # three strategies verbatim rather than cloning them — the same
    # arrangement GCC has with clang's. The strategies are source-to-source
    # and never invoke an engine: nothing in split_js_file,
    # js_toplevel_names or assemble_js_file is V8-specific. What differs
    # between the two targets is the driver, the execution harness and the
    # crash oracle, which are per-project files already.
    "spidermonkey": _StrategySet("projects/spidermonkey", V8FusionStrategy,
                                 V8DeclarationFusionStrategy,
                                 V8StateFusionStrategy),
    "jsc":      _StrategySet("projects/jsc",      V8FusionStrategy,
                             V8DeclarationFusionStrategy, V8StateFusionStrategy),
    "go":       _StrategySet("projects/go",       GoFusionStrategy,
                             GoDeclarationFusionStrategy, GoStateFusionStrategy),
    # OpenJDK: javac and HotSpot both consume Java source (the driver
    # compiles, then runs), so one strategy set serves both targets.
    "openjdk":  _StrategySet("projects/openjdk",  JavaFusionStrategy,
                             JavaDeclarationFusionStrategy, JavaStateFusionStrategy),
    # .NET: Roslyn compiles, RyuJIT runs; one C# strategy set for both.
    "dotnet":   _StrategySet("projects/dotnet",   CSharpFusionStrategy,
                             CSharpDeclarationFusionStrategy, CSharpStateFusionStrategy),
    # Kotlin: K2 compiles the child to JVM bytecode, HotSpot runs it.
    "kotlin":   _StrategySet("projects/kotlin",   KotlinFusionStrategy,
                             KotlinDeclarationFusionStrategy, KotlinStateFusionStrategy),
    # XLA consumes HLO text modules; core/syntax/hlo.py reads and writes them.
    "tvm":      _StrategySet("projects/tvm",      TVMFusionStrategy,
                             TVMDeclarationFusionStrategy, TVMStateFusionStrategy),
    "mojo":     _StrategySet("projects/mojo",     MojoFusionStrategy,
                             MojoDeclarationFusionStrategy, MojoStateFusionStrategy),
    "lean":     _StrategySet("projects/lean",     LeanFusionStrategy,
                             LeanDeclarationFusionStrategy, LeanStateFusionStrategy),
    "xla":      _StrategySet("projects/xla",      XLAFusionStrategy,
                             XLADeclarationFusionStrategy, XLAStateFusionStrategy),
    # wabt, WasmEdge and WAMR all consume WebAssembly text (WasmEdge and
    # WAMR via wabt's wat2wasm), so they share one set of strategies, as
    # tint shares naga's. What differs is the driver: wabt's own tools,
    # WasmEdge's interpreter/AOT/WAT loader, WAMR's interpreters and JIT.
    "wabt":     _StrategySet("projects/wabt",     WATFusionStrategy,
                             WATDeclarationFusionStrategy, WATStateFusionStrategy),
    "wasmedge": _StrategySet("projects/wasmedge", WATFusionStrategy,
                             WATDeclarationFusionStrategy, WATStateFusionStrategy),
    "wamr":     _StrategySet("projects/wamr",     WATFusionStrategy,
                             WATDeclarationFusionStrategy, WATStateFusionStrategy),
}


def get_strategies(project_name=None, dataflow_fusion=False,
                    struct_fusion=False, declaration_fusion=False, state_fusion=False,
                    pre_analysis_enabled=True,
                    clang_langs=None):
    """
    Build the pool of fusion strategies for `project_name`. Each of
    dataflow_fusion/state_fusion/declaration_fusion independently adds its
    matching strategy (where the project has one) to the pool.
    core/orchestrator.py's process_iteration then *combines* techniques
    from that pool on the same parent pair instead of picking just one:
    each technique in the pool independently has an 80% chance of being
    applied (falling back to one uniformly-random technique if every draw
    comes up empty, so a pair is never left untouched). Pass any
    subset of the flags to restrict the pool (e.g. --dataflow-fusion
    alone always yields a chain of length 1, same as before); pass none
    to get the default, which is now every technique the project
    supports (so combined fusion is on by default) rather than dataflow
    fusion alone.

    pre_analysis_enabled (--pre-analysis) gates the richer per-seed
    metadata every strategy would otherwise prefer to consume. When False:
      - dataflow fusion falls back to a very lightweight, on-the-fly rule
        for every project: scan each side's variables directly from its
        source text (no parse-time dataflow graph, no dependency-graph
        grouping) and connect one uniformly random pair. (cpython, swift,
        rust, mlir, haskell already work this way regardless of this flag
        — they never depended on cached metadata to begin with; only php/
        clang/flang/lfortran's default dataflow mode normally consumes a
        parse-time dataflow graph, and this flag makes them bypass it.)
      - state fusion falls back to picking any uniformly random line as
        the splice point, instead of core/fusion/state_analysis.py's live-
        variable-count analysis (or Haskell's category scan).
      - declaration fusion is disabled outright (not considered feasible
        without --pre-analysis) — a warning is logged if it would
        otherwise have been requested (explicitly or via the "no flags"
        default).
    """
    # Default: if no technique is explicitly requested, enable every
    # technique the project has — process_iteration's chaining is what
    # actually varies how many of them apply to a given child.
    if not dataflow_fusion and not declaration_fusion and not state_fusion and not struct_fusion:
        dataflow_fusion = True
        declaration_fusion = True
        state_fusion = True

    lightweight = not pre_analysis_enabled
    if lightweight and (declaration_fusion or struct_fusion):
        logger.warning(
            "--pre-analysis is not enabled: declaration fusion isn't "
            "feasible without its richer per-seed metadata, so "
            "--declaration-fusion/--struct-fusion is being disabled for "
            "this run. Dataflow fusion falls back to a lightweight, "
            "on-the-fly random-variable-connect rule, and state fusion "
            "falls back to picking any random line, for every project."
        )
        declaration_fusion = False
        struct_fusion = False

    strategies = []

    entry = STRATEGY_REGISTRY.get(project_name)
    if entry is not None:
        if not os.path.exists(entry.project_root):
            return strategies
        want_declaration = declaration_fusion or (struct_fusion and entry.struct_alias)
        wanted = [(dataflow_fusion, entry.dataflow),
                  (want_declaration, entry.declaration),
                  (state_fusion, entry.state)]
        for requested, cls in wanted:
            if requested and cls is not None:
                strategies.append(_instantiate(cls, entry.project_root, lightweight))
        return strategies

    # Fallback / Legacy behavior — only for the "no project specified" case;
    # an unrecognized (or removed) project_name falls through to here too if
    # we don't guard it, and would otherwise silently get an arbitrary mix
    # of other languages' strategies instead of the empty pool the caller
    # should see (main.py fails fast on an empty pool).
    if project_name is None:
        if os.path.exists("projects/php"):
            strategies.append(PHPFusionStrategy(project_root="projects/php"))
        if os.path.exists("projects/cpython"):
            strategies.append(CPythonFusionStrategy(project_root="projects/cpython"))
        if os.path.exists("projects/mlir"):
            strategies.append(MLIRFusionStrategy(project_root="projects/mlir"))
        if os.path.exists("projects/rust"):
            strategies.append(RustFusionStrategy(project_root="projects/rust"))
    return strategies
