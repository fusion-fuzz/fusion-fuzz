"""Program fusion: combine two seed programs into one test program.

The algorithms are language-independent and live here:

    base.py            Seed, FusionStrategy and the generic dataflow, state
                       and declaration fusion algorithms
    state_analysis.py  finding states of interest and segment boundaries
    mutation.py        the mutators applied to seeds before fusion
    registry.py        which strategies each project offers; get_strategies

langs/ holds one module per language. Each module only supplies the
language-specific hooks: how to find names, scopes, statement boundaries
and preambles, and how to splice code without breaking the syntax.
"""

from core.fusion.base import Seed, FusionStrategy, GenericDataflowStrategy
from core.fusion.registry import STRATEGY_REGISTRY, get_strategies
from core.fusion.langs.clang import (
    ClangFusionStrategy, ClangDeclarationFusionStrategy, ClangStateFusionStrategy,
    CUDAFusionStrategy, CUDADeclarationFusionStrategy, CUDAStateFusionStrategy,
)
from core.fusion.langs.cpython import (
    CPythonFusionStrategy, CPythonStateFusionStrategy,
    CPythonDeclarationFusionStrategy,
)
from core.fusion.langs.csharp import (
    CSharpFusionStrategy, CSharpStateFusionStrategy, CSharpDeclarationFusionStrategy,
)
from core.fusion.langs.kotlin import (
    KotlinFusionStrategy, KotlinStateFusionStrategy, KotlinDeclarationFusionStrategy,
)
from core.fusion.langs.fortran import (
    FlangFusionStrategy, FlangStateFusionStrategy, FlangDeclarationFusionStrategy,
    LFortranFusionStrategy, LFortranStateFusionStrategy,
    LFortranDeclarationFusionStrategy,
)
from core.fusion.langs.go import (
    GoFusionStrategy, GoStateFusionStrategy, GoDeclarationFusionStrategy,
)
from core.fusion.langs.haskell import (
    HaskellFusionStrategy, HaskellStateFusionStrategy,
    HaskellDeclarationFusionStrategy,
)
from core.fusion.langs.java import (
    JavaFusionStrategy, JavaStateFusionStrategy, JavaDeclarationFusionStrategy,
)
from core.fusion.langs.javascript import (
    V8FusionStrategy, V8StateFusionStrategy, V8DeclarationFusionStrategy,
)
from core.fusion.langs.julia import (
    JuliaFusionStrategy, JuliaStateFusionStrategy, JuliaDeclarationFusionStrategy,
)
from core.fusion.langs.lean import (
    LeanFusionStrategy, LeanStateFusionStrategy, LeanDeclarationFusionStrategy,
)
from core.fusion.langs.mlir import (
    MLIRFusionStrategy, MLIRStateFusionStrategy, MLIRDeclarationFusionStrategy,
)
from core.fusion.langs.mojo import (
    MojoFusionStrategy, MojoStateFusionStrategy, MojoDeclarationFusionStrategy,
)
from core.fusion.langs.naga import (
    NagaFusionStrategy, NagaStateFusionStrategy, NagaDeclarationFusionStrategy,
)
from core.fusion.langs.php import (
    PHPFusionStrategy, PHPStateFusionStrategy, PHPDeclarationFusionStrategy,
)
from core.fusion.langs.r import (
    RFusionStrategy, RStateFusionStrategy, RDeclarationFusionStrategy,
)
from core.fusion.langs.ruby import (
    RubyFusionStrategy, RubyStateFusionStrategy, RubyDeclarationFusionStrategy,
)
from core.fusion.langs.rust import (
    RustFusionStrategy, RustStructFusionStrategy, RustStateFusionStrategy,
)
from core.fusion.langs.swift import (
    SwiftFusionStrategy, SwiftStateFusionStrategy, SwiftDeclarationFusionStrategy,
)
from core.fusion.langs.tvm import (
    TVMFusionStrategy, TVMStateFusionStrategy, TVMDeclarationFusionStrategy,
)
from core.fusion.langs.typescript import (
    TypeScriptFusionStrategy, TypeScriptStateFusionStrategy,
    TypeScriptDeclarationFusionStrategy,
)
from core.fusion.langs.wat import (
    WATFusionStrategy, WATStateFusionStrategy, WATDeclarationFusionStrategy,
)
from core.fusion.langs.xla import (
    XLAFusionStrategy, XLAStateFusionStrategy, XLADeclarationFusionStrategy,
)

__all__ = [
    "Seed", "FusionStrategy", "GenericDataflowStrategy", "STRATEGY_REGISTRY",
    "get_strategies", "ClangFusionStrategy", "ClangDeclarationFusionStrategy",
    "ClangStateFusionStrategy", "CUDAFusionStrategy",
    "CUDADeclarationFusionStrategy", "CUDAStateFusionStrategy",
    "CPythonFusionStrategy", "CPythonStateFusionStrategy",
    "CPythonDeclarationFusionStrategy", "JavaFusionStrategy", "JavaStateFusionStrategy",
    "CSharpFusionStrategy", "CSharpStateFusionStrategy", "CSharpDeclarationFusionStrategy",
    "KotlinFusionStrategy", "KotlinStateFusionStrategy", "KotlinDeclarationFusionStrategy",
    "JavaDeclarationFusionStrategy", "FlangFusionStrategy",
    "FlangStateFusionStrategy", "FlangDeclarationFusionStrategy",
    "LFortranFusionStrategy", "LFortranStateFusionStrategy",
    "LFortranDeclarationFusionStrategy", "GoFusionStrategy",
    "GoStateFusionStrategy", "GoDeclarationFusionStrategy", "HaskellFusionStrategy",
    "HaskellStateFusionStrategy", "HaskellDeclarationFusionStrategy",
    "V8FusionStrategy", "V8StateFusionStrategy", "V8DeclarationFusionStrategy",
    "JuliaFusionStrategy", "JuliaStateFusionStrategy",
    "JuliaDeclarationFusionStrategy", "LeanFusionStrategy",
    "LeanStateFusionStrategy", "LeanDeclarationFusionStrategy",
    "MLIRFusionStrategy", "MLIRStateFusionStrategy",
    "MLIRDeclarationFusionStrategy", "MojoFusionStrategy",
    "MojoStateFusionStrategy", "MojoDeclarationFusionStrategy",
    "NagaFusionStrategy", "NagaStateFusionStrategy",
    "NagaDeclarationFusionStrategy", "PHPFusionStrategy", "PHPStateFusionStrategy",
    "PHPDeclarationFusionStrategy", "RFusionStrategy", "RStateFusionStrategy",
    "RDeclarationFusionStrategy", "RubyFusionStrategy", "RubyStateFusionStrategy",
    "RubyDeclarationFusionStrategy", "RustFusionStrategy",
    "RustStructFusionStrategy", "RustStateFusionStrategy", "SwiftFusionStrategy",
    "SwiftStateFusionStrategy", "SwiftDeclarationFusionStrategy",
    "TVMFusionStrategy", "TVMStateFusionStrategy", "TVMDeclarationFusionStrategy",
    "TypeScriptFusionStrategy", "TypeScriptStateFusionStrategy",
    "TypeScriptDeclarationFusionStrategy", "WATFusionStrategy",
    "WATStateFusionStrategy", "WATDeclarationFusionStrategy", "XLAFusionStrategy",
    "XLAStateFusionStrategy", "XLADeclarationFusionStrategy",
]
