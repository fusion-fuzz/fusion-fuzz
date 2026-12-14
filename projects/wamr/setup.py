"""
projects/wamr/setup.py — clone and build WAMR's iwasm three ways.

WAMR decides its execution engine at compile time, so one binary cannot
cover it (see driver.py):

  build-fast  fast interpreter + SIMD (SIMDe), tail call, extended const
  build-jit   classic interpreter + Fast JIT, selectable per run
  build-gc    classic interpreter + GC, typed function references, legacy
              exception handling, memory64, multi-memory

Every build: clang, ASan+UBSan through WAMR's own WAMR_BUILD_SANITIZER
(it also adjusts WAMR's hardware bounds checking to coexist with ASan),
and BH_DEBUG=1, which is what turns `bh_assert` on — without it WAMR's
internal assertions compile to nothing in a release-type build. AOT and
LLVM JIT are off: they need an LLVM build of WAMR's own pinned version.

wabt is needed for its wat2wasm and is set up first if missing.
"""

import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "wabt"))
import wat_build as B  # noqa: E402

URL = "https://github.com/bytecodealliance/wasm-micro-runtime.git"

COMMON = ["-DWAMR_BUILD_SANITIZER=asan,ubsan", "-DWAMR_BUILD_AOT=0",
          "-DWAMR_BUILD_LIBC_WASI=1", "-DWAMR_BUILD_DUMP_CALL_STACK=1"]
BUILDS = {
    "fast": ["-DWAMR_BUILD_WASM_SPEC2=1", "-DWAMR_BUILD_INTERP=1",
             "-DWAMR_BUILD_FAST_INTERP=1", "-DWAMR_BUILD_TAIL_CALL=1",
             "-DWAMR_BUILD_EXTENDED_CONST_EXPR=1"],
    "jit":  ["-DWAMR_BUILD_INTERP=1", "-DWAMR_BUILD_FAST_INTERP=0",
             "-DWAMR_BUILD_FAST_JIT=1", "-DWAMR_BUILD_SIMD=0",
             "-DWAMR_BUILD_REF_TYPES=1", "-DWAMR_BUILD_BULK_MEMORY=1",
             "-DWAMR_BUILD_TAIL_CALL=1"],
    "gc":   ["-DWAMR_BUILD_INTERP=1", "-DWAMR_BUILD_FAST_INTERP=0",
             "-DWAMR_BUILD_SIMD=0", "-DWAMR_BUILD_GC=1",
             "-DWAMR_BUILD_EXCE_HANDLING=1", "-DWAMR_BUILD_MEMORY64=1",
             "-DWAMR_BUILD_MULTI_MEMORY=1", "-DWAMR_BUILD_TAIL_CALL=1",
             "-DWAMR_BUILD_EXTENDED_CONST_EXPR=1"],
}


def _ensure_wabt(project_root):
    wabt_root = os.path.join(os.path.dirname(project_root), "wabt")
    spec = importlib.util.spec_from_file_location("ffl_wabt_setup", os.path.join(wabt_root, "setup.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not mod.built(wabt_root):
        mod.setup(wabt_root)


def setup(project_root):
    project_root = os.path.abspath(project_root)
    _ensure_wabt(project_root)
    src = os.path.join(project_root, "wamr-src")
    B.clone(URL, src)
    platform = os.path.join(src, "product-mini", "platforms", "linux")
    # WAMR's sanitizer switch passes -fsanitize itself, so only clang and
    # the assertion-keeping flags come from cmake_flags here.
    flags = [a for a in B.cmake_flags(extra_c="-DBH_DEBUG=1") if "fsanitize" not in a]
    for name, opts in BUILDS.items():
        out = os.path.join(project_root, f"build-{name}")
        if os.path.exists(os.path.join(out, "iwasm")) and os.environ.get("FFL_WAMR_REBUILD") != "1":
            print(f"iwasm ({name}) already built")
            continue
        B.cmake_build(platform, out, flags + COMMON + opts)
        if not os.path.exists(os.path.join(out, "iwasm")):
            raise RuntimeError(f"iwasm ({name}) build finished but the binary is missing")
