"""
projects/wabt/setup.py — clone and build wabt for FusionFuzz.

wabt is both a target and the front end of the WasmEdge and WAMR adapters
(their drivers assemble each seed with this wat2wasm), so those two setups
call this one first when the build is missing.

Built with clang, ASan+UBSan and assertions (projects/wabt/wat_build.py).
The checkout's spec testsuite submodule is the main seed source.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wat_build as B  # noqa: E402

URL = "https://github.com/WebAssembly/wabt.git"
TOOLS = ("wat2wasm", "wasm2wat", "wasm-interp", "wast2json", "wasm2c")


def built(project_root):
    return all(os.path.exists(os.path.join(project_root, "wabt-build", t)) for t in TOOLS)


def setup(project_root):
    project_root = os.path.abspath(project_root)
    src = os.path.join(project_root, "wabt-src")
    B.clone(URL, src, submodules=True)
    if built(project_root) and os.environ.get("FFL_WABT_REBUILD") != "1":
        print("wabt already built (FFL_WABT_REBUILD=1 to rebuild)")
        return
    B.cmake_build(src, os.path.join(project_root, "wabt-build"),
                  B.cmake_flags() + ["-DBUILD_TESTS=OFF", "-DBUILD_LIBWASM=OFF",
                                     "-DUSE_INTERNAL_SHA256=ON"])
    if not built(project_root):
        raise RuntimeError("wabt build finished but its tools are missing")
