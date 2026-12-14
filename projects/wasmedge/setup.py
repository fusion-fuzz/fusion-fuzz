"""
projects/wasmedge/setup.py — clone and build WasmEdge for FusionFuzz.

Built with its LLVM backend, so the driver can reach the JIT and the AOT
compiler (wasmedgec) as well as the interpreter, and with the experimental
WAT loader (WASMEDGE_BUILD_WAT, tree-sitter based), a second, independent
text front end. clang, ASan+UBSan and assertions as for the other targets.

LLVM: the distro's llvm-14-dev is enough, but WasmEdge's AOT path links
lld as a library and Ubuntu ships its headers separately (liblld-14-dev).
Without root, `apt-get download` + `dpkg -x` unpacks it into deps/root,
which is what this does when the system has no lld cmake package. lld-14
comes along only because LLDTargets.cmake insists the `lld` binary exist.
Set FFL_WASMEDGE_LLVM=0 to build the interpreter alone.

wabt is needed for its wat2wasm and is set up first if missing.
"""

import glob
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "wabt"))
import wat_build as B  # noqa: E402

URL = "https://github.com/WasmEdge/WasmEdge.git"


def _ensure_wabt(project_root):
    wabt_root = os.path.join(os.path.dirname(project_root), "wabt")
    spec = importlib.util.spec_from_file_location("ffl_wabt_setup", os.path.join(wabt_root, "setup.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not mod.built(wabt_root):
        mod.setup(wabt_root)


def _llvm_dir():
    for d in sorted(glob.glob("/usr/lib/llvm-*/lib/cmake/llvm"), reverse=True):
        return d
    return None


def _lld_dir(project_root, llvm_dir):
    sys_lld = os.path.join(os.path.dirname(llvm_dir), "lld")
    if os.path.exists(os.path.join(sys_lld, "LLDConfig.cmake")):
        return sys_lld
    ver = llvm_dir.split("/llvm-")[1].split("/")[0]
    root = os.path.join(project_root, "deps", "root")
    local = os.path.join(root, "usr", "lib", f"llvm-{ver}", "lib", "cmake", "lld")
    if not os.path.exists(os.path.join(local, "LLDConfig.cmake")):
        debs = os.path.join(project_root, "deps", "debs")
        os.makedirs(debs, exist_ok=True)
        B.run(f"apt-get download liblld-{ver}-dev liblld-{ver} lld-{ver}", cwd=debs)
        B.run(f"for f in *.deb; do dpkg -x $f {root}; done", cwd=debs)
    return local


def setup(project_root):
    project_root = os.path.abspath(project_root)
    _ensure_wabt(project_root)
    src = os.path.join(project_root, "wasmedge-src")
    B.clone(URL, src)
    build = os.path.join(project_root, "wasmedge-build")
    binary = os.path.join(build, "tools", "wasmedge", "wasmedge")
    if os.path.exists(binary) and os.environ.get("FFL_WASMEDGE_REBUILD") != "1":
        print("wasmedge already built (FFL_WASMEDGE_REBUILD=1 to rebuild)")
        return
    args = B.cmake_flags() + ["-DWASMEDGE_BUILD_PLUGINS=OFF", "-DWASMEDGE_BUILD_TESTS=OFF",
                              "-DWASMEDGE_BUILD_WAT=ON", "-DWASMEDGE_FORCE_DISABLE_LTO=ON"]
    llvm = _llvm_dir() if os.environ.get("FFL_WASMEDGE_LLVM", "1") != "0" else None
    if llvm:
        args += ["-DWASMEDGE_USE_LLVM=ON", f"-DLLVM_DIR={llvm}",
                 f"-DLLD_DIR={_lld_dir(project_root, llvm)}"]
    else:
        args += ["-DWASMEDGE_USE_LLVM=OFF"]
    B.cmake_build(src, build, args)
    if not os.path.exists(binary):
        raise RuntimeError(f"wasmedge build finished but {binary} is missing")
