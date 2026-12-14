"""
Build plumbing shared by the wabt, wasmedge and wamr setup scripts.

All three are CMake projects built with clang and ASan+UBSan (see
core/toolchain.py for why clang, and why sanitizers are the oracle). The
sanitizer flags are passed directly rather than through each project's
own switches: wabt's USE_ASAN/USE_UBSAN refuse to be combined ("Only one
sanitizer allowed"), and WasmEdge has a UBSan switch but none for ASan.

Release-level optimisation with assertions kept: CMake's RelWithDebInfo
adds -DNDEBUG, which compiles out every assert() — the engines' own
invariant checks, half the oracle — so its flags are replaced with
`-O2 -g`.

cmake and ninja are taken from PATH; when absent they are pip-installed
into projects/wabt/deps/py (no root needed), which is how this was first
built on a host without either.
"""

import os
import shutil
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import toolchain  # noqa: E402

_PYDEPS = os.path.join(_HERE, "deps", "py")


def run(cmd, cwd=None, env=None):
    print(f"[run] {cmd[:240]}")
    subprocess.run(["bash", "-c", cmd], check=True, cwd=cwd, env=env)


def tool(name):
    """cmake or ninja: $FFL_<NAME>, PATH, or a local pip install."""
    env = os.environ.get(f"FFL_{name.upper()}")
    if env and os.path.exists(env):
        return env
    found = shutil.which(name)
    if found:
        return found
    local = os.path.join(_PYDEPS, "bin", name)
    if not os.path.exists(local):
        print(f"{name} not on PATH: installing it into {_PYDEPS}")
        run(f"{sys.executable} -m pip install --quiet --target {_PYDEPS} cmake ninja")
    if not os.path.exists(local):
        raise RuntimeError(f"{name} not found and could not be installed into {_PYDEPS}")
    return local


def build_env():
    env = dict(os.environ)
    # pip --target puts the packages beside bin/; the cmake wrapper
    # script imports its own package from there.
    if os.path.isdir(_PYDEPS):
        env["PYTHONPATH"] = _PYDEPS + os.pathsep + env.get("PYTHONPATH", "")
        env["PATH"] = os.path.join(_PYDEPS, "bin") + os.pathsep + env.get("PATH", "")
    return env


def cmake_flags(extra_c=""):
    """-D arguments: clang, ASan+UBSan (unless FFL_NO_SANITIZERS=1),
    assertions on."""
    cc, cxx = toolchain.require_clang()
    args = [f"-DCMAKE_C_COMPILER={cc}", f"-DCMAKE_CXX_COMPILER={cxx}",
            "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
            f"'-DCMAKE_C_FLAGS_RELWITHDEBINFO=-O2 -g {extra_c}'",
            f"'-DCMAKE_CXX_FLAGS_RELWITHDEBINFO=-O2 -g {extra_c}'"]
    if toolchain.sanitizers_enabled():
        san = ("-fsanitize=address,undefined -fno-sanitize-recover=all "
               "-fno-omit-frame-pointer")
        link = "-fsanitize=address,undefined"
        args += [f"'-DCMAKE_C_FLAGS={san}'", f"'-DCMAKE_CXX_FLAGS={san}'",
                 f"-DCMAKE_EXE_LINKER_FLAGS={link}",
                 f"-DCMAKE_SHARED_LINKER_FLAGS={link}"]
    return args


def clone(url, dest, branch=None, submodules=False):
    if os.path.isdir(os.path.join(dest, ".git")):
        run("git pull --ff-only || true", cwd=dest)
        if submodules:
            run("git submodule update --init --depth=1 --recursive", cwd=dest)
        return
    if os.path.exists(dest):
        raise RuntimeError(f"{dest} exists but is not a git checkout")
    b = f"--branch {branch} " if branch else ""
    sub = "--recurse-submodules --shallow-submodules " if submodules else ""
    run(f"git clone --depth=1 {b}{sub}{url} {dest}")


def cmake_build(src, build, args, jobs=None):
    env = build_env()
    cmake, ninja = tool("cmake"), tool("ninja")
    jobs = jobs or os.environ.get("FFL_WAT_JOBS") or str(max(1, (os.cpu_count() or 4) - 2))
    run(f"{cmake} -G Ninja -DCMAKE_MAKE_PROGRAM={ninja} -S {src} -B {build} "
        + " ".join(args), env=env)
    run(f"{ninja} -C {build} -j{jobs}", env=env)
