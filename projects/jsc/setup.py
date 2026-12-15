"""
projects/jsc/setup.py — fetch and build the JavaScriptCore shell.

Called by main.py as setup(project_root). Leaves a shell at
projects/jsc/webkit-src/WebKitBuild/Debug/bin/jsc plus a seed corpus
taken from JSC's own stress suite, JSTests/stress.

The checkout
------------
WebKit is large (LayoutTests alone is most of it), and the JSCOnly CMake
port reads only part of the tree, so the clone is shallow, blob-less and
sparse. The pattern set is non-cone: cone mode with a file path in it
silently drops the top-level files, root CMakeLists.txt included. Two
directories outside JavaScriptCore are needed although nothing of them is
built: Source/WebGPU (every port installs its C++ API header) and
Tools/TestWebKitAPI (OptionsJSCOnly.cmake turns API tests on for every
non-Windows build, and configure fails if the directory is missing; only
the `jsc` target is built).

The build
---------
CMAKE_BUILD_TYPE=Debug is what turns ASSERT on (WTF's ASSERT_ENABLED
follows NDEBUG); -O2 on top, as Fuzzilli's JSC build does, keeps it fast
enough to fuzz; -g1 keeps line tables without full debug info. clang-20
(see the Dockerfile): WebKit's headers trip clang-18 warnings, and
DEVELOPER_MODE builds with -Werror. ENABLE_STATIC_JSC links one binary.

Environment knobs:
  FFL_JSC_REPO / FFL_JSC_BRANCH   where to clone from
  FFL_JSC_JOBS                    ninja parallelism
"""

import multiprocessing
import os
import shutil
import subprocess

REPO = os.environ.get("FFL_JSC_REPO", "https://github.com/WebKit/WebKit.git")
BRANCH = os.environ.get("FFL_JSC_BRANCH", "main")

SPARSE = ["/*", "!/*/", "/Source/*", "!/Source/*/", "/Source/JavaScriptCore/", "/Source/WTF/",
          "/Source/bmalloc/", "/Source/cmake/", "/Source/ThirdParty/", "/Source/WebGPU/",
          "/Tools/*", "!/Tools/*/", "/Tools/Scripts/", "/Tools/TestWebKitAPI/", "/JSTests/"]

CMAKE_ARGS = [
    "-G", "Ninja", "-DPORT=JSCOnly", "-DCMAKE_BUILD_TYPE=Debug", "-DENABLE_STATIC_JSC=ON",
    "-DDEVELOPER_MODE=ON", "-DCMAKE_C_COMPILER=clang-20", "-DCMAKE_CXX_COMPILER=clang++-20",
    "-DCMAKE_C_FLAGS=-O2", "-DCMAKE_CXX_FLAGS=-O2",
    "-DCMAKE_C_FLAGS_DEBUG=-g1", "-DCMAKE_CXX_FLAGS_DEBUG=-g1",
]


def _run(cmd, cwd=None):
    print(f"[run] {' '.join(cmd)[:300]}", flush=True)
    subprocess.run(cmd, check=True, cwd=cwd)


def _jobs():
    env = os.environ.get("FFL_JSC_JOBS")
    if env and env.isdigit() and int(env) > 0:
        return int(env)
    return max(1, min(multiprocessing.cpu_count() - 2, 16))


def jsc_path(project_root):
    return os.path.join(project_root, "webkit-src", "WebKitBuild", "Debug", "bin", "jsc")


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

# JSTests/stress: ~6,300 standalone regression scripts, each one a bug the
# JIT once had. The other JSTests directories need a harness (test262,
# mozilla, ChakraCore) or are benchmarks.
CORPUS_DIRS = ["JSTests/stress"]
_MAX_SEED_BYTES = 128 * 1024


def _collect_seeds(project_root, src):
    seeds = os.path.join(project_root, "seeds")
    shutil.rmtree(seeds, ignore_errors=True)
    os.makedirs(seeds)
    copied = skipped = 0
    for rel in CORPUS_DIRS:
        root = os.path.join(src, rel)
        for dirpath, _dirs, files in os.walk(root):
            # stress/resources holds the helpers that tests load().
            if "/resources" in dirpath.replace(os.sep, "/"):
                continue
            for name in files:
                if not name.endswith((".js", ".mjs")):
                    continue
                path = os.path.join(dirpath, name)
                try:
                    if os.path.getsize(path) > _MAX_SEED_BYTES:
                        skipped += 1
                        continue
                    content = open(path, encoding="utf-8", errors="ignore").read()
                except OSError:
                    skipped += 1
                    continue
                if not content.strip():
                    skipped += 1
                    continue
                flat = os.path.relpath(path, src).replace(os.sep, "_")
                with open(os.path.join(seeds, flat), "w", encoding="utf-8") as f:
                    f.write(content)
                copied += 1
    print(f"Collected {copied} JavaScript seeds into {seeds} ({skipped} skipped)")
    return copied


def _build_corpus(project_root):
    db = os.path.join(project_root, "corpus.db")
    if os.path.exists(db):
        os.remove(db)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ffl_jsc_parser_setup", os.path.join(project_root, "parser.py"))
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    parser.collect_seeds(os.path.join(project_root, "seeds"))


# ---------------------------------------------------------------------------

def setup(project_root):
    project_root = os.path.abspath(project_root)
    src = os.path.join(project_root, "webkit-src")
    if not os.path.isfile(os.path.join(src, "CMakeLists.txt")):
        _run(["git", "clone", "--depth=1", "--filter=blob:none", "--sparse", "-b", BRANCH, REPO, src])
        _run(["git", "sparse-checkout", "set", "--no-cone"] + SPARSE, cwd=src)
    shell = jsc_path(project_root)
    if not os.path.isfile(shell):
        build = os.path.join(src, "WebKitBuild", "Debug")
        _run(["cmake", "-S", src, "-B", build] + CMAKE_ARGS)
        _run(["ninja", "-C", build, f"-j{_jobs()}", "jsc"])
    if not os.path.isfile(shell):
        raise RuntimeError(f"JSC build failed: {shell} not found")
    print(f"jsc: {shell}")
    _collect_seeds(project_root, src)
    _build_corpus(project_root)
    print("JSC setup complete.")


def setup_cov(project_root):
    setup(project_root)
