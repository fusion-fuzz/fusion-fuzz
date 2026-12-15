"""
projects/dotnet/setup.py — build a Checked CoreCLR and collect C# seeds.

Two targets share one build:

  * Roslyn, the C# compiler: the csc.dll of the SDK that dotnet/runtime
    downloads for its own build (runtime-src/.dotnet). It is a nightly
    SDK pinned by the repo's global.json, so its compiler is weeks, not
    releases, behind Roslyn's main branch.
  * RyuJIT and the runtime, built *Checked*: optimised, but with the JIT's
    asserts and the runtime's consistency checks compiled in (a Release
    JIT has neither, and a Debug one is too slow to fuzz). Libraries are
    built Release; only CoreCLR needs the checks.

The run layout is the test tree's Core_Root: corerun plus the framework
assemblies of this build, which is what the runtime's own JIT tests run
on.

Seeds are the JIT test suite, src/tests/JIT. Its tests are xunit-style
([Fact] methods, a return value of 100 meaning pass) rather than
programs with a Main. Children are compiled against the real xunit
assemblies (restored into the NuGet cache by the runtime build) and the
suite's CoreCLRTestLibrary, built here, and run by runner/Runner.cs,
which invokes every entry point by reflection.

Environment knobs:
  FFL_DOTNET_REPO / FFL_DOTNET_BRANCH   where to clone from
  FFL_DOTNET_JOBS                       native build parallelism
"""

import glob
import os
import re
import shutil
import subprocess

REPO = os.environ.get("FFL_DOTNET_REPO", "https://github.com/dotnet/runtime.git")
BRANCH = os.environ.get("FFL_DOTNET_BRANCH", "main")


def _run(cmd, cwd=None, env=None):
    print(f"[run] {cmd[:300]}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd, env=env)


def _jobs():
    env = os.environ.get("FFL_DOTNET_JOBS")
    if env:
        return int(env)
    return max(2, min((os.cpu_count() or 4) - 2, 16))


def core_root(project_root):
    return os.path.join(project_root, "runtime-src", "artifacts", "tests", "coreclr",
                        "linux.x64.Checked", "Tests", "Core_Root")


def find_csc(project_root):
    """csc.dll of the SDK the repo downloaded (newest if several)."""
    sdk = os.path.join(project_root, "runtime-src", ".dotnet", "sdk")
    if not os.path.isdir(sdk):
        return None
    for ver in sorted(os.listdir(sdk), reverse=True):
        path = os.path.join(sdk, ver, "Roslyn", "bincore", "csc.dll")
        if os.path.isfile(path):
            return path
    return None


def dotnet_host(project_root):
    return os.path.join(project_root, "runtime-src", ".dotnet", "dotnet")


def ref_dir(project_root):
    """The SDK's reference assemblies (Microsoft.NETCore.App.Ref), which
    children compile against."""
    hits = sorted(glob.glob(os.path.join(project_root, "runtime-src", ".dotnet", "packs",
                                         "Microsoft.NETCore.App.Ref", "*", "ref", "net*")))
    return hits[-1] if hits else None


def runner_dir(project_root):
    """Runner.dll and the assemblies a child references besides the
    framework: xunit, the runtime's xunit extensions, TestLibrary."""
    return os.path.join(project_root, "runner", "bin")


def _nuget(project_root):
    for d in (os.environ.get("NUGET_PACKAGES"), os.path.join(project_root, "nuget"),
              os.path.expanduser("~/.nuget/packages")):
        if d and os.path.isdir(d):
            return d
    return None


# Package, then file under the package version, in preference order: the
# runtime's own xunit.assert fork first (its tests are written against it).
_SUPPORT_DLLS = [
    [("xunit.abstractions", "lib/netstandard2.0/xunit.abstractions.dll")],
    [("xunit.extensibility.core", "lib/netstandard1.1/xunit.core.dll")],
    [("microsoft.dotnet.xunitassert", "lib/net10.0/xunit.assert.dll"),
     ("xunit.assert", "lib/net6.0/xunit.assert.dll")],
    [("microsoft.dotnet.xunitextensions", "lib/net10.0/Microsoft.DotNet.XUnitExtensions.dll")],
]
_TESTLIB_DIR = "src/tests/Common/CoreCLRTestLibrary"


def _csc(project_root, out, sources, target, refs):
    """Compile with the SDK's csc against the reference pack."""
    rsp = out + ".rsp"
    with open(rsp, "w") as f:
        for r in sorted(glob.glob(os.path.join(ref_dir(project_root), "*.dll"))) + refs:
            f.write(f'-r:"{r}"\n')
    _run(f"{dotnet_host(project_root)} {find_csc(project_root)} -nologo -noconfig -nostdlib+ "
         f"-t:{target} -unsafe+ -langversion:preview -optimize+ -warn:0 -nowarn:CS8632 "
         f"@{rsp} -out:{out} " + " ".join(sources))
    os.remove(rsp)


def _build_runner(project_root, src):
    out = runner_dir(project_root)
    os.makedirs(out, exist_ok=True)
    nuget = _nuget(project_root)
    if nuget is None:
        raise RuntimeError("no NuGet cache: the runtime build restores xunit into it")
    support = []
    for choices in _SUPPORT_DLLS:
        found = None
        for pkg, rel in choices:
            for ver in sorted(glob.glob(os.path.join(nuget, pkg, "*")), reverse=True):
                if os.path.isfile(os.path.join(ver, rel)):
                    found = os.path.join(ver, rel)
                    break
            if found:
                break
        if not found:
            raise RuntimeError(f"none of {choices} in {nuget}")
        dst = os.path.join(out, os.path.basename(found))
        shutil.copy2(found, dst)
        support.append(dst)
    lib = os.path.join(src, _TESTLIB_DIR)
    proj = open(os.path.join(lib, "CoreCLRTestLibrary.csproj")).read()
    files = [os.path.join(lib, f) for f in re.findall(r'<Compile Include="([^"*]+\.cs)"', proj)]
    testlib = os.path.join(out, "TestLibrary.dll")
    _csc(project_root, testlib, files, "library", support)
    here = os.path.dirname(os.path.abspath(__file__))
    _csc(project_root, os.path.join(out, "Runner.dll"),
         [os.path.join(here, "runner", "Runner.cs")], "exe", [])
    print(f"runner: {out}")


# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------

CORPUS_DIRS = ["src/tests/JIT"]
_MAX_SEED_BYTES = 96 * 1024
# A test entry: a [Fact] method or a classic Main.
_ENTRY_RE = re.compile(r"\[\s*(?:Xunit\.)?Fact\b|\bstatic\s+(?:int|void|async\s+Task(?:<int>)?)\s+Main\s*\(")


def _collect_seeds(project_root, src):
    seeds = os.path.join(project_root, "seeds")
    shutil.rmtree(seeds, ignore_errors=True)
    os.makedirs(seeds)
    copied = skipped = 0
    for rel in CORPUS_DIRS:
        for dirpath, _dirs, files in os.walk(os.path.join(src, rel)):
            for name in files:
                if not name.endswith(".cs"):
                    continue
                path = os.path.join(dirpath, name)
                try:
                    if os.path.getsize(path) > _MAX_SEED_BYTES:
                        skipped += 1
                        continue
                    content = open(path, encoding="utf-8-sig", errors="ignore").read()
                except OSError:
                    skipped += 1
                    continue
                if not _ENTRY_RE.search(content):
                    skipped += 1          # a helper of a multi-file test
                    continue
                flat = os.path.relpath(path, src).replace(os.sep, "_")
                with open(os.path.join(seeds, flat), "w", encoding="utf-8") as f:
                    f.write(content)
                copied += 1
    print(f"Collected {copied} C# seeds into {seeds} ({skipped} skipped)")
    return copied


def _build_corpus(project_root):
    db = os.path.join(project_root, "corpus.db")
    if os.path.exists(db):
        os.remove(db)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ffl_dotnet_parser_setup", os.path.join(project_root, "parser.py"))
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    parser.collect_seeds(os.path.join(project_root, "seeds"))


# ---------------------------------------------------------------------------

def setup(project_root):
    project_root = os.path.abspath(project_root)
    src = os.path.join(project_root, "runtime-src")
    if not os.path.isfile(os.path.join(src, "build.sh")):
        _run(f"git clone --depth=1 -b {BRANCH} {REPO} {src}")

    root = core_root(project_root)
    if not os.path.isfile(os.path.join(root, "corerun")):
        env = dict(os.environ, DOTNET_CLI_TELEMETRY_OPTOUT="1")
        _run(f"./build.sh clr+libs -rc checked -lc release -c release /m:{_jobs()}",
             cwd=src, env=env)
        _run("./src/tests/build.sh -checked -x64 generatelayoutonly "
             "/p:LibrariesConfiguration=Release", cwd=src, env=env)
    if not os.path.isfile(os.path.join(root, "corerun")):
        raise RuntimeError(f".NET build failed: {root}/corerun not found")
    csc = find_csc(project_root)
    if not csc:
        raise RuntimeError("no csc.dll under runtime-src/.dotnet/sdk")
    print(f"corerun: {root}/corerun\ncsc: {csc}")
    _build_runner(project_root, src)

    _collect_seeds(project_root, src)
    _build_corpus(project_root)
    print(".NET setup complete.")


def setup_cov(project_root):
    setup(project_root)
