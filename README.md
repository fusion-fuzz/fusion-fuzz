<div align="center">

# Fusion-Fuzz

**Finding bugs in compilers and interpreters by fusing programs.**

[![Tests](https://github.com/fusion-fuzz/fusion-fuzz/actions/workflows/tests.yml/badge.svg)](https://github.com/fusion-fuzz/fusion-fuzz/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Ubuntu%2022.04%20%7C%2024.04-E95420?logo=ubuntu&logoColor=white)
![Docker](https://img.shields.io/badge/runs%20in-Docker-2496ED?logo=docker&logoColor=white)
![Targets](https://img.shields.io/badge/targets-28-blueviolet)
[![Last commit](https://img.shields.io/github/last-commit/fusion-fuzz/fusion-fuzz)](https://github.com/fusion-fuzz/fusion-fuzz/commits/main)

</div>

Fusion-Fuzz is a scalable fuzzer for language processors: compilers, interpreters,
JIT engines and IR optimizers. Its core idea is **program fusion**. It joins two
independent seed programs into one, so that the fused program reaches
interactions that neither seed triggers alone. A shared core does seed
handling, fusion, the bug oracle and test-case reduction. Each target needs
only a thin adapter, and Fusion-Fuzz currently drives 28 targets, from
CPython and Clang to XLA, Triton and WebAssembly runtimes.

## Contents

- [Why program fusion](#why-program-fusion)
- [How it works](#how-it-works)
- [Supported targets](#supported-targets)
- [Getting started](#getting-started)
- [Results and crash bundles](#results-and-crash-bundles)
- [Repository layout](#repository-layout)
- [Adding a target](#adding-a-target)
- [Testing](#testing)
- [License](#license)

## Why program fusion

Language processors reject malformed input early. The bugs worth finding sit
in deep semantic states: an object freed while a second subsystem still holds
it, a type relation that two declarations have to set up together. Existing
input generators reach those states rarely, for different reasons:

| | Mutation fuzzing | Grammar fuzzing | **Fusion fuzzing** |
|---|---|---|---|
| Examples | libFuzzer, AFL++ | Csmith, Syzkaller | **Fusion-Fuzz** |
| Input model | none | a grammar or specification | existing seed programs |
| How tests are made | bit/byte edits of one seed | derived from the grammar | two seeds fused into one |
| Validity | blind edits break structure; many tests die in the parser | well-formed by construction | each parent is real code; only the joint is new |
| Where the search goes | stays near the seed | samples rarely reach specific structures or deep states | reaches states that need **both** seeds' semantics |

A seed corpus already encodes how each feature is set up and exercised:
test suites and past bug reproducers are full of programs that put an
engine into an unusual state. Fusion reuses that knowledge. It does not
invent new structure. It wires two of these programs together so that one
program's state flows into the other's operations.

## How it works

```
 seeds ───────► pre-analysis ──► fusion ──────► execution ──► oracle ──────► dedupe ────► reduction
 (test suites,  (run each seed   (dataflow,     (sanitized    (ASan, UBSan,  (crash       (minimal
  bug corpus)    alone, profile   state,         build of      assertions)    signature)   reproducer)
                 live state)      declaration)   the target)
```

1. **Seeds.** Each adapter imports the target's own test suite and
   regression tests. With `--bug-corpus`, bug reproducers from
   `corpus/corpus.db` are added as well. That corpus holds reproducers of
   past bugs in many targets, each translated into the other targets'
   languages, so a PHP use-after-free reproducer can seed a Python, Ruby or
   JavaScript campaign. It is fetched with Git LFS, and `corpus/main.py`
   rebuilds, extends and translates it (`python3 corpus/main.py --help`).
2. **Pre-analysis** (`--pre-analysis`). Every seed runs once on its own. This
   drops seeds that fail without fusion, and records per-seed metadata that
   the strategies use: defined names, live variables at each program point,
   and declarations.
3. **Fusion.** Pairs of seeds are fused by one of three strategies.
   *Dataflow fusion* feeds a value produced by one seed into a variable the
   other seed uses. *State fusion* splices one seed's statements into the
   other at a program point where many variables are live. *Declaration
   fusion* makes a type, class or function of one seed depend on a
   declaration of the other.
4. **Execution and oracle.** Children run on a target built from source with
   assertions and AddressSanitizer/UndefinedBehaviorSanitizer wherever the
   build allows it. A sanitizer report, an assertion failure or death by
   signal is a bug. An ordinary diagnostic, or an expected runtime error such
   as a wasm trap, is not.
5. **Deduplication and reduction.** Crashes are grouped by a signature built
   from the crash kind and the first stack frame in the target's own code,
   then reduced to a minimal reproducer.

Optional **coverage feedback** (`--cov-module`, `--cov-feedback`) keeps fused
programs that reach new basic blocks as new seeds. It works on the existing
binary, with no recompilation.

## Supported targets

All three fusion strategies are available for every target.

| Target | `--project` | Input |
|---|---|---|
| CPython | `cpython` | Python |
| PHP | `php` | PHP |
| Ruby | `ruby` | Ruby |
| R | `r` | R |
| Julia | `julia` | Julia |
| V8 | `v8` | JavaScript |
| SpiderMonkey | `spidermonkey` | JavaScript |
| TypeScript | `typescript` | TypeScript |
| Clang | `clang` | C, C++, Objective-C |
| GCC | `gcc` | C, C++ |
| Flang | `flang` | Fortran |
| LFortran | `lfortran` | Fortran |
| Swift | `swift` | Swift |
| rustc | `rust` | Rust |
| Go | `go` | Go |
| GHC | `haskell` | Haskell |
| Lean 4 | `lean` | Lean 4 |
| MLIR | `mlir` | MLIR dialects (`mlir-opt`) |
| XLA | `xla` | HLO text |
| TVM | `tvm` | TVMScript (TIR and Relax) |
| Triton | `triton` | Triton IR / TritonGPU IR (`triton-opt`) |
| CUDA | `cuda` | CUDA C++ (clang CUDA frontend and nvcc) |
| Mojo | `mojo` | Mojo |
| Naga | `naga` | WGSL |
| Tint | `tint` | WGSL |
| wabt | `wabt` | WebAssembly (text and binary tools, interpreter, `wasm2c`) |
| WasmEdge | `wasmedge` | WebAssembly (interpreter, JIT, AOT) |
| WAMR | `wamr` | WebAssembly (interpreters, Fast JIT, GC) |

## Getting started

### Requirements

- Linux (tested on Ubuntu 22.04 and 24.04)
- Python 3.10 or newer
- [Git LFS](https://git-lfs.com/), to fetch the bug corpus `corpus/corpus.db` (about 350 MB)
- Docker, for every target except the WebAssembly ones

### Install

```bash
git lfs install
git clone https://github.com/fusion-fuzz/fusion-fuzz.git
cd fusion-fuzz
pip install -r requirements.txt
```

### Run a campaign in Docker

Each target has a Dockerfile under `projects/<project>/` that builds the
target from source with its sanitizers. Fuzzing runs inside the container so
the host stays clean. With PHP as the example:

```bash
# 1. build the image
docker build -t fusion-fuzz-php projects/php

# 2. start a container with the repository mounted
docker run --name fuzz-php -dit \
    -v "$PWD":/home/fuzz/WorkSpace/fusion-fuzz fusion-fuzz-php:latest
docker exec -it fuzz-php bash

# 3. inside the container (user/password: fuzz/fuzz)
sudo chmod -R 777 /home/fuzz/WorkSpace/fusion-fuzz
cd /home/fuzz/WorkSpace/fusion-fuzz
python3 main.py --project php --setup --pre-analysis \
    --dataflow-fusion --state-fusion --declaration-fusion
```

Run long campaigns inside `tmux` or `screen`.

### Run a WebAssembly campaign natively

wabt, WasmEdge and WAMR have no Dockerfile. `--setup` clones and builds them
in place with clang, CMake and Ninja (ASan and UBSan on). WasmEdge's JIT and
AOT paths also need `llvm-14-dev`.

```bash
python3 main.py --project wamr --setup --pre-analysis \
    --dataflow-fusion --state-fusion --declaration-fusion --time 10800
```

### Common options

| Option | Meaning |
|---|---|
| `--project NAME` | target to fuzz (a folder under `projects/`) |
| `--setup` | build the target and parse its seeds (needed on the first run) |
| `--pre-analysis` | run every seed once first; drops seeds that fail alone and profiles the rest (required by declaration fusion) |
| `--dataflow-fusion`, `--state-fusion`, `--declaration-fusion` | the fusion strategies to use; any combination |
| `--bug-corpus` | add the bug reproducers from `corpus/corpus.db` to the seeds |
| `--time SECONDS` / `--iterations N` | stop after a wall-clock budget or a number of iterations |
| `--concurrency N` | parallel executions (default from the project's `config.yaml`) |
| `--cov-module EXE --cov-feedback` | coverage-guided seed feedback; repeat `--cov-module` for several binaries or shared libraries, use `--cov-mode ptrace` for static binaries (Go), log per-minute counters with `--cov-stats FILE.csv` |
| `--reduce BUG_DIR` | minimize a saved crash bundle to `min.<ext>` |

`python3 main.py --help` lists every option.

## Results and crash bundles

Each unique crash signature is saved once under `output/bugs/<project>/<signature>/`:

| File | Content |
|---|---|
| `test.<ext>` | the fused program that crashed |
| `parent_a.<ext>`, `parent_b.<ext>` | the two seeds it was fused from |
| `test.sh` | the exact command that reproduces the crash |
| `test.out` | the target's output, including the sanitizer report |
| `min.<ext>` | the reduced reproducer (a copy of `test.<ext>` until `--reduce` runs) |
| `README.md` | a human-readable report of the crash |

Set `FFL_BUGS_DIR` to write the bundles somewhere else.

## Repository layout

```
main.py              command-line entry point
core/                shared engine
  orchestrator.py      fuzzing loop: pair selection, fusion, execution, crash saving
  fusion/              program fusion
    base.py              the language-independent dataflow, state and declaration algorithms
    state_analysis.py    states of interest and safe splice points
    mutation.py          mutators applied to seeds before fusion
    registry.py          which strategies each target uses
    langs/               per-language hooks: names, scopes, statement boundaries
  dryrun.py            pre-analysis and per-seed metadata collection
  driver.py            base driver: running a target and the crash oracle
  parser.py            base seed parser and corpus database
  coverage.py          pair selection over the seed corpus
  bpcov/               breakpoint block coverage of target binaries
  syntax/              text models for HLO, Lean and WebAssembly text
  triage/              test-case reduction and upstream duplicate search
projects/<target>/   one adapter per target
  driver.py            how to run the target and judge a run
  parser.py            how to read its seeds
  setup.py             how to build it (from source, with sanitizers)
  config.yaml          execution limits, crash and syntax patterns
  Dockerfile           build environment, where applicable
corpus/              seed migration
  corpus.db            the bug corpus used by --bug-corpus (Git LFS)
  main.py              builds the corpus and translates seeds across languages with an LLM
tools/               measurement and triage scripts (valid rate, oracle self-test, reducers)
tests/               unit and regression tests
```

## Adding a target

A new target needs a folder `projects/<name>/` with a `driver.py`, a
`parser.py`, a `setup.py` and a `config.yaml`. The best starting point is the
existing adapter closest to the new one: same language family, or same kind
of tool (compiler vs. runtime). If the language is new to Fusion-Fuzz, add
`core/fusion/langs/<language>.py`. The fusion algorithms live in
`core/fusion/base.py`, so the module only implements the language hooks:
how to find names and scopes, where statements start and end, and how to
merge preambles. Then register its strategies in `STRATEGY_REGISTRY` in
`core/fusion/registry.py`. A test of the adapter's oracle (crash vs.
diagnostic vs. expected runtime error) in `tests/` keeps it honest. See `tests/core/test_wat_adapters.py` for
an example.

## Testing

```bash
pip install -r requirements-dev.txt
python3 -m pytest tests
```

CI runs the suite on Python 3.10, 3.11 and 3.12. Tests that need a built
target skip when it is absent.

## License

Fusion-Fuzz is licensed under the [Apache License 2.0](LICENSE).

The targets it fuzzes, which `--setup` clones and builds under `projects/`,
keep their own licenses.
