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
migration, fusion, the bug oracle and test-case reduction. Each target needs
only a thin adapter, and Fusion-Fuzz currently drives 28 targets, from
CPython and Clang to XLA, Triton and WebAssembly runtimes.

## Contents

- [Why program fusion](#why-program-fusion)
- [How it works](#how-it-works)
- [Fusion strategies](#fusion-strategies)
- [Supported targets](#supported-targets)
- [Getting started](#getting-started)
- [Results and crash bundles](#results-and-crash-bundles)
- [Repository layout](#repository-layout)
- [Adding a target](#adding-a-target)
- [Testing](#testing)
- [Citation](#citation)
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
 seed corpora ──► seed migration ──► pre-analysis ──► fusion ──► execution ──► oracle ──► dedupe ──► reduction
 (test suites,    (LLM translation   (run each seed   (dataflow,  (sanitized   (ASan,      (crash     (minimal
  bug reports)     across targets)    alone, profile   state,      build of     UBSan,      signature) reproducer)
                                      live state)      declaration) the target) assertions)
```

1. **Seed collection.** Each adapter imports the target's own test suite and
   regression tests.
2. **Seed migration.** Bug reproducers are translated from one language into
   every other with an LLM (`corpus/`), so a PHP use-after-free reproducer
   can seed the Python, Ruby or JavaScript campaigns. The translated corpus
   ships in `corpus/corpus.db` and is fetched with Git LFS.
3. **Pre-analysis** (`--pre-analysis`). Every seed runs once on its own. This
   drops seeds that fail without fusion, and records per-seed metadata that
   the strategies use: defined names, live variables at each program point,
   and declarations.
4. **Fusion.** Pairs of seeds are fused by one of three strategies (below).
5. **Execution and oracle.** Children run on a target built from source with
   assertions and AddressSanitizer/UndefinedBehaviorSanitizer wherever the
   build allows it. A sanitizer report, an assertion failure or death by
   signal is a bug. An ordinary diagnostic, or an expected runtime error such
   as a wasm trap, is not.
6. **Deduplication and reduction.** Crashes are grouped by a signature built
   from the crash kind and the first stack frame in the target's own code,
   then reduced to a minimal reproducer.

Optional **coverage feedback** (`--cov-module`, `--cov-feedback`) keeps fused
programs that reach new basic blocks as new seeds. It works on the existing
binary, with no recompilation.

## Fusion strategies

### Dataflow fusion

Connects the dataflow of the two seeds: a value produced in seed A is passed
into a variable that seed B consumes.

```php
/* seed A */
$dom = new DOMDocument;
$dom->loadXML(..);
$ref = $dom->documentElement->firstChild;
$nodes = $ref->childNodes;

$fusion = $nodes; // dataflow bridge

/* seed B */
$values = array(..);
foreach ($fusion as $str) // was: foreach ($values as $str)
    { $enc = base64_encode($str); }

// AddressSanitizer: heap-use-after-free
```

### State fusion

Splices one seed's statements into the other at an *interesting program
point*: a point where many variables are live, so the spliced code can
observe and change a rich state.

```php
<?php
function dump($dom, $name) {
  $list = $dom->getElementsByTagName($name)[0]->getInScopeNamespaces();
  foreach ($list as $entry) {
    /* state fusion: more live variables here */
    $dom = Dom\XMLDocument::createFromString(<<<XML
    <root xmlns="urn:a">
      <child xmlns=""><c:child xmlns:c="urn:c"/></child>
      <b:sibling xmlns:b="urn:b" xmlns:d="urn:d" d:foo="bar"></b:sibling>
    </root>
    XML);
    dump($dom, 'c:child');
    dump($dom, 'child');
  }
}
$dom = Dom\XMLDocument::createFromString(<<<XML
<root xmlns="urn:a">
  <child xmlns=""><c:child xmlns:c="urn:c"/></child>
  <b:sibling xmlns:b="urn:b" xmlns:d="urn:d" d:foo="bar"><d:child xmlns:d="urn:d2"/></b:sibling>
</root>
XML);
dump($dom, 'c:child');
dump($dom, 'child');

// AddressSanitizer: double-free
```

### Declaration fusion

Creates a *declaration dependency* between the seeds instead of joining
variables or statements: a type, class or function of one seed is made to
depend on a declaration of the other.

```swift
// seed A
class C: P {}
// seed B
class Generic<T> : Concrete {
  typealias GenericAlias = (T, T)
}
protocol BaseProto: C {} // declaration dependency from A to B
protocol ProtoRefinesClass where Self : Generic<Int>, Self : BaseProto {
  func requirementUsesClassTypes(_: ConcreteAlias, _: GenericAlias)
}
```

Each strategy is implemented once per language family in `core/fusion.py`,
against that language's own notion of a variable, a program point and a
declaration.

## Supported targets

**Supported** means the adapter has been run at length, its valid-fusion
rate measured, and real bugs reported from it. **Experimental** means all
three fusion strategies are wired and the adapter runs end to end, but it has
had far less fuzzing time, so its valid-fusion rate and its oracle's
false-positive behaviour are not yet well characterised.

All three strategies (dataflow, state, declaration) are available for every
target listed.

### Machine learning and accelerator language processors

Compilers whose input is a tensor program or a GPU kernel. They run without a
GPU: the adapters compile to PTX, cubin, object code or IR. XLA and TVM also
execute on the CPU backend for differential checks.

| Target | `--project` | Input | Status |
|---|---|---|---|
| XLA | `xla` | HLO text (CPU backend, compile-only GPU backend) | Supported |
| MLIR | `mlir` | MLIR dialects (`mlir-opt`) | Supported |
| TVM | `tvm` | TVMScript modules (TIR and Relax) | Experimental |
| Triton | `triton` | Triton IR / TritonGPU IR (`triton-opt`) | Experimental |
| CUDA | `cuda` | CUDA C++ (clang CUDA frontend and nvcc) | Experimental |
| Mojo | `mojo` | Mojo (compiler built from source) | Experimental |
| Naga | `naga` | WGSL | Experimental |
| Tint | `tint` | WGSL | Experimental |

### General-purpose language processors

Compilers and interpreters of general-purpose languages, from the C family
and Fortran to scripting runtimes and JavaScript engines.

| Target | `--project` | Input | Status |
|---|---|---|---|
| PHP | `php` | PHP | Supported |
| CPython | `cpython` | Python | Supported |
| Swift | `swift` | Swift | Supported |
| Clang | `clang` | C, C++, Objective-C | Supported |
| Flang | `flang` | Fortran | Supported |
| LFortran | `lfortran` | Fortran | Supported |
| GHC | `haskell` | Haskell | Supported |
| rustc | `rust` | Rust | Experimental |
| GCC | `gcc` | C, C++ | Experimental |
| Go | `go` | Go | Experimental |
| V8 | `v8` | JavaScript | Experimental |
| SpiderMonkey | `spidermonkey` | JavaScript | Experimental |
| TypeScript | `typescript` | TypeScript | Experimental |
| Ruby | `ruby` | Ruby | Experimental |
| R | `r` | R | Experimental |
| Julia | `julia` | Julia | Experimental |
| Lean 4 | `lean` | Lean 4 | Experimental |

### WebAssembly toolchains and runtimes

Three targets share one WebAssembly text model (`core/wat_text.py`). Seeds
come from the spec test suite and the engines' own regression tests. Every
seed is first brought into a canonical form with symbolic names and a
synthesized `_start` entry point, so that two modules can be merged into one
valid module.

| Target | `--project` | What is exercised | Status |
|---|---|---|---|
| wabt | `wabt` | `wat2wasm`, interpreter, `wasm2c`, `wasm2wat`, `wasm-objdump`, validator | Experimental |
| WasmEdge | `wasmedge` | interpreter, LLVM JIT, AOT compiler, WAT loader | Experimental |
| WAMR | `wamr` | classic and fast interpreters, Fast JIT, GC build | Experimental |

## Getting started

### Requirements

- Linux (tested on Ubuntu 22.04 and 24.04)
- Python 3.10 or newer
- [Git LFS](https://git-lfs.com/), to fetch the migrated seed corpus (hundreds of MB)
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
| `--bug-corpus` | add the migrated bug reproducers from `corpus/corpus.db` to the seeds |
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
  fusion.py            the three fusion strategies, per language family
  dryrun.py            pre-analysis and per-seed metadata collection
  driver.py            base driver: running a target and the crash oracle
  coverage.py, bpcov/  breakpoint block coverage and coverage feedback
  reducer.py           test-case reduction
  *_text.py            text models for HLO, Lean and WebAssembly text
projects/<target>/   one adapter per target
  driver.py            how to run the target and judge a run
  parser.py            how to read its seeds
  setup.py             how to build it (from source, with sanitizers)
  config.yaml          execution limits, crash and syntax patterns
  Dockerfile           build environment, where applicable
corpus/              seed migration: corpus.db and the translation tooling
tools/               measurement and triage scripts (valid rate, oracle self-test, reducers)
tests/               unit and regression tests
```

## Adding a target

A new target needs a folder `projects/<name>/` with a `driver.py`, a
`parser.py`, a `setup.py` and a `config.yaml`. The best starting point is the
existing adapter closest to the new one: same language family, or same kind
of tool (compiler vs. runtime). If the language is new to Fusion-Fuzz,
register its fusion strategies in `STRATEGY_REGISTRY` in `core/fusion.py`. A
test of the adapter's oracle (crash vs. diagnostic vs. expected runtime
error) in `tests/` keeps it honest. See `tests/core/test_wat_adapters.py` for
an example.

## Testing

```bash
pip install -r requirements-dev.txt
python3 -m pytest tests
```

CI runs the suite on Python 3.10, 3.11 and 3.12. Tests that need a built
target skip when it is absent.

## Citation

If you use Fusion-Fuzz in academic work, please cite this repository:

```bibtex
@software{fusionfuzz,
  title  = {Fusion-Fuzz: Finding Bugs in Compilers and Interpreters by Fusing Programs},
  author = {{The Fusion-Fuzz Authors}},
  url    = {https://github.com/fusion-fuzz/fusion-fuzz},
  year   = {2026}
}
```

## License

Fusion-Fuzz is licensed under the [Apache License 2.0](LICENSE).

The targets it fuzzes, which `--setup` clones and builds under `projects/`,
keep their own licenses.
