# corpus/

| Path | What it is |
|---|---|
| `corpus.db` | The cross-language bug corpus: past bug reproducers and test programs from many targets, each translated into the other targets' languages (Git LFS). |
| `main.py` | The one tool that builds, extends, prunes and translates `corpus.db` (`python3 corpus/main.py --help`). |

A translation is at most **8192 bytes** (`FFL_MAX_TRANSLATION_BYTES`). Sources
are at most 2–4 KB, and translations above 8 KB were 16 times their source
at the median. Three quarters of them were degenerate: one line repeated
hundreds of times, or a few lines of 100 KB or more. 666 of the 711 were
MLIR. `translate-llm` and `--claude-batch` discard a larger output, and
`python3 corpus/main.py trim-translations [--dry-run]` removes stored ones.
On 2026-12-16 it removed 711, which was 27 MB. The rows themselves are kept.

Some rows of `corpus.db` are also **curated seeds** for the clang and GCC
adapters, picked by measured coverage (below).

## Curated C/C++ seeds for clang and GCC

Each adapter starts from its own compiler's test suite: `clang/test` for
clang, `gcc/testsuite` for GCC. The two compilers read the same languages,
so either suite is a seed source for the other, and so are the test suites
of other C and C++ implementations. A program from one of these becomes a
curated seed of a project only if it meets all four of these criteria:

1. **It is concise.** At most 4096 bytes.
2. **It compiles cleanly** on that project's compiler (no `error:`), and the
   project's `seed_exclude_patterns` do not drop it. A seed that pre-analysis
   or the loader would reject cannot take part in fusion.
3. **It reaches new compiler code.** It adds at least **10 basic blocks** of
   the compiler binary that no seed of the project's own corpus reaches, and
   that no seed picked before it already added.
4. **It compiles fast enough to fuzz.** On the fuzzing build itself, under 14
   parallel compiles, `-O2 -S` finishes in at most half the project's fuzz
   timeout: 5 s for clang and 10 s for GCC. A fused child is larger than
   either parent. A seed near the limit would time out on most fusions and
   find nothing. ASan with `--enable-checking=yes,extra,rtl` makes GCC slow
   on libstdc++-heavy code, and this criterion rejected 1,061 of GCC's 2,045
   eligible candidates. Rejected candidates are excluded before the greedy
   pass, so a faster one can add the same blocks instead.

Coverage is first-hit basic-block coverage of the unmodified compiler binary
(`core/bpcov`), measured with `tools/seedcov.py`. Each compiler is measured on
one configuration, the deepest one the fuzz drivers use (`-O2 -S`, newest
`-std`). The baseline is every seed in `projects/<project>/corpus.db` except
injected bug-corpus translations and the curated seeds themselves.
Candidates are scored against that baseline one at a time. A greedy pass
then picks them in order of how many blocks they add on top of the picks
before them, so criterion 3 counts only blocks the earlier picks did not
already add. Run-to-run noise was measured as well: re-scoring 300 of
clang's own baseline seeds turned up one "new" block in total, so the
10-block threshold is well above it.

### How they are stored

There is no separate seed directory. A curated seed is a `corpus` row whose
`metadata.seed_for` names the project, with the blocks the greedy pass
credited it with:

```json
"seed_for": {"clang": {"new_blocks": 133}}
```

- **A pick the corpus already holds is marked where it is**, and no copy is
  added. "Already holds" means the same program once comments and whitespace
  are dropped. For clang, 818 of the 1,150 picks are GCC testsuite rows that
  were already in the corpus.
- **Any other pick is added as a new row.** Its `project` is the suite it
  came from (`gcc`, `clang`, `libstdcxx`, `libcxx`, `llvm-test-suite`,
  `tinycc`, ...). `metadata.origin` records `suite`, the original `path`, the
  `license` and the upstream `url`. These 550 rows have no translations.
- **A row can be a seed for both projects.** 22 rows are.
- **Each selection is recorded in the `curated_selection` table**, one row
  per project. It holds the criteria, the baseline size, the total gain, the
  number of seeds and the date.

On every start, `main.py` copies the rows marked for the project it fuzzes
into `projects/<project>/corpus.db`. It passes them through the project's
parser, so they get the same metadata as the project's own seeds, and names
them `curated/<row project>/<row name>`. This does not need `--bug-corpus`,
and it does not inject translations. It skips seeds that are already there
or that a prune pass rejected. It does nothing before `--setup` has built
the project corpus. A setup that rebuilds `corpus.db` therefore gets the
seeds back on the next start.

`corpus/main.py prune` never deletes a row marked `seed_for`, just as it
never deletes a translated row. `corpus/main.py rebuild --overwrite` discards
the marks along with the translations. Re-run `select` after it.

### Redoing the selection

Redo the selection after the compiler or the corpus changes:

```bash
python3 tools/seedcov.py baseline --project clang           # its own corpus
python3 tools/seedcov.py score --project clang --from-db projects/gcc/corpus.db \
        --save .seedcov/clang-from-gcc.pkl                  # and/or candidate files
python3 tools/seedcov.py select --project clang .seedcov/clang-from-gcc.pkl \
        --db corpus/corpus.db --manifest cand/manifest.json \
        --max-bytes 4096 --min-gain 10 --skip too-slow.txt --picks-out picks.tsv
```

Without `--db`, `select` only reports what it would pick. With it, the new
selection replaces the project's previous marks. `--manifest` maps candidate
files to their origin (suite, path, licence, URL). `--skip` takes candidate
paths that failed criterion 4. To apply it, time the picks (`picks.tsv` maps
each one back to its candidate path), add the slow ones to the file, and run
`select` again until no pick is slow.

GCC is measured on a build of the same source without sanitizers
(`FFL_SEEDCOV_GCC` names its install prefix). With probes armed, the fuzzing
build's ASan cc1 crashes part-way through a compile, and the numbers it gives
are wrong without any error. The `tools/seedcov.py` docstring has the details.

## Results (2026-12-16)

Measured against clang 24.0.0git (`b9b5fb9fec7a`) and GCC 17.0.0 (20260913).

| | clang | GCC |
|---|---|---|
| Own corpus (baseline) | 23,206 seeds, 791,500 blocks | 82,170 seeds, 1,184,071 blocks |
| Candidates scored | 82,170 GCC testsuite + 9,880 external | 23,206 clang `test/` + 9,880 external |
| Of the other compiler's suite, compile cleanly here | 53% | 43% |
| Seeds picked | **1,150** (818 already in `corpus.db`, 332 added) | **272** (54 already in `corpus.db`, 218 added) |
| New blocks | **+87,941 (+11.1%)** | **+15,657 (+1.3%)** |
| Verified by compiling the picks on top of the baseline | 879,390 (predicted 879,441) | 1,199,713 (predicted 1,199,728) |
| Crash or ICE at `-O0 -c` / `-O3 -g -S` | none | none |

Where the blocks came from:

| clang | seeds | blocks | | GCC | seeds | blocks |
|---|---:|---:|---|---|---:|---:|
| GCC testsuite | 970 | 65,479 | | libstdc++ testsuite | 196 | 13,238 |
| libstdc++ testsuite | 138 | 20,086 | | clang `test/` | 60 | 1,972 |
| llvm-test-suite | 23 | 1,612 | | libc++ `test/std` | 6 | 224 |
| c-testsuite | 3 | 297 | | llvm-test-suite | 5 | 104 |
| libc++ `test/std` | 7 | 239 | | arocc | 3 | 81 |
| slimcc | 4 | 116 | | c-testsuite | 1 | 28 |
| TinyCC | 5 | 112 | | cproc | 1 | 10 |

Sharing the two test suites does most of the work for clang: GCC's testsuite
reaches a lot of clang code that `clang/test` does not. Most of GCC's
`gcc.target/*` tests are for non-x86 targets, and only 53% of the whole suite
compiles cleanly under clang. It works much less in the other direction,
because GCC's testsuite is three and a half times the size of `clang/test`.
Neither adapter collects its own standard library's tests, which is why
libstdc++ tests rank high for both compilers. External C test suites add
little to either compiler: both of their own suites already cover
small-C-compiler territory.

## Licences

A curated seed keeps the licence of the project it came from: for an added
row, `metadata.origin.license` names it. None of these programs has been
relicensed by being copied here. Most of them carry permissive licences, but
two sources are copyleft:

| Source (`origin.suite`) | Licence | Notes |
|---|---|---|
| GCC testsuite (`gcc-testsuite`) | GPL-3.0-or-later | The same files `projects/gcc/setup.py` copies out of GCC's tree, and the same licence as the GCC rows already in `corpus.db`. |
| libstdc++ testsuite (`libstdcxx`) | GPL-3.0-or-later WITH GCC-exception-3.1 | One change to each file: `#include <testsuite_hooks.h>` becomes a one-line `VERIFY` macro, because the seed has to stand alone. |
| TinyCC `tests/tests2` (`tinycc`) | LGPL-2.1-or-later | Unmodified. |
| clang `test/` (`clang-testsuite`), libc++ `test/std` (`libcxx`), llvm-test-suite `SingleSource` (`llvm-test-suite`) | Apache-2.0 WITH LLVM-exception | Unmodified. llvm-test-suite contains some third-party programs under their own licences. `origin.path` gives each file's original path, which identifies them. |
| c-testsuite, chibicc, cproc, slimcc, arocc | MIT / ISC / per-test (see each project) | chibicc and slimcc tests have their local `test.h` inlined. |

Fusion-Fuzz's own code is Apache-2.0, and that licence covers none of the
programs above. They are test inputs: Fusion-Fuzz reads them as data, and no
part of the fuzzer is built from them or links them. Anyone who redistributes
`corpus.db` should do so under each program's own licence. It already held
GCC testsuite programs before these were added.

To get a corpus free of copyleft for these sources, delete the rows whose
`metadata.origin.license` starts with `GPL` or `LGPL`:

```sql
DELETE FROM corpus WHERE json_extract(metadata, '$.origin.license') LIKE '%GPL%';
```

The other curated seeds do not depend on those rows. The coverage those rows
added is lost with them. The GCC testsuite rows that were already in the
corpus have no `origin` and are not affected.
