# tools/

Scripts used to evaluate and triage Fusion-Fuzz. The fuzzer doesn't need any of
them. Run them from the repository root. Each script's docstring and `--help`
give its full options.

## validity/: measuring how often fused programs are valid

| Script | What it does |
| --- | --- |
| `validrate.py` | Fuses a fixed sample of seed pairs with each strategy and runs them on the target. It reports the valid rate (fused programs the target accepts) and diversity proxies. Results go to `output/validrate/` (per-run `.jsonl`, `-summary.json`, and a `history.tsv` row). |
| `measure.sh` | The standard measurement: runs `validrate.py` for sample seeds 1 and 2 inside a project's `ffe-<project>` container, on the bug corpus. |
| `report.py` | Tables built from `output/validrate/`. `rates` compares baseline, previous and current rates from `history.tsv`. `diversity` compares baseline and latest diversity proxies. `clean-pairs` computes validity over pairs whose parents expect no diagnostic. |
| `flagnoise.py` | Measures how often the driver's random flag choice alone, with no fusion, makes a seed fail. This is the noise floor under the valid rate. |
| `seedstats.py` | Shows how each seed fared when run alone, as recorded by `--pre-analysis` / `--dry-run`, per seed type. This is an upper bound on the fused rate. |

```bash
python3 tools/validity/validrate.py --project php --seeds 200 --pairs 300
python3 tools/validity/report.py rates --markdown
python3 tools/validity/report.py clean-pairs --project gcc --tag r05f
```

## triage/: checking the oracle and reducing crashes

| Script | What it does |
| --- | --- |
| `oracle_selftest.py` | Checks each project's crash oracle against recorded outputs: it must fire on real crashes and stay quiet on the rest. `--sweep` instead replays every saved bundle's `test.out` under `output/bugs/`. |
| `prereduce.py` | Shrinks a crash bundle in any language. It deletes halves, then quarters, and so on, and uses the bundle's own `test.sh` to check the crash still happens. Run it before the adapter's line-by-line `reduce.py`. |
| `wat_reduce.py` | Reduces a WebAssembly-text bundle (wabt, WasmEdge, WAMR). It drops whole module fields, then runs of instructions, keeping the driver's crash signature, and writes `min.wat`. |

```bash
python3 tools/triage/oracle_selftest.py clang gcc
python3 tools/triage/prereduce.py output/bugs/<project>/<bundle> --write
```

## subreap.py

`python3 tools/subreap.py -- <command...>` runs a command under a child
subreaper. Orphaned compiler processes left by timed-out tests are then reaped
instead of piling up as zombies under a container's PID 1.
