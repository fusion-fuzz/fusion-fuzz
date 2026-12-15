#!/usr/bin/env python3
"""
tools/validity/report.py — tables over the measurements validrate.py
writes to output/validrate/. Run from the repository root.

    rates        per project and sample seed, the dataflow/state/
                 declaration/combined rates of the first `baseline` row,
                 the previous report's row (--since) and the latest row,
                 from history.tsv
    diversity    diversity proxies, baseline vs latest, per project and
                 strategy, from *-summary.json
    clean-pairs  validity over pairs where neither parent seed expects a
                 diagnostic (clang `expected-error`, gcc `dg-error`), next
                 to the all-pairs rate. Kept-on-purpose error seeds (config
                 `drop_seeds_failing_alone_except`) produce their own error
                 whatever the fusion does, so this is the rate the fusion
                 is actually responsible for.

    python3 tools/validity/report.py rates                    # latest vs baseline
    python3 tools/validity/report.py rates --since 20260907-120000
    python3 tools/validity/report.py diversity
    python3 tools/validity/report.py clean-pairs --project gcc --tag r05f
    python3 tools/validity/report.py clean-pairs --project clang --tag r05f --regex 'expected-error'
"""
import argparse
import collections
import csv
import glob
import json
import os
import re
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Tags of throwaway runs that no table should show.
SCRATCH_TAGS = ("smoke", "diag", "now1")
STRATEGIES = ("dataflow", "state", "declaration", "combined")


def pick_baseline(rs):
    """`baseline2` = HEAD re-measured after a metric correction (MLIR:
    host-only fallback children no longer count); it supersedes
    `baseline`."""
    return (next((r for r in rs if r["tag"] == "baseline2"), None)
            or next((r for r in rs if r["tag"] == "baseline"), None))


def progress_runs(rs):
    """Baseline rows are HEAD measurements, whenever they were taken: the
    progress runs are the rest (or every run, if there is no other)."""
    return [r for r in rs if not r["tag"].startswith("baseline")] or rs


# ---------------------------------------------------------------- rates

def cmd_rates(args):
    rows = list(csv.DictReader(open(args.history), delimiter="\t"))
    by = collections.defaultdict(list)
    for r in rows:
        if r["tag"] in SCRATCH_TAGS:
            continue
        # `pc*` rows are the stratified measurement (`--parents-compile`,
        # only seeds that succeed on their own). They answer a different
        # question over a different corpus, so putting one in the "now"
        # column beside a mixed-corpus "previous" would read as a jump
        # that never happened. They get their own table.
        if args.only_stratified:
            if not r["tag"].startswith("pc"):
                continue
        elif r["tag"].startswith("pc") and not args.include_stratified:
            continue
        by[(r["project"], r["sample_seed"])].append(r)

    KEYS = tuple(f"{s}_rate" for s in STRATEGIES)

    def fmt(r):
        if r is None:
            return "-"
        return "/".join((r.get(k) or "-") for k in KEYS)

    def latest_per_strategy(rs):
        """A later run may have measured only some strategies; for each
        strategy take the most recent run that has it."""
        out = {}
        for k in KEYS:
            out[k] = next((r[k] for r in reversed(rs) if r.get(k)), "-")
        return out

    out = []
    header = ("project", "sample", "baseline", "previous", "now", "tag", "seeds")
    out.append(header)
    for (proj, seed), rs in sorted(by.items()):
        base = pick_baseline(rs)
        progress = progress_runs(rs)
        latest = progress[-1]
        prev = None
        if args.since:
            older = [r for r in progress if r["time"] <= args.since]
            prev = latest_per_strategy(older) if older else None
        out.append((proj, f"s{seed}", fmt(base), fmt(prev), fmt(latest_per_strategy(progress)), latest["tag"], latest["seeds"]))

    widths = [max(len(str(row[i])) for row in out) for i in range(len(header))]
    if args.markdown:
        print("| " + " | ".join(header) + " |")
        print("|" + "|".join("-" * (w + 2) for w in widths) + "|")
        for row in out[1:]:
            print("| " + " | ".join(str(c) for c in row) + " |")
    else:
        for row in out:
            print("  ".join(str(c).ljust(w) for c, w in zip(row, widths)))
    return 0


# ------------------------------------------------------------ diversity

def cmd_diversity(args):
    runs = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(args.dir, "*-summary.json"))):
        m = re.search(r'-(\d{8}-\d{6})-summary\.json$', f)
        d = json.load(open(f))
        d["_stamp"] = m.group(1) if m else ""
        if d["tag"] in SCRATCH_TAGS:
            continue
        runs[(d["project"], d["sample_seed"])].append(d)
    print(f"{'project':9s} {'s':2s} {'strategy':12s} {'valid%':>13s} {'distinct valid outputs':>24s} {'behaviour differs from both parents %':>38s}")
    for (proj, seed), rs in sorted(runs.items()):
        rs = sorted(rs, key=lambda r: r.get("_stamp", ""))
        base = pick_baseline(rs)
        latest = progress_runs(rs)[-1]
        for strat in STRATEGIES:
            b = (base or {}).get("strategies", {}).get(strat, {})
            l = latest["strategies"].get(strat, {})
            if not l and not b:
                continue
            # a later run may have measured only some strategies; fall back to the last run that has it
            if not l:
                for r in reversed(rs):
                    if strat in r["strategies"]:
                        l = r["strategies"][strat]
                        break
            bd, ld = b.get("diversity", {}), l.get("diversity", {})
            print(f"{proj:9s} s{seed:<1} {strat:12s} {str(b.get('rate','-')):>5s} -> {str(l.get('rate','-')):>5s} "
                  f"{str(bd.get('valid_fingerprints','-')):>10s} -> {str(ld.get('valid_fingerprints','-')):>10s} "
                  f"{str(bd.get('novel','-')):>17s} -> {str(ld.get('novel','-')):>17s}")
    return 0


# ---------------------------------------------------------- clean-pairs

DEFAULT_RX = {
    "clang": r"expected-error",
    "gcc": r"dg-error|dg-excess-errors",
    "go": r"// ?ERROR",
    "rust": r"//~\^* *ERROR|compile-fail",
}


def cmd_clean_pairs(args):
    rx = re.compile(args.regex or DEFAULT_RX.get(args.project, r"expected-error|dg-error"))
    con = sqlite3.connect(os.path.join(ROOT, "projects", args.project, "corpus.db"))
    expects = {}
    for (meta, content) in con.execute("select metadata, content from seeds"):
        expects[json.loads(meta).get("filename")] = bool(rx.search(content))
    vdir = os.path.join(ROOT, "output", "validrate")
    print(f"{'sample':6s} {'strategy':12s} {'all':>8s} {'clean pairs':>12s} {'clean valid':>12s}")
    for s in (1, 2):
        fs = sorted(x for x in os.listdir(vdir)
                    if x.startswith(f"{args.project}-{args.tag}-s{s}-") and x.endswith(".jsonl"))
        if not fs:
            continue
        tot, inv, clean, cleanv = (collections.Counter() for _ in range(4))
        for fn in fs:
            for line in open(os.path.join(vdir, fn)):
                r = json.loads(line)
                st = r["strategy"]
                if r["outcome"] in ("noviable", "unfused"):
                    continue
                tot[st] += 1
                e = expects.get(r["parent_a"], False) or expects.get(r["parent_b"], False)
                if r["outcome"] == "invalid":
                    inv[st] += 1
                if not e:
                    clean[st] += 1
                    cleanv[st] += r["outcome"] != "invalid"
        for st in STRATEGIES:
            if not tot[st]:
                continue
            print(f"s{s:<5d} {st:12s} {100 * (tot[st] - inv[st]) / tot[st]:7.1f}% "
                  f"{clean[st]:5d}/{tot[st]:<6d} {100 * cleanv[st] / max(1, clean[st]):11.1f}%")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("rates", help="per-project rate table from history.tsv")
    p.add_argument("--history", default="output/validrate/history.tsv")
    p.add_argument("--since", default=None, help="timestamp (YYYYmmdd-HHMMSS) of the previous report")
    p.add_argument("--markdown", action="store_true")
    p.add_argument("--include-stratified", action="store_true",
                   help="also show `pc*` rows (--parents-compile measurements)")
    p.add_argument("--only-stratified", action="store_true",
                   help="show only the `pc*` rows")
    p.set_defaults(func=cmd_rates)

    p = sub.add_parser("diversity", help="diversity proxies from *-summary.json")
    p.add_argument("--dir", default="output/validrate",
                   help="directory holding the *-summary.json files")
    p.set_defaults(func=cmd_diversity)

    p = sub.add_parser("clean-pairs", help="validity over pairs of non-error-expecting seeds")
    p.add_argument("--project", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--regex", help="parent content pattern marking an error-expecting seed")
    p.set_defaults(func=cmd_clean_pairs)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
