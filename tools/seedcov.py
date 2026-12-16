#!/usr/bin/env python3
"""
Does a candidate seed reach compiler code the existing corpus does not?

The question behind adding a seed by hand. A program is worth a place in a
C-family corpus of 30-80k test files only if it drives clang or GCC through
basic blocks that none of those files reach; anything else is one more
spelling of behaviour the fuzzer already has.

Measured with core/bpcov (first-hit breakpoint block coverage of the
unmodified compiler binary), in two steps:

  baseline   compile every seed of a project's corpus.db once, and keep
             the set of blocks they reach. Hours for GCC (an ASan cc1 is
             slow); minutes for clang. Saved, and resumable.
  score      compile each candidate against that baseline. Probes are armed
             only on blocks the baseline never reached, so whatever a
             candidate records is new by construction. Each candidate is
             scored independently, then a greedy pass picks the smallest
             set that keeps all of the new blocks, crediting each pick with
             only what the earlier picks did not already add.

One fixed configuration per language, the deepest the fuzz drivers use
(-O2 -S: front end, middle end and back end), with the newest standard so
no candidate is rejected for its vintage. A candidate that does not compile
cleanly still scores, but is reported as such: it can only enter a corpus
whose pre-analysis keeps failing seeds.

GCC is measured on a build without sanitizers. With probes armed, the
fuzzing build's ASan cc1 dies of SIGSEGV inside libgcc_s's unwinder
part-way through a compile, before any output. Preload and ptrace mode
both do this, with or without pre-armed images. Every GCC number from that
build is a truncated run that looks like a valid one. FFL_SEEDCOV_GCC
names the install prefix of a plain build of the same source
(--enable-checking as the fuzzing build, no ASan); its own libstdc++ comes
with it. The fuzzing container has the libraries such a build links
against, so build it and run seedcov there.

    python3 tools/seedcov.py baseline --project clang
    python3 tools/seedcov.py score --project clang cand/*.c cand/*.cpp
    python3 tools/seedcov.py select --project clang scores.pkl --db corpus/corpus.db

select --db marks each pick in corpus/corpus.db (metadata.seed_for.<project>,
adding a row for a pick the corpus does not hold) and records the run in the
curated_selection table; main.py copies the marked rows into
projects/<project>/corpus.db as curated/... seeds. corpus/README.md has the
criteria and the results.
"""

import argparse
import concurrent.futures as cf
import json
import os
import pickle
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.bpcov.manager import CoverageManager  # noqa: E402

CLANG = os.path.join(ROOT, "projects/clang/llvm-clang-install/bin/clang")
GCC = os.environ.get("FFL_SEEDCOV_GCC", "")      # install prefix; see above
GCC_TRIPLE = "x86_64-pc-linux-gnu"


def _gcc():
    if not GCC or not os.path.exists(os.path.join(GCC, "bin", "gcc")):
        raise SystemExit("set FFL_SEEDCOV_GCC to the install prefix of a GCC "
                         "built without sanitizers (see the module docstring)")
    return GCC


CXX_EXT = (".cc", ".cpp", ".cxx", ".C", ".c++")
SAN_ENV = ("ASAN_OPTIONS=detect_leaks=0:abort_on_error=1 "
           "UBSAN_OPTIONS=halt_on_error=0:print_stacktrace=0 ")


def modules(project):
    if project == "clang":
        return [os.path.realpath(CLANG)]
    import glob
    libexec = glob.glob(os.path.join(_gcc(), "libexec", "gcc", GCC_TRIPLE, "*"))
    if len(libexec) != 1:
        raise SystemExit(f"expected one GCC version under {_gcc()}/libexec, found {libexec}")
    return [os.path.join(libexec[0], "cc1"), os.path.join(libexec[0], "cc1plus")]


def command(project, path):
    ext = os.path.splitext(path)[1]
    q = shlex.quote(path)
    common = "-O2 -S -o /dev/null -w"
    if project == "clang":
        if ext in (".m", ".mm"):
            lang = "objective-c++" if ext == ".mm" else "objective-c"
            return (f"{CLANG} -x {lang} -fobjc-runtime=gnustep-2.0 -fobjc-arc "
                    f"-fblocks {common} {q}")
        if ext in CXX_EXT:
            return f"{CLANG}++ -std=gnu++2c -fblocks {common} {q}"
        return f"{CLANG} -std=gnu2y -fblocks {common} {q}"
    bindir = os.path.join(_gcc(), "bin")
    if ext in CXX_EXT:
        return f"{bindir}/g++ -std=gnu++26 {common} {q}"
    return f"{bindir}/gcc -std=gnu2y {common} {q}"


class Runner:
    def __init__(self, project, work, jobs, timeout):
        self.project, self.jobs, self.timeout = project, jobs, timeout
        self.work = os.path.abspath(work)
        os.makedirs(self.work, exist_ok=True)
        os.environ.setdefault("FFL_BPCOV_CACHE", os.path.join(self.work, "cache"))
        # Probe tables per process. Two runs sharing one table directory
        # rewrite each other's tables and pre-armed images under compiles
        # that have them mapped, and the scores come out wrong without any
        # error: a libc++ test measured +419,515 new blocks that way, and
        # +5,121 on its own. The block-leader cache stays shared; it is
        # written once and replaced atomically.
        self.bpcov_dir = os.path.join(self.work, f"bpcov.{os.getpid()}")
        self.cov = CoverageManager(modules(project), work_dir=self.bpcov_dir,
                                   rebuild_secs=10 ** 9)
        import atexit
        import shutil
        atexit.register(shutil.rmtree, self.bpcov_dir, True)
        self._n = 0
        self._lock = threading.Lock()

    def run(self, path):
        """(records, returncode) for one compile of `path`."""
        with self._lock:
            self._n += 1
            out = os.path.join(self.work, f"out.{os.getpid()}.{self._n}")
        cmd = SAN_ENV + command(self.project, path)
        try:
            p = subprocess.run(["bash", "-c", "ulimit -c 0; " + self.cov.wrap(cmd, out)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                               timeout=self.timeout, cwd=self.work)
            rc = p.returncode
            # ASan/UBSan reports on stderr are not the candidate's fault
            # (a sanitized GCC prints UBSan notes on every compile); only a
            # compiler diagnostic decides whether the candidate is clean.
            err = p.stderr.decode("utf8", "replace")
            if rc == 0 and ("error:" in err and "runtime error:" not in err):
                rc = 1
        except subprocess.TimeoutExpired:
            rc = -999
        return self.cov.read(out), rc

    def addresses(self, records):
        mask = (1 << CoverageManager.MOD_SHIFT) - 1
        return {(r >> CoverageManager.MOD_SHIFT, r & mask) for r in records}

    def state(self):
        return {m["exe"]: set(m["covered"]) for m in self.cov.modules}

    def load(self, st):
        for m in self.cov.modules:
            m["covered"] |= st.get(m["exe"], set())
        self.cov._rebuild()


def export(db, dest):
    """Write every seed of a project corpus.db to `dest`; returns the paths."""
    os.makedirs(dest, exist_ok=True)
    conn = sqlite3.connect(db)
    paths = []
    for i, ident, content, meta in conn.execute(
            "select id, identifier, content, metadata from seeds"):
        m = json.loads(meta) if meta else {}
        if m.get("type") == "bug_corpus":
            continue                       # translations: not the target's own corpus
        if (ident or "").startswith("curated/"):
            continue                       # main.py injects the last selection;
                                           # a new one is measured without it
        ext = m.get("extension") or ".c"
        p = os.path.join(dest, f"s{i}{ext}")
        if not os.path.exists(p):
            with open(p, "w", encoding="utf8", errors="replace") as f:
                f.write(content or "")
        paths.append(p)
    return paths


def cmd_baseline(a):
    r = Runner(a.project, a.work, a.jobs, a.timeout)
    state_path = os.path.join(r.work, "baseline.pkl")
    done = set()
    if os.path.exists(state_path):
        st = pickle.load(open(state_path, "rb"))
        done = st["done"]
        r.load(st["covered"])
    db = a.db or os.path.join(ROOT, "projects", a.project, "corpus.db")
    paths = [p for p in export(db, os.path.join(r.work, "seeds")) if p not in done]
    print(f"baseline {a.project}: {len(done)} done, {len(paths)} to run, "
          f"{r.cov.covered_blocks()} blocks so far", flush=True)
    t0, last_save, last_rebuild = time.time(), time.time(), time.time()

    def save():
        pickle.dump({"done": done, "covered": r.state()}, open(state_path + ".tmp", "wb"))
        os.replace(state_path + ".tmp", state_path)

    # Submitted in bounded windows, and each result dropped as soon as it is
    # merged: a single compile records ~10^5 blocks early on, and holding
    # every finished future (as a dict of all of them does) took 14 GB.
    k = 0
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        it = iter(paths)
        pending = {}
        while True:
            while len(pending) < a.jobs * 4:
                p = next(it, None)
                if p is None:
                    break
                pending[ex.submit(r.run, p)] = p
            if not pending:
                break
            finished, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for f in finished:
                recs, _ = f.result()
                r.cov.update(recs)
                done.add(pending.pop(f))
                k += 1
            del finished
            now = time.time()
            # Re-arm with fewer probes as coverage saturates: each rebuild
            # makes every later compile cheaper.
            if now - last_rebuild > a.rebuild:
                r.cov._rebuild()
                last_rebuild = now
            if now - last_save > 120:
                save()
                last_save = now
                print(f"  {k}/{len(paths)} {r.cov.covered_blocks()} blocks "
                      f"{k / (now - t0):.1f}/s", flush=True)
    save()
    print(f"baseline {a.project}: {r.cov.covered_blocks()} blocks over {len(done)} seeds")


def cmd_score(a):
    r = Runner(a.project, a.work, a.jobs, a.timeout)
    st = pickle.load(open(os.path.join(r.work, "baseline.pkl"), "rb"))
    r.load(st["covered"])
    base = r.cov.covered_blocks()
    files = [os.path.abspath(p) for p in a.files]
    if a.from_db:
        # Another project's corpus as the candidate pool: clang and GCC
        # read the same languages, so each test suite is a seed source
        # for the other.
        files += export(a.from_db, os.path.join(r.work, "cand-" + os.path.basename(
            os.path.dirname(os.path.abspath(a.from_db)))))
    if a.max_bytes:
        files = [p for p in files if os.path.getsize(p) <= a.max_bytes]
    print(f"scoring {len(files)} candidates against {base} baseline blocks", flush=True)
    res = {}
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for k, (p, (recs, rc)) in enumerate(zip(files, ex.map(r.run, files)), 1):
            res[p] = (r.addresses(recs), rc)
            if k % 2000 == 0:
                print(f"  {k}/{len(files)}", flush=True)
    if a.save:
        with open(a.save, "wb") as f:
            pickle.dump({"baseline_blocks": base, "res": res}, f)
    # Greedy set cover, lazily: a candidate's gain only shrinks as others
    # are credited, so a stale gain is an upper bound and the heap top,
    # once refreshed and still on top, is the true best.
    import heapq
    credited, order = set(), []
    heap = [(-len(s), os.path.getsize(p), p) for p, (s, rc) in res.items()
            if s and (rc == 0 or not a.clean_only)]
    heapq.heapify(heap)
    while heap:
        neg, size, p = heapq.heappop(heap)
        gain = res[p][0] - credited
        if len(gain) < a.min_gain:
            continue
        if heap and len(gain) < -heap[0][0]:
            heapq.heappush(heap, (-len(gain), size, p))
            continue
        credited |= gain
        order.append((p, len(gain)))
    report = {
        "project": a.project, "baseline_blocks": base,
        "candidates": {p: {"new_blocks": len(s), "rc": rc, "bytes": os.path.getsize(p)}
                       for p, (s, rc) in res.items()},
        "greedy": order,
    }
    if a.json:
        with open(a.json, "w") as f:
            json.dump(report, f, indent=1)
    print(f"{a.project}: baseline {base} blocks; {len(order)} candidates add "
          f"{len(credited)} new blocks (min gain {a.min_gain})")
    for p, g in order:
        c = report["candidates"][p]
        print(f"  +{g:5d} (alone {c['new_blocks']:5d}) rc={c['rc']:4d} "
              f"{c['bytes']:6d}B {os.path.relpath(p)}")


def _origin(path, manifests):
    """(origin, name, license, url) of a scored candidate file."""
    d, f = os.path.split(path)
    base = os.path.basename(d)
    if base.startswith("cand-") and f.startswith("s"):
        proj = base[5:]
        sid = int(os.path.splitext(f)[0][1:])
        row = sqlite3.connect(os.path.join(ROOT, "projects", proj, "corpus.db")).execute(
            "select identifier from seeds where id = ?", (sid,)).fetchone()
        lic = {"gcc": "GPL-3.0-or-later", "clang": "Apache-2.0 WITH LLVM-exception"}[proj]
        return proj + "-testsuite", row[0], lic, None
    for root, man in manifests:
        rel = os.path.relpath(path, root)
        if rel in man:
            m = man[rel]
            return m["suite"], m["path"], m["license"], m["url"]
    return "other", f, "unknown", None


def cmd_select(a):
    """Pick from saved scores; with --db, store the picks in corpus.db."""
    import heapq
    import re
    res, baseline = {}, None
    for f in a.scores:
        d = pickle.load(open(f, "rb"))
        res.update(d["res"])
        baseline = d["baseline_blocks"]
    # A seed the project's own config excludes at load time would never be
    # fused, so it must not take credit for blocks another pick could add.
    excl = []
    if a.project:
        import yaml
        cfg = yaml.safe_load(open(os.path.join(ROOT, "projects", a.project, "config.yaml")))
        for e in (cfg.get("paths") or {}).get("seed_exclude_patterns") or []:
            excl.append(re.compile(e["pattern"] if isinstance(e, dict) else e))

    skip = set()
    for f in a.skip or []:
        skip |= {line.strip() for line in open(f) if line.strip()}

    def eligible(p, s, rc):
        if p in skip or not s or rc != 0 or os.path.getsize(p) > a.max_bytes:
            return False
        text = open(p, encoding="utf8", errors="replace").read()
        return not any(r.search(text) for r in excl)

    heap = [(-len(s), os.path.getsize(p), p) for p, (s, rc) in res.items() if eligible(p, s, rc)]
    heapq.heapify(heap)
    credited, order = set(), []
    while heap:
        _, size, p = heapq.heappop(heap)
        gain = res[p][0] - credited
        if len(gain) < a.min_gain:
            continue
        if heap and len(gain) < -heap[0][0]:
            heapq.heappush(heap, (-len(gain), size, p))
            continue
        credited |= gain
        order.append((p, len(gain)))
    manifests = []
    for m in a.manifest or []:
        manifests.append((os.path.dirname(os.path.abspath(m)), json.load(open(m))))
    entries, picks = [], []
    for p, gain in order:
        origin, name, lic, url = _origin(p, manifests)
        e = {"program": open(p, encoding="utf8", errors="replace").read(),
             "ext": os.path.splitext(p)[1], "suite": origin, "path": name,
             "license": lic, "new_blocks": gain}
        if url:
            e["url"] = url
        entries.append(e)
        picks.append(f"{origin}/{name}\t{p}\n")
    if a.picks_out:
        with open(a.picks_out, "w") as f:
            f.writelines(picks)
    criteria = {"max_bytes": a.max_bytes, "min_gain_blocks": a.min_gain,
                "compiles_cleanly": True}
    if a.max_seconds:
        criteria["max_compile_seconds_on_fuzzing_build"] = a.max_seconds
    by = {}
    for e in entries:
        o = by.setdefault(e["suite"], [0, 0])
        o[0] += 1
        o[1] += e["new_blocks"]
    print(f"{len(order)} seeds, {len(credited)} new blocks")
    for o, (n, g) in sorted(by.items(), key=lambda kv: -kv[1][1]):
        print(f"  {o:20s} {n:5d} seeds  +{g} blocks")
    if a.db:
        kept, added = store_in_corpus(a.db, a.project, entries, criteria,
                                      baseline, len(credited))
        print(f"{a.db}: {kept} existing rows marked, {added} rows added, "
              f"for {a.project}")


# Where the curated seeds live: as rows of corpus/corpus.db, not as files.
# A seed that is already a row (most of them: corpus.db holds both compilers'
# test suites) is marked in place; the rest become new rows, project = the
# suite they came from. metadata.seed_for.<project> = {"new_blocks": N} is
# the mark main.py looks for when it adds them to a project's own corpus.
SUITE_PROJECT = {"gcc-testsuite": "gcc", "clang-testsuite": "clang"}


def store_in_corpus(db, project, entries, criteria, baseline_blocks, new_blocks):
    import hashlib
    import re
    import time as _time
    if not project:
        raise SystemExit("--db needs --project")
    conn = sqlite3.connect(db)
    conn.execute("""CREATE TABLE IF NOT EXISTS curated_selection (
        project TEXT PRIMARY KEY, criteria TEXT, baseline_blocks INTEGER,
        new_blocks INTEGER, seeds INTEGER, selected TEXT)""")
    # A new selection replaces the previous one for this project.
    for rid, meta in conn.execute(
            "select id, metadata from corpus where json_extract(metadata, '$.seed_for.' || ?) "
            "is not null", (project,)).fetchall():
        m = json.loads(meta)
        m["seed_for"].pop(project, None)
        if not m["seed_for"]:
            del m["seed_for"]
        conn.execute("update corpus set metadata = ? where id = ?", (json.dumps(m), rid))
    # A pick that is already in the corpus is marked, not added again.
    # "Already" means equal once comments and whitespace are dropped, which
    # cannot change what the pick covers under fixed flags; a plain sha1
    # match missed copies of one torture test kept by both GCC and
    # llvm-test-suite. Not a type-2 clone, the test `corpus/main.py prune`
    # applies: that one renames identifiers it thinks are local, so it
    # folds __attribute__((preserve_none)) into no_callee_saved_registers.
    # Each pick claims one row, so the number of marked rows is the number
    # of picks.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from corpus.main import strip_comments

    def text_key(program):
        return hashlib.sha1(" ".join(strip_comments(program, "c").split())
                            .encode("utf8", "replace")).digest()

    same_text = {}                  # text_key -> [(id, program)]
    for rid, prog in conn.execute("select id, program from corpus where family = 'c/cpp'"):
        same_text.setdefault(text_key(prog), []).append((rid, prog))
    claimed = set()

    def existing(program):
        rows = [r for r in same_text.get(text_key(program), []) if r[0] not in claimed]
        # The byte-identical row first.
        rows.sort(key=lambda r: r[1] != program)
        if not rows:
            return None
        claimed.add(rows[0][0])
        return rows[0][0]

    kept = added = 0
    for e in entries:
        mark = {"new_blocks": e["new_blocks"]}
        h = hashlib.sha1(e["program"].encode("utf8", "replace")).digest()
        rid = existing(e["program"])
        if rid is not None:
            meta = json.loads(conn.execute("select metadata from corpus where id = ?",
                                           (rid,)).fetchone()[0] or "{}")
            meta.setdefault("seed_for", {})[project] = mark
            conn.execute("update corpus set metadata = ? where id = ?", (json.dumps(meta), rid))
            kept += 1
            continue
        cxx = e["ext"] in CXX_EXT
        ext = ".cc" if cxx else ".c"
        proj = SUITE_PROJECT.get(e["suite"], e["suite"])
        name = re.sub(r"[^A-Za-z0-9_.+-]", "_", os.path.splitext(e["path"])[0]) + ext
        meta = {"type": "cpp" if cxx else "c", "extension": ext,
                "seed_for": {project: mark},
                "origin": {k: e[k] for k in ("suite", "path", "license", "url") if k in e}}
        if conn.execute("select 1 from corpus where project = ? and name = ?",
                        (proj, name)).fetchone():
            name = name[:-len(ext)] + "~" + h.hex()[:8] + ext
        cur = conn.execute(
            "insert into corpus (project, name, program, translations, metadata, language, family) "
            "values (?, ?, ?, '{}', ?, ?, 'c/cpp')",
            (proj, name, e["program"], json.dumps(meta), "cpp" if cxx else "c"))
        same_text.setdefault(text_key(e["program"]), []).append((cur.lastrowid, e["program"]))
        claimed.add(cur.lastrowid)
        added += 1
    conn.execute("insert or replace into curated_selection values (?, ?, ?, ?, ?, ?)",
                 (project, json.dumps(criteria), baseline_blocks, new_blocks, len(entries),
                  _time.strftime("%Y-%m-%d")))
    conn.commit()
    conn.close()
    return kept, added


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("baseline", "score"):
        s = sub.add_parser(name)
        s.add_argument("--project", choices=("clang", "gcc"), required=True)
        s.add_argument("--work", default=None,
                       help="state directory (default .seedcov/<project>)")
        s.add_argument("--jobs", type=int, default=12)
        s.add_argument("--timeout", type=int, default=30)
    b = sub.choices["baseline"]
    b.add_argument("--db", help="corpus.db to take the baseline from")
    b.add_argument("--rebuild", type=int, default=600,
                   help="seconds between probe-table rebuilds")
    s = sub.choices["score"]
    s.add_argument("files", nargs="*")
    s.add_argument("--from-db", help="also score every seed of this corpus.db")
    s.add_argument("--max-bytes", type=int, default=0,
                   help="skip candidates larger than this (0: no limit)")
    s.add_argument("--clean-only", action="store_true",
                   help="only pick candidates that compile without an error")
    s.add_argument("--min-gain", type=int, default=1,
                   help="stop the greedy pick below this many new blocks")
    s.add_argument("--json", help="write the full report here")
    s.add_argument("--save", help="pickle every candidate's new blocks here, "
                   "to re-run the selection without recompiling")
    t = sub.add_parser("select", help="pick seeds from saved scores (score --save)")
    t.add_argument("scores", nargs="+", help="pickles written by score --save")
    t.add_argument("--db", help="store the picks in this corpus.db (corpus/corpus.db); "
                   "without it, only report what would be picked")
    t.add_argument("--max-seconds", type=float, default=0,
                   help="record the compile-time limit the --skip lists enforced")
    t.add_argument("--manifest", action="append",
                   help="manifest.json mapping candidate paths (relative to it) to "
                        "suite/path/url/license; repeatable")
    t.add_argument("--max-bytes", type=int, default=4096)
    t.add_argument("--min-gain", type=int, default=10)
    t.add_argument("--skip", action="append",
                   help="file of candidate paths never to pick (e.g. too slow on the "
                        "fuzzing build); repeatable")
    t.add_argument("--picks-out", help="write '<seed>\\t<candidate path>' per pick here")
    t.add_argument("--project", default=None,
                   help="apply this project's seed_exclude_patterns before picking")
    t.add_argument("--work", default=None)
    a = ap.parse_args()
    if a.cmd != "select":
        a.work = a.work or os.path.join(ROOT, ".seedcov", a.project)
    {"baseline": cmd_baseline, "score": cmd_score, "select": cmd_select}[a.cmd](a)


if __name__ == "__main__":
    main()
