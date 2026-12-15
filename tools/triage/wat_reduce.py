#!/usr/bin/env python3
"""
Minimise a wabt / wasmedge / wamr crash bundle.

    python3 tools/triage/wat_reduce.py output/bugs/wamr/<bundle> [--signature SIG]

Replays the bundle's test.sh (the exact tool, mode and flags that crashed)
on candidate modules and keeps a candidate only when it still crashes with
the same signature, as projects/<p>/driver.py computes it. Writes min.wat
and min.out beside test.wat.

The canonical WAT the strategies emit has one top-level field and one
instruction per line, so two greedy passes go a long way: drop whole
fields (functions, globals, data, exports), then drop runs of instruction
lines inside functions, halving the run length down to one. A deletion
that breaks validation simply fails to reproduce and is not kept.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import yaml  # noqa: E402

from core.syntax import wat as W  # noqa: E402
from core.driver import get_driver  # noqa: E402


def load_driver(project):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "projects", project, "config.yaml")))
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        return get_driver(cfg)
    finally:
        os.chdir(cwd)


def command_of(bundle):
    lines = [l for l in open(os.path.join(bundle, "test.sh")).read().splitlines()
             if l.strip() and not l.startswith(("#", "SCRIPT_DIR", "set ", "cd "))]
    return lines[-1]


class Oracle:
    def __init__(self, driver, cmd, signature, timeout):
        self.driver, self.cmd, self.signature, self.timeout = driver, cmd, signature, timeout
        self.runs = 0

    def run(self, text):
        self.runs += 1
        d = tempfile.mkdtemp(prefix="ffl_red_")
        try:
            path = os.path.join(d, "test.wat")
            text = self.driver.prepare_text(text)
            with open(path, "w") as f:
                f.write(text)
            cmd = self.cmd.replace('"$SCRIPT_DIR/test.wat"', path).replace("$SCRIPT_DIR/test.wat", path)
            try:
                r = subprocess.run(["bash", "-c", cmd], cwd=d, capture_output=True,
                                   timeout=self.timeout)
            except subprocess.TimeoutExpired:
                return None, ""
            out = r.stdout.decode("utf-8", "replace")
            err = r.stderr.decode("utf-8", "replace")
            rc = r.returncode
            if not self.driver._check_crash(out, err, rc):
                return None, out + err
            return self.driver.extract_crash_signature(out, err, rc), out + err
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def ok(self, text):
        sig, _ = self.run(text)
        return sig == self.signature


def reduce_fields(text, oracle):
    mod = W.parse_module(text)
    if mod is None:
        return text
    i = 0
    while i < len(mod.fields):
        trial = W.Module(fields=mod.fields[:i] + mod.fields[i + 1:])
        t = trial.render()
        if oracle.ok(t):
            mod = trial
            text = t
        else:
            i += 1
    return text


def reduce_lines(text, oracle):
    mod = W.parse_module(text)
    if mod is None:
        return text
    for fn in mod.funcs():
        n = max(1, len(fn.body) // 2)
        while n >= 1:
            i = 0
            while i < len(fn.body):
                saved = fn.body
                fn.body = saved[:i] + saved[i + n:]
                t = mod.render()
                if oracle.ok(t):
                    text = t
                else:
                    fn.body = saved
                    i += n
            n //= 2
        for k in range(len(fn.locals) - 1, -1, -1):
            saved = fn.locals
            fn.locals = saved[:k] + saved[k + 1:]
            t = mod.render()
            if oracle.ok(t):
                text = t
            else:
                fn.locals = saved
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--signature")
    ap.add_argument("--project")
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    bundle = os.path.abspath(a.bundle)
    project = a.project or os.path.basename(os.path.dirname(bundle))
    driver = load_driver(project)
    text = open(os.path.join(bundle, "test.wat")).read()
    oracle = Oracle(driver, command_of(bundle), None, a.timeout)
    sig, out = oracle.run(text)
    if sig is None:
        print("does not reproduce")
        print(out[-2000:])
        sys.exit(1)
    oracle.signature = a.signature or sig
    print(f"signature: {oracle.signature}")
    for r in range(a.rounds):
        before = len(text)
        text = reduce_fields(text, oracle)
        text = reduce_lines(text, oracle)
        print(f"round {r + 1}: {before} -> {len(text)} bytes ({oracle.runs} runs)")
        if len(text) == before:
            break
    with open(os.path.join(bundle, "min.wat"), "w") as f:
        f.write(text)
    _, out = oracle.run(text)
    with open(os.path.join(bundle, "min.out"), "w") as f:
        f.write(out)
    print(text)


if __name__ == "__main__":
    main()
