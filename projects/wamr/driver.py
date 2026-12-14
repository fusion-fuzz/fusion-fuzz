"""
WAMR driver: one WAT seed through wabt's wat2wasm, then iwasm.

setup.py builds three iwasm binaries, because WAMR picks most of its
execution machinery at compile time rather than with a flag:

  fast   the fast interpreter (pre-compiled register bytecode) with SIMD
         through SIMDe, tail calls and extended constants
  jit    the classic interpreter and the Fast JIT in one binary, chosen
         per run with --interp / --fast-jit
  gc     the classic interpreter with GC, typed function references,
         legacy exception handling, memory64 and multi-memory

A seed's own features decide which builds can run it (a GC seed on the
fast build is a guaranteed load failure); among those the build and mode
are drawn.

WAMR's iwasm treats any module exporting `_start` as a WASI command and
refuses one that does not also export a memory, so the entry point is
renamed to `ffl_main` and invoked with `-f`.
"""

import importlib.util
import os
import random
import re

_spec = importlib.util.spec_from_file_location(
    "ffl_wat_common_loader", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                          "wabt", "_wat_common.py"))
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)
_wd = _common.load("wat_driver")

#: Which build supports what. Anything not listed is supported by none,
#: and the seed is given to a random build to reach the rejection path.
_SUPPORTS = {
    "fast": {"simd", "tail"},
    "jit":  {"tail"},
    "gc":   {"gc", "funcref", "eh", "tail", "mem64", "multimem"},
}


class WAMRDriver(_wd._WATDriverBase):
    trap_patterns = (r"(?m)^Exception: ",)
    def __init__(self, config):
        super().__init__(config)
        base = os.path.join(self.ffl_root, "projects", "wamr")
        self.iwasm = {b: os.path.join(base, f"build-{b}", "iwasm") for b in _SUPPORTS}

    def prepare_text(self, text):
        return re.sub(r'\(export\s+"_start"', '(export "ffl_main"', text)

    def _build_for(self, text):
        feats = _wd.seed_features(text)
        ok = [b for b, sup in _SUPPORTS.items() if feats <= sup and os.path.exists(self.iwasm[b])]
        return random.choice(ok or [b for b in _SUPPORTS if os.path.exists(self.iwasm[b])] or ["fast"])

    def build_command(self, seed, workdir, wat_path):
        wasm = "m.wasm"
        build = self._build_for(seed.content)
        mode = ""
        if build == "jit":
            mode = random.choice(["--interp", "--fast-jit", "--fast-jit"])
        stack = random.choice(["", "", "--stack-size=16384", "--stack-size=1048576"])
        heap = random.choice(["", "", "--heap-size=0", "--heap-size=1048576"])
        if build == "gc" and random.random() < 0.3:
            heap += " --gc-heap-size=65536"
        front = f"{self.to_wasm(wat_path, wasm)} || {{ echo FRONTEND-REJECTED; exit 1; }}"
        return (f"{front}; {self.env} {self.iwasm[build]} {mode} {stack} {heap} -f ffl_main {wasm}",
                f"{build} {mode}".strip())
