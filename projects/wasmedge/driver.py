"""
WasmEdge driver: one WAT seed, one drawn execution mode.

  interpreter   wat2wasm, then `wasmedge --run-mode=interpreter`
  jit           wat2wasm, then the LLVM ORC JIT (`--run-mode=jit`)
  aot           wat2wasm, wasmedgec to a native shared object, then
                `wasmedge --run-mode=aot` on it — WasmEdge's whole LLVM
                compiler and its AOT loader
  wat           `wasmedge --enable-wat` on the text itself: WasmEdge's
                experimental tree-sitter WAT loader, which shares no code
                with wabt's parser

All modes pass --enable-all except a few that turn proposals back off, so
the feature-gating paths are reached too. The binary is built by wabt's
wat2wasm; if that rejects the seed the run is a rejection, not a WasmEdge
result (see projects/wabt/wat_driver.py).
"""

import importlib.util
import os
import random

_spec = importlib.util.spec_from_file_location(
    "ffl_wat_common_loader", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                          "wabt", "_wat_common.py"))
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)
_wd = _common.load("wat_driver")


class WasmEdgeDriver(_wd._WATDriverBase):
    # lib/driver/runtimeTool.cpp returns 128 + SIGABRT for a failed
    # execution, trap or not, after logging "execution failed".
    # --gas-limit and --time-limit end a run the same way: a limit the
    # driver asked for, not a failure.
    trap_patterns = (r"\[error\] execution failed: ", r"Cost exceeded limit",
                     r"\[error\] execution interrupted")
    trap_exit_codes = (134,)
    def __init__(self, config):
        super().__init__(config)
        tools = os.path.join(self.ffl_root, "projects", "wasmedge", "wasmedge-build", "tools", "wasmedge")
        self.wasmedge = os.path.join(tools, "wasmedge")
        self.wasmedgec = os.path.join(tools, "wasmedgec")
        # libwasmedge.so lives in the build tree, not on the loader path.
        self.ld = f"LD_LIBRARY_PATH={os.path.join(self.ffl_root, 'projects', 'wasmedge', 'wasmedge-build', 'lib', 'api')}"

    _DISABLE = ["--disable-simd", "--disable-gc", "--disable-reference-types",
                "--disable-tail-call", "--disable-multi-memory", "--disable-exception-handling",
                "--disable-memory64", "--disable-bulk-memory", "--disable-function-reference"]

    def build_command(self, seed, workdir, wat_path):
        env = f"{self.env} {self.ld}"
        wasm = "m.wasm"
        so = "m.so"
        feats = "--enable-all"
        if random.random() < 0.1:
            feats += " " + random.choice(self._DISABLE)
        mode = "interpreter" if getattr(self, "dryrun_mode", False) else self.pick(
            [(35, "interpreter"), (15, "jit"), (30, "aot"), (20, "wat")])
        front = f"{self.to_wasm(wat_path, wasm)} || {{ echo FRONTEND-REJECTED; exit 1; }}"
        lim = random.choice(["", "", "--memory-page-limit=64", "--gas-limit=100000000"])
        if mode == "wat":
            return (f"{env} {self.wasmedge} {feats} --enable-wat {lim} {wat_path}",
                    f"wat {feats}")
        if mode == "aot":
            opt = random.choice(["", "--optimize=0", "--optimize=1", "--optimize=2", "--optimize=3", "--optimize=s"])
            return (f"{front}; {env} {self.wasmedgec} {feats} {opt} {wasm} {so} && "
                    f"{env} {self.wasmedge} {feats} --run-mode=aot {lim} {so}",
                    f"aot {opt} {feats}")
        return (f"{front}; {env} {self.wasmedge} {feats} --run-mode={mode} {lim} {wasm}",
                f"{mode} {feats}")
