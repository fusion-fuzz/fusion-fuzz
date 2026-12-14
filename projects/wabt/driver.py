"""
wabt driver: the WebAssembly Binary Toolkit's own tools on a WAT seed.

Every run parses and validates the text with wat2wasm, writing a binary;
then one more tool is drawn to consume that binary (or the text again):

  wasm-interp   wabt's interpreter, running `_start` (the seed's calls)
  wasm2wat      the binary reader and text writer, with folding/inlining
  wasm2c        the C code generator — a whole compiler backend
  wasm-objdump  the disassembler and section dumper
  wat-desugar   the text parser and writer, text to text, folded
  wasm-validate / wasm-stats / wasm-strip  the smaller readers

Feature flags: --enable-all most of the time; sometimes wabt's defaults,
under which a seed using a non-default proposal is rejected — which is
the feature-gating code being exercised, not a wasted run.
"""

import importlib.util
import os
import random

_spec = importlib.util.spec_from_file_location(
    "ffl_wat_common_loader", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_wat_common.py"))
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)
_wd = _common.load("wat_driver")


class WabtDriver(_wd._WATDriverBase):
    # wasm-interp reports a trap on stdout as `_start() => error: ...`
    # and still exits 0; nothing to translate.
    trap_patterns = ()
    def __init__(self, config):
        super().__init__(config)
        self.tools = {n: _wd.wabt_bin(n) for n in (
            "wat2wasm", "wasm-interp", "wasm2wat", "wasm2c", "wasm-objdump",
            "wat-desugar", "wasm-validate", "wasm-stats", "wasm-strip")}

    def build_command(self, seed, workdir, wat_path):
        t, env = self.tools, self.env
        wasm = "m.wasm"
        feat = "--enable-all" if random.random() < 0.85 else ""
        if getattr(self, "dryrun_mode", False):
            feat = "--enable-all"
            return (f"{env} {t['wat2wasm']} {feat} {wat_path} -o {wasm} && "
                    f"{env} {t['wasm-interp']} {feat} --run-export=_start {wasm}",
                    "dryrun interp")
        w2w = f"{env} {t['wat2wasm']} {feat} {'--debug-names ' if random.random() < 0.5 else ''}{wat_path} -o {wasm}"
        tool = self.pick([(35, "interp"), (15, "wasm2wat"), (18, "wasm2c"), (8, "objdump"),
                          (12, "desugar"), (4, "validate"), (4, "stats"), (4, "strip")])
        if tool == "interp":
            run = "--run-all-exports" if random.random() < 0.15 else "--run-export=_start"
            stack = random.choice(["", "", "-V 64", "-C 32"])
            second = f"{t['wasm-interp']} {feat} {stack} {run} {wasm}"
        elif tool == "wasm2wat":
            opts = " ".join(o for o in ("-f", "--generate-names", "--inline-exports",
                                        "--inline-imports", "--no-debug-names")
                            if random.random() < 0.4)
            second = f"{t['wasm2wat']} {feat} {opts} {wasm} -o out.wat"
        elif tool == "wasm2c":
            second = f"{t['wasm2c']} {feat} {wasm} -o out.c"
        elif tool == "objdump":
            second = f"{t['wasm-objdump']} -{random.choice(['d', 'x', 'dhxs', 'hx'])} {wasm}"
        elif tool == "desugar":
            # Reads the text itself: no binary in between.
            fold = "--fold-exprs" if random.random() < 0.6 else ""
            return (f"{env} {t['wat-desugar']} {feat} {fold} {wat_path} -o out.wat",
                    f"wat-desugar {feat} {fold}".strip())
        elif tool == "validate":
            second = f"{t['wasm-validate']} {feat} {wasm}"
        elif tool == "stats":
            second = f"{t['wasm-stats']} {wasm}"
        else:
            second = f"{t['wasm-strip']} {wasm} -o stripped.wasm"
        return f"{w2w} && {env} {second}", f"wat2wasm {feat} + {tool}"
