"""
wasmedge parser: WebAssembly text seeds.

Collection is shared with the other two WAT adapters (projects/wabt/
wat_seeds.py): the spec testsuite, split into one seed per module with its
assertions turned into a `_start`; wabt's own text tests; and binary
regression inputs, disassembled. Every seed is stored in core/syntax/wat.py's
canonical form, which is what the fusion strategies read.
"""

import importlib.util
import os

from core.parser import BaseParser

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "ffl_wat_common_loader", os.path.join(os.path.dirname(_HERE), "wabt", "_wat_common.py"))
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)
_seeds = _common.load("wat_seeds")


class WATParser(BaseParser):
    extensions = [".wat", ".wast", ".wasm"]
    seed_type = "wat"

    def parse_content(self, content, filename=""):
        return _seeds.parse_metadata(content)

    def collect_seeds(self, source_path, blacklist=None):
        roots = _seeds.default_roots()
        if source_path and os.path.isdir(source_path) and \
                os.path.abspath(source_path) not in map(os.path.abspath, roots):
            roots.append(source_path)
        print(f"Collecting WAT seeds from {roots}")
        seeds = _seeds.collect(roots)
        if blacklist:
            seeds = [s for s in seeds if not any(b in s[1] for b in blacklist)]
        return _seeds.save(os.path.join(self._project_dir, "corpus.db"), seeds)


_parser = WATParser(__file__)


def collect_seeds(source_path, blacklist=None):
    return _parser.collect_seeds(source_path, blacklist=blacklist)


def load_corpus(db_path):
    return _parser.load_corpus(db_path)
