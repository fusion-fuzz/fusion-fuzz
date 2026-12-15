"""
projects/openjdk/parser.py — turn Java files into seeds.

Beyond the variables/dataflows every fusion strategy consumes, this
records what a seed's jtreg tags ask for (analyzer.analyze_seed): the VM
options of its `@run` actions, the internal packages its `@modules` tag
exports, whether it needs `--enable-preview`, and whether it generates
bytecode itself (which turns a VerifyError from a finding into the test's
expected outcome).

The dataflow analysis is clang's CFastDataflow, imported rather than
copied: a line co-occurrence heuristic over identifiers with nothing
C-specific in it, and Java identifiers are lexically the same shape.
"""

import importlib.util
import os

from core.parser import BaseParser

try:
    from projects.clang.parser import CFastDataflow
except ImportError:  # pragma: no cover - direct-load fallback
    _clang_parser = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "clang", "parser.py")
    _spec = importlib.util.spec_from_file_location("ffl_clang_parser", _clang_parser)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    CFastDataflow = _mod.CFastDataflow

try:
    from projects.openjdk.analyzer import analyze_seed
except ImportError:  # pragma: no cover - direct-load fallback
    _spec = importlib.util.spec_from_file_location(
        "ffl_openjdk_analyzer_parser",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyzer.py"))
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    analyze_seed = _mod.analyze_seed


class OpenJDKParser(BaseParser):
    extensions = ['.java']
    seed_type = 'java'

    def parse_content(self, content, filename=""):
        facts = analyze_seed(content, filename)
        variables, dataflows = CFastDataflow().analyze(content)
        return {
            "type":               "java",
            "extension":          ".java",
            "run_options":        facts["run_options"],
            "exports":            facts["exports"],
            "enable_preview":     facts["enable_preview"],
            "generates_bytecode": facts["generates_bytecode"],
            "line_count":         facts["line_count"],
            "variables":          variables,
            "dataflows":          dataflows,
        }


_parser = OpenJDKParser(__file__)


def collect_seeds(source_path, blacklist=None):
    return _parser.collect_seeds(source_path, blacklist=blacklist)


def load_corpus(db_path):
    return _parser.load_corpus(db_path)
