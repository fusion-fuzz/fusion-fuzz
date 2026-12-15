"""
projects/kotlin/parser.py — turn Kotlin box tests into seeds.

Beyond the variables/dataflows every fusion strategy consumes, this
records the facts analyzer.analyze_seed draws from a file: its test
directives and whether two runs of it can differ (which keeps it out of
the driver's differential run).

The dataflow analysis is clang's CFastDataflow, imported rather than
copied: a line co-occurrence heuristic over identifiers with nothing
C-specific in it, and Kotlin identifiers are lexically the same shape.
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
    from projects.kotlin.analyzer import analyze_seed
except ImportError:  # pragma: no cover - direct-load fallback
    _spec = importlib.util.spec_from_file_location(
        "ffl_kotlin_analyzer_parser",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyzer.py"))
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    analyze_seed = _mod.analyze_seed


class KotlinParser(BaseParser):
    extensions = ['.kt']
    seed_type = 'kotlin'

    def parse_content(self, content, filename=""):
        facts = analyze_seed(content, filename)
        variables, dataflows = CFastDataflow().analyze(content)
        return {
            "type":             "kotlin",
            "extension":        ".kt",
            "nondeterministic": facts["nondeterministic"],
            "line_count":       facts["line_count"],
            "variables":        variables,
            "dataflows":        dataflows,
        }


_parser = KotlinParser(__file__)


def collect_seeds(source_path, blacklist=None):
    return _parser.collect_seeds(source_path, blacklist=blacklist)


def load_corpus(db_path):
    return _parser.load_corpus(db_path)
