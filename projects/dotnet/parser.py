"""
projects/dotnet/parser.py — turn C# files into seeds.

Beyond the variables/dataflows every fusion strategy consumes, this
records the facts analyzer.analyze_seed draws from a file: whether it uses
unsafe code, emits IL, or does anything that makes two runs of it differ
(which keeps it out of the driver's differential run).

The dataflow analysis is clang's CFastDataflow, imported rather than
copied: a line co-occurrence heuristic over identifiers with nothing
C-specific in it, and C# identifiers are lexically the same shape.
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
    from projects.dotnet.analyzer import analyze_seed
except ImportError:  # pragma: no cover - direct-load fallback
    _spec = importlib.util.spec_from_file_location(
        "ffl_dotnet_analyzer_parser",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyzer.py"))
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    analyze_seed = _mod.analyze_seed


class DotnetParser(BaseParser):
    extensions = ['.cs']
    seed_type = 'csharp'

    def parse_content(self, content, filename=""):
        facts = analyze_seed(content, filename)
        variables, dataflows = CFastDataflow().analyze(content)
        return {
            "type":             "csharp",
            "extension":        ".cs",
            "uses_unsafe":      facts["uses_unsafe"],
            "emits_il":         facts["emits_il"],
            "nondeterministic": facts["nondeterministic"],
            "line_count":       facts["line_count"],
            "variables":        variables,
            "dataflows":        dataflows,
        }


_parser = DotnetParser(__file__)


def collect_seeds(source_path, blacklist=None):
    return _parser.collect_seeds(source_path, blacklist=blacklist)


def load_corpus(db_path):
    return _parser.load_corpus(db_path)
