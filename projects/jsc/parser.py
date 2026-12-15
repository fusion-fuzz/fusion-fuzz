"""
projects/jsc/parser.py — turn JavaScript files into seeds.

Beyond the variables/dataflows every fusion strategy consumes, this
records what a JSTests/stress file's `//@` directives declare
(analyzer.analyze_seed): the shell options the test runs with, whether it
is skipped as-is, whether it load()s a helper the corpus does not carry.

The dataflow analysis is clang's CFastDataflow, imported rather than
copied, as for V8 and SpiderMonkey: JSC is the same language, so it
shares their fusion strategies and metadata collector, and only the
driver and the crash oracle differ.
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
    from projects.jsc.analyzer import analyze_seed
except ImportError:  # pragma: no cover - direct-load fallback
    _spec = importlib.util.spec_from_file_location(
        "ffl_jsc_analyzer_parser",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyzer.py"))
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    analyze_seed = _mod.analyze_seed


class JSCParser(BaseParser):
    extensions = ['.js', '.mjs']
    seed_type = 'javascript'

    def parse_content(self, content, filename=""):
        facts = analyze_seed(content, filename)
        variables, dataflows = CFastDataflow().analyze(content)
        return {
            "type":       "javascript",
            "extension":  ".js",
            "options":    facts["options"],
            "skip":       facts["skip"],
            "needs_load": facts["needs_load"],
            "jit_score":  facts["jit_score"],
            "is_module":  facts["is_module"],
            "variables":  variables,
            "dataflows":  dataflows,
        }


_parser = JSCParser(__file__)


def collect_seeds(source_path, blacklist=None):
    return _parser.collect_seeds(source_path, blacklist=blacklist)


def load_corpus(db_path):
    return _parser.load_corpus(db_path)
