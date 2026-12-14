"""Load projects/wabt's shared WAT modules by path.

projects/ is not a package, and each driver and parser is itself loaded by
path (core/driver.get_driver, main._load_parser_module), so the usual
`from projects.wabt import ...` only works when the repository root
happens to be on sys.path. Loading by file works from anywhere."""

import importlib.util
import os
import sys
import threading

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


_LOCK = threading.Lock()


def load(name):
    """The module, executed once. Drivers are created from several threads
    at once (core/dryrun.py makes one per worker), so a module registered
    in sys.modules before it finished executing was seen half-built by a
    second thread — "no attribute _WATDriverBase", and a silent fallback to
    the generic driver. Registered only once complete, under a lock."""
    key = f"ffl_wat_{name}"
    with _LOCK:
        if key in sys.modules:
            return sys.modules[key]
        spec = importlib.util.spec_from_file_location(key, os.path.join(_HERE, f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[key] = mod
        return mod
