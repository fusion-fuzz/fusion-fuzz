#!/usr/bin/env python3
"""
Seed migration for Fusion-Fuzz: the bug corpus in corpus/corpus.db, and
everything that builds it and translates it across languages.

The corpus holds seed programs from every target's test suite and bug
reports, each labelled with the language it is written in, and LLM
translations of them into the other targets' languages. The fuzzer reads
it with `main.py --bug-corpus`; this file is only needed to change it.

Building the corpus

    python3 corpus/main.py rebuild [--overwrite]   # from projects/*/corpus.db
    python3 corpus/main.py extend [--max-bytes N]  # add new seeds, keep translations
    python3 corpus/main.py import --project php [--tests-dir PATH]
    python3 corpus/main.py add-language            # label each seed's language
    python3 corpus/main.py prune                   # drop shells and type-2 clones

Translating

    python3 corpus/main.py translate-llm --target go [--source php] [--limit N]
    python3 corpus/main.py translate-llm --auto [--rounds N] [--token-budget N]
    python3 corpus/main.py translate-llm --auto --claude-batch
    python3 corpus/main.py translate-llm --target cpython --refine [--filter P --avoid A]
    python3 corpus/main.py translate <id> --lang go --file code.go

Inspecting

    python3 corpus/main.py stats | list [--project P] | show <id>

Every command that writes takes --dry-run where it makes sense; run that
first, since translation costs money.

Configuration

Defaults are in DEFAULT_CONFIG below. A corpus/config.yaml, if present,
overrides them key by key (same layout: `llm:`, `translation:`,
`claude:`). Credentials never come from this file's defaults:

    LLM_API_KEY           key for the `llm:` provider (or llm.api_key in
                          corpus/config.yaml, which .gitignore keeps out
                          of the repository)
    ANTHROPIC_API_KEY     key for --claude-batch (or an `ant auth login`
                          profile); never read from any config file

Optional packages: `requests` for the HTTP providers, `openai` for the
OpenAI-compatible ones (requests is used without it), `anthropic` for
--claude-batch.

Never run two writing commands against one corpus.db at once: a
translation is a read-modify-write of one JSON column.
"""

import argparse
import collections
import datetime
import glob
import hashlib
import json
import logging
import os
import random
import re
import sqlite3
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import NamedTuple

# Allow importing core modules when run from repo root or corpus dir
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

CORPUS_DIR = Path(__file__).resolve().parent
DEFAULT_DB = CORPUS_DIR / "corpus.db"

logger = logging.getLogger("FFL.corpus")

# ===========================================================================
# Languages: which target consumes which language
# ===========================================================================
#
# Every corpus command needs the same three facts — the family a project
# reads, the key its translations are stored under, and what to call that
# language in a prompt. A family groups the projects that read the same
# input, which is what makes a seed reusable across them without any
# translation: gcc and clang both take C and C++, v8 and spidermonkey
# JavaScript, tint and naga WGSL. `check_projects()` compares the table
# against projects/*, so an adapter added later shows up as unmapped
# instead of quietly falling through to its own name.
class Family(NamedTuple):
    lang: str                 # translations key, and the language generated
    display: str              # what the language is called in a prompt
    projects: tuple           # adapters that consume this family
    auto: bool = True         # a candidate for `translate-llm --auto`

FAMILIES = {
    "c/cpp":      Family("c", "C", ("gcc", "clang")),
    "python":     Family("python", "Python", ("cpython",)),
    "phpt":       Family("php", "PHP", ("php",)),
    "rust":       Family("rust", "Rust", ("rust",)),
    "go":         Family("go", "Go", ("go",)),
    "swift":      Family("swift", "Swift", ("swift",)),
    "haskell":    Family("haskell", "Haskell", ("haskell",)),
    "javascript": Family("javascript", "JavaScript", ("v8", "spidermonkey", "jsc")),
    "fortran":    Family("fortran", "Fortran", ("flang", "lfortran")),
    "mlir":       Family("mlir", "MLIR", ("mlir", "triton")),
    "wgsl":       Family("wgsl", "WGSL", ("tint", "naga")),
    "ruby":       Family("ruby", "Ruby", ("ruby",)),
    "typescript": Family("typescript", "TypeScript", ("typescript",)),
    "r":          Family("r", "R", ("r",)),
    "julia":      Family("julia", "Julia", ("julia",)),
    # Its own family rather than a third c/cpp member: nvcc takes plain
    # C++ too, but what makes a cuda seed worth having is the device code,
    # and a translation into "C" would never contain any.
    "cuda":       Family("cuda", "CUDA C++", ("cuda",)),
    "lean":       Family("lean", "Lean 4", ("lean",)),
    "mojo":       Family("mojo", "Mojo", ("mojo",)),
    "hlo":        Family("hlo", "XLA HLO text", ("xla",)),
    # One module in the WebAssembly text format. WasmEdge and WAMR run
    # binaries, but their drivers assemble the text with wabt's wat2wasm,
    # so the three share seeds the way gcc and clang do.
    "wat":        Family("wat", "WebAssembly text format (WAT): one "
                         "(module ...) exporting a `_start` function that "
                         "takes no parameters and returns nothing, with no "
                         "imports", ("wabt", "wasmedge", "wamr")),
    # The adapter's seeds are Python files, but each is one TVMScript
    # `@I.ir_module` and the runner rejects anything else.
    "tvmscript":  Family("tvmscript", "TVMScript (a TVM @I.ir_module class)",
                         ("tvm",)),
    # javac and HotSpot both read Java source. Not an --auto candidate:
    # adding a family must not move translation budget by itself.
    "java":       Family("java", "Java: one compilation unit whose public "
                         "class has a `public static void main(String[])`",
                         ("openjdk",), auto=False),
    # Roslyn and RyuJIT both start from C# source; same --auto rule.
    "csharp":     Family("csharp", "C#: one file whose class has an xunit "
                         "`[Fact] public static int TestEntryPoint()` returning 100 "
                         "on success", ("dotnet",), auto=False),
    "kotlin":     Family("kotlin", "Kotlin: one file with top-level declarations and a "
                         "`fun box(): String` returning \"OK\" on success", ("kotlin",), auto=False),
}

# Seed languages (the corpus `language` column) and the family each one
# belongs to. Finer than the family: c, cpp, objc and objcpp are told apart
# because a translation prompt should say which.
LANGUAGE_FAMILY = {
    "c": "c/cpp", "cpp": "c/cpp", "objc": "c/cpp", "objcpp": "c/cpp",
    "python": "python", "phpt": "phpt", "rust": "rust", "go": "go",
    "swift": "swift", "haskell": "haskell", "javascript": "javascript",
    "fortran": "fortran", "mlir": "mlir", "wgsl": "wgsl", "ruby": "ruby",
    "typescript": "typescript", "r": "r", "julia": "julia",
    "cuda": "cuda", "lean": "lean", "mojo": "mojo", "hlo": "hlo",
    "tvmscript": "tvmscript", "wat": "wat", "java": "java", "csharp": "csharp", "kotlin": "kotlin",
}

# What each project's seeds are written in, by file extension. Used to
# import a test directory directly, for the projects without a parser of
# their own in corpus/main.py.
PROJECT_EXTENSIONS = {
    "gcc": (".c", ".cc", ".cpp", ".C"), "clang": (".c", ".cpp", ".cc", ".m", ".mm"),
    "cpython": (".py",), "php": (".phpt",), "rust": (".rs",), "go": (".go",),
    "swift": (".swift",), "haskell": (".hs",), "v8": (".js", ".mjs"),
    "spidermonkey": (".js", ".mjs"), "jsc": (".js", ".mjs"), "flang": (".f90", ".f", ".F90", ".f95"),
    "lfortran": (".f90", ".f", ".F90", ".f95"), "mlir": (".mlir",),
    "triton": (".mlir",), "tint": (".wgsl",), "naga": (".wgsl",),
    "ruby": (".rb",), "typescript": (".ts", ".tsx", ".mts", ".cts"),
    "r": (".R", ".r"), "julia": (".jl",), "cuda": (".cu", ".cuh"),
    "lean": (".lean",), "mojo": (".mojo",), "xla": (".hlo", ".hlotxt"),
    "tvm": (".py",),
    "wabt": (".wat",), "wasmedge": (".wat",), "wamr": (".wat",),
    "openjdk": (".java",), "dotnet": (".cs",), "kotlin": (".kt",),
}

PROJECT_FAMILY = {p: fam for fam, f in FAMILIES.items() for p in f.projects}
FAMILY_LANG = {fam: f.lang for fam, f in FAMILIES.items()}
AUTO_FAMILIES = tuple(fam for fam, f in FAMILIES.items() if f.auto)

# Display names for seed languages that are not a family's own `lang`.
_LANG_DISPLAY = {f.lang: f.display for f in FAMILIES.values()}
_LANG_DISPLAY.update({
    "cpp": "C++", "objc": "Objective-C", "objcpp": "Objective-C++",
    "phpt": "PHP",
})


def project_to_family(project: str) -> str:
    """The language family a project consumes.

    Accepts a project, a family or a translations key, because --target
    may name any of them: `xla`, `hlo` and `hlo` again all mean the same."""
    p = (project or "").lower()
    if p in PROJECT_FAMILY:
        return PROJECT_FAMILY[p]
    if p in FAMILIES:
        return p
    for fam, lang in FAMILY_LANG.items():
        if lang == p:
            return fam
    if p in LANGUAGE_FAMILY:
        return LANGUAGE_FAMILY[p]
    return p


def project_to_lang(project: str) -> str:
    """The translations key for this project, family or language."""
    fam = project_to_family(project)
    return FAMILY_LANG.get(fam, fam)


def display_name(lang: str) -> str:
    """What to call a language in a prompt: "MLIR", not "Mlir"."""
    key = (lang or "").lower()
    if key in _LANG_DISPLAY:
        return _LANG_DISPLAY[key]
    return _LANG_DISPLAY.get(project_to_lang(key), (lang or "").capitalize())


def check_projects(root: str) -> list:
    """Adapters under <root>/projects that this table does not cover."""
    pdir = os.path.join(root, "projects")
    if not os.path.isdir(pdir):
        return []
    return sorted(
        d for d in os.listdir(pdir)
        if os.path.isdir(os.path.join(pdir, d))
        and not d.startswith((".", "_")) and d not in PROJECT_FAMILY)


def family_to_project(family: str) -> str:
    """A project whose config.yaml can supply settings for this family.

    A family is not a project: the fortran family is served by `flang` and
    `lfortran`, wgsl by `tint` and `naga`, and there is no projects/fortran
    to load a config from. Auto mode picks a family, so it has to come back
    to a real directory here or every target but mlir — which happens to
    share its name with a project — fails to start."""
    # Absolute, via _REPO_ROOT: this is called before the chdir below, and
    # the tool is normally run from inside corpus/, where a relative
    # "projects/..." does not exist. Resolving it relatively made every
    # family fall through to its own name and fail to load a config.
    members = [p for p, f in PROJECT_FAMILY.items() if f == family]
    for name in members:
        if (_REPO_ROOT / "projects" / name / "config.yaml").exists():
            return name
    for name in members:                       # exists but has no config
        if (_REPO_ROOT / "projects" / name).is_dir():
            return name
    return family


# Kept only so an existing translations JSON stays readable.
LANG_MAP = dict(PROJECT_FAMILY)


# ===========================================================================
# Configuration
# ===========================================================================

# Translation is a corpus-level job, not a per-project one: a single run
# fills whichever language is short of seeds, drawing sources from every
# other language, so the model does not depend on which project owns the
# target. These are the defaults; corpus/config.yaml overrides them key by
# key. No credential is ever set here.
DEFAULT_CONFIG = {
    "llm": {
        # gemini | openai | deepseek | vllm | ollama. vllm and ollama are
        # local: point api_base at the server instead of setting a key.
        "provider": "openai",
        "model": "gpt-5.4-mini",
        # Empty: LLM_API_KEY from the environment.
        "api_key": "",
        # Defaults per provider: openai https://api.openai.com/v1,
        # deepseek https://api.deepseek.com, ollama http://localhost:11434,
        # vllm http://localhost:8000/v1.
        "api_base": "",
        # Seconds. Raise it for a local model.
        "timeout": 30,
    },
    # Defaults for translate-llm, overridden by the command line.
    "translation": {
        # Parallel in-flight requests. 16-32 for a hosted API, whose limit
        # is the account's rate limit; 2-4 for a local model, which is its
        # own bottleneck.
        "concurrency": 16,
        # Seeds per --auto round. Each round re-picks the neediest family.
        "limit": 500,
        # Families --auto never picks; --exclude adds to this. A project or
        # translation key works too (`xla` and `hlo` both mean hlo).
        "exclude": [],
        # A transient failure (429, 5xx, a dropped connection) is retried
        # this many times with exponential backoff shared by all workers;
        # a server-sent Retry-After wins over the computed delay.
        "max_retries": 4,
        "backoff_base": 2.0,
        # Seconds between progress lines.
        "report_every": 15,
        # Stop once this many tokens have been spent (0: no limit), counted
        # from the provider's own usage field. Per run, unless
        # token_budget_persist shares a daily count through
        # corpus/.token_budget.json.
        "token_budget": 0,
        "token_budget_persist": False,
    },
    # --claude-batch: Claude through the Message Batches API.
    "claude": {
        "model": "claude-sonnet-5",
        # Hard cap in US dollars across all runs (spend is kept in
        # corpus/.claude_spend.json). Must be set to run.
        "budget_usd": 0,
        # Requests per batch.
        "per_round": 2000,
        # Output ceiling per request, thinking included.
        "max_tokens": 8000,
        # low | medium | high | xhigh | max; unset is the API default.
        "effort": None,
        "poll_seconds": 60,
    },
}


CORPUS_CONFIG = CORPUS_DIR / "config.yaml"


def load_corpus_config():
    """DEFAULT_CONFIG with corpus/config.yaml laid over it, section by
    section. A key left empty in the file keeps the default."""
    cfg = {k: dict(v) for k, v in DEFAULT_CONFIG.items()}
    if not CORPUS_CONFIG.exists():
        return cfg
    try:
        import yaml
        with open(CORPUS_CONFIG, encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
    except Exception as e:
        print(f"  warning: could not read {CORPUS_CONFIG}: {e}", file=sys.stderr)
        return cfg
    for section, values in user.items():
        if isinstance(values, dict):
            cfg.setdefault(section, {}).update(
                {k: v for k, v in values.items() if v not in ("", None)})
        else:
            cfg[section] = values
    return cfg


def merge_corpus_config(config: dict) -> dict:
    """The project config with the corpus-level LLM and translation
    settings attached. The project config still supplies the driver (for
    --refine) and the fallback concurrency."""
    corpus_cfg = load_corpus_config()
    merged = dict(config)
    merged["llm"] = dict(corpus_cfg["llm"])
    shown = {k: ("***" if k == "api_key" and v else v)
             for k, v in merged["llm"].items() if v not in ("", None)}
    print(f"  LLM: {shown}")
    merged["_corpus_translation"] = corpus_cfg.get("translation") or {}
    return merged


# ===========================================================================
# LLM client
# ===========================================================================

def _requests():
    try:
        import requests
    except ImportError:
        sys.exit("The requests package is missing: pip install requests")
    return requests


try:
    from openai import OpenAI
    HAS_OPENAI_LIB = True
except ImportError:
    HAS_OPENAI_LIB = False

def translate_prompt(code, source_lang, target_lang, previous_error=None):
    """The translation prompt, as text. Shared with run_claude_batch(),
    which submits it through the Message Batches API instead of _call_api."""
    prompt = (
        f"You are porting a bug-triggering test from {source_lang} to {target_lang}.\n"
        "Goal: transplant the *bug pattern* — the specific operation, edge case, or "
        "language-runtime interaction that makes this test interesting — into idiomatic "
        f"{target_lang}, rather than doing a literal line-by-line translation.\n\n"
        "Rules:\n"
        f"1. Identify the core bug pattern (e.g. integer overflow, type coercion, "
        "memory aliasing, JIT deopt trigger, boundary condition) and re-express it "
        f"using {target_lang} constructs that exercise the same class of behavior.\n"
        f"2. Use only {target_lang} standard library; remove any imports or APIs that "
        "have no equivalent.\n"
        "3. Produce a complete, self-contained, runnable script with a main entry point.\n"
        "4. Remove all assertions and test-framework calls — the script should simply "
        "execute the pattern and terminate without errors under a correct implementation.\n"
        "5. If a language feature has no direct analogue, choose the closest equivalent "
        "that stresses the same runtime subsystem.\n"
        f"6. Output ONLY the raw {target_lang} code — no markdown, no explanation, "
        "no comments about the translation.\n\n"
        f"7. If translate to CPython, avoid using `ctypes` or any FFI that would make the test unsuitable for fuzzing.\n\n"
        f"8. Last but not least, ensure the translated code is as concise as possible. "
        "Don't use function calls if not necessary, and prefer sequential code and linear control flow.\n\n"
        f"Source ({source_lang}):\n{code}"
    )

    if previous_error:
        prompt += f"\n\nThe previous translation failed validation with the following error:\n{previous_error}\nPlease fix the code to resolve this error."
    return prompt


class LLMGenerator:
    def __init__(self, config):
        self.config = config
        self.project_name = config.get("project_name", "unknown")

        # Configuration defaults
        llm_config = config.get("llm", {})
        self.provider = llm_config.get("provider", "gemini")  # Options: 'gemini', 'vllm', 'openai', 'ollama', 'deepseek'
        self.model = llm_config.get("model", "gemini-2.5-flash-preview-09-2025")
        self.api_key = llm_config.get("api_key") or os.environ.get("LLM_API_KEY", "")

        # Set default API base depending on provider
        if self.provider == "ollama":
            default_base = "http://localhost:11434"
        elif self.provider == "openai":
            default_base = "https://api.openai.com/v1"
        elif self.provider == "deepseek":
            default_base = "https://api.deepseek.com"
        else:
            default_base = "http://localhost:8000/v1"

        self.api_base = llm_config.get("api_base") or default_base
        self.timeout = llm_config.get("timeout", 60) # Increased timeout for reasoning models

        # Initialize OpenAI Client if applicable (DeepSeek is OpenAI API-compatible)
        # The last transport-level failure, so a caller can tell a rate
        # limit apart from a malformed request. Every _call_* below returns
        # None on failure, which on its own says nothing about whether
        # retrying would help.
        self.last_error = None
        self.last_status = None
        # Token usage of the last call, taken from the provider's own
        # accounting rather than estimated: a daily quota is counted by the
        # provider, so anything we compute ourselves would drift from the
        # number that actually matters.
        self.last_usage = None

        self.openai_client = None
        if self.provider in ("openai", "deepseek"):
            if HAS_OPENAI_LIB and self.api_key:
                try:
                    self.openai_client = OpenAI(api_key=self.api_key, base_url=self.api_base)
                except Exception as e:
                    logger.error(f"Failed to initialize OpenAI client: {e}")
            elif not HAS_OPENAI_LIB:
                logger.warning(f"{self.provider} provider selected but 'openai' library not found. Falling back to requests.")

    def _record_usage(self, data):
        """Pull token counts out of a response, whatever shape it has."""
        u = None
        if data is None:
            u = None
        elif isinstance(data, dict):
            u = data.get("usage") or data.get("usageMetadata")
        else:
            u = getattr(data, "usage", None)
        if u is None:
            self.last_usage = None
            return
        get = (u.get if isinstance(u, dict) else lambda k, d=0: getattr(u, k, d))
        prompt = (get("prompt_tokens", 0) or get("promptTokenCount", 0) or 0)
        completion = (get("completion_tokens", 0) or get("candidatesTokenCount", 0) or 0)
        total = (get("total_tokens", 0) or get("totalTokenCount", 0) or 0)
        self.last_usage = {
            "prompt": int(prompt or 0),
            "completion": int(completion or 0),
            "total": int(total or 0) or int(prompt or 0) + int(completion or 0),
        }

    def _record_error(self, exc):
        """Remember what went wrong, and the HTTP status when there is one.

        Providers surface a status in three different places depending on
        the client: a `requests` HTTPError carries `response.status_code`,
        the openai library raises objects with `status_code`, and some
        wrappers only put the number in the message."""
        self.last_error = exc
        status = None
        resp = getattr(exc, "response", None)
        if resp is not None:
            status = getattr(resp, "status_code", None)
        if status is None:
            status = getattr(exc, "status_code", None)
        if status is None:
            m = re.search(r"\b(4\d\d|5\d\d)\b", str(exc))
            if m:
                status = int(m.group(1))
        self.last_status = status
        # Honour Retry-After when the server sends one.
        self.retry_after = None
        if resp is not None:
            try:
                ra = resp.headers.get("Retry-After")
                if ra:
                    self.retry_after = float(ra)
            except Exception:
                pass

    def _clean_response(self, text):
        """
        Removes Markdown code blocks if present.
        """
        tick = "`"
        pattern = tick * 3 + r"(?:\w+)?\n(.*?)" + tick * 3

        match = re.search(pattern, text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return text.strip()

    def _call_gemini(self, prompt):
        if not self.api_key:
            logger.warning("Gemini API Key missing.")
            return None

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"

        payload = {
            "contents": [{
                "parts": [{"text": prompt}]
            }],
            "generationConfig": {
                "temperature": 0.9,
                "maxOutputTokens": 4096
            }
        }

        try:
            response = _requests().post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            self._record_usage(data)

            candidates = data.get("candidates", [])
            if not candidates:
                return None

            raw_text = candidates[0].get("content", {}).get("parts", [])[0].get("text", "")
            return raw_text

        except Exception as e:
            self._record_error(e)
            logger.error(f"Gemini API Error: {e}")
            return None

    def _call_vllm(self, prompt):
        """
        Adapter for vLLM or OpenAI-compatible local APIs.
        """
        url = f"{self.api_base.rstrip('/')}/chat/completions"

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key if self.api_key else 'EMPTY'}"
        }

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.9,
            "max_tokens": 4096
        }

        try:
            response = _requests().post(url, headers=headers, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            self._record_usage(data)

            choices = data.get("choices", [])
            if not choices:
                return None

            raw_text = choices[0].get("message", {}).get("content", "")
            return raw_text

        except Exception as e:
            self._record_error(e)
            logger.error(f"vLLM API Error: {e}")
            return None

    def _call_ollama(self, prompt):
        url = f"{self.api_base.rstrip('/')}/api/generate"

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.9,
                "num_predict": 4096
            }
        }

        try:
            response = _requests().post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            self._record_usage(data)
            return data.get("response", "")

        except Exception as e:
            self._record_error(e)
            logger.error(f"Ollama API Error: {e}")
            return None

    def _call_openai(self, prompt):
        """
        Adapter for official OpenAI API, and any OpenAI-compatible API
        (e.g. DeepSeek) reachable via the 'openai' provider name.
        Handles O-series reasoning models (o1, o3) which have specific constraints.
        """
        provider_label = self.provider.capitalize()
        if not self.api_key:
            logger.error(f"{provider_label} API Key is missing. Please set LLM_API_KEY environment variable.")
            return None

        # Prefer using the official library if available
        if self.openai_client:
            # o-series reasoning models (o1, o1-mini, o3, o3-mini, o4-mini, …)
            is_reasoning = bool(re.match(r"^o\d", self.model)) or self.model == "deepseek-reasoner"

            kwargs = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}]
            }

            if is_reasoning:
                # Reasoning models use max_completion_tokens and generally do not support temperature
                kwargs["max_completion_tokens"] = 8096
            else:
                kwargs["temperature"] = 0.5
                # kwargs["max_tokens"] = 4096

            try:
                response = self.openai_client.chat.completions.create(**kwargs)
                self._record_usage(response)
                return response.choices[0].message.content
            except Exception as e:
                self._record_error(e)
                logger.error(f"{provider_label} API Error (Library): {e}")
                return None

        # Fallback to manual requests if library is missing
        url = f"{self.api_base.rstrip('/')}/chat/completions"

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        is_reasoning = bool(re.match(r"^o\d", self.model)) or self.model == "deepseek-reasoner"

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }

        if is_reasoning:
            payload["max_completion_tokens"] = 8096
        else:
            payload["temperature"] = 0.9
            payload["max_tokens"] = 4096

        try:
            response = _requests().post(url, headers=headers, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            self._record_usage(data)

            choices = data.get("choices", [])
            if not choices:
                return None

            raw_text = choices[0].get("message", {}).get("content", "")
            return raw_text

        except Exception as e:
            self._record_error(e)
            logger.error(f"{provider_label} API Error (Requests): {e}")
            return None

    def _call_api(self, prompt):
        if self.provider == "gemini":
            raw_text = self._call_gemini(prompt)
        elif self.provider == "vllm":
            raw_text = self._call_vllm(prompt)
        elif self.provider == "ollama":
            raw_text = self._call_ollama(prompt)
        elif self.provider in ("openai", "deepseek"):
            raw_text = self._call_openai(prompt)
        else:
            logger.error(f"Unknown LLM provider: {self.provider}")
            return None

        if raw_text:
            return self._clean_response(raw_text)
        return None

    def refine(self, code: str, lang: str, avoid: list[str], extra_constraints: str = "") -> "str | None":
        """
        Rewrite *code* in *lang* to avoid specific patterns (e.g. 'ctypes')
        while preserving the original bug / behaviour pattern.

        Parameters
        ----------
        code              : existing (bad) translation to rewrite
        lang              : target language (e.g. "Python")
        avoid             : list of module/API names the output must not use
        extra_constraints : any additional free-text instruction appended to the prompt
        """
        avoid_str = ", ".join(f"`{a}`" for a in avoid)
        prompt = (
            f"You are refining a {lang} fuzzing seed that currently uses {avoid_str}.\n"
            f"These APIs are unsuitable for fuzzing the {lang} runtime and must be removed.\n\n"
            "Task: rewrite the program so that it:\n"
            f"1. Does NOT import or call any of: {avoid_str}.\n"
            "2. Preserves the *same bug pattern* — the specific runtime operation, "
            "edge case, or boundary condition that makes this test interesting — "
            f"using only the {lang} standard library.\n"
            "3. Is a complete, self-contained, runnable script.\n"
            "4. Contains no assertions, test-framework calls, or print statements "
            "that would cause it to exit non-zero on a correct implementation.\n"
            "5. Is as concise as possible; prefer sequential, linear code.\n"
        )
        if extra_constraints:
            prompt += f"\nAdditional constraints:\n{extra_constraints}\n"
        prompt += f"\nOutput ONLY the raw {lang} code — no markdown, no explanation.\n\n"
        prompt += f"Current code:\n{code}"

        refined = self._call_api(prompt)
        if translation_too_big(refined):
            return None
        return refined or None

    def translate(self, code, source_lang, target_lang, previous_error=None):
        """
        Translates code from source language to target language.
        """
        prompt = translate_prompt(code, source_lang, target_lang, previous_error)

        translated = self._call_api(prompt)
        if translation_too_big(translated):
            return None                     # degenerate; counted as a failure
        return translated or None


# ===========================================================================
# Token budget for a translation run
# ===========================================================================
#
# Counts per run by default, which is what a once-a-day schedule needs: the
# run stops before it has spent more than the allowance, and tomorrow's run
# starts from zero because the provider's counter has reset too.
#
# Pass persist=True to count against a shared daily total on disk instead.
# That is for running more than once a day — without it a second run of the
# day starts from zero while the provider's counter does not.
#
# Counts come from the provider's own `usage` field. Estimating from
# character counts would drift from the number the quota is actually measured
# against — and it is that number, not ours, that stops working at the limit.
# When a response carries no usage (some proxies strip it), the call is
# charged an estimate instead, so an unusable count never reads as free.
#
# Dates are UTC, which is when the common providers reset. Set
# FFL_BUDGET_TZ=local to count against local midnight instead.

TOKEN_BUDGET_PATH = str(CORPUS_DIR / ".token_budget.json")


# Rough fallback when a response carries no usage. Deliberately not
# generous: undercounting is what overruns a quota.
_CHARS_PER_TOKEN = 3.0


def _today():
    if os.environ.get("FFL_BUDGET_TZ") == "local":
        return datetime.date.today().isoformat()
    return datetime.datetime.now(datetime.timezone.utc).date().isoformat()


class TokenBudget:
    def __init__(self, limit, path=TOKEN_BUDGET_PATH, label="default",
                 persist=False):
        self.limit = int(limit or 0)
        self.path = path
        self.label = label
        self.persist = persist
        self._lock = threading.Lock()
        self._day = _today()
        self._used = self._load() if persist else 0
        self.session_used = 0
        self.estimated_calls = 0

    # -- persistence --------------------------------------------------
    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return 0
        if data.get("date") != self._day:
            return 0
        return int(data.get("buckets", {}).get(self.label, 0))

    def _save(self):
        if not self.persist:
            return
        data = {"date": self._day, "buckets": {}}
        try:
            with open(self.path, encoding="utf-8") as f:
                existing = json.load(f)
            if existing.get("date") == self._day:
                data["buckets"] = existing.get("buckets", {})
        except (OSError, ValueError):
            pass
        data["buckets"][self.label] = self._used
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, self.path)

    # -- accounting ---------------------------------------------------
    def charge(self, usage, prompt_chars=0, completion_chars=0):
        """Record one call. Returns the tokens charged."""
        if usage and usage.get("total"):
            tokens = int(usage["total"])
        else:
            tokens = int((prompt_chars + completion_chars) / _CHARS_PER_TOKEN) + 1
            self.estimated_calls += 1
        with self._lock:
            self._rollover_locked()
            self._used += tokens
            self.session_used += tokens
            self._save()
        return tokens

    def _rollover_locked(self):
        if not self.persist:
            return
        day = _today()
        if day != self._day:
            self._day = day
            self._used = 0

    @property
    def used(self):
        with self._lock:
            self._rollover_locked()
            return self._used

    @property
    def remaining(self):
        return max(0, self.limit - self.used) if self.limit else None

    def exhausted(self):
        return bool(self.limit) and self.used >= self.limit

    def describe(self):
        if not self.limit:
            return f"{self.used:,} tokens used (no limit set)"
        pct = self.used / self.limit * 100
        est = (f", {self.estimated_calls} calls estimated"
               if self.estimated_calls else "")
        scope = "today" if self.persist else "this run"
        return (f"{self.used:,}/{self.limit:,} tokens {scope} ({pct:.1f}%), "
                f"{self.remaining:,} left{est}")


# ===========================================================================
# Choosing what to translate, and into what
# ===========================================================================
#
# Two decisions, both of which used to be the caller's problem:
#
#   which target   The family with the fewest seeds it can actually run,
#                  counting native seeds and translations already made. There
#                  is little value in a 60000th C seed and a great deal in a
#                  800th MLIR one.
#
#   which sources  Not "the shortest 4000", which is how ORDER BY length ends
#                  up selecting four thousand variations of the same loop.
#                  Candidates are filtered for whether they *can* become the
#                  target language at all, then sampled round-robin across
#                  source language and program shape so the translated set is
#                  as varied as the corpus it came from.

# Features a target language cannot express, matched against the *source*.
#
# A seed is not a good candidate merely because it is short. Translating a
# C program that opens a file into WGSL cannot succeed: WGSL is a shader
# language with no host, no allocation and no strings. Filtering these out
# before spending a call is worth more than any amount of prompt tuning,
# because no prompt makes them translatable.
HOSTILE = {
    "wgsl": [
        r"\b(fopen|fclose|fread|fwrite|printf|puts|scanf|open|read|write)\b",
        r"\b(malloc|calloc|realloc|free|new|delete)\b",
        r"\b(pthread|thread|async|await|spawn)\b",
        r"\b(goto|setjmp|longjmp|throw|catch|panic|recover)\b",
        r"#include\s*<", r"\bimport\b", r"\brequire\b",
        r'"[^"]{16,}"',                       # long string literals
    ],
    "mlir": [
        r"\b(fopen|printf|scanf|malloc|free|pthread)\b",
        r"\b(class|template|trait|interface)\b",
        r"\b(try|catch|throw|panic)\b",
    ],
    "fortran": [
        r"\b(pthread|async|await|goroutine)\b",
        r"\b(template|typename|constexpr)\b",
        r"\b(malloc|free)\b",
    ],
    "haskell": [
        r"\b(pthread|volatile|goto|longjmp)\b",
        r"\b(malloc|free|memcpy)\b",
    ],
    "lean": [
        r"\b(pthread|volatile|goto|longjmp)\b",
        r"\b(malloc|free|memcpy)\b",
    ],
    # HLO and TVMScript are tensor IRs, closer to WGSL than to MLIR's
    # general dialects: a computation over arrays, with no host, no I/O,
    # no strings and no objects to carry a source program's bug over in.
    "hlo": [
        r"\b(fopen|printf|puts|scanf|print|echo|console\.log|malloc|free)\b",
        r"\b(class|template|trait|interface|struct)\b",
        r"\b(try|catch|throw|panic|goto|longjmp|async|await|pthread)\b",
        r'"[^"]{16,}"',
    ],
    # WebAssembly has no strings, objects, I/O or threads-as-library: a
    # source program built around those has nothing to carry over.
    "wat": [
        r"\b(fopen|printf|puts|scanf|print|echo|console\.log)\b",
        r"\b(class|template|trait|interface|async|await)\b",
        r'"[^"]{24,}"',
    ],
    "tvmscript": [
        r"\b(fopen|printf|puts|scanf|echo|console\.log|malloc|free)\b",
        r"\b(template|trait|interface)\b",
        r"\b(try|catch|throw|panic|goto|longjmp|async|await|pthread)\b",
        r'"[^"]{16,}"',
    ],
}


_HOSTILE_RE = {k: [re.compile(p) for p in v] for k, v in HOSTILE.items()}


# A program has to be big enough to be a program and small enough to
# survive translation. Both ends matter: a 30-byte seed carries no
# behaviour to preserve, and a 1KB one is where translation starts dropping
# parts silently.
MIN_BYTES, MAX_BYTES = 80, 1024


# Coarse, language-agnostic shape. Round-robin over this spreads the
# selection across kinds of program rather than kinds of syntax.
_SHAPE = [
    ("loop",   re.compile(r"\b(for|while|loop|do)\b")),
    ("branch", re.compile(r"\b(if|switch|match|case|when)\b")),
    ("func",   re.compile(r"\b(fn|func|def|function|sub|subroutine|void|int)\s+\w+\s*\(")),
    ("array",  re.compile(r"[\[\]]|\bvec|\barray|\btensor")),
    ("struct", re.compile(r"\b(struct|class|record|type|data)\b")),
    ("float",  re.compile(r"\b\d+\.\d+|\b(float|double|real|f32|f64)\b")),
    ("recur",  re.compile(r"\brecurs|\bself\b")),
]


def shape_signature(program):
    head = program[:2000]
    bits = tuple(1 if rx.search(head) else 0 for _, rx in _SHAPE)
    size_bucket = min(4, len(program) // 256)
    return bits + (size_bucket,)


def effective_counts(conn):
    """Seeds each family can run: native plus translations already made."""
    counts = collections.Counter()
    for fam, n in conn.execute(
            "select family, count(*) from corpus "
            "where family is not null group by family"):
        counts[fam] += n
    lang_to_family = {v: k for k, v in FAMILY_LANG.items()}
    for (t,) in conn.execute("select translations from corpus where translations != '{}'"):
        try:
            d = json.loads(t)
        except Exception:
            continue
        for lang in d:
            fam = lang_to_family.get(lang)
            if fam:
                counts[fam] += 1
    for fam in FAMILY_LANG:
        counts.setdefault(fam, 0)
    return counts


def pick_target(conn, exclude=()):
    """The family most in need of seeds, among those --auto may fill.

    A family with no runnable adapter (sql) has the fewest seeds of all by
    construction, and would otherwise win every round."""
    counts = effective_counts(conn)
    ranked = sorted((n, f) for f, n in counts.items()
                    if f in AUTO_FAMILIES and f not in exclude)
    return (ranked[0][1], ranked[0][0]) if ranked else (None, 0)


def _viable(program, target_family):
    if not (MIN_BYTES <= len(program) <= MAX_BYTES):
        return False
    for rx in _HOSTILE_RE.get(target_family, ()):
        if rx.search(program):
            return False
    return True


def select_sources(conn, target_family, limit, seed=None):
    """Rows to translate into `target_family`, most varied first.

    Candidates are bucketed by (source language, program shape) and drawn
    round-robin, so 4000 selections span 4000 kinds of program rather than
    4000 spellings of one. Within a bucket the smaller program wins: it
    costs fewer output tokens and survives translation more often.
    """
    target_lang = FAMILY_LANG.get(target_family, target_family)
    rows = conn.execute(
        "select id, project, name, program, language, family from corpus "
        "where (family is null or family != ?) "
        "  and json_extract(translations, '$.' || ?) is null",
        (target_family, target_lang)).fetchall()

    buckets = collections.defaultdict(list)
    considered = rejected = 0
    for r in rows:
        considered += 1
        program = r["program"]
        if not _viable(program, target_family):
            rejected += 1
            continue
        buckets[(r["language"], shape_signature(program))].append(r)

    rng = random.Random(seed)
    for b in buckets.values():
        b.sort(key=lambda r: len(r["program"]))

    # Round-robin over buckets, shuffled so the order is not an artefact of
    # dictionary insertion.
    order = list(buckets)
    rng.shuffle(order)
    picked, i = [], 0
    while len(picked) < limit:
        progressed = False
        for key in order:
            b = buckets[key]
            if i < len(b):
                picked.append(b[i])
                progressed = True
                if len(picked) >= limit:
                    break
        if not progressed:
            break
        i += 1

    return picked, {
        "considered": considered,
        "rejected_unviable": rejected,
        "buckets": len(buckets),
        "selected": len(picked),
    }


# ===========================================================================
# Database
# ===========================================================================
def get_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS corpus (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            project      TEXT    NOT NULL,
            name         TEXT,
            program      TEXT    NOT NULL,
            translations TEXT    NOT NULL DEFAULT '{}'
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_project ON corpus(project)")
    conn.commit()
    return conn


def insert_program(conn: sqlite3.Connection, project: str, name: str, program: str) -> int:
    cur = conn.execute(
        "INSERT INTO corpus (project, name, program, translations) VALUES (?, ?, ?, ?)",
        (project, name, program, "{}"),
    )
    conn.commit()
    return cur.lastrowid


def program_exists(conn: sqlite3.Connection, project: str, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM corpus WHERE project = ? AND name = ?", (project, name)
    ).fetchone()
    return row is not None


def set_translation(conn: sqlite3.Connection, row_id: int, target_lang: str, code: str):
    row = conn.execute("SELECT translations FROM corpus WHERE id = ?", (row_id,)).fetchone()
    if row is None:
        raise ValueError(f"No corpus entry with id={row_id}")
    translations = json.loads(row["translations"])
    translations[target_lang] = code
    conn.execute(
        "UPDATE corpus SET translations = ? WHERE id = ?",
        (json.dumps(translations), row_id),
    )
    conn.commit()


def _has_column(conn: sqlite3.Connection, column: str) -> bool:
    return any(r[1] == column for r in conn.execute("PRAGMA table_info(corpus)"))


# ===========================================================================
# Building the corpus: rebuild, extend, import
# ===========================================================================

# Only the keys that still mean something once a seed is read outside the
# project that produced it. The rest — driver flags, jit/memory scores,
# pre-analysis results such as variables/dataflows — are specific to the
# originating adapter and are recomputed per target on migration; they stay
# in projects/<p>/corpus.db, which is what the fuzzer actually reads.
# Keeping them here cost 128 MB against 65 MB of actual programs.
# `filename` is omitted deliberately: it was byte-identical to the `name`
# column in all 124161 rows that carried it.
PORTABLE_KEYS = {"type", "extension", "line_count"}


def _trim(meta):
    if not meta:
        return None
    try:
        d = json.loads(meta)
    except Exception:
        return None
    kept = {k: v for k, v in d.items() if k in PORTABLE_KEYS}
    return json.dumps(kept, separators=(",", ":")) if kept else None


# 2048, not 1024. The cap exists because a long program is a poor seed,
# but 1KB was measured against the wrong languages: it dropped 61% of the
# Fortran corpus, where fixed-form declarations and `end program` boilerplate
# push a simple test past 1KB, while barely touching .phpt. 2KB keeps the
# intent and stops penalising the verbose languages.
REBUILD_MAX_BYTES = int(os.environ.get("FFL_MAX_SEED_BYTES", "2048"))

# A translation larger than this is dropped, not stored. Sources are capped
# at 2048 bytes (4096 for curated seeds), and translations above 8 KB were
# 16x their source at the median and three quarters degenerate: the same
# line repeated hundreds of times, or a few lines of 100 KB+ (measured
# 2026-12-16 over 193k translations; 666 of the 711 were MLIR). See
# `trim-translations`, which applies the same limit to stored ones.
MAX_TRANSLATION_BYTES = int(os.environ.get("FFL_MAX_TRANSLATION_BYTES", "8192"))


def translation_too_big(code):
    return code is not None and len(code.encode("utf-8", "replace")) > MAX_TRANSLATION_BYTES


def cmd_rebuild(args, conn=None):
    """Build corpus.db from scratch out of every projects/<p>/corpus.db.

    This discards every translation in the existing corpus — they live
    only there and cannot be regenerated from the project corpora — and
    every curated seed (metadata.seed_for and the curated_selection table;
    re-run tools/seedcov.py select to restore them), so it refuses to
    replace an existing file without --overwrite. `extend` is
    the additive alternative."""
    out = Path(args.db)
    if out.exists():
        if not args.overwrite:
            sys.exit(f"{out} exists; `rebuild` would discard its translations. "
                     "Use `extend` to add seeds, or pass --overwrite.")
        out.unlink()
    out.parent.mkdir(parents=True, exist_ok=True)
    max_bytes = args.max_bytes if args.max_bytes is not None else REBUILD_MAX_BYTES

    dst = sqlite3.connect(str(out))
    # Column names kept from the previous bug corpus so main.py's
    # `SELECT id, project, name, translations FROM corpus` still parses;
    # metadata is added to carry what the project seed DBs record.
    dst.execute("""
        CREATE TABLE corpus (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            project      TEXT NOT NULL,
            name         TEXT NOT NULL,
            program      TEXT NOT NULL,
            translations TEXT NOT NULL DEFAULT '{}',
            metadata     TEXT,
            UNIQUE(project, name)
        )
    """)
    dst.execute("CREATE INDEX idx_corpus_project ON corpus(project)")

    total = skipped_big = skipped_dup = skipped_empty = 0
    report = []
    for f in sorted(glob.glob(str(_REPO_ROOT / "projects" / "*" / "corpus.db"))):
        proj = os.path.basename(os.path.dirname(f))
        src = sqlite3.connect(f)
        kept = big = dup = empty = 0
        for ident, content, meta in src.execute(
                "SELECT identifier, content, metadata FROM seeds"):
            # Empty and whitespace-only files are not seeds. They come from
            # test-suite input fixtures — clang's Driver/Inputs/empty.cpp and
            # the like — that exist to be referenced, not compiled.
            if content is None or not content.strip():
                empty += 1
                continue
            if max_bytes and len(content) > max_bytes:
                big += 1
                continue
            try:
                dst.execute(
                    "INSERT INTO corpus (project, name, program, metadata) "
                    "VALUES (?,?,?,?)", (proj, ident, content, _trim(meta)))
                kept += 1
            except sqlite3.IntegrityError:
                dup += 1
        src.close()
        dst.commit()
        report.append((proj, kept, big, dup, empty))
        total += kept
        skipped_big += big
        skipped_dup += dup
        skipped_empty += empty

    dst.execute("VACUUM")
    dst.close()

    print(f"  {'project':<14}{'kept':>8}{'too big':>9}{'dup':>8}{'empty':>8}")
    for p, k, b, d, e in report:
        print(f"  {p:<14}{k:>8}{b:>9}{d:>8}{e:>8}")
    print(f"  {'total':<14}{total:>8}{skipped_big:>9}{skipped_dup:>8}{skipped_empty:>8}")
    print(f"  wrote {out}  {out.stat().st_size / 1048576:.1f} MB")
    print("next: add-language, then prune")


def cmd_extend(args, conn=None):
    """Add seeds from projects/<p>/corpus.db that the shared corpus does not have.

    Additive on purpose. Rebuilding with `rebuild` would be
    simpler, and would also discard every translation already paid for — those
    live only in corpus/corpus.db and cannot be regenerated from the project
    corpora. So this inserts what is missing and leaves everything else alone.

    The usual reason to run it is a change to the size cap: raising it from 1KB
    to 2KB brings back the band in between, which matters most for the verbose
    languages. 1KB dropped 61% of the Fortran corpus and almost none of the
    .phpt one.
    """

    conn = sqlite3.connect(str(args.db))
    have = {(p, n) for p, n in conn.execute("select project, name from corpus")}
    # Anything `prune` already rejected stays rejected. It is no
    # longer in `corpus`, so without this it looks new and comes straight
    # back, undoing the deduplication and leaving the next prune to remove
    # it a second time.
    try:
        have |= {(p, n) for p, n in conn.execute(
            "select project, name from pruned")}
    except sqlite3.OperationalError:
        pass                                  # never pruned
    before = conn.execute("select count(*) from corpus").fetchone()[0]
    kept_tr = conn.execute("select count(*) from corpus "
                           "where translations != '{}'").fetchone()[0]
    print("corpus: %d seeds, %d with translations" % (before, kept_tr))

    added = collections.Counter()
    rows = []
    for f in sorted(glob.glob(str(_REPO_ROOT / "projects" / "*" / "corpus.db"))):
        proj = os.path.basename(os.path.dirname(f))
        src = sqlite3.connect(f)
        for ident, content, meta in src.execute(
                "select identifier, content, metadata from seeds"):
            if not content or not content.strip():
                continue
            if not (args.min_bytes <= len(content) <= args.max_bytes):
                continue
            if (proj, ident) in have:
                continue
            rows.append((proj, ident, content, _trim(meta)))
            added[proj] += 1
        src.close()

    print("  %-14s %s" % ("project", "new"))
    for p, n in added.most_common():
        print("  %-14s %d" % (p, n))
    print("  total          %d  ->  %d seeds" % (len(rows), before + len(rows)))
    if args.dry_run:
        print("dry run: nothing written")
        return

    conn.executemany(
        "INSERT OR IGNORE INTO corpus (project, name, program, translations, "
        "metadata) VALUES (?,?,?,'{}',?)", rows)
    conn.commit()
    after = conn.execute("select count(*) from corpus").fetchone()[0]
    still = conn.execute("select count(*) from corpus "
                         "where translations != '{}'").fetchone()[0]
    conn.close()
    print("written: %d seeds (%d translations intact)" % (after, still))
    print("next: add-language, then prune")


def parse_js(path: Path) -> str | None:
    """Read a JavaScript test file as-is."""
    text = path.read_text(errors="replace").strip()
    return text if text else None


def parse_phpt(path: Path) -> str | None:
    """Extract the --FILE-- section from a .phpt test file."""
    text = path.read_text(errors="replace")
    in_file = False
    lines = []
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("--") and stripped.endswith("--"):
            section = stripped[2:-2]
            if section == "FILE":
                in_file = True
                continue
            elif in_file:
                break
        if in_file:
            lines.append(line)
    if not lines:
        return None
    return "".join(lines).strip()


_INFERREDBUGS_MAX_BYTES = 100_000  # skip files larger than 100 KB


def parse_inferredbugs(path: Path) -> str | None:
    """Read an InferredBugs file_before.txt as-is, skipping oversized files."""
    if path.stat().st_size > _INFERREDBUGS_MAX_BYTES:
        return None
    text = path.read_text(errors="replace").strip()
    return text if text else None


def parse_go(path: Path) -> str | None:
    """
    Read a Go compiler-test file from the Go issue corpus.

    Each file begins with a run-mode directive comment (e.g. ``// run``,
    ``// compile``, ``// errorcheck``).  Two categories are excluded:

    * ``// skip`` — explicitly marked as not applicable.
    * Directory-batch stubs — files whose only Go declaration is a bare
      ``package <name>`` with no functions, types, vars, or consts below it.
      These are partial pieces of multi-file ``compiledir``/``rundir`` tests
      and are not meaningful as standalone programs.

    Everything else (run, compile, errorcheck, build, …) is returned as-is;
    the content is already valid Go source.
    """
    text = path.read_text(errors="replace").strip()
    if not text:
        return None

    # Check first non-empty line for the run-mode directive.
    first_line = text.splitlines()[0].strip()
    # Skip directives that start with "// skip"
    if re.match(r"^//\s*skip\b", first_line, re.IGNORECASE):
        return None

    # Detect stub-only files: only a package declaration remains after
    # stripping comments and blank lines (no funcs, types, vars, consts).
    non_comment_lines = [
        l for l in text.splitlines()
        if l.strip() and not l.strip().startswith("//")
    ]
    if not non_comment_lines:
        return None
    # A stub has exactly one meaningful line: the package declaration.
    if len(non_comment_lines) == 1 and re.match(r"^package\s+\w+", non_comment_lines[0].strip()):
        return None

    return text


# Registry: project name -> (glob pattern, parser function)
PROJECT_PARSERS: dict[str, tuple[str, callable]] = {
    "php":               ("*.phpt",              parse_phpt),
    "v8":                ("**/*.js",              parse_js),
    "go":                ("*.go",                 parse_go),
    "inferredbugs-java": ("**/file_before.txt",   parse_inferredbugs),
    "inferredbugs-csharp": ("**/file_before.txt", parse_inferredbugs),
}


INFERREDBUGS_ROOT = CORPUS_DIR / "InferredBugs" / "inferredbugs"


def _parse_plain(path: Path) -> str | None:
    """Read a test file as-is: the default for a project with no parser."""
    if path.stat().st_size > _INFERREDBUGS_MAX_BYTES:
        return None
    text = path.read_text(errors="replace").strip()
    return text if text else None


def cmd_import(args, conn: sqlite3.Connection):
    project = args.project
    if project in PROJECT_PARSERS:
        glob_pattern, parser = PROJECT_PARSERS[project]
        patterns = [glob_pattern]
    elif project in PROJECT_EXTENSIONS:
        # Every adapter's seeds are plain source in its own language, so any
        # project in the language table can be imported by extension. The
        # usual route is still `--setup` filling projects/<p>/corpus.db and
        # `extend` merging it; this is for a test tree on disk.
        parser = _parse_plain
        patterns = [f"**/*{ext}" for ext in PROJECT_EXTENSIONS[project]]
    else:
        sys.exit(
            f"Unknown project '{project}'. Supported: "
            f"{', '.join(sorted(set(PROJECT_PARSERS) | set(PROJECT_EXTENSIONS)))}"
        )
    # Default source directory: corpus/<project>/tests for most projects,
    # but corpus/go/ for Go (files live directly in the project folder).
    if args.tests_dir:
        tests_dir = Path(args.tests_dir)
    elif project == "go":
        tests_dir = CORPUS_DIR / "go"
    elif project == "inferredbugs-java":
        tests_dir = INFERREDBUGS_ROOT / "java"
    elif project == "inferredbugs-csharp":
        tests_dir = INFERREDBUGS_ROOT / "csharp"
    else:
        tests_dir = CORPUS_DIR / project / "tests"
    if not tests_dir.exists():
        sys.exit(f"Tests directory not found: {tests_dir}")

    files = sorted({f for pat in patterns for f in tests_dir.glob(pat)
                    if f.is_file()})
    if not files:
        sys.exit(f"No files matching {', '.join(patterns)} in {tests_dir}")

    added = skipped = failed = 0
    for f in files:
        # Use relative path as name to avoid collisions in recursive globs
        try:
            name = str(f.relative_to(tests_dir))
        except ValueError:
            name = f.name
        if program_exists(conn, project, name):
            skipped += 1
            continue
        try:
            program = parser(f)
        except Exception as e:
            print(f"  WARN: failed to parse {name}: {e}", file=sys.stderr)
            failed += 1
            continue
        if program is None:
            print(f"  WARN: no program content in {name}", file=sys.stderr)
            failed += 1
            continue
        row_id = insert_program(conn, project, name, program)
        added += 1
        if args.verbose:
            print(f"  [{row_id}] {name}")

    print(f"Import complete: {added} added, {skipped} skipped (already exists), {failed} failed")
    if added:
        print("next: add-language, so the new seeds get a language")


# ===========================================================================
# Labelling each seed's language
# ===========================================================================
#
# Add a `language` column to corpus/corpus.db, so a seed can be found by what
# it is written in rather than by which project happened to contribute it.
#
# Why this matters more than it sounds: several projects consume the same
# language, and for those the corpus needs no translation at all — only a
# different query.
#
#     c/cpp   -> gcc, clang          javascript -> v8, spidermonkey, jsc
#     wgsl    -> tint, naga          fortran    -> flang, lfortran
#     mlir    -> mlir, triton
#
# The language is resolved from three sources, in decreasing order of trust:
#
#   1. metadata.type, when it names a real language. Reliable for 122608 of
#      the 134646 seeds.
#   2. the file extension, for the `bug_corpus` catch-all — 11219 seeds whose
#      type says nothing, but whose names end in .phpt/.js/.go.
#   3. content sniffing, for the 2755 that are named `.txt`. Their names are
#      no help either: `bug_corpus_9548_inferredbugs-csharp_...txt` contains
#      C, not C#, because it is a translation. Roughly half turn out to be
#      PHP and half C.
#
# Sniffing is the fallback and not the primary signal on purpose. Measured
# against the seeds whose type is trustworthy it agrees 84.5% of the time
# exactly, 92.1% treating c and cpp as one family — good enough to resolve an
# otherwise unlabelled seed, not good enough to overrule a real label.

# metadata.type values that are already a language.
TYPE_IS_LANGUAGE = set(LANGUAGE_FAMILY)


# metadata.type values that name a language under another name. tvm's
# parser labels its seeds "tvm"; they are TVMScript, and the extension
# (.py) would call them Python, which is what TVM's runner rejects.
TYPE_ALIAS = {"tvm": "tvmscript"}


EXT_TO_LANGUAGE = {
    ".c": "c", ".h": "c", ".i": "c",
    ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".ii": "cpp",
    ".m": "objc", ".mm": "objcpp",
    ".rs": "rust", ".py": "python", ".js": "javascript", ".mjs": "javascript",
    ".swift": "swift", ".go": "go", ".hs": "haskell", ".java": "java", ".cs": "csharp", ".kt": "kotlin",
    ".f90": "fortran", ".f95": "fortran", ".f": "fortran", ".cuf": "fortran",
    ".F90": "fortran", ".F95": "fortran", ".F": "fortran", ".CUF": "fortran",
    ".wgsl": "wgsl", ".mlir": "mlir", ".phpt": "phpt", ".php": "phpt",
    ".rb": "ruby",
    # .tsx is TypeScript too; .mts/.cts are its module variants.
    ".ts": "typescript", ".tsx": "typescript", ".mts": "typescript",
    ".cts": "typescript",
    # R is conventionally .R, but .r is equally valid and both occur.
    ".R": "r", ".r": "r",
    ".jl": "julia",
    ".cu": "cuda", ".cuh": "cuda",
    ".lean": "lean",
    ".mojo": "mojo", ".\U0001F525": "mojo",
    ".hlo": "hlo", ".hlotxt": "hlo",
    ".wat": "wat", ".wast": "wat",
}


# Ordered: the first pattern that fires wins, so the unmistakable markers
# come before the generic ones. Haskell precedes Fortran because
# `module Foo where` also matches a loose Fortran `module \w+`; Swift
# precedes Go because Go's `func \w+(` also matches Swift's `func`.
_RULES = [
    ("phpt",       [r"<\?php", r"^--FILE--", r"^--TEST--"]),
    # Narrow markers for the newer adapters, ahead of the C, C++ and Python
    # rules they would otherwise be mistaken for.
    ("tvmscript",  [r"@I\.ir_module\b", r"@T\.prim_func\b", r"@R\.function\b"]),
    ("hlo",        [r"(?m)^\s*HloModule\s", r"(?m)^\s*ENTRY\s+%?\w+"]),
    # Before mlir and the C rules: a WAT module is s-expressions with
    # `$`-names and dotted opcodes, which nothing else in the corpus is.
    ("wat",        [r"^\s*\(module\b", r"\(func\s+\$[\w.]+",
                    r"\b(i32|i64)\.(const|load|store|add)\b.*\n.*\b(local|global)\.(get|set)\b"]),
    ("cuda",       [r"\b__(global|device|shared)__\b", r"<<<[^>]*>>>"]),
    ("lean",       [r"(?m)^\s*(theorem|lemma)\s+\w+.*:=\s*by\b",
                    r"(?m)^\s*#(eval|check|print)\s",
                    r"(?m)^\s*import\s+(Lean|Mathlib|Std)\b"]),
    ("mlir",       [r"\b(func\.func|tt\.func|ttg\.|module\s+attributes|arith\.constant)\b"]),
    ("wgsl",       [r"@(compute|vertex|fragment|group|binding)\b",
                    r"\bvar<(storage|uniform|workgroup)"]),
    # These four sit before the generic rules but are deliberately narrow:
    # each fires only on a marker that no other language in the corpus has.
    # A first attempt used the obvious-looking patterns instead — Ruby's
    # `def`, TypeScript's `: string`, Julia's `function ... end` — and cost
    # 16 points of overall accuracy, because `def` is Python's too and a
    # generic call reads as a type annotation in Rust, C++ and Swift. The
    # sniffer is only the third fallback, behind metadata.type and the file
    # extension, so returning None costs almost nothing and a wrong answer
    # costs a mislabelled seed.
    ("ruby",       [r"(?m)^\s*require_relative\s+['\"]", r"(?m)^=begin\b",
                    r"\bdo\s*\|[\w,\s]*\|", r"(?m)^\s*puts\s+\S",
                    r"\battr_(accessor|reader|writer)\b",
                    # One (?m) for the whole pattern: a second one mid-
                    # expression is deprecated and becomes an error.
                    r"(?ms)^\s*(elsif|unless)\b.*?^\s*end\b",
                    r"\.each\s+do\b", r"\bnil\?"]),
    # `namespace` is C++'s too, and `type X = ...` is Rust's, so neither
    # can stand alone here.
    ("typescript", [r"(?m)^\s*(export\s+)?(interface|declare)\s+\w",
                    r"(?m)^\s*export\s+type\s+\w+\s*=",
                    r"\bas\s+const\b", r"\breadonly\s+\w+\s*:",
                    r"\?\s*:\s*(string|number|boolean)\b",
                    r":\s*(string|number|boolean)(\[\])?\s*[;,)=]"]),
    # `using Foo` only when it is not C++'s `using Foo = ...`.
    ("julia",      [r"(?m)^\s*using\s+[A-Z]\w*\s*$", r"(?m)^\s*macro\s+\w+",
                    r"\bmutable\s+struct\b", r"@(printf|assert|test|inbounds|views)\b",
                    r"::\s*(Int|Float|UInt)(8|16|32|64)\b",
                    r"(?m)^\s*abstract\s+type\b"]),
    # A bare `<-` is Haskell's do-notation bind as well, so R needs it in a
    # form Haskell does not produce.
    ("r",          [r"<-\s*function\s*\(", r"(?m)^\s*library\s*\(\w+\)",
                    r"<<-", r"(?m)^\s*\w+\s*<-\s*(c|list|data\.frame|matrix)\s*\("]),
    ("haskell",    [r"(?m)^\s*module\s+[A-Z][\w.]*\s+where", r"(?m)^\s*\w+\s*::\s",
                    r"\bdata\s+[A-Z]\w*\s*=", r"(?m)^\s*import\s+(Data|Control|System)\."]),
    ("fortran",    [r"(?im)^\s*implicit\s+none",
                    r"(?im)^\s*end\s+(program|subroutine|function|module)\b",
                    r"(?im)^\s*(program|subroutine)\s+\w+"]),
    ("swift",      [r"\bimport\s+(Swift|Foundation)\b", r"@main\b",
                    r"\bfunc\s+\w+\s*(<[^>]*>)?\s*\([^)]*\)\s*(->|throws|\{)"]),
    ("go",         [r"(?m)^\s*package\s+\w+", r":=",
                    r"\bfunc\s+\w+\s*\([^)]*\)\s*\w*\s*\{"]),
    ("rust",       [r"\bfn\s+main\s*\(", r"\blet\s+mut\b", r"#\[\w+", r"\bimpl\s+\w"]),
    ("python",     [r"(?m)^\s*def\s+\w+\s*\(.*\)\s*:", r"(?m)^\s*(import|from)\s+\w+",
                    r"(?m)^\s*print\s*\("]),
    ("javascript", [r"\b(function\s*\*?\s*\w*\s*\(|=>|var\s+\w+\s*=|let\s+\w+\s*=|const\s+\w+\s*=)",
                    r"\bconsole\.log\b"]),
    ("cpp",        [r"#include\s*<(iostream|vector|string|map)>", r"\bstd::",
                    r"\btemplate\s*<", r"\bclass\s+\w+\s*[:{]"]),
    ("c",          [r"#include\s*[<\"]", r"\bint\s+main\s*\(", r"\bprintf\s*\(",
                    r"(?m)^\s*#\s*(define|ifdef|ifndef|pragma|if)\b",
                    r"\b(typedef|struct|union|enum)\s+\w*\s*\{",
                    r"\b(void|int|char|float|double|unsigned|long|short)\s+\**\w+\s*\("]),
]


_COMPILED = [(lang, [re.compile(p) for p in pats]) for lang, pats in _RULES]


def sniff(src):
    if not src:
        return None
    head = src[:4000]
    for lang, pats in _COMPILED:
        if any(p.search(head) for p in pats):
            return lang
    return None


def resolve(name, program, meta):
    d = json.loads(meta) if meta else {}
    t = d.get("type")
    t = TYPE_ALIAS.get(t, t)
    if t in TYPE_IS_LANGUAGE:
        return t, "type"
    ext = d.get("extension")
    if not ext:
        m = re.search(r"(\.[A-Za-z0-9_+]+)$", name or "")
        ext = m.group(1) if m else ""
    if ext in EXT_TO_LANGUAGE:
        return EXT_TO_LANGUAGE[ext], "extension"
    guess = sniff(program)
    return (guess, "sniff") if guess else (None, "unknown")


def cmd_add_language(args, conn=None):
    """Add or refresh the `language` and `family` columns."""

    conn = sqlite3.connect(str(args.db))
    cols = {r[1] for r in conn.execute("PRAGMA table_info(corpus)")}
    rows = conn.execute("select id, name, program, metadata from corpus").fetchall()

    out, src_count, lang_count = [], collections.Counter(), collections.Counter()
    for i, name, program, meta in rows:
        lang, src = resolve(name, program, meta)
        out.append((lang, LANGUAGE_FAMILY.get(lang), i))
        src_count[src] += 1
        lang_count[lang] += 1

    print("corpus: %d seeds" % len(rows))
    print("  resolved from: " + ", ".join("%s=%d" % kv for kv in src_count.most_common()))
    print("  %-12s %8s" % ("language", "seeds"))
    for lang, n in lang_count.most_common():
        print("  %-12s %8d" % (lang, n))
    if args.dry_run:
        print("dry run: nothing written")
        return

    if "language" not in cols:
        conn.execute("ALTER TABLE corpus ADD COLUMN language TEXT")
    if "family" not in cols:
        conn.execute("ALTER TABLE corpus ADD COLUMN family TEXT")
    conn.executemany("UPDATE corpus SET language = ?, family = ? WHERE id = ?", out)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_corpus_language ON corpus(language)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_corpus_family ON corpus(family)")
    conn.commit()
    conn.close()
    print("written")


# ===========================================================================
# Pruning: shells and type-2 clones
# ===========================================================================
#
# Stage-0 pruning of the corpus — the deterministic half of seed
# deduplication. Two filters, both within a single language:
#
#   shells    seeds whose program is essentially absent once comments are
#             stripped. A large part of a compiler test suite is driver tests:
#             the file is a page of `RUN:`/`CHECK:` directives wrapping a
#             trivial program. The directives are what the suite tests; for a
#             seed corpus they are inert, because the fuzzer draws its own
#             flags. 1350 seeds have no tokens at all, 7821 have fewer than
#             MIN_TOKENS.
#
#   type-2    seeds that are identical once comments are stripped and local
#             names are renamed positionally — "Type-2 clones" in the clone
#             detection literature. This subsumes exact and whitespace-only
#             duplicates.
#
# Nothing here needs a model or a network, and the result is reproducible.
# Near-miss (Type-3) and semantically-equivalent (Type-4) clones are NOT
# handled here; they need adjudication that this file deliberately avoids.
#
# Two details decide whether the type-2 filter helps or quietly destroys
# coverage:
#
#   Reserved words are derived from the corpus, not hand-listed. A token
#   appearing in at least RESERVED_DF of a language's seeds is a keyword,
#   builtin or standard-library name; renaming it would conflate `int` with
#   `float`.
#
#   A name immediately followed by `(` is a callee and is never renamed.
#   Without this, `b = asinh(a)` and `b = ceiling(a)` normalise to the same
#   thing and one is discarded — but they exercise different intrinsic
#   lowering paths in flang and are not interchangeable seeds. Adding this
#   rule kept 6201 seeds that the first version of this script would have
#   deleted.
#
# Every removal is recorded in the `pruned` table with the seed that replaced
# it, so the decision can be audited or reversed without re-running.

MIN_TOKENS = 10


RESERVED_DF = 0.05


_BLOCK_C    = re.compile(r"/\*.*?\*/", re.S)


_LINE_SLASH = re.compile(r"//[^\n]*")


_LINE_HASH  = re.compile(r"(?m)(?<!\\)#[^\n]*")


_LINE_BANG  = re.compile(r"(?m)!.*$")


_LINE_DASH  = re.compile(r"--[^\n]*")


_BLOCK_HS   = re.compile(r"\{-.*?-\}", re.S)


# `#` is the C preprocessor, not a comment: stripping it would delete
# #include and #define, which is most of what a C test file says.
SLASH_LANGS = {"c", "cpp", "objc", "objcpp", "rust", "javascript", "swift",
               "go", "wgsl", "mlir", "typescript", "cuda", "hlo", "java", "csharp", "kotlin"}


# `#` to end of line. "tvm" is the type tvm's parser writes, for TVMScript.
HASH_LANGS = {"python", "r", "mojo", "tvm", "tvmscript"}


# `#` to end of line, but not Ruby's `#{...}` interpolation: treating that
# as a comment truncates the string and makes two unrelated programs
# normalise to the same thing, which is a wrong merge rather than a missed
# one.
_LINE_HASH_RB = re.compile(r"(?m)(?<!\\)#(?!\{)[^\n]*")


_BLOCK_RB = re.compile(r"(?ms)^=begin\b.*?^=end\b")


_BLOCK_JL = re.compile(r"#=.*?=#", re.S)


_BLOCK_LEAN = re.compile(r"/-.*?-/", re.S)


def strip_comments(src, lang):
    if lang in SLASH_LANGS:
        return _LINE_SLASH.sub(" ", _BLOCK_C.sub(" ", src))
    if lang in HASH_LANGS:
        return _LINE_HASH.sub(" ", src)
    if lang == "phpt":
        return _LINE_HASH.sub(" ", _LINE_SLASH.sub(" ", _BLOCK_C.sub(" ", src)))
    if lang == "fortran":
        return _LINE_BANG.sub(" ", src)
    if lang == "haskell":
        return _LINE_DASH.sub(" ", _BLOCK_HS.sub(" ", src))
    if lang == "ruby":
        return _LINE_HASH_RB.sub(" ", _BLOCK_RB.sub(" ", src))
    if lang == "julia":
        return _LINE_HASH.sub(" ", _BLOCK_JL.sub(" ", src))
    if lang == "lean":
        return _LINE_DASH.sub(" ", _BLOCK_LEAN.sub(" ", src))
    return src                      # unknown language: leave it alone


_TOK   = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+\.\d+|\d+|\"[^\"\n]*\"|'[^'\n]*'|[^\sA-Za-z_0-9]")


_IDENT = re.compile(r"^[A-Za-z_][A-Za-z_0-9]*$")


_NUM   = re.compile(r"^\d+(\.\d+)?$")


_STR   = re.compile(r"^[\"'].*[\"']$")


def tokenise(src):
    return _TOK.findall(src)


def build_reserved(all_tokens):
    df = collections.Counter()
    for tk in all_tokens:
        for t in set(tk):
            if _IDENT.match(t):
                df[t] += 1
    cut = max(2, int(len(all_tokens) * RESERVED_DF))
    return {t for t, c in df.items() if c >= cut}


def alpha_normalise(tk, reserved):
    out, seen = [], {}
    for i, t in enumerate(tk):
        if _IDENT.match(t):
            callee = i + 1 < len(tk) and tk[i + 1] == "("
            if t in reserved or callee:
                out.append(t)
            else:
                if t not in seen:
                    seen[t] = "V%d" % len(seen)
                out.append(seen[t])
        elif _NUM.match(t):
            out.append("N")
        elif _STR.match(t):
            out.append("S")
        else:
            out.append(t)
    return out


def _key(tokens):
    return hashlib.blake2b(" ".join(tokens).encode("utf8", "replace"),
                           digest_size=16).digest()


def cmd_trim_translations(args, conn=None):
    """Drop stored translations larger than --max-bytes; keep the rows."""
    limit = args.max_bytes
    conn = sqlite3.connect(str(args.db))
    rows = conn.execute("select id, project, translations from corpus "
                        "where translations != '{}'").fetchall()
    updates, by_lang, emptied, freed = [], Counter(), 0, 0
    for rid, project, tr in rows:
        t = json.loads(tr)
        big = [k for k, v in t.items()
               if v and len(v.encode("utf-8", "replace")) > limit]
        if not big:
            continue
        for k in big:
            by_lang[k] += 1
            freed += len(t.pop(k).encode("utf-8", "replace"))
        if not any(t.values()):
            emptied += 1
        updates.append((json.dumps(t), rid))
    n = sum(by_lang.values())
    print("translations over %d bytes: %d in %d rows, %.1f MB"
          % (limit, n, len(updates), freed / 1e6))
    for lang, c in by_lang.most_common():
        print("  %-12s %d" % (lang, c))
    print("rows left with no translation: %d" % emptied)
    if args.dry_run:
        print("dry run: nothing written")
        return
    conn.executemany("UPDATE corpus SET translations = ? WHERE id = ?", updates)
    conn.commit()
    conn.execute("VACUUM")
    conn.close()
    print("written")


def cmd_prune(args, conn=None):
    """Drop shells and type-2 clones; record each in the `pruned` table."""

    conn = sqlite3.connect(str(args.db))
    rows = conn.execute(
        "select id, project, name, program, metadata from corpus").fetchall()
    print("corpus: %d seeds" % len(rows))

    # A seed that already has a translation is never pruned. Translations
    # cost money and are not reproducible from the corpus, so discarding one
    # as a duplicate would throw away work that cannot be recovered by
    # re-running anything here. Such a seed is also kept as the survivor of
    # its group, so its duplicates still go.
    translated = {r[0] for r in conn.execute(
        "select id from corpus where translations is not null "
        "and translations != '{}'")}
    if translated:
        print("  protecting %d seeds that already have translations"
              % len(translated))
    # A curated seed (metadata.seed_for, set by tools/seedcov.py select) is
    # protected the same way: it was kept for the coverage it adds, and that
    # was measured on this exact program, not on whichever clone survives.
    curated = {r[0] for r in conn.execute(
        "select id from corpus where json_extract(metadata, '$.seed_for') "
        "is not null")} - translated
    if curated:
        print("  protecting %d curated seeds (metadata.seed_for)" % len(curated))
        translated |= curated

    # Grouped by (type, extension), not type alone. `type` has a catch-all
    # value — `bug_corpus` covers 11427 seeds that are actually .phpt, .js,
    # .txt and .go — and grouping on it alone let a PHP seed be discarded in
    # favour of a Go one. Pairing it with the extension makes a cross-language
    # merge impossible rather than unlikely; the cost is that .cc and .cpp are
    # treated separately, which only ever forgoes a merge.
    by_lang = collections.defaultdict(list)
    for i, p, n, prog, meta in rows:
        d = json.loads(meta) if meta else {}
        lang = d.get("type") or "?"
        ext = d.get("extension")
        if not ext:
            m = re.search(r"(\.[A-Za-z0-9_+]+)$", n)
            ext = m.group(1) if m else ""
        by_lang[(lang, ext)].append((i, p, n, prog))

    doomed = []                     # (id, reason, kept_project, kept_name)
    for lang, items in sorted(by_lang.items()):
        toks = [tokenise(strip_comments(prog, lang[0]))
                for _, _, _, prog in items]
        reserved = build_reserved(toks)

        best = {}                   # alpha key -> (len, project, name, id)
        alive = []
        for (i, p, n, prog), tk in zip(items, toks):
            if len(tk) < args.min_tokens and i not in translated:
                doomed.append((i, "shell", None, None))
                continue
            alive.append((i, p, n, prog, tk))

        # Keep the shortest program in each type-2 group: a smaller seed is
        # cheaper to run and to fuse, and reduces to the same thing anyway.
        # Sort key: a translated seed wins outright, then the shorter
        # program — smaller seeds are cheaper to run and to fuse.
        for i, p, n, prog, tk in alive:
            k = _key(alpha_normalise(tk, reserved))
            cand = (0 if i in translated else 1, len(prog), p, n, i)
            if k not in best or cand < best[k]:
                best[k] = cand
        for i, p, n, prog, tk in alive:
            if i in translated:
                continue
            k = _key(alpha_normalise(tk, reserved))
            if best[k][4] != i:
                doomed.append((i, "type-2", best[k][2], best[k][3]))

    by_reason = collections.Counter(r for _, r, _, _ in doomed)
    print("  shell  : %d" % by_reason["shell"])
    print("  type-2 : %d" % by_reason["type-2"])
    print("  total  : %d (%.1f%%) -> %d remain"
          % (len(doomed), len(doomed) / len(rows) * 100, len(rows) - len(doomed)))
    if args.dry_run:
        print("dry run: nothing written")
        return

    conn.execute("""
        CREATE TABLE IF NOT EXISTS pruned (
            project      TEXT NOT NULL,
            name         TEXT NOT NULL,
            reason       TEXT NOT NULL,
            kept_project TEXT,
            kept_name    TEXT
        )
    """)
    ident = {i: (p, n) for i, p, n, _, _ in rows}
    conn.executemany(
        "INSERT INTO pruned (project, name, reason, kept_project, kept_name) "
        "VALUES (?,?,?,?,?)",
        [(ident[i][0], ident[i][1], r, kp, kn) for i, r, kp, kn in doomed])
    conn.executemany("DELETE FROM corpus WHERE id = ?",
                     [(i,) for i, _, _, _ in doomed])
    conn.commit()
    conn.execute("VACUUM")
    left = conn.execute("select count(*) from corpus").fetchone()[0]
    conn.close()
    print("written: %d seeds remain, %.1f MB"
          % (left, os.path.getsize(args.db) / 1048576))


# ===========================================================================
# Translation
# ===========================================================================
def _source_lang(row) -> str:
    """The language a seed is written in.

    The `language` column when it exists, and only then the contributing
    project. `project` says where a seed came from, not what it is: 13.2% of
    the corpus disagrees with what project_to_lang would infer — 3782 seeds
    filed under `clang` are PHP, 3246 under `php` are JavaScript. Telling the
    model to "translate this C program" over a PHP body is a wasted call."""
    try:
        lang = row["language"]
    except (IndexError, KeyError):
        lang = None
    return lang or project_to_lang(row["project"])


# Statuses worth trying again. 429 is the rate limit; 5xx and a bare
# connection failure are the server's problem, not the request's. A 400 or
# 401 will fail identically however many times it is sent.
_RETRY_STATUS = {429, 500, 502, 503, 504, 408, 409, 529}


class _Backoff:
    """A cooldown shared by every worker thread.

    Rate limiting is a property of the account, not of one request, so one
    thread meeting a 429 has to slow all of them down. Backing off only the
    thread that was refused leaves the other N-1 hammering the endpoint,
    which is what turns a brief limit into a sustained one.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._until = 0.0
        self.hits = 0

    def wait(self):
        while True:
            with self._lock:
                remaining = self._until - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 2.0))

    def penalise(self, seconds):
        with self._lock:
            self.hits += 1
            self._until = max(self._until, time.monotonic() + seconds)


_BACKOFF = _Backoff()


# Set once per run by _run_auto. None means no accounting.
_BUDGET = None


class BudgetExhausted(Exception):
    """Raised to stop a run that has spent its token allowance."""


class _Progress:
    """Live progress for a translation batch.

    Reports on a timer rather than every N completions: at a few items per
    minute — which is what a serialising endpoint gives — a count-based
    report says nothing for ten minutes at a time. Every line is flushed,
    because stdout is a pipe whenever this is run under nohup and Python
    then buffers 8KB of it, which is more than a whole run produces.

    The rate shown is over a recent window, not since the start. A
    cumulative average hides exactly what one wants to see: that throughput
    has collapsed because requests are queueing behind each other.
    """

    WINDOW = 120.0          # seconds of history behind the "recent" rate

    def __init__(self, total, label, every=10.0):
        self.total = total
        self.label = label
        self.every = every
        self.start = time.monotonic()
        self.last_report = 0.0
        self.done = self.saved = self.failed = 0
        self.recent = collections.deque()      # completion timestamps
        self._lock = threading.Lock()

    def tick(self, saved):
        with self._lock:
            now = time.monotonic()
            self.done += 1
            if saved:
                self.saved += 1
            else:
                self.failed += 1
            self.recent.append(now)
            cutoff = now - self.WINDOW
            while self.recent and self.recent[0] < cutoff:
                self.recent.popleft()
            due = (now - self.last_report >= self.every) or self.done == self.total
            if due:
                self.last_report = now
                line = self._line(now)
            else:
                line = None
        if line:
            print(line, flush=True)

    def _line(self, now):
        elapsed = now - self.start
        span = min(elapsed, self.WINDOW) or 1e-9
        recent_rate = len(self.recent) / span * 60.0      # per minute
        overall = self.done / elapsed * 60.0 if elapsed else 0.0
        left = self.total - self.done
        if recent_rate > 0:
            eta = left / recent_rate
            eta_s = f"{eta:5.1f}m" if eta < 90 else f"{eta/60:5.1f}h"
        else:
            eta_s = "  n/a"
        rl = f" rate-limited={_BACKOFF.hits}" if _BACKOFF.hits else ""
        if _BUDGET is not None and _BUDGET.limit:
            rl += f" | tok {_BUDGET.used/1e6:.2f}M/{_BUDGET.limit/1e6:.1f}M"
        return (f"  [{self.label}] {self.done}/{self.total} "
                f"ok={self.saved} fail={self.failed}{rl} | "
                f"{recent_rate:5.1f}/min (avg {overall:4.1f}) | "
                f"elapsed {elapsed/60:5.1f}m eta {eta_s}")

    def final(self):
        elapsed = time.monotonic() - self.start
        rate = self.done / elapsed * 60.0 if elapsed else 0.0
        print(f"  [{self.label}] finished {self.done} in {elapsed/60:.1f}m "
              f"({rate:.1f}/min): {self.saved} saved, {self.failed} failed",
              flush=True)


def _translate_one(row_id: int, name: str, program: str, src_lang: str,
                   tgt_lang: str, config: dict) -> tuple[int, str | None]:
    """Worker: translate a single program. Returns (row_id, code | None).

    Retries transient failures. Without this, concurrency against a hosted
    API is self-defeating: the client returns None for every failure alike, so a
    rate-limited request was indistinguishable from a rejected one and the
    seed was dropped after a single attempt.
    """

    tr = config.get("_corpus_translation", {}) or {}
    attempts = int(tr.get("max_retries", 4))
    base = float(tr.get("backoff_base", 2.0))

    llm = LLMGenerator(config)
    for attempt in range(attempts):
        # Checked before the call, not after: the allowance has to stop the
        # next request, and a request already sent is already charged.
        if _BUDGET is not None and _BUDGET.exhausted():
            raise BudgetExhausted()
        _BACKOFF.wait()
        try:
            llm.last_error = llm.last_status = None
            llm.last_usage = None
            code = llm.translate(program, src_lang, tgt_lang)
            if _BUDGET is not None:
                out = code or ""
                _BUDGET.charge(getattr(llm, "last_usage", None),
                               prompt_chars=len(program) + 400,
                               completion_chars=len(out))
            if code:
                return row_id, code
        except Exception as e:                      # the client mostly swallows
            llm.last_error, llm.last_status = e, getattr(e, "status_code", None)

        status = getattr(llm, "last_status", None)
        err = getattr(llm, "last_error", None)
        transient = status in _RETRY_STATUS or (status is None and err is not None)
        if not transient or attempt == attempts - 1:
            if err:
                print(f"  WARN [{name}]: {status or ''} {err}", file=sys.stderr)
            return row_id, None

        # Respect Retry-After when the server sends one, else exponential
        # with jitter so the threads do not all resume together.
        delay = getattr(llm, "retry_after", None) or base ** attempt
        delay += random.uniform(0, delay * 0.25)
        if status == 429:
            _BACKOFF.penalise(delay)
        time.sleep(delay)
    return row_id, None


def _success_refine_one(row_id: int, name: str, program: str, src_lang: str,
                        current_code: str, tgt_lang: str,
                        config: dict) -> tuple[int, str | None, str]:
    """
    Worker: run current_code through the driver; if it fails, re-translate from
    program using the error output as context.
    Returns (row_id, new_code | None, status) where status is one of:
      "ok"       – translation already passes the driver (nothing to do)
      "improved" – was failing; LLM produced a new version
      "failed"   – was failing; LLM produced nothing
      "error"    – unexpected exception
    """
    try:
        from core.driver import get_driver
        from core.fusion import Seed

        driver = get_driver(config)
        result = driver.execute(Seed(content=current_code))

        if result.return_code == 0:
            return row_id, None, "ok"

        error_parts = [p.strip() for p in (result.stderr, result.stdout) if p and p.strip()]
        error_msg = "\n".join(error_parts)[:2000]

        llm = LLMGenerator(config)
        new_code = llm.translate(program, src_lang, tgt_lang, previous_error=error_msg)
        if new_code:
            return row_id, new_code, "improved"
        return row_id, None, "failed"
    except Exception as e:
        print(f"  WARN [{name}]: {e}", file=sys.stderr)
        return row_id, None, "error"


def _refine_one(row_id: int, name: str, code: str, lang: str,
                avoid: list[str], extra: str, config: dict) -> tuple[int, str | None]:
    """Worker: refine a single translation. Returns (row_id, refined_code | None)."""
    try:
        llm = LLMGenerator(config)
        refined = llm.refine(code, lang, avoid=avoid, extra_constraints=extra)
        if refined:
            return row_id, refined
    except Exception as e:
        print(f"  WARN [{name}]: {e}", file=sys.stderr)
    return row_id, None


def _auto_exclude(args) -> set:
    """Families --auto must not pick: --exclude plus translation.exclude.

    Accepts projects and translation keys as well as family names, so
    `xla` excludes the hlo family just as `hlo` does."""
    names = list((load_corpus_config().get("translation") or {}).get("exclude") or [])
    if getattr(args, "exclude", None):
        names += args.exclude.split(",")
    return {project_to_family(n.strip()) for n in names if n.strip()}


def _run_auto(conn, args, config, cfg_project):
    """Translate into whichever family needs seeds most, repeatedly.

    Each round re-picks the target, so the corpus levels up rather than
    pouring everything into one language: after MLIR passes Fortran, the
    next round goes to Fortran. Sources are chosen by
    select_sources(), which filters out seeds the target language
    cannot express and then spreads the selection across source languages
    and program shapes."""
    global _BUDGET
    conn.row_factory = sqlite3.Row
    _tr = config.get("_corpus_translation", {})
    per_round = args.limit or _tr.get("limit") or 500

    limit_tokens = args.token_budget or _tr.get("token_budget") or 0
    _BUDGET = TokenBudget(limit_tokens,
                          persist=bool(_tr.get("token_budget_persist", False)))
    if limit_tokens:
        print(f"  token budget: {_BUDGET.describe()}", flush=True)
    rounds = args.rounds or 1
    grand_saved = grand_failed = 0

    for rnd in range(1, rounds + 1):
        target_family, have = pick_target(conn, exclude=_auto_exclude(args))
        if target_family is None:
            print("No target family to fill.")
            break
        target_lang = FAMILY_LANG.get(target_family, target_family)
        # `config` was loaded once, from whichever project served the first
        # round's family, and is not reloaded as the target changes. That is
        # fine because everything translation uses — model, concurrency,
        # retries, token budget — comes from the corpus config; the project
        # config only supplies fallbacks for keys that file does not set.
        # Derive the round's seed rather than reusing one: with a fixed
        # seed every round draws the buckets in the same order, which only
        # differs at all because the previous round's output is filtered
        # out. Deriving keeps the run reproducible and the rounds distinct.
        round_seed = None if args.seed is None else args.seed * 1000 + rnd
        picked, stats = select_sources(conn, target_family, per_round,
                                       seed=round_seed)
        if not picked:
            print(f"Round {rnd}: nothing viable to translate into "
                  f"{target_family}.")
            break

        print(f"Round {rnd}/{rounds}: {target_family} has {have} seeds "
              f"(fewest) -> translating {len(picked)}")
        print(f"  candidates {stats['considered']}, "
              f"dropped as unviable {stats['rejected_unviable']}, "
              f"shape buckets {stats['buckets']}")
        if args.dry_run and rnd > 1:
            print("  (dry-run: later rounds would differ only by what the "
                  "earlier ones wrote; stopping)")
            break
        if args.dry_run:
            langs = Counter(r["language"] for r in picked)
            print("  sources: " + ", ".join(f"{k}={v}" for k, v in langs.most_common()))
            for r in picked[:5]:
                print(f"    [{r['id']}] {r['language']:10s} {r['name'][:52]}")
            print("  (dry-run - nothing translated)")
            continue

        concurrency = (args.concurrency or _tr.get("concurrency")
                       or config.get("execution", {}).get("concurrency", 4))
        prog = _Progress(len(picked), f"{target_lang} r{rnd}",
                         every=float(_tr.get("report_every", 10)))
        print(f"  concurrency={concurrency}", flush=True)
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futures = {
                ex.submit(_translate_one, r["id"], r["name"] or str(r["id"]),
                          r["program"], display_name(_source_lang(r)),
                          display_name(target_lang), config): r["id"]
                for r in picked
            }
            try:
                for fut in as_completed(futures):
                    try:
                        rid, code = fut.result()
                        if code:
                            set_translation(conn, rid, target_lang, code)
                            prog.tick(True)
                        else:
                            prog.tick(False)
                    except BudgetExhausted:
                        prog.tick(False)
                    except Exception as e:
                        print(f"  ERROR: {e}", file=sys.stderr, flush=True)
                        prog.tick(False)
            except KeyboardInterrupt:
                print("\nInterrupted.", flush=True)
                prog.final()
                break
        prog.final()
        if _BUDGET is not None and _BUDGET.limit:
            print(f"  {_BUDGET.describe()}", flush=True)
        saved, failed = prog.saved, prog.failed
        if _BUDGET is not None and _BUDGET.exhausted():
            print("  token budget spent — stopping.", flush=True)
            grand_saved += saved
            grand_failed += failed
            break
        grand_saved += saved
        grand_failed += failed

    if not args.dry_run:
        print(f"Done: {grand_saved} translations saved, {grand_failed} failed.")
        counts = effective_counts(conn)
        print("  seeds per family now:")
        for fam, n in sorted(counts.items(), key=lambda x: x[1]):
            print(f"    {fam:<12} {n}")


def cmd_translate_llm(args, conn: sqlite3.Connection):
    """
    Batch-translate corpus entries with an LLM (default), or refine existing
    translations to remove unsuitable patterns (--refine mode).

    Translate mode (default):
        Finds entries that have no translation yet for --target and translates them.

    Refine mode (--refine):
        Finds existing translations that match --filter, then re-prompts the LLM
        to rewrite them without the APIs listed in --avoid.
    """
    if getattr(args, "claude_batch", False):
        if not args.auto or args.target or args.refine:
            sys.exit("--claude-batch goes with --auto only (no --target/--refine)")
        conn.row_factory = sqlite3.Row
        run_claude_batch(conn, args, load_corpus_config()["claude"],
                         source_lang=_source_lang, display_name=display_name,
                         save_translation=lambda rid, lang, code:
                             set_translation(conn, rid, lang, code),
                         exclude=_auto_exclude(args))
        return
    if not args.target and not getattr(args, "auto", False):
        sys.exit("--target is required unless --auto is given")
    # In auto mode the target is chosen per round; --project still decides
    # whose config (driver, fallback concurrency) is used, defaulting to
    # the first neediest family.
    if getattr(args, "auto", False) and not args.target:
        conn.row_factory = sqlite3.Row
        fam, _ = pick_target(conn, exclude=_auto_exclude(args))
        args.target = FAMILY_LANG.get(fam, fam)
    target_lang = project_to_lang(args.target)
    # The config comes from a project directory, and --target may name a
    # family that has no directory of its own.
    cfg_project = args.project or family_to_project(project_to_family(args.target))

    try:
        from core.config_loader import load_project_config
        if not os.path.exists(os.path.join("projects", cfg_project, "config.yaml")):
            os.chdir(str(_REPO_ROOT))
        config = load_project_config(cfg_project)
    except FileNotFoundError as e:
        sys.exit(str(e))

    config = merge_corpus_config(config)
    _tr = config.get("_corpus_translation", {})
    concurrency = (args.concurrency or _tr.get("concurrency")
                   or config.get("execution", {}).get("concurrency", 4))
    source_clause = f"AND project = '{args.source}'" if args.source else ""

    # ------------------------------------------------------------------
    # REFINE MODE
    # ------------------------------------------------------------------
    if args.refine:
        # ---- Success-rate refine (no --filter / --avoid) ----
        if not args.filter and not args.avoid:
            rows = conn.execute(
                f"""
                SELECT id, project, name, program, language,
                       json_extract(translations, '$.{target_lang}') AS code
                FROM   corpus
                WHERE  json_extract(translations, '$.{target_lang}') IS NOT NULL
                       {source_clause}
                ORDER  BY id
                """
            ).fetchall()

            if not rows:
                print(f"No '{target_lang}' translations found. Nothing to do.")
                return

            total = len(rows)
            print(f"Success-rate refine: checking {total} '{target_lang}' translations "
                  f"with project '{cfg_project}''s driver")

            if args.dry_run:
                for r in rows:
                    print(f"  [{r['id']}] {r['name']}")
                print("(dry-run — no changes made)")
                return

            done = ok_count = improved = failed = 0

            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                future_map = {
                    executor.submit(
                        _success_refine_one,
                        r["id"], r["name"] or str(r["id"]),
                        r["program"],
                        display_name(_source_lang(r)),
                        r["code"],
                        display_name(target_lang),
                        config,
                    ): (r["id"], r["name"])
                    for r in rows
                }
                try:
                    for future in as_completed(future_map):
                        row_id, name = future_map[future]
                        done += 1
                        try:
                            rid, new_code, status = future.result()
                            if status == "ok":
                                ok_count += 1
                                if args.verbose:
                                    print(f"  [{rid}] {name} → already passing")
                            elif status == "improved":
                                set_translation(conn, rid, target_lang, new_code)
                                improved += 1
                                if args.verbose:
                                    print(f"  [{rid}] {name} → improved and saved")
                            else:
                                failed += 1
                                if args.verbose:
                                    print(f"  [{rid}] {name} → {status}", file=sys.stderr)
                        except Exception as e:
                            print(f"  ERROR [{name}]: {e}", file=sys.stderr)
                            failed += 1

                        if done % 20 == 0 or done == total:
                            print(f"  Progress: {done}/{total} "
                                  f"(ok={ok_count}, improved={improved}, failed={failed})")
                except KeyboardInterrupt:
                    print("\nInterrupted by user.")

            print(f"Done: {ok_count} already passing, {improved} improved and saved, "
                  f"{failed} failed out of {done} processed.")
            return

        # ---- Pattern-based refine (requires both --filter and --avoid) ----
        if not args.filter or not args.avoid:
            sys.exit("--refine requires both --filter PATTERN and --avoid NAMES")

        avoid_list = [a.strip() for a in args.avoid.split(",") if a.strip()]
        filter_pat = args.filter

        rows = conn.execute(
            f"""
            SELECT id, project, name,
                   json_extract(translations, '$.{target_lang}') AS code
            FROM   corpus
            WHERE  json_extract(translations, '$.{target_lang}') IS NOT NULL
                   {source_clause}
            ORDER  BY id
            """
        ).fetchall()

        bad_rows = [r for r in rows if filter_pat in (r["code"] or "")]

        if not bad_rows:
            print(f"No '{target_lang}' translations contain '{filter_pat}'. Nothing to do.")
            return

        print(f"Found {len(bad_rows)} translations containing '{filter_pat}'.")
        if args.dry_run:
            for r in bad_rows:
                print(f"  [{r['id']}] {r['name']}")
            print("(dry-run — no changes made)")
            return

        done = saved = failed = 0
        total = len(bad_rows)
        print(f"Refining {total} entries (avoid: {', '.join(avoid_list)})")

        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            future_map = {
                executor.submit(
                    _refine_one,
                    r["id"], r["name"] or str(r["id"]), r["code"],
                    display_name(target_lang), avoid_list, args.extra or "", config,
                ): (r["id"], r["name"])
                for r in bad_rows
            }
            try:
                for future in as_completed(future_map):
                    row_id, name = future_map[future]
                    done += 1
                    try:
                        rid, code = future.result()
                        if code:
                            still_bad = any(a in code for a in avoid_list)
                            if still_bad and not args.force:
                                print(f"  SKIP [{rid}] {name}: refined output still contains "
                                      f"banned pattern", file=sys.stderr)
                                failed += 1
                            else:
                                set_translation(conn, rid, target_lang, code)
                                saved += 1
                                if args.verbose:
                                    print(f"  [{rid}] {name} → refined")
                        else:
                            failed += 1
                    except Exception as e:
                        print(f"  ERROR [{name}]: {e}", file=sys.stderr)
                        failed += 1

                    if done % 20 == 0 or done == total:
                        print(f"  Progress: {done}/{total} (saved={saved}, failed={failed})")
            except KeyboardInterrupt:
                print("\nInterrupted by user.")

        print(f"Done: {saved} refined and saved, {failed} failed out of {done} processed.")
        return

    # ------------------------------------------------------------------
    # TRANSLATE MODE (default)
    # ------------------------------------------------------------------
    if getattr(args, "auto", False):
        return _run_auto(conn, args, config, cfg_project)

    force_clause = "" if args.force else f"AND json_extract(translations, '$.{target_lang}') IS NULL"

    # A seed already in the target family needs no translation — gcc and
    # clang read the same C, tint and naga the same WGSL. Without this the
    # C corpus gets "translated" into C: 59787 of 134646 seeds, 44% of every
    # run against a c/cpp target, spent producing what already exists.
    target_family = project_to_family(args.target)
    has_family = _has_column(conn, "family")
    family_clause = ""
    if has_family and not args.force:
        family_clause = f"AND (family IS NULL OR family != '{target_family}')"
    elif not has_family:
        print("  note: no `family` column — run `add-language` to skip "
              "seeds that are already in the target language", file=sys.stderr)

    limit_clause = f"LIMIT {args.limit}" if args.limit else ""
    rows = conn.execute(
        f"SELECT id, project, name, program"
        f"{', language' if _has_column(conn, 'language') else ''} "
        f"FROM corpus WHERE 1=1 {source_clause} {force_clause} {family_clause} "
        f"ORDER BY length(program) {limit_clause}"
    ).fetchall()

    if not rows:
        print(f"No entries to translate (target={target_lang}).")
        return

    total = len(rows)
    print(f"Translating {total} entries → {target_lang} "
          f"(family {target_family})")

    # --dry-run used to apply only to refine mode, so `--target X --dry-run`
    # quietly went ahead and spent tokens. Anything that costs money should
    # be inspectable first.
    if args.dry_run:
        for r in rows[:10]:
            lang = _source_lang(r)
            print(f"    [{r['id']}] {lang:10s} {(r['name'] or '')[:56]}")
        if total > 10:
            print(f"    ... and {total - 10} more")
        print("  (dry-run - nothing translated)")
        return

    done_count = saved = failed = 0

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        future_map = {
            executor.submit(
                _translate_one,
                r["id"], r["name"] or str(r["id"]), r["program"],
                display_name(_source_lang(r)), display_name(target_lang), config,
            ): (r["id"], r["name"])
            for r in rows
        }
        try:
            for future in as_completed(future_map):
                row_id, name = future_map[future]
                done_count += 1
                try:
                    rid, code = future.result()
                    if code:
                        set_translation(conn, rid, target_lang, code)
                        saved += 1
                        if args.verbose:
                            print(f"  [{rid}] {name} → saved")
                    else:
                        failed += 1
                except Exception as e:
                    print(f"  ERROR [{name}]: {e}", file=sys.stderr)
                    failed += 1

                if done_count % 50 == 0 or done_count == total:
                    print(f"  Progress: {done_count}/{total} (saved={saved}, failed={failed})")
        except KeyboardInterrupt:
            print("\nInterrupted by user.")

    print(f"Done: {saved} saved, {failed} failed out of {done_count} processed.")


# ===========================================================================
# Translation through Claude's Message Batches API, under a dollar cap
# ===========================================================================
#
# Settings come from the `claude:` section of the configuration; the key
# from ANTHROPIC_API_KEY. Batches cost half the standard rate and nobody waits on
# a translation, so the only price is latency: a round is submitted as one
# batch and written back when it ends, usually within the hour.
#
# Three decisions shape this part:
#
#   The cap is in dollars and it is hard. Before a round is submitted, its
#   worst case — every request running to max_tokens — must fit in what is
#   left. That is far above what a round actually costs, so it only bites
#   near the end, where it shrinks the rounds until they no longer fit: the
#   run stops a few dollars under the cap rather than a few over it. Spend is
#   computed from each result's own usage, and kept in .claude_spend.json so
#   the cap covers every run, not just this one.
#
#   A round levels several families at once. `--auto` with live requests
#   fills the single neediest family per round; with an hour per batch that
#   would take a day to move five families. Here a round is spread by
#   water-filling: the emptiest families are raised to a common level first.
#
#   A batch outlives the process. Its id is written to the ledger before the
#   wait begins, so an interrupted run — Ctrl-C, a reboot — collects the
#   results it already paid for on the next start instead of losing them.

BATCH_LEDGER = str(CORPUS_DIR / ".claude_spend.json")


# $ per million tokens at standard rates: (input, output). The batch tier
# halves both. A model missing here is refused, since its spend could not
# be counted against the cap.
CLAUDE_PRICES = {
    "claude-sonnet-5":  (2.00, 10.00),
    "claude-opus-5":    (5.00, 25.00),
    "claude-opus-5-5":  (4.00, 20.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-fable-5-1": (10.00, 50.00),
}


BATCH_DISCOUNT = 0.5


CACHE_WRITE, CACHE_READ = 1.25, 0.10


# Before the pilot has measured anything: prompt template plus a ~1KB
# program in, thinking plus code out. Replaced by the ledger's measured
# average once results exist.
_BATCH_EST_IN, _BATCH_EST_OUT = 900, 1500


BATCH_MIN_ROUND = 25


def _ledger_load():
    try:
        with open(BATCH_LEDGER, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"spent_usd": 0.0, "requests_billed": 0, "batches": {}}


def _ledger_save(led):
    tmp = BATCH_LEDGER + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(led, f, indent=1, sort_keys=True)
    os.replace(tmp, BATCH_LEDGER)


def _batch_cost(usage, model):
    """Dollars for one result, from the usage the API reported."""
    pin, pout = CLAUDE_PRICES[model]
    g = lambda k: getattr(usage, k, 0) or 0
    dollars = (g("input_tokens") * pin
               + g("cache_creation_input_tokens") * pin * CACHE_WRITE
               + g("cache_read_input_tokens") * pin * CACHE_READ
               + g("output_tokens") * pout) / 1e6
    return dollars * BATCH_DISCOUNT


def _batch_worst_case(prompt_chars, model, max_tokens):
    pin, pout = CLAUDE_PRICES[model]
    tin = prompt_chars / _CHARS_PER_TOKEN
    return (tin * pin + max_tokens * pout) / 1e6 * BATCH_DISCOUNT


def _batch_expected(led, model):
    """Average measured cost of one request, or an estimate before any."""
    if led.get("requests_billed"):
        return led["spent_usd"] / led["requests_billed"]
    pin, pout = CLAUDE_PRICES[model]
    return (_BATCH_EST_IN * pin + _BATCH_EST_OUT * pout) / 1e6 * BATCH_DISCOUNT


def allocate_batch(counts, n):
    """Spread n translations so the emptiest families rise to one level.

    The largest level L with sum(max(0, L - c)) <= n, then any remainder
    one apiece to the families sitting exactly at L."""
    if not counts or n <= 0:
        return {}
    lo, hi = min(counts.values()), max(counts.values()) + n
    need = lambda L: sum(max(0, L - c) for c in counts.values())
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if need(mid) <= n:
            lo = mid
        else:
            hi = mid - 1
    alloc = {f: max(0, lo - c) for f, c in counts.items()}
    left = n - sum(alloc.values())
    for f in sorted(counts, key=lambda f: (counts[f] + alloc[f], f)):
        if left <= 0:
            break
        alloc[f] += 1
        left -= 1
    return {f: k for f, k in alloc.items() if k}


def _anthropic_client():
    try:
        import anthropic
    except ImportError:
        sys.exit("The anthropic package is missing: pip install anthropic")
    # Any credential the SDK resolves will do: an exported key, or the OAuth
    # profile `ant auth login` leaves under ~/.config/anthropic. Never a key
    # from corpus/config.yaml, which may end up in git.
    cfg_dir = os.environ.get("ANTHROPIC_CONFIG_DIR",
                             os.path.expanduser("~/.config/anthropic"))
    creds = os.path.join(cfg_dir, "credentials")
    has_profile = os.path.isdir(creds) and any(
        f.endswith(".json") for f in os.listdir(creds))
    if not (os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("ANTHROPIC_AUTH_TOKEN") or has_profile):
        sys.exit("No Anthropic credentials: export ANTHROPIC_API_KEY, or run_claude_batch "
                 "`ant auth login` to create a profile.")
    # The SDK's own retries cover 429/5xx on submit, poll and results.
    return anthropic.Anthropic(max_retries=6)


def _batch_collect(client, batch_id, led, model, save_translation, poll):
    """Wait for one batch, write its translations, charge its cost."""
    entry = led["batches"][batch_id]
    last = None
    while True:
        b = client.messages.batches.retrieve(batch_id)
        if b.processing_status == "ended":
            break
        rc = b.request_counts
        line = (f"  batch {batch_id}: {b.processing_status}, "
                f"{rc.succeeded} done, {rc.errored} errored, "
                f"{rc.processing} processing")
        if line != last:
            print(line, flush=True)
            last = line
        time.sleep(poll)

    saved, outcome, spent, billed = 0, Counter(), 0.0, 0
    for res in client.messages.batches.results(batch_id):
        kind = res.result.type
        if kind != "succeeded":
            outcome[kind] += 1                     # errored/expired: unbilled
            continue
        msg = res.result.message
        spent += _batch_cost(msg.usage, model)
        billed += 1
        if msg.stop_reason != "end_turn":          # max_tokens, refusal
            outcome[msg.stop_reason] += 1
            continue
        text = "".join(b.text for b in msg.content if b.type == "text")
        code = _batch_clean(text)
        if not code:
            outcome["empty"] += 1
            continue
        if translation_too_big(code):
            outcome["oversized"] += 1              # degenerate; billed, not kept
            continue
        row_id, lang = res.custom_id.split("-", 1)
        save_translation(int(row_id), lang, code)
        saved += 1

    entry.update(status="collected", spent_usd=spent, saved=saved,
                 outcome=dict(outcome))
    entry.pop("reserved_usd", None)
    led["spent_usd"] += spent
    led["requests_billed"] += billed
    _ledger_save(led)
    lost = ", ".join(f"{k}={v}" for k, v in outcome.most_common()) or "none"
    print(f"  collected {batch_id}: {saved} saved, lost: {lost}; "
          f"cost ${spent:.2f}, total ${led['spent_usd']:.2f}", flush=True)
    return saved


def _batch_clean(text):
    return LLMGenerator._clean_response(None, text or "")


def run_claude_batch(conn, args, cfg, *, source_lang, display_name,
                     save_translation, exclude=()):
    """Translate in batches until the budget, the rounds or the work runs out.

    `source_lang(row)`, `display_name(lang)` and `save_translation(id, lang,
    code)` come from the translation code above, which owns the corpus schema."""

    model = cfg.get("model", "claude-sonnet-5")
    if model not in CLAUDE_PRICES:
        sys.exit(f"No price known for {model}; add it to CLAUDE_PRICES in "
                 f"corpus/main.py so its spend can be capped.")
    budget = float(cfg.get("budget_usd", 0))
    if budget <= 0:
        sys.exit("claude.budget_usd must be set (corpus/config.yaml)")
    max_tokens = int(cfg.get("max_tokens", 8000))
    effort = cfg.get("effort")
    per_round = int(args.limit or cfg.get("per_round", 2000))
    rounds = args.rounds or 0                    # 0: until budget or work ends
    poll = float(cfg.get("poll_seconds", 60))

    led = _ledger_load()
    print(f"Claude batches: {model}, budget ${budget:.2f}, "
          f"spent so far ${led['spent_usd']:.2f}, effort {effort or 'default'}, "
          f"max_tokens {max_tokens}", flush=True)

    client = None if args.dry_run else _anthropic_client()
    if client:
        for bid, e in list(led["batches"].items()):
            if e.get("status") == "pending":
                print(f"Resuming batch {bid} from an earlier run_claude_batch", flush=True)
                _batch_collect(client, bid, led, model, save_translation, poll)

    rnd = 0
    while not rounds or rnd < rounds:
        rnd += 1
        left = budget - led["spent_usd"]
        counts = {f: n for f, n in effective_counts(conn).items()
                  if f in AUTO_FAMILIES and f not in exclude}
        # Worst case of a typical request bounds the round size; the exact
        # worst case of the chosen rows is checked again below.
        worst_one = _batch_worst_case(4000, model, max_tokens)
        n = min(per_round, int(left / worst_one))
        if n < BATCH_MIN_ROUND:
            print(f"Stopping: ${left:.2f} left, under one round's worst case.")
            break
        plan = allocate_batch(counts, n)

        reqs, worst = [], 0.0
        for fam, k in sorted(plan.items(), key=lambda x: -x[1]):
            lang = FAMILY_LANG[fam]
            picked, _ = select_sources(conn, fam, k)
            for r in picked:
                prompt = translate_prompt(r["program"],
                                          display_name(source_lang(r)),
                                          display_name(lang))
                w = _batch_worst_case(len(prompt), model, max_tokens)
                if worst + w > left:
                    break
                worst += w
                params = {"model": model, "max_tokens": max_tokens,
                          "messages": [{"role": "user", "content": prompt}]}
                if effort:
                    params["output_config"] = {"effort": effort}
                reqs.append({"custom_id": f"{r['id']}-{lang}",
                             "params": params})
        if len(reqs) < BATCH_MIN_ROUND:
            print("Stopping: nothing left worth a batch.")
            break

        expected = _batch_expected(led, model) * len(reqs)
        shown = ", ".join(f"{f}={k}" for f, k in
                          sorted(plan.items(), key=lambda x: -x[1]))
        print(f"Round {rnd}: {len(reqs)} requests ({shown}); expected "
              f"~${expected:.2f}, worst case ${worst:.2f}, ${left:.2f} left",
              flush=True)
        if args.dry_run:
            print("  (dry-run_claude_batch: nothing submitted)")
            break

        batch = client.messages.batches.create(requests=reqs)
        led["batches"][batch.id] = {
            "status": "pending", "model": model, "requests": len(reqs),
            "plan": plan, "reserved_usd": worst,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        _ledger_save(led)
        print(f"  submitted {batch.id}", flush=True)
        _batch_collect(client, batch.id, led, model, save_translation, poll)
        if led["requests_billed"]:
            print(f"  average ${_batch_expected(led, model):.4f} per request",
                  flush=True)

    print(f"Done: ${led['spent_usd']:.2f} of ${budget:.2f} spent.")


# ===========================================================================
# Inspecting the corpus
# ===========================================================================
def cmd_list(args, conn: sqlite3.Connection):
    if args.project:
        rows = conn.execute(
            "SELECT id, project, name, length(program) as prog_len FROM corpus WHERE project = ? ORDER BY id",
            (args.project,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT id, project, name, length(program) as prog_len FROM corpus ORDER BY id"
        ).fetchall()

    if not rows:
        print("No entries found.")
        return

    fmt = "{:<6} {:<12} {:<50} {:>10}"
    print(fmt.format("ID", "PROJECT", "NAME", "PROG_BYTES"))
    print("-" * 82)
    for r in rows:
        print(fmt.format(r["id"], r["project"], r["name"] or "", r["prog_len"]))
    print(f"\nTotal: {len(rows)} entries")


def cmd_show(args, conn: sqlite3.Connection):
    row = conn.execute("SELECT * FROM corpus WHERE id = ?", (args.id,)).fetchone()
    if row is None:
        sys.exit(f"No entry with id={args.id}")

    translations = json.loads(row["translations"])
    print(f"=== ID: {row['id']} | Project: {row['project']} | Name: {row['name']} ===")
    print()
    print("--- program ---")
    print(row["program"])
    if translations:
        for lang, code in translations.items():
            print(f"\n--- translation: {lang} ---")
            print(code)
    else:
        print("\n(no translations yet)")


def cmd_translate(args, conn: sqlite3.Connection):
    translation_file = Path(args.file)
    if not translation_file.exists():
        sys.exit(f"File not found: {translation_file}")
    code = translation_file.read_text(errors="replace").strip()
    set_translation(conn, args.id, args.lang, code)
    print(f"Translation '{args.lang}' saved for entry id={args.id}")


def cmd_stats(args, conn: sqlite3.Connection):
    proj_rows = conn.execute(
        "SELECT project, COUNT(*) as cnt FROM corpus GROUP BY project ORDER BY cnt DESC"
    ).fetchall()
    total = sum(r["cnt"] for r in proj_rows)
    proj_order = [r["project"] for r in proj_rows]
    proj_counts = {r["project"]: r["cnt"] for r in proj_rows}

    print(f"{'PROJECT':<20} {'COUNT':>8}")
    print("-" * 30)
    for r in proj_rows:
        print(f"{r['project']:<20} {r['cnt']:>8}")
    print("-" * 30)
    print(f"{'TOTAL':<20} {total:>8}")

    # Build a target-language x source-project translation matrix.
    matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    target_totals: Counter = Counter()
    for row in conn.execute("SELECT project, translations FROM corpus"):
        translations = json.loads(row["translations"]) if row["translations"] else {}
        for lang in translations:
            matrix[lang][row["project"]] += 1
            target_totals[lang] += 1

    if not matrix:
        return

    targets = sorted(matrix, key=lambda t: target_totals[t], reverse=True)
    # Abbreviate source-project column headers so the matrix stays narrow.
    abbrev = {p: p.replace("inferredbugs-", "ib-") for p in proj_order}
    abbrev = {p: (a if len(a) <= 8 else a[:7] + "…") for p, a in abbrev.items()}
    col_w = max(6, max(len(a) for a in abbrev.values())) + 1

    print()
    print("Translations by target language (rows) x source project (columns):")
    header = f"{'TARGET':<10}" + "".join(f"{abbrev[p]:>{col_w}}" for p in proj_order) + f"{'TOTAL':>{col_w+2}}" + f"{'%ALL':>7}"
    print(header)
    print("-" * len(header))
    for lang in targets:
        counts = [matrix[lang].get(p, 0) for p in proj_order]
        row_total = sum(counts)
        pct = 100.0 * row_total / total if total else 0.0
        line = f"{lang:<10}" + "".join(f"{c:>{col_w}}" for c in counts) + f"{row_total:>{col_w+2}}" + f"{pct:>6.1f}%"
        print(line)
    print("  (columns: " + ", ".join(f"{abbrev[p]}={p}" for p in proj_order if abbrev[p] != p) + ")"
          if any(abbrev[p] != p for p in proj_order) else "", end="")
    if any(abbrev[p] != p for p in proj_order):
        print()

    print()
    print("Coverage by source project (translated entries / total entries for that project):")
    for p in proj_order:
        translated_langs = {lang: matrix[lang].get(p, 0) for lang in targets if matrix[lang].get(p, 0)}
        if not translated_langs:
            print(f"  {p}: no translations")
            continue
        detail = ", ".join(f"{lang}={c}/{proj_counts[p]}" for lang, c in translated_langs.items())
        print(f"  {p}: {detail}")

    if _has_column(conn, "family"):
        counts = effective_counts(conn)
        print()
        print("Seeds each family can run (native + translations), fewest first:")
        for fam, n in sorted(counts.items(), key=lambda x: (x[1], x[0])):
            users = ", ".join(p for p, f in PROJECT_FAMILY.items() if f == fam)
            print(f"  {fam:<12} {n:>8}   {users}")

    unmapped = check_projects(str(_REPO_ROOT))
    if unmapped:
        print()
        print("WARNING: projects/ has adapters the language table does not map: "
              + ", ".join(unmapped))


# ===========================================================================
# Command line
# ===========================================================================
def main():
    # Shared parent so --db / -v can appear after the subcommand too
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--db", default=str(DEFAULT_DB), help="Path to SQLite database")
    shared.add_argument("-v", "--verbose", action="store_true")

    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0].strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        parents=[shared],
    )

    sub = parser.add_subparsers(dest="command")

    # import
    p_import = sub.add_parser("import", parents=[shared], help="Import test suite into corpus")
    p_import.add_argument("--project", required=True, help="Project name (e.g. php)")
    p_import.add_argument("--tests-dir", help="Override default tests directory")

    # list
    p_list = sub.add_parser("list", parents=[shared], help="List corpus entries")
    p_list.add_argument("--project", help="Filter by project")

    # show
    p_show = sub.add_parser("show", parents=[shared], help="Show a corpus entry")
    p_show.add_argument("id", type=int)

    # translate (manual, single entry)
    p_trans = sub.add_parser("translate", parents=[shared], help="Attach a manual translation to an entry")
    p_trans.add_argument("id", type=int, help="Corpus entry id")
    p_trans.add_argument("--lang", required=True, help="Target language key (e.g. go, python, rust)")
    p_trans.add_argument("--file", required=True, help="File containing the translated code")

    # translate-llm (batch LLM translation + --refine mode)
    p_tlm = sub.add_parser(
        "translate-llm", parents=[shared],
        help="Batch-translate entries with LLM; use --refine to rewrite bad translations",
    )
    p_tlm.add_argument("--target", default=None,
                       help="Target language / project (e.g. go, rust, python, cpython). "
                            "Not needed with --auto, which picks it.")
    p_tlm.add_argument("--project",
                       help="Project whose config supplies the driver for --refine "
                            "and the fallback concurrency (defaults to --target)")
    p_tlm.add_argument("--source",
                       help="Only process entries from this source project (e.g. php)")
    p_tlm.add_argument("--concurrency", type=int, default=None,
                       help="Parallel workers (defaults to project config)")
    p_tlm.add_argument("--auto", action="store_true",
                       help="Pick the target family with the fewest seeds and "
                            "translate into it, choosing sources by viability "
                            "and diversity rather than by length alone.")
    p_tlm.add_argument("--claude-batch", action="store_true",
                       help="(--auto) Translate through Claude's Message "
                            "Batches API under the dollar cap in the claude: "
                            "section of the configuration. Key from "
                            "ANTHROPIC_API_KEY. Runs until the budget is "
                            "spent unless --rounds is given.")
    p_tlm.add_argument("--exclude", default=None, metavar="FAMILIES",
                       help="(--auto) Comma-separated families never to pick "
                            "as a target, e.g. 'hlo,tvmscript'. Adds to "
                            "translation.exclude in corpus/config.yaml.")
    p_tlm.add_argument("--rounds", type=int, default=None,
                       help="(--auto) Repeat this many times, re-picking the "
                            "neediest target each round.")
    p_tlm.add_argument("--seed", type=int, default=None,
                       help="(--auto) Seed the source sampling, for a "
                            "reproducible selection.")
    p_tlm.add_argument("--token-budget", type=int, default=None,
                       help="Stop once this many tokens have been spent. "
                            "Counted from the provider's own usage field, "
                            "per run.")
    p_tlm.add_argument("--limit", type=int, default=None,
                       help="Translate at most N entries, shortest first. The point "
                            "is to fill a gap, not to translate everything: a target "
                            "with 724 seeds needs a few thousand, not 134646.")
    p_tlm.add_argument("--force", action="store_true",
                       help="Translate mode: re-translate even if a translation already exists. "
                            "Refine mode: save even if banned pattern still present in output.")
    # Refine-mode flags (ignored in translate mode)
    p_tlm.add_argument("--refine", action="store_true",
                       help="Refine mode: rewrite existing translations that match --filter")
    p_tlm.add_argument("--filter", metavar="PATTERN", default=None,
                       help="(--refine) Substring marking a bad translation, e.g. 'import ctypes'")
    p_tlm.add_argument("--avoid", metavar="NAMES", default=None,
                       help="(--refine) Comma-separated APIs the LLM must not use, e.g. 'ctypes,cffi'")
    p_tlm.add_argument("--extra", metavar="TEXT", default="",
                       help="(--refine) Extra constraint appended to the refine prompt")
    p_tlm.add_argument("--dry-run", action="store_true",
                       help="List what would be translated or refined, and "
                            "change nothing")

    # stats
    sub.add_parser("stats", parents=[shared], help="Show corpus statistics")

    # building and maintenance
    p_reb = sub.add_parser("rebuild", parents=[shared],
                           help="Build corpus.db from scratch out of projects/*/corpus.db "
                                "(discards translations)")
    p_reb.add_argument("--overwrite", action="store_true",
                       help="Replace an existing corpus.db")
    p_reb.add_argument("--max-bytes", type=int, default=None,
                       help=f"Skip seeds larger than this (default {REBUILD_MAX_BYTES}, "
                            "or $FFL_MAX_SEED_BYTES; 0 disables)")
    p_ext = sub.add_parser("extend", parents=[shared],
                           help="Add seeds from projects/*/corpus.db that the corpus "
                                "lacks, keeping every translation")
    p_ext.add_argument("--max-bytes", type=int, default=2048)
    p_ext.add_argument("--min-bytes", type=int, default=1)
    p_ext.add_argument("--dry-run", action="store_true")
    p_al = sub.add_parser("add-language", parents=[shared],
                          help="Label every seed with its language and family")
    p_al.add_argument("--dry-run", action="store_true")
    p_pr = sub.add_parser("prune", parents=[shared],
                          help="Drop comment-only shells and type-2 clones")
    p_pr.add_argument("--dry-run", action="store_true")
    p_pr.add_argument("--min-tokens", type=int, default=MIN_TOKENS,
                      help="drop seeds with fewer tokens than this once "
                           "comments are stripped (0 disables)")

    p_tt = sub.add_parser("trim-translations", parents=[shared],
                          help="Drop stored translations larger than --max-bytes")
    p_tt.add_argument("--max-bytes", type=int, default=MAX_TRANSLATION_BYTES,
                      help="default: FFL_MAX_TRANSLATION_BYTES or 8192, the "
                           "limit new translations are held to")
    p_tt.add_argument("--dry-run", action="store_true")

    # Support legacy invocation: python3 main.py --project php [--tests-dir ...] [--db ...]
    if "--project" in sys.argv and not any(
        a in sys.argv for a in COMMANDS
    ):
        legacy = argparse.ArgumentParser(add_help=False)
        legacy.add_argument("--project")
        legacy.add_argument("--tests-dir")
        legacy.add_argument("--db", default=str(DEFAULT_DB))
        legacy.add_argument("-v", "--verbose", action="store_true")
        largs = legacy.parse_args()
        conn = get_db(largs.db)
        cmd_import(largs, conn)
        return

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(1)
    # These open the database themselves: rebuild creates it, and the
    # others rewrite columns and VACUUM.
    if args.command in ("rebuild", "extend", "add-language", "prune",
                        "trim-translations"):
        if args.command != "rebuild" and not Path(args.db).exists():
            sys.exit(f"{args.db} not found")
        COMMANDS[args.command](args)
        return
    conn = get_db(args.db)
    COMMANDS[args.command](args, conn)


COMMANDS = {
    "import":        cmd_import,
    "list":          cmd_list,
    "show":          cmd_show,
    "translate":     cmd_translate,
    "translate-llm": cmd_translate_llm,
    "stats":         cmd_stats,
    "rebuild":       cmd_rebuild,
    "extend":        cmd_extend,
    "add-language":  cmd_add_language,
    "prune":         cmd_prune,
    "trim-translations": cmd_trim_translations,
}


if __name__ == "__main__":
    main()
