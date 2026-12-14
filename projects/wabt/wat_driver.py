"""
What the wabt, wasmedge and wamr drivers share.

All three take WebAssembly text. wabt reads it directly; WasmEdge and WAMR
run binaries, so their drivers put the seed through wabt's wat2wasm first
(WasmEdge's experimental WAT loader is driven directly as one of its
modes). A wat2wasm failure in the WasmEdge or WAMR driver is the child
being ill-formed, never a finding of theirs: it is reported as an ordinary
rejection, and wabt's own adapter is where a wat2wasm crash counts.

The oracle is the engine's own sanitizers and assertions, plus death by
signal. A wasm trap — `unreachable`, out-of-bounds, stack exhaustion — is
the module's specified behaviour and every engine reports it as an ordinary
exception with a non-zero exit; none of that is a crash.

The base class is named with a leading underscore on purpose:
core/driver.get_driver loads the first BaseDriver subclass a driver module
defines, in name order, and `_` sorts after every capitalised name.
"""

import os
import random
import re
import shutil
import time

from core.driver import BaseDriver, ExecutionResult

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: Signals that mean the process died, as a shell reports them (128+n) and
#: as Popen does (-n): SIGILL, SIGTRAP, SIGABRT, SIGBUS, SIGFPE, SIGSEGV.
_CRASH_SIGNALS = {4, 5, 6, 7, 8, 11}

SAN_ENV = (
    "ASAN_OPTIONS='abort_on_error=1:detect_leaks=0:symbolize=1:"
    "allocator_may_return_null=1:hard_rss_limit_mb={rss}:handle_segv=1:"
    # A bare abort() (wabt's WABT_UNREACHABLE, a C++ terminate) prints
    # nothing at all otherwise: the bundle said only "Aborted".
    "handle_abort=1' "
    "UBSAN_OPTIONS='print_stacktrace=1:halt_on_error=1'"
)


def wabt_bin(name):
    built = os.path.join(_ROOT, "projects", "wabt", "wabt-build", name)
    if os.path.exists(built):
        return built
    return shutil.which(name) or name


#: wasm2wat --enable-all accepts everything; the engines do not. These
#: decide per seed which build/flags an engine is given, so that a seed
#: using GC is not sent to a build without it (a guaranteed rejection that
#: spends an execution learning nothing).
_FEATURES = [
    ("simd", re.compile(r"\bv128\b|\b[if](8x16|16x8|32x4|64x2)\.")),
    ("gc", re.compile(r"\b(struct|array|i31)\.|\(rec\b|\(sub\b|\bref\.(test|cast)\b|\bany\.convert|\bextern\.convert|\bbr_on_cast")),
    ("funcref", re.compile(r"\bcall_ref\b|\bref\.as_non_null\b|\bbr_on_(non_)?null\b|\(ref\s+(\$|\d)")),
    ("eh", re.compile(r"\b(try|catch|catch_all|delegate|rethrow)\b")),
    ("exnref", re.compile(r"\b(try_table|throw_ref)\b|\bexnref\b")),
    ("tail", re.compile(r"\breturn_call")),
    ("mem64", re.compile(r"\((memory|table)\s+\$\S+\s+i64\b")),
    ("multimem", re.compile(r"\(memory\s+\$M[1-9]")),
    ("threads", re.compile(r"\bshared\b|\.atomic\.")),
    ("relaxed", re.compile(r"\.relaxed_")),
    ("wide", re.compile(r"\bi64\.(add128|sub128|mul_wide)")),
    ("pagesize", re.compile(r"\(pagesize\b")),
]


def seed_features(text):
    return {name for name, rx in _FEATURES if rx.search(text or "")}


_SAN_RE = re.compile(r"AddressSanitizer|UndefinedBehaviorSanitizer|runtime error:|"
                     r"Assertion [`']|ASSERTION FAILED|Assertion failed|terminate called")


class _WATDriverBase(BaseDriver):
    rss_limit_mb = 4096
    #: What the engine prints when the *module* traps — its specified
    #: behaviour, not the engine's failure. A run ending in one of these,
    #: with no sanitizer or assertion report, executed correctly: it is
    #: given rc 0 so the corpus and the valid rate count it as a run. The
    #: spec seeds end in an expected trap on purpose (assert_trap), and
    #: without this every one of them was dropped as "failing alone".
    trap_patterns = ()
    #: Exit statuses an engine uses for a trap that would otherwise read
    #: as death by signal. WasmEdge exits 128+SIGABRT on every trap.
    trap_exit_codes = ()

    def __init__(self, config):
        super().__init__(config)
        self.rss_limit_mb = int(config.get("execution", {}).get("mem_limit_mb", self.rss_limit_mb))
        self.env = SAN_ENV.format(rss=self.rss_limit_mb)
        self.wat2wasm = wabt_bin("wat2wasm")

    # ── what each project fills in ───────────────────────────────────

    def build_command(self, seed, workdir, wat_path):
        """(shell command, description of the drawn configuration)."""
        raise NotImplementedError

    def prepare_text(self, text):
        return text

    # ── the common part ──────────────────────────────────────────────

    def to_wasm(self, wat_path, wasm_path, features="--enable-all"):
        """The wat2wasm step, as a shell fragment. Its own output is
        silenced only on success, so a rejection still says why."""
        return f"{self.env} {self.wat2wasm} {features} {wat_path} -o {wasm_path}"

    def execute(self, seed):
        start = time.time()
        workdir = self._make_workdir()
        cmd, drawn, wat_path = "unknown", "", None
        rc, out, err = 1, "", ""
        try:
            wat_path = os.path.join(workdir, f"{seed.id}.wat")
            with open(wat_path, "w", encoding="utf-8") as f:
                f.write(self.prepare_text(seed.content or ""))
            cmd, drawn = self.build_command(seed, workdir, wat_path)
            rc, out, err = self._run_command(cmd, cwd=workdir)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        crashed = self._check_crash(out, err, rc)
        sig = self.extract_crash_signature(out, err, rc) if crashed else None
        trapped = not crashed and rc != 0 and self._trapped(out, err)
        if trapped:
            rc = 0
        res = ExecutionResult(rc, out, err, time.time() - start, crashed, sig)
        res.trapped = trapped
        res.command = cmd
        res.seed_file = wat_path
        res.configuration = drawn
        return res

    def _trapped(self, stdout, stderr):
        text = (stdout or "") + "\n" + (stderr or "")
        if "FRONTEND-REJECTED" in text:
            return False
        return any(re.search(p, text) for p in self.trap_patterns)

    def _check_crash(self, stdout, stderr, return_code):
        text = (stdout or "") + "\n" + (stderr or "")
        if return_code in self.trap_exit_codes and not _SAN_RE.search(text) \
                and self._trapped(stdout, stderr):
            return False
        # Resource exhaustion of the harness, not of the engine.
        if "hard rss limit exhausted" in text or re.search(
                r"Sanitizer failed to allocate .*errno: 12", text):
            return False
        if "FRONTEND-REJECTED" in text:
            return False
        if return_code is not None and (return_code < 0 and -return_code in _CRASH_SIGNALS
                                        or return_code - 128 in _CRASH_SIGNALS):
            return True
        return super()._check_crash(stdout, stderr, return_code)

    # C++ frames carry argument lists with spaces in them, so the function
    # is everything up to the source path.
    _FRAME_RE = re.compile(r"#\d+ 0x[0-9a-f]+ in (.+?) (/\S+?):(\d+)(?::\d+)?\s*$", re.M)
    #: Frames that say where the report was raised, not where the defect is.
    _NOT_OURS = re.compile(r"/(compiler-rt|sanitizer_common|asan|ubsan)/|libc\.so|libstdc\+\+|"
                           r"\b(__asan_|__ubsan_|__interceptor_|abort|raise|gsignal|pthread_kill|"
                           r"__assert_fail|__GI_|bh_assert_internal)")

    def _first_frame(self, text):
        """(function, file:line) of the first stack frame in the target's
        own code, or None."""
        for m in self._FRAME_RE.finditer(text):
            if self._NOT_OURS.search(m.group(0)):
                continue
            # Drop the argument list, but not the "(anonymous namespace)"
            # qualifier: cut at the first "(" and every function in one
            # collapsed to "wabt::", merging unrelated bugs.
            fn = m.group(1).replace("(anonymous namespace)", "{anon}")
            fn = re.sub(r"\(.*$", "", fn).replace("{anon}", "(anonymous namespace)")
            return fn, f"{os.path.basename(m.group(2))}:{m.group(3)}"
        return None

    def extract_crash_signature(self, stdout, stderr, return_code):
        text = (stderr or "") + "\n" + (stdout or "")
        m = re.search(r"ERROR: AddressSanitizer: ([\w-]+)", text)
        if m:
            ff = self._first_frame(text)
            kind = m.group(1)
            if ff:
                return f"{kind} in {ff[0]} {ff[1]}"
            return kind
        m = re.search(r"(\S+?):(\d+):\d+: runtime error: (.+)", text)
        if m:
            # The values differ run to run ("-1.4e+09 is outside the
            # range ..."); the defect is the file, line and message shape.
            msg = re.sub(r"-?\b(\d[\d.e+-]*|nan|inf)\b|0x[0-9a-f]+", "N", m.group(3))
            return f"UBSan {os.path.basename(m.group(1))}:{m.group(2)}: {msg[:80]}"
        m = re.search(r"Assertion [`'](.+?)' failed", text)
        if m:
            return f"assertion {m.group(1)[:100]}"
        m = re.search(r"(?:ASSERTION FAILED|assert(?:ion)? failed)[:\s]+(.{0,100})", text, re.I)
        if m:
            return f"assertion {m.group(1).strip()}"
        m = re.search(r"terminate called after throwing an instance of '([^']+)'", text)
        if m:
            return f"uncaught {m.group(1)}"
        ff = self._first_frame(text)
        if ff:
            return f"crash in {ff[0]} {ff[1]}"
        for sig, name in ((11, "SIGSEGV"), (6, "SIGABRT"), (8, "SIGFPE"), (7, "SIGBUS"),
                          (4, "SIGILL"), (5, "SIGTRAP")):
            if return_code in (-sig, 128 + sig):
                return name
        return None

    @staticmethod
    def pick(options):
        """Weighted choice over [(weight, value)]."""
        total = sum(w for w, _ in options)
        r = random.uniform(0, total)
        for w, v in options:
            r -= w
            if r <= 0:
                return v
        return options[-1][1]
