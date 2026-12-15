"""PHP fusion strategies."""

import collections
import os
import random
import re
import sqlite3
from typing import List, Dict, Tuple

from core.fusion.mutation import PHPMutator
from core.fusion.base import (
    GenericDataflowStrategy, Seed, pick_occurrence_count, replace_random_occurrence,
    DeclarationFusion, StateFusion,
)


class PHPFusionStrategy(GenericDataflowStrategy):
    LANGUAGE = "php"

    # PHP variables carry a $ sigil, so the *start* of a match is
    # unambiguous; the end is not. A plain substring replace of `$a`
    # also rewrites the first two characters of `$array`, and the result
    # (`$xrray`) is not a dataflow edge but a misspelt name — measured on
    # the phpt corpus it produced the "Duplicate type"/"undefined
    # variable" tail that no fusion technique intended. The word boundary
    # after the name is what keeps the rename a rename.
    _LIGHTWEIGHT_VAR_RE = re.compile(r'\$[A-Za-z_]\w*')

    # Never a rename target or source: assigning to `$this` or to an
    # auto-global is a compile-time error ("Cannot re-assign $this"),
    # so a child that does it never runs at all — the same reasoning as
    # FusionStrategy._DATAFLOW_KEYWORDS.
    _PHP_UNRENAMABLE = frozenset({
        "$this", "$GLOBALS", "$_SERVER", "$_GET", "$_POST", "$_FILES",
        "$_COOKIE", "$_SESSION", "$_REQUEST", "$_ENV", "$http_response_header",
    })

    def _lightweight_vars(self, code: str) -> List[str]:
        return [v for v in self._LIGHTWEIGHT_VAR_RE.findall(code)
                if v not in self._PHP_UNRENAMABLE]

    def rename_across(self, code_a: str, code_b: str, names_a=None, names_b=None):
        if names_a:
            names_a = [n for n in names_a if n not in self._PHP_UNRENAMABLE]
        if names_b:
            names_b = [n for n in names_b if n not in self._PHP_UNRENAMABLE]
        return super().rename_across(code_a, code_b, names_a, names_b)

    def _lightweight_replace(self, code: str, var: str, bridge: str) -> str:
        matches = list(re.finditer(re.escape(var) + r'(?!\w)', code))
        if not matches:
            return code
        n = min(pick_occurrence_count(), len(matches))
        chosen = sorted(random.sample(matches, n), key=lambda m: m.start(), reverse=True)
        for m in chosen:
            code = code[:m.start()] + bridge + code[m.end():]
        return code

    def __init__(self, project_root="projects/php", lightweight: bool = False):
        super().__init__(mutator=PHPMutator(), lightweight=lightweight)
        self.project_root = project_root
        self.apifuzz = True
        self.ini = True
        self.mutation = True
        self.stmt_fusion = False
        self.dataflow_fusion = True
        self.all_fusion = False
        self.apis = []
        self.classes = []
        self._load_apis()
        self._load_classes()

    def _load_apis(self):
        db_path = os.path.join(self.project_root, "apis.db")
        if not os.path.exists(db_path):
            return
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT name, num_params FROM functions")
            self.apis = cursor.fetchall()
            conn.close()
        except Exception as e:
            print(f"Error loading APIs: {e}")

    def _load_classes(self):
        db_path = os.path.join(self.project_root, "class.db")
        if not os.path.exists(db_path):
            return
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT id, class_name FROM classes")
            class_rows = cursor.fetchall()
            self.classes = []
            for cls in class_rows:
                cls_id = cls[0]
                cls_name = cls[1]
                cursor.execute("SELECT name FROM attributes WHERE class_id = ?", (cls_id,))
                attrs = [r[0] for r in cursor.fetchall()]
                cursor.execute("SELECT name, params_count FROM methods WHERE class_id = ?", (cls_id,))
                methods = [{'name': r[0], 'params_count': r[1]} for r in cursor.fetchall()]
                self.classes.append({'name': cls_name, 'attributes': attrs, 'methods': methods})
            conn.close()
        except Exception as e:
            print(f"Error loading Classes: {e}")

    def random_jit_mode(self):
        jit_mode = random.choice(['1254','1205'])
        return f"\nopcache.enable=1\nopcache.enable_cli=1\nopcache.jit={jit_mode}\n"

    def get_random_config(self):
        config_options = {
            "precision": random.choice([10, 12, 13, 14, 17]),
            "serialize_precision": random.choice([5, 10, 14, 15, 75, -1]),
            "memory_limit": random.choice(["100M", "256M", "512M", "128M", "6G", "-1"]),
            "max_execution_time": random.choice([0, 1, 2, 10, 12, 60]),
            "opcache.enable": random.choice([0, 1]),
            "opcache.enable_cli": random.choice([0, 1]),
            "opcache.jit": random.choice([0, 1205, 1235, 1255]),
            "error_reporting": random.choice([0, -1, "E_ALL"]),
        }
        random_key = random.choice(list(config_options.keys()))
        return f"{random_key}={config_options[random_key]}"

    def random_inis(self):
        if not self.ini: return ""
        inis = self.get_random_config() + '\n'
        if random.choice([True, False, False, False]):
            inis += self.random_jit_mode()
        return inis

    # Regex helpers for PHP symbol extraction
    _PHP_IDENT = r'[a-zA-Z_\x80-\xff][a-zA-Z0-9_\x80-\xff]*'
    _PHP_FUNC_DEF_RE = re.compile(r'(?<=function )([a-zA-Z_\x80-\xff][a-zA-Z0-9_\x80-\xff]*)')
    _PHP_CLASS_DEF_RE = re.compile(r'(?:(?<=class )|(?<=interface )|(?<=trait )|(?<=enum ))([a-zA-Z_\x80-\xff][a-zA-Z0-9_\x80-\xff]*)')
    # Only the statement forms are hoisted. `declare(ticks=1) {` and
    # `namespace X {` open a block: moving the header line alone leaves
    # its `}` orphaned ("unexpected token, expecting end of file"), and
    # both block forms are legal where they stand.
    _PHP_PREAMBLE_RE = re.compile(
        r'^\s*(?:declare\s*\([^)]*\)\s*;|namespace\s+[\w\\]+\s*;)', re.M)
    _PHP_SKIP_NAMES = frozenset({
        '__construct', '__destruct', '__toString', '__invoke', '__clone',
        '__get', '__set', '__isset', '__unset', '__call', '__callStatic',
        '__sleep', '__wakeup', '__serialize', '__unserialize', '__debugInfo',
        'get', 'set',
    })

    @staticmethod
    def _dep_dirs(*seeds) -> List[str]:
        """php-src test directories whose fixtures the child needs: each
        parent's own (`source_dir`, from the parser) plus whatever an
        intermediate child of a chained fusion already carried
        (`dep_dirs`). projects/php/driver.py links their files beside
        the program, so a parent's `require __DIR__.'/x.inc'` keeps
        working after fusion."""
        out = []
        for sd in seeds:
            meta = (sd.metadata or {}) if sd is not None else {}
            for d in ([meta.get("source_dir")] if meta.get("source_dir") else []) + list(meta.get("dep_dirs") or []):
                if d and d not in out:
                    out.append(d)
        return out

    # Statements PHP only accepts at the outermost scope. Inside the
    # try/catch that keeps one half's exception from ending the run they
    # are a parse error (`use`, `const`, `namespace`, `declare`,
    # `__halt_compiler`), or lose early binding (`function`, `class`).
    _PHP_TOPLEVEL_ONLY_RE = re.compile(
        r'^(?:use\s|const\s|namespace\b|declare\s*\(|__halt_compiler\b|#\['
        r'|(?:(?:abstract|final|readonly)\s+)*(?:function\s+&?\s*[A-Za-z_\x80-\xff]'
        r'|class\s+[A-Za-z_\x80-\xff]|interface\s|trait\s|enum\s+[A-Za-z_\x80-\xff]))')

    # The argument may be an expression (`__DIR__ . '/file.inc'`): the key
    # is its text, whitespace-normalised.
    _PHP_INCLUDE_RE = re.compile(r"\b(include|require)(_once)?(\s*\(?\s*)([^;\n]+?)(\s*\)?\s*;)")

    def _once_repeated_includes(self, body: str) -> str:
        """A helper file included twice declares its classes twice: the
        chained donor brings its `include 'X.inc';` in again ("Cannot
        redeclare class", 12 of 45 php combined failures). Every include
        of a path that occurs more than once becomes `include_once`."""
        def key(m):
            return re.sub(r"\s+", "", m.group(4))
        counts = collections.Counter(key(m) for m in self._PHP_INCLUDE_RE.finditer(body))
        repeated = {path for path, n in counts.items() if n > 1}
        if not repeated:
            return body
        return self._PHP_INCLUDE_RE.sub(
            lambda m: (m.group(1) + "_once" + m.group(3) + m.group(4) + m.group(5))
            if key(m) in repeated else m.group(0), body)

    def _wrap_php_body(self, body: str) -> str:
        """Wrap the executable statements of a fused body in try/catch so
        an exception in one half does not end the program, while every
        statement PHP only accepts at the outermost scope stays there.

        One try around the whole body — the previous form — was a parse
        error for the 371 seeds that begin with `use Random\\Randomizer;`
        and the 426 declaring a top-level `const`, on every strategy. It
        also stopped the whole child at the first exception, so a donor
        placed after a throwing statement never ran at all. Wrapping each
        run of ordinary statements separately keeps both properties: a
        declaration is early-bound as in the seed it came from, and the
        statements after a throw still execute.
        """
        body = self._once_repeated_includes(body)
        stmts = self._split_statements(body)
        if not stmts:
            return body
        out, run = [], []

        def flush():
            if run:
                out.append("try {\n" + "\n".join(run) + "\n} catch (\\Throwable $_ffl_e) {}")
                run.clear()

        for stmt in stmts:
            # A fusion tag or a seed comment may precede the declaration
            # inside the same statement unit; classify by the code.
            head = re.sub(r'^(?:\s*(?://[^\n]*|#(?!\[)[^\n]*|/\*.*?\*/)\s*)*', '', stmt, flags=re.S)
            if self._PHP_TOPLEVEL_ONLY_RE.match(head.lstrip()):
                flush()
                out.append(stmt)
            else:
                run.append(stmt)
        flush()
        return "\n".join(out)

    # A corpus seed's `content` is the bare --FILE-- section (the parser
    # strips the envelope); a child's `content` is a whole .phpt. A
    # chained fusion feeds the latter back in as a parent, and before this
    # the second technique spliced `--TEST--`/`--FILE--`/`--EXPECT--`
    # lines into the program: 84% of combined-mode children failed with
    # "Unmatched '}'" while every single technique was at 86-89%.
    _PHPT_FILE_SECTION_RE = re.compile(
        r'^--FILE--[ \t]*\n(.*?)(?=^--[A-Z_]+--[ \t]*$|\Z)', re.M | re.S)
    _PHPT_INI_SECTION_RE = re.compile(
        r'^--INI--[ \t]*\n(.*?)(?=^--[A-Z_]+--[ \t]*$|\Z)', re.M | re.S)

    @classmethod
    def _seed_php_code(cls, seed: Seed) -> str:
        content = seed.content or ""
        m = cls._PHPT_FILE_SECTION_RE.search(content)
        return m.group(1) if m else content

    @classmethod
    def _seed_ini(cls, seed: Seed) -> str:
        meta = seed.metadata or {}
        if meta.get("configuration"):
            return str(meta["configuration"])
        m = cls._PHPT_INI_SECTION_RE.search(seed.content or "")
        return m.group(1).strip() if m else ""

    def _extract_preamble(self, code: str):
        """Split code into (preamble_lines, rest) where preamble contains declare/namespace."""
        preamble, rest = [], []
        for line in code.splitlines():
            if self._PHP_PREAMBLE_RE.match(line):
                preamble.append(line.strip())
            else:
                rest.append(line)
        return preamble, '\n'.join(rest)

    _PHP_TOPLEVEL_DECL_RE = re.compile(
        r'^(?:(?:abstract|final|readonly)\s+)*'
        r'(?:function\s+&?\s*|class\s+|interface\s+|trait\s+|enum\s+)'
        r'([a-zA-Z_\x80-\xff][a-zA-Z0-9_\x80-\xff]*)')

    def _extract_top_level_names(self, code: str):
        """Functions and classes declared at the top level of `code`.

        Only those can collide between two seeds — a method named `test`
        inside class A and one inside class B coexist. Scanning every
        `function X` regardless of depth (the previous rule) put method
        names into the conflict set, and renaming a method's declaration
        while its `->test()` call sites stay put breaks the donor.
        """
        names = set()
        for stmt in self._split_statements(code):
            # Skip a leading fusion tag / seed comment / attribute so the
            # declaration behind it is still seen.
            head = re.sub(r'^(?:\s*(?://[^\n]*|#(?!\[)[^\n]*|/\*.*?\*/|#\[[^\n]*))*', '', stmt, flags=re.S)
            m = self._PHP_TOPLEVEL_DECL_RE.match(head.lstrip())
            if m:
                names.add(m.group(1))
        return names - self._PHP_SKIP_NAMES

    _PHP_TAG_RE = re.compile(r"\s*//\s*\w+ fusion\s*$", re.M)

    def _drop_verbatim_php_decls(self, code_a: str, code_b: str) -> str:
        """Chained fusion: a donor function/class declaration the host
        already holds verbatim (tags stripped) is dropped, not renamed —
        the host's copy serves the donor's calls ("Cannot redeclare
        function", the remainder of php's combined duplicates)."""
        host = self._PHP_TAG_RE.sub('', code_a)
        stmts = self._split_statements(code_b)
        if not stmts:
            return code_b
        kept, dropped = [], 0
        for stmt in stmts:
            head = re.sub(r'^(?:\s*(?://[^\n]*|#(?!\[)[^\n]*|/\*.*?\*/|#\[[^\n]*))*', '', stmt, flags=re.S)
            text = self._PHP_TAG_RE.sub('', stmt).strip()
            if (self._PHP_TOPLEVEL_DECL_RE.match(head.lstrip()) and len(text) >= 20
                    and text in host):
                dropped += 1
                continue
            kept.append(stmt)
        if not dropped:
            return code_b
        return "\n".join(kept)

    def _resolve_name_conflicts(self, code_a: str, code_b: str) -> str:
        """Rename functions/classes in code_b that clash with names in code_a.

        Two seeds that both declare `function test()` or `class A` — the
        commonest names in a test suite — cannot share a file: "Cannot
        redeclare" is a compile-time fatal, so neither half runs. Renaming
        B's declaration and its references keeps both halves executing.

        The previous pattern excluded a preceding space from the match,
        which is exactly what precedes every declaration (`function test`,
        `class A`, `new A`) — so it never renamed anything but a name at
        the start of a line, and the collisions it was written for were
        left in place. Measured on the phpt corpus, "Cannot redeclare" was
        the fourth-largest failure class of combined fusion.
        """
        code_b = self._drop_verbatim_php_decls(code_a, code_b)
        names_a = self._extract_top_level_names(code_a)
        conflicts = names_a & self._extract_top_level_names(code_b)
        if not conflicts:
            return code_b
        result = code_b
        for name in sorted(conflicts, key=len, reverse=True):
            # A chained fusion fuses the same donor twice, so `name_ffl`
            # may already be declared in the host; take the first suffix
            # that is not.
            new_name = name + '_ffl'
            k = 2
            while new_name in names_a or re.search(rf'\b{re.escape(new_name)}\b', code_a):
                new_name = f"{name}_ffl{k}"
                k += 1
            # Not a variable ($name), a member (->name, ::name), a
            # namespace-qualified part (\name), or text inside quotes.
            result = re.sub(
                rf'(?<![-\w$>.:\'"`\\])\b{re.escape(name)}\b',
                new_name,
                result,
            )
            # A string that is exactly the name is a reference to it —
            # `new ReflectionClass('Foo')`, `class_exists('Foo')`,
            # `call_user_func('test')` — and must follow the rename, or
            # the donor throws "Class Foo does not exist".
            result = re.sub(
                rf'([\'"]){re.escape(name)}\1',
                lambda m: m.group(1) + new_name + m.group(1),
                result,
            )
        return result

    def _instrumentation_classfuzz(self, defined_vars) -> Tuple[str, str, List[str]]:
        if not self.classes: return "", "", []
        _after_instrument = []
        new_vars = []
        try:
            class_info = random.choice(self.classes)
            class_name = class_info['name']
            # Wrap constructor in try/catch — many classes require constructor args.
            pre_str = (
                f"\ntry {{ $cls = new {class_name}(); }}"
                f" catch (\\Throwable $_e) {{ $cls = new stdClass(); }}\n"
            )
            new_vars.append("$cls")
            if class_info['attributes']:
                attr_name = random.choice(class_info['attributes'])
                pre_str += f"try {{ $clsAttr=$cls->{attr_name}; }} catch (\\Throwable $_e) {{}}\n"
                new_vars.append("$clsAttr")
            if class_info['methods']:
                method_info = random.choice(class_info['methods'])
                method_name = method_info['name']
                params_count = method_info['params_count']
                vars_pool = defined_vars if defined_vars else ["'test'", "0"]
                for _ in range(5):
                    args = [random.choice(vars_pool) for _ in range(params_count)]
                    _call = f"$cls->{method_name}({','.join(args)});"
                    _wrapper = f"try {{ {_call} }} catch (\\Throwable $e) {{}};"
                    _after_instrument.append(_wrapper)
                _after_str = '\n'.join(_after_instrument) + '\n'
            else:
                _after_str = ""
            return pre_str, _after_str, new_vars
        except Exception:
            return "", "", []

    def select_random_function(self):
        if not self.apis: return "var_dump", 1
        return random.choice(self.apis)

    def _instrumentation_apifuzz(self, defined_vars):
        if not self.apis: return ""
        _instruments = []
        func, param_num = self.select_random_function()
        vars_pool = defined_vars if defined_vars else ["'test'", "0", "null"]
        for _ in range(5):
            args = []
            for _ in range(param_num):
                args.append(random.choice(vars_pool))
            _call = f"{func}({','.join(args)});"
            _wrapper = f"try {{ {_call} }} catch (\\Throwable $e) {{}};"
            _instruments.append(_wrapper)
        return '\n'.join(_instruments) + '\n'

    # ── Statement Fusion helpers ──────────────────────────────────

    _PHP_VAR_RE = re.compile(r'\$[a-zA-Z_\x80-\xff][a-zA-Z0-9_\x80-\xff]*')
    _PHP_FUNC_CALL_RE = re.compile(r'(?<![->:])\b([a-zA-Z_\x80-\xff][a-zA-Z0-9_\x80-\xff]*)\s*\(')
    _PHP_NEW_RE = re.compile(r'\bnew\s+([a-zA-Z_\x80-\xff][a-zA-Z0-9_\x80-\xff]*)')
    _PHP_ASSIGN_RE = re.compile(r'(\$[a-zA-Z_\x80-\xff][a-zA-Z0-9_\x80-\xff]*)\s*=[^=]')
    _PHP_COMPOUND_KW = re.compile(
        r'^\s*(?:function\s|class\s|interface\s|trait\s|enum\s|abstract\s+class\s'
        r'|if\s*\(|else\s*\{|elseif\s*\(|else\s+if\s*\('
        r'|for\s*\(|foreach\s*\(|while\s*\(|do\s*\{'
        r'|switch\s*\(|match\s*\('
        r'|try\s*\{|catch\s*\(|finally\s*\{)')
    _PHP_NORM_VAR = re.compile(r'\$[a-zA-Z_\x80-\xff][a-zA-Z0-9_\x80-\xff]*')
    _PHP_NORM_STR = re.compile(r"(?:\"[^\"]*\"|'[^']*')")
    _PHP_NORM_NUM = re.compile(r'\b\d+(?:\.\d+)?\b')

    _PHP_CONTINUATION_RE = re.compile(
        r'^\s*(?:catch\s*\(|finally\s*\{|else\s*\{|elseif\s*\(|else\s+if\s*\()')

    _PHP_SPLIT_INTERESTING_RE = re.compile(r'[\\\'"#/<(){};]')
    # _PHP_CONTINUATION_RE without its `^`: Pattern.match(code, k) keeps
    # `^` anchored to the real start of the string, not to k.
    _PHP_CONTINUATION_AT_RE = re.compile(
        r'\s*(?:catch\s*\(|finally\s*\{|else\s*\{|elseif\s*\(|else\s+if\s*\()')

    @classmethod
    def _split_statements(cls, code: str) -> List[str]:
        """Split PHP code into statement units respecting brace/paren depth
        and string literals.  Compound blocks (functions, classes, control
        structures including try/catch/finally and if/elseif/else chains)
        are kept as single units.

        Span-copying scanner: one compiled regex finds the next character
        that can change the splitter's state and the text in between is
        copied as a slice, instead of appending every character of the
        program to a list one at a time under the GIL. Output identical."""
        statements: List[str] = []
        current: List[str] = []
        brace_depth = 0
        paren_depth = 0
        n = len(code)
        find = cls._PHP_SPLIT_INTERESTING_RE.search
        cont = cls._PHP_CONTINUATION_AT_RE

        def _emit():
            stmt = ''.join(current).strip()
            if stmt:
                statements.append(stmt)

        i = 0
        while i < n:
            m = find(code, i)
            if m is None:
                current.append(code[i:])
                break
            j = m.start()
            if j > i:
                current.append(code[i:j])
            ch = code[j]
            nch = code[j + 1] if j + 1 < n else ''
            i = j

            if ch == '\\':
                # Outside a literal a backslash is an ordinary character.
                current.append(ch)
                i += 1
                continue

            if ch == "'" or ch == '"':
                q = ch
                k = j + 1
                while k < n:
                    c = code[k]
                    if c == '\\':
                        k += 2
                        continue
                    if c == q:
                        k += 1
                        break
                    k += 1
                else:
                    k = n
                k = min(k, n)
                current.append(code[j:k])
                i = k
                continue

            # ── comments ──
            if ch == '/' and nch == '/':
                nl = code.find('\n', j)
                k = n if nl == -1 else nl
                current.append(code[j:k])
                i = k
                continue
            if ch == '#' and nch != '[':
                nl = code.find('\n', j)
                k = n if nl == -1 else nl
                current.append(code[j:k])
                i = k
                continue
            if ch == '/' and nch == '*':
                e = code.find('*/', j + 2)
                k = n if e == -1 else e + 2
                current.append(code[j:k])
                i = k
                continue

            # ── heredoc / nowdoc ──
            if ch == '<' and code.startswith('<<<', j):
                current.append('<<<')
                k = j + 3
                tag_start = k
                while k < n and code[k] not in ('\n', '\r'):
                    k += 1
                heredoc_tag = code[tag_start:k].strip().strip("'\"")
                current.append(code[tag_start:k])
                # The body runs to the line that is exactly the tag
                # (followed by `;`, a newline, or only whitespace to EOF).
                p = k
                closed = False
                while p < n:
                    nl = code.find('\n', p)
                    if nl == -1:
                        break
                    rest_start = nl + 1
                    if (code.startswith(heredoc_tag + ';', rest_start)
                            or code.startswith(heredoc_tag + '\n', rest_start)
                            or code[rest_start:].rstrip() == heredoc_tag):
                        # body up to and including this newline, then the tag
                        current.append(code[k:rest_start])
                        e = rest_start + len(heredoc_tag)
                        current.append(code[rest_start:e])
                        if e < n and code[e] == ';':
                            current.append(';')
                            e += 1
                        i = e
                        closed = True
                        break
                    p = nl + 1
                if not closed:
                    current.append(code[k:])
                    i = n
                continue

            if ch == '/' or ch == '#' or ch == '<':
                current.append(ch)
                i += 1
                continue

            current.append(ch)
            if ch == '(':
                paren_depth += 1
            elif ch == ')':
                paren_depth -= 1
            elif ch == '{':
                brace_depth += 1
            elif ch == '}':
                brace_depth -= 1
                if brace_depth <= 0 and paren_depth <= 0:
                    brace_depth = 0
                    k = j + 1
                    while k < n and code[k] in (' ', '\t', '\n', '\r'):
                        k += 1
                    if cont.match(code, k):
                        i += 1
                        continue
                    if k < n and code[k] == ';':
                        current.append(code[j + 1:k + 1])
                        i = k
                    _emit()
                    current = []
                    i += 1
                    continue
            elif ch == ';' and brace_depth <= 0 and paren_depth <= 0:
                _emit()
                current = []
                i += 1
                continue
            i += 1

        leftover = ''.join(current).strip()
        if leftover:
            statements.append(leftover)
        return statements

    def _stmt_defines_uses(self, stmt: str):
        """Return (defines: set, uses: set) for a single PHP statement.
        'defines' = variable assignments + function/class declarations.
        'uses'    = variables and user-defined function/class references
                    that appear but are not the assignment target."""
        defines = set()
        uses = set()

        # Function / class / interface / trait / enum definitions
        for name in self._PHP_FUNC_DEF_RE.findall(stmt):
            if name not in self._PHP_SKIP_NAMES:
                defines.add(name)
        for name in self._PHP_CLASS_DEF_RE.findall(stmt):
            if name not in self._PHP_SKIP_NAMES:
                defines.add(name)

        # Variable assignments: $x = ...
        for m in self._PHP_ASSIGN_RE.finditer(stmt):
            defines.add(m.group(1))

        # All variables referenced
        all_vars = set(self._PHP_VAR_RE.findall(stmt))
        uses |= all_vars

        # Function calls (user-defined, not builtins — we can't distinguish
        # perfectly, but that's fine: extra edges just add ordering constraints)
        for m in self._PHP_FUNC_CALL_RE.finditer(stmt):
            uses.add(m.group(1))

        # new ClassName
        for m in self._PHP_NEW_RE.finditer(stmt):
            uses.add(m.group(1))

        return defines, uses

    def _normalize_stmt(self, stmt: str) -> str:
        """Normalize a statement for similarity comparison:
        strip variable names, string literals, and numeric literals."""
        s = self._PHP_NORM_VAR.sub('$_', stmt)
        s = self._PHP_NORM_STR.sub('"_"', s)
        s = self._PHP_NORM_NUM.sub('0', s)
        return s

    @staticmethod
    def _token_similarity(norm_a: str, norm_b: str) -> float:
        """Jaccard similarity on whitespace-split tokens of normalized statements."""
        toks_a = set(norm_a.split())
        toks_b = set(norm_b.split())
        if not toks_a and not toks_b:
            return 1.0
        intersection = toks_a & toks_b
        union = toks_a | toks_b
        return len(intersection) / len(union) if union else 0.0

    def _dependency_graph_interleave(self, stmts_a: List[str], stmts_b: List[str]) -> List[str]:
        """Interleave statements from seed A and seed B using dependency-graph
        topological sort with token-similarity tie-breaking.

        1. Build a dependency DAG across all statements (A ∪ B).
        2. Topologically sort: at each step, among ready statements (all
           dependencies met), pick the one most similar to the last emitted
           statement (with randomness in the top-k for diversity).
        3. The result is a valid interleaving that respects def-use order
           and clusters structurally similar statements.
        """
        # Tag each statement with its origin for bookkeeping
        tagged = [(s, 'a') for s in stmts_a] + [(s, 'b') for s in stmts_b]
        n = len(tagged)
        if n == 0:
            return []

        # Pre-compute defines/uses and normalized forms
        info = []
        for stmt, origin in tagged:
            defines, uses = self._stmt_defines_uses(stmt)
            norm = self._normalize_stmt(stmt)
            info.append({
                'stmt': stmt,
                'origin': origin,
                'defines': defines,
                'uses': uses,
                'norm': norm,
            })

        # Build dependency edges: stmt j depends on stmt i if j uses
        # something i defines.  We only add the edge to the *last* definer
        # within the same seed to avoid over-constraining across seeds
        # (cross-seed deps don't exist in the original programs).
        # However, for function/class names we add cross-seed edges too,
        # since a call to a function defined in the other seed must come after.
        deps = [set() for _ in range(n)]  # deps[j] = set of indices j depends on

        # Map: name → list of (index, origin) that define it
        def_map: Dict[str, List[Tuple[int, str]]] = {}
        for i, inf in enumerate(info):
            for name in inf['defines']:
                def_map.setdefault(name, []).append((i, inf['origin']))

        for j, inf_j in enumerate(info):
            for name in inf_j['uses']:
                if name not in def_map:
                    continue
                definers = def_map[name]
                for di, d_origin in definers:
                    if di == j:
                        continue
                    # Same-seed edge: always add (preserves original order intent)
                    if d_origin == inf_j['origin']:
                        deps[j].add(di)
                    else:
                        # Cross-seed edge: only for function/class definitions
                        # (not variables — cross-seed variable refs are intentionally
                        # invalid to stress the interpreter)
                        if not name.startswith('$'):
                            deps[j].add(di)

        # Topological sort with similarity tie-breaking
        emitted = [False] * n
        emit_count = [0]  # use list for mutability in nested func
        result: List[str] = []

        # in-degree for each node
        in_degree = [len(d) for d in deps]

        # reverse map: who depends on me
        dependents = [[] for _ in range(n)]
        for j in range(n):
            for di in deps[j]:
                dependents[di].append(j)

        ready = [i for i in range(n) if in_degree[i] == 0]

        last_norm = ""
        while ready:
            if not result:
                pick_idx = random.choice(ready)
            else:
                # Score each ready statement by similarity to the last emitted
                scored = []
                for ri in ready:
                    sim = self._token_similarity(last_norm, info[ri]['norm'])
                    scored.append((sim, ri))
                scored.sort(key=lambda x: -x[0])
                # Pick from top-3 for diversity
                top_k = min(3, len(scored))
                pick_idx = random.choice([s[1] for s in scored[:top_k]])

            ready.remove(pick_idx)
            emitted[pick_idx] = True
            result.append(info[pick_idx]['stmt'])
            last_norm = info[pick_idx]['norm']

            # Unblock dependents
            for dep_j in dependents[pick_idx]:
                in_degree[dep_j] -= 1
                if in_degree[dep_j] == 0 and not emitted[dep_j]:
                    ready.append(dep_j)

        # If there are remaining statements (cycles — shouldn't happen with
        # valid seeds, but be defensive), append them in original order
        for i in range(n):
            if not emitted[i]:
                result.append(info[i]['stmt'])

        return result

    def _stmt_cross_replace_variable(self, code: str, vars_a: List[str], vars_b: List[str]) -> str:
        """Pick one random variable from B's set and replace one random
        occurrence with a random variable from A's set."""
        if not vars_a or not vars_b:
            return code
        var_b = random.choice(vars_b)
        var_a = random.choice(vars_a)
        if var_a == var_b:
            return code
        return replace_random_occurrence(code, var_b, var_a)

    _PHP_BLOCK_HEAD_RE = re.compile(
        r'^\s*(?:function\s|class\s|interface\s|trait\s|enum\s|abstract\s+class\s'
        r'|if\s*\(|elseif\s*\(|else\s*\{'
        r'|for\s*\(|foreach\s*\(|while\s*\(|do\s*\{'
        r'|switch\s*\(|match\s*\('
        r'|try\s*\{|catch\s*\(|finally\s*\{)')

    @staticmethod
    def _find_outermost_brace_body(stmt: str):
        """Find the span of the outermost { body } in a statement.
        Returns (body_start, body_end) indices into stmt where body_start
        is the index after '{' and body_end is the index of the matching '}'.
        Returns None if no brace block found."""
        in_sq = False
        in_dq = False
        escaped = False
        depth = 0
        body_start = -1
        for i, ch in enumerate(stmt):
            if escaped:
                escaped = False
                continue
            if ch == '\\' and (in_sq or in_dq):
                escaped = True
                continue
            if in_sq:
                if ch == "'":
                    in_sq = False
                continue
            if in_dq:
                if ch == '"':
                    in_dq = False
                continue
            if ch == "'":
                in_sq = True
                continue
            if ch == '"':
                in_dq = True
                continue
            if ch == '{':
                depth += 1
                if depth == 1:
                    body_start = i + 1
            elif ch == '}':
                depth -= 1
                if depth == 0 and body_start != -1:
                    return (body_start, i)
        return None

    def _inject_into_block(self, stmts: List[str]) -> List[str]:
        """Pick a random compound block from stmts, inject 1-3 random atomic
        statements (also from stmts) into its body at a random position.
        Returns the modified statement list."""
        candidates = []
        atomic = []
        for idx, s in enumerate(stmts):
            if self._PHP_BLOCK_HEAD_RE.match(s) and '{' in s:
                span = self._find_outermost_brace_body(s)
                if span:
                    body_start, body_end = span
                    body = s[body_start:body_end].strip()
                    if len(body) > 5:
                        candidates.append((idx, body_start, body_end))
            else:
                if s.strip():
                    atomic.append((idx, s))

        if not candidates or not atomic:
            return stmts

        target_idx, body_start, body_end = random.choice(candidates)
        target = stmts[target_idx]
        body = target[body_start:body_end]

        # Pick 1-3 atomic statements (not the target itself) to inject
        donors = [(i, s) for i, s in atomic if i != target_idx]
        if not donors:
            return stmts
        n_inject = min(random.randint(1, 3), len(donors))
        chosen = random.sample(donors, n_inject)
        inject_stmts = [s for _, s in chosen]

        # Find injection point: split body into lines, pick a random line boundary
        body_lines = body.split('\n')
        insert_pos = random.randint(0, len(body_lines))

        # Detect indentation from existing body lines
        indent = "    "
        for ln in body_lines:
            stripped = ln.lstrip()
            if stripped:
                indent = ln[:len(ln) - len(stripped)]
                break

        injected = [indent + s.strip() for s in inject_stmts]
        new_body_lines = body_lines[:insert_pos] + injected + body_lines[insert_pos:]
        new_body = '\n'.join(new_body_lines)

        new_stmt = target[:body_start] + new_body + target[body_end:]
        result = list(stmts)
        result[target_idx] = new_stmt
        return result

    def _statement_fuse(self, clean1: str, clean2: str,
                        vars1: List[str], vars2: List[str]) -> str:
        """Statement fusion: split both seeds into statements, interleave
        via dependency-graph topological sort with similarity tie-breaking,
        optionally inject statements into compound block bodies,
        then cross-replace one variable."""
        stmts_a = self._split_statements(clean1)
        stmts_b = self._split_statements(clean2)

        if not stmts_a and not stmts_b:
            return clean1 + '\n' + clean2

        interleaved = self._dependency_graph_interleave(stmts_a, stmts_b)

        # Block injection pass: inject atomic statements into a compound block body
        if random.random() < 0.3:
            interleaved = self._inject_into_block(interleaved)

        fused_code = '\n'.join(interleaved)

        # Cross-replace one variable from B with one from A
        fused_code = self._stmt_cross_replace_variable(fused_code, vars1, vars2)

        return fused_code

    # Matches goto jump and label statements that break when merged across seeds.
    _PHP_GOTO_RE = re.compile(r'^\s*goto\s+\w+\s*;.*$', re.M)
    _PHP_LABEL_RE = re.compile(r'^\s*\w+\s*:\s*$', re.M)

    _PHP_REOPEN_RE = re.compile(r'<\?(?:php\b|=|(?![a-zA-Z]))')
    _PHP_HEREDOC_RE = re.compile(
        r'<<<[ \t]*(["\']?)([A-Za-z_]\w*)\1[ \t]*\r?\n.*?^[ \t]*\2\b', re.M | re.S)

    def _inline_html_to_echo(self, code: str) -> str:
        """Turn `?> html <?php` spans into `echo 'html';`.

        A .phpt commonly ends with `?>\nDONE` (or `===DONE===`), and a
        few switch in and out of PHP mode mid-file. Once the code sits
        inside a try block, a `?>` ends PHP mode with the block open, and
        the `} catch` that closes it is inline HTML: "Unclosed '{'" on
        every such child. Inline HTML *is* output in PHP, so echoing it
        keeps the program's behaviour while keeping the parser in PHP
        mode. `<?= expr ?>` becomes `echo expr;` for the same reason.
        """
        if '?>' not in code:
            return code
        from core.fusion.state_analysis import _lexical_mask
        mask = _lexical_mask(code, 'php')
        # The shared lexer knows quotes and comments but not heredocs,
        # and `<<<XML ... <?xml version="1.0"?> ... XML;` is a common
        # fixture in DOM/XML tests: the `?>` inside is string content.
        for m in self._PHP_HEREDOC_RE.finditer(code):
            for k in range(m.start(), m.end()):
                mask[k] = False
        out, i, n = [], 0, len(code)
        while i < n:
            j = code.find('?>', i)
            while j != -1 and not mask[j]:
                j = code.find('?>', j + 2)
            if j == -1:
                out.append(code[i:])
                break
            out.append(code[i:j])
            m = self._PHP_REOPEN_RE.search(code, j + 2)
            html = code[j + 2:m.start()] if m else code[j + 2:]
            if html.startswith('\n'):
                html = html[1:]          # the newline right after ?> is eaten by PHP
            if html.strip():
                out.append("\necho '" + html.replace('\\', '\\\\').replace("'", "\\'") + "';\n")
            else:
                out.append("\n")
            if m is None:
                break
            if m.group(0) == '<?=':
                out.append("echo ")
                i = m.end()
                k = code.find('?>', i)
                expr = code[i:k] if k != -1 else code[i:]
                out.append(expr.strip().rstrip(';') + ";")
                i = (k + 2) if k != -1 else n
                # any html after this ?> is handled by the loop
                continue
            i = m.end()
        return "".join(out)

    def clean_php_header_tail(self, phpcode):
        s = phpcode.strip()
        for tag in ("===DONE===", "==DONE==", "Done"):
            if s.endswith(tag): s = s[: -len(tag)]
        s = s.strip()
        if s.startswith('<?php'): s = s[5:].lstrip()
        if s.endswith('?>'):      s = s[:-2].rstrip()
        s = self._inline_html_to_echo(s)
        # Remove goto/label pairs — labels from one seed become dangling when
        # the corresponding goto ends up in the other seed after fusion.
        s = self._PHP_GOTO_RE.sub('', s)
        s = self._PHP_LABEL_RE.sub('', s)
        return '\n' + s + '\n'

    def adhoc_syntax_patch(self, phpt):
        phpt = phpt.replace('echo "Done"\n', 'echo "Done";\n')
        return phpt

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        mode = 'stmt_ab' if self.stmt_fusion else 'df_ab'
        return self._build_fused_test(parent_a, parent_b, mode)

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        """Produce both A->B and B->A variants for the active fusion kind."""
        if self.stmt_fusion:
            return [
                self._build_fused_test(parent_a, parent_b, 'stmt_ab'),
                self._build_fused_test(parent_a, parent_b, 'stmt_ba'),
            ]
        return [
            self._build_fused_test(parent_a, parent_b, 'df_ab'),
            self._build_fused_test(parent_a, parent_b, 'df_ba'),
        ]

    def _build_fused_test(self, parent_a, parent_b, mode):
        """Build a single fused test for a specific mode.
        mode is one of: 'stmt_ab', 'stmt_ba', 'df_ab', 'df_ba'."""
        phpcode1 = self._seed_php_code(parent_a)
        phpcode2 = self._seed_php_code(parent_b)
        meta1 = parent_a.metadata
        meta2 = parent_b.metadata
        variable1 = meta1.get('variables', [])
        variable2 = meta2.get('variables', [])
        dataflow1 = meta1.get('dataflows', [])
        dataflow2 = meta2.get('dataflows', [])
        # Strip the `<?php` / `?>` envelope *before* mutating, as the
        # state and declaration paths already do: mutating first let the
        # spaceship rule turn `<?php` into `<=>?php`.
        clean1 = self.clean_php_header_tail(phpcode1)
        clean2 = self.clean_php_header_tail(phpcode2)
        if self.mutation:
            clean1 = self.mut.mutate(clean1)
            clean2 = self.mut.mutate(clean2)

        preamble1, clean1 = self._extract_preamble(clean1)
        preamble2, clean2 = self._extract_preamble(clean2)
        preamble_lines = list(dict.fromkeys(preamble1 + preamble2))
        preamble_code = '\n'.join(preamble_lines)

        clean2 = self._resolve_name_conflicts(clean1, clean2)

        _pre_cls = ""
        _after_cls = ""
        extra_class_flows = []
        all_vars = variable1 + variable2
        if random.random() < 0.2:
            _pre_cls, _after_cls, class_vars = self._instrumentation_classfuzz(all_vars)
            if class_vars:
                extra_class_flows = [class_vars]
                all_vars.extend(class_vars)

        if mode == 'stmt_ab':
            fused_body = self._statement_fuse(clean1, clean2, variable1, variable2)
            inner = f"{_pre_cls}\n{fused_body}\n"
        elif mode == 'stmt_ba':
            fused_body = self._statement_fuse(clean2, clean1, variable2, variable1)
            inner = f"{_pre_cls}\n{fused_body}\n"
        elif mode == 'df_ab':
            new_code1, new_code2 = self.interleave_code_blocks(
                clean1, clean2, dataflow1, dataflow2,
                extra_flows=extra_class_flows)
            inner = f"{_pre_cls}\n{new_code1}\n{new_code2}\n"
            if (new_code1, new_code2) == (clean1, clean2):
                mode = 'df_none_ab'      # no edge made: the plain combination
        elif mode == 'df_ba':
            new_code2, new_code1 = self.interleave_code_blocks(
                clean2, clean1, dataflow2, dataflow1,
                extra_flows=extra_class_flows)
            inner = f"{_pre_cls}\n{new_code1}\n{new_code2}\n"
            if (new_code1, new_code2) == (clean1, clean2):
                mode = 'df_none_ba'
        else:
            raise ValueError(f"Unknown mode: {mode}")

        _inst_api = ""
        if self.apifuzz and random.random() < 0.2:
            _inst_api = self._instrumentation_apifuzz(all_vars)
        _inst_dump = "\nvar_dump(get_defined_vars());\n"

        inner += f"{_inst_dump}\n{_inst_api}\n{_after_cls}"
        php_body = f"{preamble_code}\n{self._wrap_php_body(inner)}\n"
        fused_file = f"\n--FILE--\n<?php\n{php_body}"
        desc = f"--TEST--\nFused {parent_a.id} + {parent_b.id} ({mode})\n"
        conf = f"\n--INI--\n{self._seed_ini(parent_a)}\n{self._seed_ini(parent_b)}\n{self.random_inis()}\n"
        ext = ""
        if meta1.get('extension') or meta2.get('extension'):
            ext = f"\n--EXTENSION--\n{meta1.get('extension','')}\n{meta2.get('extension','')}\n"
        expect = "\n--EXPECT--\nthis is a flowfusion test\n"
        fused_test = f"{desc}{conf}{ext}{fused_file}{expect}"
        fused_test = re.sub("\n+", "\n", fused_test)
        fused_test = self.adhoc_syntax_patch(fused_test)
        return Seed(content=fused_test, metadata={
            "parents": [parent_a.id, parent_b.id],
            "type": "phpt",
            "mode": mode,
            "dep_dirs": self._dep_dirs(parent_a, parent_b),
            "description": f"Fused {parent_a.id} + {parent_b.id} ({mode})",
        })


class PHPStateFusionStrategy(StateFusion, PHPFusionStrategy):
    """
    State fusion for PHP (core/fusion/state_analysis.py): grafts one seed's
    continuation into the other's state at a profiled *most complex state*
    (resource release / type conversion / exception boundary) rather than
    bridging a single value through --dataflow-fusion's shared variable,
    or interleaving whole statements by dependency graph like PHP's
    existing --state-fusion mode. Picks an intermediate program point in
    each seed instead of only ever combining seeds at their final state,
    per the design's "richer search space" argument for state fusion.
    """

    def _state_prepare(self, host: Seed, donor: Seed):
        host_code = self.clean_php_header_tail(self._seed_php_code(host))
        donor_code = self.clean_php_header_tail(self._seed_php_code(donor))
        if self.mutation:
            host_code = self.mut.mutate(host_code)
            donor_code = self.mut.mutate(donor_code)
        # `declare(strict_types=1)` must be the very first statement and
        # `namespace X;` must precede any code, so both are hoisted out of
        # the bodies and re-emitted at the top of the child — the same
        # rule the dataflow path applies. Interleaving segments with the
        # declare left in place produced "strict_types declaration must be
        # the very first statement" on 9% of state-fusion failures.
        pre_h, host_code = self._extract_preamble(host_code)
        pre_d, donor_code = self._extract_preamble(donor_code)
        preamble = list(dict.fromkeys(pre_h + pre_d))
        return host_code, self._resolve_name_conflicts(host_code, donor_code), preamble

    def _state_assemble(self, preamble, fused_body, host, donor, direction, host_point):
        """Rebuild the .phpt envelope the driver expects, with the fused
        body wrapped so an exception in one half doesn't mask the other."""
        preamble_code = ("\n".join(preamble) + "\n") if preamble else ""
        php_body = f"{preamble_code}{self._wrap_php_body(fused_body)}\n"
        desc = (f"--TEST--\nState-fused {host.id} <- {donor.id} "
                f"({direction}, {host_point.category})\n")
        # The parents' own INI (opcache, memory_limit, error_reporting...)
        # is what their code was written against; the dataflow path
        # already carries it, and without it a seed that needs
        # `opcache.enable_cli=1` fails for a reason unrelated to fusion.
        conf = f"\n--INI--\n{self._seed_ini(host)}\n{self._seed_ini(donor)}\n{self.random_inis()}\n"
        fused_test = re.sub("\n+", "\n",
                            f"{desc}{conf}\n--FILE--\n<?php\n{php_body}"
                            f"\n--EXPECT--\nthis is a flowfusion test\n")
        return self.adhoc_syntax_patch(fused_test)

    def _state_seed_metadata(self, host: Seed, donor: Seed) -> dict:
        return {"type": "phpt", "dep_dirs": self._dep_dirs(host, donor)}


class PHPDeclarationFusionStrategy(DeclarationFusion, PHPFusionStrategy):
    """
    Declaration fusion for PHP: makes an extensible declaration expression
    in one seed refer to a declaration in the other, rather than bridging
    a runtime value. Two primitives:

    - base_ref: inject a donor class/interface name into a host class's
      `implements` list (or interface's `extends` list, which is the only
      form PHP allows for interface-to-interface inheritance).
    - trait_use: insert a `use DonorName;` as the first statement in a
      host class/trait body.

    Both can produce a "fatal error" purely from the class declaration
    executing (unresolvable interface, `use` on a non-trait, incompatible
    method signatures) — no call into the class is needed, matching the
    paper's declare/compile-time trigger for declaration fusion. The
    donor's declaration is placed first so it's defined by the time the
    host's class statement executes (PHP resolves `implements`/`extends`
    when the class declaration runs, same top-to-bottom order as any
    other statement).
    """

    _PHP_CLASS_HEADER_RE = re.compile(
        r'\b(?P<kind>class|interface|trait)\s+(?P<name>[A-Za-z_]\w*)'
        r'(?P<extends>\s+extends\s+[A-Za-z_][\w\\,\s]*?)?'
        r'(?P<implements>\s+implements\s+[A-Za-z_][\w\\,\s]*?)?'
        r'\s*\{'
    )

    @staticmethod
    def _matching_brace(text: str, mask: List[bool], open_pos: int):
        depth = 0
        for i in range(open_pos, len(text)):
            if i >= len(mask) or not mask[i]:
                continue
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
                if depth == 0:
                    return i
        return None

    def _inject_base_ref(self, code: str, donor_name: str):
        matches = list(self._PHP_CLASS_HEADER_RE.finditer(code))
        if not matches:
            return code, False
        m = random.choice(matches)
        brace_pos = m.end() - 1
        kind = m.group('kind')
        if kind == 'trait':
            return code, False  # traits can't extend/implement
        group = 'extends' if kind == 'interface' else 'implements'
        keyword = 'extends' if kind == 'interface' else 'implements'
        if m.group(group):
            new_code = code[:brace_pos].rstrip() + f", {donor_name} " + code[brace_pos:]
        else:
            new_code = code[:brace_pos].rstrip() + f" {keyword} {donor_name} " + code[brace_pos:]
        new_code = self._tag_after(new_code, m.start(), 'declaration')
        return new_code, True

    def _inject_trait_use(self, code: str, donor_name: str):
        from core.fusion.state_analysis import _lexical_mask
        mask = _lexical_mask(code, 'php')
        matches = [m for m in self._PHP_CLASS_HEADER_RE.finditer(code) if m.group('kind') in ('class', 'trait')]
        if not matches:
            return code, False
        m = random.choice(matches)
        brace_pos = m.end() - 1
        close = self._matching_brace(code, mask, brace_pos)
        if close is None:
            return code, False
        insert_at = brace_pos + 1
        new_code = code[:insert_at] + f"\n    use {donor_name};  {self._tag('declaration')}\n" + code[insert_at:]
        return new_code, True

    # Declaration fusion has nothing to do unless the donor declares a
    # class/interface/trait to point the host at. Without this gate the
    # orchestrator spent a full execution on a `decl_none` child — the
    # two seeds merely concatenated — on 53% of iterations of the
    # default three-technique run (measured over 20 min on the phpt
    # corpus). Same rule Clang/Go/Naga already apply.
    _PHP_HAS_DECL_RE = re.compile(r'\b(?:class|interface|trait)\s+[A-Za-z_]\w*', re.M)

    _PHP_PLAIN_CLASS_RE = re.compile(
        r'(?m)^[ \t]*(?:final\s+)?class\s+(?P<name>[A-Za-z_]\w*)\s*\{')
    _PHP_CTOR_RE = re.compile(r'function\s+__construct\s*\(([^)]*)\)')
    _PHP_PUBLIC_METHOD_RE = re.compile(
        r'(?m)^[ \t]*(?:public\s+)?(?:static\s+)?function\s+(?!__)(?P<name>[A-Za-z_]\w*)\s*\(([^)]*)\)')

    @staticmethod
    def _all_defaulted(params: str) -> bool:
        params = params.strip()
        return not params or all('=' in p or p.strip().startswith('...') for p in params.split(','))

    def _instantiable_classes(self, code: str):
        """(name, method) for each plain class (`class X {`: no extends,
        implements, abstract) whose constructor takes no required
        argument; `method` is a public, non-static, non-magic method with
        no required argument, or None."""
        out = []
        for m in self._PHP_PLAIN_CLASS_RE.finditer(code):
            body = code[m.end():]
            nxt = re.search(r'(?m)^[ \t]*(?:abstract\s+|final\s+)*(?:class|interface|trait|enum)\s', body)
            body = body[:nxt.start()] if nxt else body
            cm = self._PHP_CTOR_RE.search(body)
            if cm and not self._all_defaulted(cm.group(1)):
                continue
            method = None
            for mm in self._PHP_PUBLIC_METHOD_RE.finditer(body):
                line = body[body.rfind('\n', 0, mm.start()) + 1:mm.end()]
                if 'static' in line or 'private' in line or 'protected' in line or 'abstract' in line:
                    continue
                if self._all_defaulted(mm.group(2)):
                    method = mm.group('name')
                    break
            out.append((m.group('name'), method))
        return out

    def _inject_instantiate(self, host_code: str, donor_code: str):
        """Host without a class of its own: instantiate a donor class at
        the end of the host's code and call one of its methods — the host
        program now depends on the donor's declaration."""
        cands = self._instantiable_classes(donor_code)
        if not cands:
            return host_code, False
        name, method = random.choice(cands)
        stmts = [f"$ffl_obj = new {name}();  {self._tag('declaration')}", "var_dump($ffl_obj);"]
        if method:
            stmts.append(f"var_dump($ffl_obj->{method}());")
        return host_code.rstrip() + "\n" + "\n".join(stmts) + "\n", True

    def _direction_viable(self, host: Seed, donor: Seed) -> bool:
        d = self._seed_php_code(donor) or ""
        if not self._PHP_HAS_DECL_RE.search(d):
            return False
        h = self._seed_php_code(host) or ""
        return bool(self._PHP_HAS_DECL_RE.search(h)) or bool(self._instantiable_classes(d))

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """The donor declares a class/interface/trait; the host either has
        one to point at the donor's, or the donor has a plain class the
        host can instantiate. The both-sides gate left 3% of pairs viable
        (22% of seeds declare a class)."""
        return self._direction_viable(parent_a, parent_b) or self._direction_viable(parent_b, parent_a)

    def _inject_extends(self, code: str, donor_name: str):
        """`class Host extends DonorClass` on a host class that has no
        superclass yet — the class-to-class declaration dependency."""
        matches = [m for m in self._PHP_CLASS_HEADER_RE.finditer(code)
                   if m.group('kind') == 'class' and not m.group('extends')]
        if not matches:
            return code, False
        m = random.choice(matches)
        # Insert right after the class name (before any implements list).
        at = m.start('name') + len(m.group('name'))
        new_code = code[:at] + f" extends {donor_name}" + code[at:]
        return self._tag_after(new_code, m.start(), 'declaration'), True

    def _build_declaration_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
        host_code = self.clean_php_header_tail(self._seed_php_code(host))
        donor_code = self.clean_php_header_tail(self._seed_php_code(donor))
        if self.mutation:
            host_code = self.mut.mutate(host_code)
            donor_code = self.mut.mutate(donor_code)
        pre_h, host_code = self._extract_preamble(host_code)
        pre_d, donor_code = self._extract_preamble(donor_code)
        preamble_code = "\n".join(dict.fromkeys(pre_h + pre_d))
        donor_code = self._resolve_name_conflicts(host_code, donor_code)

        # (kind, name) of what the donor declares. The slot a name goes
        # into follows its kind — interface -> implements/extends, trait
        # -> use, class -> extends — so the dependency the child declares
        # is one PHP can resolve, and the program runs past its class
        # declarations. Measured with kind ignored, 0 of 10 viable pairs
        # produced a child that got that far: `implements SomeClass` is
        # "cannot implement X - it is not an interface", a compile-time
        # fatal, every time. A kind-mismatched slot is still drawn 20% of
        # the time, since that error path is worth reaching too.
        donor_decls = [(m.group('kind'), m.group('name'))
                       for m in self._PHP_CLASS_HEADER_RE.finditer(donor_code)]
        fused_host = host_code
        technique = 'none'
        if donor_decls:
            donor_kind, donor_name = random.choice(donor_decls)
            by_kind = {'interface': ['base_ref'], 'trait': ['trait_use'],
                       'class': ['extends']}
            if random.random() < 0.8:
                order = by_kind[donor_kind] + [c for c in ('base_ref', 'trait_use', 'extends')
                                               if c not in by_kind[donor_kind]]
            else:
                order = random.sample(['base_ref', 'trait_use', 'extends'], k=3)
            for candidate in order:
                if candidate == 'base_ref':
                    fused_host, applied = self._inject_base_ref(host_code, donor_name)
                elif candidate == 'trait_use':
                    fused_host, applied = self._inject_trait_use(host_code, donor_name)
                else:
                    fused_host, applied = self._inject_extends(host_code, donor_name)
                if applied:
                    technique = candidate
                    break
            else:
                fused_host = host_code
        if technique == 'none':
            fused_host, applied = self._inject_instantiate(host_code, donor_code)
            technique = 'instantiate' if applied else 'none'

        # Donor declarations first: PHP resolves extends/implements/use
        # when the class statement executes, top-to-bottom like any other
        # statement, so the referenced declaration must run first.
        inner = f"{donor_code}\n{fused_host}\n"
        php_body = f"{preamble_code}\n{self._wrap_php_body(inner)}\n"
        fused_file = f"\n--FILE--\n<?php\n{php_body}"
        desc = f"--TEST--\nDeclaration-fused {host.id} <- {donor.id} ({direction}, {technique})\n"
        conf = f"\n--INI--\n{self._seed_ini(host)}\n{self._seed_ini(donor)}\n{self.random_inis()}\n"
        expect = "\n--EXPECT--\nthis is a flowfusion test\n"
        fused_test = re.sub("\n+", "\n", f"{desc}{conf}{fused_file}{expect}")
        fused_test = self.adhoc_syntax_patch(fused_test)

        return Seed(content=fused_test, metadata={
            "parents": [host.id, donor.id],
            "type": "phpt",
            "dep_dirs": self._dep_dirs(host, donor),
            "mode": f"decl_{technique}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({direction})",
        })
