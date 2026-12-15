"""Haskell fusion strategies."""

import random
import re
from typing import List

from core.fusion.mutation import HaskellMutator
from core.fusion.base import (
    FusionStrategy, Seed, pick_occurrence_count, DeclarationFusion, StateFusion,
)


class HaskellFusionStrategy(FusionStrategy):

    # See FusionStrategy._DATAFLOW_KEYWORDS: renaming one of these rewrites
    # every declaration in the file at once, which fails deterministically
    # rather than by chance.
    _DATAFLOW_KEYWORDS = frozenset({
        "module", "where", "import", "data", "newtype", "type", "class",
        "instance", "deriving", "let", "in", "case", "of", "if", "then",
        "else", "do", "return", "main", "IO", "Int", "Integer", "Double",
        "Float", "Bool", "Char", "String", "True", "False", "Maybe", "Just",
        "Nothing", "Either", "Left", "Right", "putStrLn", "print", "show",
    })
    """
    Haskell-Specific Fusion Strategy.

    `self.dataflow_fusion` is the only mode `fuse()`/`fuse_bidirectional()`
    pick (dataflow fusion, below). A second, concurrent-racing mode
    ('state_ab'/'state_ba') is also implemented in `_build_fused_test()`
    but has no caller anymore — kept for reference/reuse, not currently
    wired to any CLI flag or entry point. See HaskellStateFusionStrategy
    below for the actual `--state-fusion` strategy, which is a different
    mechanism entirely: it grafts a donor's continuation into a profiled
    most-complex-state point rather than racing two whole programs
    concurrently.

    - Dataflow fusion ('df_ab'/'df_ba'): a value harvested from the source
      seed is written into a shared top-level CAF (an `unsafePerformIO`'d
      IORef) and spliced into a numeric-literal position in the
      destination seed via `fromInteger`, so the splice type-unifies with
      almost any Num context. Exercises GHC's constant folding, CAF
      sharing, and unsafePerformIO duplication-under-optimization paths.

    - Concurrent-racing mode ('state_ab'/'state_ba', currently unreachable):
      builds a harness where both seeds' entry actions would run
      *concurrently* via forkIO, racing on one shared top-level
      IORef/MVar/TVar cell (kind picked from whichever stateful
      construct, if any, the seeds themselves already use).
      NOTE: projects/haskell/driver.py is compile-only (`ghc -fno-code`,
      never links or runs the program), so today this harness is only
      ever type-checked — it exercises GHC's handling of concurrent-
      looking code (closures captured by forkIO, CAF/unsafePerformIO
      typing, MVar/STM API usage), not actual runtime races. The fused
      program is still shaped for real races (forkIO + shared cell + a
      System.Timeout-bounded join) in case the driver ever switches back
      to executing.

    Both modes: strip module headers, merge imports/pragmas, rename `main`
    to a unique per-seed entry point (synthesizing one if a seed had none),
    rename colliding top-level declarations in B, and wrap each entry
    action in `try` so one seed's ordinary runtime exception doesn't
    prevent the other from running (relevant if the driver ever executes
    fused output; harmless dead code under compile-only fuzzing).
    """

    _HS_KEYWORDS = frozenset({
        'data', 'newtype', 'type', 'class', 'instance', 'where', 'let', 'in',
        'do', 'if', 'then', 'else', 'case', 'of', 'import', 'module',
        'deriving', 'infixl', 'infixr', 'infix', 'foreign', 'default',
        'family', 'forall', 'main', 'True', 'False', 'Nothing', 'Just',
        'Left', 'Right',
    })

    # Typeclass methods / Prelude staples — never rename these even if a
    # seed happens to define a same-named top-level binding, since renaming
    # inside an `instance ... where` block would break the instance.
    _HS_SKIP_RENAME = frozenset({
        'show', 'showsPrec', 'showList', 'read', 'readsPrec',
        'compare', 'max', 'min', 'fmap', 'pure', 'return',
        'mempty', 'mappend', 'toEnum', 'fromEnum', 'succ', 'pred',
        'minBound', 'maxBound', 'foldr', 'foldl', 'foldMap', 'traverse',
        'sequence', 'id', 'const', 'map', 'filter', 'length', 'head',
        'tail', 'init', 'last', 'div', 'mod', 'quot', 'rem', 'negate',
        'abs', 'signum', 'fromInteger', 'toInteger', 'fromRational',
        'toRational',
    })

    # MULTILINE: without it `^` only matched at the very start of the
    # file, so any seed opening with a comment (`-- |`, a licence block)
    # kept its `module X where` and the fused file had two — "parse error
    # on input 'module'" was 25-38% of every strategy's failures.
    _MODULE_HEADER_RE = re.compile(r'^\s*module\s+.*?\bwhere\b[ \t]*\n?', re.DOTALL | re.MULTILINE)
    _IMPORT_LINE_RE = re.compile(r'^\s*import\s+.*$', re.MULTILINE)
    # Only file-header pragmas are hoisted above `module Main where`. An
    # INLINE/UNPACK/SPECIALIZE pragma belongs where it stands, and moved
    # to the top it is a parse error.
    _PRAGMA_RE = re.compile(r'\{-#\s*(?:LANGUAGE|OPTIONS_GHC|OPTIONS)\b.*?#-\}', re.DOTALL)
    _MAIN_DEF_RE = re.compile(r'^main\s*(?:::|=)', re.MULTILINE)
    # The value alternative must not swallow a declaration keyword: with
    # `data Fun = Fun Int` the first branch captured `data` (dropped as a
    # keyword) and the type name never reached the collision set —
    # "Multiple declarations of 'Fun'" was 31% of Haskell's combined
    # failures, every chained donor type coming in twice.
    _TOPLEVEL_RE = re.compile(
        r"^(?:data|newtype|type)\s+(?:family\s+|instance\s+)?([A-Z][A-Za-z0-9_']*)"
        r"|^class\s+(?:.*=>\s*)?([A-Z][A-Za-z0-9_']*)"
        r"|^(?!(?:data|newtype|type|class|instance|import|module|infix[lr]?|deriving|default|foreign|pattern)\b)"
        r"([a-z_][A-Za-z0-9_']*)\s*(?:::|[^=\n]*=)",
        re.MULTILINE,
    )
    _INT_LIT_RE = re.compile(r"(?<![A-Za-z0-9_.'])[0-9]+(?![A-Za-z0-9_.'])")

    # Per-kind templates for the shared mutable cell used by state fusion
    # (and, fixed to 'ioref', by dataflow fusion). Kept generic over
    # IORef/MVar/TVar so `state_handles` metadata can steer which
    # primitive gets exercised.
    _STATE_KIND_INFO = {
        'ioref': {
            'type': 'IORef Integer',
            'create': 'unsafePerformIO (newIORef 0)',
            'write': lambda shared, v: f"writeIORef {shared} ({v})",
            'read': lambda shared: f"readIORef {shared}",
            'import': "import Data.IORef",
        },
        'mvar': {
            'type': 'MVar Integer',
            'create': 'unsafePerformIO (newMVar 0)',
            'write': lambda shared, v: f"modifyMVar_ {shared} (\\_ -> return ({v}))",
            'read': lambda shared: f"readMVar {shared}",
            'import': "import Control.Concurrent.MVar",
        },
        'tvar': {
            'type': 'TVar Integer',
            'create': 'unsafePerformIO (newTVarIO 0)',
            'write': lambda shared, v: f"atomically (writeTVar {shared} ({v}))",
            'read': lambda shared: f"readTVarIO {shared}",
            'import': "import Control.Concurrent.STM",
        },
    }

    _HS_IDENT_RE = re.compile(r"\b[a-z_][A-Za-z0-9_']*\b")

    LANGUAGE = "haskell"

    def __init__(self, project_root="projects/haskell",
                 lightweight: bool = False):
        self.project_root = project_root
        self.mut = HaskellMutator()
        self.dataflow_fusion = True
        self.state_fusion = False
        self.all_fusion = False
        # literal site as before (always type-safe via `fromInteger`),
        # falling back to a random identifier when body has none; 10% of
        # the time, skip straight to substituting a random identifier's
        # occurrences with the raw bridge expression — deliberately risking
        # a type mismatch to stress GHC's type-checker diagnostics. Off by
        # default — behavior is unchanged from before this flag existed
        # (always the type-safe integer-literal splice, or no-op).
        # Dataflow fusion here is already on-the-fly (_harvest_int_literal
        # scans the seed directly, no cached metadata), so this is a no-op
        # for fuse() — it only exists so HaskellStateFusionStrategy (which
        # inherits this __init__) can read self.lightweight.
        self.lightweight = lightweight

    # ------------------------------------------------------------------
    # Seed processing
    # ------------------------------------------------------------------

    _HS_TOP_DEF_RE = re.compile(r"^([a-z_][\w']*)(?:\s+[\w'()\[\],_]+)*\s*(?:=(?!=)|::|\|)", re.M)

    def _visible_dataflow_names(self, code: str):
        """Top-level bindings (column 0, `name args = ...` / `name ::`):
        what another top-level definition can refer to; a `where`/`let`
        local is not ("Variable not in scope")."""
        # The entry action (`main`, renamed `fflMain_<uid>` by
        # _process_seed) is IO () and never a dataflow target; counting
        # it made a main-only seed look like it had a donor name.
        return {n for n in self._HS_TOP_DEF_RE.findall(code)
                if n not in self._HS_KEYWORDS and not n.startswith("fflMain_")}

    # Top-level type signatures: `name :: Type` at column 0.
    _HS_SIG_RE = re.compile(r"^([a-z_][\w']*)\s*::\s*(.+?)\s*$", re.M)
    _TYPED_RENAME_SHARE = 0.9

    def _filter_dataflow_names(self, code: str, names):
        """Values only: a capitalised name is a constructor, type or class
        (`Show` drawn as a value: "Data constructor out of scope"), and the
        generated `fflMain_<uid>` entry actions have type IO () and never
        fit an expression slot."""
        return [n for n in names if n and n[0].islower() and not n.startswith("fflMain_")]

    def _dataflow_replace(self, code: str, old: str, new: str, allow_head: bool = False) -> str:
        """Rename *uses* of `old`, never its definition or signature line
        (both start at column 0 in Haskell): renaming the binding without
        its signature is "type signature lacks an accompanying binding" by
        construction, the largest dataflow failure class. A name with no
        use sites is left untouched. `allow_head`: the typed branches pass
        it when both names are functions of the same arity -- redirecting
        `old x y` to `new x y` is then a real call edge."""
        def _is_use(mm):
            ls = code.rfind('\n', 0, mm.start()) + 1
            before = code[ls:mm.start()]
            after = code[mm.end():code.find('\n', mm.end()) if code.find('\n', mm.end()) != -1 else len(code)]
            if '--' in before or '{-#' in before:
                return False                # comment / pragma (`{-# NOINLINE x #-}`)
            if before.endswith('`') and code[mm.end():mm.end() + 1] == '`':
                return False                # infix application head (x `seq` y)
            if re.match(r'\s*(?:[\w\'\s(),_\[\]]*?)::', after):
                return False                                   # signature
            # Type-level positions: a `type`/`data`/`class`/`instance`
            # line, an annotation after `::`/`forall`, or the continuation
            # of a multi-line signature (previous line ends in `->`, `=>`
            # or `::`) -- a value name there is "Not in scope: type
            # variable" (4% of the dataflow failures).
            if re.match(r'(?:type|data|newtype|class|instance|deriving|pattern)\b', before.lstrip()):
                return False
            if '::' in before or re.search(r'\bforall\b', before):
                return False
            if not before.strip():
                prev = code[:ls].rstrip()
                prev_line = prev[prev.rfind('\n') + 1:].strip()
                if prev_line.endswith(('->', '=>', '::')):
                    return False
                if prev_line.endswith('.') and re.search(r'\bforall\b', code[max(0, ls - 400):ls]):
                    return False                               # `forall a b.` continuation
            head = before.strip()
            # Equation head at any depth (`f a b =`, `let loop a b =`,
            # `where go x =`), a bind (`x <- act`) or a guard head: the
            # occurrence is the function or one of its argument patterns.
            if (re.match(r"^(?:(?:let|where)\s+)?[\w'()\[\],_@:\s]*$", head)
                    and re.match(r'(?:\s+[\w\'()\[\],_@:]+)*\s*(?:=(?!=)|\||<-)', after)):
                return False
            # Case-alternative or lambda pattern (`Left e ->`, `\e ->`):
            # renaming the binder leaves its body's uses unbound
            # ("Variable not in scope: e :: SomeException").
            if (re.match(r'(?:\s+[\w\'()\[\],_@]+)*\s*->', after)
                    and re.match(r'^[\\\w\'()\[\],_@:\s]*$', head)):
                return False
            # Applied to an argument (`old x`, `old (y)`): the head of an
            # application is a function use; a value put there is
            # "Couldn't match expected type" (29% of the dataflow failures).
            if (not allow_head and re.match(r'[ \t]+(?:[a-z_(\[\d"\'][\w\'"]*|\(|\[)', after)
                    and not re.match(r'[ \t]+(?:`|[-+*/<>=!&|.$]|::|then|else|of|in|where|do\b)', after)):
                return False
            return True

        uses = [mm for mm in re.finditer(rf'(?<![\w\'])' + re.escape(old) + r'(?![\w\'])', code)
                if _is_use(mm)]
        if not uses:
            # Only a definition and its signature: renaming those makes a
            # duplicate of A's binding, never an edge. Leave B alone.
            return code
        k = min(pick_occurrence_count(), len(uses))
        original = code
        for mm in sorted(random.sample(uses, k), key=lambda x: x.start(), reverse=True):
            code = code[:mm.start()] + new + code[mm.end():]
        return self._realign_layout(original, code)

    # Only the dataflow strategy is gated; the state/declaration
    # subclasses set this to False (same pattern as Swift/WGSL).
    _GATE_ON_VISIBLE = True
    _UNGATED_SHARE = 0.1

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """A dataflow rename needs a top-level binding to donate on at
        least one side; two main-only seeds (the LLM-translated corpus)
        have none, and every draw was "Variable not in scope". Such pairs
        go to state/declaration fusion, with a 10% allowance kept for the
        error paths."""
        if not self._GATE_ON_VISIBLE:
            return super().is_viable_pair(parent_a, parent_b)
        if (self._visible_dataflow_names(parent_a.content or "")
                or self._visible_dataflow_names(parent_b.content or "")):
            return True
        return random.random() < self._UNGATED_SHARE

    def rename_across(self, code_a: str, code_b: str, names_a=None, names_b=None):
        """Dataflow rename with the type signatures in view: when A and B
        both give `name :: T` for candidates with the *same* T, prefer
        that pair — the renamed use then type-checks, and the edge is a
        real value flow rather than an immediate type error (the partial
        rename of a binding without its signature was most of Haskell's
        dataflow failures). 10% of the draws keep the untyped choice."""
        names_a = self._filter_dataflow_names(code_a, names_a or self._dataflow_names(code_a))
        names_b = self._filter_dataflow_names(code_b, names_b or self._dataflow_names(code_b))
        # The co-occurrence group of A is every token on a line, imported
        # library functions included (`readIORef`, `hSetBuffering`, `try`:
        # "applied to too few arguments" / "Couldn't match expected type",
        # 15% of the dataflow failures). When the group holds none of A's
        # own top-level bindings, draw from those bindings instead -- the
        # base class's visible-name preference has nothing to prefer
        # otherwise. 5% of the draws keep the raw group (error paths).
        visible = self._visible_dataflow_names(code_a)
        if not visible:
            # A has no top-level binding of its own (the LLM-translated
            # seeds keep everything inside `main`): any name it donates
            # is a `let`/`where` local, out of scope beside B ("Variable
            # not in scope", 39% of the dataflow failures). Donate in the
            # other direction when B has one -- the edge then runs from
            # B's binding into A's use, which is just as much a fusion.
            # 10% of such draws keep the raw pool for the error paths.
            if self._visible_dataflow_names(code_b):
                if random.random() < self._VISIBLE_RENAME_SHARE:
                    new_b, new_a = self.rename_across(code_b, code_a, names_b, names_a)
                    return new_a, new_b
            elif random.random() < self._VISIBLE_RENAME_SHARE:
                return code_a, code_b     # neither side has a legal donor: no edge to make
        elif not any(n in visible for n in names_a) and random.random() < self._VISIBLE_RENAME_SHARE:
            names_a = self._filter_dataflow_names(code_a, sorted(visible)) or names_a
        # B candidates must be *used* somewhere (a bare definition gives
        # nothing to rewire).
        used_b = [n for n in names_b if self._dataflow_replace(code_b, n, n + "_probe") != code_b]
        names_b = used_b or names_b
        sig_a = {k: re.sub(r'\s+', ' ', v) for k, v in self._HS_SIG_RE.findall(code_a)}
        sig_b = {k: re.sub(r'\s+', ' ', v) for k, v in self._HS_SIG_RE.findall(code_b)}
        # Signed top-level names on both sides (not only the group's
        # names, which are mostly locals without a signature: the
        # identical-signature path fired for 0 of 167 renames).
        signed_b = [n for n in sig_b if n in set(names_b) or self._dataflow_replace(code_b, n, n + "_probe", allow_head=True) != code_b]
        signed_a = sorted(set(names_a) | (set(sig_a) & set(visible or [])))
        pairs = [(a, b) for a in signed_a for b in signed_b
                 if a != b and a in sig_a and b in sig_b and sig_a[a] == sig_b[b]]
        if pairs and random.random() < self._TYPED_RENAME_SHARE:
            random.shuffle(pairs)
            for var_a, var_b in pairs[:6]:
                renamed = self._dataflow_replace(code_b, var_b, var_a, allow_head=True)
                if renamed != code_b:
                    return code_a, self._tag_renamed_lines(code_b, renamed)
        # No identical signatures: at least keep the *kind* -- a function
        # (`->` in its signature) for a function, a value for a value. A
        # function dropped into `print x` / `show x` is "No instance for
        # Show (a -> b)" (12% of the dataflow failures); the untyped draw
        # stays for names without a signature.
        def _is_fn(name, sig, code):
            if sig is not None:
                return bool(re.search(r'->', re.sub(r'\([^()]*\)|\[[^\[\]]*\]', '', sig)))
            # No signature: a definition head with argument patterns
            # (`name x y = ...`) is a function, `name = ...` a value; an
            # imported name (no definition at all) stays unknown.
            m = re.search(r'^' + re.escape(name) + r'([^\n=]*?)=(?!=)\s*([^\n]*)', code, re.M)
            if not m:
                return None
            if m.group(1).strip():
                return True
            # A value: its literal kind when it has one (`x = 3`, `s = "a"`,
            # `xs = [..]`), so 3 pairs with 3 and "a" with "b".
            init = m.group(2).strip()
            if re.match(r'^-?\d+$', init):
                return 'num'
            if re.match(r'^-?\d+\.\d+', init):
                return 'frac'
            if init.startswith('"'):
                return 'str'
            if init.startswith('['):
                return 'list'
            if init in ('True', 'False'):
                return 'bool'
            return False
        # Pools for the kinded stage: the group names (measured: widening
        # them to every top-level binding of A and every used name of B
        # took dataflow 21.6/18.9 -> 15.6/15.8 (r08m/r08n) -- the extra
        # pairs were mostly locals of B whose kind the head heuristic
        # misreads).
        # Plus B's signed top-level names: their kind comes from the
        # signature, which is reliable (the reverted widening added
        # locals whose kind the head heuristic misreads).
        pool_a = list(dict.fromkeys(list(names_a) + [n for n in signed_a if n in sig_a]))
        pool_b = list(dict.fromkeys(list(names_b) + signed_b))
        kind_a = {a: _is_fn(a, sig_a.get(a), code_a) for a in pool_a}
        kind_b = {b: _is_fn(b, sig_b.get(b), code_b) for b in pool_b}
        kinded = [(a, b) for a in pool_a for b in pool_b
                  if a != b and kind_a[a] is not None and kind_a[a] == kind_b[b]]
        def _arity(sig):
            return len(re.findall(r'->', re.sub(r'\([^()]*\)|\[[^\[\]]*\]', '', sig or '')))
        if kinded and random.random() < self._TYPED_RENAME_SHARE:
            random.shuffle(kinded)
            for var_a, var_b in kinded[:6]:
                # Two functions of the same arity: the call itself may be
                # redirected (`f x y` -> `g x y`).
                both_fn = (kind_a[var_a] is True and var_a in sig_a and var_b in sig_b
                           and _arity(sig_a[var_a]) == _arity(sig_b[var_b]))
                renamed = self._dataflow_replace(code_b, var_b, var_a, allow_head=both_fn)
                if renamed != code_b:
                    return code_a, self._tag_renamed_lines(code_b, renamed)
        return super().rename_across(code_a, code_b, names_a, names_b)


    # A layout keyword with the block's first item on the same line: the
    # block's indentation is the column of that item, so any rename that
    # changes the length of the text before it (`main = do print foo` ->
    # `fflMain_<uid> = do print foo`) moves the column while the block's
    # remaining lines stay put -- "Unexpected do block in function
    # application" / parse errors on every one-line-`do` main (3% of the
    # dataflow failures, the seeds' commonest `main` shape after `main = do`).
    _HS_LAYOUT_OPEN_RE = re.compile(r'(?<![\w\'])(?:do|mdo|where|let|of)[ \t]+(?=\S)|\\case[ \t]+(?=\S)')

    @classmethod
    def _realign_layout(cls, before: str, after: str) -> str:
        """`after` is `before` with some same-line-count substitutions;
        shift the continuation lines of every layout block opened on a
        changed line by the amount its first item moved."""
        old_lines = before.split('\n')
        new_lines = after.split('\n')
        if len(old_lines) != len(new_lines):
            return after
        i = 0
        while i < len(new_lines):
            old, new = old_lines[i], new_lines[i]
            if old != new:
                mo = cls._HS_LAYOUT_OPEN_RE.search(old)
                mn = cls._HS_LAYOUT_OPEN_RE.search(new)
                delta = (mn.end() - mo.end()) if (mo and mn) else 0
                head = len(new) - len(new.lstrip())
                if delta:
                    j = i + 1
                    while j < len(new_lines):
                        ln = new_lines[j]
                        if not ln.strip():
                            j += 1
                            continue
                        ind = len(ln) - len(ln.lstrip())
                        if ind <= head:
                            break
                        if delta > 0:
                            new_lines[j] = ' ' * delta + ln
                        else:
                            new_lines[j] = ln[min(-delta, ind - head - 1):]
                        j += 1
                    i = j
                    continue
            i += 1
        return '\n'.join(new_lines)

    def _process_seed(self, code: str, uid: str) -> dict:
        pragmas = [p.strip() for p in self._PRAGMA_RE.findall(code)]
        code = self._PRAGMA_RE.sub('', code)
        code = self._MODULE_HEADER_RE.sub('', code, count=1)

        imports = [ln.strip() for ln in self._IMPORT_LINE_RE.findall(code)]
        code = self._IMPORT_LINE_RE.sub('', code)

        had_main = bool(self._MAIN_DEF_RE.search(code))
        main_name = f"fflMain_{uid}"
        code = self._realign_layout(code, re.sub(r'\bmain\b', main_name, code))

        toplevel = set()
        for m in self._TOPLEVEL_RE.finditer(code):
            name = m.group(1) or m.group(2) or m.group(3)
            if name:
                toplevel.add(name)
        toplevel -= self._HS_KEYWORDS
        toplevel.discard(main_name)

        return {
            "pragmas": pragmas,
            "imports": imports,
            "body": code.strip(),
            "had_main": had_main,
            "main_name": main_name,
            "toplevel_names": toplevel,
        }

    _HS_TAG_RE = re.compile(r"\s*--\s*\w+ fusion\s*$", re.M)
    _HS_DECL_HEAD_RE = re.compile(r"^(?:data|newtype)\s+(?:instance\s+)?([A-Z][\w']*)[^\n]*", re.M)

    def _hs_top_blocks(self, body: str):
        """(start, end) of each top-level block: a column-0 line plus its
        indented continuation lines."""
        spans, start, pos = [], None, 0
        for line in body.splitlines(keepends=True):
            if line.strip() and not line[:1].isspace():
                if start is not None:
                    spans.append((start, pos))
                start = pos
            pos += len(line)
        if start is not None:
            spans.append((start, pos))
        return spans

    def _drop_verbatim_hs_blocks(self, host_body: str, body_b: str) -> str:
        """Chained fusion: a donor block the host already holds verbatim
        (tags stripped) is dropped instead of renamed — renaming the type
        left its constructors and record fields duplicated ("Multiple
        declarations of 'Red'", 38 of 191 combined failures)."""
        dropped = set()
        if not host_body:
            return body_b, dropped
        host = self._HS_TAG_RE.sub('', host_body)
        out, cut = [], 0
        for a, b in self._hs_top_blocks(body_b):
            text = self._HS_TAG_RE.sub('', body_b[a:b]).strip()
            if len(text) >= 12 and re.match(r"(?:data|newtype|type|class|instance)\b", text) and text in host:
                out.append(body_b[cut:a])
                cut = b
                m = re.match(r"(?:data|newtype|type|class)\s+(?:family\s+|instance\s+)?(?:.*=>\s*)?([A-Z][\w']*)", text)
                if m:
                    dropped.add(m.group(1))
                    dropped |= self._hs_type_members(text + "\n", m.group(1))
        out.append(body_b[cut:])
        return "".join(out), dropped

    def _hs_type_members(self, body: str, type_name: str):
        """Constructors and record fields declared by `data/newtype
        type_name` in `body`."""
        members = set()
        for a, b in self._hs_top_blocks(body):
            block = body[a:b]
            m = self._HS_DECL_HEAD_RE.match(block)
            if not m or m.group(1) != type_name or '=' not in block:
                continue
            rhs = block.split('=', 1)[1]
            rhs = re.sub(r"\bderiving\b.*", "", rhs, flags=re.S)
            for con in re.finditer(r"(?:^|\||=)\s*([A-Z][\w']*)", rhs):
                members.add(con.group(1))
            for fld in re.finditer(r"(?:\{|,)\s*([a-z_][\w']*)\s*::", rhs):
                members.add(fld.group(1))
        return members

    def _rename_collisions(self, names_a: set, body_b: str, names_b: set, uid_b: str,
                           host_body: str = "") -> str:
        body_b, dropped = self._drop_verbatim_hs_blocks(host_body, body_b)
        # A dropped block's names now mean the host's copy: renaming B's
        # remaining uses of them would point at nothing ("Not in scope:
        # type constructor", 29 of 198 after the first version of this).
        collisions = (names_b & names_a) - self._HS_SKIP_RENAME - self._HS_KEYWORDS - dropped
        # A colliding type drags its constructors and record fields along
        # when the host declares the same ones (`data Color = Red | Blue`
        # in both seeds: renaming `Color` alone leaves two `Red`s).
        for t in [c for c in collisions if c[:1].isupper()]:
            for mem in self._hs_type_members(body_b, t):
                if host_body and re.search(r"(?<![\w'])" + re.escape(mem) + r"(?![\w'])", host_body):
                    collisions.add(mem)
        collisions -= self._HS_SKIP_RENAME | self._HS_KEYWORDS | dropped
        if not collisions:
            return body_b
        uid_safe = re.sub(r'[^a-zA-Z0-9]', '_', uid_b)
        for name in sorted(collisions, key=len, reverse=True):
            # Chained fusion feeds the same donor in again: `foo_b<uid>` is
            # then already a host name, so the suffix must be new there too.
            new = f"{name}_b{uid_safe}"
            k = 2
            while host_body and re.search(r'\b' + re.escape(new) + r'\b', host_body):
                new = f"{name}_b{uid_safe}{k}"
                k += 1
            body_b = re.sub(r'\b' + re.escape(name) + r'\b', new, body_b)
        return self._rename_operator_collisions(host_body, body_b)

    # Top-level operator definitions: `(.~) :: ...`, `(.~) a b = ...` and
    # the infix form `a .~ b = ...`. Identifier-based collision renaming
    # cannot see them ("Multiple declarations of `.~`", 3 of 36 in the
    # combined-mode sample).
    _HS_OP_CHARS = r"!#$%&*+./<=>?@\\^|\-~:"
    _HS_OP_DEF_RE = re.compile(r"^(?:\(([" + _HS_OP_CHARS + r"]+)\)\s*(?:::|[\w'\s]*=(?!=))"
                               r"|[a-z_][\w']*\s+([" + _HS_OP_CHARS + r"]+)\s+[a-z_][\w']*\s*=(?!=))", re.M)
    _HS_RESERVED_OPS = {"=", "|", "->", "<-", "::", "=>", "..", "@", "~", "\\", "-", "!"}

    @classmethod
    def _hs_top_operators(cls, body: str) -> set:
        ops = set()
        for m in cls._HS_OP_DEF_RE.finditer(body):
            op = m.group(1) or m.group(2)
            if op and op not in cls._HS_RESERVED_OPS and not op.startswith("--"):
                ops.add(op)
        return ops

    @classmethod
    def _rename_operator_collisions(cls, host_body: str, body_b: str) -> str:
        if not host_body:
            return body_b
        shared = cls._hs_top_operators(host_body) & cls._hs_top_operators(body_b)
        for op in sorted(shared, key=len, reverse=True):
            bound = r"(?<![" + cls._HS_OP_CHARS + r"])" + re.escape(op) + r"(?![" + cls._HS_OP_CHARS + r"])"
            k = 1
            while True:
                new = op + ("~" if op[-1] != "~" else "+") * k
                if new not in host_body and new not in body_b:
                    break
                k += 1
            body_b = re.sub(bound, new, body_b)
        return body_b

    def _uniquify_main(self, host_body: str, proc: dict) -> None:
        """Give the donor's `fflMain_<uid>` a new name when the host (a
        child of an earlier fusion with the same donor) has it already."""
        name = proc['main_name']
        if not re.search(r'\b' + re.escape(name) + r'\b', host_body):
            return
        k = 2
        while re.search(r'\b' + re.escape(f"{name}_{k}") + r'\b', host_body):
            k += 1
        proc['body'] = self._realign_layout(
            proc['body'], re.sub(r'\b' + re.escape(name) + r'\b', f"{name}_{k}", proc['body']))
        proc['main_name'] = f"{name}_{k}"

    def _build_entry_action(self, name: str, had_main: bool, nullary_bindings: list) -> str:
        """
        Return an extra top-level decl (possibly empty) providing
        `name :: IO ()`. If the seed already declared `main`, it was
        already renamed to `name` by _process_seed and nothing more is
        needed. Otherwise synthesize a small IO action that forces one of
        the seed's pure top-level bindings (if any) through `show`, so GHC
        still exercises the seed's declarations even without an original
        `main`.
        """
        if had_main:
            return ""
        if nullary_bindings:
            probe = random.choice(nullary_bindings)
            return (
                f"{name} :: IO ()\n"
                f"{name} = do\n"
                f"  r <- try (evaluate (length (show ({probe})))) :: IO (Either SomeException Int)\n"
                f"  case r of\n"
                f"    Left e -> putStrLn (\"probe error: \" ++ show (e :: SomeException))\n"
                f"    Right n -> putStrLn (\"probe len: \" ++ show n)\n"
            )
        return f"{name} :: IO ()\n{name} = return ()\n"

    # ------------------------------------------------------------------
    # Bridge helpers
    # ------------------------------------------------------------------

    def _harvest_int_literal(self, body: str, default: str = "1") -> str:
        matches = self._INT_LIT_RE.findall(body)
        return random.choice(matches) if matches else default


    def _pick_shared_kind(self, meta_a: dict, meta_b: dict) -> str:
        for meta in (meta_a, meta_b):
            handles = meta.get('state_handles') or []
            if handles:
                return handles[0].get('kind', 'ioref')
        return random.choice(['ioref', 'mvar', 'tvar'])

    # ------------------------------------------------------------------
    # Fusion build
    # ------------------------------------------------------------------

    def _build_fused_test(self, parent_a: Seed, parent_b: Seed, mode: str) -> Seed:
        code_a, code_b = parent_a.content, parent_b.content
        meta_a, meta_b = parent_a.metadata, parent_b.metadata

        if self.mut:
            code_a = self.mut.mutate(code_a)
            code_b = self.mut.mutate(code_b)

        uid_a = re.sub(r'[^a-zA-Z0-9]', '_', str(parent_a.id))
        uid_b = re.sub(r'[^a-zA-Z0-9]', '_', str(parent_b.id))

        proc_a = self._process_seed(code_a, uid_a)
        proc_b = self._process_seed(code_b, uid_b)

        body_a = proc_a['body']
        self._uniquify_main(body_a, proc_b)
        self._uniquify_main(proc_b['body'], proc_a)
        body_a = proc_a['body']
        body_b = self._rename_collisions(proc_a['toplevel_names'], proc_b['body'], proc_b['toplevel_names'], uid_b,
                                         host_body=body_a)

        entry_a = self._build_entry_action(proc_a['main_name'], proc_a['had_main'], meta_a.get('nullary_bindings', []))
        entry_b = self._build_entry_action(proc_b['main_name'], proc_b['had_main'], meta_b.get('nullary_bindings', []))

        pragmas = sorted(set(proc_a['pragmas']) | set(proc_b['pragmas']))
        seed_imports = sorted(set(proc_a['imports']) | set(proc_b['imports']))
        base_imports = ["import Control.Exception (SomeException, evaluate, try)"]

        is_state = mode.startswith('state_')
        src_first = mode.endswith('_ab')  # True: A is the bridge/state "source"

        src_body, dst_body = (body_a, body_b) if src_first else (body_b, body_a)
        src_name = proc_a['main_name'] if src_first else proc_b['main_name']
        dst_name = proc_b['main_name'] if src_first else proc_a['main_name']
        meta_src = meta_a if src_first else meta_b

        if is_state:
            base_imports += [
                "import Control.Concurrent (forkIO)",
                "import Control.Concurrent.MVar (newEmptyMVar, putMVar, takeMVar)",
                "import System.Timeout (timeout)",
                "import System.IO.Unsafe (unsafePerformIO)",
            ]
            kind = self._pick_shared_kind(meta_a, meta_b)
            info = self._STATE_KIND_INFO[kind]
            base_imports.append(info['import'])

            shared = f"fflShared_{uid_a}_{uid_b}"
            shared_decl = (
                f"{{-# NOINLINE {shared} #-}}\n"
                f"{shared} :: {info['type']}\n"
                f"{shared} = {info['create']}\n"
            )
            seed_val = self._harvest_int_literal(src_body)
            dst_lit = self._harvest_int_literal(dst_body, seed_val)
            write_src = info['write'](shared, seed_val)
            read_expr = info['read'](shared)

            main_body = (
                "main :: IO ()\n"
                "main = do\n"
                f"  {write_src}\n"
                "  doneA <- newEmptyMVar\n"
                "  doneB <- newEmptyMVar\n"
                "  _ <- forkIO (do\n"
                f"    _ <- (try ({src_name}) :: IO (Either SomeException ()))\n"
                "    putMVar doneA ())\n"
                "  _ <- forkIO (do\n"
                f"    v <- {read_expr}\n"
                f"    {info['write'](shared, f'v + ({dst_lit})')}\n"
                f"    _ <- (try ({dst_name}) :: IO (Either SomeException ()))\n"
                "    putMVar doneB ())\n"
                "  _ <- timeout (3 * 1000000) (takeMVar doneA)\n"
                "  _ <- timeout (3 * 1000000) (takeMVar doneB)\n"
                f"  finalVal <- {read_expr}\n"
                "  putStrLn (\"FFL shared state final: \" ++ show finalVal)\n"
            )
        else:
            # Dataflow fusion: rename a name in the destination body to one
            # from the source body. Both bodies land in the same `module
            # Main`, so a top-level name from the source really is in scope
            # at the destination's use site — when the types line up the
            # value crosses; when they do not, GHC rejects it, which drives
            # type checking and error recovery instead.
            #
            # This replaced a shared `IORef Integer` written before the two
            # seeds ran and read back through `unsafePerformIO` spliced
            # into a pure expression position. That construction was the
            # Haskell spelling of the bridge variable every other language
            # also had; all of them are gone (see
            # FusionStrategy.rename_across).
            shared_decl = ""
            before = (src_body, dst_body)
            src_body, dst_body = self.rename_across(src_body, dst_body)
            if (src_body, dst_body) == before:
                # No legal donor on either side (main-only seeds): the
                # child is the plain combination, reported as such so the
                # measurement does not count it as a fused program.
                mode = mode.replace('df_', 'df_none_', 1) if mode.startswith('df_') else f"{mode}_none"
            if src_first:
                body_a, body_b = src_body, dst_body
            else:
                body_a, body_b = dst_body, src_body

            main_body = (
                "main :: IO ()\n"
                "main = do\n"
                f"  r1 <- (try ({src_name}) :: IO (Either SomeException ()))\n"
                "  case r1 of\n"
                "    Left e -> putStrLn (\"A: \" ++ show (e :: SomeException))\n"
                "    Right _ -> return ()\n"
                f"  r2 <- (try ({dst_name}) :: IO (Either SomeException ()))\n"
                "  case r2 of\n"
                "    Left e -> putStrLn (\"B: \" ++ show (e :: SomeException))\n"
                "    Right _ -> return ()\n"
            )

        all_imports = sorted(set(base_imports) | set(seed_imports))

        sections = ["module Main where"]
        if pragmas:
            # LANGUAGE pragmas must appear before the module header.
            sections.insert(0, "\n".join(pragmas))
        sections.append("\n".join(all_imports))
        sections.append(shared_decl)
        sections.append(f"-- === Seed A: {parent_a.id} ===\n{body_a}")
        if entry_a:
            sections.append(entry_a)
        sections.append(f"-- === Seed B: {parent_b.id} ===\n{body_b}")
        if entry_b:
            sections.append(entry_b)
        sections.append(main_body)

        final_content = "\n\n".join(s for s in sections if s.strip())

        return Seed(
            content=final_content,
            metadata={
                "parents": [parent_a.id, parent_b.id],
                "type": "haskell",
                "mode": mode,
                "description": f"Fused {parent_a.id} + {parent_b.id} ({mode})",
            },
        )

    def fuse(self, parent_a: Seed, parent_b: Seed) -> Seed:
        if self.state_fusion:
            mode = random.choice(['state_ab', 'state_ba'])
        else:
            mode = random.choice(['df_ab', 'df_ba'])
        return self._build_fused_test(parent_a, parent_b, mode)

    def fuse_bidirectional(self, parent_a: Seed, parent_b: Seed) -> List[Seed]:
        """Produce both A->B and B->A variants for the active fusion kind."""
        if self.state_fusion:
            return [
                self._build_fused_test(parent_a, parent_b, 'state_ab'),
                self._build_fused_test(parent_a, parent_b, 'state_ba'),
            ]
        return [
            self._build_fused_test(parent_a, parent_b, 'df_ab'),
            self._build_fused_test(parent_a, parent_b, 'df_ba'),
        ]


class HaskellStateFusionStrategy(StateFusion, HaskellFusionStrategy):
    """
    State fusion for Haskell using core/fusion/state_analysis.py's profiled
    splice points (`hClose`, `fromIntegral`, a `catch`/`throw`
    boundary), distinct from HaskellFusionStrategy's own 'state_ab'/
    'state_ba' modes (a *concurrent* forkIO race on a shared cell — see
    that class's docstring). This strategy instead grafts the donor's
    continuation directly into the host's body as text, at the host's
    splice point, then runs the fused single action —
    structurally closer to how the other languages' state fusion works.

    Splice-point selection: unlike the other languages (a live-
    variable-count analysis, see core/fusion/state_analysis.py), Haskell always
    just picks any random line — pattern-bound names (function arguments,
    case alternatives, do-binds) are Haskell's real equivalent of "many
    variables," but its layout-based scoping (where/let-in/do blocks
    scoped by indentation, not braces) makes tracking where those go out
    of scope too unreliable to be worth it, so this doesn't try; it's
    independent of --pre-analysis (no richer analysis to fall back to
    here regardless of the flag).

    CAVEAT: this is the least-verified of the state-fusion strategies —
    no local `ghc` was available to check the grafted output against
    Haskell's indentation-sensitive layout rule (unlike Clang, which was
    checked against real g++). It's built on the same reindent-to-host-
    column mechanism that's structurally sound for Python's layout rule,
    but Haskell's layout algorithm has more edge cases (e.g. `where`
    clauses, multi-equation function definitions) that a donor
    continuation could still trip. Also, projects/haskell/driver.py is
    compile-only (`ghc -fno-code`), so even a successful run here only
    exercises the type-checker, not actual execution.
    """
    _GATE_ON_VISIBLE = False


    #: Haskell's layout-based scoping doesn't fit the live-variable model,
    #: so its splice point is a uniformly random line regardless of
    #: --pre-analysis (see the class docstring).
    STATE_FORCE_LIGHTWEIGHT = True

    def _state_prepare(self, host: Seed, donor: Seed):
        host_code, donor_code = host.content, donor.content
        if self.mut:
            host_code = self.mut.mutate(host_code)
            donor_code = self.mut.mutate(donor_code)

        uid_host = re.sub(r'[^a-zA-Z0-9]', '_', str(host.id))
        uid_donor = re.sub(r'[^a-zA-Z0-9]', '_', str(donor.id))
        proc_host = self._process_seed(host_code, uid_host)
        proc_donor = self._process_seed(donor_code, uid_donor)

        body_host = proc_host['body']
        self._uniquify_main(body_host, proc_donor)
        # A main-less seed's synthesized `fflMain_<uid>` entry lives in
        # the child; when that seed comes back as the *host* of a later
        # step its entry is synthesized again under the same name.
        self._uniquify_main(proc_donor['body'], proc_host)
        body_host = proc_host['body']
        body_donor = self._rename_collisions(proc_host['toplevel_names'], proc_donor['body'],
                                             proc_donor['toplevel_names'], uid_donor,
                                             host_body=body_host)
        context = {
            "pragmas": sorted(set(proc_host['pragmas']) | set(proc_donor['pragmas'])),
            "imports": sorted({"import Control.Exception (SomeException, evaluate, try)"}
                              | set(proc_host['imports']) | set(proc_donor['imports'])),
            "entry": self._build_entry_action(proc_host['main_name'], proc_host['had_main'],
                                              host.metadata.get('nullary_bindings', [])),
            "main_name": proc_host['main_name'],
        }
        return body_host, body_donor, context

    def _state_assemble(self, context, fused_body, host, donor, direction, host_point):
        main_body = (
            "main :: IO ()\n"
            "main = do\n"
            f"  r <- (try ({context['main_name']}) :: IO (Either SomeException ()))\n"
            "  case r of\n"
            "    Left e -> putStrLn (\"error: \" ++ show (e :: SomeException))\n"
            "    Right _ -> return ()\n"
        )
        sections = ["module Main where"]
        if context["pragmas"]:
            sections.insert(0, "\n".join(context["pragmas"]))
        sections.append("\n".join(context["imports"]))
        sections.append(f"-- === State-fused: host {host.id} <- donor {donor.id} "
                        f"({host_point.category}) ===\n{fused_body}")
        if context["entry"]:
            sections.append(context["entry"])
        sections.append(main_body)
        return "\n\n".join(sec for sec in sections if sec.strip())


class HaskellDeclarationFusionStrategy(DeclarationFusion, HaskellFusionStrategy):
    """
    Declaration fusion for Haskell: injects a donor-declared typeclass as
    an extra superclass constraint on a host typeclass
    (`class Foo a where` -> `class DonorClass a => Foo a where`) — the
    Haskell analogue of Rust's supertrait injection. GHC's instance
    resolution and superclass-satisfaction checking is a purely static,
    declare-time process (no call needed): a class with an unsatisfiable
    or self-referential superclass context fails to even be accepted,
    independent of whether anything ever uses it.
    """
    _GATE_ON_VISIBLE = False


    _HS_CLASS_HEADER_RE = re.compile(
        r'^(?P<indent>[ \t]*)class\s+'
        r'(?P<ctx>\([^)]*\)\s*=>\s*)?'
        r'(?P<name>[A-Za-z_]\w*)\s+(?P<tyvar>[a-z]\w*)\b'
        r'[^\n]*?\bwhere\b',
        re.MULTILINE,
    )

    def _inject_superclass(self, code: str, donor_class_name: str):
        matches = list(self._HS_CLASS_HEADER_RE.finditer(code))
        if not matches:
            return code, False
        m = random.choice(matches)
        tyvar = m.group('tyvar')
        if m.group('ctx'):
            ctx = m.group('ctx')
            close_paren = ctx.rfind(')')
            if close_paren == -1:
                return code, False
            new_ctx = ctx[:close_paren] + f", {donor_class_name} {tyvar}" + ctx[close_paren:]
            new_code = code[:m.start('ctx')] + new_ctx + code[m.end('ctx'):]
        else:
            insert_pos = m.start('name')
            new_code = code[:insert_pos] + f"{donor_class_name} {tyvar} => " + code[insert_pos:]
        new_code = self._tag_after(new_code, m.start(), 'declaration')
        return new_code, True

    # `data T a b = ...` / `newtype T = ...` at column 0.
    _HS_DATA_RE = re.compile(r'^(?:data|newtype)\s+([A-Z]\w*)((?:\s+[a-z]\w*)*)\s*(?:=|where|$)', re.M)

    def _derive_donor_class(self, code: str, donor_class_name: str):
        """Second injection slot: a host `data`/`newtype` type gets a
        standalone `deriving anyclass instance DonorClass (T a ..)` — the
        host type now has to satisfy the donor class's superclasses and
        kind, which GHC checks at declaration time (DeriveAnyClass,
        DerivingStrategies and StandaloneDeriving pragmas are added by the
        caller)."""
        types = list(self._HS_DATA_RE.finditer(code))
        if not types:
            return code, False
        m = random.choice(types)
        head = m.group(1) + m.group(2).rstrip()
        inst = f"({head})" if m.group(2).strip() else head
        line = f"deriving anyclass instance {donor_class_name} {inst}  {self._tag('declaration')}"
        return code.rstrip("\n") + "\n" + line + "\n", True

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        """One seed must declare a typeclass (the donor); the other must
        have a slot for it — a class header that receives the superclass
        constraint, or a `data`/`newtype` type that derives the class.
        Without a gate 65% of default-run iterations produced a
        `decl_none` child (the two seeds merely concatenated); with the
        class-only gate one pair in 300 was viable."""
        return self._direction_viable(parent_a, parent_b) or self._direction_viable(parent_b, parent_a)

    # `data T = C | D ...` with no type parameter and a nullary first
    # constructor: a value of it can be written without knowing anything
    # else about the type.
    _HS_NULLARY_DATA_RE = re.compile(r"^data\s+([A-Z][\w']*)\s*=\s*([A-Z][\w']*)\s*(?=\||$|deriving\b|--)", re.M)

    def _value_donor_types(self, body: str):
        return [(m.group(1), m.group(2)) for m in self._HS_NULLARY_DATA_RE.finditer(body)]

    def _inject_value(self, body_host: str, type_name: str, con: str, uid: str):
        """Third slot, for a host with neither a class nor a data type: a
        top-level value of the donor's type, forced with `seq` so the
        host's module type-checks against the donor's declaration. The
        class-only gate left 3% of pairs viable (6% of seeds declare a
        class); 11% declare a nullary-constructor data type."""
        v = f"fflVal_{uid}"
        lines = (f"{v} :: {type_name}  {self._tag('declaration')}\n{v} = {con}\n"
                 f"fflUse_{uid} :: ()\nfflUse_{uid} = {v} `seq` ()\n")
        return body_host.rstrip("\n") + "\n\n" + lines, True

    def _direction_viable(self, host: Seed, donor: Seed) -> bool:
        h, d = host.content or "", donor.content or ""
        has_class = lambda t: bool(self._HS_CLASS_HEADER_RE.search(t))
        has_slot = lambda t: has_class(t) or bool(self._HS_DATA_RE.search(t))
        return (has_class(d) and has_slot(h)) or bool(self._value_donor_types(d))

    def _build_declaration_fused(self, host: Seed, donor: Seed, direction: str) -> Seed:
        host_code, donor_code = host.content, donor.content
        if self.mut:
            host_code = self.mut.mutate(host_code)
            donor_code = self.mut.mutate(donor_code)

        uid_host = re.sub(r'[^a-zA-Z0-9]', '_', str(host.id))
        uid_donor = re.sub(r'[^a-zA-Z0-9]', '_', str(donor.id))

        proc_host = self._process_seed(host_code, uid_host)
        proc_donor = self._process_seed(donor_code, uid_donor)

        body_host = proc_host['body']
        # The other two paths pass the host body; without it there is no
        # verbatim-block drop and no constructor/field renaming, so a
        # chained donor's `data Color = Red | Blue` came in a second time
        # with only the type suffixed ("Multiple declarations of `Red`",
        # the largest combined-mode class at 20%).
        self._uniquify_main(body_host, proc_donor)
        self._uniquify_main(proc_donor['body'], proc_host)
        body_host = proc_host['body']
        body_donor = self._rename_collisions(proc_host['toplevel_names'], proc_donor['body'],
                                              proc_donor['toplevel_names'], uid_donor,
                                              host_body=body_host)

        donor_class_names = [m.group('name') for m in self._HS_CLASS_HEADER_RE.finditer(body_donor)]
        fused_host, applied, how = body_host, False, 'none'
        if donor_class_names:
            donor_name = random.choice(donor_class_names)
            if self._HS_CLASS_HEADER_RE.search(body_host) and random.random() < 0.5:
                fused_host, applied = self._inject_superclass(body_host, donor_name)
                how = 'superclass'
            if not applied:
                fused_host, applied = self._derive_donor_class(body_host, donor_name)
                how = 'anyclass' if applied else 'none'
            if not applied:
                fused_host, applied = self._inject_superclass(body_host, donor_name)
                how = 'superclass' if applied else 'none'
        if not applied:
            value_types = self._value_donor_types(body_donor)
            if value_types:
                t, con = random.choice(value_types)
                fused_host, applied = self._inject_value(body_host, t, con, uid_donor[:8])
                how = 'value' if applied else 'none'

        entry_host = self._build_entry_action(proc_host['main_name'], proc_host['had_main'],
                                               host.metadata.get('nullary_bindings', []))

        pragmas = sorted(set(proc_host['pragmas']) | set(proc_donor['pragmas']))
        if how == 'anyclass':
            pragmas = sorted(set(pragmas) | {"{-# LANGUAGE DeriveAnyClass #-}",
                                             "{-# LANGUAGE DerivingStrategies #-}",
                                             "{-# LANGUAGE StandaloneDeriving #-}"})
        seed_imports = sorted(set(proc_host['imports']) | set(proc_donor['imports']))
        base_imports = ["import Control.Exception (SomeException, evaluate, try)"]
        all_imports = sorted(set(base_imports) | set(seed_imports))

        main_body = (
            "main :: IO ()\n"
            "main = do\n"
            f"  r <- (try ({proc_host['main_name']}) :: IO (Either SomeException ()))\n"
            "  case r of\n"
            "    Left e -> putStrLn (\"error: \" ++ show (e :: SomeException))\n"
            "    Right _ -> return ()\n"
        )

        sections = ["module Main where"]
        if pragmas:
            sections.insert(0, "\n".join(pragmas))
        sections.append("\n".join(all_imports))
        sections.append(f"-- === Donor typeclasses: {donor.id} ===\n{body_donor}")
        sections.append(f"-- === Declaration-fused host: {host.id} ===\n{fused_host}")
        if entry_host:
            sections.append(entry_host)
        sections.append(main_body)

        final_content = "\n\n".join(s for s in sections if s.strip())

        return Seed(content=final_content, metadata={
            "parents": [host.id, donor.id],
            "type": "haskell",
            "mode": f"decl_{how}_{direction}",
            "description": f"Declaration-fused {host.id} <- {donor.id} ({direction})",
        })
