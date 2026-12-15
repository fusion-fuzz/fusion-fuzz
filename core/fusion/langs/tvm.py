"""TVMScript fusion strategies."""

import random
import re
import textwrap

from core.fusion.base import (
    FusionStrategy, Seed, DataflowFusion, DeclarationFusion, StateFusion,
)
from core.fusion.langs.mojo import _mojo_chunks


# ---------------------------------------------------------------------------
# TVM (TVMScript)
# ---------------------------------------------------------------------------
#
# A seed is a Python file: imports, then one `@I.ir_module class Module:`
# whose body holds `@T.prim_func` (TIR) and `@R.function` (Relax)
# functions. Python's `ast` parses it, but the units of fusion are the
# functions inside the class and their typed parameters, so the text model
# reuses the Mojo chunker on the dedented class body.
#
# Types are what make a bridge legal: a TIR parameter is
# `A: T.Buffer((16, 16), "float32")` (or a `T.handle` bound by
# `A = T.match_buffer(a, (16, 16), "float32")`), a Relax parameter is
# `x: R.Tensor((2, 3), "float32")`. A donor buffer is mapped to a host
# buffer of identical shape and dtype; unmatched donor parameters are
# appended to the host signature so the result still verifies.
#
#   dataflow     merged module; the donor's main body appended to the
#                host's with buffers mapped (TIR), or the donor Relax
#                function called on matching host tensors (Relax).
#   state        donor TIR body spliced at a statement boundary of the
#                host body, buffers mapped, allocations and block names
#                suffixed.
#   declaration  merged module with the host calling a donor function:
#                `Module.f_d(A, B)` from TIR, `R.call_tir` from Relax.

_TVM_CLASS_RE = re.compile(r'^(@I\.ir_module[^\n]*\n(?:@[^\n]*\n)*)class\s+(\w+)\s*(?:\([^)]*\))?\s*:\s*\n', re.M)
_TVM_PARAM_RE = re.compile(r'([A-Za-z_]\w*)\s*:\s*(T\.Buffer\(\s*(\([^)]*\)|\[[^\]]*\])\s*,\s*"([a-z0-9]+)"[^)]*\)|T\.handle|R\.Tensor\(\s*(\([^)]*\)|\[[^\]]*\])\s*,\s*"([a-z0-9]+)"\s*\)|[A-Za-z_][\w.]*(?:\([^)]*\))?)')
_TVM_MATCH_BUF_RE = re.compile(r'^\s*([A-Za-z_]\w*)\s*=\s*T\.match_buffer\(\s*([A-Za-z_]\w*)\s*,\s*(\([^)]*\)|\[[^\]]*\])\s*,\s*"([a-z0-9]+)"')
_TVM_DEF_RE = re.compile(r'^def\s+([A-Za-z_]\w*)\s*\((.*?)\)\s*(->\s*[^:]+)?\s*:\s*$', re.S)
_TVM_ALLOC_RE = re.compile(r'^(\s*)([A-Za-z_]\w*)\s*=\s*T\.(?:alloc_buffer|decl_buffer|match_buffer|alloc_shared)\(')
_TVM_BLOCK_RE = re.compile(r'T\.block\(\s*"([^"]*)"')


def _tvm_norm_shape(s):
    return re.sub(r'\s+', '', s).replace("[", "(").replace("]", ")")


class _TVMFunc:
    __slots__ = ("kind", "name", "chunk", "params", "body_lines", "header_idx", "body_indent")

    def __init__(self, kind, name, chunk):
        self.kind, self.name, self.chunk = kind, name, chunk
        self.header_idx = chunk.header_idx
        lines = chunk.lines
        # join a multi-line signature
        j = self.header_idx
        sig = lines[j]
        while j + 1 < len(lines) and not re.search(r'\)\s*(->\s*[^:]+)?\s*:\s*$', sig):
            j += 1
            sig += " " + lines[j].strip()
        self.body_lines = lines[j + 1:]
        m = _TVM_DEF_RE.match(sig.strip())
        raw = m.group(2) if m else ""
        self.params = []
        for pm in _TVM_PARAM_RE.finditer(raw):
            pname, ptype = pm.group(1), pm.group(2)
            if pm.group(3):
                self.params.append((pname, "buffer", _tvm_norm_shape(pm.group(3)), pm.group(4)))
            elif ptype == "T.handle":
                self.params.append((pname, "handle", None, None))
            elif pm.group(5):
                self.params.append((pname, "tensor", _tvm_norm_shape(pm.group(5)), pm.group(6)))
            else:
                self.params.append((pname, "other", None, ptype))
        indents = [len(l) - len(l.lstrip()) for l in self.body_lines if l.strip()]
        self.body_indent = min(indents) if indents else 8

    def buffers(self):
        """[(buffer name, shape, dtype, param name)] for TIR: Buffer params
        plus handles bound by match_buffer."""
        out = []
        handles = {p[0] for p in self.params if p[1] == "handle"}
        for p in self.params:
            if p[1] == "buffer":
                out.append((p[0], p[2], p[3], p[0]))
        for l in self.body_lines:
            m = _TVM_MATCH_BUF_RE.match(l)
            if m and m.group(2) in handles:
                out.append((m.group(1), _tvm_norm_shape(m.group(3)), m.group(4), m.group(2)))
        return out

    def statements(self):
        """Indices of body lines starting a statement at the body's base
        indent, skipping match_buffer/func_attr preludes and else-branches."""
        starts, depth = [], 0
        for i, l in enumerate(self.body_lines):
            s = l.strip()
            if s and (len(l) - len(l.lstrip())) == self.body_indent and depth == 0 and \
                    not re.match(r'(else|elif|except|finally)\b', s) and not s.startswith("#") and \
                    "T.match_buffer" not in s and "T.func_attr" not in s and "T.evaluate(0)" not in s:
                starts.append(i)
            code = re.sub(r'#.*$', '', l)
            code = re.sub(r'"(?:[^"\\]|\\.)*"', '', code)
            depth = max(0, depth + code.count("(") + code.count("[") + code.count("{")
                        - code.count(")") - code.count("]") - code.count("}"))
        return starts


class _TVMModule:
    def __init__(self, code):
        m = _TVM_CLASS_RE.search(code)
        if not m:
            raise ValueError("no @I.ir_module class")
        self.preamble = code[:m.start()]
        self.decorators = m.group(1)
        self.class_name = m.group(2)
        body = code[m.end():]
        ded = textwrap.dedent(body)
        self.body_chunks = _mojo_chunks(ded)
        self.funcs = []
        for c in self.body_chunks:
            if c.kind == "def":
                text = c.text()
                kind = "prim" if "@T.prim_func" in text else ("relax" if "@R.function" in text else "other")
                self.funcs.append(_TVMFunc(kind, c.name, c))

    def render(self, extra_chunks_text=None, replace=None):
        parts = []
        for c in self.body_chunks:
            t = c.text()
            if replace and c in replace:
                t = replace[c]
            parts.append(t)
        if extra_chunks_text:
            parts.extend(extra_chunks_text)
        body = "\n\n".join(p for p in parts if p.strip())
        return self.preamble + self.decorators + "class Module:\n" + textwrap.indent(body, "    ") + "\n"


def _tvm_map_buffers(host_bufs, donor_bufs):
    """donor buffer name -> host buffer name for identical (shape, dtype);
    each host buffer used at most once."""
    free = list(host_bufs)
    mapping = {}
    for dn, ds, dt, _dp in donor_bufs:
        for hb in free:
            if hb[1] == ds and hb[2] == dt:
                mapping[dn] = hb[0]
                free.remove(hb)
                break
    return mapping


def _tvm_rename_words(text, mapping):
    if not mapping:
        return text
    rx = re.compile(r'\b(' + "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True)) + r')\b')
    return rx.sub(lambda m: mapping[m.group(1)], text)


class TVMFusionStrategy(DataflowFusion, FusionStrategy):
    LANGUAGE = "tvm"
    _SUFFIX = "_d"
    _MAX_LINES = 900

    def __init__(self, project_root="projects/tvm", lightweight: bool = False):
        self.project_root = project_root
        self.lightweight = lightweight

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        if parent_a.content.count("\n") + parent_b.content.count("\n") > self._MAX_LINES:
            return False
        return "@I.ir_module" in parent_a.content and "@I.ir_module" in parent_b.content

    # ── shared ─────────────────────────────────────────────────────────

    def _load(self, host, donor):
        try:
            hm, dm = _TVMModule(host.content), _TVMModule(donor.content)
        except ValueError:
            return None, None
        # donor function names get a suffix everywhere in the donor text;
        # one that would still collide with a host name (a child of a
        # child already carries `_d`) gets a numbered one
        host_names = {f.name for f in hm.funcs}
        ren = {}
        for n in {f.name for f in dm.funcs}:
            cand, k = n + self._SUFFIX, 2
            while cand in host_names or cand in ren.values():
                cand, k = f"{n}{self._SUFFIX}{k}", k + 1
            ren[n] = cand
        renamed = _tvm_rename_words(donor.content, ren)
        renamed = renamed.replace(f"{dm.class_name}.", "Module.")
        # a function's exported name lives in a string attribute too, and
        # two functions with the same global_symbol are one ICHECK away
        renamed = re.sub(r'("global_symbol"\s*:\s*")(\w+)(")',
                         lambda m: m.group(1) + ren.get(m.group(2), m.group(2) + self._SUFFIX) + m.group(3),
                         renamed)
        try:
            dm = _TVMModule(renamed)
        except ValueError:
            return None, None
        return hm, dm

    def _donor_body(self, df, mapping, host_locals):
        """Donor body lines re-indented to `indent`, buffers mapped, local
        allocations/blocks suffixed to avoid host collisions."""
        lines = df.body_lines
        # drop the match_buffer lines of mapped handles (the host buffer
        # already exists) and rename the rest
        keep = []
        for l in lines:
            m = _TVM_MATCH_BUF_RE.match(l)
            if m and m.group(1) in mapping:
                continue
            if "T.func_attr" in l:
                continue
            keep.append(l)
        text = "\n".join(keep)
        locs = {m.group(2) for l in keep for m in [_TVM_ALLOC_RE.match(l)] if m}
        ren = dict(mapping)
        for n in locs:
            if n not in ren:
                ren[n] = n + self._SUFFIX
        for hl in host_locals:
            if hl not in ren and re.search(r'\b' + re.escape(hl) + r'\b', text):
                ren.setdefault(hl, hl + self._SUFFIX)
        text = _tvm_rename_words(text, ren)
        text = _TVM_BLOCK_RE.sub(lambda m: f'T.block("{m.group(1)}{self._SUFFIX}"', text)
        out = textwrap.dedent(text).split("\n")
        return out

    def _extend_signature(self, hf, df, mapping):
        """Host header with the donor's unmapped buffer/handle params
        appended; returns (new header line, extra match_buffer lines)."""
        header = hf.chunk.lines[hf.header_idx]
        # find the signature span across lines
        j = hf.header_idx
        sig_lines = [header]
        while not re.search(r'\)\s*(->\s*[^:]+)?\s*:\s*$', " ".join(sig_lines)) and j + 1 < len(hf.chunk.lines):
            j += 1
            sig_lines.append(hf.chunk.lines[j])
        sig = " ".join(s.strip() for s in sig_lines)
        extra, extra_mb = [], []
        donor_bufs = {b[0]: b for b in df.buffers()}
        for pname, pkind, pshape, pdtype in df.params:
            if pkind == "buffer" and pname not in mapping:
                extra.append(f'{pname}: T.Buffer({pshape}, "{pdtype}")')
            elif pkind == "handle":
                bound = [b for b in df.buffers() if b[3] == pname]
                if bound and bound[0][0] in mapping:
                    continue
                extra.append(f"{pname}: T.handle")
                for b in bound:
                    extra_mb.append(f'{b[0]} = T.match_buffer({pname}, {b[1]}, "{b[2]}")')
            elif pkind in ("other", "tensor") and pname not in mapping:
                extra.append(f"{pname}: {pdtype}" if pkind == "other" else f'{pname}: R.Tensor({pshape}, "{pdtype}")')
        if extra:
            sig = re.sub(r'\)\s*(->\s*[^:]+)?\s*:\s*$', lambda m: (", " if "()" not in sig else "") + ", ".join(extra) + ")" + (m.group(1) or "") + ":", sig, count=1) if not sig.rstrip().endswith("():") else sig.replace("()", "(" + ", ".join(extra) + ")", 1)
        return sig, extra_mb, (hf.header_idx, j)

    def _rebuild_func(self, hf, new_sig, span, new_body):
        lines = hf.chunk.lines
        head = lines[:span[0]] + [new_sig]
        ind = " " * hf.body_indent
        body = [ind + l if l.strip() else l for l in new_body]
        return "\n".join(head + body)

    def _child(self, code, host, donor, mode, desc):
        return Seed(content=code, metadata={"parents": [host.id, donor.id], "type": "tvm",
                                            "extension": ".py", "mode": mode, "description": desc})

    def _merged_module(self, hm, dm, replace=None):
        extra = [c.text() for c in dm.body_chunks if c.kind == "def" or "module_attrs" not in c.text()]
        return hm.render(extra_chunks_text=extra, replace=replace)

    # ── TIR body combination shared by dataflow and state ─────────────

    def _combine_tir(self, hm, dm, hf, df, cut):
        host_bufs = hf.buffers()
        mapping = _tvm_map_buffers(host_bufs, df.buffers())
        host_locals = {m.group(2) for l in hf.body_lines for m in [_TVM_ALLOC_RE.match(l)] if m}
        d_body = self._donor_body(df, mapping, host_locals)
        new_sig, extra_mb, span = self._extend_signature(hf, df, mapping)
        h_body = [l[hf.body_indent:] if l.strip() else l for l in hf.body_lines]
        stmts = hf.statements()
        # keep match_buffer/func_attr prelude before any insertion point
        prelude_end = 0
        for i, l in enumerate(h_body):
            if "T.match_buffer" in l or "T.func_attr" in l:
                prelude_end = i + 1
        if cut is None:
            cut = len(h_body)
        else:
            cut = max(cut, prelude_end)
        tag = self._tag("state" if cut < len(h_body) else "dataflow")
        body = h_body[:prelude_end] + extra_mb + h_body[prelude_end:cut] + [tag] + d_body + h_body[cut:]
        new_text = self._rebuild_func(hf, new_sig, span, body)
        return new_text, mapping

    # ── dataflow ───────────────────────────────────────────────────────

    def _build_dataflow_fused(self, host, donor, direction):
        hm, dm = self._load(host, donor)
        if hm is None:
            return None
        h_prims = [f for f in hm.funcs if f.kind == "prim"]
        d_prims = [f for f in dm.funcs if f.kind == "prim"]
        h_relax = [f for f in hm.funcs if f.kind == "relax"]
        d_relax = [f for f in dm.funcs if f.kind == "relax"]
        if h_prims and d_prims and (not h_relax or random.random() < 0.5):
            hf, df = random.choice(h_prims), random.choice(d_prims)
            new_text, mapping = self._combine_tir(hm, dm, hf, df, None)
            extra = [c.text() for c in dm.body_chunks if c.kind == "def" and c is not df.chunk]
            code = hm.render(extra_chunks_text=extra, replace={hf.chunk: new_text})
            return self._child(code, host, donor, f"df_{direction}",
                               f"TVM dataflow {host.id}+{donor.id}: {df.name} appended to {hf.name}, {len(mapping)} buffers shared")
        if h_relax and d_relax:
            hf = random.choice(h_relax)
            df = random.choice(d_relax)
            call = self._relax_call(hf, df)
            code = self._merged_module(hm, dm, replace=({hf.chunk: call[0]} if call else None))
            return self._child(code, host, donor, f"df_{direction}",
                               f"TVM dataflow {host.id}+{donor.id}: relax {df.name} {'called from' if call else 'merged into'} {hf.name}")
        code = self._merged_module(hm, dm)
        return self._child(code, host, donor, f"df_{direction}", f"TVM module merge {host.id}+{donor.id}")

    def _relax_call(self, hf, df):
        """Host relax body with `lv = Module.df(args)` inserted, args being
        host params of identical R.Tensor signature; None if not typable."""
        host_params = [(n, s, d) for n, k, s, d in hf.params if k == "tensor"]
        args = []
        for n, k, s, d in df.params:
            if k != "tensor":
                return None
            cands = [hp for hp in host_params if hp[1] == s and hp[2] == d]
            if not cands:
                return None
            args.append(random.choice(cands)[0])
        ind = " " * hf.body_indent
        stmt = f"{ind}ffl_call{self._SUFFIX} = Module.{df.name}({', '.join(args)})  {self._tag('dataflow')}"
        lines = hf.chunk.lines
        # insert after the signature, before the body (dataflow blocks are
        # fine to precede: the call is a plain binding)
        j = hf.header_idx
        while j + 1 < len(lines) and not re.search(r'\)\s*(->\s*[^:]+)?\s*:\s*$', " ".join(lines[hf.header_idx:j + 1])):
            j += 1
        new = lines[:j + 1] + [stmt] + lines[j + 1:]
        return ("\n".join(new),)


class TVMStateFusionStrategy(StateFusion, TVMFusionStrategy):
    def _build_state_fused(self, host, donor, direction):
        hm, dm = self._load(host, donor)
        if hm is None:
            return None
        h_prims = [f for f in hm.funcs if f.kind == "prim"]
        d_prims = [f for f in dm.funcs if f.kind == "prim"]
        if not h_prims or not d_prims:
            return None
        hf, df = random.choice(h_prims), random.choice(d_prims)
        stmts = hf.statements()
        if not stmts:
            return None
        cut = random.choice(stmts)
        new_text, mapping = self._combine_tir(hm, dm, hf, df, cut)
        extra = [c.text() for c in dm.body_chunks if c.kind == "def" and c is not df.chunk]
        code = hm.render(extra_chunks_text=extra, replace={hf.chunk: new_text})
        return self._child(code, host, donor, f"state_{direction}",
                           f"TVM state {host.id}+{donor.id}: {df.name} spliced into {hf.name} at {cut}, {len(mapping)} buffers shared")


class TVMDeclarationFusionStrategy(DeclarationFusion, TVMFusionStrategy):
    def _build_declaration_fused(self, host, donor, direction):
        hm, dm = self._load(host, donor)
        if hm is None:
            return None
        d_prims = [f for f in dm.funcs if f.kind == "prim"]
        h_prims = [f for f in hm.funcs if f.kind == "prim"]
        h_relax = [f for f in hm.funcs if f.kind == "relax"]
        if not d_prims:
            return None
        df = random.choice(d_prims)
        dbufs = df.buffers()
        if h_relax and random.random() < 0.6:
            hf = random.choice(h_relax)
            host_t = [(n, s, d) for n, k, s, d in hf.params if k == "tensor"]
            if len(dbufs) < 2 or [p for p in df.params if p[1] not in ("buffer", "handle")]:
                return None
            ins, out = dbufs[:-1], dbufs[-1]
            args = []
            for _bn, s, d, _p in ins:
                c = [hp for hp in host_t if hp[1] == s and hp[2] == d]
                if not c:
                    return None
                args.append(random.choice(c)[0])
            ind = " " * hf.body_indent
            stmt = (f"{ind}ffl_tir{self._SUFFIX} = R.call_tir(Module.{df.name}, ({', '.join(args)},), "
                    f'out_sinfo=R.Tensor({out[1]}, "{out[2]}"))  {self._tag("declaration")}')
            lines = hf.chunk.lines
            j = hf.header_idx
            while j + 1 < len(lines) and not re.search(r'\)\s*(->\s*[^:]+)?\s*:\s*$', " ".join(lines[hf.header_idx:j + 1])):
                j += 1
            new = "\n".join(lines[:j + 1] + [stmt] + lines[j + 1:])
            code = self._merged_module(hm, dm, replace={hf.chunk: new})
            return self._child(code, host, donor, f"decl_{direction}",
                               f"TVM declaration {host.id}+{donor.id}: R.call_tir(Module.{df.name})")
        if not h_prims:
            return None
        hf = random.choice(h_prims)
        mapping = _tvm_map_buffers(hf.buffers(), dbufs)
        if [p for p in df.params if p[1] not in ("buffer", "handle")]:
            return None
        args = []
        for pname, pkind, _s, _d in df.params:
            bn = pname if pkind == "buffer" else next((b[0] for b in dbufs if b[3] == pname), None)
            if bn is None or bn not in mapping:
                return None
            args.append(mapping[bn])
        stmts = hf.statements()
        h_body = [l[hf.body_indent:] if l.strip() else l for l in hf.body_lines]
        cut = random.choice(stmts + [len(h_body)]) if stmts else len(h_body)
        call = f"Module.{df.name}({', '.join(args)})  {self._tag('declaration')}"
        body = h_body[:cut] + [call] + h_body[cut:]
        header = hf.chunk.lines[hf.header_idx]
        new_sig, _mb, span = self._extend_signature(hf, df, {b[0]: b[0] for b in dbufs})
        new_text = self._rebuild_func(hf, header if span[1] == span[0] else " ".join(s.strip() for s in hf.chunk.lines[span[0]:span[1] + 1]), span, body)
        extra = [c.text() for c in dm.body_chunks if c.kind == "def"]
        code = hm.render(extra_chunks_text=extra, replace={hf.chunk: new_text})
        return self._child(code, host, donor, f"decl_{direction}",
                           f"TVM declaration {host.id}+{donor.id}: {call[:50]}")
