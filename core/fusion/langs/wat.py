"""WebAssembly text (wabt, wasmedge, wamr) fusion strategies."""

import random
import re

from core.fusion.base import (
    FusionStrategy, Seed, DataflowFusion, DeclarationFusion, StateFusion,
)


# ---------------------------------------------------------------------------
# WebAssembly text (wabt / wasmedge / wamr)
# ---------------------------------------------------------------------------
#
# All three work on core/syntax/wat.py's canonical form, where every
# reference is by name, so a merge is a rename and a concatenation (see
# that module's docstring). What the three add on top of the merge:
#
#   dataflow     a value the host computes reaches the donor: right after a
#                host `local.set $x` (type T) the value is also written to a
#                fresh global, and one donor instruction that pushed a T out
#                of nothing (`T.const`, `local.get`, `global.get`) reads the
#                global instead. `_start` runs the host, then the donor, so
#                the donor really sees the host's value.
#   state        a donor function's body is spliced into a host function at
#                a random instruction boundary, its parameters becoming
#                locals initialised from host locals of the same type that
#                are live there. The donor's computation then continues
#                from the host's state, in the host's frame, on the host's
#                memory.
#   declaration  a donor function is called from inside a host function
#                with host values for its arguments, or substituted for a
#                host callee of the same signature.
#
# Every insertion is a stack-neutral instruction sequence placed between
# two instructions, which is valid anywhere an instruction is: the operand
# stack below it is untouched. A spliced body that returns is wrapped in a
# block whose result type is the donor function's, so `return` becomes
# `br` to that block.

from core.syntax import wat as _wat


class WATFusionStrategy(DataflowFusion, FusionStrategy):
    LANGUAGE = "wat"
    #: A merged module above this is slow to run under the sanitized
    #: engines and says nothing a smaller one would not.
    _MAX_BYTES = 60_000

    def __init__(self, project_root="projects/wabt", lightweight: bool = False):
        self.project_root = project_root
        self.lightweight = lightweight

    # ── seeds → modules ──────────────────────────────────────────────

    def _module(self, seed: Seed):
        text = seed.content or ""
        meta = seed.metadata or {}
        mod = None
        # Corpus seeds and our own children are canonical already; an
        # injected translation is whatever the LLM wrote.
        if meta.get("type") == "wat" or meta.get("wat_canonical"):
            mod = _wat.parse_module(text)
            if mod is not None and mod.entry() is None:
                mod = None
        if mod is None:
            mod = _wat.canonical_module(text)
        if mod is None or mod.entry() is None:
            return None
        return mod

    def is_viable_pair(self, parent_a: Seed, parent_b: Seed) -> bool:
        if len(parent_a.content or "") + len(parent_b.content or "") > self._MAX_BYTES:
            return False
        ma, mb = self._module(parent_a), self._module(parent_b)
        return ma is not None and mb is not None and _wat.memories_compatible(ma, mb)

    # ── shared helpers ───────────────────────────────────────────────

    @staticmethod
    def _reachable(mod, entry_name):
        """Functions reachable from `entry_name` through direct calls and
        function references, entry excluded; the code a run executes."""
        seen, todo = set(), [entry_name]
        while todo:
            fn = mod.func(todo.pop())
            if fn is None:
                continue
            for ln in fn.body:
                for m in re.finditer(r"\b(?:return_)?call\s+(\$\S+)|ref\.func\s+(\$\S+)", ln):
                    n = m.group(1) or m.group(2)
                    if n not in seen:
                        seen.add(n)
                        todo.append(n)
        for f in mod.of("elem"):
            for m in re.finditer(r"\$\S+?(?=[\s)])", f.text):
                n = m.group(0)
                if mod.func(n) is not None and n not in seen:
                    seen.add(n)
        seen.discard(entry_name)
        return [n for n in seen if mod.func(n) is not None
                and not n.startswith("$ffl_start")]

    def _pick_func(self, mod, names, fallback=(), need_body=False):
        """A function from `names`, else from `fallback` — never any other:
        a "host" function picked from the donor's half turns the fusion
        into a donor-on-donor splice and collides the donor's names."""
        for group in (names, fallback):
            pool = [mod.func(n) for n in group]
            pool = [f for f in pool if f is not None and (f.body or not need_body)
                    and not f.name.startswith("$ffl_start")]
            if pool:
                return random.choice(pool)
        return None

    def _child(self, merged, mode, host_seed, donor_seed, description):
        text = merged.render()
        return Seed(content=text, metadata={
            "type": "wat", "extension": ".wat", "wat_canonical": True,
            "mode": mode, "parents": [host_seed.id, donor_seed.id],
            "description": description,
        })

    def _tagged(self, line, kind):
        return f"{line}  {self._tag(kind)}"

    @staticmethod
    def _live_locals(fn, k):
        """{type: [local]} for params and the locals written before `k`."""
        types = fn.local_types()
        live = {}
        for n, t in fn.params:
            live.setdefault(t, []).append(n)
        for ln in fn.body[:k]:
            x = _wat.local_set_target(ln)
            if x and x in types and x not in live.get(types[x], []):
                live.setdefault(types[x], []).append(x)
        return live

    # ── dataflow ─────────────────────────────────────────────────────

    def _build_dataflow_fused(self, host_seed, donor_seed, direction):
        host, donor = self._module(host_seed), self._module(donor_seed)
        if host is None or donor is None:
            return None
        mg = _wat.merge(host, donor, entry="both")
        if mg is None:
            return None
        mod = mg.module
        gtypes = mod.globals()
        # Host producers: (func, index after which to insert, local, type).
        sources = []
        for n in self._reachable(mod, mg.host_entry) + [mg.host_entry]:
            fn = mod.func(n)
            if fn is None:
                continue
            types = fn.local_types()
            for i, ln in enumerate(fn.body):
                x = _wat.local_set_target(ln)
                if x and types.get(x) in _wat.NUMERIC:
                    sources.append((fn, i + 1, x, types[x]))
            for p, t in fn.params:
                if t in _wat.NUMERIC:
                    sources.append((fn, 0, p, t))
        # Donor consumers: (func, line index, type).
        sinks = []
        for n in self._reachable(mod, mg.donor_entry) if mg.donor_entry else []:
            fn = mod.func(n)
            if fn is None:
                continue
            types = fn.local_types()
            for j, ln in enumerate(fn.body):
                t = _wat.producer_type(ln, types, gtypes)
                if t in _wat.NUMERIC:
                    sinks.append((fn, j, t))
        random.shuffle(sources)
        edge = "none"
        by_type = {}
        for s in sinks:
            by_type.setdefault(s[2], []).append(s)
        for fn, i, x, t in sources:
            if t not in by_type:
                continue
            dfn, j, _ = random.choice(by_type[t])
            g = _wat.unique_id("$ffl.df", mod.names())
            mod.fields.insert(0, _wat.Field(kind="global", name=g,
                                            text=f"(global {g} (mut {t}) ({_wat.zero_value(t)}))"))
            # Replace first: when source and sink share a function, the
            # insertion would shift the sink's index.
            old = dfn.body[j]
            dfn.body[j] = self._tagged(f"global.get {g}", "dataflow")
            fn.body[i:i] = [f"local.get {x}", self._tagged(f"global.set {g}", "dataflow")]
            edge = f"{x}:{t} in {fn.name} -> {old.strip()} in {dfn.name}"
            break
        return self._child(mod, f"dataflow_{direction}", host_seed, donor_seed,
                           f"Dataflow-fused {host_seed.id} <- {donor_seed.id} ({direction}; {edge})")


class WATStateFusionStrategy(StateFusion, WATFusionStrategy):
    """A donor function's body spliced into a host function at a random
    instruction boundary, its parameters fed from the host's live locals."""

    @staticmethod
    def _defaultable(t):
        return _wat.zero_value(t) != "unreachable"

    def _build_state_fused(self, host_seed, donor_seed, direction):
        host, donor = self._module(host_seed), self._module(donor_seed)
        if host is None or donor is None:
            return None
        mg = _wat.merge(host, donor, entry="both")
        if mg is None:
            return None
        mod = mg.module
        hf = self._pick_func(mod, self._reachable(mod, mg.host_entry), mg.host_funcs + [mg.host_entry])
        dnames = self._reachable(mod, mg.donor_entry) if mg.donor_entry else []
        cands = [mod.func(n) for n in dnames]
        cands = [f for f in cands if f is not None and f.body and f is not hf
                 and all(self._defaultable(t) for _, t in f.params + f.locals)]
        if hf is None or not cands:
            return None
        df = random.choice(cands)
        k = random.randint(0, len(hf.body))
        live = self._live_locals(hf, k)
        taken = mod.names()
        label = _wat.unique_id("$ffl.st", taken)
        # The donor's params and locals join the host frame. Their names
        # carry the donor suffix already, so they cannot collide.
        hf.locals.extend(df.params + df.locals)
        init, wired = [], 0
        for n, t in df.params:
            src = live.get(t)
            if src:
                init += [f"local.get {random.choice(src)}", f"local.set {n}"]
                wired += 1
        result = f" (result {' '.join(df.results)})" if df.results else ""
        body = _wat.tail_calls_to_calls(df.body, label)
        splice = ([self._tagged(f"block {label}{result}", "state")] + init + body
                  + ["end"] + ["drop"] * len(df.results))
        hf.body[k:k] = splice
        return self._child(mod, f"state_{direction}", host_seed, donor_seed,
                           f"State-fused {host_seed.id} <- {donor_seed.id} ({direction}; "
                           f"{df.name} into {hf.name} at {k}/{len(hf.body) - len(splice)}, "
                           f"{wired}/{len(df.params)} params wired)")


class WATDeclarationFusionStrategy(DeclarationFusion, WATFusionStrategy):
    """A donor function, imported as a declaration, called from inside a
    host function with host values — or substituted for a host callee of
    the same signature, so the host's own call sites run the donor."""

    _SWAP_SHARE = 0.35

    @staticmethod
    def _sig(fn):
        return ([t for _, t in fn.params], list(fn.results))

    def _build_declaration_fused(self, host_seed, donor_seed, direction):
        host, donor = self._module(host_seed), self._module(donor_seed)
        if host is None or donor is None:
            return None
        mg = _wat.merge(host, donor, entry="host")
        if mg is None:
            return None
        mod = mg.module
        dfuncs = [mod.func(n) for n in mg.donor_funcs]
        dfuncs = [f for f in dfuncs if f is not None and not f.name.startswith("$ffl_start")]
        if not dfuncs:
            return None
        tag = "declaration"
        hreach = self._reachable(mod, mg.host_entry) + [mg.host_entry]
        if random.random() < self._SWAP_SHARE:
            sites = []
            for n in hreach:
                fn = mod.func(n)
                if fn is None:
                    continue
                for i, ln in enumerate(fn.body):
                    m = re.match(r"\s*((?:return_)?call)\s+(\$\S+)\s*$", ln.split(";;")[0])
                    if not m:
                        continue
                    callee = mod.func(m.group(2))
                    if callee is None:
                        continue
                    for d in dfuncs:
                        if self._sig(d) == self._sig(callee) and d is not callee:
                            sites.append((fn, i, m.group(1), m.group(2), d))
            if sites:
                fn, i, op, old, d = random.choice(sites)
                fn.body[i] = self._tagged(f"{op} {d.name}", tag)
                return self._child(mod, f"decl_swap_{direction}", host_seed, donor_seed,
                                   f"Declaration-fused {host_seed.id} <- {donor_seed.id} "
                                   f"({direction}; {old} -> {d.name} in {fn.name})")
        hf = self._pick_func(mod, hreach, mg.host_funcs)
        if hf is None:
            return None
        d = random.choice(dfuncs)
        k = random.randint(0, len(hf.body))
        live = self._live_locals(hf, k)
        gtypes = mod.globals()
        by_gtype = {}
        for g, t in gtypes.items():
            by_gtype.setdefault(t, []).append(g)
        args, wired = [], 0
        for _, t in d.params:
            if live.get(t) and random.random() < 0.8:
                args.append(f"local.get {random.choice(live[t])}")
                wired += 1
            elif by_gtype.get(t) and random.random() < 0.5:
                args.append(f"global.get {random.choice(by_gtype[t])}")
                wired += 1
            else:
                args.append(_wat.zero_value(t))
        call = args + [self._tagged(f"call {d.name}", tag)] + ["drop"] * len(d.results)
        hf.body[k:k] = call
        return self._child(mod, f"decl_call_{direction}", host_seed, donor_seed,
                           f"Declaration-fused {host_seed.id} <- {donor_seed.id} "
                           f"({direction}; call {d.name} in {hf.name} at {k}, "
                           f"{wired}/{len(d.params)} args from host)")
