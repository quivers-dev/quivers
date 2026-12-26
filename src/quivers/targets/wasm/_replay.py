"""Specialize a fixed sequence of replay sites around residual QIEC calls."""

from __future__ import annotations

from dataclasses import replace
from math import prod

from quivers.qiec import terms as t
from quivers.qiec.builtins import RANDOM_SAMPLE, SCORE_ADD
from quivers.qiec.elimination import free_locals
from quivers.qiec._tensor_plan import TensorCompileError, build_plan
from quivers.qiec._tensor_records import flatten_inputs, _Split
from quivers.qiec.types import REAL
from quivers.qiec.numbers import static_shape
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.tensor_kernels import tensor
from quivers.targets._laws import Scoring
from quivers.targets._posterior import (
    check_sites,
    score_site,
    program_body,
    sample_shape,
)
from quivers.targets._pullback import _add
from ._layout import Frame, aligned
from ._runtime import Machine, addr, copy, shape
from ._stack import jump
from . import _sampling
from ._inference import standard_noise
from ._kernels import loop


class Replay(Machine):
    """Keep a replay site's address independent of control inside pure calls."""

    def program(self, entry, ps, body, ty):
        spec = self.spec
        pathwise = spec.mode == "pathwise"
        draw = pathwise or spec.mode == "sample"
        sites = {}
        dimensions = {}
        self.draws = {}
        self.supports = {}
        self.requests_by_bind = {}
        current = body
        while isinstance(current, t.Bind):
            if isinstance(current.first, t.Perform):
                r = current.first.request
                if r.instance == entry.random_instance and r.operation == RANDOM_SAMPLE:
                    site, distribution = r.arguments
                    dimensions[site.label] = sample_shape(
                        current.binder, site, sites, spec, distribution, self.supports
                    )
                    sites[site.label] = current.binder
                    self.requests_by_bind[id(current)] = (
                        True,
                        bool(self.requests_by_bind),
                    )
                elif r.instance == entry.score_instance and r.operation == SCORE_ADD:
                    self.requests_by_bind[id(current)] = (
                        False,
                        bool(self.requests_by_bind),
                    )
                else:
                    raise TensorCompileError("unrecognized program request")
            current = current.then
        check_sites(spec, sites)
        if not self.requests_by_bind:
            raise TensorCompileError("expected a fixed replay site or score")
        if pathwise and ty != REAL:
            raise TensorCompileError("pathwise requires a scalar Real objective")
        prefix = "noise" if pathwise else "position"
        self.coordinates = {}
        for label, binder in sites.items():
            coordinate = binder

            if dimensions[label] != static_shape(binder.type):
                coordinate = t.Local(
                    name=f"$free_{label}", type=_sampling.real_tensor(dimensions[label])
                )
            if (
                spec.mode == "sample"
                and label in self.supports
                and label not in spec.condition
            ):
                axes = tensor_shape(binder.type)
                coordinate = t.Local(
                    name=f"$uniform_{label}", type=tensor(REAL, axes[1] if axes else ())
                )
            self.coordinates[binder] = coordinate
        args = [((p.name,), p) for p in ps] + [
            ((prefix, k), self.coordinates[v]) for k, v in sites.items()
        ]
        leaves = []
        size = 0
        for key, p in args:
            layout = shape(p.type, spec.string_bytes)
            leaves.extend(
                replace(x, path=(*key, *x.path), offset=size + x.offset)
                for x in layout.leaves
            )
            size = aligned(size + layout.size)
        frame = Frame(tuple(leaves), size)
        value = shape(ty, spec.string_bytes)
        fields = [replace(x, path=("value", *x.path)) for x in value.leaves]
        fields.append(
            replace(shape(REAL).leaves[0], path=("log_joint",), offset=value.size)
        )
        size = aligned(value.size + 8)
        self.score = t.Local(name="$score", type=REAL)
        env = {self.score: self.reserve(8)}
        collect = ""
        for label, binder in sites.items():
            layout = shape(binder.type)
            env[binder] = self.reserve(layout.size)
            if draw:
                fields.append(
                    replace(layout.leaves[0], path=("position", label), offset=size)
                )
                size = aligned(size + layout.size)
        result = Frame(tuple(fields), size)
        self.mail = result.size
        if spec.mode in ("gradient", "fit", "hmc", "nuts", "svi", "pathwise"):
            self.differentiate(
                frame, result, True, objective="value" if pathwise else "log_joint"
            )
        for _, p in args:
            if p not in env:
                env[p] = self.reserve(self.width(p.type))
        init = ""
        off = 0
        for key, p in args:
            layout = shape(p.type, spec.string_bytes)
            init += copy(addr("regs", env[p]), addr("in", off), layout.size)
            if self.tape is not None:
                self.tape.bind(p.name, layout, env[p], bank="regs", prefix=key)
            off += layout.size
        for field in fields:
            if field.path[0] == "value":
                continue
            source = (
                self.score if field.path[0] == "log_joint" else sites[field.path[1]]
            )
            collect += self.copy(
                addr("mail", field.offset), addr("regs", env[source]), field.size
            )
        try:
            start = self.term(body, env, ty)
        except _Split:
            raise TensorCompileError("dynamic decision inside a score") from None
        return self.assemble(frame, result, start, init, collect)

    def code(self, c, env, ty):
        if (
            not isinstance(c, t.Bind)
            or not isinstance(c.first, t.Perform)
            or id(c) not in self.requests_by_bind
        ):
            return super().code(c, env, ty)
        sample, have_score = self.requests_by_bind[id(c)]
        r = c.first.request
        params = list(free_locals(c.first))
        if sample:
            params.append(self.coordinates[c.binder])
        if have_score:
            params.append(self.score)
        roots, inputs, _, _ = flatten_inputs(tuple(params), scalar_reals=True)
        lower = Scoring(self.module)

        def emit(expr, local):
            plan = build_plan(inputs, expr, strict=tuple(lower.strict))
            return self.emit_region(
                plan, roots, inputs, env, local.type, addr("regs", env[local])
            )

        prelude = code = ""
        if sample:
            site, d = r.arguments
            parameters = lower.parameters(d, roots)
            self.draws[site.label] = d.name
            value = roots[self.coordinates[c.binder]]
            generate = (
                self.spec.mode == "sample" and site.label not in self.spec.condition
            )
            if generate:
                dst = addr("regs", env[self.coordinates[c.binder]])
                if d.name in _sampling.SHAPE_DRAWS:
                    prelude = _sampling.sample(self, d, env, value.shape, dst)
                else:
                    before, noise = standard_noise(d.name, self.imports)
                    prelude = loop(
                        "i",
                        prod(value.shape),
                        before + f"(f64.store {_sampling.offset(dst)} {noise})",
                    )
            if generate and d.name in _sampling.SHAPE_DRAWS:
                weight = lower.density(
                    d,
                    parameters,
                    value,
                    value.shape[:-1] if d.name == "Dirichlet" else value.shape,
                )
            else:
                draw, weight = score_site(lower, self.spec, site, d, parameters, value)
                if draw is not value:
                    code = emit(draw, c.binder)
        else:
            weight = lower.weight(r.arguments[0], roots)
        if have_score:
            weight = _add(roots[self.score], weight)
        # Read the original site coordinate before replacing it with its model value.
        return (
            prelude + emit(weight, self.score) + code + jump(self.term(c.then, env, ty))
        )


def replay(driver):
    wrapped, entry, ps, body, ty = program_body(driver.module, driver.spec)
    machine = Replay(wrapped, driver.spec, driver.symbol + "_replay", driver.imports)
    frame, result, space, code = machine.program(entry, ps, body, ty)
    if driver.spec.mode == "sample":
        # A parameter-dependent draw needs its predecessors. Thread the
        # generator through the actual traversal, as for an open trace.
        driver.sample_stream = True
        machine.locals += _sampling.LOCALS + "(local $seed i64)"
        code = (
            "(local.set $seed (i64.load (local.get $out)))"
            + code
            + f"(i64.store {addr('out', result.size)} (local.get $seed))"
        )
        space = max(space, 8)
    driver.families = machine.draws
    driver.supports = machine.supports
    driver.origins = machine.origins
    driver.helpers.extend(machine.helpers)
    return frame, result, space, code, machine.locals
