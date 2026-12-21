"""Specialize the canonical QIEC program handlers into a scored numerical plan."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

from quivers.qiec import terms as t
from quivers.qiec._tensor_lower import _literal, _extent
from quivers.qiec._tensor_plan import TensorCompileError, _Expr, build_plan, TensorPlan
from quivers.qiec._tensor_records import _Product, _Split, flatten_inputs
from quivers.qiec._tensor_verify import _broadcast
from quivers.qiec.builtins import RANDOM_SAMPLE, SCORE_ADD
from quivers.qiec.discharge import discharge_module
from quivers.qiec.evaluator import _instantiate_computation
from quivers.qiec.execution import parse_static_arguments
from quivers.qiec.families import FAMILIES
from quivers.qiec.module import QiecModule, validate_module
from quivers.qiec.program_runtime import (
    program_entry,
    joint_module,
    sample_module,
    REPLAY_HANDLER,
    ACCUMULATE_HANDLER,
    CONDITION_HANDLER,
    DRAW_HANDLER,
)
from quivers.qiec.reference_support import normal_log_prob
from quivers.qiec.numbers import static_shape, number_kind

from .artifact import Export
from ._pullback import _add, _mul, _op, _record, _gradient, choose


def _total(x: _Expr) -> _Expr:
    while x.shape:
        x = _Expr("sum_axis", x.shape[:-1], (x,))
    return x


def _density(value: _Expr, mean: _Expr, scale: _Expr, batch: tuple[int, ...]) -> _Expr:
    """Reduce a Normal score over the axes of the checked site."""
    z = _op("div_real", _op("sub_real", value, mean), scale)
    log = _Expr("positive_log", scale.shape, (scale,))
    offset = _literal(normal_log_prob(0.0, 0.0, 1.0))
    logp = _add(_op("sub_real", _mul(_mul(_literal(-0.5), z), z), log), offset)
    return _reduce_plate(logp, batch)


def _reduce_plate(logp: _Expr, batch: tuple[int, ...]) -> _Expr:
    if _broadcast(logp.shape, batch) != batch:
        raise TensorCompileError("incompatible observation plate")
    return _mul(_total(logp), _literal(float(prod(batch) // prod(logp.shape))))


@dataclass
class Posterior:
    """One invocation of the canonical replay or sampling wrapper."""

    roots: dict[str, _Expr]
    inputs: tuple[_Expr, ...]
    plan: TensorPlan
    sites: dict[str, _Expr]


def posterior(module: QiecModule, spec: Export) -> Posterior:
    """Resolve the checked wrapper and replace its foreign providers by plans."""
    try:
        return _specialize(module, spec)
    except TensorCompileError:
        if not any(h.implementation == "authored" for h in module.handlers):
            raise
        lowered = discharge_module(module)
        if lowered.obstacle(spec.name):
            raise
        original = next(c for c in module.computations if c.name == spec.name)
        rewritten = next(
            (c for c in lowered.module.computations if c.name == spec.name), None
        )
        if rewritten is None or (original.type, original.telescope) != (
            rewritten.type,
            rewritten.telescope,
        ):
            raise
        return _specialize(lowered.module, spec)


def _specialize(module: QiecModule, spec: Export) -> Posterior:
    try:
        return _lower_program(module, spec)
    except _Split:
        raise TensorCompileError("dynamic decisions in a scored region") from None


def _lower_program(module: QiecModule, spec: Export) -> Posterior:
    draw = spec.mode in ("sample", "pathwise")
    try:
        entry = program_entry(module, spec.name)
    except KeyError as exc:
        raise TensorCompileError("expected a program declaration") from exc
    wrapped, name = (sample_module if draw else joint_module)(module, spec.name)
    validate_module(wrapped)
    f = next(c for c in wrapped.computations if c.name == name)
    static = parse_static_arguments(wrapped, name, spec.static_arguments)
    ps, current = _instantiate_computation(f, static)
    handlers = {h.id: h.name for h in wrapped.handlers}
    installed = []
    while isinstance(current, t.Handle):
        installed.append((current.instance, handlers[current.handler]))
        current = current.computation
    required = [(entry.score_instance, ACCUMULATE_HANDLER)]
    if any(s.kind == "sample" for s in entry.sites):
        required.extend(
            (entry.random_instance, h)
            for h in ((DRAW_HANDLER, CONDITION_HANDLER) if draw else (REPLAY_HANDLER,))
        )
    if (
        installed != required
        or not isinstance(current, t.Call)
        or current.callee != entry.computation
    ):
        raise TensorCompileError("unsupported program wrapper or provider")
    f = next(c for c in wrapped.computations if c.id == entry.computation)
    formals, body = _instantiate_computation(f, current.static_arguments)
    if ps != formals or current.arguments != tuple(t.Var(local=p) for p in ps):
        raise TensorCompileError("unexpected wrapper argument projection")
    env, inputs, _, _ = flatten_inputs(ps, scalar_reals=True)
    roots = {p.name: x for p, x in env.items()}
    reserved = {
        "pathwise": {"noise"},
        "sample": {"seed"},
        "transition": {"uniform", "proposal"},
        "fit": {"rate"},
        "chain": {"seed", "scale"},
    }
    if set(roots) & ({"position"} | reserved.get(spec.mode, set())):
        raise TensorCompileError("model input collides with inference settings")
    lower = _Product(wrapped, _literal(0.0), ())
    lower.values_only = True
    sites = {}
    draws = {}
    score = _literal(0.0)

    def normal(d):
        if (
            not isinstance(d, t.DistributionValue)
            or d.family != FAMILIES["Normal"].id
            or d.name != "Normal"
            or d.plate.event
        ):
            raise TensorCompileError(
                f"unsupported distribution {getattr(d, 'name', d.tag)} at {getattr(d, 'origin', None)}"
            )
        args = dict(d.arguments)
        return lower.value(args["loc"], env), lower.value(args["scale"], env)

    while isinstance(body, t.Bind):
        c = body.first
        binder = body.binder
        body = body.then
        if not isinstance(c, t.Perform):
            env[binder] = lower.computation(c, env, frozenset())
            continue
        r = c.request
        if r.instance == entry.random_instance and r.operation == RANDOM_SAMPLE:
            site, distribution = r.arguments
            mean, scale = normal(distribution)
            if (
                not isinstance(site, t.SiteValue)
                or site.label in sites
                or number_kind(binder.type) != "real"
            ):
                raise TensorCompileError("expected distinct real Normal sites")
            dims = static_shape(binder.type)
            if dims is None or any(d <= 0 for d in dims):
                raise TensorCompileError("expected a concrete sample plate")
            param = _Expr("parameter", dims)
            sites[site.label] = param
            value = (
                _add(mean, _mul(scale, param))
                if draw and site.label not in spec.condition
                else param
            )
            draws[site.label] = env[binder] = value
            score = _add(score, _density(value, mean, scale, dims))
        elif r.instance == entry.score_instance and r.operation == SCORE_ADD:
            weight = r.arguments[0]
            if isinstance(weight, t.WeightSum):
                weight = weight.value
            if isinstance(weight, t.LogDensity):
                distribution = weight.sampleable
                batch = tuple(_extent(a.size) for a in weight.batch)
                value = lower.value(weight.value, env)
                if (
                    isinstance(distribution, t.DistributionValue)
                    and distribution.family == FAMILIES["Bernoulli"].id
                    and distribution.name == "Bernoulli"
                    and not distribution.plate.event
                    and "logits" in dict(distribution.arguments)
                ):
                    # Same signed-logit form as reference_support.log_probabilities.
                    eta = lower.value(dict(distribution.arguments)["logits"], env)
                    signed = choose(value, _Expr("neg_real", eta.shape, (eta,)), eta)
                    cost = _Expr("softplus", signed.shape, (signed,))
                    term = _reduce_plate(_Expr("neg_real", cost.shape, (cost,)), batch)
                else:
                    mean, scale = normal(distribution)
                    term = _density(value, mean, scale, batch)
                score = _add(score, term)
            elif (
                isinstance(weight, t.PrimitiveApplication)
                and weight.name == "as_weight"
            ):
                score = _add(score, lower.value(weight.arguments[0], env))
            else:
                raise TensorCompileError(f"unsupported score {weight.tag}")
        else:
            raise TensorCompileError(f"unsupported request at {r.origin.origin}")
    if set(spec.condition) - sites.keys():
        raise TensorCompileError("condition names an unknown sample")
    if not sites and spec.mode != "joint":
        raise TensorCompileError("no continuous sites")
    if sites:
        roots["noise" if spec.mode == "pathwise" else "position"] = _record(sites)
        inputs = (*inputs, *sites.values())
    if isinstance(body, t.Return) and isinstance(body.value, t.TupleValue):
        names = entry.return_labels or entry.return_names
        result = _record(
            dict(
                zip(names, (lower.value(v, env) for v in body.value.items), strict=True)
            )
        )
    else:
        result = lower.computation(body, env, frozenset())
    fields = {"value": result, "log_joint": score}
    if draw:
        fields["position"] = _record(draws)
    if spec.mode == "pathwise":
        if (
            result.shape
            or result.op == "record"
            or number_kind(f.type.result) != "real"
        ):
            raise TensorCompileError("pathwise requires a scalar Real objective")
        params = {p.name: env[p] for p in ps if number_kind(p.type) == "real"}
        if not params:
            raise TensorCompileError("no real argument to differentiate")
        fields["gradient"] = _record(_gradient(result, params))
    if spec.mode in ("gradient", "fit"):
        fields["gradient"] = _record(_gradient(score, sites))
    return Posterior(
        roots,
        inputs,
        build_plan(inputs, _record(fields), strict=tuple(lower.strict)),
        sites,
    )
