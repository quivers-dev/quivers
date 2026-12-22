"""Specialize the canonical QIEC program handlers into a scored numerical plan."""

from __future__ import annotations

from dataclasses import dataclass

from quivers.qiec import terms as t
from quivers.qiec._tensor_lower import _literal
from quivers.qiec._tensor_plan import TensorCompileError, _Expr, build_plan, TensorPlan
from quivers.qiec._tensor_records import _Split, flatten_inputs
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
from quivers.qiec.substitution import instantiate_telescope, substitute_type
from quivers.qiec.numbers import static_shape, number_kind

from .artifact import Export
from ._pullback import _add, _mul, _op, _record, _gradient
from . import _transforms, _simplex
from ._laws import Scoring, LOG_COORDINATES, log_coordinates, _total, _logistic_kernel


@dataclass
class Posterior:
    """One invocation of the canonical replay or sampling wrapper."""

    roots: dict[str, _Expr]
    inputs: tuple[_Expr, ...]
    plan: TensorPlan
    families: dict[str, str]
    supports: dict[str, int]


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


def program_body(module: QiecModule, spec: Export):
    """Check the canonical program handlers and specialize the entry once."""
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
    result = substitute_type(
        f.type.result, instantiate_telescope(f.telescope, current.static_arguments)
    )
    reserved = {
        "pathwise": {"noise"},
        "sample": {"seed"},
        "gibbs": {"seed"},
        "transition": {"uniform", "proposal"},
        "fit": {"rate"},
        "chain": {"seed", "scale"},
        "search": {"seed", "scale"},
        "hmc": {"seed", "rate"},
        "nuts": {"seed", "rate"},
        "svi": {"seed", "rate", "log_scale"},
    }
    if {p.name for p in ps} & ({"position"} | reserved.get(spec.mode, set())):
        raise TensorCompileError("model input collides with inference settings")
    return wrapped, entry, ps, body, result


def sample_shape(binder, site, sites, spec, distribution, supports):
    """Validate the replay key and return its static dimensions."""
    if not isinstance(site, t.SiteValue) or site.label in sites:
        raise TensorCompileError("expected distinct sample labels")
    kind = number_kind(binder.type)
    if kind != "real":
        if not isinstance(
            distribution, t.DistributionValue
        ) or distribution.name not in ("Bernoulli", "Categorical"):
            raise TensorCompileError("unsupported discrete sample site")
        if spec.mode == "pathwise":
            raise TensorCompileError("discrete sites have no pathwise derivative")
        if distribution.name == "Bernoulli" and kind == "truth":
            supports[site.label] = 2
        elif distribution.name == "Categorical" and kind == "integer":
            from quivers.qiec.loops import _value_type

            ty = _value_type(distribution.arguments[0][1])
            axes = static_shape(ty) if ty is not None else None
            if not axes or axes[-1] < 1:
                raise TensorCompileError("expected a concrete category dimension")
            supports[site.label] = axes[-1]
        else:
            raise TensorCompileError("discrete sample type mismatch")
    dims = static_shape(binder.type)
    if dims is None or any(d <= 0 for d in dims):
        raise TensorCompileError("expected a concrete sample plate")
    if distribution.name == "Dirichlet" and (
        spec.unconstrained or spec.mode in ("svi", "nuts")
    ):
        if not dims or dims[-1] < 2:
            raise TensorCompileError("simplex needs at least two categories")
        return (*dims[:-1], dims[-1] - 1)
    return dims


def draw_value(spec, site, distribution, parameters, param):
    """Read a fixed position or transform the caller's base draw."""
    draw = spec.mode in ("sample", "pathwise")
    if not draw or site.label in spec.condition:
        return param
    name = distribution.name
    if name not in FAMILIES or distribution.family != FAMILIES[name].id:
        raise TensorCompileError("use trace for a declared sampler")
    return transform_draw(name, parameters, param)


def transform_draw(name, parameters, param):
    if name in _transforms.BASE:
        return _transforms.transform(name, parameters, param)
    if name == "Bernoulli":
        if "logits" in parameters:
            eta = parameters["logits"]
            return _op("gt_real", eta, _Expr("log_odds", param.shape, (param,)))
        return _op("gt_real", parameters["probs"], param)
    if name == "Categorical":
        return _Expr(
            "category_draw",
            param.shape,
            (Scoring.categorical(parameters, False), param),
        )
    if name == "Uniform":
        width = _op("sub_real", parameters["high"], parameters["low"])
        return _add(parameters["low"], _mul(width, param))
    if name == "Exponential":
        return _op("div_real", param, parameters["rate"])
    if name in ("HalfNormal", "HalfCauchy"):
        scaled = _mul(parameters["scale"], param)
        return _Expr("abs", scaled.shape, (scaled,))
    if name in ("Normal", "Gumbel", "Laplace", "Logistic", "Cauchy"):
        return _add(parameters["loc"], _mul(parameters["scale"], param))
    raise TensorCompileError(f"unsupported base draw for {name}")


def score_site(lower, spec, site, d, params, x):
    """Use the registry's change of variables for real, positive and interval sites."""
    if (
        not (spec.unconstrained or spec.mode in ("svi", "nuts"))
        or d.family in lower.declared
    ):
        value = draw_value(spec, site, d, params, x)
        return value, lower.density(
            d, params, value, x.shape[:-1] if d.name == "Dirichlet" else x.shape
        )
    family = FAMILIES[d.name]
    if d.name == "Dirichlet":
        value, score = _simplex.from_free(params["concentration"], x)
        return value, _total(score)
    if family.support == "real" or family.discrete:
        return x, lower.density(d, params, x, x.shape)
    from torch.distributions import constraints, transforms
    from quivers.inference.registry import _site_bijector

    if family.support in ("positive", "nonnegative"):
        transform = _site_bijector(getattr(constraints, family.support), 1)
        parts = (
            transform.parts
            if isinstance(transform, transforms.ComposeTransform)
            else [transform]
        )
        if isinstance(parts[0], transforms.ExpTransform) and all(
            isinstance(t, transforms.AffineTransform) and t.loc == 0 and t.scale == 1
            for t in parts[1:]
        ):
            value = _Expr("exp", x.shape, (x,))
            if d.name in _transforms.BASE.keys() | LOG_COORDINATES:
                return value, _total(log_coordinates(d.name, params, x))
            return value, _add(lower.density(d, params, value, x.shape), _total(x))
    if (
        family.support == "unit_interval"
        and d.name in _transforms.BASE.keys() | LOG_COORDINATES
        and isinstance(
            _site_bijector(constraints.unit_interval, 1), transforms.SigmoidTransform
        )
    ):
        return _Expr("sigmoid", x.shape, (x,)), _total(
            log_coordinates(d.name, params, x)
        )
    if d.name == "Uniform" and isinstance(
        _site_bijector(constraints.interval(0.0, 1.0), 1), transforms.SigmoidTransform
    ):
        width = _op("sub_real", params["high"], params["low"])
        lower.strict.append(_Expr("positive_log", width.shape, (width,)))
        unit = _Expr("sigmoid", x.shape, (x,))
        value = _add(params["low"], _mul(width, unit))
        # The log width from the affine Jacobian cancels the Uniform normalizer.
        # Evaluate the remaining Jacobian in log space, even if sigmoid rounds to 1.
        return value, _total(_logistic_kernel(x))
    raise TensorCompileError(f"no portable bijector for {d.name}")


def check_sites(spec, sites):
    if set(spec.condition) - sites.keys():
        raise TensorCompileError("condition names an unknown sample")
    if not sites and spec.mode != "joint":
        raise TensorCompileError("no continuous sites")


def _lower_program(module: QiecModule, spec: Export) -> Posterior:
    wrapped, entry, ps, body, result_type = program_body(module, spec)
    draw = spec.mode in ("sample", "pathwise")
    env, inputs, _, _ = flatten_inputs(ps, scalar_reals=True)
    roots = {p.name: x for p, x in env.items()}
    lower = Scoring(wrapped)
    sites = {}
    families = {}
    supports = {}
    draws = {}
    score = _literal(0.0)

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
            parameters = lower.parameters(distribution, env)
            dims = sample_shape(binder, site, sites, spec, distribution, supports)
            kind = number_kind(binder.type)
            if spec.mode == "sample" and site.label not in spec.condition:
                kind = "real"
            if kind not in ("real", "integer", "truth"):
                raise TensorCompileError("unsupported site")
            param = _Expr(
                "parameter" if dims or kind == "real" else "metadata", dims, kind=kind
            )
            sites[site.label] = param
            families[site.label] = distribution.name
            value, weight = score_site(
                lower, spec, site, distribution, parameters, param
            )
            draws[site.label] = env[binder] = value
            score = _add(score, weight)
        elif r.instance == entry.score_instance and r.operation == SCORE_ADD:
            score = _add(score, lower.weight(r.arguments[0], env))
        else:
            raise TensorCompileError(f"unsupported request at {r.origin.origin}")
    check_sites(spec, sites)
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
        if result.shape or result.op == "record" or number_kind(result_type) != "real":
            raise TensorCompileError("pathwise requires a scalar Real objective")
        params = {p.name: env[p] for p in ps if number_kind(p.type) == "real"}
        if not params:
            raise TensorCompileError("no real argument to differentiate")
        fields["gradient"] = _record(_gradient(result, params))
    if spec.mode in ("gradient", "fit", "hmc", "nuts", "svi"):
        continuous = {k: v for k, v in sites.items() if v.kind == "real"}
        if not continuous:
            raise TensorCompileError("no continuous sites")
        fields["gradient"] = _record(_gradient(score, continuous))
    return Posterior(
        roots,
        inputs,
        build_plan(inputs, _record(fields), strict=tuple(lower.strict)),
        families,
        supports,
    )
