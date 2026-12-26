"""Lower program and residual score requests through the same family definitions."""

from __future__ import annotations

import operator
from functools import lru_cache
from math import prod, inf, log

import torch.fx

from quivers.continuous import _closed_densities as formulas, log_space
from quivers.qiec import terms as t
from quivers.qiec._tensor_lower import _extent, _literal, _point
from quivers.qiec._tensor_plan import POINTWISE, TensorCompileError, _Expr
from quivers.qiec._tensor_records import _Product
from quivers.qiec._tensor_verify import _broadcast
from quivers.qiec.families import FAMILIES
from quivers.qiec.numbers import static_shape
from quivers.qiec.primitives import primitive
from quivers.qiec.types import REAL
from quivers.qiec.reference_support import normal_log_prob

from . import _transforms, _simplex
from ._pullback import _add, _mul, _op, choose


def _total(x):
    while x.shape:
        x = _Expr("sum_axis", x.shape[:-1], (x,))
    return x


def _reduce_plate(logp, batch):
    if _broadcast(logp.shape, batch) != batch:
        raise TensorCompileError("incompatible observation plate")
    return _mul(_total(logp), _literal(float(prod(batch) // prod(logp.shape))))


def _logistic_kernel(z):
    """The reference Logistic log density at unit scale and zero location."""
    cost = _add(
        _Expr("softplus", z.shape, (z,)),
        _Expr("softplus", z.shape, (_Expr("neg_real", z.shape, (z,)),)),
    )
    return _Expr("neg_real", cost.shape, (cost,))


def _normal(value, mean, scale):
    z = _op("div_real", _op("sub_real", value, mean), scale)
    log = _Expr("positive_log", scale.shape, (scale,))
    offset = _literal(normal_log_prob(0.0, 0.0, 1.0))
    return _add(_op("sub_real", _mul(_mul(_literal(-0.5), z), z), log), offset)


# Trace only the library's pure, pointwise formulas. FX proxies never receive
# sample data, so a Python decision on a parameter cannot specialize the graph.
_FORMULAS = {
    "Exponential": formulas._exponential,
    "Laplace": formulas._laplace,
    "Cauchy": formulas._cauchy,
    "Gumbel": formulas._gumbel,
    "StudentT": formulas._student_t,
    "LogGamma": log_space._log_gamma_density,
    "LogitBeta": log_space._logit_beta_density,
}
_BINARY = {
    operator.add: "add_real",
    operator.mul: "mul_real",
    operator.sub: "sub_real",
    operator.truediv: "div_real",
}


@lru_cache(maxsize=len(_FORMULAS))
def _formula(name):
    return torch.fx.symbolic_trace(_FORMULAS[name]).graph


def _lower_formula(name, params, value):
    env = {}
    for node in _formula(name).nodes:
        if node.op == "placeholder":
            env[node] = value if node.target == "value" else params[node.target]
            continue
        args = [
            env[a] if isinstance(a, torch.fx.Node) else _literal(float(a))
            for a in node.args
        ]
        a = args[0]
        if node.op == "output":
            return a
        if node.target in _BINARY:
            expr = _op(_BINARY[node.target], *args)
        elif node.target == operator.neg:
            expr = _Expr("neg_real", a.shape, (a,))
        elif node.target == operator.pow and node.args[1] == 2:
            expr = _mul(a, a)
        elif node.target in (
            torch.lgamma,
            torch.nn.functional.logsigmoid,
            torch.log1p,
            torch.exp,
        ):
            op = {
                torch.lgamma: "lgamma",
                torch.nn.functional.logsigmoid: "logsigmoid",
                torch.log1p: "log1p",
                torch.exp: "exp",
            }[node.target]
            expr = _Expr(op, a.shape, (a,))
        elif node.target == "exp":
            expr = _Expr("exp", a.shape, (a,))
        elif node.target in ("log", "log1p"):
            expr = _Expr(
                "positive_log" if node.target == "log" else "log1p", a.shape, (a,)
            )
        elif node.target in (torch.abs, torch.log):
            expr = _Expr(
                "abs" if node.target == torch.abs else "positive_log", a.shape, (a,)
            )
        else:
            raise TensorCompileError(f"unsupported density operation {node.target}")
        env[node] = expr
    raise TensorCompileError("missing density result")


LOG_COORDINATES = {"Gamma", "Chi2", "InverseGamma", "Beta", "FisherSnedecor"}


def _shapes(name, p):
    if name == "Chi2":
        return dict(concentration=_mul(_literal(0.5), p["df"]), rate=_literal(0.5))
    if name == "FisherSnedecor":
        return dict(
            concentration1=_mul(_literal(0.5), p["df1"]),
            concentration0=_mul(_literal(0.5), p["df2"]),
        )
    return p


def log_coordinates(name, p, x):
    """Evaluate the transformed density directly, before rounding to a boundary."""
    if name in _transforms.BASE:
        return _transforms.log_kernel(name, p, x, _normal)
    params = _shapes(name, p)
    if name == "FisherSnedecor":
        x = _add(
            x, _op("sub_real", _transforms.log(p["df1"]), _transforms.log(p["df2"]))
        )
    if name in ("Beta", "FisherSnedecor"):
        return _lower_formula("LogitBeta", params, x)
    if name == "InverseGamma":
        x = _transforms.neg(x)
    return _lower_formula("LogGamma", params, x)


def _shape_density(name, p, y):
    zero, one = _literal(0.0), _literal(1.0)
    positive = _op("gt_real", y, zero)
    below = _op("lt_real", y, one)
    safe = choose(positive, y, _literal(0.5))
    if name == "Beta":
        safe = choose(below, safe, _literal(0.5))
    x = _transforms.log(safe)
    det = x
    if name == "Beta":
        tail = _transforms.unary("log1p", _transforms.neg(safe))
        x = _op("sub_real", x, tail)
        det = _add(det, tail)
    density = _op("sub_real", log_coordinates(name, p, x), det)
    outside = _literal(-inf)

    def limit(shape, unit):
        return choose(
            _op("lt_real", shape, one),
            _literal(inf),
            choose(_op("gt_real", shape, one), outside, unit),
        )

    if name == "Beta":
        a, b = p["concentration1"], p["concentration0"]
        left = limit(a, _transforms.log(b))
        right = limit(b, _transforms.log(a))
        density = choose(below, density, choose(_op("gt_real", y, one), outside, right))
    elif name in ("Gamma", "Chi2"):
        pars = _shapes(name, p)
        left = limit(pars["concentration"], _transforms.log(pars["rate"]))
    else:
        left = outside
    return choose(positive, density, choose(_op("lt_real", y, zero), outside, left))


class Scoring(_Product):
    """Broadcast pointwise scalar density members over a checked plate."""

    def __init__(self, module):
        super().__init__(module, _literal(0.0), ())
        self.values_only = True
        self.declared = {f.contract.id: f for f in module.declared_families}

    def _value(self, v, env):
        if isinstance(v, t.PrimitiveApplication) and v.name in POINTWISE:
            if v.primitive != primitive(v.name).id:
                raise TensorCompileError("nonstandard primitive")
            args = tuple(self.value(a, env) for a in v.arguments)
            shape = static_shape(v.result_type)
            if shape is None:
                raise TensorCompileError("unresolved primitive shape")
            if v.result_type == REAL:
                # A scalar declared member may be lifted over a whole plate.
                shape = _broadcast(*(a.shape for a in args))
            return _point(v.name, shape, args)
        return super()._value(v, env)

    def parameters(self, d, env):
        if not isinstance(d, t.DistributionValue) or (
            d.plate.event and d.name != "Dirichlet"
        ):
            raise TensorCompileError("expected a scalar family with static batch axes")
        declaration = self.declared.get(d.family)
        family = declaration.contract if declaration else FAMILIES.get(d.name)
        if family is None or family.id != d.family or d.name != family.name:
            raise TensorCompileError("unknown distribution")
        params = {name: self.value(v, env) for name, v in d.arguments}
        if not declaration and d.name in LOG_COORDINATES | {
            "StudentT",
            "HalfStudentT",
            "LogGamma",
            "LogitBeta",
        }:
            self.strict.extend(
                _transforms.log(params[p.name])
                for p in family.parameters
                if p.constraint == "positive"
            )
        if not declaration and d.name == "Dirichlet":
            self.strict.append(_transforms.log(params["concentration"]))
        if declaration:
            if (
                declaration.telescope
                or family.support != "real"
                or any(p.rank for p in family.parameters)
            ):
                raise TensorCompileError(f"unsupported declared family {d.name}")
            for p in family.parameters:
                if p.constraint == "positive":
                    a = params[p.name]
                    self.strict.append(_Expr("positive_log", a.shape, (a,)))
                elif p.constraint != "real":
                    raise TensorCompileError(
                        f"unsupported parameter constraint {p.constraint}"
                    )
        return params

    @staticmethod
    def categorical(params, log):
        if "logits" in params:
            x = params["logits"]
        else:
            p = params["probs"]
            x = _Expr("log_weights", p.shape, (p,))
        return _Expr("log_softmax_axis" if log else "softmax_axis", x.shape, (x,))

    def density(self, d, params, value, batch):
        if d.family in self.declared:
            declaration = self.declared[d.family]
            f = self.functions[declaration.member("log_density")]
            actual = (*(params[k] for k in declaration.contract.parameter_names), value)
            logp = self.computation(
                f.body, dict(zip(f.parameters, actual, strict=True)), frozenset({f.id})
            )
        elif d.name == "Dirichlet":
            if not value.shape or len(d.plate.event) != 1:
                raise TensorCompileError("expected one simplex axis")
            logp = _simplex.density(params["concentration"], value)
        elif d.name in LOG_COORDINATES:
            logp = _shape_density(d.name, params, value)
        elif d.name == "HalfStudentT":
            zero = _literal(0.0)
            symmetric = _lower_formula("StudentT", dict(params, loc=zero), value)
            logp = choose(
                _op("lt_real", value, zero),
                _literal(-inf),
                _add(symmetric, _literal(log(2.0))),
            )
        elif d.name in _transforms.BASE:
            logp = _transforms.density(d.name, params, value, _normal)
        elif d.name == "Normal":
            logp = _normal(value, params["loc"], params["scale"])
        elif d.name in ("HalfNormal", "HalfCauchy", "Exponential"):
            zero = _literal(0.0)
            if d.name == "Exponential":
                density = _lower_formula(d.name, params, value)
            else:
                density = (
                    _normal(value, zero, params["scale"])
                    if d.name == "HalfNormal"
                    else _lower_formula("Cauchy", dict(params, loc=zero), value)
                )
                density = _add(density, _literal(log(2.0)))
            logp = choose(_op("gt_real", zero, value), _literal(-inf), density)
        elif d.name == "Uniform":
            low, high = params["low"], params["high"]
            width = _op("sub_real", high, low)
            norm = _Expr("positive_log", width.shape, (width,))
            self.strict.append(norm)
            density = _Expr("neg_real", width.shape, (norm,))
            outside = _literal(-inf)
            logp = choose(
                _op("gt_real", low, value),
                outside,
                choose(_op("gt_real", high, value), density, outside),
            )
        elif d.name == "Logistic":
            scale = params["scale"]
            z = _op("div_real", _op("sub_real", value, params["loc"]), scale)
            logp = _op(
                "sub_real",
                _logistic_kernel(z),
                _Expr("positive_log", scale.shape, (scale,)),
            )
        elif d.name in _FORMULAS:
            logp = _lower_formula(d.name, params, value)
        elif d.name == "Categorical":
            logits = self.categorical(params, True)
            if len(logits.shape) == 1 and len(value.shape) <= 1:
                op = "select_rows" if value.shape else "gather"
            elif len(logits.shape) == 2 and logits.shape[:1] == value.shape:
                op = "select_columns"
            else:
                raise TensorCompileError(
                    "expected one category vector or one per observation"
                )
            logp = _Expr(op, value.shape, (logits, value))
        elif d.name == "Bernoulli" and "logits" in params:
            eta = params["logits"]
            signed = choose(value, _Expr("neg_real", eta.shape, (eta,)), eta)
            cost = _Expr("softplus", signed.shape, (signed,))
            logp = _Expr("neg_real", cost.shape, (cost,))
        elif d.name == "Bernoulli" and "probs" in params:
            p = params["probs"]
            logp = _Expr(
                "bernoulli_log_prob", _broadcast(value.shape, p.shape), (value, p)
            )
        else:
            raise TensorCompileError(f"unsupported distribution {d.name} at {d.origin}")
        return _reduce_plate(logp, batch)

    def weight(self, weight, env):
        if isinstance(weight, t.WeightSum):
            weight = weight.value
        if isinstance(weight, t.LogDensity):
            d = weight.sampleable
            args = self.parameters(d, env)
            batch = tuple(_extent(a.size) for a in weight.batch)
            return self.density(d, args, self.value(weight.value, env), batch)
        if (
            isinstance(weight, t.PrimitiveApplication)
            and weight.primitive == primitive("as_weight").id
        ):
            return self.value(weight.arguments[0], env)
        raise TensorCompileError(f"unsupported score {weight.tag}")
