"""Changes of variables for scalar numerical kernels and residual requests."""

from math import inf

from quivers.qiec._tensor_lower import _literal
from quivers.qiec._tensor_plan import _Expr
from ._pullback import _op, _mul, _add, choose


BASE = {
    "LogNormal": "Normal",
    "LogitNormal": "Normal",
    "Frechet": "Exponential",
    "Weibull": "Exponential",
    "Kumaraswamy": "Uniform",
}


def unary(op, x):
    return _Expr(op, x.shape, (x,))


def log(x):
    return unary("positive_log", x)


def neg(x):
    return unary("neg_real", x)


def sub(x, y):
    return _op("sub_real", x, y)


def divide(x, y):
    return _op("div_real", x, y)


def transform(name, p, noise):
    """Map a draw from BASE to a sample, including dependence on parameters."""
    if name in ("LogNormal", "LogitNormal"):
        x = _add(p["loc"], _mul(p["scale"], noise))
        return unary("exp" if name == "LogNormal" else "sigmoid", x)
    if name in ("Weibull", "Frechet"):
        x = divide(log(noise), p["concentration"])
        return _mul(p["scale"], unary("exp", x if name == "Weibull" else neg(x)))
    assert name == "Kumaraswamy"
    inner = neg(unary("expm1", divide(log(noise), p["concentration0"])))
    return unary("exp", divide(log(inner), p["concentration1"]))


def log_kernel(name, p, x, normal):
    """Score a point in log or logit coordinates, including the Jacobian."""
    if name in ("LogNormal", "LogitNormal"):
        return normal(x, p["loc"], p["scale"])
    if name in ("Weibull", "Frechet"):
        shape = p["concentration"]
        ratio = sub(x, log(p["scale"]))
        z = _mul(shape, ratio if name == "Weibull" else neg(ratio))
        return sub(_add(log(shape), z), unary("exp", z))
    assert name == "Kumaraswamy"
    a, b = p["concentration1"], p["concentration0"]
    lx = neg(unary("softplus", neg(x)))
    l1x = neg(unary("softplus", x))
    power = _mul(a, lx)
    tail = log(neg(unary("expm1", power)))
    return _add(
        _add(log(a), log(b)), _add(_add(power, l1x), _mul(sub(b, _literal(1.0)), tail))
    )


def density(name, p, value, normal):
    """Invert only interior points so the inactive branch has a finite derivative."""
    zero, one = _literal(0.0), _literal(1.0)
    outside = _literal(-inf)
    positive = _op("gt_real", value, zero)
    unit = name in ("LogitNormal", "Kumaraswamy")
    point = choose(positive, value, _literal(0.5))
    below = _op("lt_real", value, one)
    if unit:
        point = choose(below, point, _literal(0.5))
    x = log(point)
    jac = x
    if unit:
        tail = unary("log1p", neg(point))
        jac = _add(x, tail)
        x = sub(x, tail)
    result = sub(log_kernel(name, p, x, normal), jac)
    if unit:
        result = choose(below, result, outside)
    return choose(positive, result, outside)
