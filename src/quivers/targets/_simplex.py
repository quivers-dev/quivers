"""Lower simplex events and the native stick-breaking bijection to tensor plans."""

from math import prod
from quivers.qiec._tensor_lower import _literal
from quivers.qiec._tensor_plan import _Expr, TensorCompileError
from ._pullback import _add, _mul, _op, _reshape, tr, choose
from ._transforms import unary, neg, sub, log


def reduce_last(x):
    return _Expr("sum_axis", x.shape[:-1], (x,))


def fill(x, value):
    return _Expr("structure:fill", x.shape, (x,), value)


def normalizer(alpha):
    return sub(unary("lgamma", reduce_last(alpha)), reduce_last(unary("lgamma", alpha)))


def density(alpha, y):
    """One score per simplex event, including the one-sided boundary limits."""
    zero, one = _literal(0.0), _literal(1.0)
    a = _add(alpha, fill(y, 0.0))
    pos = _op("gt_real", y, zero)
    term = _mul(sub(a, one), log(choose(pos, y, one)))
    boundary = choose(
        _op("lt_real", a, one),
        _literal(float("inf")),
        choose(_op("gt_real", a, one), _literal(-float("inf")), zero),
    )
    score = _add(normalizer(a), reduce_last(choose(pos, term, boundary)))
    outside = _literal(-float("inf"))
    minimum = _Expr("amin", y.shape[:-1], (y,))
    diff = unary("abs_real", sub(reduce_last(y), one))
    return choose(
        _op("lt_real", minimum, zero),
        outside,
        choose(_op("lt_real", diff, _literal(1e-6)), score, outside),
    )


def from_free(alpha, x):
    """Keep all fractions and remainders in log space through the Jacobian."""
    from torch.distributions import constraints, transforms
    from quivers.inference.registry import _site_bijector

    n = x.shape[-1]
    if not isinstance(
        _site_bijector(constraints.simplex, n + 1), transforms.StickBreakingTransform
    ):
        raise TensorCompileError("unrecognized simplex bijector")
    offsets = log(_add(unary("suffix_exclusive", fill(x, 1.0)), _literal(1.0)))
    z = sub(x, offsets)
    remaining = unary("logsigmoid", neg(z))
    parts = _add(unary("prefix_exclusive", remaining), unary("logsigmoid", z))
    # Append the remaining mass along the event dimension of every plate.
    rows = prod(x.shape[:-1])
    first = tr(_reshape(parts, (rows, n)))
    last = _reshape(reduce_last(remaining), (1, rows))
    joined = _Expr("concat_first", (n + 1, rows), (first, last))
    logs = _reshape(tr(joined), (*x.shape[:-1], n + 1))
    a = _add(alpha, fill(logs, 0.0))
    # log|J| is the sum of all K log probabilities.
    return unary("exp", logs), _add(normalizer(a), reduce_last(_mul(a, logs)))
