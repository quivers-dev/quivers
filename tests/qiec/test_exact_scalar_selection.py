"""Selected tangents of original operands in checked scalar extrema."""

from fractions import Fraction

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    JvpBoundaryError,
    JvpUnsupported,
    RationalDerivativeDeclaration,
    discharge_module,
    dumps,
    exact_gradient,
    exact_jvp,
    exact_mixed_derivative,
    loads,
)

_SOURCE = """
define less(x : Real, y : Real) : Real !{} =
    return min(x * x, 3.0 * y)

define more(x : Real, y : Real) : Real !{} =
    return max(x * x, 3.0 * y)
"""
_POINT = (3, 3)
_DIRECTION = (2, -1)


def _module(source=_SOURCE):
    module = Compiler(parse(source)).qiec_module
    assert module is not None
    return module


def _oracle(name, point, swap=False):
    x, y = point
    operands = ((x * x, (2 * x, 0)), (3 * y, (0, 3)))
    if swap:
        operands = operands[::-1]
    return (min if name == "less" else max)(operands, key=lambda item: item[0])


@pytest.mark.parametrize("name", ("less", "more"))
@pytest.mark.parametrize("swap", (False, True))
def test_nominal_selector_has_exact_regular_and_explicit_first_tie_actions(name, swap):
    original = _module(
        _SOURCE.replace("x * x, 3.0 * y", "3.0 * y, x * x") if swap else _SOURCE
    )
    discharged = discharge_module(original)
    assert not discharged.obstacles
    for module in (original, discharged.module, loads(dumps(original))):
        for point in ((2, 3), (4, 3), _POINT):
            options = {"choose_first_at_ties": True} if point == _POINT else {}
            expected, gradient = _oracle(name, point, swap)
            reverse = exact_gradient(module, name, point, **options)
            assert (reverse.value, reverse.gradient) == (expected, gradient)
            forward = exact_jvp(module, name, point, _DIRECTION, **options)
            tangent = sum(a * b for a, b in zip(gradient, _DIRECTION, strict=True))
            assert (forward.value, forward.tangent) == (expected, tangent)

        for action, options in (
            (exact_gradient, ()),
            (exact_jvp, ((0, 0),)),
            (exact_mixed_derivative, ((0, 0), _DIRECTION)),
        ):
            with pytest.raises(JvpBoundaryError, match="has equal operands"):
                action(module, name, _POINT, *options)


@pytest.mark.parametrize(
    ("name", "left", "right"), (("less", 12, -3), ("more", -3, 12))
)
def test_selected_action_is_distinct_from_the_two_sided_derivative(name, left, right):
    module = _module()
    step = Fraction(1, 256)
    perturbed = [
        tuple(x + t * dx for x, dx in zip(_POINT, _DIRECTION, strict=True))
        for t in (-step, step)
    ]
    selected = exact_jvp(module, name, _POINT, _DIRECTION, choose_first_at_ties=True)
    assert (selected.value, selected.tangent) == (9, 12)
    nearby = [exact_gradient(module, name, point).value for point in perturbed]
    secants = ((nearby[0] - 9) / -step, (nearby[1] - 9) / step)
    actual_left = left - 4 * step if name == "less" else left
    actual_right = right + 4 * step if name == "more" else right
    assert secants == (actual_left, actual_right)
    assert left != right
    assert (nearby[1] - nearby[0]) / (2 * step) != selected.tangent


def test_selectors_evaluate_operands_and_the_tie_option_does_not_relax_guard_domains():
    module = _module("""
define eager(x : Real) : Real !{} =
    return min(1.0 / x, 0.0)
define guarded(x : Real) : Real !{} =
    if x > 0.0 then
        return max(x, x)
    else
        return 0.0
""")
    with pytest.raises(JvpUnsupported, match="division by zero"):
        exact_gradient(module, "eager", (0,), choose_first_at_ties=True)
    with pytest.raises(JvpBoundaryError, match="input-dependent equality boundary"):
        exact_gradient(module, "guarded", (0,), choose_first_at_ties=True)
    with pytest.raises(ValueError, match="choose_first_at_ties must be Boolean"):
        exact_jvp(module, "guarded", (1,), (1,), choose_first_at_ties=1)


def test_opt_in_does_not_substitute_an_authored_derivative_rule():
    module = _module("""
define smooth(x : Real, y : Real) : Real !{} =
    return x * y
define forward(x : Real, y : Real, u : Real, v : Real) : Real !{} =
    return u * y + x * v
define reverse_x(x : Real, y : Real, seed : Real) : Real !{} =
    return y * seed
define reverse_y(x : Real, y : Real, seed : Real) : Real !{} =
    return x * seed
""")
    ids = {entry.name: entry.id for entry in module.computations}
    rule = RationalDerivativeDeclaration(
        primal=ids["smooth"],
        jvp=ids["forward"],
        vjp=(ids["reverse_x"], ids["reverse_y"]),
    )
    assert exact_jvp(module, "smooth", _POINT, _DIRECTION, rule=rule).tangent == 3
    assert exact_gradient(module, "smooth", _POINT, rule=rule).gradient == (3, 3)
    for action, extra in ((exact_gradient, ()), (exact_jvp, (_DIRECTION,))):
        with pytest.raises(
            JvpUnsupported, match="declared derivative cannot select scalar ties"
        ):
            action(
                module, "smooth", _POINT, *extra, rule=rule, choose_first_at_ties=True
            )


def test_a_selected_constant_tie_does_not_certify_a_later_guard():
    module = _module("""
define downstream(x : Real) : Real !{} =
    let selected = min(0.0, x)
    if selected < 0.0 then
        return 2.0
    else
        return x
define constant_at_tie(x : Real) : Real !{} =
    return 7.0 + min(0.0, x)
""")
    policy = {"choose_first_at_ties": True}
    reverse = exact_gradient(module, "constant_at_tie", (0,), **policy)
    assert (reverse.value, reverse.gradient) == (7, (0,))
    forward = exact_jvp(module, "constant_at_tie", (0,), (1,), **policy)
    assert (forward.value, forward.tangent) == (7, 0)
    assert exact_gradient(module, "downstream", (1,)).gradient == (1,)
    assert exact_gradient(module, "downstream", (-1,)).value == 2
    for action, extra in ((exact_gradient, ()), (exact_jvp, ((0,),))):
        with pytest.raises(JvpBoundaryError, match="input-dependent equality boundary"):
            action(module, "downstream", (0,), *extra, choose_first_at_ties=True)
