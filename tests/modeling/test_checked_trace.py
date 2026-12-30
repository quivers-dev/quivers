"""`BoundModel.trace` conditions the latents of a checked program.

A checked program runs on the reference machine, so the sites a run reaches
are those its computation reaches, which may depend on the values it draws.
The trace conditions on the latents given, and refuses a name that is an
external input or a site the run never reaches.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributions as D

from quivers.effects.checked_program import CheckedProgram
from quivers.effects.interpreter import REFERENCE_EVALUATOR
from quivers.modeling import Model
from quivers.qiec.execution import ExecutionFailure

# the recursive call makes the program run as its checked computation
CHECKED = """object One : FinSet 1
object Out : Real 1
define shift(x : Real) : Real !{} =
    if x <= 0.0 then
        return 0.0
    else
        let rest <- shift(x - 1.0)
        return x + rest
program checked(x : Real, y : Real) : One -> Out
    let s <- shift(x)
    let b <- sample Normal(loc=0.0, scale=1.0)
    let mu = b * s
    observe y <- Normal(loc=mu, scale=1.0)
    return b
export checked
"""

DATA = {"x": torch.tensor(2.0), "y": torch.tensor(0.5)}

PACKED = """object Tick : FinSet 2
object State : Real 2

define shift(x : Real) : Real !{} =
    if x <= 0.0 then
        return 0.0
    else
        let rest <- shift(x - 1.0)
        return x + rest

program checked(tick, state) : Tick * State -> State
    let s <- shift(state[1])
    let b <- sample Normal(loc=s, scale=1.0)
    let result = state + [b, state[0]]
    return result
export checked
"""


def test_checked_product_recovers_positions_and_the_complete_state() -> None:
    """The second coordinate participates in both the score and its gradient."""
    x = torch.tensor([[1.0, 1.0, 2.0], [0.0, 2.0, 1.0]], requires_grad=True)
    bound = Model(PACKED).bind({}, input=x[:1])
    assert isinstance(bound.program, CheckedProgram)
    b = torch.tensor([0.4, 0.7])
    actual = bound.program.log_joint(x, {"b": b})
    expected = D.Normal(torch.tensor([3.0, 1.0]), 1.0).log_prob(b)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x)[0],
        torch.tensor([[0.0, 0.0, -5.2], [0.0, 0.0, -0.3]]),
    )
    for bad in (0.5, float("nan"), float("inf")):
        with pytest.raises(ExecutionFailure, match="'tick' .* is not an integer"):
            bound.program.log_joint(torch.tensor([[bad, 1.0, 2.0]]), {"b": b[:1]})
    with pytest.raises(ExecutionFailure, match="outside Fin 2"):
        bound.program.log_joint(torch.tensor([[2.0, 1.0, 2.0]]), {"b": b[:1]})
    invalid = x.detach().clone()
    invalid[1, 0] = 2.0
    with pytest.raises(ExecutionFailure, match="outside Fin 2"):
        bound.program.log_joint(invalid, {"b": b})
    invalid[1, 0] = 0.5
    with pytest.raises(ExecutionFailure, match="'tick' .* is not an integer"):
        bound.program.log_joint(invalid, {"b": b})
    with pytest.raises(ValueError, match="domain factors"):
        bound.program.log_joint(x[:, :2], {"b": b})


@pytest.mark.parametrize("reference", [False, True], ids=["trace", "reference"])
def test_a_checked_program_traces_at_the_given_latent(reference: bool) -> None:
    bound = Model(CHECKED).bind(DATA)
    assert isinstance(bound.program, CheckedProgram)
    b = torch.tensor([0.4], requires_grad=True)
    if reference:
        given = {**DATA, "b": b}
        sample = REFERENCE_EVALUATOR.sample_program(
            bound.program, bound.input, torch.Size(), given
        )
        assert isinstance(sample, torch.Tensor)
        torch.testing.assert_close(sample, b)
        actual = REFERENCE_EVALUATOR.log_joint(bound.program, bound.input, given)
    else:
        actual = bound.trace({"b": b}).log_joint
        assert actual is not None
    # shift(2.0) = 2.0 + 1.0 + 0.0, so y is scored under Normal(3 b, 1)
    expected = D.Normal(0.0, 1.0).log_prob(b) + D.Normal(3.0 * b, 1.0).log_prob(
        torch.tensor(0.5)
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), b)[0],
        torch.autograd.grad(expected.sum(), b)[0],
    )


@pytest.mark.parametrize("name", ["q", "s", "x", "y"])
def test_a_checked_trace_refuses_a_name_that_is_not_a_latent_site(name) -> None:
    # `q` names nothing, `s` a let binding, `x` a datum, `y` an observation
    bound = Model(CHECKED).bind(DATA)
    with pytest.raises(ValueError, match=rf"unknown latent sites: \['{name}'\]"):
        bound.trace({"b": torch.tensor([0.4]), name: torch.tensor([0.1])})


def test_a_fit_with_a_static_extent_call_traces_its_latent() -> None:
    # fields of a record passed to a define with a static extent: the
    # program runs as its checked computation
    source = """record W {copy : Real, stop : Real}
object Row : FinSet 3
object Out : Real 1

define made(a : Real) : W !{} =
    return {copy = a, stop = 1.0 - a}

define sized[s : Nat](v : Real[Fin s]) : Real !{} =
    return v[0] + 2.0 * v[1]

program fit(y : Real[Fin Row]) : Row -> Out
    let a <- sample Normal(loc=0.0, scale=1.0)
    let p <- made(a)
    let t <- sized[2]([p.copy, p.stop])
    observe y : Row <- Normal(loc=t, scale=1.0)
    return a
export fit
"""
    y = torch.tensor([0.5, 1.0, 1.5])
    bound = Model(source).bind({"y": y})
    a = torch.tensor([0.25])
    actual = bound.trace({"a": a}).log_joint
    assert actual is not None
    # t = copy + 2 stop = a + 2 (1 - a) = 2 - a
    expected = D.Normal(0.0, 1.0).log_prob(a) + D.Normal(2.0 - a, 1.0).log_prob(y).sum()
    torch.testing.assert_close(actual.reshape(()), expected.reshape(()))
