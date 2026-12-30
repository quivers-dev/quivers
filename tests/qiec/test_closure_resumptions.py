"""A multi-shot handler can keep a function of immutable values (#651)."""

import pytest
import torch

from quivers.dsl import loads


_SOURCE = """import std.data as D

effect Choice
    split : Real -> Bool

instance choice : Choice

handler expecting for Choice : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
    split(take : Real) resumes omega =>
        let yes <- resume(true)
        let no <- resume(false)
        return exp(take) * yes + (1.0 - exp(take)) * no

define flip(total : Real, i : Int) : Real !{choice} =
    let taken <- perform choice.split(log(0.25))
    return select(taken, total + 1.0, total)

define expected_count() : Real !{} =
    let indices <- D.range(0, 2)
    handle choice with expecting in
        D.fold_left[Int, Real](flip, 0.0, indices)

define walk(chance : Int -> Real !{}, left : Int, total : Real) : Real !{choice} =
    if left == 0 then
        return total
    else
        let p <- chance(left)
        let taken <- perform choice.split(log(p))
        walk(chance, left - 1, select(taken, total + 1.0, total))

define expected(p : Real) : Real !{} =
    handle choice with expecting in
        walk(i -> p, 2, 0.0)

define inside(p : Real) : Real !{} =
    handle choice with expecting in
        walk(chance, 2, 0.0)
where
    define chance(i : Int) : Real !{} =
        handle choice with expecting in
            let yes <- perform choice.split(log(p))
            return select(yes, 1.0, 0.0)
"""


@pytest.fixture(scope="module")
def counts():
    return loads(_SOURCE)


def test_a_multishot_handler_can_enumerate_a_fold(counts):
    assert float(counts.run("expected_count").value) == pytest.approx(0.5)


@pytest.mark.parametrize("name", ["expected", "inside"])
def test_recursive_calls_can_carry_a_closure_and_differentiate_each_shot(counts, name):
    # Two Bernoulli trials of parameter p. In "inside" a nested handler
    # computes p itself as the expectation of one such trial.
    p = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    result = counts.run(name, p).value
    assert result.item() == pytest.approx(0.5)
    (gradient,) = torch.autograd.grad(result, p)
    assert gradient.item() == pytest.approx(2.0)
