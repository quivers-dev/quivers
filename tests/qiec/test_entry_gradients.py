"""Gradients of an entry run under a differentiable distribution backend.

A computation that scores a Categorical, and one that reads the log
marginal of a ``marginalize`` block over a Categorical through an authored
``Score`` handler, are run by ``invoke_entry`` with ``TensorBackend``. Their
values and gradients are held at ``abs=1e-12`` to the closed forms written
here in torch: ``log_softmax(logits)[1]`` and
``logsumexp(log_softmax(log_weight) + log_likelihood)``. Under the default
reference backend, which computes in host numbers, the same runs are refused
rather than answered without a gradient.
"""

from __future__ import annotations

import pytest
import torch

from quivers.continuous import TensorBackend
from quivers.dsl import loads
from quivers.qiec import ExecutionFailure, QiecModule, invoke_entry

_ABS = 1e-12

_SOURCE = """\
import std.weights as weights

object Value : Real 1

program mixture_law[Alternative : Nat](log_weight : Real[Fin Alternative], log_likelihood : Real[Fin Alternative]) : Unit -> Value
    marginalize alternative <- Categorical(logits=log_weight)
        score evidence = log_likelihood[alternative]
    let returned = 0.0
    return returned

export define marginalized(log_weight : Real[Fin 2], log_likelihood : Real[Fin 2]) : Real !{} =
    let run <- weighed(log_weight, log_likelihood)
    return weight_value(run[1])

define weighed(log_weight : Real[Fin 2], log_likelihood : Real[Fin 2]) : Real * LogWeight !{} =
    handle score with weights.weigh in
        mixture_law[2](log_weight, log_likelihood)

export define declared(logits : Real[Fin 2]) : Real !{} =
    return weight_value(log_prob(Categorical(logits=logits), 1))
"""


@pytest.fixture(scope="module")
def module() -> QiecModule:
    """The checked module of the source.

    Returns
    -------
    QiecModule
        The module lowered from ``_SOURCE``.
    """
    lowered = loads(_SOURCE).qiec
    assert lowered is not None
    return lowered


def _leaf(*values: float) -> torch.Tensor:
    """A float64 vector that requires a gradient.

    Parameters
    ----------
    *values : float
        Its entries.

    Returns
    -------
    torch.Tensor
        The leaf tensor.
    """
    return torch.tensor(values, dtype=torch.float64, requires_grad=True)


def _differentiated(
    module: QiecModule, name: str, *arguments: torch.Tensor
) -> tuple[float, tuple[torch.Tensor, ...]]:
    """Run an entry under the tensor backend and differentiate its value.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    name : str
        The entry, answering a scalar.
    *arguments : torch.Tensor
        Its arguments, each requiring a gradient.

    Returns
    -------
    tuple[float, tuple[torch.Tensor, ...]]
        The value and the gradient of each argument.
    """
    run = invoke_entry(module, name, arguments, distributions=TensorBackend())
    value = run.value
    assert isinstance(value, torch.Tensor)
    gradients = torch.autograd.grad(value, arguments)
    return float(value.detach()), tuple(gradients)


@pytest.mark.parametrize("logits", [(0.0, 1.2), (-0.7, 0.4), (2.0, 2.0)])
def test_a_categorical_log_probability_keeps_its_gradient(
    module: QiecModule, logits: tuple[float, float]
) -> None:
    value, (gradient,) = _differentiated(module, "declared", _leaf(*logits))
    reference = _leaf(*logits)
    closed = torch.log_softmax(reference, 0)[1]
    (expected,) = torch.autograd.grad(closed, (reference,))
    assert value == pytest.approx(float(closed.detach()), abs=_ABS)
    assert torch.allclose(gradient, expected, rtol=0.0, atol=_ABS)
    assert not torch.allclose(gradient, torch.zeros(2, dtype=torch.float64))


@pytest.mark.parametrize(
    ("log_weight", "log_likelihood"),
    [
        ((0.0, 1.2), (-1.0, -2.0)),
        ((0.3, -0.3), (-0.5, -0.5)),
        ((1.5, 0.0), (0.2, -3.0)),
    ],
)
def test_a_marginalized_categorical_keeps_the_gradient_of_its_log_marginal(
    module: QiecModule,
    log_weight: tuple[float, float],
    log_likelihood: tuple[float, float],
) -> None:
    value, (weight_gradient, likelihood_gradient) = _differentiated(
        module, "marginalized", _leaf(*log_weight), _leaf(*log_likelihood)
    )
    weights, likelihoods = _leaf(*log_weight), _leaf(*log_likelihood)
    closed = torch.logsumexp(torch.log_softmax(weights, 0) + likelihoods, 0)
    expected_weight, expected_likelihood = torch.autograd.grad(
        closed, (weights, likelihoods)
    )
    assert value == pytest.approx(float(closed.detach()), abs=_ABS)
    assert torch.allclose(weight_gradient, expected_weight, rtol=0.0, atol=_ABS)
    assert torch.allclose(likelihood_gradient, expected_likelihood, rtol=0.0, atol=_ABS)
    # The gradient of the log marginal in the likelihoods is the posterior.
    assert float(likelihood_gradient.sum()) == pytest.approx(1.0, abs=_ABS)


def test_the_reference_backend_refuses_an_argument_with_a_gradient(
    module: QiecModule,
) -> None:
    with pytest.raises(ExecutionFailure, match="keep no gradient"):
        invoke_entry(module, "declared", (_leaf(0.0, 1.2),))
