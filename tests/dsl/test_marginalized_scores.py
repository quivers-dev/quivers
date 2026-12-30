"""A score of a ``marginalize`` body weighs the value of the latent it is computed at.

The body's density at one value of the latent is the product of what its steps
add there, a ``score`` among them, and the block reduces those densities over
the latent's values with the prior. Where the score is added is visible when it
reads the latent, and also when it does not and the reduction does not commute
with adding a constant: a ``sum`` counts it once per value.

Each expected value and gradient is computed here with ``torch`` from the
prior, the score, and ``torch.distributions``, and both runtimes are held to it.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch.distributions import Normal

from quivers.continuous.tensor_backend import TensorBackend
from quivers.modeling import Model
from quivers.qiec.program_runtime import run_program

_TOLERANCE = 1e-12
_LOGITS = (0.1, 0.7, -0.4)
_TABLE = (0.2, -1.0, 0.6)
_Y = 0.4

type _Reduce = Callable[[torch.Tensor], torch.Tensor]

_REDUCTIONS: dict[str, _Reduce] = {
    "logsumexp": lambda weights: torch.logsumexp(weights, 0),
    "sum": lambda weights: weights.sum(0),
    "mean": lambda weights: weights.mean(0),
}

_BLOCK = """\
object Once : FinSet 1
object Value : Real 1

program weighed(w : Real[Fin 3], table : Real[Fin 3], c : Real, y : Real) : Once -> Value
    marginalize a <- Categorical(logits=w) [reduction={reduction}]
{body}
    return 0.0
"""

_OBSERVE = "        observe y <- Normal(loc=table[a], scale=1.0)"
_CONSTANT = "        score evidence = 2.0 * c"
_READS = "        score evidence = c * table[a] * table[a]"
_THROUGH_A_LET = """\
        let level = c * table[a]
        score evidence = level * table[a]"""
_NESTED = """\
        marginalize b <- Categorical(logits=w)
            score evidence = c * table[a] * table[b]
            observe y <- Normal(loc=table[b], scale=1.0)"""


def _inputs() -> dict[str, torch.Tensor]:
    """The program's data, each a leaf that takes a gradient.

    Returns
    -------
    dict[str, torch.Tensor]
        The data by name.
    """
    return {
        "w": torch.tensor(_LOGITS, dtype=torch.float64, requires_grad=True),
        "table": torch.tensor(_TABLE, dtype=torch.float64, requires_grad=True),
        "c": torch.tensor(1.5, dtype=torch.float64, requires_grad=True),
        "y": torch.tensor(_Y, dtype=torch.float64, requires_grad=True),
    }


def _compiled(source: str, data: dict[str, torch.Tensor]) -> torch.Tensor:
    """The log density inference computes.

    Parameters
    ----------
    source : str
        The program.
    data : dict[str, torch.Tensor]
        Its data.

    Returns
    -------
    torch.Tensor
        The log density, a scalar.
    """
    bound = Model(source).bind({name: value.detach() for name, value in data.items()})
    return bound.program.log_joint(bound.input, data).sum()


def _machine(source: str, data: dict[str, torch.Tensor]) -> torch.Tensor:
    """The log density the reference machine computes.

    Parameters
    ----------
    source : str
        The program.
    data : dict[str, torch.Tensor]
        Its data.

    Returns
    -------
    torch.Tensor
        The log density, a scalar.
    """
    model = Model(source)
    run = run_program(
        model.checked_module,
        model.schema.entry.name,
        data=data,
        sites={},
        distributions=TensorBackend(),
    )
    return run.log_joint


@pytest.mark.parametrize("runtime", [_compiled, _machine])
@pytest.mark.parametrize("reduction", _REDUCTIONS)
@pytest.mark.parametrize(
    ("score", "constant"),
    [(_CONSTANT, True), (_READS, False), (_THROUGH_A_LET, False)],
    ids=["constant", "reads-the-latent", "through-a-let"],
)
@pytest.mark.parametrize("position", ["before", "after", "alone"])
def test_a_score_is_weighed_inside_the_reduction(
    runtime: Callable[[str, dict[str, torch.Tensor]], torch.Tensor],
    reduction: str,
    score: str,
    constant: bool,
    position: str,
) -> None:
    lines = {
        "before": (score, _OBSERVE),
        "after": (_OBSERVE, score),
        "alone": (score,),
    }[position]
    source = _BLOCK.format(reduction=reduction, body="\n".join(lines))

    data = _inputs()
    found = runtime(source, data)
    gradients = torch.autograd.grad(found, tuple(data.values()), allow_unused=True)

    own = _inputs()
    added = 2.0 * own["c"] * torch.ones(3) if constant else own["c"] * own["table"] ** 2
    weights = torch.log_softmax(own["w"], 0) + added
    if position != "alone":
        weights = weights + Normal(own["table"], 1.0).log_prob(own["y"])
    expected = _REDUCTIONS[reduction](weights)
    wanted = torch.autograd.grad(expected, tuple(own.values()), allow_unused=True)

    assert found.item() == pytest.approx(expected.item(), abs=_TOLERANCE)
    for name, gradient, want in zip(data, gradients, wanted, strict=True):
        zero = torch.zeros_like(data[name])
        assert torch.allclose(
            zero if gradient is None else gradient,
            zero if want is None else want,
            rtol=0.0,
            atol=_TOLERANCE,
        ), name


@pytest.mark.parametrize("runtime", [_compiled, _machine])
def test_a_nested_score_is_weighed_at_both_latents(
    runtime: Callable[[str, dict[str, torch.Tensor]], torch.Tensor],
) -> None:
    source = _BLOCK.format(reduction="logsumexp", body=_NESTED)
    data = _inputs()
    prior = torch.log_softmax(data["w"], 0)
    table = data["table"]
    weights = (
        prior[:, None]
        + prior[None]
        + data["c"] * table[:, None] * table[None]
        + Normal(table, 1.0).log_prob(data["y"])[None]
    )
    expected = torch.logsumexp(weights.reshape(-1), 0).item()
    assert runtime(source, data).item() == pytest.approx(expected, abs=_TOLERANCE)


@pytest.mark.parametrize("nested", [False, True])
def test_the_block_is_what_its_scores_leave_and_what_the_observation_changes(
    nested: bool,
) -> None:
    """Prior-only inference keeps the first part and drops the second."""
    body = _NESTED if nested else f"{_READS}\n{_OBSERVE}"
    source = _BLOCK.format(reduction="logsumexp", body=body)
    data = {name: value.detach() for name, value in _inputs().items()}
    bound = Model(source).bind(data)
    parts = {
        step.role: step.score(data).sum().item()
        for step in bound.program.steps
        if step.kind == "score"
    }
    prior, table = torch.log_softmax(data["w"], 0), data["table"]
    observed = Normal(table, 1.0).log_prob(data["y"])
    if nested:
        tilted = prior[:, None] + prior + data["c"] * table[:, None] * table
    else:
        tilted = prior + data["c"] * table**2
    kept = torch.logsumexp(tilted.reshape(-1), 0)
    conditional = torch.logsumexp((tilted - kept + observed).reshape(-1), 0)
    assert parts == {
        "potential": pytest.approx(kept.item(), abs=_TOLERANCE),
        "likelihood": pytest.approx(conditional.item(), abs=_TOLERANCE),
    }


def test_a_score_that_rules_out_every_value_gives_zero_density() -> None:
    source = _BLOCK.format(
        reduction="logsumexp", body=f"        score evidence = log(c)\n{_OBSERVE}"
    )
    data = {name: value.detach() for name, value in _inputs().items()}
    data["c"] = torch.zeros((), dtype=torch.float64)
    assert _compiled(source, data).item() == -torch.inf
    assert _machine(source, data).item() == -torch.inf
