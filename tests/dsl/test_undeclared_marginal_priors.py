"""A marginalized class latent whose prior is an undeclared vector.

The vector of class weights is one distribution over the classes, both
where the block sums the latent out and where a run draws one value of it.
The program states no size for the vector, so its layout follows from the
latent, of which the block has one.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads

_SOURCE = """\
object State : FinSet SIZE
object Row : FinSet 1

family Measurement : Type = Real

export program fit : Row -> Measurement
    marginalize s : State <- Categorical(PARAMETER=q)
        observe y <- Normal(loc=w[s], scale=1.0)
    return y
"""

_NESTED = """\
object State : FinSet 3
object Row : FinSet 1

family Measurement : Type = Real

export program fit : Row -> Measurement
    marginalize r : State <- Categorical(probs=p)
        marginalize s : State <- Categorical(probs=q)
            let mean = w[r] + v[s]
            observe y <- Normal(loc=mean, scale=1.0)
    return y
"""


def _joints(
    source: str, data: dict[str, tuple[float, ...]], y: float
) -> tuple[float, float]:
    """The log joint of the compiled program and of the reference machine."""
    module = loads(source)
    program = module.morphism
    assert type(program) is MonadicProgram
    tensors = {name: torch.tensor(v, dtype=torch.float64) for name, v in data.items()}
    compiled = program.log_joint(
        torch.zeros(1, dtype=torch.long),
        {**tensors, "y": torch.tensor([y], dtype=torch.float64)},
    )
    reference = module.run("fit", data={**data, "y": y}, seed=0)
    assert reference.log_joint is not None
    return float(compiled), float(reference.log_joint)


@pytest.mark.parametrize("size", [1, 2, 4])
@pytest.mark.parametrize("parameter", ["probs", "logits"])
def test_an_undeclared_class_prior_is_one_distribution(
    size: int, parameter: str
) -> None:
    total = size * (size + 1) / 2
    probabilities = [(index + 1) / total for index in range(size)]
    means = tuple(1.5 * index for index in range(size))
    y = 0.7
    expected = math.log(
        sum(
            weight * math.exp(-0.5 * (y - mean) ** 2) / math.sqrt(2 * math.pi)
            for weight, mean in zip(probabilities, means, strict=True)
        )
    )
    given = tuple(
        weight if parameter == "probs" else math.log(weight) + 0.3
        for weight in probabilities
    )
    source = _SOURCE.replace("SIZE", str(size)).replace("PARAMETER", parameter)
    compiled, reference = _joints(source, {"q": given, "w": means}, y)
    assert reference == pytest.approx(expected, abs=1e-12)
    assert compiled == pytest.approx(expected, abs=1e-12)


def test_nested_undeclared_class_priors_are_one_distribution_each() -> None:
    compiled, reference = _joints(
        _NESTED,
        {
            "p": (0.2, 0.3, 0.5),
            "q": (0.6, 0.3, 0.1),
            "w": (0.0, 1.0, 2.0),
            "v": (0.0, 10.0, 20.0),
        },
        0.7,
    )
    assert compiled == pytest.approx(reference, abs=1e-12)


def test_a_run_draws_one_class_from_an_undeclared_prior() -> None:
    program = loads(_SOURCE.replace("SIZE", "4").replace("PARAMETER", "probs")).morphism
    assert type(program) is MonadicProgram
    weights = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    means = torch.tensor([0.0, 100.0, 200.0, 300.0], dtype=torch.float64)
    torch.manual_seed(0)
    drawn = program.rsample(
        torch.zeros(3, dtype=torch.long), observations={"q": weights, "w": means}
    )
    assert isinstance(drawn, torch.Tensor)
    assert torch.all((drawn - 200.0).abs() < 10.0)
