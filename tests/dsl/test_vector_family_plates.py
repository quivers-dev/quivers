"""Real vector families drawn once per row of a plate.

A family whose semantic record has one real event axis fed by a parameter
draws one vector per plate row, at the width of the ``over`` axis. The
compiler reads that from the record, so every such family, not only the
Gaussian ones, gets a per-row vector, and its log density is the sum of
the family's density over rows.
"""

from __future__ import annotations

import pytest
import torch

from quivers.continuous._group_laplace import GroupLaplace
from quivers.continuous._multivariate_student_t import MultivariateStudentT
from quivers.inference.trace import trace
from quivers.modeling import Model


@pytest.fixture(autouse=True)
def _float64():
    """Build every literal tensor in float64, matching the references' inputs."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


_ROWS, _WIDTH = 4, 3


def _source(family: str) -> str:
    return f"""object Src : FinSet {_ROWS}
object Time : FinSet {_WIDTH}
object Out : Real 1
program draws(c : Real[Fin Time], L : Real[Fin Time, Fin Time], u : Real[Fin Src]) : Src -> Out
    let J : Src <- sample {family} [over=Time, iid_over=Src]
    let y = sum(J) + sum(u)
    return y
export draws
"""


def _law(family: str, center: torch.Tensor, lower: torch.Tensor):
    if family.startswith("MultivariateStudentT"):
        return MultivariateStudentT(torch.tensor(4.0), center, scale_tril=lower)
    if family.startswith("MultivariateNormal"):
        return torch.distributions.MultivariateNormal(center, scale_tril=lower)
    return GroupLaplace(center, torch.tensor(0.5))


@pytest.mark.parametrize(
    "family",
    [
        "MultivariateNormal(loc=c, scale_tril=L)",
        "MultivariateStudentT(df=4.0, loc=c, scale_tril=L)",
        "GroupLaplace(loc=c, scale=0.5)",
    ],
)
def test_each_plate_row_is_one_vector_at_the_event_width(family: str) -> None:
    center = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
    lower = torch.tensor(
        [[1.0, 0.0, 0.0], [0.3, 0.8, 0.0], [-0.2, 0.1, 0.6]], dtype=torch.float64
    )
    values = torch.randn(_ROWS, _WIDTH, dtype=torch.float64)
    bound = Model(_source(family)).bind(
        {"c": center, "L": lower, "u": torch.zeros(_ROWS, dtype=torch.float64)}
    )
    recorded = trace(
        bound.require_tensor_program(),
        bound.input,
        {**bound.tensor_data(), "J": values},
    )
    site = recorded.sites["J"]
    assert isinstance(site.value, torch.Tensor)
    assert tuple(site.value.shape) == (_ROWS, _WIDTH)
    expected = _law(family, center, lower).log_prob(values).sum()
    assert float(site.log_prob.sum()) == pytest.approx(float(expected), abs=1e-9)


def test_an_unclamped_draw_has_the_plate_and_event_axes() -> None:
    center = torch.zeros(_WIDTH, dtype=torch.float64)
    lower = torch.eye(_WIDTH, dtype=torch.float64)
    bound = Model(_source("MultivariateStudentT(df=4.0, loc=c, scale_tril=L)")).bind(
        {"c": center, "L": lower, "u": torch.zeros(_ROWS, dtype=torch.float64)}
    )
    recorded = trace(bound.require_tensor_program(), bound.input, bound.tensor_data())
    value = recorded.sites["J"].value
    assert isinstance(value, torch.Tensor)
    assert tuple(value.shape) == (_ROWS, _WIDTH)
