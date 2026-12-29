"""A plated draw of a matrix family holds one matrix per plate row.

``let sigma : Item <- sample Wishart(...)`` whose arguments fix the matrix
is a plate over ``Item`` of matrices on the checked path, and the compiled
runtime draws and scores it so: a ``(|Item|, K, K)`` value, each row an
independent draw, scored as the sum of the rows' densities, that a body
indexes as ``sigma[i, j, k]``.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributions as D

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.inference import trace

HEAD = """object Dim : FinSet 2
object Item : FinSet 3
object One : FinSet 1
program p : One -> Real 1
    {step}
    return sigma
export p
"""

COVARIANCE = [[1.0, 0.5], [0.5, 1.25]]
TRIL = [[1.0, 0.0], [0.5, 1.0]]


def _program(step: str) -> tuple[MonadicProgram, tuple[str, ...]]:
    """Compile a program around one draw of ``sigma``.

    Parameters
    ----------
    step : str
        The draw, and any steps after it.

    Returns
    -------
    tuple[MonadicProgram, tuple[str, ...]]
        The compiled program and the names of the batch axes the checked
        program gives ``sigma``.
    """
    module = loads(HEAD.format(step=step))
    program = module.morphism
    assert isinstance(program, MonadicProgram)
    checked = module.qiec
    assert checked is not None
    site = next(s for s in checked.entries[0].sites if s.name == "sigma")
    return program, tuple(axis.name for axis in site.batch)


CASES = {
    "wishart-annotated": (
        f"let sigma : Item <- sample Wishart(df=4.0, covariance_matrix={COVARIANCE})",
        D.Wishart(torch.tensor(4.0), covariance_matrix=torch.tensor(COVARIANCE)),
    ),
    "wishart-annotated-with-axes": (
        "let sigma : Item <- sample Wishart(df=4.0, "
        f"covariance_matrix={COVARIANCE}) [over=[Dim, Dim]]",
        D.Wishart(torch.tensor(4.0), covariance_matrix=torch.tensor(COVARIANCE)),
    ),
    "inverse-wishart": (
        f"let sigma : Item <- sample InverseWishart(df=4.0, scale_tril={TRIL})",
        None,
    ),
    "lkj-cholesky": (
        "let sigma : Item <- sample LKJCholesky(concentration=1.5) [over=[Dim, Dim]]",
        D.LKJCholesky(2, 1.5),
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_plated_matrix_draw_holds_one_matrix_per_row(case: str) -> None:
    """The compiled draw has the checked plate's rows, each a whole matrix."""
    step, _ = CASES[case]
    program, batch = _program(f"{step}\n    let corner = sigma[2, 1, 1]")
    assert batch == ("Item",)
    value = trace(program, torch.zeros(1, 1)).sites["sigma"].value
    assert isinstance(value, torch.Tensor)
    assert tuple(value.shape) == (3, 2, 2)


@pytest.mark.parametrize(
    "case", sorted(name for name, (_, law) in CASES.items() if law is not None)
)
def test_a_plated_matrix_draw_scores_the_sum_of_its_rows(case: str) -> None:
    """Each row is scored under the family, flat or structured."""
    step, law = CASES[case]
    assert law is not None
    program, _ = _program(step)
    rows = law.sample((3,))
    expected = law.log_prob(rows).sum()
    for layout in (rows, rows.reshape(3, 4)):
        actual = program.log_joint(torch.zeros(1, 1), {"sigma": layout}).sum()
        torch.testing.assert_close(actual, expected)


def test_an_unplated_matrix_draw_is_one_matrix() -> None:
    """A draw over its event axes alone stays one matrix."""
    program, batch = _program(
        f"let sigma <- sample Wishart(df=4.0, covariance_matrix={COVARIANCE}) "
        "[over=[Dim, Dim]]"
    )
    assert batch == ()
    value = trace(program, torch.zeros(1, 1)).sites["sigma"].value
    assert isinstance(value, torch.Tensor)
    assert value.reshape(-1).numel() == 4
