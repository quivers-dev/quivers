"""A law whose parameters do not fix the size of a draw takes it from the event.

`LKJCholesky` and `LogisticNormal` have scalar parameters and a draw of
several coordinates. Each is scored by a program's native steps and by its
checked computation, at literal and at computed parameters, and both are
compared with the density torch gives the observation.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch.distributions import (
    Dirichlet,
    Distribution,
    HalfNormal,
    LKJCholesky,
    LogisticNormal,
    Normal,
)

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from tests.dsl._checked_runtime import checked_program

SHIFT = 0.4
FACTOR = torch.linalg.cholesky(
    torch.tensor([[1.0, 0.3, 0.2], [0.3, 1.0, 0.4], [0.2, 0.4, 1.0]])
)
SIMPLEX = torch.tensor([0.2, 0.3, 0.5])

LAWS: dict[str, tuple[torch.Tensor, Callable[[float], Distribution]]] = {
    "LKJCholesky(concentration=a)": (FACTOR, lambda a: LKJCholesky(3, a)),
    "LKJCholesky(concentration=2.0)": (FACTOR, lambda a: LKJCholesky(3, 2.0)),
    "LogisticNormal(loc=b, scale=a)": (
        SIMPLEX,
        lambda a: LogisticNormal(torch.full((2,), SHIFT), torch.full((2,), a)),
    ),
    "LogisticNormal(loc=0.5, scale=2.0)": (
        SIMPLEX,
        lambda a: LogisticNormal(torch.full((2,), 0.5), torch.full((2,), 2.0)),
    ),
    "Dirichlet(concentration=a)": (SIMPLEX, lambda a: Dirichlet(torch.full((3,), a))),
}
"""Each law as a program writes it, an observation, and its reference at ``a``."""


def _native(source: str) -> MonadicProgram:
    """The program run by its native steps.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    MonadicProgram
        The program.
    """
    program = loads(source).morphism
    assert type(program) is MonadicProgram
    return program


@pytest.mark.parametrize("runtime", [_native, checked_program])
@pytest.mark.parametrize("law", LAWS)
def test_a_law_takes_the_size_of_its_draw_from_the_event(
    law: str, runtime: Callable[[str], MonadicProgram]
) -> None:
    observed, reference = LAWS[law]
    program = runtime(f"""object Dim : FinSet 3
object R : Real 1

program p : R -> R
    let a <- sample HalfNormal(scale=1.0)
    let b <- sample Normal(loc=0.0, scale=1.0)
    observe y : Dim <- {law}
    return b

export p
""")
    for scale in (0.7, 2.0, 3.5):
        sites = {
            "a": torch.tensor([scale]),
            "b": torch.tensor([SHIFT]),
            "y": observed,
        }
        expected = (
            HalfNormal(1.0).log_prob(torch.tensor(scale))
            + Normal(0.0, 1.0).log_prob(torch.tensor(SHIFT))
            + reference(scale).log_prob(observed)
        )
        found = program.log_joint(torch.zeros(1, 1), sites)
        torch.testing.assert_close(found.reshape(()), expected, atol=1e-5, rtol=1e-5)
