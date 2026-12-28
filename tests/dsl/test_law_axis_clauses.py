"""An ``over`` clause on a draw from another law counts each axis once.

The expected density of each draw is the normal density computed directly,
with the location laid out by hand along the axes of the value. The checked
runtime is not the reference here: both runtimes take the plate of the draw
from one elaborated site, so an axis that the elaboration counts twice, or
pairs with the wrong element of the location, is wrong on both.
"""

from __future__ import annotations

import pytest
import torch
from torch.distributions import Normal

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.program import Program

_SIZES = {"R": 4, "A": 2, "B": 3}
_RESTRICT = "Restrict(base=Normal(loc=u, scale=1.0), low=-40.0, high=40.0)"

type Nested = float | tuple[Nested, ...]


def _independent(count: int) -> str:
    """Write an ``Independent`` normal law at location ``u``.

    Parameters
    ----------
    count : int
        The number of batch axes made event axes.

    Returns
    -------
    str
        The law.
    """
    return (
        f"Independent(base=Normal(loc=u, scale=1.0), reinterpreted_batch_ndims={count})"
    )


def _source(law: str, axes: str, draw: str, clause: str) -> str:
    """Write a program with one draw from a law.

    Parameters
    ----------
    law : str
        The law, which reads the input ``u``.
    axes : str
        The axes of ``u``, one letter each.
    draw : str
        The draw up to its law.
    clause : str
        The axis clause, or nothing.

    Returns
    -------
    str
        The source.
    """
    step = f"{draw} {law} {clause}".rstrip()
    shape = f"[{', '.join(f'Fin {axis}' for axis in axes)}]" if axes else ""
    return f"""
object R : FinSet 4
object A : FinSet 2
object B : FinSet 3
family Measurement : Type = Real

export program m(u : Real{shape}) : R -> Measurement
    {step}
    return v
"""


def _nested(value: torch.Tensor) -> Nested:
    """Read a tensor as nested tuples.

    Parameters
    ----------
    value : torch.Tensor
        The tensor.

    Returns
    -------
    Nested
        A number for a scalar, else one tuple per leading entry.
    """
    if value.ndim == 0:
        return float(value)
    return tuple(_nested(row) for row in value)


def _scores(
    program: Program, location: torch.Tensor, value: torch.Tensor, observed: bool
) -> tuple[float, float]:
    """Score one value of the draw on the compiled and the checked runtime.

    Parameters
    ----------
    program : Program
        The program.
    location : torch.Tensor
        The value of ``u``.
    value : torch.Tensor
        The value of ``v``.
    observed : bool
        Whether ``v`` is observed.

    Returns
    -------
    tuple[float, float]
        The compiled and the checked log joint density.
    """
    compiled = program.morphism.log_joint(
        torch.zeros(1, 1, dtype=torch.float64), {"u": location, "v": value}
    )
    given = {"v": _nested(value)}
    data = {"u": _nested(location)}
    checked = program.run(
        "m",
        data={**data, **given} if observed else data,
        sites={} if observed else given,
        seed=0,
    )
    return float(compiled.sum()), float(checked.log_joint)


@pytest.mark.parametrize("observed", [False, True], ids=["sample", "observe"])
@pytest.mark.parametrize(
    ("law", "axes", "plate", "clause", "value_axes"),
    [
        (_independent(0), "B", "", "[over=B]", "B"),
        (_independent(1), "B", "", "[over=B]", "B"),
        (_independent(0), "AB", "", "[over=[A, B]]", "AB"),
        (_independent(1), "AB", "", "[over=[A, B]]", "AB"),
        (_independent(0), "AB", "", "", "AB"),
        (_independent(1), "AB", "", "", "AB"),
        (_independent(1), "RAB", "", "[over=[R, A, B]]", "RAB"),
        (_independent(2), "RAB", "", "[over=[R, A, B]]", "RAB"),
        (_independent(2), "AB", "", "[over=[A, B]]", "AB"),
        (_independent(0), "RB", "R", "[over=B]", "RB"),
        (_independent(1), "RB", "R", "[over=B]", "RB"),
        (_independent(0), "RAB", "R", "[over=[A, B]]", "RAB"),
        (_independent(1), "RAB", "R", "[over=[A, B]]", "RAB"),
        (_independent(2), "RAB", "R", "[over=[A, B]]", "RAB"),
        (_independent(2), "AB", "R", "[over=[A, B]]", "RAB"),
        (_independent(2), "AB", "R", "", "RAB"),
        (_independent(2), "RB", "R", "", "RRB"),
        (_independent(1), "R", "R", "", "RR"),
        (_independent(0), "B", "B", "[over=B]", "B"),
        (_independent(1), "B", "B", "[over=B]", "B"),
    ],
)
def test_a_clause_names_the_axes_a_law_has(
    law: str, axes: str, plate: str, clause: str, value_axes: str, observed: bool
) -> None:
    """The value has the plate's axes and the law's own, each once."""
    annotation = f"v : {plate}" if plate else "v"
    draw = f"observe {annotation} <-" if observed else f"let {annotation} <- sample"
    program = loads(_source(law, axes, draw, clause))
    generator = torch.Generator().manual_seed(3)
    location, value = (
        torch.randn(
            [_SIZES[axis] for axis in names], dtype=torch.float64, generator=generator
        )
        for names in (axes, value_axes)
    )
    expected = float(Normal(location, 1.0).log_prob(value).sum())
    assert _scores(program, location, value, observed) == pytest.approx(
        (expected, expected), abs=1e-9
    )


@pytest.mark.parametrize("observed", [False, True], ids=["sample", "observe"])
@pytest.mark.parametrize("law", [_independent(0), _RESTRICT], ids=["own", "restrict"])
@pytest.mark.parametrize("over", ["", "B", "AB"])
@pytest.mark.parametrize(("axes", "plate"), [("", ""), ("", "R"), ("R", "R")])
def test_a_clause_repeats_a_law_with_no_axis(
    axes: str, plate: str, over: str, law: str, observed: bool
) -> None:
    """Each copy along the clause reads the law at its own plate element."""
    annotation = f"v : {plate}" if plate else "v"
    draw = f"observe {annotation} <-" if observed else f"let {annotation} <- sample"
    clause = f"[over=[{', '.join(over)}]]" if over else ""
    program = loads(_source(law, axes, draw, clause))
    generator = torch.Generator().manual_seed(5)
    location = torch.randn(
        [_SIZES[axis] for axis in axes], dtype=torch.float64, generator=generator
    )
    value = torch.randn(
        [_SIZES[axis] for axis in plate + over],
        dtype=torch.float64,
        generator=generator,
    )
    aligned = location.reshape([*location.shape, *[1] * len(over)])
    expected = float(Normal(aligned, 1.0).log_prob(value).sum())
    assert _scores(program, location, value, observed) == pytest.approx(
        (expected, expected), abs=1e-9
    )


@pytest.mark.parametrize("draw", ["let v <- sample", "observe v <-"])
@pytest.mark.parametrize("count", [0, 1, 2])
def test_a_clause_that_misses_an_axis_of_the_law_is_refused(
    count: int, draw: str
) -> None:
    """The refusal gives the axes of the law and the axes named."""
    with pytest.raises(QiecDiagnosticError) as failure:
        loads(_source(_independent(count), "AB", draw, "[over=B]"))
    assert str(failure.value) == (
        "<source>:6:4: [qiec-distribution] the law drawn at 'v' has axes of 2 x 3 "
        "entries, and its `over` clause names axes of 3; name the law's own axes, "
        "or omit the clause"
    )
