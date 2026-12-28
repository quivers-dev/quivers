"""An observation's weights and recorded events, one for each of its entries.

Each expected score is a weighted sum of densities torch computes here.
"""

from __future__ import annotations

import pytest
import torch
from torch.distributions import Normal

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.program import Program

_DTYPE = torch.float64
_SIZES = {"A": 2, "B": 4, "C": 3}
_LAW = Normal(torch.tensor(0.25, dtype=_DTYPE), torch.tensor(1.5, dtype=_DTYPE))
type _Nested = float | tuple["_Nested", ...]

_FORMS = {
    "rows": ("v : B <- {law}", "", "B"),
    "clause": ("v <- {law}", "over=B", "B"),
    "repeated": ("v <- {law}", "over=B, iid_over=[C, A]", "CAB"),
    "annotated": ("v : C <- {law}", "over=[A, B]", "CAB"),
}
"""Each form of an observation, its clause, and the objects of its entries."""


def _nested(value: torch.Tensor) -> _Nested:
    """A tensor as the nested tuples a run takes.

    Parameters
    ----------
    value : torch.Tensor
        The tensor.

    Returns
    -------
    _Nested
        Its entries.
    """
    if value.ndim == 0:
        return float(value)
    return tuple(_nested(item) for item in value)


def _source(form: str, options: str, weights: str, sizes: dict[str, int]) -> str:
    """A program that observes one normal array.

    Parameters
    ----------
    form : str
        The form of the observation, a key of ``_FORMS``.
    options : str
        Its options after the clause.
    weights : str
        The objects of the weights.
    sizes : dict[str, int]
        The size of each object.

    Returns
    -------
    str
        The program's source.
    """
    step, clause, _ = _FORMS[form]
    objects = "".join(f"object {name} : FinSet {n}\n" for name, n in sizes.items())
    inside = ", ".join(item for item in (clause, options) if item)
    axes = ", ".join(f"Fin {name}" for name in weights)
    return (
        f"{objects}object T : FinSet 1\nobject R : Real 1\n"
        f"export program p(w : Real[{axes}]) : T -> R\n"
        f"    observe {step.format(law='Normal(loc=0.25, scale=1.5)')} [{inside}]\n"
        "    let r = sum(v)\n    return r\n"
    )


def _scores(program: Program, data: dict[str, torch.Tensor]) -> tuple[float, float]:
    """The log joint density of both executors.

    Parameters
    ----------
    program : Program
        The program, named ``p``.
    data : dict[str, torch.Tensor]
        Its inputs and observations.

    Returns
    -------
    tuple[float, float]
        The compiled program's and the reference machine's.
    """
    compiled = program.morphism.log_joint(torch.zeros(1, 1, dtype=_DTYPE), data)
    machine = program.run(
        "p", data={name: _nested(value) for name, value in data.items()}, seed=0
    )
    return float(compiled.sum()), float(machine.log_joint)


def _point(axes: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Weights, some of them zero, and an observation over some objects.

    Parameters
    ----------
    axes : str
        The objects, one letter each.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The weights and the observation.
    """
    generator = torch.Generator().manual_seed(5)
    shape = [_SIZES[axis] for axis in axes]
    value = torch.randn(shape, dtype=_DTYPE, generator=generator)
    weights = torch.rand(shape, dtype=_DTYPE, generator=generator)
    weights.view(-1)[1] = 0.0
    if len(axes) > 1:
        weights[0] = 0.0
        weights[-1].view(-1)[0] = 0.0
    return weights, value


@pytest.mark.parametrize("form", _FORMS)
def test_each_entry_is_scored_at_its_weight(form: str) -> None:
    """A weight for each entry multiplies that entry's log density."""
    axes = _FORMS[form][2]
    weights, value = _point(axes)
    expected = float((weights * _LAW.log_prob(value)).sum())
    program = loads(_source(form, "weights=w", axes, _SIZES))
    assert _scores(program, {"w": weights, "v": value}) == pytest.approx(
        (expected, expected), abs=1e-9
    )
    # A weight read at another entry gives another score.
    turned = weights.flatten().roll(1).reshape(weights.shape)
    assert abs(float((turned * _LAW.log_prob(value)).sum()) - expected) > (1e-3)


def test_an_entry_scored_beside_one_of_weight_zero_reads_its_own_parameters() -> None:
    """Leaving an entry out does not move the parameters of the others."""
    weights, value = _point("CAB")
    location = torch.arange(24, dtype=_DTYPE).reshape(3, 2, 4) / 8
    source = (
        _source("annotated", "weights=w", "CAB", _SIZES)
        .replace("p(w :", "p(m : Real[Fin C, Fin A, Fin B], w :")
        .replace("loc=0.25", "loc=m")
    )
    law = Normal(location, torch.tensor(1.5, dtype=_DTYPE))
    expected = float((weights * law.log_prob(value)).sum())
    data = {"m": location, "w": weights, "v": value}
    assert _scores(loads(source), data) == pytest.approx((expected, expected), abs=1e-9)


def test_a_weight_for_each_row_is_the_power_of_the_whole_row() -> None:
    """Weights with only the rows' axis weigh the sum over a row's entries."""
    generator = torch.Generator().manual_seed(8)
    value = torch.randn((3, 4), dtype=_DTYPE, generator=generator)
    weights = torch.tensor([0.5, 0.0, 2.0], dtype=_DTYPE)
    source = _source("rows", "over=C, weights=w", "B", {"A": 2, "B": 3, "C": 4})
    expected = float((weights * _LAW.log_prob(value).sum(-1)).sum())
    assert _scores(loads(source), {"w": weights, "v": value}) == pytest.approx(
        (expected, expected), abs=1e-9
    )


def test_an_entry_of_weight_zero_adds_nothing_whatever_its_density() -> None:
    """An entry no value explains has no factor at weight zero."""
    source = _source("repeated", "weights=w", "CAB", _SIZES).replace(
        "Normal(loc=0.25, scale=1.5)", "Uniform(low=0.0, high=2.0)"
    )
    weights = torch.full((3, 2, 4), 0.5, dtype=_DTYPE)
    value = torch.full((3, 2, 4), 1.0, dtype=_DTYPE)
    weights[1, 0, 2], value[1, 0, 2] = 0.0, 5.0
    expected = -0.5 * 23 * float(torch.log(torch.tensor(2.0, dtype=_DTYPE)))
    assert _scores(loads(source), {"w": weights, "v": value}) == pytest.approx(
        (expected, expected), abs=1e-9
    )


def test_weights_over_other_objects_of_the_same_sizes_are_refused() -> None:
    """The objects of the weights are those of the entries, in their order."""
    sizes = {"A": 3, "B": 3, "C": 3}
    for axes in ("ACB", "CBA"):
        with pytest.raises(QiecDiagnosticError, match="observation weights 'w'"):
            loads(_source("repeated", "weights=w", axes, sizes))


@pytest.mark.parametrize("form", _FORMS)
def test_each_entry_is_truncated(form: str) -> None:
    """A truncation bound normalizes the density of every entry."""
    axes = _FORMS[form][2]
    value = _point(axes)[1].abs()
    above = torch.log1p(-_LAW.cdf(torch.tensor(0.0, dtype=_DTYPE)))
    expected = float((_LAW.log_prob(value) - above).sum())
    source = _source(form, "trunc_lower=0.0", "B", _SIZES)
    weights = torch.ones(4, dtype=_DTYPE)
    assert _scores(loads(source), {"w": weights, "v": value}) == pytest.approx(
        (expected, expected), abs=1e-9
    )
