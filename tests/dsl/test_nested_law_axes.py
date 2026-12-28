"""The parameters of a law nested in another are read by their objects.

A nested law is read at each element of the step's plate. A parameter that
ranges over the plate's object varies along the plate, and one over an object
of the law varies along the law's own axis, whatever their sizes. Each
expected score is a sum of densities torch computes here.
"""

from __future__ import annotations

import pytest
import torch
from torch.distributions import Normal

from quivers.dsl import loads, parse
from quivers.dsl.qiec_lowering import QiecDiagnosticError, lower_qvr_to_qiec
from quivers.qiec import DistributionValue
from quivers.qiec.elimination import nodes

_DTYPE = torch.float64
_AXES = "NBC"
_SIZES = {"tied": {"N": 2, "B": 2, "C": 2}, "apart": {"N": 2, "B": 3, "C": 4}}
_BASE = "Independent(base=Normal(loc=x, scale={scale}), reinterpreted_batch_ndims=2)"
type _Nested = float | tuple["_Nested", ...]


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
        return value.item()
    return tuple(_nested(item) for item in value)


def _source(law: str, own: str, sizes: dict[str, int]) -> str:
    """A program that observes one array per element of ``N`` from a law.

    Parameters
    ----------
    law : str
        The law.
    own : str
        The objects of its scale.
    sizes : dict[str, int]
        The size of each object.

    Returns
    -------
    str
        The program's source.
    """
    objects = "".join(f"object {name} : FinSet {n}\n" for name, n in sizes.items())
    axes = ", ".join(f"Fin {name}" for name in own)
    return (
        f"{objects}object T : FinSet 1\nobject R : Real 1\n"
        "export program p(x : Real[Fin N, Fin B, Fin C], "
        f"s : Real[{axes}]) : T -> R\n"
        f"    observe y : N <- {law}\n    let r = sum(y)\n    return r\n"
    )


@pytest.mark.parametrize("written", ["s", "s * 1.0"], ids=["name", "computed"])
@pytest.mark.parametrize("law", ["{}", "Normalize(base={})"], ids=["law", "normalized"])
@pytest.mark.parametrize("sizes", _SIZES)
@pytest.mark.parametrize("own", ["N", "B", "C", "NB", "NC", "NBC"])
def test_a_nested_parameter_is_read_over_its_objects(
    own: str, sizes: str, law: str, written: str
) -> None:
    """Both executors read the scale along the plate and the law's axes."""
    size = _SIZES[sizes]
    generator = torch.Generator().manual_seed(3)
    shape = [size[axis] for axis in _AXES]
    x = torch.randn(shape, dtype=_DTYPE, generator=generator)
    y = torch.randn(shape, dtype=_DTYPE, generator=generator)
    s = torch.randn(
        [size[axis] for axis in own], dtype=_DTYPE, generator=generator
    ).exp()
    placed = s.reshape([size[axis] if axis in own else 1 for axis in _AXES])
    expected = float(Normal(x, placed).log_prob(y).sum())
    program = loads(_source(law.format(_BASE.format(scale=written)), own, size))
    data = {"x": x, "s": s, "y": y}
    compiled = program.morphism.log_joint(torch.zeros(1, 1, dtype=_DTYPE), data)
    machine = program.run(
        "p", data={name: _nested(value) for name, value in data.items()}, seed=0
    )
    assert float(compiled.sum()) == pytest.approx(expected, abs=1e-9)
    assert float(machine.log_joint) == pytest.approx(expected, abs=1e-9)


def test_an_axis_of_the_plate_and_of_the_law_is_refused() -> None:
    """One axis over an object that is the plate's and the law's is no reading."""
    source = _source(_BASE.format(scale="s"), "NC", _SIZES["apart"]).replace(
        "x : Real[Fin N, Fin B, Fin C]", "x : Real[Fin N, Fin N, Fin C]"
    )
    with pytest.raises(QiecDiagnosticError, match="may be the step's or one the law"):
        loads(source)


def test_a_written_normalization_is_the_steps_own() -> None:
    """The step normalizes the measure once, whether or not it is written."""
    law = _BASE.format(scale="s * 1.0")
    counts = []
    for form in ("{}", "Normalize(base={})"):
        module = lower_qvr_to_qiec(
            parse(_source(form.format(law), "NC", _SIZES["apart"]))
        )
        counts.append(
            sum(
                isinstance(node, DistributionValue) and node.name == "Normalize"
                for node in nodes(module)
            )
        )
    assert counts[0] == counts[1] > 0
