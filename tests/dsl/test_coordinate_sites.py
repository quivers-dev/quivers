"""A site annotated with a space of coordinates has one entry for each.

Each expected score is the sum of the densities torch gives the entries.
"""

from __future__ import annotations

import pytest
import torch
from torch.distributions import Normal

from quivers.dsl import loads
from quivers.program import Program

_DTYPE = torch.float64
_VALUE = torch.tensor([0.5, 1.0, -0.2], dtype=_DTYPE)
_LOCATIONS = {
    "shared": torch.tensor(0.3, dtype=_DTYPE),
    "each": torch.tensor([0.3, -1.0, 2.0], dtype=_DTYPE),
}
_HEADER = "object T : FinSet 1\nobject R : Real 1\n\n"


def _program(location: str, observed: bool, static: bool) -> Program:
    """A program with one normal site over three coordinates.

    Parameters
    ----------
    location : str
        Whether the location is shared or one for each coordinate.
    observed : bool
        Whether the site is observed.
    static : bool
        Whether the size is a static parameter of a program the exported one
        draws, or written in the exported program.

    Returns
    -------
    Program
        The program, named ``p``.
    """

    def signature(size: str) -> str:
        """The parameters of a program over some number of coordinates.

        Parameters
        ----------
        size : str
            The number.

        Returns
        -------
        str
            The parameters, the value among them when it is observed.
        """
        loc = "Real" if location == "shared" else f"Real[Fin {size}]"
        return f"m : {loc}" + (f", x : Real[Fin {size}]" if observed else "")

    def site(size: str) -> str:
        """The site over some number of coordinates.

        Parameters
        ----------
        size : str
            The number.

        Returns
        -------
        str
            The step.
        """
        step = f"x : Real {size} <- "
        law = "Normal(loc=m, scale=1.5)"
        return (
            f"    observe {step}{law}\n"
            if observed
            else f"    let {step}sample {law}\n"
        )

    if not static:
        return loads(
            f"{_HEADER}export program p({signature('3')}) : T -> R\n{site('3')}"
            "    let r = sum(x)\n    return r\n"
        )
    draw = "program inner[3](m, x)" if observed else "program inner[3](m)"
    return loads(
        f"{_HEADER}program inner[n : Nat]({signature('n')}) : T -> R\n{site('n')}"
        f"    let r = sum(x)\n    return r\n\n"
        f"export program p({signature('3')}) : T -> R\n"
        f"    let r <- {draw}\n    return r\n"
    )


@pytest.mark.parametrize("static", [False, True], ids=["literal", "static"])
@pytest.mark.parametrize("observed", [False, True], ids=["drawn", "observed"])
@pytest.mark.parametrize("location", _LOCATIONS)
def test_each_coordinate_is_one_entry(
    location: str, observed: bool, static: bool
) -> None:
    """Both executors sum one log density for each coordinate."""
    program = _program(location, observed, static)
    at = _LOCATIONS[location]
    expected = float(Normal(at, torch.tensor(1.5, dtype=_DTYPE)).log_prob(_VALUE).sum())
    (name,) = {"x"} if observed or not static else {"r$x"}
    compiled = program.morphism.log_joint(
        torch.zeros(1, 1, dtype=_DTYPE), {"m": at, name: _VALUE}
    )
    point = {name: tuple(_VALUE.tolist())}
    data = {"m": tuple(at.tolist()) if at.ndim else float(at)}
    machine = program.run(
        "p",
        data=data | point if observed else data,
        sites={} if observed else point,
        seed=0,
    )
    assert float(compiled.sum()) == pytest.approx(expected, abs=1e-9)
    assert float(machine.log_joint) == pytest.approx(expected, abs=1e-9)


_WEIGHTS = torch.tensor([0.5, 0.0, 2.0], dtype=_DTYPE)
_OPTIONS = {
    "whole": ("weights=0.5", 0.5, False),
    "each": ("weights=w", _WEIGHTS, False),
    "truncated": ("trunc_lower=-0.5", 1.0, True),
    "each-truncated": ("trunc_lower=-0.5, weights=w", _WEIGHTS, True),
}
"""Each observation's options, its weights, and whether it is truncated."""


@pytest.mark.parametrize("options", _OPTIONS)
@pytest.mark.parametrize("location", _LOCATIONS)
def test_an_observations_options_apply_to_each_coordinate(
    location: str, options: str
) -> None:
    """A weight or a truncation bound is read at every coordinate."""
    written, weights, truncated = _OPTIONS[options]
    at = _LOCATIONS[location]
    signature = f"m : {'Real' if at.ndim == 0 else 'Real[Fin 3]'}, w : Real[Fin 3]"
    program = loads(
        f"{_HEADER}export program p({signature}) : T -> R\n"
        f"    observe x : Real 3 <- Normal(loc=m, scale=1.5) [{written}]\n"
        "    let r = sum(x)\n    return r\n"
    )
    law = Normal(at, torch.tensor(1.5, dtype=_DTYPE))
    density = law.log_prob(_VALUE)
    if truncated:
        density = density - torch.log1p(-law.cdf(torch.tensor(-0.5, dtype=_DTYPE)))
    expected = float((weights * density).sum())
    data = {"m": at, "w": _WEIGHTS, "x": _VALUE}
    compiled = program.morphism.log_joint(torch.zeros(1, 1, dtype=_DTYPE), data)
    machine = program.run(
        "p",
        data={
            name: tuple(value.tolist()) if value.ndim else float(value)
            for name, value in data.items()
        },
        seed=0,
    )
    assert float(compiled.sum()) == pytest.approx(expected, abs=1e-9)
    assert float(machine.log_joint) == pytest.approx(expected, abs=1e-9)
