"""Data no program declares has the size the law it is given to fixes.

A name read as a parameter takes the extents the law's other parameters fix,
where the law is drawn from and where it is inside another law. Each expected
score is computed here from torch's densities.
"""

from __future__ import annotations

import itertools

import pytest
import torch
from torch.distributions import (
    Categorical,
    Distribution,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
)

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_DTYPE = torch.float64
type _Nested = float | int | tuple["_Nested", ...]


def _tensor(*entries: float | list[float]) -> torch.Tensor:
    """A double-precision tensor of some entries.

    Parameters
    ----------
    *entries : float or list[float]
        The entries.

    Returns
    -------
    torch.Tensor
        The tensor.
    """
    return torch.tensor(entries, dtype=_DTYPE)


def _normals(**given: torch.Tensor) -> Distribution:
    """A mixture of normals at ``MixtureNormal``'s parameters.

    Parameters
    ----------
    **given : torch.Tensor
        Its weights, locations and scales.

    Returns
    -------
    Distribution
        The mixture.
    """
    return MixtureSameFamily(
        Categorical(probs=given["weights"]), Normal(given["loc"], given["scale"])
    )


_REALS = _tensor(0.1, 0.2, 0.3)
_PAIRS = _tensor([0.1, 0.2], [0.4, -0.5], [1.0, 0.3])
_LAWS = {
    "MixtureNormal": (
        {
            "weights": _tensor(0.25, 0.75),
            "loc": _tensor(0.0, 1.0),
            "scale": _tensor(1.0, 0.5),
        },
        _normals,
        _REALS,
    ),
    "Categorical-probs": (
        {"probs": _tensor(0.25, 0.75)},
        Categorical,
        torch.tensor([0, 1, 1]),
    ),
    "Categorical-logits": (
        {"logits": _tensor(0.3, -0.2)},
        Categorical,
        torch.tensor([0, 1, 1]),
    ),
    "MultivariateNormal": (
        {
            "loc": _tensor(0.5, -1.0),
            "scale_tril": _tensor([1.0, 0.0], [0.5, 2.0]),
        },
        MultivariateNormal,
        _PAIRS,
    ),
}
"""Each law's parameters, the torch law, and one value for each row."""


def _written(value: torch.Tensor) -> str:
    """A tensor as a literal of the language.

    Parameters
    ----------
    value : torch.Tensor
        The tensor.

    Returns
    -------
    str
        The literal.
    """
    if value.ndim == 0:
        return repr(value.item())
    return f"[{', '.join(_written(item) for item in value)}]"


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


_NESTED = ("normalized", "component")
_CASES = [
    (name, opened, inside)
    for name, (parameters, _, _) in _LAWS.items()
    for count in range(1, max(len(parameters), 2))
    for opened in itertools.combinations(parameters, count)
    # A location drawn at a matrix is read as one number for every coordinate.
    for inside in (
        _NESTED
        if opened == ("loc",) and count == 1 and len(parameters) == 2
        else ("drawn", *_NESTED)
    )
]


@pytest.mark.parametrize(
    ("name", "opened", "inside"),
    _CASES,
    ids=["-".join((n, *o, i)) for n, o, i in _CASES],
)
def test_an_undeclared_parameter_has_the_extents_its_law_fixes(
    name: str, opened: tuple[str, ...], inside: str
) -> None:
    """Any of a law's parameters is data, in a draw and in a nested law."""
    parameters, law, value = _LAWS[name]
    data = {f"given_{item}": parameters[item] for item in opened}

    def applied(open_: tuple[str, ...]) -> str:
        """The law with some parameters named and the others written."""
        return "{}({})".format(
            name.partition("-")[0],
            ", ".join(
                f"{item}={f'given_{item}' if item in open_ else _written(entry)}"
                for item, entry in parameters.items()
            ),
        )

    source = {
        "drawn": applied(opened),
        "normalized": f"Normalize(base={applied(opened)})",
        "component": f"Mixture(weights=[0.5, 0.5], components=[{applied(opened)}, "
        f"{applied(())}])",
    }[inside]
    program = loads(
        "object Row : FinSet 3\nobject Out : Real 1\n\nexport program p : Row -> Out\n"
        "    let m <- sample Normal(loc=0.0, scale=1.0)\n"
        f"    observe y : Row <- {source}\n    return m\n"
    )
    normal = Normal(_tensor(0.0)[0], _tensor(1.0)[0])
    expected = float(
        normal.log_prob(_tensor(0.0)[0]) + law(**parameters).log_prob(value).sum()
    )
    machine = program.run(
        "p",
        data={key: _nested(item) for key, item in (data | {"y": value}).items()},
        sites={"m": 0.0},
        seed=0,
    )
    assert float(machine.log_joint) == pytest.approx(expected, abs=1e-9)
    compiled = program.morphism.log_joint(
        torch.zeros(1, 1, dtype=_DTYPE), {**data, "m": _tensor(0.0), "y": value}
    )
    assert float(compiled.sum()) == pytest.approx(expected, abs=1e-9)


def test_parameters_that_are_all_data_have_the_size_of_the_data() -> None:
    """The reference machine reads a size that nothing in the program writes."""
    parameters, law, value = _LAWS["MixtureNormal"]
    program = loads(
        "object Row : FinSet 3\nobject Out : Real 1\n\nexport program p : Row -> Out\n"
        "    let m <- sample Normal(loc=0.0, scale=1.0)\n"
        "    observe y : Row <- MixtureNormal(weights=w, loc=l, scale=s)\n    return m\n"
    )
    data = {
        "w": parameters["weights"],
        "l": parameters["loc"],
        "s": parameters["scale"],
    }
    machine = program.run(
        "p",
        data={key: _nested(item) for key, item in (data | {"y": value}).items()},
        sites={"m": 0.0},
        seed=0,
    )
    normal = Normal(_tensor(0.0)[0], _tensor(1.0)[0])
    expected = (
        normal.log_prob(_tensor(0.0)[0]) + law(**parameters).log_prob(value).sum()
    )
    assert float(machine.log_joint) == pytest.approx(float(expected), abs=1e-9)


def test_components_of_two_sizes_are_refused() -> None:
    """An open extent takes one size, that of the components' one type."""
    with pytest.raises(QiecDiagnosticError, match="sample differing types"):
        loads(
            "object Row : FinSet 3\nobject Out : Real 1\n\n"
            "export program p : Row -> Out\n"
            "    let m <- sample Normal(loc=0.0, scale=1.0)\n"
            "    observe y : Row <- Mixture(weights=[0.2, 0.3, 0.5], components=["
            "Categorical(probs=w), Categorical(probs=[0.5, 0.5]), "
            "Categorical(probs=[0.2, 0.3, 0.5])])\n    return m\n"
        )
