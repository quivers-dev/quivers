"""Every form of an axis clause gives the density of independent entries.

An annotation, an ``over`` clause and an ``iid_over`` clause name the axes of
a site between them, and an axis that two of them name is one axis. The table
crosses their forms over one to three axes with laws of every kind of value,
drawn and observed. The expected density is computed from the law itself; the
reference machine is a second reading of the same source.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch.distributions import (
    Dirichlet,
    Distribution,
    Laplace,
    MultivariateNormal,
    Normal,
    Poisson,
)

from quivers.dsl import loads
from quivers.qiec.families import FAMILIES
from quivers.qiec.types import INT, REAL

_DTYPE = torch.float64
_EXTENTS = {"A": 3, "B": 2, "C": 4}
_OBJECTS = "".join(f"object {name} : FinSet {n}\n" for name, n in _EXTENTS.items())
_TRIL = ((1.0, 0.0), (0.2, 1.0))

type Nested = float | int | tuple[Nested, ...]

_SCALAR: dict[str, tuple[str, Callable[[torch.Tensor], Distribution]]] = {
    "normal": ("Normal(loc=u, scale=0.5)", lambda u: Normal(u, 0.5)),
    "constant": (
        "Normal(loc=0.0, scale=0.5)",
        lambda u: Normal(torch.zeros_like(u), 0.5),
    ),
    "laplace": ("Laplace(loc=u, scale=0.5)", lambda u: Laplace(u, 0.5)),
    "poisson": ("Poisson(rate=u)", Poisson),
}
_VECTOR: dict[str, tuple[str, Callable[[torch.Tensor], Distribution]]] = {
    "multivariate": (
        "MultivariateNormal(loc=u, scale_tril=[[1.0, 0.0], [0.2, 1.0]])",
        lambda u: MultivariateNormal(u, scale_tril=torch.tensor(_TRIL, dtype=_DTYPE)),
    ),
    "dirichlet": ("Dirichlet(concentration=u)", Dirichlet),
}
_CLAUSES = (
    ("B", "over=B", "B"),
    ("B", "over=[B, C]", "BC"),
    ("C", "over=[C, B]", "CB"),
    ("C", "over=B, iid_over=C", "CB"),
    ("A", "over=C, iid_over=B", "ABC"),
    ("A", "over=B, iid_over=[C, A]", "CAB"),
    ("C", "over=B, iid_over=[C, A]", "CAB"),
    ("C", "over=[B, C]", "BC"),
    ("B", "over=[C, B]", "CB"),
    ("A", "over=B, iid_over=A", "AB"),
    ("B", "over=B, iid_over=A", "AB"),
    ("A", "over=B", "AB"),
    ("A", "over=[B, C]", "ABC"),
)
_FORMS = [
    (family, *form)
    for form in _CLAUSES
    for family in (*_SCALAR, *(_VECTOR if form[2].endswith("B") else ()))
]


def _nested(value: torch.Tensor) -> Nested:
    """A tensor as the nested tuples the reference machine reads.

    Parameters
    ----------
    value : torch.Tensor
        The tensor.

    Returns
    -------
    Nested
        Its entries.
    """
    if value.dim() == 0:
        return value.item()
    return tuple(_nested(entry) for entry in value)


@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize(("family", "annotation", "clause", "axes"), _FORMS)
def test_a_form_scores_independent_entries(
    family: str, annotation: str, clause: str, axes: str, observed: bool
) -> None:
    """The compiled program and the machine give the law's own density.

    Parameters
    ----------
    family : str
        A key of the laws.
    annotation : str
        The site's annotation.
    clause : str
        Its axis clause.
    axes : str
        The axes the two name, outermost first.
    observed : bool
        Whether the site is observed.
    """
    text, build = (_SCALAR | _VECTOR)[family]
    torch.manual_seed(41)
    u = torch.randn(_EXTENTS[axes[-1]], dtype=_DTYPE).exp()
    law = build(u.expand([_EXTENTS[axis] for axis in axes]))
    value = law.sample().to(_DTYPE)
    expected = law.log_prob(value).sum().item()
    bind = (
        f"observe v : {annotation} <-"
        if observed
        else f"let v : {annotation} <- sample"
    )
    codomain = {REAL: "Real 1", INT: "Int"}[FAMILIES[text.partition("(")[0]].element]
    program = loads(
        f"{_OBJECTS}export program many(u : Real[Fin {axes[-1]}]) : A -> {codomain}\n"
        f"    {bind} {text} [{clause}]\n    return v\n"
    )
    for runs in (1, 2):
        held = value if observed else value.expand(runs, *value.shape)
        score = program.morphism.log_joint(
            torch.zeros(runs, 1, dtype=_DTYPE), {"u": u, "v": held}
        )
        assert score.tolist() == pytest.approx([expected] * runs, abs=1e-6)
    given = _nested(value.long() if family == "poisson" else value)
    machine = program.run(
        "many",
        data={"u": _nested(u), "v": given} if observed else {"u": _nested(u)},
        sites={} if observed else {"v": given},
        seed=0,
    ).log_joint
    assert float(machine) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize("family", ["normal", "constant"])
@pytest.mark.parametrize(
    ("annotation", "clause", "axes"),
    [
        ("A", "over=C", "AC"),
        ("A", "over=C, iid_over=A", "AC"),
        ("A", "over=C, iid_over=B", "ABC"),
        ("B", "over=C, iid_over=[B, A]", "BAC"),
    ],
)
def test_a_real_space_in_a_clause_is_the_values_coordinates(
    annotation: str, clause: str, axes: str, family: str, observed: bool
) -> None:
    """A clause that names a real space scores each coordinate once.

    Parameters
    ----------
    annotation : str
        The site's annotation.
    clause : str
        Its axis clause, whose ``C`` is a real space.
    axes : str
        The axes the two name, outermost first.
    family : str
        A key of the laws.
    observed : bool
        Whether the site is observed.
    """
    text, build = _SCALAR[family]
    torch.manual_seed(43)
    u = torch.randn(_EXTENTS["C"], dtype=_DTYPE)
    law = build(u.expand([_EXTENTS[axis] for axis in axes]))
    value = law.sample()
    expected = law.log_prob(value).sum().item()
    bind = (
        f"observe v : {annotation} <-"
        if observed
        else f"let v : {annotation} <- sample"
    )
    program = loads(
        _OBJECTS.replace("object C : FinSet 4", "object C : Real 4")
        + "export program many(u : Real[Fin 4]) : A -> Real 1\n"
        f"    {bind} {text} [{clause}]\n    return v\n"
    ).morphism
    score = program.log_joint(torch.zeros(1, 1, dtype=_DTYPE), {"u": u, "v": value})
    assert score.tolist() == pytest.approx([expected], abs=1e-6)


@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize("annotated", [False, True])
@pytest.mark.parametrize("drawn", [False, True])
def test_a_parameter_over_the_last_axis_is_read_along_it_at_any_size(
    drawn: bool, annotated: bool, observed: bool
) -> None:
    """The rows having as many entries does not move the parameter to them.

    Parameters
    ----------
    drawn : bool
        Whether the parameter is a draw over the axis or an input.
    annotated : bool
        Whether the site's rows are its annotation or in its clause.
    observed : bool
        Whether the site is observed.
    """
    torch.manual_seed(47)
    u, v = torch.randn(4, dtype=_DTYPE), torch.randn(4, 3, 4, dtype=_DTYPE)
    site, clause = ("v : D", "[A, C]") if annotated else ("v", "[D, A, C]")
    program = loads(
        f"{_OBJECTS}object D : FinSet 4\n"
        + ("" if drawn else "export ")
        + f"program many{'' if drawn else '(u : Real[Fin C])'} : A -> Real 1\n"
        + ("    let u : C <- sample Normal(loc=0.0, scale=1.0)\n" if drawn else "")
        + f"    {'observe' if observed else 'let'} {site} <- "
        f"{'' if observed else 'sample '}Normal(loc=u, scale=0.5) [over={clause}]\n"
        "    return v\n" + ("export many\n" if drawn else "")
    ).morphism
    expected = Normal(u, 0.5).log_prob(v).sum()
    if drawn:
        expected = expected + Normal(0.0, 1.0).log_prob(u).sum()
    score = program.log_joint(torch.zeros(1, 1, dtype=_DTYPE), {"u": u, "v": v})
    assert score.tolist() == pytest.approx([expected.item()], abs=1e-6)


@pytest.mark.parametrize(
    ("declared", "aligned"),
    [("Fin C", (1, 1, 4)), ("Fin D", (4, 1, 1))],
)
def test_an_observation_with_no_annotation_reads_a_computed_table_by_its_object(
    declared: str, aligned: tuple[int, ...]
) -> None:
    """A table computed from a declared input varies along the input's axis.

    Parameters
    ----------
    declared : str
        The axis of the input, one of two with four entries.
    aligned : tuple[int, ...]
        The table's extents at the observation's axes.
    """
    torch.manual_seed(53)
    u, v = torch.randn(4, dtype=_DTYPE), torch.randn(4, 3, 4, dtype=_DTYPE)
    program = loads(
        f"{_OBJECTS}object D : FinSet 4\n"
        f"export program many(u : Real[{declared}]) : A -> Real 1\n"
        "    let m = u * 1.0\n"
        "    observe v <- Normal(loc=m, scale=0.5) [over=[D, A, C]]\n"
        "    return v\n"
    )
    expected = Normal(u.reshape(aligned), 0.5).log_prob(v).sum().item()
    score = program.morphism.log_joint(
        torch.zeros(1, 1, dtype=_DTYPE), {"u": u, "v": v}
    )
    machine = program.run(
        "many", data={"u": _nested(u), "v": _nested(v)}, seed=0
    ).log_joint
    assert score.tolist() == pytest.approx([expected], abs=1e-6)
    assert float(machine) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(
    ("family", "clause", "shape"),
    [
        ("normal", "over=C, iid_over=[A, B]", (3, 2, 4)),
        ("multivariate", "over=C, iid_over=A", (3, 4)),
        ("multivariate", "over=C, iid_over=[A, B]", (3, 2, 4)),
    ],
)
def test_a_repeated_observation_in_a_real_space_is_scored_whole_in_each_run(
    family: str, clause: str, shape: tuple[int, ...]
) -> None:
    """Several runs each score every copy of an observation with no annotation.

    Parameters
    ----------
    family : str
        A key of the laws.
    clause : str
        The axis clause, whose ``C`` is a real space.
    shape : tuple[int, ...]
        The observation's extents.
    """
    torch.manual_seed(59)
    u, v = torch.randn(4, dtype=_DTYPE), torch.randn(shape, dtype=_DTYPE)
    if family == "normal":
        text, expected = "Normal(loc=u, scale=0.5)", Normal(u, 0.5).log_prob(v).sum()
    else:
        text = "MultivariateNormal(loc=u, scale_tril=t)"
        law = MultivariateNormal(u, scale_tril=torch.eye(4, dtype=_DTYPE))
        expected = law.log_prob(v).sum()
    program = loads(
        _OBJECTS.replace("object C : FinSet 4", "object C : Real 4")
        + "export program many(u : Real[Fin 4], t : Real[Fin 4, Fin 4]) : A -> Real 1\n"
        f"    observe v <- {text} [{clause}]\n    return v\n"
    ).morphism
    score = program.log_joint(
        torch.zeros(2, 1, dtype=_DTYPE),
        {"u": u, "t": torch.eye(4, dtype=_DTYPE), "v": v},
    )
    assert score.tolist() == pytest.approx([expected.item()] * 2, abs=1e-6)
