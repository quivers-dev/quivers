"""A draw over independent axes reads each parameter at the entry's position.

Every form is scored by the compiled program, by the reference machine and by
the family's closed form at the parameters broadcast to the draw's axes.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch.distributions import (
    Beta,
    Cauchy,
    Dirichlet,
    Distribution,
    Gamma,
    Laplace,
    MultivariateNormal,
    Normal,
    Poisson,
    StudentT,
)

from quivers.continuous.plate import PlateDraw, VectorisedObserve
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.compiler.programs import _entry_layout
from quivers.qiec.families import FAMILIES
from quivers.qiec.types import INT, REAL

_DTYPE = torch.float64
_EXTENTS = {"A": 3, "B": 2, "C": 2, "K": 4}
_OBJECTS = "".join(f"object {name} : FinSet {n}\n" for name, n in _EXTENTS.items())

_MULTIVARIATE = (
    "MultivariateNormal(loc=[0.0, 0.0], scale_tril=[[1.0, 0.0], [0.2, 1.0]])"
)

type Nested = float | tuple[Nested, ...]
type Law = Callable[[torch.Tensor], Distribution]

_FAMILIES: dict[str, tuple[str, Law, str]] = {
    "normal": ("Normal(loc=u, scale=0.5)", lambda u: Normal(u, 0.5), ""),
    "laplace": ("Laplace(loc=u, scale=0.5)", lambda u: Laplace(u, 0.5), ""),
    "cauchy": ("Cauchy(loc=u, scale=0.5)", lambda u: Cauchy(u, 0.5), ""),
    "student": (
        "StudentT(df=4.0, loc=u, scale=0.5)",
        lambda u: StudentT(4.0, u, 0.5),
        "",
    ),
    "gamma": ("Gamma(concentration=u, rate=0.5)", lambda u: Gamma(u, 0.5), ""),
    "beta": (
        "Beta(concentration1=u, concentration0=0.5)",
        lambda u: Beta(u, torch.tensor(0.5, dtype=_DTYPE)),
        "",
    ),
    "poisson": ("Poisson(rate=u)", lambda u: Poisson(u), ""),
    "dirichlet": ("Dirichlet(concentration=u)", lambda u: Dirichlet(u), "K"),
}


def _codomain(text: str) -> str:
    """The space of a table of a law's values.

    Parameters
    ----------
    text : str
        The law as the source writes it.

    Returns
    -------
    str
        The codomain of a program that returns the law's draw.
    """
    element = FAMILIES[text.partition("(")[0]].element
    return {REAL: "Real 1", INT: "Int"}[element]


def _shape(axes: str) -> list[int]:
    """The extents of a string of axis names.

    Parameters
    ----------
    axes : str
        One letter per axis.

    Returns
    -------
    list[int]
        The extents.
    """
    return [_EXTENTS[axis] for axis in axes]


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


def _source(family: str, observed: bool, plate: str, over: str, axes: str) -> str:
    """The program drawing one site over the axes.

    Parameters
    ----------
    family : str
        A key of the families.
    observed : bool
        Whether the site is observed.
    plate : str
        The plate's axis, or the empty string.
    over : str
        The independent axes the clause names.
    axes : str
        The axes of the parameter ``u``, without the family's event axis.

    Returns
    -------
    str
        The module.
    """
    text, _, event = _FAMILIES[family]
    own = ", ".join(f"Fin {axis}" for axis in axes + event)
    parameter = f"u : Real[{own}]" if own else "u : Real"
    clause = ", ".join(over + event)
    clause = clause if len(over + event) == 1 else f"[{clause}]"
    site = f"v : {plate}" if plate else "v"
    bind = f"observe {site} <-" if observed else f"let {site} <- sample"
    return (
        f"{_OBJECTS}export program many({parameter}) : A -> {_codomain(text)}\n"
        f"    {bind} {text} [over={clause}]\n"
        f"    return v\n"
    )


def _forms() -> list[tuple[str, bool, str, str, str]]:
    """Every family, statement, plate and clause, at each parameter's axes.

    Returns
    -------
    list[tuple[str, bool, str, str, str]]
        The arguments of `_source`. A parameter has the last of the draw's
        axes, from none of them to all.
    """
    return [
        (family, observed, plate, over, (plate + over)[first:])
        for family in _FAMILIES
        for observed in (False, True)
        for plate in ("A", "")
        for over in ("B", "BC")
        for first in range(len(plate + over) + 1)
    ]


@pytest.mark.parametrize(("family", "observed", "plate", "over", "axes"), _forms())
def test_both_runtimes_score_the_closed_form(
    family: str, observed: bool, plate: str, over: str, axes: str
) -> None:
    """Both runtimes score each entry at its own parameters.

    Parameters
    ----------
    family, observed, plate, over, axes : str or bool
        The form, as `_source` reads it.
    """
    torch.manual_seed(7)
    _, build, event = _FAMILIES[family]
    drawn = torch.randn(_shape(axes + event), dtype=_DTYPE)
    u = drawn if family in ("normal", "laplace", "cauchy", "student") else drawn.exp()
    law = build(u).expand(torch.Size(_shape(plate + over)))
    value = law.sample().to(_DTYPE)
    expected = law.log_prob(value).sum().item()
    program = loads(_source(family, observed, plate, over, axes))
    compiled = program.morphism
    assert type(compiled) is MonadicProgram
    score = compiled.log_joint(
        torch.zeros(1, 1, dtype=_DTYPE), {"u": u, "v": value}
    ).item()
    given = _nested(value.long() if family == "poisson" else value)
    data = {"u": _nested(u)}
    machine = program.run(
        "many",
        data={**data, "v": given} if observed else data,
        sites={} if observed else {"v": given},
        seed=0,
    ).log_joint
    assert float(machine) == pytest.approx(expected, abs=1e-9)
    assert score == pytest.approx(expected, abs=1e-6)


def test_a_draw_has_one_entry_per_position_of_its_parameters() -> None:
    """A narrow draw lands at the entry's own location, over every axis."""
    source = _source("normal", False, "A", "BC", "ABC").replace("0.5", "1e-6")
    program = loads(source).morphism
    u = torch.arange(12, dtype=_DTYPE).reshape(3, 2, 2)
    given = {"u": u}
    drawn = program.rsample(torch.zeros(1, 1, dtype=_DTYPE), observations=given)
    assert drawn.reshape(3, 2, 2) == pytest.approx(u, abs=1e-3)


def test_a_plate_refuses_an_input_that_states_no_rows_parameters() -> None:
    """An input of neither one row per element nor one shared row is an error."""
    program = loads(
        "object A : FinSet 3\n"
        "export program m(u : Real[Fin A]) : A -> Real 1\n"
        "    let v : A <- sample Normal(loc=u, scale=0.5)\n"
        "    return v\n"
    ).morphism
    plate = next(m for m in program.modules() if isinstance(m, PlateDraw))
    with pytest.raises(ValueError, match="neither one row for each element"):
        plate.log_prob(torch.zeros(2, 5), torch.zeros(3))


@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize("axes", ["B", "AB", "ABC"])
@pytest.mark.parametrize("family", ["normal", "laplace", "poisson", "dirichlet"])
def test_an_arguments_axes_alone_give_a_draw_its_entries(
    family: str, axes: str, observed: bool
) -> None:
    """A draw with no clause is one entry per position of its argument.

    Parameters
    ----------
    family : str
        A key of the families.
    axes : str
        The argument's axes, without the family's event axis.
    observed : bool
        Whether the site is observed.
    """
    torch.manual_seed(11)
    text, build, event = _FAMILIES[family]
    u = torch.randn(_shape(axes + event), dtype=_DTYPE).exp()
    law = build(u)
    value = law.sample().to(_DTYPE)
    expected = law.log_prob(value).sum().item()
    own = ", ".join(f"Fin {axis}" for axis in axes + event)
    bind = "observe v <-" if observed else "let v <- sample"
    program = loads(
        f"{_OBJECTS}export program many(u : Real[{own}]) : A -> {_codomain(text)}\n"
        f"    {bind} {text}\n    return v\n"
    )
    score = program.morphism.log_joint(
        torch.zeros(1, 1, dtype=_DTYPE), {"u": u, "v": value}
    ).item()
    given = _nested(value.long() if family == "poisson" else value)
    machine = program.run(
        "many",
        data={"u": _nested(u), "v": given} if observed else {"u": _nested(u)},
        sites={} if observed else {"v": given},
        seed=0,
    ).log_joint
    assert float(machine) == pytest.approx(expected, abs=1e-9)
    assert score == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(("argument", "clause"), [("w", "[B, C]"), ("z", "B")])
def test_each_run_reads_its_own_drawn_parameters(argument: str, clause: str) -> None:
    """Two runs scored at once each condition their entries on their own draw.

    Parameters
    ----------
    argument : str
        The latent the location reads: a vector or a scalar.
    clause : str
        The independent axes.
    """
    program = loads(
        f"{_OBJECTS}export program many : A -> Real 1\n"
        "    let z <- sample Normal(loc=0.0, scale=1.0)\n"
        "    let w : C <- sample Normal(loc=0.0, scale=1.0)\n"
        f"    let v : A <- sample Normal(loc={argument}, scale=0.5) [over={clause}]\n"
        "    return v\n"
    ).morphism
    torch.manual_seed(13)
    z = torch.randn(2, dtype=_DTYPE)
    w = torch.randn(2, 2, dtype=_DTYPE)
    entries = (3, 2, 2) if argument == "w" else (3, 2)
    v = torch.randn(2, *entries, dtype=_DTYPE)
    loc = w.reshape(2, 1, 1, 2) if argument == "w" else z.reshape(2, 1, 1)
    prior = Normal(0.0, 1.0)
    expected = (
        prior.log_prob(z)
        + prior.log_prob(w).sum(1)
        + Normal(loc, 0.5).log_prob(v).flatten(1).sum(1)
    )
    score = program.log_joint(torch.zeros(2, 1, dtype=_DTYPE), {"z": z, "w": w, "v": v})
    assert score.tolist() == pytest.approx(expected.tolist(), abs=1e-6)


@pytest.mark.parametrize(
    ("text", "clause", "shape", "event"),
    [
        ("Normal(loc=0.0, scale=1.0)", " [over=B]", (2,), 1),
        ("Normal(loc=0.0, scale=1.0)", " [over=[A, B]]", (3, 2), 2),
        ("Normal(loc=u, scale=1.0)", "", (3, 2), 2),
        (_MULTIVARIATE, " [over=B]", (2,), 1),
        (_MULTIVARIATE, " [over=B, iid_over=A]", (3, 2), 2),
    ],
)
def test_an_unplated_observation_is_scored_whole_in_each_run(
    text: str, clause: str, shape: tuple[int, ...], event: int
) -> None:
    """Several runs score one observation alike, and each predicts all of it.

    Parameters
    ----------
    text : str
        The observed law.
    clause : str
        Its axis clause.
    shape : tuple[int, ...]
        The observation's extents.
    event : int
        How many axes the observation has.
    """
    program = loads(
        f"{_OBJECTS}export program many(u : Real[Fin A, Fin B]) : A -> {_codomain(text)}\n"
        f"    observe v <- {text}{clause}\n    return v\n"
    ).morphism
    torch.manual_seed(23)
    u = torch.randn(3, 2, dtype=_DTYPE)
    v = torch.randn(shape, dtype=_DTYPE)
    if text == _MULTIVARIATE:
        tril = torch.tensor([[1.0, 0.0], [0.2, 1.0]], dtype=_DTYPE)
        law = MultivariateNormal(torch.zeros(2, dtype=_DTYPE), scale_tril=tril)
    else:
        law = Normal(u if "loc=u" in text else torch.zeros(shape, dtype=_DTYPE), 1.0)
    expected = law.log_prob(v).sum().item()
    score = program.log_joint(torch.zeros(2, 1, dtype=_DTYPE), {"u": u, "v": v})
    assert score.tolist() == pytest.approx([expected] * 2, abs=1e-6)
    if "loc=u" not in text:
        drawn = program.rsample(torch.zeros(4, 1, dtype=_DTYPE))
        assert drawn.shape == (4, *shape)


@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize("family", ["normal", "laplace", "poisson", "dirichlet"])
@pytest.mark.parametrize(
    ("annotation", "clause", "axes"),
    [
        ("K", "over=K", "K"),
        ("B", "over=[B, K]", "BK"),
        ("K", "over=[B, K]", "BK"),
        ("K", "over=[C, B, K]", "CBK"),
        ("A", "over=K, iid_over=A", "AK"),
        ("K", "over=K, iid_over=A", "AK"),
        ("C", "over=K, iid_over=[C, A]", "CAK"),
        ("A", "over=K, iid_over=B", "ABK"),
        ("A", "over=K", "AK"),
        ("", "over=K, iid_over=A", "AK"),
        ("", "over=[B, K]", "BK"),
    ],
)
def test_an_annotation_that_repeats_a_clauses_axis_adds_none(
    annotation: str, clause: str, axes: str, family: str, observed: bool
) -> None:
    """The site has the clause's axes, and one run and two score all of it.

    Parameters
    ----------
    annotation : str
        The annotation, an axis of the clause or none.
    clause : str
        The axis clause.
    axes : str
        The axes it gives the site, outermost first.
    family : str
        A key of the families.
    observed : bool
        Whether the site is observed.
    """
    torch.manual_seed(31)
    text, build, _ = _FAMILIES[family]
    u = torch.randn(4, dtype=_DTYPE).exp()
    law = build(u.expand(_shape(axes)))
    value = law.sample().to(_DTYPE)
    expected = law.log_prob(value).sum().item()
    site = f"v : {annotation}" if annotation else "v"
    bind = f"observe {site} <-" if observed else f"let {site} <- sample"
    program = loads(
        f"{_OBJECTS}export program many(u : Real[Fin K]) : A -> {_codomain(text)}\n"
        f"    {bind} {text} [{clause}]\n    return v\n"
    )
    given = _nested(value.long() if family == "poisson" else value)
    machine = program.run(
        "many",
        data={"u": _nested(u), "v": given} if observed else {"u": _nested(u)},
        sites={} if observed else {"v": given},
        seed=0,
    ).log_joint
    assert float(machine) == pytest.approx(expected, abs=1e-9)
    for runs in (1, 2):
        held = value if observed else value.expand(runs, *value.shape)
        score = program.morphism.log_joint(
            torch.zeros(runs, 1, dtype=_DTYPE), {"u": u, "v": held}
        )
        assert score.tolist() == pytest.approx([expected] * runs, abs=1e-6)


@pytest.mark.parametrize("annotation", ["", " : A", " : B"])
@pytest.mark.parametrize("text", ["Normal(loc=0.0, scale=1.0)", _MULTIVARIATE])
def test_a_repeated_observation_is_weighted_by_row(text: str, annotation: str) -> None:
    """Each copy along the repeated axis has its own weight.

    Parameters
    ----------
    text : str
        The observed law.
    annotation : str
        The annotation, an axis of the clause or none.
    """
    program = loads(
        f"{_OBJECTS}export program many(w : Real[Fin A]) : A -> Real 1\n"
        f"    observe v{annotation} <- {text} [over=B, iid_over=A, weights=w]\n"
        "    return v\n"
    ).morphism
    torch.manual_seed(37)
    v = torch.randn(3, 2, dtype=_DTYPE)
    w = torch.tensor([0.5, 3.0, 2.0], dtype=_DTYPE)
    if text == _MULTIVARIATE:
        tril = torch.tensor([[1.0, 0.0], [0.2, 1.0]], dtype=_DTYPE)
        zero = torch.zeros(2, dtype=_DTYPE)
        rows = MultivariateNormal(zero, scale_tril=tril).log_prob(v)
    else:
        rows = Normal(0.0, 1.0).log_prob(v).sum(1)
    score = program.log_joint(torch.zeros(2, 1, dtype=_DTYPE), {"w": w, "v": v})
    assert score.tolist() == pytest.approx([(w * rows).sum().item()] * 2, abs=1e-6)


def test_an_argument_with_other_axes_is_refused() -> None:
    """A table of the right size and another layout is not read as if it fit."""
    program = loads(_source("normal", False, "A", "BC", "ABC")).morphism
    v = torch.zeros(3, 2, 2, dtype=_DTYPE)
    for given in ((2, 3, 2), (2, 2, 3), (12,)):
        with pytest.raises(ValueError, match="host datum 'u' has shape"):
            program.log_joint(
                torch.zeros(1, 1, dtype=_DTYPE),
                {"u": torch.zeros(given, dtype=_DTYPE), "v": v},
            )


def test_an_argument_is_laid_out_only_from_its_checked_axes() -> None:
    """A value of as many entries in another layout is refused, and one run's read."""
    table = torch.arange(6.0, dtype=_DTYPE).reshape(3, 2)
    laid_out = _entry_layout("u", (3, 2), (3, 2), (0, 1), (2, 3, 2), 12, ())
    expected = table.expand(2, 3, 2).flatten()
    assert torch.equal(laid_out({"u": table}), expected)
    assert torch.equal(laid_out({"u": table[None]}), expected)
    crossed = _entry_layout("u", (2, 1, 3), (3, 2), (1, 0), (2, 4, 3), 24, ())
    expected = table.T[:, None].expand(2, 4, 3).flatten()
    assert torch.equal(crossed({"u": table}), expected)
    for other in (table.T, table.flatten()):
        with pytest.raises(ValueError, match=r"the checked program gives it \(3, 2\)"):
            laid_out({"u": other})


def test_a_literal_plate_reads_no_conditioning() -> None:
    """A family of constants is scored alike at any number of input rows."""
    program = loads(_source("normal", False, "A", "B", "").replace("loc=u", "loc=0.0"))
    plate = next(m for m in program.morphism.modules() if isinstance(m, PlateDraw))
    v = torch.randn(2, 3, 2, dtype=_DTYPE)
    expected = Normal(0.0, 0.5).log_prob(v).flatten(1).sum(1)
    score = plate.log_prob(torch.zeros(2, 5, dtype=_DTYPE), v)
    assert score.tolist() == pytest.approx(expected.tolist(), abs=1e-6)


def test_rows_gathered_by_an_index_vector_are_laid_out() -> None:
    """Each entry reads the row its position in the index vector names."""
    program = loads(
        f"{_OBJECTS}export program many(t : Real[Fin K, Fin C], g : Int[Fin B])"
        " : A -> Real 1\n"
        "    let v : A <- sample Normal(loc=t[g], scale=0.5) [over=[B, C]]\n"
        "    return v\n"
    )
    torch.manual_seed(29)
    table = torch.randn(4, 2, dtype=_DTYPE)
    rows = torch.tensor([3, 1])
    v = torch.randn(3, 2, 2, dtype=_DTYPE)
    expected = Normal(table[rows], 0.5).log_prob(v).sum().item()
    score = program.morphism.log_joint(
        torch.zeros(1, 1, dtype=_DTYPE), {"t": table, "g": rows, "v": v}
    )
    assert score.item() == pytest.approx(expected, abs=1e-6)


def test_a_gathered_argument_is_read_at_each_entry() -> None:
    """A table row chosen by an index is laid out over the draw's axes."""
    program = loads(
        f"{_OBJECTS}export program many(t : Real[Fin K, Fin C], g : Fin K) : A -> Real 1\n"
        "    let v : A <- sample Normal(loc=t[g], scale=0.5) [over=[B, C]]\n"
        "    return v\n"
    )
    torch.manual_seed(17)
    table = torch.randn(4, 2, dtype=_DTYPE)
    v = torch.randn(3, 2, 2, dtype=_DTYPE)
    expected = Normal(table[2], 0.5).log_prob(v).sum().item()
    score = program.morphism.log_joint(
        torch.zeros(1, 1, dtype=_DTYPE), {"t": table, "g": torch.tensor(2), "v": v}
    )
    machine = program.run(
        "many", data={"t": _nested(table), "g": 2}, sites={"v": _nested(v)}, seed=0
    )
    assert score.item() == pytest.approx(expected, abs=1e-6)
    assert float(machine.log_joint) == pytest.approx(expected, abs=1e-9)


def _observed_table() -> tuple[MonadicProgram, torch.Tensor, torch.Tensor]:
    """An observation over a plate and two axes, at one location per entry.

    Returns
    -------
    tuple[MonadicProgram, torch.Tensor, torch.Tensor]
        The program, the locations and the observed values.
    """
    program = loads(_source("normal", True, "A", "BC", "ABC")).morphism
    assert type(program) is MonadicProgram
    torch.manual_seed(19)
    return program, *torch.randn(2, 3, 2, 2, dtype=_DTYPE)


def test_kept_rows_of_an_observation_keep_their_own_parameters() -> None:
    """Selecting observation rows selects every entry's parameters with them."""
    program, u, v = _observed_table()
    plate = next(m for m in program.modules() if isinstance(m, VectorisedObserve))
    kept = torch.tensor([2, 0])
    axes = (kept, torch.arange(2), torch.arange(2))
    expected = Normal(u, 0.5).log_prob(v)[kept]
    rows = u.reshape(12, 1)
    for values in (v, v[kept]):
        for given in (rows, u[kept].reshape(8, 1)):
            density = plate.log_prob_pointwise_rows(given, values, *axes)
            torch.testing.assert_close(density, expected)
    with pytest.raises(ValueError, match="nor one shared row"):
        plate.log_prob_pointwise_rows(u.reshape(12, 1)[:3], v, *axes)
    with pytest.raises(ValueError, match="one row of parameters for each"):
        plate.log_prob(rows[:3], v)


def test_an_observation_is_predicted_at_each_entrys_parameters() -> None:
    """A narrow observation is drawn at its own location, over every axis."""
    program = loads(
        _source("normal", True, "A", "BC", "ABC").replace("0.5", "1e-6")
    ).morphism
    plate = next(m for m in program.modules() if isinstance(m, VectorisedObserve))
    u = torch.arange(12, dtype=_DTYPE)
    drawn = plate.rsample(u.reshape(12, 1))
    assert drawn.shape == (3, 2, 2)
    assert drawn.flatten().tolist() == pytest.approx(u.tolist(), abs=1e-3)
    law = plate.sampling_distribution(u.reshape(12, 1))
    assert law.mean.flatten().tolist() == pytest.approx(u.tolist())
