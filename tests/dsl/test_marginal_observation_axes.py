"""An observation in a marginalized block is scored entry by entry.

A block with one latent sums the latent out of all the entries of its
observation at once, whatever clause, annotation or argument gives the
observation its axes. The expected density is that sum computed from the law
at each value of the latent; the reference machine is a second reading.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch.distributions import Distribution, Laplace, MultivariateNormal, Normal

from quivers.dsl import loads
from quivers.effects import subsample
from quivers.inference.trace import trace
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_DTYPE = torch.float64
_EXTENTS = {"A": 3, "B": 2, "C": 4, "D": 4}
_OBJECTS = (
    "".join(f"object {name} : FinSet {n}\n" for name, n in _EXTENTS.items())
    + "object Z : FinSet 2\nobject Trial : FinSet 1\n"
)
_TRIL = ((1.0, 0.0), (0.2, 1.0))
_PRIOR = torch.tensor([0.3, 0.7], dtype=_DTYPE)

type Nested = float | int | tuple[Nested, ...]

_LAWS: dict[str, tuple[str, Callable[[torch.Tensor], Distribution]]] = {
    "normal": ("Normal(loc=m, scale=0.5)", lambda m: Normal(m, 0.5)),
    "laplace": ("Laplace(loc=m, scale=0.5)", lambda m: Laplace(m, 0.5)),
    "multivariate": (
        "MultivariateNormal(loc=m, scale_tril=[[1.0, 0.0], [0.2, 1.0]])",
        lambda m: MultivariateNormal(m, scale_tril=torch.tensor(_TRIL, dtype=_DTYPE)),
    ),
}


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


def _tensor(axes: str) -> torch.Tensor:
    """A random tensor over named axes.

    Parameters
    ----------
    axes : str
        One letter per axis.

    Returns
    -------
    torch.Tensor
        Its entries.
    """
    return torch.randn([_EXTENTS[axis] for axis in axes], dtype=_DTYPE)


def _source(law: str, axes: str, annotation: str, clause: str, scale: float) -> str:
    """A program with one marginalized block.

    Parameters
    ----------
    law : str
        The observed law, whose location is ``m``.
    axes : str
        The axes of the location's table.
    annotation : str
        The observation's annotation, or nothing.
    clause : str
        Its axis clause, or nothing.
    scale : float
        How far the latent moves the location.

    Returns
    -------
    str
        The source.
    """
    held = f"[{', '.join(f'Fin {axis}' for axis in axes)}]" if axes else ""
    return (
        f"{_OBJECTS}export program many(q : Real[Fin Z], u : Real{held}, "
        "w : Real[Fin A]) : Trial -> Real 1\n"
        "    marginalize z : Z <- Categorical(probs=q)\n"
        f"        let m = u + real(int(z)) * {scale}\n"
        f"        observe v{f' : {annotation}' if annotation else ''} <- {law}"
        f"{f' [{clause}]' if clause else ''}\n"
        "    return v\n"
    )


_FORMS = [
    (family, *form)
    for form in (
        ("B", "", "", "B"),
        ("B", "", "over=B", "B"),
        ("B", "B", "", "B"),
        ("B", "B", "over=B", "B"),
        ("B", "A", "over=B", "AB"),
        ("B", "", "over=[A, B]", "AB"),
        ("B", "B", "over=[A, B]", "AB"),
        ("AB", "", "", "AB"),
        ("AB", "A", "over=B", "AB"),
        ("AB", "", "over=[A, B]", "AB"),
        ("AB", "B", "over=[A, B]", "AB"),
        ("AB", "", "over=B, iid_over=A", "AB"),
        ("AB", "A", "over=B, iid_over=A", "AB"),
        ("ABC", "A", "over=[B, C]", "ABC"),
        ("", "", "over=B", "B"),
        ("", "A", "over=B", "AB"),
        ("B", "A", "over=B, iid_over=C", "ACB"),
        ("C", "D", "over=[A, C]", "DAC"),
    )
    for family in ("normal", "laplace")
] + [
    ("multivariate", "B", "", "", "B"),
    ("multivariate", "B", "A", "over=B", "AB"),
    ("multivariate", "B", "", "over=B, iid_over=A", "AB"),
    ("multivariate", "AB", "", "", "AB"),
    ("multivariate", "AB", "A", "", "AB"),
    ("multivariate", "AB", "C", "over=[A, B]", "CAB"),
]


@pytest.mark.parametrize("scale", [0.0, 2.0])
@pytest.mark.parametrize(("family", "held", "annotation", "clause", "axes"), _FORMS)
def test_the_latent_is_summed_out_of_every_entry(
    family: str, held: str, annotation: str, clause: str, axes: str, scale: float
) -> None:
    """One run and two score the block's own density, and so does the machine.

    Parameters
    ----------
    family : str
        A key of the laws.
    held : str
        The axes of the location's table.
    annotation : str
        The observation's annotation, or nothing.
    clause : str
        Its axis clause, or nothing.
    axes : str
        The axes the observation has.
    scale : float
        How far the latent moves the location.
    """
    torch.manual_seed(43)
    text, build = _LAWS[family]
    u, v, w = _tensor(held), _tensor(axes), torch.ones(3, dtype=_DTYPE)
    expected = torch.logsumexp(
        torch.stack(
            [
                _PRIOR[z].log()
                + build((u + scale * z).expand(v.shape)).log_prob(v).sum()
                for z in (0, 1)
            ]
        ),
        0,
    ).item()
    program = loads(_source(text, held, annotation, clause, scale))
    data = {"q": _PRIOR, "u": u, "w": w, "v": v}
    for runs in (1, 2):
        score = program.morphism.log_joint(torch.zeros(runs, 1, dtype=_DTYPE), data)
        assert score.tolist() == pytest.approx([expected] * runs, abs=1e-6)
    machine = program.run(
        "many", data={name: _nested(item) for name, item in data.items()}, seed=0
    ).log_joint
    assert float(machine) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(
    ("annotation", "clause", "shape"),
    [
        ("", "over=C", (4,)),
        ("A", "over=C", (3, 4)),
        ("A", "over=C, iid_over=B", (3, 2, 4)),
        ("", "over=C, iid_over=A", (3, 4)),
    ],
)
def test_a_real_space_in_a_blocks_clause_is_scored_by_coordinate(
    annotation: str, clause: str, shape: tuple[int, ...]
) -> None:
    """An observation in a real space has one entry per coordinate.

    Parameters
    ----------
    annotation : str
        The observation's annotation, or nothing.
    clause : str
        Its axis clause, whose ``C`` is a real space.
    shape : tuple[int, ...]
        The observation's extents.
    """
    torch.manual_seed(61)
    u, v = torch.randn(4, dtype=_DTYPE), torch.randn(shape, dtype=_DTYPE)
    source = _source(_LAWS["normal"][0], "C", annotation, clause, 2.0)
    source = source.replace("C : FinSet 4", "C : Real 4")
    program = loads(source.replace("Real[Fin C]", "Real[Fin 4]")).morphism
    expected = torch.logsumexp(
        torch.stack(
            [
                _PRIOR[z].log() + Normal(u + 2.0 * z, 0.5).log_prob(v).sum()
                for z in (0, 1)
            ]
        ),
        0,
    ).item()
    score = program.log_joint(
        torch.zeros(2, 1, dtype=_DTYPE),
        {"q": _PRIOR, "u": u, "w": torch.ones(3, dtype=_DTYPE), "v": v},
    )
    assert score.tolist() == pytest.approx([expected] * 2, abs=1e-6)


@pytest.mark.parametrize(
    ("annotation", "clause"),
    [("A", "over=B"), ("", "over=B, iid_over=A")],
)
def test_the_rows_of_a_blocks_observation_have_their_own_weights(
    annotation: str, clause: str
) -> None:
    """A weight multiplies every entry of its row.

    Parameters
    ----------
    annotation : str
        The observation's annotation, or nothing.
    clause : str
        Its axis clause.
    """
    torch.manual_seed(47)
    u, v = _tensor("AB"), _tensor("AB")
    w = torch.tensor([0.5, 3.0, 2.0], dtype=_DTYPE)
    program = loads(
        _source(_LAWS["normal"][0], "AB", annotation, f"{clause}, weights=w", 2.0)
    ).morphism
    expected = torch.logsumexp(
        torch.stack(
            [
                _PRIOR[z].log()
                + (w * Normal(u + 2.0 * z, 0.5).log_prob(v).sum(1)).sum()
                for z in (0, 1)
            ]
        ),
        0,
    ).item()
    score = program.log_joint(
        torch.zeros(2, 1, dtype=_DTYPE), {"q": _PRIOR, "u": u, "w": w, "v": v}
    )
    assert score.tolist() == pytest.approx([expected] * 2, abs=1e-6)


@pytest.mark.parametrize("location", ["mu[z]", "u"])
@pytest.mark.parametrize("clause", ["A over=B", "A over=B, iid_over=A"])
@pytest.mark.parametrize("kept", [None, (0, 2)])
def test_each_unit_of_a_grouped_block_sums_its_own_entries(
    location: str, clause: str, kept: tuple[int, ...] | None
) -> None:
    """A latent per row is summed out of that row, for the rows a subset keeps.

    Parameters
    ----------
    location : str
        The observation's location: a row of a table at the latent, or one
        row for every unit.
    clause : str
        The observation's annotation, a space, and its axis clause.
    kept : tuple[int, ...] or None
        The rows a subsampled plate keeps, or ``None`` for all of them.
    """
    torch.manual_seed(53)
    annotation, _, options = clause.partition(" ")
    program = loads(
        f"{_OBJECTS}export program many(q : Real[Fin A, Fin Z], "
        "mu : Real[Fin Z, Fin B], u : Real[Fin B]) : Trial -> Real 1\n"
        "    marginalize z : Z <- Categorical(probs=q) [over=A]\n"
        f"        observe v{f' : {annotation}' if annotation else ''} <- "
        f"Normal(loc={location}, scale=0.5) [{options}]\n"
        "    return v\n"
    ).morphism
    q = torch.tensor([[0.3, 0.7], [0.6, 0.4], [0.5, 0.5]], dtype=_DTYPE)
    mu, u, v = torch.randn(2, 2, dtype=_DTYPE), _tensor("B"), _tensor("AB")
    rows = torch.logsumexp(
        torch.stack(
            [
                q[:, z].log()
                + Normal(mu[z] if "z" in location else u, 0.5).log_prob(v).sum(1)
                for z in (0, 1)
            ]
        ),
        0,
    )
    data = {"q": q, "mu": mu, "u": u, "v": v}
    if kept is None:
        score = program.log_joint(torch.zeros(2, 1, dtype=_DTYPE), data)
        assert score.tolist() == pytest.approx([rows.sum().item()] * 2, abs=1e-6)
        return
    index = torch.tensor(kept)
    with subsample("A", index):
        recorded = trace(program, torch.zeros(1, 1, dtype=_DTYPE), data)
    expected = 3 / len(kept) * rows[index].sum().item()
    assert recorded.log_joint.item() == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("kept", [None, (0, 2)])
def test_a_latent_per_row_is_summed_out_of_the_rows_kept(
    kept: tuple[int, ...] | None, weighted: bool
) -> None:
    """A block indexed by the rows scores the entries of the rows a subset keeps.

    Parameters
    ----------
    kept : tuple[int, ...] or None
        The rows a subsampled plate keeps, or ``None`` for all of them.
    weighted : bool
        Whether the rows have weights.
    """
    torch.manual_seed(67)
    options = "over=B, weights=w" if weighted else "over=B"
    program = loads(
        f"{_OBJECTS}export program many(q : Real[Fin A], mu : Real[Fin Z, Fin B], "
        "w : Real[Fin A]) : Trial -> Real 1\n"
        "    marginalize z : A <- Bernoulli(probs=q)\n"
        "        let k = int(z)\n"
        f"        observe v : A <- Normal(loc=mu[k], scale=0.5) [{options}]\n"
        "    return v\n"
    ).morphism
    q = torch.tensor([0.3, 0.6, 0.5], dtype=_DTYPE)
    mu, v = torch.randn(2, 2, dtype=_DTYPE), _tensor("AB")
    w = torch.tensor([0.5, 3.0, 2.0], dtype=_DTYPE)
    powers = w if weighted else torch.ones(3, dtype=_DTYPE)
    rows = torch.logsumexp(
        torch.stack(
            [
                prior.log() + powers * Normal(mu[z], 0.5).log_prob(v).sum(1)
                for z, prior in enumerate((1.0 - q, q))
            ]
        ),
        0,
    )
    data = {"q": q, "mu": mu, "w": w, "v": v}
    index = torch.arange(3) if kept is None else torch.tensor(kept)
    with subsample("A", index):
        recorded = trace(program, torch.zeros(1, 1, dtype=_DTYPE), data)
    expected = 3 / len(index) * rows[index].sum().item()
    assert recorded.log_joint.item() == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    ("held", "annotation", "clause", "axes"),
    [
        ("B", "", "", "B"),
        ("B", "", "over=B", "B"),
        ("AB", "A", "over=B", "AB"),
        ("AB", "", "", "AB"),
    ],
)
def test_a_blocks_observation_is_predicted_at_each_entrys_location(
    held: str, annotation: str, clause: str, axes: str
) -> None:
    """The mean of many predictions is the location of each entry.

    Parameters
    ----------
    held : str
        The axes of the location's table.
    annotation : str
        The observation's annotation, or nothing.
    clause : str
        Its axis clause, or nothing.
    axes : str
        The axes the observation has.
    """
    torch.manual_seed(59)
    u = _tensor(held)
    program = loads(_source(_LAWS["normal"][0], held, annotation, clause, 0.0)).morphism
    data = {"q": _PRIOR, "u": u, "w": torch.ones(3, dtype=_DTYPE)}
    drawn = program.rsample(torch.zeros(4000, 1, dtype=_DTYPE), observations=data)
    assert drawn.shape == (4000, *(_EXTENTS[axis] for axis in axes))
    assert torch.allclose(drawn.mean(0).to(_DTYPE), u, atol=0.06)


def test_a_latent_per_row_is_drawn_for_every_entry_of_its_row() -> None:
    """A prediction reads each row's own latent, here a certain one."""
    program = loads(
        f"{_OBJECTS}export program many(q : Real[Fin A], mu : Real[Fin Z, Fin B]) "
        ": Trial -> Real 1\n"
        "    marginalize z : A <- Bernoulli(probs=q)\n"
        "        let k = int(z)\n"
        "        observe v : A <- Normal(loc=mu[k], scale=0.01) [over=B]\n"
        "    return v\n"
    ).morphism
    torch.manual_seed(71)
    q = torch.tensor([0.0, 1.0, 0.0], dtype=_DTYPE)
    mu = torch.tensor([[1.0, 2.0], [30.0, 40.0]], dtype=_DTYPE)
    drawn = program.rsample(
        torch.zeros(1, 1, dtype=_DTYPE), observations={"q": q, "mu": mu}
    )
    expected = mu[torch.tensor([0, 1, 0])]
    torch.testing.assert_close(
        drawn.reshape(3, 2).to(_DTYPE), expected, atol=0.1, rtol=0
    )


@pytest.mark.parametrize(
    ("annotation", "clause"), [("", "over=B"), ("A", "over=B"), ("", "over=[A, B]")]
)
def test_a_refused_block_reports_the_checkers_diagnostic(
    annotation: str, clause: str
) -> None:
    """A module with no checked sites is refused for what the checker found.

    Parameters
    ----------
    annotation : str
        The observation's annotation, or nothing.
    clause : str
        Its axis clause.
    """
    source = _source(_LAWS["normal"][0], "C", annotation, clause, 2.0)
    with pytest.raises(QiecDiagnosticError, match="parameter 'loc' of 'Normal'"):
        loads(source)
