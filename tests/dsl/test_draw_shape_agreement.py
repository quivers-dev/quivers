"""The checked program and the compiled runtime give every draw one shape.

A draw's shape is its plate's batch axes followed by its event axes. The
checked elaboration types the site; the compiled runtime draws a value. For
every combination of a family's event rank (scalar, vector, matrix), an
index annotation present or absent, an ``over`` clause absent or naming the
event (with or without leading independent axes), and an ``iid_over``
clause present or absent, the drawn value has the checked site's shape.

The batch axes read in a fixed order: the annotation when it is the plate,
then each ``iid_over`` axis the annotation does not already name, then the
``over`` axes beyond the family's event rank. These take precedence over an
argument's own axes beyond its parameter's rank: when any of them gives the
draw a batch, an argument over that batch is read one entry per plate row,
and only a draw nothing else plates takes the argument's extra axes as its
batch.
"""

from __future__ import annotations

import itertools

import pytest
import torch
import torch.distributions as D

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.inference import trace

HEAD = """object A : FinSet 4
object B : FinSet 5
object K : FinSet 3
object D : FinSet 2
object I : FinSet 6
object One : FinSet 1
program p : One -> Real 1
    let x{annotation} <- sample {family}{options}
    return x
export p
"""

# each family, with the `over` clauses that name its event: the event axis
# alone, then with a leading independent axis where the family takes one
FAMILIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "normal": ("Normal(loc=0.0, scale=1.0)", ("K", "[B, K]")),
    "symmetric-dirichlet": ("Dirichlet(concentration=1.0)", ("K", "[B, K]")),
    "listed-dirichlet": ("Dirichlet(concentration=[1.0, 2.0, 3.0])", ("K", "[B, K]")),
    "multivariate-normal": (
        "MultivariateNormal(loc=[0.0, 0.0], "
        "covariance_matrix=[[1.0, 0.0], [0.0, 1.0]])",
        ("D", "[B, D]"),
    ),
    "wishart": (
        "Wishart(df=4.0, covariance_matrix=[[1.0, 0.5], [0.5, 1.25]])",
        ("[D, D]",),
    ),
    "lkj-cholesky": ("LKJCholesky(concentration=1.5)", ("[D, D]",)),
}

# a draw nothing sizes: an LKJ factor, or a simplex point of one number, with
# neither an annotation nor axes
REFUSED = {
    (name, "", "", iid)
    for name in ("lkj-cholesky", "symmetric-dirichlet")
    for iid in ("", "I")
}


def _combinations() -> list[tuple[str, str, str, str]]:
    """Every family, annotation, ``over`` and ``iid_over`` combination.

    Returns
    -------
    list[tuple[str, str, str, str]]
        The family's name, the annotation (``""`` or ``"A"``), the ``over``
        clause (``""`` when absent), and the ``iid_over`` axis (``""`` when
        absent).
    """
    return [
        (name, annotation, over, iid)
        for name, (_, overs) in FAMILIES.items()
        for annotation, over, iid in itertools.product(
            ("", "A"), ("", *overs), ("", "I")
        )
    ]


def _source(name: str, annotation: str, over: str, iid: str) -> str:
    """The module drawing ``x`` in one combination.

    Parameters
    ----------
    name : str
        The family's name in `FAMILIES`.
    annotation : str
        The annotation's object, or empty.
    over : str
        The ``over`` clause's axes, or empty.
    iid : str
        The ``iid_over`` axis, or empty.

    Returns
    -------
    str
        The module.
    """
    options = [f"over={over}"] if over else []
    if iid:
        options.append(f"iid_over={iid}")
    return HEAD.format(
        annotation=f" : {annotation}" if annotation else "",
        family=FAMILIES[name][0],
        options=f" [{', '.join(options)}]" if options else "",
    )


def _label(combination: tuple[str, str, str, str]) -> str:
    """A test id naming one combination.

    Parameters
    ----------
    combination : tuple[str, str, str, str]
        The family, annotation, ``over`` and ``iid_over``.

    Returns
    -------
    str
        The id.
    """
    name, annotation, over, iid = combination
    return (
        f"{name}-ann={annotation or 'none'}-over={over or 'none'}-iid={iid or 'none'}"
    )


def test_the_combinations_are_the_full_product() -> None:
    """Sixty-four combinations: six families, two annotations, their axes, two iid."""
    assert len(_combinations()) == 64


@pytest.mark.parametrize("combination", _combinations(), ids=_label)
def test_the_drawn_value_has_the_checked_site_shape(
    combination: tuple[str, str, str, str],
) -> None:
    """The compiled value's shape is the checked site's batch then event.

    Parameters
    ----------
    combination : tuple[str, str, str, str]
        The family, annotation, ``over`` and ``iid_over``.
    """
    source = _source(*combination)
    if combination in REFUSED:
        with pytest.raises(QiecDiagnosticError):
            loads(source)
        return
    module = loads(source)
    checked_module = module.qiec
    assert checked_module is not None
    site = next(s for s in checked_module.entries[0].sites if s.name == "x")
    checked = tuple(int(axis.size.value) for axis in (*site.batch, *site.event))
    program = module.morphism
    assert isinstance(program, MonadicProgram)
    value = trace(program, torch.zeros(1, 1)).sites["x"].value
    assert isinstance(value, torch.Tensor)
    drawn = tuple(value.shape)
    # a scalar draw's one coordinate is held as a vector of one entry, and
    # an unplated draw keeps the run's leading axis of one
    expected = checked or (1,)
    if len(drawn) == len(expected) + 1 and drawn[0] == 1:
        drawn = drawn[1:]
    assert drawn == expected


def _scored(source: str, value: torch.Tensor) -> torch.Tensor:
    """The compiled program's log joint with ``x`` held at a value.

    Parameters
    ----------
    source : str
        The module, drawing ``x`` and nothing else.
    value : torch.Tensor
        The value of ``x``.

    Returns
    -------
    torch.Tensor
        The log joint, summed.
    """
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    return program.log_joint(torch.zeros(1, 1), {"x": value}).sum()


def test_an_annotated_plate_with_iid_and_independent_axes_scores_each_normal() -> None:
    """Batch ``(A, I, B, K)`` holds independent normals, each scored once."""
    source = HEAD.format(
        annotation=" : A",
        family="Normal(loc=0.5, scale=2.0)",
        options=" [over=[B, K], iid_over=I]",
    )
    value = torch.linspace(-2.0, 2.0, 4 * 6 * 5 * 3).reshape(4, 6, 5, 3)
    expected = D.Normal(0.5, 2.0).log_prob(value).sum()
    torch.testing.assert_close(_scored(source, value), expected)


def test_an_event_annotation_with_iid_axes_scores_one_simplex_point_per_element() -> (
    None
):
    """``p : K <- Dirichlet [iid_over=I]`` holds one ``K``-simplex point per ``I``."""
    source = HEAD.format(
        annotation=" : K",
        family="Dirichlet(concentration=2.0)",
        options=" [iid_over=I]",
    )
    value = torch.softmax(torch.linspace(-1.0, 1.0, 6 * 3).reshape(6, 3), dim=-1)
    expected = D.Dirichlet(torch.full((3,), 2.0)).log_prob(value).sum()
    torch.testing.assert_close(_scored(source, value), expected)


def test_an_iid_draw_reads_an_argument_over_its_axis_one_entry_per_element() -> None:
    """A vector over the ``iid_over`` axis gives each element its own mean."""
    source = HEAD.replace(
        "    let x{annotation}",
        "    let mu = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]\n    let x{annotation}",
    ).format(annotation="", family="Normal(loc=mu, scale=1.0)", options=" [iid_over=I]")
    checked = loads(source).qiec
    assert checked is not None
    site = next(s for s in checked.entries[0].sites if s.name == "x")
    assert [axis.name for axis in site.batch] == ["I"]
    assert site.event == ()
    value = torch.linspace(-1.0, 1.0, 6)
    means = torch.arange(6.0)
    expected = D.Normal(means, 1.0).log_prob(value).sum()
    torch.testing.assert_close(_scored(source, value), expected)


def test_a_plated_lkj_factor_with_iid_axes_scores_one_factor_per_element() -> None:
    """An event annotation on a matrix family with ``iid_over`` draws a factor per element."""
    source = HEAD.format(
        annotation=" : D",
        family="LKJCholesky(concentration=1.5)",
        options=" [iid_over=I]",
    )
    factor = torch.linalg.cholesky(torch.tensor([[1.0, 0.3], [0.3, 1.0]]))
    value = factor.expand(6, 2, 2).clone()
    expected = D.LKJCholesky(2, 1.5).log_prob(value).sum()
    torch.testing.assert_close(_scored(source, value), expected)
