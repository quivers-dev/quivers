"""An argument's axes beyond its parameter's rank are the draw's batch.

``Normal(loc=mu)`` with ``mu`` a vector draws one normal per entry of
``mu``, and ``Dirichlet(concentration=c)`` with ``c`` a matrix one simplex
point per row of ``c``, as the torch runtime broadcasts them. The checked
program types each such site with the batch before the event, and the
compiled runtime draws and scores it with the same shape.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributions as D

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.inference import trace
from quivers.modeling import Model
from quivers.qiec.types import IndexLiteral, IndexTerm

HEAD = """object A : FinSet 2
object Val : Real 1
object Classes : FinSet 3
program p{parameters} : A -> {codomain}
{body}
    return {result}
export p
"""

CONCENTRATION = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
POINTS = [[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]]
IDENTITY = "[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]"


def _source(
    body: str, result: str = "w", parameters: str = "", codomain: str = "Val"
) -> str:
    """A program ``p`` with the given steps.

    Parameters
    ----------
    body : str
        The steps, one per line, each indented by four spaces.
    result : str
        The returned name.
    parameters : str
        The program's parameter list, with its parentheses, if any.
    codomain : str
        The program's codomain: ``Val`` for real values, ``Classes`` for
        the three possible classes.

    Returns
    -------
    str
        The module's source.
    """
    return HEAD.format(
        body=body, result=result, parameters=parameters, codomain=codomain
    )


def _checked(source: str, site: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The batch and event extents the checked program gives a site.

    Parameters
    ----------
    source : str
        The module's source.
    site : str
        The site's name.

    Returns
    -------
    tuple[tuple[int, ...], tuple[int, ...]]
        The site's batch extents and its event extents.
    """
    checked = loads(source).qiec
    assert checked is not None
    entry = next(e for e in checked.entries if e.name == "p")
    found = next(s for s in entry.sites if s.name == site)
    return (
        tuple(_fixed(axis.size) for axis in found.batch),
        tuple(_fixed(axis.size) for axis in found.event),
    )


def _fixed(extent: IndexTerm) -> int:
    """A checked extent the program fixes, as a number.

    Parameters
    ----------
    extent : IndexTerm
        The extent of a checked site's axis.

    Returns
    -------
    int
        Its value.
    """
    assert isinstance(extent, IndexLiteral) and isinstance(extent.value, int), (
        f"the checked extent {extent!r} is not a fixed number"
    )
    return extent.value


def _program(source: str) -> MonadicProgram:
    """The compiled program a module without program parameters exports.

    Parameters
    ----------
    source : str
        The module's source.

    Returns
    -------
    MonadicProgram
        The program.
    """
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    return program


def _drawn(source: str, site: str) -> torch.Tensor:
    """A site's value in one run of the compiled program.

    Parameters
    ----------
    source : str
        The module's source, with no program parameters.
    site : str
        The site's name.

    Returns
    -------
    torch.Tensor
        The value drawn at the site.
    """
    value = trace(_program(source), torch.zeros(1, 1)).sites[site].value
    assert isinstance(value, torch.Tensor)
    return value


def _joint(source: str, values: dict[str, torch.Tensor]) -> torch.Tensor:
    """The compiled program's log joint at the given site values.

    Parameters
    ----------
    source : str
        The module's source, with no program parameters.
    values : dict[str, torch.Tensor]
        A value for each site.

    Returns
    -------
    torch.Tensor
        The log joint, summed.
    """
    return _program(source).log_joint(torch.zeros(1, 1), values).sum()


def test_a_scalar_family_draws_one_variate_per_entry_of_a_let_bound_vector() -> None:
    """A ``let``-bound vector sizes a scalar family's draw on the compiled runtime."""
    source = _source(
        "    let mu = [0.0, 1.0, 2.0]\n"
        "    let x <- sample Normal(loc=mu, scale=1.0)\n"
        "    let first = x[0]",
        result="first",
    )
    assert _checked(source, "x") == ((3,), ())
    drawn = _drawn(source, "x")
    assert drawn.numel() == 3
    x = torch.tensor([0.5, -0.2, 1.0])
    expected = D.Normal(torch.tensor([0.0, 1.0, 2.0]), 1.0).log_prob(x).sum()
    torch.testing.assert_close(_joint(source, {"x": x}), expected)


def test_a_dirichlet_draws_one_simplex_point_per_row_of_its_concentration() -> None:
    """A matrix concentration batches a Dirichlet over its rows."""
    source = _source(
        f"    let c = {CONCENTRATION}\n    let w <- sample Dirichlet(concentration=c)"
    )
    assert _checked(source, "w") == ((2,), (3,))
    drawn = _drawn(source, "w")
    assert tuple(drawn.shape) == (2, 3)
    torch.testing.assert_close(drawn.sum(-1), torch.ones(2))
    w = torch.tensor(POINTS)
    expected = D.Dirichlet(torch.tensor(CONCENTRATION)).log_prob(w).sum()
    torch.testing.assert_close(_joint(source, {"w": w}), expected)


def test_a_program_parameter_batches_a_dirichlet_that_a_define_reads() -> None:
    """A data concentration batches the draw, and a define reads the batch whole."""
    source = (
        "define corner(m : Real[Fin 2, Fin 3]) : Real !{} =\n"
        "    return m[1, 2]\n\n"
        + _source(
            "    let w <- sample Dirichlet(concentration=c)\n"
            "    let t <- corner(w)\n"
            "    observe y : A <- Normal(loc=t, scale=1.0)",
            parameters="(c : Real[Fin 2, Fin 3])",
        )
    )
    y = torch.tensor([0.1, 0.2])
    bound = Model(source).bind({"c": CONCENTRATION, "y": y.tolist()})
    assert isinstance(bound.program, MonadicProgram)
    w = torch.tensor(POINTS)
    actual = bound.trace({"w": w}).log_joint
    assert actual is not None
    expected = (
        D.Dirichlet(torch.tensor(CONCENTRATION)).log_prob(w).sum()
        + D.Normal(w[1, 2], 1.0).log_prob(y).sum()
    )
    torch.testing.assert_close(actual.sum(), expected)


def test_an_unannotated_dirichlet_takes_its_simplex_from_its_concentration() -> None:
    """A concentration of fixed width sizes the simplex, not the program's codomain."""
    source = _source(
        "    let w <- sample Dirichlet(concentration=c)",
        parameters="(c : Real[Fin 3])",
    )
    bound = Model(source).bind({"c": [1.0, 2.0, 3.0]})
    assert isinstance(bound.program, MonadicProgram)
    w = torch.tensor([0.2, 0.3, 0.5])
    actual = bound.trace({"w": w}).log_joint
    assert actual is not None
    expected = D.Dirichlet(torch.tensor([1.0, 2.0, 3.0])).log_prob(w)
    torch.testing.assert_close(actual.sum(), expected)


def test_a_multivariate_normal_draws_one_vector_per_row_of_its_location() -> None:
    """A matrix location batches a multivariate normal over its rows."""
    loc = [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    source = _source(
        f"    let m = {loc}\n"
        f"    let w <- sample MultivariateNormal(loc=m, covariance_matrix={IDENTITY})"
    )
    assert _checked(source, "w") == ((2,), (3,))
    drawn = _drawn(source, "w")
    assert tuple(drawn.shape) == (2, 3)
    w = torch.tensor([[0.5, 1.5, 2.5], [2.0, 4.0, 6.0]])
    expected = D.MultivariateNormal(torch.tensor(loc), torch.eye(3)).log_prob(w).sum()
    torch.testing.assert_close(_joint(source, {"w": w}), expected)


def test_an_observation_of_a_batched_dirichlet_scores_each_row() -> None:
    """An observed batched draw scores the sum of its rows' densities."""
    source = _source(
        f"    let c = {CONCENTRATION}\n"
        "    let w <- sample Normal(loc=0.0, scale=1.0)\n"
        "    observe y <- Dirichlet(concentration=c)"
    )
    assert _checked(source, "y") == ((2,), (3,))
    w, y = torch.tensor(0.3), torch.tensor(POINTS)
    expected = (
        D.Normal(0.0, 1.0).log_prob(w)
        + D.Dirichlet(torch.tensor(CONCENTRATION)).log_prob(y).sum()
    )
    torch.testing.assert_close(_joint(source, {"w": w, "y": y}), expected)


def test_a_categorical_draws_one_class_per_row_of_its_probabilities() -> None:
    """A matrix of probabilities batches a categorical over its rows."""
    source = _source(
        f"    let pr = {POINTS}\n    let w <- sample Categorical(probs=pr)",
        codomain="Classes",
    )
    assert _checked(source, "w") == ((2,), ())
    w = torch.tensor([2, 1])
    expected = D.Categorical(torch.tensor(POINTS)).log_prob(w).sum()
    torch.testing.assert_close(_joint(source, {"w": w}), expected)
    # Control: the classes are finite positions, which a codomain of reals does not hold.
    with pytest.raises(
        QiecDiagnosticError, match=r"returns 'w' of type \(Fin 3\)\[Fin 2\]"
    ):
        loads(source.replace("A -> Classes", "A -> Val"))


def test_parameters_whose_batches_differ_are_refused_at_the_draw() -> None:
    """Batches that no one clause fits are refused with the draw's line."""
    covariances = f"[{IDENTITY}, {IDENTITY}, {IDENTITY}]"
    source = _source(
        "    let m = [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]\n"
        f"    let w <- sample MultivariateNormal(loc=m, covariance_matrix={covariances})"
    )
    with pytest.raises(
        QiecDiagnosticError,
        match=r":6:4: .*reads parameters over axes of 2 and 3 entries, .*no clause fits both",
    ):
        loads(source)
