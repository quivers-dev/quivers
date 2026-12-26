"""An argument of a site carries no axis the site does not give it."""

from __future__ import annotations

import pytest

from quivers.dsl.parser import parse
from quivers.transpile import UnsupportedConstruct
from quivers.transpile._entry import _RENDERERS, _prepare_target
from quivers.transpile.ir import IRObserve, IRProgram, IRSample, Plate
from quivers.transpile.renderers._ranks import refuse_unaligned_arguments

_MIXTURE = """object Item : FinSet 4
object Component : FinSet 3
object Values : Real 1

program mixes(centers : Real[Fin 3]) : Item -> Values
    let weights <- sample Dirichlet(concentration=[1.0, 1.0, 1.0]) [over=Component]
    let first <- sample Categorical(probs=weights)
    let z : Item <- sample Categorical(probs=weights)
    observe y : Item <- Normal(loc=centers[z], scale=1.0)
    return weights

export mixes
"""
"""A vector parameter of one scalar draw and of a plate of them, and a gather."""


def _prepared(source: str) -> IRProgram:
    """Stan's plan of a program.

    Parameters
    ----------
    source : str
        The QVR source.

    Returns
    -------
    IRProgram
        The plan.
    """
    return _prepare_target(parse(source), "stan")


def _without_plate(plan: IRProgram, site: str) -> IRProgram:
    """The plan with one site drawn once, its arguments as they were.

    Parameters
    ----------
    plan : IRProgram
        The plan.
    site : str
        The site.

    Returns
    -------
    IRProgram
        The changed plan.
    """
    return plan.with_(
        body=tuple(
            node.with_(plate=Plate(event_dims=(), batch_dims=()))
            if isinstance(node, IRSample | IRObserve) and node.name == site
            else node
            for node in plan.body
        )
    )


@pytest.mark.parametrize("target", sorted(_RENDERERS))
def test_a_parameters_own_axes_are_no_axes_of_the_site(target: str) -> None:
    """A vector parameter of a scalar draw needs no plate over the vector.

    Parameters
    ----------
    target : str
        The transpile target.
    """
    refuse_unaligned_arguments(_prepared(_MIXTURE), target)


def test_a_site_with_no_plate_does_not_read_a_plated_value() -> None:
    """One draw has no position at which to read a value per element."""
    source = (
        "object Obs : FinSet 5\nobject Values : Real 1\n\n"
        "program reads : Obs -> Values\n"
        "    let mu : Obs <- sample Normal(loc=0.0, scale=1.0)\n"
        "    observe y : Obs <- Normal(loc=mu, scale=1.0)\n"
        "    return mu\n\nexport reads\n"
    )
    plan = _prepared(source)
    refuse_unaligned_arguments(plan, "stan")
    with pytest.raises(UnsupportedConstruct) as refused:
        refuse_unaligned_arguments(_without_plate(plan, "y"), "stan")
    assert refused.value.kinds == ["program:argument-axes:reads:y:loc"]
    assert "Draw the site over the argument's axis" in str(refused.value)
