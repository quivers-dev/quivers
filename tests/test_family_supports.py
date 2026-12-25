"""Every reader of a family's support gives the one its record declares."""

from __future__ import annotations

import didactic.api as dx
import pytest
import torch
from torch.distributions import constraints

from quivers.continuous.family_spec import FAMILY_REGISTRY
from quivers.continuous.inline import _FIXED_FACTORIES, family_support
from quivers.continuous.bijectors import ExpBijector
from quivers.continuous.measure import Mixture, PointMass, Pushforward
from quivers.continuous.spaces import Euclidean
from quivers.continuous.supports import stated_support
from quivers.dsl.compiler._prelude import _family_event_rank
from quivers.qiec.families import FAMILIES
from quivers.transpile.family_meta import FAMILY_META
from quivers.transpile.lower import _resolve_support

BASED = {"Independent", "Normalize", "Restrict"}
"""The families whose support is that of their base law, or a part of it."""

STATED = sorted(set(FAMILIES) - BASED)
"""Every family that declares a support of its own."""

BOUNDED = {"Uniform", "TruncatedNormal"}
"""The families whose support is the interval between two parameters."""


def test_only_a_family_on_a_base_law_states_no_support() -> None:
    for name, record in FAMILIES.items():
        silent = record.support == "dependent" and record.enclosing_support is None
        assert silent == (name in BASED), name
    for name in BASED:
        with pytest.raises(ValueError, match="the law it is built on"):
            stated_support(name)


def test_a_fixed_support_has_no_enclosing_one() -> None:
    with pytest.raises(dx.ValidationError, match="only a dependent support"):
        FAMILIES["Normal"].with_(enclosing_support="real")


@pytest.mark.parametrize("name", STATED)
def test_every_reader_gives_the_declared_support(name: str) -> None:
    support = stated_support(name)
    assert support.event_dim == FAMILIES[name].event_rank == _family_event_rank(name)
    stated = repr(support)
    assert repr(family_support(name, {})) == stated
    if name in FAMILY_REGISTRY:
        assert repr(FAMILY_REGISTRY[name].support) == stated
    learned = getattr(FAMILY_META[name].quivers_class, "support", None)
    if isinstance(learned, constraints.Constraint) and not isinstance(
        learned, property
    ):
        # its class draws and scores the Cholesky factor of the matrix its
        # record describes
        factor = name == "LKJCorrelationFactor"
        assert repr(learned) == ("CorrCholesky()" if factor else stated)
    if FAMILIES[name].support != "dependent":
        assert repr(_resolve_support(FAMILY_META[name], (), None)) == stated


@pytest.mark.parametrize("name", sorted(set(STATED) & set(_FIXED_FACTORIES)))
def test_a_literal_law_has_the_declared_support(name: str) -> None:
    parameters, factory = _FIXED_FACTORIES[name]
    values = {"low": 0.0, "high": 1.0, "total_count": 3.0}
    size = 2 if name == "LKJCholesky" else 1
    law = factory(
        *(values.get(parameter, 0.5) for parameter in parameters),
        Euclidean(name="E", dim=size),
    )
    expected = (
        constraints.interval(0.0, 1.0) if name in BOUNDED else stated_support(name)
    )
    assert repr(law.support) == repr(expected)


def test_an_operator_has_the_declared_support() -> None:
    normal = torch.distributions.Normal(torch.tensor(0.0), torch.tensor(1.0))
    laws = {
        "PointMass": PointMass(torch.tensor(0.0)),
        "Transformed": Pushforward(normal, ExpBijector()),
        "Mixture": Mixture(torch.tensor([0.5, 0.5]), [normal, normal]),
    }
    for name, law in laws.items():
        assert repr(law.support) == repr(stated_support(name)), name
