"""Reference rectangle restrictions use declared product axes and original points."""

import math
import random

import pytest
import torch

from quivers.qiec._atoms import log_atom_mass
from quivers.qiec._interval import log_interval_mass
from quivers.qiec.distributions import HostLaw
from quivers.qiec.reference_support import DistributionError


@pytest.mark.parametrize("batch,event", [((), (2, 3)), ((2,), (3,))])
def test_vector_restriction_density_mass_and_sampling_match_independent_product(
    batch, event
):
    loc = torch.tensor([[-0.4, 0.1, 0.7], [0.2, -0.3, 0.8]], dtype=torch.double)
    base = HostLaw(
        family="Normal",
        arguments={"loc": tuple(tuple(row) for row in loc.tolist()), "scale": 0.7},
        batch=batch,
        event=event,
        ranks={"loc": 0, "scale": 0},
    )
    restricted = HostLaw(
        family="Restrict", arguments={"base": base, "low": -1.0, "high": 1.0}
    )
    normalized = HostLaw(family="Normalize", arguments={"base": restricted})
    law = torch.distributions.Normal(loc, 0.7)
    logmass = (
        (law.cdf(loc.new_tensor(1.0)) - law.cdf(loc.new_tensor(-1.0)))
        .log()
        .sum()
        .item()
    )
    assert log_interval_mass(base, -1.0, 1.0) == pytest.approx(logmass, abs=1e-12)
    assert restricted.log_mass() == pytest.approx(logmass, abs=1e-12)
    point = ((0.1, -0.2, 0.3), (0.2, -0.1, 0.4))
    expected = law.log_prob(loc.new_tensor(point)).sum().item()
    assert restricted.log_prob(point) == pytest.approx(expected, abs=1e-12)
    assert normalized.log_prob(point) == pytest.approx(expected - logmass, abs=1e-12)
    assert normalized.log_prob(((0.1, -0.2, 2.0), (0.2, -0.1, 0.4))) == -math.inf
    draw = normalized.sample(random.Random(12))
    assert len(draw) == 2 and all(len(row) == 3 for row in draw)
    assert all(-1 <= value <= 1 for row in draw for value in row)


def test_plated_discrete_singleton_mass_is_product_of_original_count_atoms():
    base = HostLaw(
        family="Binomial",
        arguments={"total_count": (0, 1, 2, 3), "probs": 0.5},
        event=(4,),
        ranks={"total_count": 0, "probs": 0},
    )
    assert log_interval_mass(base, 0, 0) == pytest.approx(6 * math.log(0.5), abs=1e-12)
    assert log_interval_mass(base, 0, 0, lower_closed=False) == -math.inf


@pytest.mark.parametrize("value", [(0.0, 0.5), ((0.0, 0.5), (0.25, 0.75)), True])
def test_point_mass_rectangle_uses_the_same_coordinate_membership(value):
    point = HostLaw(family="PointMass", arguments={"value": value})
    restricted = HostLaw(
        family="Restrict", arguments={"base": point, "low": 0.0, "high": 1.0}
    )
    assert restricted.log_mass() == 0.0
    assert restricted.log_prob(value) == 0.0
    assert log_interval_mass(point, 0.0, 1.0, upper_closed=False) == (
        -math.inf if value is True else 0.0
    )


def test_point_mass_reference_uses_exact_singletons_without_float_rounding():
    atom = HostLaw(family="PointMass", arguments={"value": 0.0})
    assert atom.log_prob(1e-13) == -math.inf
    large = HostLaw(family="PointMass", arguments={"value": 2**53 + 1})
    assert large.sample(random.Random(1)) == 2**53 + 1
    assert large.log_prob(2**53) == -math.inf


def test_normalize_refuses_a_zero_mass_base_at_each_numeric_query():
    atom = HostLaw(family="PointMass", arguments={"value": 2.0})
    empty = HostLaw(
        family="Restrict",
        arguments={"base": atom, "low": 2.0, "high": 2.0, "lower_closed": False},
    )
    law = HostLaw(family="Normalize", arguments={"base": empty})
    assert empty.log_mass() == -math.inf
    for query in (
        law.log_mass,
        lambda: law.log_prob(2.0),
        lambda: law.log_prob(3.0),
        lambda: law.sample(random.Random(7)),
        lambda: log_atom_mass(law, 2.0),
        lambda: log_atom_mass(law, 3.0),
        lambda: log_interval_mass(law, 1.0, 3.0),
        lambda: log_interval_mass(law, 2.0, 2.0, lower_closed=False),
    ):
        with pytest.raises(DistributionError, match="finite positive measure mass"):
            query()

    mixture = HostLaw(
        family="Mixture", arguments={"weights": (1.0, 0.0), "component": (atom, law)}
    )
    assert mixture.log_mass() == 0.0
    assert mixture.log_prob(2.0) == 0.0
    assert mixture.sample(random.Random(7)) == 2.0
    active_mixture = mixture.with_(
        arguments={"weights": (1.0, 1.0), "component": (atom, law)}
    )
    with pytest.raises(DistributionError, match="finite positive measure mass"):
        active_mixture.log_mass()


def test_normalize_checks_each_batch_position_and_preserves_empty_products():
    atoms = HostLaw(family="PointMass", arguments={"value": (2.0, 3.0)}, batch=(2,))
    raw = HostLaw(
        family="Restrict",
        arguments={"base": atoms, "low": 2.0, "high": 2.0},
        batch=(2,),
    )
    law = HostLaw(family="Normalize", arguments={"base": raw}, batch=(2,))
    assert raw.log_mass(1) == (0.0, -math.inf)
    assert law.at((0,)).log_mass() == 0.0
    with pytest.raises(DistributionError, match="finite positive measure mass"):
        law.log_mass(1)
    independent = HostLaw(
        family="Independent",
        arguments={"base": raw, "reinterpreted_batch_ndims": 1},
    )
    with pytest.raises(DistributionError, match="finite positive measure mass"):
        HostLaw(family="Normalize", arguments={"base": independent}).log_mass()
    with pytest.raises(DistributionError, match="finite positive measure mass"):
        HostLaw(family="Normalize", arguments={"base": law.at((1,))}).log_mass()
    empty_product = law.with_(batch=(0,))
    assert empty_product.log_mass() == 0.0
    assert empty_product.log_mass(1) == ()
    assert empty_product.log_prob((), keep_batch=True) == ()
    assert empty_product.sample(random.Random(7)) == ()


def test_normalize_does_not_exponentiate_log_mass_to_check_positivity():
    atom = HostLaw(family="PointMass", arguments={"value": 3.0})
    tiny = HostLaw(
        family="Mixture",
        arguments={"weights": (1e-300,), "component": (atom,)},
        batch=(2,),
        ranks={"weights": 1, "component": 1},
    )
    independent = HostLaw(
        family="Independent",
        arguments={"base": tiny, "reinterpreted_batch_ndims": 1},
    )
    assert independent.log_mass() == pytest.approx(2.0 * math.log(1e-300))
    assert math.exp(independent.log_mass()) == 0.0
    law = HostLaw(family="Normalize", arguments={"base": independent})
    assert law.log_mass() == 0.0
    assert law.log_prob((3.0, 3.0)) == 0.0
    assert law.sample(random.Random(7)) == (3.0, 3.0)
