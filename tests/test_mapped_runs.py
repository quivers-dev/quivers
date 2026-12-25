"""Independent runs of one computation, mapped over positions.

`quivers._positions.map_runs` runs a function of one position at many,
each position an independent run, and `quivers.effects.interpreter`
runs every call of more than one run of a program through it. The tests
state what the mapping guarantees: every draw is independent across the
positions, an in-place draw fills a tensor per position and refuses a
read of the tensor it was asked to fill, an operation with no meaning
per position refuses, a check refuses the run that fails it, and a
handler on the stack keeps no tensor of the mapping.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch._C._functorch import is_batchedtensor

from quivers._positions import (
    PositionLayoutError,
    RefusedRunError,
    UnreadRefusalError,
    map_runs,
)
from quivers.continuous._com_poisson import COMPoisson
from quivers.continuous._multinomial import DirichletMultinomial, Multinomial
from quivers.continuous._zero_inflated_count import ZeroInflatedNegativeBinomial
from quivers.continuous._zip_hurdle import HurdlePoisson
from quivers.dsl import loads
from quivers.continuous.programs import MonadicProgram
from quivers.inference.trace import trace

_PROGRAM = """
object Row : FinSet 5
object Values : Real 1

program model : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    let s <- sample LogNormal(loc=0.0, scale=0.3)
    let twice = mu + mu
    observe y : Row <- Normal(loc=mu, scale=s)
    return twice
export model
"""


def _program() -> MonadicProgram:
    """The program the run tests use.

    Returns
    -------
    MonadicProgram
        A program with two latent draws, a deterministic binding, and an
        observed site.
    """
    program = loads(_PROGRAM).morphism
    assert isinstance(program, MonadicProgram)
    return program


def _uncorrelated(draws: torch.Tensor) -> float:
    """The correlation of consecutive positions' draws.

    Parameters
    ----------
    draws : torch.Tensor
        One draw per position.

    Returns
    -------
    float
        The sample correlation of each draw with the next.
    """
    flat = draws.reshape(draws.shape[0], -1)[:, 0]
    return float(torch.corrcoef(torch.stack([flat[:-1], flat[1:]]))[0, 1])


@pytest.mark.parametrize(
    "drawn",
    [
        pytest.param(lambda loc: loc + torch.randn(()), id="randn"),
        pytest.param(
            lambda loc: torch.distributions.Normal(loc, 1.0).rsample(), id="normal"
        ),
        pytest.param(lambda loc: loc + torch.empty(()).normal_(), id="in-place-fill"),
        pytest.param(
            lambda loc: (
                loc
                + torch.distributions.Dirichlet(torch.ones(3)).rsample()[0] * 3.0
                - 1.0
            ),
            id="dirichlet",
        ),
    ],
)
def test_every_position_draws_independently(
    drawn: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    """Draws at many positions are distinct, uncorrelated, and unbiased."""
    torch.manual_seed(0)
    count = 20000
    draws = map_runs(drawn, torch.zeros(count))
    assert isinstance(draws, torch.Tensor)
    assert draws.shape == (count,)
    assert not is_batchedtensor(draws)
    # Single-precision draws collide by chance only a handful of times.
    assert int(torch.unique(draws).numel()) > count - 20
    assert abs(_uncorrelated(draws)) < 0.04
    assert abs(float(draws.mean())) < 0.05


_FAMILIES = [
    pytest.param(
        lambda shift: COMPoisson(rate=2.0 + shift, dispersion=1.3), id="com-poisson"
    ),
    pytest.param(
        lambda shift: ZeroInflatedNegativeBinomial(
            0.2 + shift, torch.tensor(3.0), torch.tensor(0.4)
        ),
        id="zero-inflated-negative-binomial",
    ),
    pytest.param(
        lambda shift: HurdlePoisson(0.3 + shift, torch.tensor(2.5)),
        id="hurdle-poisson",
    ),
    pytest.param(
        lambda shift: Multinomial(5, probs=torch.tensor([0.2, 0.3, 0.5]) + shift),
        id="multinomial",
    ),
    pytest.param(
        lambda shift: DirichletMultinomial(5, torch.tensor([1.0, 2.0, 3.0]) + shift),
        id="dirichlet-multinomial",
    ),
]


@pytest.mark.parametrize("family", _FAMILIES)
def test_rejection_and_masked_samplers_draw_independently_per_position(
    family: Callable[[torch.Tensor], torch.distributions.Distribution],
) -> None:
    """Samplers with value-dependent steps draw each position's own value.

    The parameter carries the position axis, so the sampler is drawn once
    beneath the mapping; its draws must be independent across positions
    and follow the law the unmapped sampler draws.
    """
    torch.manual_seed(3)
    count = 20000
    draws = map_runs(
        lambda position: family(position).sample().to(torch.float64),
        torch.zeros(count),
    )
    assert isinstance(draws, torch.Tensor)
    assert not is_batchedtensor(draws)
    reference = family(torch.zeros(())).sample(torch.Size((count,))).to(torch.float64)
    assert draws.shape == reference.shape
    assert abs(_uncorrelated(draws)) < 0.04
    mean, spread = reference.mean(0), reference.std(0)
    bound = 6 * spread / count**0.5 + 1e-9
    assert bool(((draws.mean(0) - mean).abs() <= bound).all())
    assert bool(((draws.std(0) - spread).abs() <= 0.05 * spread + 1e-9).all())


@pytest.mark.parametrize("family", _FAMILIES)
def test_a_shared_sampler_draws_each_position_its_own_value(
    family: Callable[[torch.Tensor], torch.distributions.Distribution],
) -> None:
    """A distribution no position varies still draws per position."""
    torch.manual_seed(5)
    count = 20000
    shared = family(torch.zeros(()))
    draws = map_runs(
        lambda position: position + shared.sample().to(torch.float64),
        torch.zeros(count, dtype=torch.float64),
    )
    assert isinstance(draws, torch.Tensor)
    assert abs(_uncorrelated(draws)) < 0.04
    reference = shared.sample(torch.Size((count,))).to(torch.float64)
    bound = 6 * reference.std(0) / count**0.5 + 1e-9
    assert bool(((draws.mean(0) - reference.mean(0)).abs() <= bound).all())


@pytest.mark.parametrize("scale_dtype", [torch.float32, torch.float64])
@torch.no_grad()
def test_mapped_normal_retains_the_stock_draw_and_rng(
    scale_dtype: torch.dtype,
) -> None:
    """A mapped draw agrees exactly with the stock Normal over its parameters."""
    location = torch.arange(24, dtype=torch.float32).reshape(4, 6).T
    location[0, 0] = -torch.inf
    location[2, 2] = torch.inf
    scale = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=scale_dtype)
    shape = torch.Size([2])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        expected = torch.distributions.Normal(location, scale).rsample(shape)
        expected_rng = torch.get_rng_state()
        torch.manual_seed(2026)
        actual = map_runs(
            lambda row: torch.distributions.Normal(row, scale).rsample(shape),
            location,
        )
        assert torch.equal(torch.get_rng_state(), expected_rng)
    torch.testing.assert_close(actual, expected.movedim(1, 0), rtol=0, atol=0)


def test_an_in_place_draw_refuses_a_read_of_the_tensor_it_filled() -> None:
    """The tensor an in-place draw was asked to fill holds no position's draw."""

    def reread(loc: torch.Tensor) -> torch.Tensor:
        buffer = torch.empty(())
        buffer.normal_()
        return loc + buffer

    with pytest.raises(PositionLayoutError, match="in-place draw"):
        map_runs(reread, torch.zeros(4))


def test_an_in_place_draw_returns_one_fill_per_position() -> None:
    """The value an in-place draw returns differs at every position."""
    filled = map_runs(lambda loc: loc + torch.empty(2).uniform_(), torch.zeros(500))
    assert isinstance(filled, torch.Tensor)
    assert filled.shape == (500, 2)
    assert bool(((filled >= 0) & (filled < 1)).all())
    assert int(torch.unique(filled).numel()) == filled.numel()


def test_a_reduction_over_the_positions_refuses() -> None:
    """An answer reduced over every position is no run's own."""
    with pytest.raises(UnreadRefusalError, match="every position"):
        map_runs(lambda z: z * torch._is_all_true(z > 0), torch.tensor([1.0, -1.0]))


def test_a_write_of_positions_into_a_shared_buffer_refuses() -> None:
    """A buffer allocated once cannot hold a value of every position."""

    def write(z: torch.Tensor) -> torch.Tensor:
        buffer = torch.zeros(())
        buffer.copy_(z)
        return buffer

    with pytest.raises(RuntimeError, match="vmap"):
        map_runs(write, torch.tensor([1.0, 2.0]))


def test_a_check_refuses_the_run_that_fails_it() -> None:
    """A run whose values fail its family's check is reported by position."""

    def score(scale: torch.Tensor) -> torch.Tensor:
        return torch.distributions.Normal(0.0, scale, validate_args=True).log_prob(
            torch.zeros(())
        )

    with pytest.raises(RefusedRunError, match="position 2 of 3"):
        map_runs(score, torch.tensor([1.0, 2.0, -1.0]))


def test_runs_of_a_program_are_independent() -> None:
    """A program's runs draw independently and keep the family's moments."""
    torch.manual_seed(0)
    output = _program().rsample(torch.zeros(20000, 1))
    assert output.shape == (20000, 1)
    assert abs(float(output.mean())) < 0.05
    assert abs(float(output.std()) - 2.0) < 0.05
    assert abs(_uncorrelated(output)) < 0.04


def test_a_trace_handler_keeps_no_mapped_tensor() -> None:
    """A trace of many runs holds plain tensors, the run axis leading."""
    runs = 6
    record = trace(_program(), torch.zeros(runs, 1))
    for site in record.sites.values():
        assert isinstance(site.value, torch.Tensor)
        assert not is_batchedtensor(site.value)
        assert not is_batchedtensor(site.log_prob)
        assert site.value.shape[0] == runs
        assert site.log_prob.shape == (runs,)
        if site.sampleable is not None:
            assert not is_batchedtensor(site.sampleable.input)
    assert record.log_joint is not None
    assert record.log_joint.shape == (runs,)
    assert not is_batchedtensor(record.log_joint)


def test_runs_given_values_score_as_runs_made_alone() -> None:
    """Each mapped run's densities equal those of the run made by itself."""
    torch.manual_seed(1)
    runs = 3
    values = {
        "mu": torch.randn(runs, 1),
        "s": torch.rand(runs, 1) + 0.5,
        "y": torch.randn(runs, 5),
    }
    program = _program()
    together = trace(program, torch.zeros(runs, 1), observations=values)
    for index in range(runs):
        alone = trace(
            program,
            torch.zeros(1, 1),
            observations={
                name: value[index : index + 1] for name, value in values.items()
            },
        )
        for name, site in alone.sites.items():
            torch.testing.assert_close(
                together.sites[name].log_prob[index], site.log_prob[0]
            )
            torch.testing.assert_close(
                together.sites[name].value[index].reshape(-1), site.value.reshape(-1)
            )


def test_a_run_outside_its_support_is_refused() -> None:
    """A run given a scale outside the family's support refuses the call."""
    values = {"s": torch.tensor([[1.0], [-1.0]])}
    with pytest.raises(ValueError):
        trace(_program(), torch.zeros(2, 1), observations=values)
