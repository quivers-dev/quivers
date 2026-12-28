"""Relaxed laws are drawn and summarized at their own probability.

Each law is built from a probability far below the resolution of its dtype.
The expected quantiles, moments and medians come from the laws' formulas in
60-digit arithmetic.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

import pytest
import torch
from mpmath import mp

from quivers.continuous._relaxed_laws import (
    ContinuousBernoulli,
    RelaxedBernoulli,
    RelaxedOneHotCategorical,
)
from quivers.qiec.reference_families import SAMPLERS

_LADDER = (1e-300, 1e-20, 1e-8, 0.5, 1.0 - 1e-8, 1.0 - 2.0**-53)
_LOGITS = (-400.0, -40.0, -2.0, -0.09, -1e-7, 0.0, 1e-7, 0.09, 0.11, 2.0, 40.0, 400.0)


@pytest.mark.parametrize("logit", _LOGITS)
def test_the_continuous_bernoulli_summaries_are_the_formulas(logit: float) -> None:
    law = ContinuousBernoulli(logits=torch.tensor(logit, dtype=torch.float64))
    with mp.workdps(60):
        # The formulas' limits at zero are finite; a tiny logit reaches them.
        slope = mp.mpf(logit) if logit else mp.mpf(10) ** -20
        point = mp.mpf(0.3)
        below = float(mp.expm1(slope * point) / mp.expm1(slope))
        quantile = float(mp.log1p(point * mp.expm1(slope)) / slope)
        mean = 1 / (1 - mp.exp(-slope)) - 1 / slope
        variance = float(1 / slope**2 - 1 / (4 * mp.sinh(slope / 2) ** 2))
        constant = mp.log(slope / mp.tanh(slope / 2))
        entropy = float(
            mean * mp.log1p(mp.exp(-slope))
            + (1 - mean) * mp.log1p(mp.exp(slope))
            - constant
        )
    at = torch.tensor(0.3, dtype=torch.float64)
    assert float(law.cdf(at)) == pytest.approx(below, rel=1e-13, abs=1e-15)
    assert float(law.icdf(at)) == pytest.approx(quantile, rel=1e-13)
    assert float(law.mean) == pytest.approx(float(mean), rel=1e-13)
    assert float(law.variance) == pytest.approx(variance, rel=1e-12)
    assert float(law.entropy()) == pytest.approx(entropy, rel=1e-12, abs=1e-13)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_draws_of_a_tiny_probability_follow_its_law(dtype: torch.dtype) -> None:
    """The median of the draws is the law's, not the one of a moved probability."""
    probs, count = 1e-30, 20001
    logit = math.log(probs)
    torch.manual_seed(3)
    given = torch.tensor(probs, dtype=dtype)
    half = torch.tensor(0.5, dtype=dtype)

    continuous = ContinuousBernoulli(probs=given).sample((count,)).median()
    assert float(continuous) == pytest.approx(
        math.log1p(0.5 * math.expm1(logit)) / logit, rel=0.05
    )

    # The median of the logistic noise is zero, so the median draw's log-odds
    # are the probability's over the temperature.
    relaxed = RelaxedBernoulli(half * 4, probs=given).sample((count,)).median()
    assert math.log(float(relaxed)) == pytest.approx(logit / 2.0, abs=0.05)

    row = torch.stack((given, 1.0 - given))
    drawn = RelaxedOneHotCategorical(half * 4, probs=row).sample((count,))
    ratio = (drawn[:, 0] / drawn[:, 1]).median()
    assert math.log(float(ratio)) == pytest.approx(logit / 2.0, abs=0.05)


def test_an_expanded_law_draws_and_scores_as_its_source() -> None:
    temperature = torch.tensor(0.5, dtype=torch.float64)
    given = torch.tensor([1e-30, 0.4], dtype=torch.float64)
    row = torch.tensor([1e-30, 1.0], dtype=torch.float64)
    point = torch.tensor([0.3, 0.7], dtype=torch.float64)
    for law, shape in (
        (ContinuousBernoulli(probs=given), (3, 2)),
        (RelaxedBernoulli(temperature, probs=given), (3, 2)),
        (RelaxedOneHotCategorical(temperature, probs=row), (3,)),
    ):
        expanded = law.expand(torch.Size(shape))
        assert expanded.batch_shape == torch.Size(shape)
        assert expanded.sample().shape == torch.Size((3, 2))
        assert torch.equal(
            expanded.log_prob(point.expand(3, 2)), law.log_prob(point).expand(shape)
        )


def _relaxed_mean(probs: float, temperature: float) -> float:
    """The mean of a relaxed Bernoulli law, integrated over its noise."""
    with mp.workdps(40):
        odds = mp.log(mp.mpf(probs)) - mp.log1p(-mp.mpf(probs))
        total = mp.quad(
            lambda noise: (
                mp.sech(noise / 2) ** 2
                / 4
                / (1 + mp.exp(-(odds + noise) / temperature))
            ),
            mp.linspace(-80, 80, 33),
        )
        return float(total)


def _agrees(draws: Sequence[float], expected: float) -> bool:
    """Whether a sample mean lies within five standard errors of a mean."""
    count = len(draws)
    mean = math.fsum(draws) / count
    spread = math.sqrt(math.fsum((x - mean) ** 2 for x in draws) / (count - 1))
    return abs(mean - expected) <= 5.0 * spread / math.sqrt(count)


@pytest.mark.parametrize("probs", _LADDER)
def test_draws_stay_inside_and_have_the_mean_of_the_law(probs: float) -> None:
    """Both runtimes, at a temperature whose draws have a small variance."""
    count, temperature = 20000, 4.0
    given = torch.tensor(probs, dtype=torch.float64)
    heat = torch.tensor(temperature, dtype=torch.float64)
    torch.manual_seed(11)
    rng = random.Random(11)
    with mp.workdps(60):
        odds = mp.log(mp.mpf(probs)) - mp.log1p(-mp.mpf(probs))
        mean = float(1 / (1 - mp.exp(-odds)) - 1 / odds) if odds else 0.5
    laws = {
        "ContinuousBernoulli": ({"probs": probs}, ContinuousBernoulli(given), mean),
        "RelaxedBernoulli": (
            {"temperature": temperature, "probs": probs},
            RelaxedBernoulli(heat, given),
            _relaxed_mean(probs, temperature),
        ),
    }
    for family, (arguments, law, expected) in laws.items():
        compiled: list[float] = law.sample((count,)).tolist()
        machine: list[float] = []
        for _ in range(count):
            value = SAMPLERS[family](arguments, rng)
            assert isinstance(value, float)
            machine.append(value)
        for drawn in (compiled, machine):
            assert all(0.0 < x < 1.0 for x in drawn)
            assert _agrees(drawn, expected), family


@pytest.mark.parametrize("probs", _LADDER)
def test_a_draw_too_near_an_end_is_the_nearest_number_inside(probs: float) -> None:
    """At a low temperature nearly every draw rounds to an end."""
    given = torch.tensor(probs, dtype=torch.float64)
    heat = torch.tensor(0.01, dtype=torch.float64)
    pair = torch.stack((given, 1.0 - given))
    torch.manual_seed(5)
    rng = random.Random(5)
    drawn = RelaxedBernoulli(heat, given).sample((500,))
    assert bool(((drawn > 0.0) & (drawn < 1.0)).all())
    assert bool((RelaxedOneHotCategorical(heat, pair).sample((500,)) > 0.0).all())
    arguments = {"temperature": 0.01, "probs": probs}
    for _ in range(500):
        value = SAMPLERS["RelaxedBernoulli"](arguments, rng)
        assert isinstance(value, float) and 0.0 < value < 1.0
        point = SAMPLERS["RelaxedOneHotCategorical"](
            {"temperature": 0.01, "probs": tuple(pair.tolist())}, rng
        )
        assert isinstance(point, tuple) and min(point) > 0.0
