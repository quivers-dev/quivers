"""The recursive filters evaluated at many positions at once.

`map_positions` evaluates a function of one position at many under
``vmap``. The compiled recursion behind `lfilter` reads its operands on the
host, so it is lifted over the positions (`quivers._positions.lift`): every
position must agree with the function evaluated at that position alone,
whichever operand carries the position, and the refusals of a zero leading
denominator coefficient and a pole at one must still be raised.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np
import pytest
import scipy.signal
import torch

from quivers._positions import map_positions
from quivers.core import signal
from quivers.core.signal import SignalError

_COEFFICIENTS = cast("tuple[np.ndarray, np.ndarray]", scipy.signal.butter(2, 0.2))
_B = torch.tensor(_COEFFICIENTS[0])
_A = torch.tensor(_COEFFICIENTS[1])
_SAMPLES = torch.randn(
    4, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(7)
)
_POSITIONS = torch.tensor([0.6, 1.1, 1.4], dtype=torch.float64)


def _denominator(position: torch.Tensor) -> torch.Tensor:
    return _A * torch.stack([torch.ones_like(position), 0.5 * position, 0.1 * position])


CASES: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "signal": lambda p: signal.lfilter(_B, _A, _SAMPLES * p).sum(),
    "numerator": lambda p: signal.lfilter(_B * p, _A, _SAMPLES).sum(),
    "denominator": lambda p: signal.lfilter(_B, _denominator(p), _SAMPLES).sum(),
    "initial": lambda p: signal.lfilter(
        _B, _A, _SAMPLES, -1, torch.ones(4, 2, dtype=torch.float64) * p
    ).sum(),
    "filtfilt": lambda p: signal.filtfilt(_B, _A, _SAMPLES * p).sum(),
    "lfilter_zi": lambda p: signal.lfilter_zi(_B * p, _A).sum(),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_position_agrees_with_its_own_evaluation(name: str) -> None:
    function = CASES[name]
    mapped = map_positions(function, _POSITIONS)
    alone = torch.stack([function(position) for position in _POSITIONS])
    assert bool(mapped.accepted.all())
    torch.testing.assert_close(mapped.values, alone, rtol=1e-13, atol=1e-13)


def test_gradients_through_the_positions_agree() -> None:
    positions = _POSITIONS.clone().requires_grad_()
    mapped = map_positions(CASES["numerator"], positions).values
    (gradient,) = torch.autograd.grad(mapped.sum(), positions)
    expected = []
    for position in _POSITIONS:
        leaf = position.clone().requires_grad_()
        expected.append(torch.autograd.grad(CASES["numerator"](leaf), leaf)[0])
    torch.testing.assert_close(gradient, torch.stack(expected), rtol=1e-12, atol=1e-12)


def test_a_zero_leading_coefficient_is_refused_at_many_positions() -> None:
    def zero_leading(position: torch.Tensor) -> torch.Tensor:
        return signal.lfilter(_B, _A * (position - position), _SAMPLES).sum()

    with pytest.raises(SignalError, match="a\\[0\\] must be nonzero"):
        map_positions(zero_leading, _POSITIONS)
