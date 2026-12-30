"""Parity of distribution families declared in QVR.

- ``declared_family_density``: 10^5 rows observed under a normal family
  written as a ``distribution`` declaration, with a latent scale, against
  ``torch.distributions.Normal`` and ``HalfNormal`` written directly;
- ``declared_series_density``: a 10^4-sample conditional ARMA(2, 1) series
  declared in QVR, scored by ``lfilter``, against the same filter written
  with ``scipy.signal.lfilter`` and a normal density.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch.distributions import HalfNormal, Normal

from tests.benchmarks.parity.harness import (
    Inputs,
    ParityRecorder,
    Tolerance,
    compiled_program,
    real,
)

pytestmark = pytest.mark.perf

ROWS = 100_000
SEED = 306

_VALUES = Tolerance(rtol=1e-10, atol=1e-8)
_GRADIENTS = Tolerance(rtol=1e-8, atol=1e-8)

_SHIFTED = """
instance random : Random

distribution Shifted(loc : Real, scale : Real) [scale=positive] : Real
    define log_density(y : Real) : Real !{} =
        let z = (y - loc) / scale
        return -0.5 * z * z - log(scale) - 0.9189385332046727
    define sample() : Real !{random} =
        let e <- perform random.sample[Real](site("e"), Normal(loc=0.0, scale=1.0))
        return loc + scale * e
"""


def _generator() -> torch.Generator:
    return torch.Generator().manual_seed(SEED)


def _normal(generator: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=generator, dtype=torch.float64)


def test_declared_family_density(parity: ParityRecorder) -> None:
    program = compiled_program(
        _SHIFTED
        + f"""
object Row : FinSet {ROWS}
object One : FinSet 1

program density(m : Real[Fin Row]) : One -> Real 1
    let s <- sample HalfNormal(scale=1.0)
    observe w : Row <- Shifted(loc=m, scale=s)
    return w

export density
"""
    )
    generator = _generator()
    inputs = {
        "m": _normal(generator, ROWS),
        "w": _normal(generator, ROWS),
        "s": torch.tensor(1.3, dtype=torch.float64),
    }

    def reference(values: Inputs) -> torch.Tensor:
        prior = HalfNormal(real(1.0), validate_args=False).log_prob(values["s"])
        rows = Normal(values["m"], values["s"], validate_args=False)
        return (prior + rows.log_prob(values["w"]).sum()).reshape(1)

    run = torch.zeros(1, 1)
    parity.check(
        "declared_family_density",
        qvr=lambda values: program.log_joint(run, dict(values)),
        reference=reference,
        inputs=inputs,
        sizes=f"{ROWS} rows, float64",
        tolerance=_VALUES,
        differentiate=("m", "s"),
        gradient_tolerance=_GRADIENTS,
    )


def test_declared_series_density(parity: ParityRecorder) -> None:
    length = 10_000
    program = compiled_program(
        f"""
instance random : Random

define innovation(s : Real) : Real !{{random}} =
    let e <- perform random.sample[Real](site("e"), Normal(loc=0.0, scale=s))
    return e

distribution Arma[n : Nat](loc : Real[Fin n], ar : Real[Fin 2], ma : Real[Fin 1], scale : Real) [scale=positive] : Real[Fin n]
    define log_density(y : Real[Fin n]) : Real !{{}} =
        let eps = lfilter(concat([1.0], 0.0 - ar), concat([1.0], ma), y - loc)
        let z = eps / scale
        return 0.0 - sum(0.5 * z * z + log(scale) + 0.9189385332046727)
    define sample() : Real[Fin n] !{{random}} =
        let eps <- traverse(loc, m -> innovation(scale))
        return loc + lfilter(concat([1.0], ma), concat([1.0], 0.0 - ar), eps)

object One : FinSet 1

program density(m : Real[Fin {length}], a : Real[Fin 2], b : Real[Fin 1]) : One -> Real 1
    observe w <- Arma(loc=m, ar=a, ma=b, scale=0.9)
    return w

export density
"""
    )
    generator = _generator()
    inputs = {
        "m": _normal(generator, length),
        "w": _normal(generator, length),
        "a": torch.tensor([0.5, -0.2], dtype=torch.float64),
        "b": torch.tensor([0.3], dtype=torch.float64),
    }

    def reference(values: Inputs) -> torch.Tensor:
        # The innovations solve the ARMA recursion: an IIR filter with
        # numerator 1 - a1 z^-1 - a2 z^-2 and denominator 1 + b1 z^-1.
        residual = values["w"] - values["m"]
        a, b = values["a"], values["b"]
        previous = residual.new_zeros(())
        eps = []
        for t in range(length):
            value = residual[t]
            if t >= 1:
                value = value - a[0] * residual[t - 1] - b[0] * previous
            if t >= 2:
                value = value - a[1] * residual[t - 2]
            eps.append(value)
            previous = value
        z = torch.stack(eps) / 0.9
        return (
            -(0.5 * z * z).sum()
            - length * (math.log(0.9) + 0.5 * math.log(2 * math.pi))
        ).reshape(1)

    run = torch.zeros(1, 1)
    parity.check(
        "declared_series_density",
        qvr=lambda values: program.log_joint(run, dict(values)),
        reference=reference,
        inputs=inputs,
        sizes=f"{length} samples, ARMA(2, 1), float64",
        tolerance=_VALUES,
        differentiate=("m", "a", "b"),
        gradient_tolerance=_GRADIENTS,
    )
