"""Parity of the dense linear-algebra builtins at whole-head sensor sizes.

Each case is a program over 306 channels (the channel count of a whole-head
MEG array) or a batch of 64 x 64 matrices, scored by ``log_joint``, against
the same computation written with ``torch.linalg``:

- ``whitening``: 200 rows whitened by the Cholesky factor of a covariance,
  through ``cholesky`` and ``triangular_solve``;
- ``minimum_norm_inverse``: a 306 x 500 gain matrix inverted by ``pinv``
  with an explicit tolerance and applied to one measurement;
- ``generalized_least_squares``: twenty regression coefficients under a
  306 x 306 noise covariance, through ``cholesky_solve`` and ``solve``;
- ``batched_expm``: the traces of the exponentials of 64 matrices of size
  64 x 64;
- ``spd_solve``, ``spd_eigh`` and ``spd_logdet``: ``solve``, ``eigh`` and
  ``logdet_pd`` of one 306 x 306 positive-definite matrix.

Tolerances follow from conditioning: the covariances have condition numbers
below 1e2 and the gain matrix's retained singular values span less than
1e3, so values agree to about 1e-10 relative and their gradients to 1e-8.
"""

from __future__ import annotations

import pytest
import torch
from torch.distributions import HalfNormal, Normal

from quivers.continuous.programs import MonadicProgram
from tests.benchmarks.parity.harness import (
    Computation,
    Inputs,
    ParityRecorder,
    Tolerance,
    compiled_program,
)

pytestmark = pytest.mark.perf

CHANNELS = 306
ROWS = 200
SOURCES = 500
PREDICTORS = 20
BATCH = 64
SIZE = 64
RTOL = 1e-10
SEED = 306

_VALUES = Tolerance(rtol=1e-10, atol=1e-8)
_GRADIENTS = Tolerance(rtol=1e-8, atol=1e-8)


def _generator() -> torch.Generator:
    return torch.Generator().manual_seed(SEED)


def _spd(size: int, generator: torch.Generator) -> torch.Tensor:
    square = torch.randn(size, size, generator=generator, dtype=torch.float64)
    return square @ square.T / size + torch.eye(size, dtype=torch.float64)


def _scale_prior(inputs: Inputs) -> torch.Tensor:
    return HalfNormal(torch.tensor(1.0, dtype=torch.float64)).log_prob(inputs["s"])


def _program(body: str, parameters: str, observed: str) -> MonadicProgram:
    return compiled_program(
        f"""
object Channel : FinSet {CHANNELS}
object Row : FinSet {ROWS}
object Source : FinSet {SOURCES}
object Predictor : FinSet {PREDICTORS}
object Batch : FinSet {BATCH}
object Matrix : FinSet {SIZE}
object One : FinSet 1

program density({parameters}) : One -> Real 1
    let s <- sample HalfNormal(scale=1.0)
{body}
    observe w : {observed} <- Normal(loc=m, scale=s)
    return w

export density
"""
    )


def _check(
    parity: ParityRecorder,
    program: MonadicProgram,
    case: str,
    reference: Computation,
    inputs: dict[str, torch.Tensor],
    sizes: str,
    differentiate: tuple[str, ...],
) -> None:
    run = torch.zeros(1, 1)
    parity.check(
        case,
        qvr=lambda values: program.log_joint(run, dict(values)),
        reference=reference,
        inputs=inputs,
        sizes=sizes,
        tolerance=_VALUES,
        differentiate=differentiate,
        gradient_tolerance=_GRADIENTS,
    )


def test_whitening(parity: ParityRecorder) -> None:
    program = _program(
        """    let lower = cholesky(covariance)
    let z = triangular_solve(lower, transpose(x), lower=true)
    let m = sum(z * z)""",
        "covariance : Real[Fin Channel, Fin Channel], x : Real[Fin Row, Fin Channel]",
        "Channel",
    )
    generator = _generator()
    inputs = {
        "covariance": _spd(CHANNELS, generator),
        "x": torch.randn(ROWS, CHANNELS, generator=generator, dtype=torch.float64),
        "s": torch.tensor(1.5, dtype=torch.float64),
        "w": torch.randn(CHANNELS, generator=generator, dtype=torch.float64),
    }

    def reference(values: Inputs) -> torch.Tensor:
        lower = torch.linalg.cholesky(values["covariance"])
        z = torch.linalg.solve_triangular(lower, values["x"].T, upper=False)
        mean = (z * z).sum(-1)
        return (
            _scale_prior(values) + Normal(mean, values["s"]).log_prob(values["w"]).sum()
        ).reshape(1)

    _check(
        parity,
        program,
        "whitening",
        reference,
        inputs,
        f"{CHANNELS} channels, {ROWS} rows, float64",
        ("covariance", "x", "s"),
    )


def test_minimum_norm_inverse(parity: ParityRecorder) -> None:
    program = _program(
        f"""    let m = matmul(pinv(gain, {RTOL}), x)""",
        "gain : Real[Fin Channel, Fin Source], x : Real[Fin Channel]",
        "Source",
    )
    generator = _generator()
    inputs = {
        "gain": torch.randn(
            CHANNELS, SOURCES, generator=generator, dtype=torch.float64
        ),
        "x": torch.randn(CHANNELS, generator=generator, dtype=torch.float64),
        "s": torch.tensor(1.5, dtype=torch.float64),
        "w": torch.randn(SOURCES, generator=generator, dtype=torch.float64) * 0.01,
    }

    def reference(values: Inputs) -> torch.Tensor:
        inverse = torch.linalg.pinv(values["gain"], rtol=RTOL)
        mean = inverse @ values["x"]
        return (
            _scale_prior(values) + Normal(mean, values["s"]).log_prob(values["w"]).sum()
        ).reshape(1)

    _check(
        parity,
        program,
        "minimum_norm_inverse",
        reference,
        inputs,
        f"{CHANNELS} channels, {SOURCES} sources, float64",
        ("gain", "x", "s"),
    )


def test_generalized_least_squares(parity: ParityRecorder) -> None:
    program = _program(
        """    let lower = cholesky(noise)
    let whitened_design = cholesky_solve(lower, design)
    let whitened_data = cholesky_solve(lower, y)
    let normal_matrix = matmul(transpose(design), whitened_design)
    let m = solve(normal_matrix, matmul(transpose(design), whitened_data))""",
        "noise : Real[Fin Channel, Fin Channel], design : Real[Fin Channel, Fin Predictor], "
        "y : Real[Fin Channel]",
        "Predictor",
    )
    generator = _generator()
    inputs = {
        "noise": _spd(CHANNELS, generator),
        "design": torch.randn(
            CHANNELS, PREDICTORS, generator=generator, dtype=torch.float64
        ),
        "y": torch.randn(CHANNELS, generator=generator, dtype=torch.float64),
        "s": torch.tensor(1.5, dtype=torch.float64),
        "w": torch.randn(PREDICTORS, generator=generator, dtype=torch.float64),
    }

    def reference(values: Inputs) -> torch.Tensor:
        lower = torch.linalg.cholesky(values["noise"])
        design = values["design"]
        whitened_design = torch.cholesky_solve(design, lower)
        whitened_data = torch.cholesky_solve(values["y"].unsqueeze(-1), lower)[:, 0]
        mean = torch.linalg.solve(design.T @ whitened_design, design.T @ whitened_data)
        return (
            _scale_prior(values) + Normal(mean, values["s"]).log_prob(values["w"]).sum()
        ).reshape(1)

    _check(
        parity,
        program,
        "generalized_least_squares",
        reference,
        inputs,
        f"{CHANNELS} channels, {PREDICTORS} predictors, float64",
        ("noise", "design", "y", "s"),
    )


def test_batched_expm(parity: ParityRecorder) -> None:
    program = _program(
        """    let m = trace(expm(a))""",
        "a : Real[Fin Batch, Fin Matrix, Fin Matrix]",
        "Batch",
    )
    generator = _generator()
    inputs = {
        "a": torch.randn(BATCH, SIZE, SIZE, generator=generator, dtype=torch.float64)
        / SIZE**0.5,
        "s": torch.tensor(1.5, dtype=torch.float64),
        "w": torch.randn(BATCH, generator=generator, dtype=torch.float64),
    }

    def reference(values: Inputs) -> torch.Tensor:
        mean = torch.linalg.matrix_exp(values["a"]).diagonal(dim1=-2, dim2=-1).sum(-1)
        return (
            _scale_prior(values) + Normal(mean, values["s"]).log_prob(values["w"]).sum()
        ).reshape(1)

    _check(
        parity,
        program,
        "batched_expm",
        reference,
        inputs,
        f"{BATCH} matrices of {SIZE} x {SIZE}, float64",
        ("a", "s"),
    )


def test_spd_solve(parity: ParityRecorder) -> None:
    program = _program(
        """    let m = solve(a, b)""",
        "a : Real[Fin Channel, Fin Channel], b : Real[Fin Channel]",
        "Channel",
    )
    generator = _generator()
    inputs = {
        "a": _spd(CHANNELS, generator),
        "b": torch.randn(CHANNELS, generator=generator, dtype=torch.float64),
        "s": torch.tensor(1.5, dtype=torch.float64),
        "w": torch.randn(CHANNELS, generator=generator, dtype=torch.float64),
    }

    def reference(values: Inputs) -> torch.Tensor:
        mean = torch.linalg.solve(values["a"], values["b"])
        return (
            _scale_prior(values) + Normal(mean, values["s"]).log_prob(values["w"]).sum()
        ).reshape(1)

    _check(
        parity,
        program,
        "spd_solve",
        reference,
        inputs,
        f"{CHANNELS} x {CHANNELS}, float64",
        ("a", "b", "s"),
    )


def test_spd_eigh(parity: ParityRecorder) -> None:
    program = _program(
        """    let decomposition = eigh(a)
    let m = decomposition.values""",
        "a : Real[Fin Channel, Fin Channel]",
        "Channel",
    )
    generator = _generator()
    inputs = {
        "a": _spd(CHANNELS, generator),
        "s": torch.tensor(1.5, dtype=torch.float64),
        "w": torch.randn(CHANNELS, generator=generator, dtype=torch.float64),
    }

    def reference(values: Inputs) -> torch.Tensor:
        # The program computes the eigenvectors too, so the reference does.
        mean, _ = torch.linalg.eigh(values["a"])
        return (
            _scale_prior(values) + Normal(mean, values["s"]).log_prob(values["w"]).sum()
        ).reshape(1)

    _check(
        parity,
        program,
        "spd_eigh",
        reference,
        inputs,
        f"{CHANNELS} x {CHANNELS}, float64",
        ("a", "s"),
    )


def test_spd_logdet(parity: ParityRecorder) -> None:
    program = _program(
        """    let m = logdet_pd(a)""",
        "a : Real[Fin Channel, Fin Channel]",
        "Channel",
    )
    generator = _generator()
    inputs = {
        "a": _spd(CHANNELS, generator),
        "s": torch.tensor(1.5, dtype=torch.float64),
        "w": torch.randn(CHANNELS, generator=generator, dtype=torch.float64) + 100.0,
    }

    def reference(values: Inputs) -> torch.Tensor:
        lower = torch.linalg.cholesky(values["a"])
        mean = 2 * torch.log(torch.diagonal(lower)).sum()
        return (
            _scale_prior(values) + Normal(mean, values["s"]).log_prob(values["w"]).sum()
        ).reshape(1)

    _check(
        parity,
        program,
        "spd_logdet",
        reference,
        inputs,
        f"{CHANNELS} x {CHANNELS}, float64",
        ("a", "s"),
    )
