"""Parity of tensor-kernel and builtin application at the designs' sizes.

The sizes are those of whole-head recordings: 306 channels, 10^4 samples per
channel, 10^5-sample single channels, a 64-dimensional state observed through
306 channels, and a 10^4-node sparse precision (a 100 x 100 grid Laplacian).
Each case is a program with one kernel family in a ``let``, a scale drawn
from a half-normal, and an observation of the ``let``'s value under a normal,
scored by ``log_joint`` against the same computation written as direct
PyTorch (or, for the sparse family, SciPy) calls. Dense linear algebra, the
spectral and filtering kernels, and the other axis kernels at these sizes are
in ``test_dense_linalg.py``, ``test_spectral.py`` and ``test_axis_kernels.py``.

- ``realistic_cumsum_axis``: running sums along time of 306 x 10^4;
- ``realistic_logsumexp_axis``: ``logsumexp`` over the channels of 306 x 10^4;
- ``realistic_sort``: 10^5 samples sorted in descending order;
- ``realistic_kalman_update``: one update of a 64-dimensional state on 306
  observations;
- ``realistic_sparse_solve``: a 10^4 x 10^4 grid Laplacian system;
- ``realistic_pointwise``: a chain of pointwise builtins over 10^5 samples;
- ``realistic_gammainc`` and ``realistic_betainc``: the regularized
  incomplete gamma and beta functions at 10^5 points, against
  ``torch.special.gammainc`` and SciPy's ``betainc``, differentiated in the
  integration limit.

Tolerances follow from conditioning: the covariances and the shifted grid
Laplacian have condition numbers below 1e2, so values agree to about 1e-10
relative and gradients to 1e-8; the running sums accumulate rounding over 10^4
terms, which the pinned 1e-9 relative tolerance covers.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
import scipy.sparse
import scipy.sparse.linalg
import torch
from torch.distributions import HalfNormal, Normal

from quivers.continuous.programs import MonadicProgram
from tests.benchmarks.parity._special_references import (
    BetaInc,
    GammaInc,
    beta_inputs,
    gamma_inputs,
)
from tests.benchmarks.parity.harness import (
    Computation,
    Inputs,
    ParityRecorder,
    Tolerance,
    compiled_program,
)
from tests.benchmarks.parity.test_kernels_small import _kalman_mean

pytestmark = pytest.mark.perf

CHANNELS = 306
SAMPLES = 10_000
LONG = 100_000
STATE = 64
SIDE = 100
SEED = 306

_VALUES = Tolerance(rtol=1e-10, atol=1e-8)
_ACCUMULATED = Tolerance(rtol=1e-9, atol=1e-8)
_GRADIENTS = Tolerance(rtol=1e-8, atol=1e-8)


def _generator() -> torch.Generator:
    return torch.Generator().manual_seed(SEED)


def _normal(generator: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=generator, dtype=torch.float64)


def _spd(size: int, generator: torch.Generator) -> torch.Tensor:
    square = _normal(generator, size, size)
    return square @ square.T / size + torch.eye(size, dtype=torch.float64)


def _likelihood(values: Inputs, mean: torch.Tensor) -> torch.Tensor:
    prior = HalfNormal(
        torch.tensor(1.0, dtype=torch.float64), validate_args=False
    ).log_prob(values["s"])
    observed = Normal(mean, values["s"], validate_args=False).log_prob(values["w"])
    return (prior + observed.sum()).reshape(1)


def _program(parameters: str, body: str, observed: str) -> MonadicProgram:
    return compiled_program(
        f"""
object Channel : FinSet {CHANNELS}
object Sample : FinSet {SAMPLES}
object Long : FinSet {LONG}
object State : FinSet {STATE}
object Node : FinSet {SIDE * SIDE}
object Entry : FinSet {5 * SIDE * SIDE - 4 * SIDE}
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
    tolerance: Tolerance = _VALUES,
    varying: tuple[str, ...] | None = None,
) -> None:
    run = torch.zeros(1, 1)
    parity.check(
        case,
        qvr=lambda values: program.log_joint(run, dict(values)),
        reference=reference,
        inputs=inputs,
        sizes=sizes,
        tolerance=tolerance,
        differentiate=differentiate,
        varying=varying,
        gradient_tolerance=_GRADIENTS,
    )


def _with_scale(
    generator: torch.Generator, shape: tuple[int, ...], **tensors: torch.Tensor
) -> dict[str, torch.Tensor]:
    return {
        **tensors,
        "s": torch.tensor(1.5, dtype=torch.float64),
        "w": _normal(generator, *shape),
    }


def test_realistic_cumsum_axis(parity: ParityRecorder) -> None:
    program = _program(
        "x : Real[Fin Channel, Fin Sample]",
        "    let m = sum(cumsum(x, axis=1))",
        "Channel",
    )
    generator = _generator()
    inputs = _with_scale(
        generator, (CHANNELS,), x=_normal(generator, CHANNELS, SAMPLES) / 100.0
    )

    def reference(values: Inputs) -> torch.Tensor:
        return _likelihood(values, torch.cumsum(values["x"], dim=1).sum(-1))

    _check(
        parity,
        program,
        "realistic_cumsum_axis",
        reference,
        inputs,
        f"{CHANNELS} x {SAMPLES}, float64",
        ("x", "s"),
        _ACCUMULATED,
    )


def test_realistic_logsumexp_axis(parity: ParityRecorder) -> None:
    program = _program(
        "x : Real[Fin Channel, Fin Sample]",
        "    let m = logsumexp(x, axis=0)",
        "Sample",
    )
    generator = _generator()
    inputs = _with_scale(generator, (SAMPLES,), x=_normal(generator, CHANNELS, SAMPLES))

    def reference(values: Inputs) -> torch.Tensor:
        return _likelihood(values, torch.logsumexp(values["x"], dim=0))

    _check(
        parity,
        program,
        "realistic_logsumexp_axis",
        reference,
        inputs,
        f"{CHANNELS} x {SAMPLES}, float64",
        ("x", "s"),
    )


def test_realistic_sort(parity: ParityRecorder) -> None:
    program = _program(
        "x : Real[Fin Long]", "    let m = sort(x, descending=true)", "Long"
    )
    generator = _generator()
    inputs = _with_scale(generator, (LONG,), x=_normal(generator, LONG))

    def reference(values: Inputs) -> torch.Tensor:
        ordered = torch.sort(values["x"], dim=-1, descending=True, stable=True).values
        return _likelihood(values, ordered)

    _check(
        parity,
        program,
        "realistic_sort",
        reference,
        inputs,
        f"{LONG} samples, float64",
        ("x", "s"),
    )


def test_realistic_kalman_update(parity: ParityRecorder) -> None:
    program = _program(
        "mu : Real[Fin State], p : Real[Fin State, Fin State], "
        "y : Real[Fin Channel], h : Real[Fin Channel, Fin State], "
        "d : Real[Fin Channel], r : Real[Fin Channel, Fin Channel]",
        "    let update = kalman_update(mu, p, y, h, d, r)\n    let m = update.mean",
        "State",
    )
    generator = _generator()
    inputs = _with_scale(
        generator,
        (STATE,),
        mu=_normal(generator, STATE),
        p=_spd(STATE, generator),
        y=_normal(generator, CHANNELS),
        h=_normal(generator, CHANNELS, STATE) / STATE**0.5,
        d=_normal(generator, CHANNELS),
        r=_spd(CHANNELS, generator),
    )

    def reference(values: Inputs) -> torch.Tensor:
        return _likelihood(values, _kalman_mean(values))

    _check(
        parity,
        program,
        "realistic_kalman_update",
        reference,
        inputs,
        f"state {STATE}, {CHANNELS} observations, float64",
        ("mu", "p", "y", "s"),
    )


def _grid_laplacian() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A shifted five-point Laplacian of a square grid, as coordinate triples."""
    nodes = torch.arange(SIDE * SIDE).reshape(SIDE, SIDE)
    right = (nodes[:, :-1].reshape(-1), nodes[:, 1:].reshape(-1))
    down = (nodes[:-1, :].reshape(-1), nodes[1:, :].reshape(-1))
    diagonal = nodes.reshape(-1)
    rows = torch.cat([diagonal, right[0], right[1], down[0], down[1]])
    cols = torch.cat([diagonal, right[1], right[0], down[1], down[0]])
    values = torch.cat(
        [
            torch.full((SIDE * SIDE,), 4.5, dtype=torch.float64),
            torch.full((rows.numel() - SIDE * SIDE,), -1.0, dtype=torch.float64),
        ]
    )
    return rows, cols, values


def test_realistic_sparse_solve(parity: ParityRecorder) -> None:
    program = _program(
        "rows : Int[Fin Entry], cols : Int[Fin Entry], vals : Real[Fin Entry], "
        "b : Real[Fin Node]",
        "    let m = sparse_solve(rows, cols, vals, b, positive_definite=true)",
        "Node",
    )
    generator = _generator()
    rows, cols, values = _grid_laplacian()
    inputs = _with_scale(
        generator,
        (SIDE * SIDE,),
        rows=rows,
        cols=cols,
        vals=values,
        b=_normal(generator, SIDE * SIDE),
    )

    def reference(values: Inputs) -> torch.Tensor:
        matrix = scipy.sparse.csc_matrix(
            (
                values["vals"].numpy(),
                (values["rows"].numpy(), values["cols"].numpy()),
            ),
            shape=(SIDE * SIDE, SIDE * SIDE),
        )
        solution = scipy.sparse.linalg.splu(
            matrix,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        ).solve(values["b"].numpy())
        return _likelihood(values, torch.from_numpy(np.asarray(solution)))

    _check(
        parity,
        program,
        "realistic_sparse_solve",
        reference,
        inputs,
        f"{SIDE * SIDE} x {SIDE * SIDE} grid Laplacian, float64",
        (),
        varying=("vals", "b", "s"),
    )


def test_realistic_pointwise(parity: ParityRecorder) -> None:
    program = _program(
        "x : Real[Fin Long]",
        "    let q = x * x\n"
        "    let m = softplus(x) * exp(-q) + log1p(q) + lgamma(q + 1.0)",
        "Long",
    )
    generator = _generator()
    inputs = _with_scale(generator, (LONG,), x=_normal(generator, LONG))

    def reference(values: Inputs) -> torch.Tensor:
        x = values["x"]
        square = x * x
        mean = (
            torch.nn.functional.softplus(x) * torch.exp(-square)
            + torch.log1p(square)
            + torch.lgamma(square + 1.0)
        )
        return _likelihood(values, mean)

    _check(
        parity,
        program,
        "realistic_pointwise",
        reference,
        inputs,
        f"{LONG} samples, float64",
        ("x", "s"),
    )


def test_realistic_gammainc(parity: ParityRecorder) -> None:
    program = _program(
        "a : Real[Fin Long], x : Real[Fin Long]",
        "    let m = gammainc(a, x)",
        "Long",
    )
    generator = _generator()
    inputs = _with_scale(generator, (LONG,), **gamma_inputs(generator, LONG))

    def reference(values: Inputs) -> torch.Tensor:
        mean = cast("torch.Tensor", GammaInc.apply(values["a"], values["x"]))
        return _likelihood(values, mean)

    _check(
        parity,
        program,
        "realistic_gammainc",
        reference,
        inputs,
        f"{LONG} points, shapes 0.5 to 50, float64",
        ("x", "s"),
    )


def test_realistic_betainc(parity: ParityRecorder) -> None:
    program = _program(
        "a : Real[Fin Long], b : Real[Fin Long], u : Real[Fin Long]",
        "    let m = betainc(a, b, u)",
        "Long",
    )
    generator = _generator()
    inputs = _with_scale(generator, (LONG,), **beta_inputs(generator, LONG))

    def reference(values: Inputs) -> torch.Tensor:
        mean = cast(
            "torch.Tensor", BetaInc.apply(values["a"], values["b"], values["u"])
        )
        return _likelihood(values, mean)

    _check(
        parity,
        program,
        "realistic_betainc",
        reference,
        inputs,
        f"{LONG} points, shapes 0.5 to 20, float64",
        ("u", "s"),
    )
