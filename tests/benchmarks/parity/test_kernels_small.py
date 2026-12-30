"""Parity of tensor-kernel and builtin application at small sizes.

At these sizes a kernel's own arithmetic takes a few microseconds, so the
time of a program is the time of applying its kernels: dispatching a call,
reading its options, checking its operands, and wrapping its result. Each
case is a program with one kernel family in a ``let``, a scale drawn from a
half-normal, and an observation of the ``let``'s value under a normal, scored
by ``log_joint`` against the same computation written as direct PyTorch (or,
for the sparse family, SciPy) calls:

- ``small_solve``: ``solve`` of one 3 x 3 positive-definite system;
- ``small_cholesky_logdet``: ``cholesky`` and ``logdet_pd`` of a 3 x 3 matrix;
- ``small_eigh``: the eigenvalues of an 8 x 8 symmetric matrix by ``eigh``;
- ``small_cumsum``: the running sum of 32 samples;
- ``small_logsumexp_axis``: ``logsumexp`` over the first axis of 8 x 32;
- ``small_sort``: 32 samples sorted in descending order;
- ``small_lfilter``: 32 samples through a fourth-order IIR filter;
- ``small_convolve``: 32 samples convolved with a five-tap kernel (``same``);
- ``small_rdft``: the magnitudes of the real DFT of 32 samples;
- ``small_kalman_update``: one Kalman update of a four-dimensional state on
  two observations;
- ``small_sparse_solve``: a 16 x 16 tridiagonal positive-definite system;
- ``small_pointwise``: a chain of pointwise builtins (``softplus``, ``exp``,
  ``log1p``, ``lgamma``) over 32 samples;
- ``small_gammainc`` and ``small_betainc``: the regularized incomplete gamma
  and beta functions at 32 points, against ``torch.special.gammainc`` and
  SciPy's ``betainc``, differentiated in the integration limit.

Tolerances follow from conditioning: every matrix has a condition number below
1e2, so values agree to about 1e-10 relative and gradients to 1e-8.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
import scipy.signal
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

pytestmark = pytest.mark.perf

SMALL = 3
STATE = 4
OBSERVED = 2
CHANNELS = 8
SAMPLES = 32
TAPS = 5
ORDER = 4
GRID = 16
SEED = 32

_VALUES = Tolerance(rtol=1e-10, atol=1e-10)
_GRADIENTS = Tolerance(rtol=1e-8, atol=1e-8)


def _generator() -> torch.Generator:
    return torch.Generator().manual_seed(SEED)


def _spd(size: int, generator: torch.Generator) -> torch.Tensor:
    square = torch.randn(size, size, generator=generator, dtype=torch.float64)
    return square @ square.T / size + torch.eye(size, dtype=torch.float64)


def _normal(generator: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=generator, dtype=torch.float64)


def _likelihood(values: Inputs, mean: torch.Tensor) -> torch.Tensor:
    prior = HalfNormal(
        torch.tensor(1.0, dtype=torch.float64), validate_args=False
    ).log_prob(values["s"])
    observed = Normal(mean, values["s"], validate_args=False).log_prob(values["w"])
    return (prior + observed.sum()).reshape(1)


def _program(parameters: str, body: str, observed: str) -> MonadicProgram:
    return compiled_program(
        f"""
object Small : FinSet {SMALL}
object State : FinSet {STATE}
object Observed : FinSet {OBSERVED}
object Channel : FinSet {CHANNELS}
object Sample : FinSet {SAMPLES}
object Tap : FinSet {TAPS}
object Coefficient : FinSet {ORDER + 1}
object Frequency : FinSet {SAMPLES // 2 + 1}
object Grid : FinSet {GRID}
object Entry : FinSet {3 * GRID - 2}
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
    varying: tuple[str, ...] | None = None,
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
        varying=varying,
        gradient_tolerance=_GRADIENTS,
    )


def _with_scale(
    generator: torch.Generator, width: int, **tensors: torch.Tensor
) -> dict[str, torch.Tensor]:
    return {
        **tensors,
        "s": torch.tensor(1.5, dtype=torch.float64),
        "w": _normal(generator, width),
    }


def test_small_solve(parity: ParityRecorder) -> None:
    program = _program(
        "a : Real[Fin Small, Fin Small], b : Real[Fin Small]",
        "    let m = solve(a, b)",
        "Small",
    )
    generator = _generator()
    inputs = _with_scale(
        generator, SMALL, a=_spd(SMALL, generator), b=_normal(generator, SMALL)
    )

    def reference(values: Inputs) -> torch.Tensor:
        return _likelihood(values, torch.linalg.solve(values["a"], values["b"]))

    _check(
        parity,
        program,
        "small_solve",
        reference,
        inputs,
        f"{SMALL} x {SMALL}, float64",
        ("a", "b", "s"),
    )


def test_small_cholesky_logdet(parity: ParityRecorder) -> None:
    program = _program(
        "a : Real[Fin Small, Fin Small]",
        "    let m = sum(cholesky(a)) + logdet_pd(a)",
        "Small",
    )
    generator = _generator()
    inputs = _with_scale(generator, SMALL, a=_spd(SMALL, generator))

    def reference(values: Inputs) -> torch.Tensor:
        lower = torch.linalg.cholesky(values["a"])
        # ``sum`` reduces the last axis; ``logdet_pd`` factors again.
        mean = (
            lower.sum(-1)
            + 2.0 * torch.linalg.cholesky(values["a"]).diagonal().log().sum()
        )
        return _likelihood(values, mean)

    _check(
        parity,
        program,
        "small_cholesky_logdet",
        reference,
        inputs,
        f"{SMALL} x {SMALL}, float64",
        ("a", "s"),
    )


def test_small_eigh(parity: ParityRecorder) -> None:
    program = _program(
        "a : Real[Fin Channel, Fin Channel]",
        "    let decomposition = eigh(a)\n    let m = decomposition.values",
        "Channel",
    )
    generator = _generator()
    inputs = _with_scale(generator, CHANNELS, a=_spd(CHANNELS, generator))

    def reference(values: Inputs) -> torch.Tensor:
        return _likelihood(values, torch.linalg.eigvalsh(values["a"]))

    _check(
        parity,
        program,
        "small_eigh",
        reference,
        inputs,
        f"{CHANNELS} x {CHANNELS}, float64",
        ("a", "s"),
    )


def test_small_cumsum(parity: ParityRecorder) -> None:
    program = _program("x : Real[Fin Sample]", "    let m = cumsum(x)", "Sample")
    generator = _generator()
    inputs = _with_scale(generator, SAMPLES, x=_normal(generator, SAMPLES))

    def reference(values: Inputs) -> torch.Tensor:
        return _likelihood(values, torch.cumsum(values["x"], dim=-1))

    _check(
        parity,
        program,
        "small_cumsum",
        reference,
        inputs,
        f"{SAMPLES} samples, float64",
        ("x", "s"),
    )


def test_small_logsumexp_axis(parity: ParityRecorder) -> None:
    program = _program(
        "x : Real[Fin Channel, Fin Sample]",
        "    let m = logsumexp(x, axis=0)",
        "Sample",
    )
    generator = _generator()
    inputs = _with_scale(generator, SAMPLES, x=_normal(generator, CHANNELS, SAMPLES))

    def reference(values: Inputs) -> torch.Tensor:
        return _likelihood(values, torch.logsumexp(values["x"], dim=0))

    _check(
        parity,
        program,
        "small_logsumexp_axis",
        reference,
        inputs,
        f"{CHANNELS} x {SAMPLES}, float64",
        ("x", "s"),
    )


def test_small_sort(parity: ParityRecorder) -> None:
    program = _program(
        "x : Real[Fin Sample]", "    let m = sort(x, descending=true)", "Sample"
    )
    generator = _generator()
    inputs = _with_scale(generator, SAMPLES, x=_normal(generator, SAMPLES))

    def reference(values: Inputs) -> torch.Tensor:
        ordered = torch.sort(values["x"], dim=-1, descending=True, stable=True).values
        return _likelihood(values, ordered)

    _check(
        parity,
        program,
        "small_sort",
        reference,
        inputs,
        f"{SAMPLES} samples, float64",
        ("x", "s"),
    )


def _stable_denominator() -> torch.Tensor:
    poles = torch.tensor([0.5, -0.4, 0.3, 0.2], dtype=torch.float64)
    coefficients = torch.tensor([1.0], dtype=torch.float64)
    for pole in poles:
        coefficients = torch.cat([coefficients, torch.zeros(1, dtype=torch.float64)])
        coefficients[1:] = coefficients[1:] - pole * coefficients[:-1]
    return coefficients


class _ScipyLfilter(torch.autograd.Function):
    """SciPy's ``lfilter`` of the samples, with its adjoint as the backward.

    torch has no IIR filter, so the expert's routine is SciPy's, wrapped with
    the adjoint of a linear time-invariant filter started at rest: the same
    filter run over the time-reversed gradient.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        b: torch.Tensor,
        a: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(b, a)
        return torch.from_numpy(
            np.asarray(scipy.signal.lfilter(b.numpy(), a.numpy(), x.detach().numpy()))
        )

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, *grad_outputs: torch.Tensor
    ) -> tuple[None, None, torch.Tensor]:
        (grad,) = grad_outputs
        b, a = ctx.saved_tensors  # pyright: ignore[reportAttributeAccessIssue]
        reversed_grad = grad.flip(-1).numpy()
        adjoint = np.asarray(scipy.signal.lfilter(b.numpy(), a.numpy(), reversed_grad))
        return None, None, torch.from_numpy(adjoint.copy()).flip(-1)


def test_small_lfilter(parity: ParityRecorder) -> None:
    program = _program(
        "b : Real[Fin Coefficient], a : Real[Fin Coefficient], x : Real[Fin Sample]",
        "    let m = lfilter(b, a, x)",
        "Sample",
    )
    generator = _generator()
    inputs = _with_scale(
        generator,
        SAMPLES,
        b=_normal(generator, ORDER + 1) / ORDER,
        a=_stable_denominator(),
        x=_normal(generator, SAMPLES),
    )

    def reference(values: Inputs) -> torch.Tensor:
        return _likelihood(
            values,
            cast(
                "torch.Tensor",
                _ScipyLfilter.apply(values["b"], values["a"], values["x"]),
            ),
        )

    _check(
        parity,
        program,
        "small_lfilter",
        reference,
        inputs,
        f"{SAMPLES} samples, order {ORDER}, float64",
        ("x", "s"),
    )


def test_small_convolve(parity: ParityRecorder) -> None:
    program = _program(
        "x : Real[Fin Sample], k : Real[Fin Tap]",
        '    let m = convolve(x, k, mode="same")',
        "Sample",
    )
    generator = _generator()
    inputs = _with_scale(
        generator, SAMPLES, x=_normal(generator, SAMPLES), k=_normal(generator, TAPS)
    )

    def reference(values: Inputs) -> torch.Tensor:
        full = torch.nn.functional.conv1d(
            values["x"].reshape(1, 1, -1),
            values["k"].flip(-1).reshape(1, 1, -1),
            padding=TAPS - 1,
        ).reshape(-1)
        start = (TAPS - 1) // 2
        return _likelihood(values, full[start : start + SAMPLES])

    _check(
        parity,
        program,
        "small_convolve",
        reference,
        inputs,
        f"{SAMPLES} samples, {TAPS} taps, float64",
        ("x", "k", "s"),
    )


def test_small_rdft(parity: ParityRecorder) -> None:
    program = _program("x : Real[Fin Sample]", "    let m = abs(rdft(x))", "Frequency")
    generator = _generator()
    inputs = _with_scale(generator, SAMPLES // 2 + 1, x=_normal(generator, SAMPLES))

    def reference(values: Inputs) -> torch.Tensor:
        return _likelihood(values, torch.fft.rfft(values["x"]).abs())

    _check(
        parity,
        program,
        "small_rdft",
        reference,
        inputs,
        f"{SAMPLES} samples, float64",
        ("x", "s"),
    )


def _kalman_mean(values: Inputs) -> torch.Tensor:
    """The updated mean of a Kalman update, written as an expert writes it."""
    loaded = values["h"] @ values["p"]
    innovation = loaded @ values["h"].T + values["r"]
    innovation = 0.5 * (innovation + innovation.T)
    factor = torch.linalg.cholesky(innovation)
    residual = values["y"] - values["h"] @ values["mu"] - values["d"]
    gain = torch.cholesky_solve(loaded, factor).T
    return values["mu"] + gain @ residual


def test_small_kalman_update(parity: ParityRecorder) -> None:
    program = _program(
        "mu : Real[Fin State], p : Real[Fin State, Fin State], "
        "y : Real[Fin Observed], h : Real[Fin Observed, Fin State], "
        "d : Real[Fin Observed], r : Real[Fin Observed, Fin Observed]",
        "    let update = kalman_update(mu, p, y, h, d, r)\n    let m = update.mean",
        "State",
    )
    generator = _generator()
    inputs = _with_scale(
        generator,
        STATE,
        mu=_normal(generator, STATE),
        p=_spd(STATE, generator),
        y=_normal(generator, OBSERVED),
        h=_normal(generator, OBSERVED, STATE),
        d=_normal(generator, OBSERVED),
        r=_spd(OBSERVED, generator),
    )

    def reference(values: Inputs) -> torch.Tensor:
        return _likelihood(values, _kalman_mean(values))

    _check(
        parity,
        program,
        "small_kalman_update",
        reference,
        inputs,
        f"state {STATE}, {OBSERVED} observations, float64",
        ("mu", "p", "y", "s"),
    )


def _tridiagonal() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    diagonal = torch.arange(GRID)
    off = torch.arange(GRID - 1)
    rows = torch.cat([diagonal, off, off + 1])
    cols = torch.cat([diagonal, off + 1, off])
    values = torch.cat(
        [
            torch.full((GRID,), 4.0, dtype=torch.float64),
            torch.full((GRID - 1,), -1.0, dtype=torch.float64),
            torch.full((GRID - 1,), -1.0, dtype=torch.float64),
        ]
    )
    return rows, cols, values


def _scipy_solve(
    rows: torch.Tensor, cols: torch.Tensor, values: torch.Tensor, rhs: torch.Tensor
) -> torch.Tensor:
    matrix = scipy.sparse.csc_matrix(
        (values.numpy(), (rows.numpy(), cols.numpy())), shape=(GRID, GRID)
    )
    solution = scipy.sparse.linalg.splu(matrix).solve(rhs.numpy())
    return torch.from_numpy(np.asarray(solution))


def test_small_sparse_solve(parity: ParityRecorder) -> None:
    program = _program(
        "rows : Int[Fin Entry], cols : Int[Fin Entry], vals : Real[Fin Entry], "
        "b : Real[Fin Grid]",
        "    let m = sparse_solve(rows, cols, vals, b, positive_definite=true)",
        "Grid",
    )
    generator = _generator()
    rows, cols, values = _tridiagonal()
    inputs = _with_scale(
        generator, GRID, rows=rows, cols=cols, vals=values, b=_normal(generator, GRID)
    )

    def reference(values: Inputs) -> torch.Tensor:
        solution = _scipy_solve(
            values["rows"], values["cols"], values["vals"], values["b"]
        )
        return _likelihood(values, solution)

    _check(
        parity,
        program,
        "small_sparse_solve",
        reference,
        inputs,
        f"{GRID} x {GRID} tridiagonal, float64",
        (),
        varying=("vals", "b", "s"),
    )


def test_small_pointwise(parity: ParityRecorder) -> None:
    program = _program(
        "x : Real[Fin Sample]",
        "    let q = x * x\n"
        "    let m = softplus(x) * exp(-q) + log1p(q) + lgamma(q + 1.0)",
        "Sample",
    )
    generator = _generator()
    inputs = _with_scale(generator, SAMPLES, x=_normal(generator, SAMPLES))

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
        "small_pointwise",
        reference,
        inputs,
        f"{SAMPLES} samples, float64",
        ("x", "s"),
    )


def test_small_gammainc(parity: ParityRecorder) -> None:
    program = _program(
        "a : Real[Fin Sample], x : Real[Fin Sample]",
        "    let m = gammainc(a, x)",
        "Sample",
    )
    generator = _generator()
    inputs = _with_scale(generator, SAMPLES, **gamma_inputs(generator, SAMPLES))

    def reference(values: Inputs) -> torch.Tensor:
        mean = cast("torch.Tensor", GammaInc.apply(values["a"], values["x"]))
        return _likelihood(values, mean)

    _check(
        parity,
        program,
        "small_gammainc",
        reference,
        inputs,
        f"{SAMPLES} points, shapes 0.5 to 50, float64",
        ("x", "s"),
    )


def test_small_betainc(parity: ParityRecorder) -> None:
    program = _program(
        "a : Real[Fin Sample], b : Real[Fin Sample], u : Real[Fin Sample]",
        "    let m = betainc(a, b, u)",
        "Sample",
    )
    generator = _generator()
    inputs = _with_scale(generator, SAMPLES, **beta_inputs(generator, SAMPLES))

    def reference(values: Inputs) -> torch.Tensor:
        mean = cast(
            "torch.Tensor", BetaInc.apply(values["a"], values["b"], values["u"])
        )
        return _likelihood(values, mean)

    _check(
        parity,
        program,
        "small_betainc",
        reference,
        inputs,
        f"{SAMPLES} points, shapes 0.5 to 20, float64",
        ("u", "s"),
    )
