"""Parity of proximal MAP estimation: a mixed-norm (MxNE) source estimate.

The program places a group Laplace prior on each of 8196 sources' time
courses (100 samples) and a unit normal likelihood on 306 sensors, so its
mode is the l2,1 mixed-norm estimate of Gramfort, Kowalski and Hamalainen
(2012): the minimizer of ``0.5 * ||M - G J||_F^2 + lam * sum_s ||J_s||_2``.
`ProximalMAP` solves it from the program's log joint by accelerated proximal
gradient with backtracking and gradient restart. The reference is the
direct PyTorch solver an expert writes: FISTA at the exact Lipschitz
constant ``||G||_2^2`` with the gradient restart, group soft thresholding,
and the same relative-change stopping rule.

Each solve takes seconds at this size, so the case takes five pairs of
repeats rather than the default.
"""

from __future__ import annotations

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.inference.modes import observed_tensors
from quivers.inference.proximal_map import ProximalMAP
from quivers.modeling import Model
from tests.benchmarks.parity.harness import Inputs, ParityRecorder, Tolerance

pytestmark = pytest.mark.perf

SENSORS = 306
SOURCES = 8196
TIMES = 100
ACTIVE = 5
SEED = 306
SPARSITY = 0.3
"""The penalty as a fraction of the smallest one at which every source is zero."""
TOLERANCE = 1e-10

SOURCE = f"""object Sensor : FinSet {SENSORS}
object Src : FinSet {SOURCES}
object Time : FinSet {TIMES}
object Out : Real 1
program mxne(M : Real[Fin Sensor, Fin Time], G : Real[Fin Sensor, Fin Src], center : Real[Fin Time], b : Real) : Sensor -> Out
    let J : Src <- sample GroupLaplace(loc=center, scale=b) [over=Time, iid_over=Src]
    let mean = matmul(G, J)
    observe M : Sensor <- Normal(loc=mean, scale=1.0) [over=Time]
    return M
export mxne
"""


def _inputs() -> dict[str, torch.Tensor]:
    """A gain matrix, a sparse truth's measurements, and the penalty.

    Returns
    -------
    dict[str, torch.Tensor]
        ``G`` (sensors x sources), ``M`` (sensors x times) and the penalty
        ``lam``, float64.
    """
    generator = torch.Generator().manual_seed(SEED)
    gain = torch.randn(SENSORS, SOURCES, generator=generator, dtype=torch.float64)
    gain = gain / SENSORS**0.5
    truth = torch.zeros(SOURCES, TIMES, dtype=torch.float64)
    active = torch.randperm(SOURCES, generator=generator)[:ACTIVE]
    truth[active] = 3.0 * torch.randn(
        ACTIVE, TIMES, generator=generator, dtype=torch.float64
    )
    measured = gain @ truth + 0.1 * torch.randn(
        SENSORS, TIMES, generator=generator, dtype=torch.float64
    )
    largest = torch.linalg.vector_norm(gain.T @ measured, dim=1).max()
    return {"G": gain, "M": measured, "lam": SPARSITY * largest}


@pytest.fixture(scope="module")
def inputs() -> dict[str, torch.Tensor]:
    """The case's inputs, drawn once.

    Returns
    -------
    dict[str, torch.Tensor]
        As `_inputs` returns them.
    """
    return _inputs()


@pytest.fixture(scope="module")
def bound(
    inputs: dict[str, torch.Tensor],
) -> tuple[MonadicProgram, torch.Tensor, dict[str, torch.Tensor]]:
    """The program compiled and bound to the inputs once.

    Parameters
    ----------
    inputs : dict[str, torch.Tensor]
        The case's inputs.

    Returns
    -------
    tuple[MonadicProgram, torch.Tensor, dict[str, torch.Tensor]]
        The program, its one-run input, and its data.
    """
    model = Model(SOURCE).bind(
        {
            "M": inputs["M"],
            "G": inputs["G"],
            "center": torch.zeros(TIMES, dtype=torch.float64),
            "b": 1.0 / inputs["lam"],
        }
    )
    return (
        model.require_tensor_program(),
        model.input,
        observed_tensors(model.tensor_data()),
    )


def _reference(inputs: Inputs) -> torch.Tensor:
    """FISTA with gradient restart at the exact Lipschitz constant.

    Parameters
    ----------
    inputs : Inputs
        ``G``, ``M`` and ``lam``.

    Returns
    -------
    torch.Tensor
        The estimate, sources x times.
    """
    gain, measured, lam = inputs["G"], inputs["M"], float(inputs["lam"])
    lipschitz = float(torch.linalg.matrix_norm(gain, ord=2)) ** 2
    correlation = gain.T @ measured
    threshold = lam / lipschitz
    x = torch.zeros(SOURCES, TIMES, dtype=torch.float64)
    y = x
    t = 1.0
    for _ in range(5000):
        step = y - (gain.T @ (gain @ y) - correlation) / lipschitz
        norms = torch.linalg.vector_norm(step, dim=1, keepdim=True)
        x_new = step * torch.clamp(1.0 - threshold / norms.clamp_min(1e-300), min=0.0)
        t_new = 0.5 * (1.0 + (1.0 + 4.0 * t * t) ** 0.5)
        if float(((y - x_new) * (x_new - x)).sum()) > 0:
            t_new, y = 1.0, x_new
        else:
            y = x_new + ((t - 1.0) / t_new) * (x_new - x)
        change = float(torch.linalg.vector_norm(x_new - x)) / max(
            1.0, float(torch.linalg.vector_norm(x_new))
        )
        x, t = x_new, t_new
        if change <= TOLERANCE:
            break
    return x


def test_mxne_group_lasso(
    bound: tuple[MonadicProgram, torch.Tensor, dict[str, torch.Tensor]],
    inputs: dict[str, torch.Tensor],
    parity: ParityRecorder,
) -> None:
    program, run, data = bound
    estimator = ProximalMAP(tolerance=TOLERANCE)

    def solve(_: Inputs) -> torch.Tensor:
        # The harness times the forward mode without gradients; the solver
        # takes the smooth part's gradient by autograd at every step, as the
        # reference forms its gradient by two products.
        with torch.enable_grad():
            result = estimator.run(program, run, data)
        return result.samples["J"].reshape(SOURCES, TIMES)

    parity.check(
        "mxne_group_lasso",
        qvr=solve,
        reference=_reference,
        inputs=inputs,
        sizes=f"{SENSORS} sensors, {SOURCES} sources, {TIMES} times, float64",
        # Both stop at a relative change of 1e-10 of a unique minimizer whose
        # entries are of order one; their distance is a few 1e-9.
        tolerance=Tolerance(rtol=1e-7, atol=1e-7),
        # A solve reads only the data; its iterates are made inside the call.
        varying=(),
        min_pairs=5,
    )
