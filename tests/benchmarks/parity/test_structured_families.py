"""Parity of the sparse field and series families observed in programs.

- ``gmrf_family_density``: a ``GaussianMarkov`` observation with a
  10^4-node shifted grid-Laplacian precision, against a SciPy sparse LU log
  determinant and a ``torch.sparse`` quadratic form;
- ``arma_family_density``: a fully observed AR(2) ``ArmaSeries`` of 10^5
  samples with a latent innovation scale, against the closed-form AR
  likelihood written in PyTorch.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse
import scipy.sparse.linalg
import torch
from torch.distributions import HalfNormal, MultivariateNormal, Normal

from tests.benchmarks.parity.harness import (
    Inputs,
    ParityRecorder,
    Tolerance,
    compiled_program,
)

pytestmark = pytest.mark.perf

SIDE = 100
NODES = SIDE * SIDE
ENTRIES = 5 * NODES - 4 * SIDE
LONG = 100_000
SEED = 306

_VALUES = Tolerance(rtol=1e-10, atol=1e-8)
_GRADIENTS = Tolerance(rtol=1e-8, atol=1e-8)


def _generator() -> torch.Generator:
    return torch.Generator().manual_seed(SEED)


def _normal(generator: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=generator, dtype=torch.float64)


def _grid_laplacian() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A shifted five-point Laplacian of a square grid, as coordinate triples."""
    nodes = torch.arange(NODES).reshape(SIDE, SIDE)
    right = (nodes[:, :-1].reshape(-1), nodes[:, 1:].reshape(-1))
    down = (nodes[:-1, :].reshape(-1), nodes[1:, :].reshape(-1))
    diagonal = nodes.reshape(-1)
    rows = torch.cat([diagonal, right[0], right[1], down[0], down[1]])
    cols = torch.cat([diagonal, right[1], right[0], down[1], down[0]])
    values = torch.cat(
        [
            torch.full((NODES,), 4.5, dtype=torch.float64),
            torch.full((rows.numel() - NODES,), -1.0, dtype=torch.float64),
        ]
    )
    return rows, cols, values


def test_gmrf_family_density(parity: ParityRecorder) -> None:
    program = compiled_program(
        f"""
object Entry : FinSet {ENTRIES}
object One : FinSet 1

program density(rows : Int[Fin Entry], cols : Int[Fin Entry], vals : Real[Fin Entry], m : Real[Fin {NODES}]) : One -> Real 1
    observe w <- GaussianMarkov(loc=m, rows=rows, cols=cols, values=vals)
    return w

export density
"""
    )
    generator = _generator()
    rows, cols, values = _grid_laplacian()
    inputs = {
        "rows": rows,
        "cols": cols,
        "vals": values,
        "m": _normal(generator, NODES),
        "w": _normal(generator, NODES),
    }

    def reference(values: Inputs) -> torch.Tensor:
        indices = (values["rows"].numpy(), values["cols"].numpy())
        matrix = scipy.sparse.csc_matrix(
            (values["vals"].detach().numpy(), indices), shape=(NODES, NODES)
        )
        factor = scipy.sparse.linalg.splu(
            matrix,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        logdet = float(np.log(np.abs(factor.U.diagonal())).sum())
        precision = torch.sparse_coo_tensor(
            torch.stack([values["rows"], values["cols"]]),
            values["vals"],
            (NODES, NODES),
        ).to_sparse_csr()
        residual = values["w"] - values["m"]
        quadratic = residual @ (precision @ residual[:, None])[:, 0]
        return (
            -0.5 * NODES * math.log(2.0 * math.pi) + 0.5 * logdet - 0.5 * quadratic
        ).reshape(1)

    run = torch.zeros(1, 1)
    parity.check(
        "gmrf_family_density",
        qvr=lambda values: program.log_joint(run, dict(values)),
        reference=reference,
        inputs=inputs,
        sizes=f"{NODES}-node grid Laplacian precision, float64",
        tolerance=_VALUES,
        differentiate=("m",),
        gradient_tolerance=_GRADIENTS,
    )


def test_arma_family_density(parity: ParityRecorder) -> None:
    program = compiled_program(
        f"""
object One : FinSet 1

program density(m : Real[Fin {LONG}], a : Real[Fin 2]) : One -> Real 1
    let s <- sample HalfNormal(scale=1.0)
    observe w <- ArmaSeries(loc=m, scale=s, ar=a)
    return w

export density
"""
    )
    generator = _generator()
    inputs = {
        "m": _normal(generator, LONG),
        "a": torch.tensor([0.5, -0.3], dtype=torch.float64),
        "s": torch.tensor(0.8, dtype=torch.float64),
        "w": _normal(generator, LONG),
    }

    def reference(values: Inputs) -> torch.Tensor:
        a1, a2 = values["a"][0], values["a"][1]
        scale = values["s"]
        residual = values["w"] - values["m"]
        gamma0 = scale**2 * (1 - a2) / ((1 + a2) * ((1 - a2) ** 2 - a1**2))
        gamma1 = gamma0 * a1 / (1 - a2)
        head = torch.stack(
            [torch.stack([gamma0, gamma1]), torch.stack([gamma1, gamma0])]
        )
        innovations = residual[2:] - a1 * residual[1:-1] - a2 * residual[:-2]
        prior = HalfNormal(
            torch.tensor(1.0, dtype=torch.float64), validate_args=False
        ).log_prob(scale)
        start = MultivariateNormal(
            torch.zeros(2, dtype=torch.float64),
            covariance_matrix=head,
            validate_args=False,
        ).log_prob(residual[:2])
        rest = Normal(0.0, scale, validate_args=False).log_prob(innovations).sum()
        return (prior + start + rest).reshape(1)

    run = torch.zeros(1, 1)
    parity.check(
        "arma_family_density",
        qvr=lambda values: program.log_joint(run, dict(values)),
        reference=reference,
        inputs=inputs,
        sizes=f"AR(2), {LONG} samples, float64",
        tolerance=_VALUES,
        differentiate=("m", "a", "s"),
        gradient_tolerance=_GRADIENTS,
    )
