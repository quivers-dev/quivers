"""ArcWeight's plan evaluation and the PyTorch evaluator agree in values and derivatives.

Every generated recipe of `test_lazy_recipes` is compiled by the ArcWeight
backend and evaluated with the kernel forced to ArcWeight and forced to
PyTorch, in the log and real semirings, with derivatives: the values and
the gradients with respect to the slot weights must agree to a pinned
tolerance, or both evaluators must refuse. Second derivatives through the
ArcWeight path pass gradgradcheck (they come from the PyTorch evaluator).
"""

from __future__ import annotations

import random
from math import log

import pytest
import torch

from quivers.core.algebras import DivergentClosureError
from quivers.core.relations.engine.arcweight_backend import arcweight_module
from quivers.core.relations.engine.options import engine_options
from quivers.qiec._text_relation_contract import weight_fields
from tests.relation_engine.test_lazy_recipes import _lazy_query, _observation, _recipe

pytestmark = pytest.mark.skipif(
    arcweight_module() is None, reason="the optional arcweight package is not installed"
)

SEEDS = range(200)
"""Pinned seeds."""

RELATIVE = 1e-9
"""Agreement of the two evaluators; ArcWeight closes large cycles iteratively."""


def _evaluate(seed: int, kernel: str, semiring: str):
    spec, values, size = _recipe(seed)
    fields = weight_fields(spec)
    observed = _observation(random.Random(seed + 7_919), len(spec._layout.tapes), size)
    reals = torch.tensor([values[name] for name, _ in fields], dtype=torch.float64)
    slots = (reals.log() if semiring == "log" else reals).requires_grad_(True)
    with engine_options(backend="arcweight", kernel=kernel):
        try:
            query = _lazy_query(spec, fields, observed)
            total = (
                query.log_total(slots) if semiring == "log" else query.real_total(slots)
            )
        except DivergentClosureError:
            return "divergent"
        if not total.requires_grad:
            return float(total), None
        (gradient,) = torch.autograd.grad(total, slots)
    return float(total), gradient


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("semiring", ["log", "real"])
def test_arcweight_and_torch_evaluations_agree(seed, semiring):
    kernel = _evaluate(seed, "arcweight", semiring)
    reference = _evaluate(seed, "torch", semiring)
    if reference == "divergent" or kernel == "divergent":
        assert kernel == reference, seed
        return
    assert kernel[0] == pytest.approx(reference[0], rel=RELATIVE, abs=1e-300), seed
    if reference[1] is None:
        assert kernel[1] is None or not kernel[1].any()
        return
    assert kernel[1] is not None, seed
    assert torch.allclose(kernel[1], reference[1], rtol=RELATIVE, atol=1e-12), seed


@pytest.mark.parametrize("seed", range(20))
def test_second_derivatives_through_the_arcweight_path_are_exact(seed):
    spec, values, size = _recipe(seed)
    fields = weight_fields(spec)
    observed = _observation(random.Random(seed + 7_919), len(spec._layout.tapes), size)
    logs = torch.tensor(
        [log(values[name]) for name, _ in fields], dtype=torch.float64
    ).requires_grad_(True)
    with engine_options(backend="arcweight", kernel="arcweight"):
        try:
            query = _lazy_query(spec, fields, observed)
            total = query.log_total(logs.detach())
        except DivergentClosureError:
            return
        if not bool(torch.isfinite(total)):
            return
        assert torch.autograd.gradcheck(query.log_total, (logs,))
        assert torch.autograd.gradgradcheck(query.log_total, (logs,))
