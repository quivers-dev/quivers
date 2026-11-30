"""Check finite device fault likelihoods by summing all state assignments."""

from __future__ import annotations

from itertools import product
import math
from pathlib import Path

import torch

from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import parse
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec.program_runtime import run_program

SOURCE = Path(__file__).with_name("device_faults.qvr")
REPORTS = (True, False, False, True)
DEVICES = (1, 0, 0, 1)


def enumerate_likelihood(
    fault_probability: torch.Tensor, groups: tuple[int, ...]
) -> tuple[float, float]:
    """Sum assignments and differentiate the likelihood with respect to p."""
    mass = torch.zeros_like(fault_probability)
    for assignment in product((False, True), repeat=max(groups) + 1):
        prior = math.prod(
            fault_probability if faulty else (1.0 - fault_probability)
            for faulty in assignment
        )
        positives = [0.9 if assignment[group] else 0.1 for group in groups]
        likelihood = math.prod(
            positive if report else 1.0 - positive
            for positive, report in zip(positives, REPORTS, strict=True)
        )
        mass = mass + prior * likelihood
    (derivative,) = torch.autograd.grad(mass, fault_probability)
    return float(mass.detach()), float(derivative)


def check_device_faults() -> dict[str, tuple[float, float]]:
    """Compare each QVR likelihood and tensor gradient with enumeration."""
    module = lower_qvr_to_qiec(parse(SOURCE.read_text(encoding="utf-8")))
    backend = TensorBackend()
    probability = 0.25
    results = {}
    for entry, groups in (
        ("shared", DEVICES),
        ("independent", tuple(range(len(REPORTS)))),
    ):
        data: dict[str, tuple[bool, ...] | tuple[int, ...]] = {"positive": REPORTS}
        if entry == "shared":
            data["device"] = DEVICES

        reference = run_program(
            module, entry, data={**data, "p": probability}, sites={}
        )
        p = torch.tensor(probability, dtype=torch.float64, requires_grad=True)
        tensor_run = run_program(
            module, entry, data={**data, "p": p}, sites={}, distributions=backend
        )
        likelihood = tensor_run.log_joint.exp()
        (gradient,) = torch.autograd.grad(likelihood, p)
        mass, derivative = float(likelihood.detach()), float(gradient)
        expected_mass, expected_derivative = enumerate_likelihood(
            p.detach().requires_grad_(), groups
        )
        assert math.isclose(
            math.exp(float(reference.log_joint)), expected_mass, abs_tol=1e-12
        )
        assert math.isclose(mass, expected_mass, abs_tol=1e-12)
        assert math.isclose(derivative, expected_derivative, abs_tol=1e-12)
        results[entry] = (mass, derivative)
        print(f"{entry}: likelihood {mass:.4f}, derivative {derivative:.4f}")

    return results


if __name__ == "__main__":
    check_device_faults()
