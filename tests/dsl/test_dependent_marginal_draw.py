"""A dependent finite marginal produces the projected law at one site."""

from __future__ import annotations

import math
import random

import pytest
import torch

from quivers import Program
from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import loads
from quivers.effects.checked_program import CheckedProgram
from quivers.qiec.distributions import HostLaw, ReferenceBackend
from quivers.qiec.execution import ExecutionFailure, ExecutionTraceRecorder
from quivers.qiec.program_runtime import run_program, sample_program
from quivers.qiec.reference_families import _mixture_sample

_SOURCE = """object One : FinSet 1
object Two : FinSet 2

object Values : Real 1

program trial(w : Real[Fin Two], m : Real[Fin Two]) : One -> Values
    marginalize component <- Categorical(probs=w)
        let y <- sample Normal(loc=m[component], scale=0.5)
    return y

export trial
"""
_DATA = {"w": (1.0, 3.0), "m": (-1.0, 1.0)}
_Y = 0.2


def _density(y: float, mean: float) -> float:
    """Evaluate the scalar Gaussian density at a fixed scale of one half."""
    return math.exp(-2 * (y - mean) ** 2) / math.sqrt(math.pi / 2)


@pytest.mark.parametrize("weights", [(1.0, 3.0), (0.0, 3.0), (1.7e308, 1.7e308)])
def test_normalized_projected_density_and_address(weights: tuple[float, float]) -> None:
    program = loads(_SOURCE)
    assert isinstance(program, Program)
    assert isinstance(program.morphism, CheckedProgram)
    module = program.qiec
    assert module is not None
    (entry,) = module.entries
    assert [(site.kind, site.name) for site in entry.sites] == [("sample", "y")]

    # Use linear arithmetic with rescaled weights, independently of QIEC's log laws.
    ratios = tuple(weight / max(weights) for weight in weights)
    densities = tuple(_density(_Y, mean) for mean in _DATA["m"])
    expected = math.log(
        math.fsum(w * f for w, f in zip(ratios, densities, strict=True))
        / math.fsum(ratios)
    )
    addresses = []
    for backend in (ReferenceBackend(), TensorBackend()):
        trace = ExecutionTraceRecorder()
        result = run_program(
            module,
            "trial",
            data={**_DATA, "w": weights},
            sites={"y": _Y},
            distributions=backend,
            observer=trace,
        )
        assert float(result.value) == _Y
        assert float(result.log_joint) == pytest.approx(expected, abs=2e-13)
        requests = [
            event.detail
            for event in trace.events
            if event.event == "operation.requested"
            and event.detail["instance"] == str(entry.random_instance)
        ]
        (request,) = requests
        addresses.append(request["address"])

    assert addresses[0] == addresses[1]
    static, frames, shots = addresses[0]
    assert isinstance(static, str) and static.startswith("qiec:site:")
    assert frames == (("call", "trial#1"),)
    assert shots == ()


@pytest.mark.parametrize("coordinate", [1.0, 0.0])
def test_native_score_action_including_the_zero_weight(coordinate: float) -> None:
    program = loads(_SOURCE)
    assert isinstance(program, Program)
    module = program.qiec
    assert module is not None
    weights = torch.tensor((coordinate, 3.0), dtype=torch.float64, requires_grad=True)
    means = torch.tensor(_DATA["m"], dtype=torch.float64, requires_grad=True)
    result = run_program(
        module,
        "trial",
        data={"w": weights, "m": means},
        sites={"y": _Y},
        distributions=TensorBackend(),
    )
    grad_weights, grad_means = torch.autograd.grad(result.log_joint, (weights, means))
    f0, f1 = (_density(_Y, m) for m in _DATA["m"])
    numerator, denominator = coordinate * f0 + 3 * f1, coordinate + 3
    assert grad_weights.tolist() == pytest.approx(
        [f / numerator - 1 / denominator for f in (f0, f1)], abs=1e-14
    )
    assert grad_means.tolist() == pytest.approx(
        [
            4 * (_Y + 1) * coordinate * f0 / numerator,
            4 * (_Y - 1) * 3 * f1 / numerator,
        ],
        abs=1e-14,
    )


@pytest.mark.parametrize(
    ("weights", "expected_fragment"),
    [
        ((0.0, 0.0), "mass|zero"),
        ((-1.0, 3.0), "nonnegative"),
        ((math.inf, 2.0), "finite"),
    ],
)
def test_invalid_prior_cannot_produce_a_draw(
    weights: tuple[float, float], expected_fragment: str
) -> None:
    program = loads(_SOURCE)
    assert isinstance(program, Program)
    module = program.qiec
    assert module is not None
    for backend in (ReferenceBackend(), TensorBackend()):
        with pytest.raises(ExecutionFailure, match=expected_fragment):
            sample_program(
                module, "trial", data={**_DATA, "w": weights}, distributions=backend
            )


def test_reference_sampler_normalizes_component_masses_in_log_space() -> None:
    # First two component masses are equal, though their naive sum overflows.
    # The last component's mass is exactly zero despite its positive coefficient.
    points = tuple(
        HostLaw(family="PointMass", arguments={"value": value})
        for value in (0.0, 1.0, 2.0)
    )
    empty = HostLaw(
        family="Restrict", arguments={"base": points[2], "low": 0.0, "high": 1.0}
    )
    mixture = {
        "weights": (1.7e308, 1.7e308, 1.7e308),
        "component": (*points[:2], empty),
    }
    assert _mixture_sample(mixture, random.Random(1)) == 0.0
    assert _mixture_sample(mixture, random.Random(2)) == 1.0


@pytest.mark.parametrize("bad", [math.inf, math.nan])
def test_undefined_component_is_rejected_even_at_zero_prior_mass(bad: float) -> None:
    program = loads(_SOURCE)
    assert isinstance(program, Program)
    module = program.qiec
    assert module is not None
    for backend in (ReferenceBackend(), TensorBackend()):
        with pytest.raises(ExecutionFailure, match="finite_parameter"):
            sample_program(
                module,
                "trial",
                data={"w": (0.0, 1.0), "m": (bad, 1.0)},
                distributions=backend,
            )


def test_public_replay_runs_the_same_normalized_qiec_draw() -> None:
    program = loads(_SOURCE)
    assert isinstance(program, Program)
    assert isinstance(program.morphism, CheckedProgram)
    weights = torch.tensor([_DATA["w"]], dtype=torch.float64, requires_grad=True)
    means = torch.tensor([_DATA["m"]], dtype=torch.float64, requires_grad=True)
    joint = program.morphism.log_joint(
        torch.zeros(1, 1, dtype=torch.float64),
        {"w": weights, "m": means, "y": torch.tensor([_Y], dtype=torch.float64)},
    )
    f0, f1 = (_density(_Y, m) for m in _DATA["m"])
    numerator = f0 + 3 * f1
    assert joint.tolist() == pytest.approx([math.log(numerator / 4)], abs=1e-13)
    weight_grad, loc_grad = torch.autograd.grad(joint.sum(), (weights, means))
    assert weight_grad[0].tolist() == pytest.approx(
        [f / numerator - 0.25 for f in (f0, f1)], abs=1e-14
    )
    assert loc_grad[0].tolist() == pytest.approx(
        [4 * (_Y + 1) * f0 / numerator, 12 * (_Y - 1) * f1 / numerator], abs=1e-14
    )


def test_tied_large_logits_keep_the_smooth_mixture_derivative() -> None:
    program = loads(_SOURCE.replace("probs=w", "logits=w"))
    assert isinstance(program, Program)
    module = program.qiec
    assert module is not None
    logits = torch.tensor([1.7e308, 1.7e308], dtype=torch.float64, requires_grad=True)
    result = run_program(
        module,
        "trial",
        data={**_DATA, "w": logits},
        sites={"y": _Y},
        distributions=TensorBackend(),
    )
    f0, f1 = (_density(_Y, m) for m in _DATA["m"])
    assert float(result.log_joint.detach()) == pytest.approx(
        math.log((f0 + f1) / 2), abs=1e-14
    )
    (action,) = torch.autograd.grad(result.log_joint, (logits,))
    assert action.tolist() == pytest.approx(
        [f / (f0 + f1) - 0.5 for f in (f0, f1)], abs=1e-14
    )


@pytest.mark.parametrize("seed", [1, 2, 8, 11])
def test_seeded_sampling_is_one_projected_draw_with_the_independent_law(
    seed: int,
) -> None:
    program = loads(_SOURCE)
    assert isinstance(program, Program)
    rng = random.Random(seed)
    selected_mean = -1.0 if rng.random() < 0.25 else 1.0
    expected = rng.gauss(selected_mean, 0.5)
    run = program.run("trial", data=_DATA, seed=seed)
    assert float(run.value) == expected
    expected_density = 0.25 * _density(expected, -1.0) + 0.75 * _density(expected, 1.0)
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(math.log(expected_density), abs=1e-13)
