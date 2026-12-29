"""Folds and scans rendered as each target's own loop.

A `fold` or `scan` over a data axis lowers to one call of the grafted
``_qvr_index_fold`` helper on NumPyro (`jax.lax.scan`) and PyMC
(`pytensor.scan`), so the rendered program does not grow with the
sequence. Every rendering target is scored against the reference
machine at points that vary the latent the step reads, and the
reference itself is pinned to an independent `torch` computation of
the joint. PyMC is also scored in process, value and gradient, since
its scan must read the model's random variables without drawing them
again.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import pathlib
import types

import numpy as np
import pymc
import pytest
import torch
import torch.distributions as D

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.parser import parse
from quivers.transpile import UnsupportedConstruct, transpile
from tests.transpile import _docker, _equivalence, _offsets
from tests.transpile.test_numeric_equivalence import _BACKENDS_WITH_IMAGES

type Oracle = Callable[[Mapping[str, torch.Tensor]], torch.Tensor]
"""An independent computation of a program's joint at shaped values."""

#: The targets whose folds render as a native loop.
_NATIVE: tuple[str, ...] = ("edward2", "numpyro", "pymc", "pyro")

#: The latent each program draws and its step reads.
_LATENT: dict[str, str] = {"hmm": "s", "path": "a"}


def _source(program: str, steps: int) -> str:
    """A program's source at one sequence length.

    Parameters
    ----------
    program : str
        ``"hmm"``, a forward recursion folded over emission scores that a
        drawn scale weighs, or ``"path"``, an affine recursion scanned over
        shocks with a drawn coefficient.
    steps : int
        The sequence length.

    Returns
    -------
    str
        The QVR source.
    """
    if program == "hmm":
        return f"""
object One : FinSet 1

program likelihood(start : Real[Fin 4], transition : Real[Fin 4, Fin 4], emissions : Real[Fin {steps}, Fin 4]) : One -> Real 1
    let s <- sample Normal(loc=0.0, scale=1.0)
    let alpha = fold(emissions, start, message -> emission -> map(transition, column -> logsumexp(message + column)) + s * emission)
    score evidence = logsumexp(alpha)
    return s

export likelihood
"""
    return f"""
object One : FinSet 1

program path(shocks : Real[Fin {steps}], target : Real[Fin {steps}]) : One -> Real 1
    let a <- sample Normal(loc=0.5, scale=0.2)
    let xs = scan(shocks, 0.0, x -> u -> a * x + u)
    score fit = -0.5 * sum((xs - target) * (xs - target))
    return a

export path
"""


def _hmm(v: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """The forward recursion's evidence plus the scale's prior.

    Parameters
    ----------
    v : Mapping[str, torch.Tensor]
        The data and the drawn scale ``s``.

    Returns
    -------
    torch.Tensor
        The log joint.
    """
    alpha = v["start"]
    for emission in v["emissions"]:
        alpha = (
            torch.logsumexp(alpha.unsqueeze(0) + v["transition"], -1)
            + v["s"] * emission
        )
    loc, scale = torch.tensor([0.0, 1.0], dtype=torch.float64).unbind()
    return D.Normal(loc, scale).log_prob(v["s"]) + torch.logsumexp(alpha, 0)


def _path(v: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """The scanned affine path's fit plus the coefficient's prior.

    Parameters
    ----------
    v : Mapping[str, torch.Tensor]
        The data and the drawn coefficient ``a``.

    Returns
    -------
    torch.Tensor
        The log joint.
    """
    level = torch.zeros((), dtype=torch.float64)
    states = []
    for shock in v["shocks"]:
        level = v["a"] * level + shock
        states.append(level)
    gap = torch.stack(states) - v["target"]
    # The prior's constants are float64, as the program's literals are.
    loc, scale = torch.tensor([0.5, 0.2], dtype=torch.float64).unbind()
    return D.Normal(loc, scale).log_prob(v["a"]) - 0.5 * (gap * gap).sum()


_ORACLES: dict[str, Oracle] = {"hmm": _hmm, "path": _path}

#: The sequence length each program is scored at.
_STEPS: dict[str, int] = {"hmm": 6, "path": 7}

#: The latent's value at each scored point.
_POINTS: tuple[float, ...] = (-0.7, 0.3, 1.1)


def _data(program: str) -> dict[str, np.ndarray]:
    """A program's data, drawn once from a fixed seed.

    Parameters
    ----------
    program : str
        ``"hmm"`` or ``"path"``.

    Returns
    -------
    dict[str, np.ndarray]
        Each data input at its declared shape.
    """
    rng = np.random.default_rng(20261215)
    steps = _STEPS[program]
    if program == "hmm":
        return {
            "start": rng.normal(size=4),
            "transition": rng.normal(size=(4, 4)),
            "emissions": rng.normal(size=(steps, 4)),
        }
    return {"shocks": rng.normal(size=steps), "target": rng.normal(size=steps)}


def _reference(program: str) -> list[tuple[float, float]]:
    """The reference machine's joint and its derivative at each point.

    Parameters
    ----------
    program : str
        ``"hmm"`` or ``"path"``.

    Returns
    -------
    list[tuple[float, float]]
        The log joint and its derivative in the latent at each point, each
        checked against the program's independent oracle.
    """
    model = loads(_source(program, _STEPS[program])).morphism
    assert isinstance(model, MonadicProgram)
    latent = _LATENT[program]
    out: list[tuple[float, float]] = []
    for point in _POINTS:
        value = torch.tensor([point], dtype=torch.float64, requires_grad=True)
        sites = {name: torch.as_tensor(data) for name, data in _data(program).items()}
        joint = model.log_joint(torch.zeros(1, 1), {**sites, latent: value}).sum()
        (slope,) = torch.autograd.grad(joint, value)
        oracle = value.detach().reshape(()).requires_grad_()
        expected = _ORACLES[program]({**sites, latent: oracle})
        (expected_slope,) = torch.autograd.grad(expected, oracle)
        assert float(joint) == pytest.approx(float(expected), rel=1e-12, abs=1e-12)
        assert float(slope) == pytest.approx(
            float(expected_slope), rel=1e-10, abs=1e-12
        )
        out.append((float(joint), float(slope)))
    return out


#: The targets that refuse a program, and the kind each refuses under.
_REFUSED: dict[tuple[str, str], str] = {
    ("hmm", "jags"): "let-expr:elementwise-axis-operator:jags",
    ("hmm", "bugs"): "let-expr:elementwise-axis-operator:bugs",
    ("path", "jags"): "let-expr:elementwise-axis-operator:jags",
    ("path", "bugs"): "let-expr:elementwise-axis-operator:bugs",
    ("hmm", "pyro"): "let-expr:LetExprCall:pyro",
}


@pytest.mark.parametrize("program", sorted(_ORACLES))
def test_reference_matches_the_independent_joint(program: str) -> None:
    assert len(_reference(program)) == len(_POINTS)


@pytest.mark.parametrize(
    ("program", "target"),
    [
        (program, target)
        for program in sorted(_ORACLES)
        for target in _NATIVE
        if (program, target) not in _REFUSED
    ],
)
def test_native_targets_render_one_loop_at_any_length(
    program: str, target: str
) -> None:
    short = transpile(parse(_source(program, 6)), target=target).decode()
    long = transpile(parse(_source(program, 600)), target=target).decode()
    # The helper's definition and its one call, at either length.
    assert short.count("_qvr_index_fold(") == 2
    assert long.count("_qvr_index_fold(") == 2
    assert len(long.splitlines()) == len(short.splitlines())


@pytest.mark.parametrize("program", sorted(_ORACLES))
def test_pymc_scan_scores_and_differentiates_in_process(program: str) -> None:
    source = transpile(parse(_source(program, _STEPS[program])), target="pymc")
    namespace: dict[str, Callable[..., pymc.Model] | types.ModuleType] = {
        "pymc": pymc,
        "np": np,
    }
    exec(source.decode(), namespace)
    build = namespace["build_model"]
    assert not isinstance(build, types.ModuleType)
    model = build(**_data(program))
    logp, dlogp = model.compile_logp(), model.compile_dlogp()
    latent = _LATENT[program]
    for point, (joint, slope) in zip(_POINTS, _reference(program), strict=True):
        assert float(logp({latent: point})) == pytest.approx(
            joint, rel=1e-12, abs=1e-12
        )
        assert float(dlogp({latent: point})[0]) == pytest.approx(
            slope, rel=1e-10, abs=1e-12
        )


@pytest.mark.parametrize(
    ("program", "backend"),
    [
        (program, backend)
        for program in sorted(_ORACLES)
        for backend in sorted(_BACKENDS_WITH_IMAGES)
        if (program, backend) not in _REFUSED
    ],
)
def test_target_scores_the_reference_joint(
    program: str, backend: str, scratch: pathlib.Path
) -> None:
    image, ext, script_name = _BACKENDS_WITH_IMAGES[backend]
    if not _docker.image_available(image):
        raise RuntimeError(f"docker image {image!r} not available")
    data = _data(program)
    source = transpile(parse(_source(program, _STEPS[program])), target=backend)
    script = pathlib.Path(__file__).parent / "probes" / "_scripts" / script_name
    latent = _LATENT[program]
    raw = _docker.run_probe(
        image=image,
        script=script,
        source=source,
        source_ext=ext,
        points=[
            {
                "params": {latent: point},
                "data": {
                    name: value.reshape(-1).tolist() for name, value in data.items()
                },
            }
            for point in _POINTS
        ],
        scratch=scratch / program / backend,
        shapes={
            latent: [],
            **{name: list(value.shape) for name, value in data.items()},
        },
        dtypes={latent: "float", **{name: "float" for name in data}},
    )
    _equivalence.assert_log_density_match(
        [joint for joint, _ in _reference(program)],
        [float(value) for value in raw["log_densities"]],
        owed=_offsets.owed_offset(
            backend, parse(_source(program, _STEPS[program])), source
        ),
        atol=_equivalence.adaptive_atol(
            n_obs=sum(value.size for value in data.values())
        ),
        context=f"{backend}@{program}",
    )


@pytest.mark.parametrize(("program", "backend"), sorted(_REFUSED))
def test_target_refuses_under_its_kind(program: str, backend: str) -> None:
    with pytest.raises(UnsupportedConstruct) as caught:
        transpile(parse(_source(program, _STEPS[program])), target=backend)
    expected = _REFUSED[(program, backend)]
    assert any(kind.startswith(expected) for kind in caught.value.kinds), (
        caught.value.kinds
    )
