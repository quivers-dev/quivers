"""Complex families drawn through the multivariate normal of their coordinates.

A complex normal vector's coordinates, its real parts and then its
imaginary parts, are jointly normal, so every target draws a
``ComplexNormal`` as that ``MultivariateNormal`` at the same site and
reads the vector off the coordinates (`quivers.qiec.complex_laws`).
Pyro and PyMC run here, so their programs are pinned in process against
the compiled runtime, the log joint and its gradient in the
coordinates alike, for each way of stating the law: a covariance, a
lower factor, a pseudo-covariance, a complex covariance, a batch of
draws, and an observed complex vector. Every other target is pinned by
the probe tier.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from types import ModuleType

import numpy as np
import pymc
import pyro
import pytensor.tensor as pt
import pytest
import torch

from quivers.dsl import loads, parse
from quivers.qiec import complex_laws
from quivers.qiec.terms import Value
from quivers.transpile._entry import transpile

DTYPE = torch.float64

_OBSERVED = """object Dim : FinSet 2
object One : FinSet 1
object ComplexValues : Complex 1

program p(w : Complex[Fin Dim], mu : Complex[Fin Dim]) : One -> ComplexValues
    let z <- sample ComplexNormal(loc=mu, covariance_matrix=[[1.0, 0.0], [0.0, 1.0]]) [over=Dim]
    observe w <- ComplexNormal(loc=z, covariance_matrix=[[0.5, 0.0], [0.0, 0.5]]) [over=Dim]
    return z
export p
"""

_FACTORED = """object Dim : FinSet 2
object One : FinSet 1
object ComplexValues : Complex 1

program p(w : Complex[Fin Dim], mu : Complex[Fin Dim], factor : Complex[Fin Dim, Fin Dim], relation : Complex[Fin Dim, Fin Dim], noise : Complex[Fin Dim, Fin Dim]) : One -> ComplexValues
    let z <- sample ComplexNormal(loc=mu, scale_tril=factor, pseudo_covariance=relation) [over=Dim]
    observe w <- ComplexNormal(loc=z, covariance_matrix=noise) [over=Dim]
    return z
export p
"""

_BATCHED = """object Dim : FinSet 2
object G : FinSet 3
object One : FinSet 1
object Values : Real 1

program p(mu : Complex[Fin G, Fin Dim], noise : Complex[Fin Dim, Fin Dim]) : One -> Values
    let z:G <- sample ComplexNormal(loc=mu, covariance_matrix=noise) [over=Dim,iid_over=G]
    let m = sum(abs(z))
    observe y <- Normal(loc=m, scale=1.0)
    return y
export p
"""


def _complex(*values: complex | list[complex]) -> torch.Tensor:
    """A complex128 tensor.

    Parameters
    ----------
    *values : complex | list[complex]
        The entries, or the rows.

    Returns
    -------
    torch.Tensor
        The tensor.
    """
    return torch.tensor(values, dtype=torch.complex128)


_W = _complex(0.3 + 0.2j, -1.0 + 1.5j)
_MU = _complex(1j, 0.5)
_NOISE = _complex([0.7, 0.1 - 0.2j], [0.1 + 0.2j, 0.9])

#: Each program's inputs and two of its latent ``z``.
_CASES: dict[str, tuple[str, dict[str, torch.Tensor], tuple[torch.Tensor, ...]]] = {
    "observed": (
        _OBSERVED,
        {"w": _W, "mu": _MU},
        (_complex(0.1 - 0.4j, 0.7 + 0.2j), _complex(-1.3 + 0.9j, 0.05 - 2.0j)),
    ),
    "factored": (
        _FACTORED,
        {
            "w": _W,
            "mu": _MU,
            "factor": _complex([1.2, 0], [0.3 - 0.4j, 0.8]),
            "relation": _complex([0.2 + 0.1j, 0.05j], [0.05j, -0.1]),
            "noise": _NOISE,
        },
        (_complex(0.1 - 0.4j, 0.7 + 0.2j), _complex(-1.3 + 0.9j, 0.05 - 2.0j)),
    ),
    "batched": (
        _BATCHED,
        {
            "mu": _complex([1j, 0.5], [0.2, -0.3 + 0.1j], [0.0, 1.0]),
            "noise": _NOISE,
            "y": torch.tensor([1.5, -0.5, 0.25], dtype=DTYPE),
        },
        (
            _complex([0.3 + 0.1j, -0.2j], [1.1, 0.4 - 0.4j], [-0.6 + 0.2j, 0.9j]),
            _complex([-1.0j, 0.5], [0.2 + 0.2j, -1.3], [0.7 - 0.1j, 0.0]),
        ),
    ),
}


@pytest.fixture
def float64_default() -> Iterator[None]:
    """Make float64 torch's default dtype, as the runtime computes in it."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(DTYPE)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _coordinates(z: torch.Tensor) -> torch.Tensor:
    """A complex vector's coordinates: its real parts, then imaginary.

    Parameters
    ----------
    z : torch.Tensor
        A complex tensor.

    Returns
    -------
    torch.Tensor
        The real tensor with the last axis doubled.
    """
    return torch.cat((z.real, z.imag), -1)


def _runtime(
    source: str, inputs: Mapping[str, torch.Tensor], z: torch.Tensor
) -> tuple[float, torch.Tensor]:
    """The compiled runtime's log joint and its gradient in the coordinates.

    Parameters
    ----------
    source : str
        QVR source.
    inputs : Mapping[str, torch.Tensor]
        The program's inputs.
    z : torch.Tensor
        The complex latent.

    Returns
    -------
    tuple[float, torch.Tensor]
        The log joint and its gradient in the real and imaginary parts.
    """
    point = z.detach().clone().requires_grad_()
    joint = loads(source).morphism.log_joint(
        torch.zeros(1, 1, dtype=DTYPE), {**inputs, "z": point}
    )
    score = joint.sum()
    (gradient,) = torch.autograd.grad(score, point)
    return float(score), _coordinates(gradient)


def _pyro(
    source: str, inputs: Mapping[str, torch.Tensor], z: torch.Tensor
) -> tuple[float, torch.Tensor]:
    """Generated Pyro's log joint and its gradient at the coordinates.

    Parameters
    ----------
    source : str
        QVR source.
    inputs : Mapping[str, torch.Tensor]
        The program's inputs, in its parameter order.
    z : torch.Tensor
        The complex latent.

    Returns
    -------
    tuple[float, torch.Tensor]
        The log joint and its gradient.
    """
    namespace: dict[str, ModuleType | Callable[..., torch.Tensor]] = {"pyro": pyro}
    exec(transpile(parse(source), target="pyro"), namespace)
    model = namespace["model"]
    assert callable(model)
    point = _coordinates(z).detach().clone().requires_grad_()
    observed = {name: value for name, value in inputs.items() if name == "y"}
    arguments = [value for name, value in inputs.items() if name != "y"]
    conditioned = pyro.poutine.condition(model, data={"z": point, **observed})
    score = pyro.poutine.trace(conditioned).get_trace(*arguments).log_prob_sum()
    (gradient,) = torch.autograd.grad(score, point)
    return float(score), gradient


def _pymc(
    source: str, inputs: Mapping[str, torch.Tensor], z: torch.Tensor
) -> tuple[float, torch.Tensor]:
    """Generated PyMC's log density and its gradient at the coordinates.

    PyMC has no complex numbers, so a complex input is passed as the
    array of its real and imaginary parts along a leading axis.

    Parameters
    ----------
    source : str
        QVR source.
    inputs : Mapping[str, torch.Tensor]
        The program's inputs.
    z : torch.Tensor
        The complex latent.

    Returns
    -------
    tuple[float, torch.Tensor]
        The log density and its gradient.
    """
    namespace: dict[str, ModuleType | Callable[..., pymc.Model]] = {
        "pymc": pymc,
        "np": np,
        "pt": pt,
    }
    exec(transpile(parse(source), target="pymc").decode(), namespace)
    builder = namespace["build_model"]
    assert callable(builder)
    model = builder(
        **{
            name: np.stack((value.real.numpy(), value.imag.numpy()))
            if value.is_complex()
            else value.numpy()
            for name, value in inputs.items()
        }
    )
    point = {"z": _coordinates(z).numpy()}
    score = float(model.compile_logp(sum=True)(point))
    gradient = torch.as_tensor(model.compile_dlogp()(point)).reshape(
        _coordinates(z).shape
    )
    return score, gradient


@pytest.mark.usefixtures("float64_default")
@pytest.mark.parametrize("target", ["pyro", "pymc"])
@pytest.mark.parametrize("case", sorted(_CASES))
@pytest.mark.parametrize("draw", [0, 1])
def test_complex_normal_draws_score_as_the_runtime_does(
    target: str, case: str, draw: int
) -> None:
    source, inputs, latents = _CASES[case]
    expected, expected_gradient = _runtime(source, inputs, latents[draw])
    score, gradient = {"pyro": _pyro, "pymc": _pymc}[target](
        source, inputs, latents[draw]
    )
    assert score == pytest.approx(expected, rel=1e-12, abs=1e-12)
    torch.testing.assert_close(gradient, expected_gradient, rtol=1e-10, atol=1e-10)


@pytest.mark.usefixtures("float64_default")
def test_the_pin_rejects_a_construction_without_the_pseudo_covariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The circular law in place of the improper one scores differently."""
    construct = complex_laws._CONSTRUCTIONS["ComplexNormal"]

    def circular(
        terms: complex_laws._Terms,
        arguments: dict[str, Value],
        extents: tuple[int, ...],
    ) -> tuple[tuple[str, Value], ...]:
        arguments = {k: v for k, v in arguments.items() if k != "pseudo_covariance"}
        return construct(terms, arguments, extents)

    monkeypatch.setitem(complex_laws._CONSTRUCTIONS, "ComplexNormal", circular)
    source, inputs, latents = _CASES["factored"]
    expected, _ = _runtime(source, inputs, latents[0])
    score, _ = _pyro(source, inputs, latents[0])
    assert score != pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_the_draw_keeps_its_site() -> None:
    rendered = transpile(parse(_OBSERVED), target="pyro").decode()
    assert 'pyro.sample("z"' in rendered and "MultivariateNormal" in rendered
