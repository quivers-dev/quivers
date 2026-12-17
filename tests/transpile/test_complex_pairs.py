"""Targets without complex numbers compute them as pairs of reals.

PyMC, Edward2, WebPPL, Church, BUGS and JAGS declare no complex values,
so the planner rewrites each complex value of a checked module as the
pair of its real and imaginary parts (`quivers.qiec.complex_pairs`)
before any of them renders it. PyMC runs here, so its programs are
pinned in process against the compiled runtime, scores and gradients
alike, at points on and off every branch cut the formulas carry; the
other targets are pinned by the probe tier.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from types import ModuleType

import numpy as np
import pymc
import pytensor.tensor as pt
import pytest
import torch

from quivers.dsl import loads, parse
from quivers.qiec import complex_pairs
from quivers.qiec.complex_pairs import mentions_complex
from quivers.qiec.terms import Value
from quivers.transpile._entry import transpile
from quivers.transpile.plan import Lower, checked_module

from .test_complex_transpile import _SIGNAL, _SPECTRAL

DTYPE = torch.float64

#: The targets without complex numbers, which read them as real pairs.
_PAIR_TARGETS = ("pymc", "edward2", "webppl", "church", "bugs", "jags")

#: Every complex primitive at a latent ``a``: ``n`` sits on the negative
#: real axis (zero at ``a = 5``), where ``sqrt``, ``log`` and ``arg``
#: take their branch cuts, and ``z / w`` and ``pow`` read both parts.
_PRIMITIVES = """object One : FinSet 1
object Val : Real 1
program p : One -> Val
    let a <- sample Normal(loc=0.0, scale=2.0)
    let z = complex(a, 0.7)
    let w = polar(1.3, a)
    let n = complex(a - 5.0, 0.0)
    let e1 = re(exp(z)) + im(log(z)) + re(sqrt(z)) + im(sqrt(n)) + re(sqrt(n))
    let e2 = re(pow(z, w)) + im(pow(z, w)) + im(sin(z)) + re(cos(z)) + im(tan(z))
    let e3 = re(sinh(z)) + im(cosh(z)) + re(tanh(z)) + im(tanh(z)) + re(z / w) + im(reciprocal(z))
    let e4 = arg(n) + arg(z) + arg(conj(z)) + abs(z - w) + re(square(z)) + im(-z) + arg(cis(a))
    let e5 = select(z == w, 1.0, 0.0) + select(z != w, 2.0, 0.0) + im(log(n))
    let m = e1 + e2 + e3 + e4 + e5
    observe y <- Normal(loc=m, scale=1.0)
    return y
export p
"""

#: Points off the cuts, on the negative axis, and at ``n = 0``.
_A = (0.3, -1.2, 2.0, 0.0, 4.5)

_SCALAR = """object One : FinSet 1
object Val : Real 1
program p(a : Real) : One -> Val
    let z = complex(a, 2.0)
    let m = re(z * conj(z)) + im(cis(a)) + arg(polar(2.0, a)) + abs(z * 0.5i)
    observe y <- Normal(loc=m, scale=1.0)
    return y
export p
"""


@pytest.fixture
def float64_default() -> Iterator[None]:
    """Make float64 torch's default dtype, as the runtime computes in it."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(DTYPE)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _runtime(source: str, sites: dict[str, torch.Tensor]) -> tuple[float, torch.Tensor]:
    """The compiled runtime's log joint and its gradient in the first site.

    Parameters
    ----------
    source : str
        QVR source.
    sites : dict[str, torch.Tensor]
        The values of the program's sites, the differentiated one first.

    Returns
    -------
    tuple[float, torch.Tensor]
        The log joint and its gradient.
    """
    name = next(iter(sites))
    point = sites[name].detach().clone().requires_grad_()
    joint = loads(source).morphism.log_joint(
        torch.zeros(1, 1, dtype=DTYPE), {**sites, name: point}
    )
    score = joint.sum()
    (gradient,) = torch.autograd.grad(score, point)
    return float(score), gradient


def _pymc_model(source: str) -> Callable[..., pymc.Model]:
    """The ``build_model`` of the PyMC program a source transpiles to.

    Parameters
    ----------
    source : str
        QVR source.

    Returns
    -------
    Callable[..., pymc.Model]
        The model builder.
    """
    namespace: dict[str, ModuleType | Callable[..., pymc.Model]] = {
        "pymc": pymc,
        "np": np,
        "pt": pt,
    }
    exec(transpile(parse(source), target="pymc").decode(), namespace)
    builder = namespace["build_model"]
    assert callable(builder)
    return builder


def _pymc_latent_score(source: str, a: float) -> tuple[float, float]:
    """The PyMC log density and its derivative at a latent ``a``, ``y = 1.5``.

    Parameters
    ----------
    source : str
        QVR source with one scalar latent ``a``.
    a : float
        The latent's value.

    Returns
    -------
    tuple[float, float]
        The log density and its derivative in ``a``.
    """
    model = _pymc_model(source)(y=np.asarray(1.5))
    point = {"a": np.asarray(a)}
    score = float(model.compile_logp(sum=True)(point))
    (gradient,) = model.compile_dlogp()(point)
    return score, float(gradient)


@pytest.mark.parametrize("target", _PAIR_TARGETS)
def test_targets_without_complex_numbers_render_complex_values(target: str) -> None:
    rendered = transpile(parse(_SCALAR), target=target).decode()
    assert "0.5j" not in rendered and "to_complex" not in rendered


def test_only_the_target_projection_eliminates_complex_types() -> None:
    source = parse(_PRIMITIVES)
    module = checked_module(source, target="pymc")
    assert module is not None and mentions_complex(module)
    plan, prepared = Lower()._forward_prepared(source, target="pymc", optimize=True)
    assert plan.checked_module() == module
    assert not mentions_complex(prepared.module)
    assert plan.module == prepared.projection


@pytest.mark.usefixtures("float64_default")
@pytest.mark.parametrize("a", _A)
def test_pymc_scores_every_complex_primitive_as_the_runtime_does(a: float) -> None:
    expected, expected_gradient = _runtime(
        _PRIMITIVES,
        {"a": torch.tensor([a], dtype=DTYPE), "y": torch.tensor([1.5], dtype=DTYPE)},
    )
    score, gradient = _pymc_latent_score(_PRIMITIVES, a)
    if np.isinf(expected):
        # ``log(0)`` at ``n = 0``: both sides score the observation as
        # impossible.
        assert score == expected
        return
    assert score == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert gradient == pytest.approx(float(expected_gradient), rel=1e-10, abs=1e-10)


@pytest.mark.usefixtures("float64_default")
def test_pymc_differentiates_the_square_root_on_its_branch_cut() -> None:
    """Use the tensor runtime's derivative of the selected principal branch."""
    source = """object One : FinSet 1
object Val : Real 1
program p : One -> Val
    let a <- sample Normal(loc=0.0, scale=2.0)
    let root = sqrt(complex(-2.0, a))
    let m = re(root) + im(root)
    observe y <- Normal(loc=m, scale=1.0)
    return y
export p
"""
    expected, expected_gradient = _runtime(
        source,
        {"a": torch.zeros(1, dtype=DTYPE), "y": torch.tensor([1.5], dtype=DTYPE)},
    )
    score, gradient = _pymc_latent_score(source, 0.0)
    assert score == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert gradient == pytest.approx(float(expected_gradient), rel=1e-10, abs=1e-10)


@pytest.mark.usefixtures("float64_default")
@pytest.mark.parametrize("signal", [_SIGNAL, 0.5 * _SIGNAL.flip(0)])
def test_pymc_scores_the_fourier_transforms_as_the_runtime_does(
    signal: torch.Tensor,
) -> None:
    expected, _ = _runtime(
        _SPECTRAL,
        {"x": signal.to(DTYPE), "y": torch.tensor([1.5], dtype=DTYPE)},
    )
    model = _pymc_model(_SPECTRAL)(x=signal.numpy(), y=np.asarray(1.5))
    score = float(model.compile_logp(sum=True)({}))
    assert score == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.usefixtures("float64_default")
def test_the_pin_rejects_an_argument_without_its_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``atan(b / a)`` agrees with ``arg`` only in the right half-plane."""

    def naive(builder: complex_pairs._Builder, parts: tuple[Value, ...]) -> Value:
        return builder.apply("atan", builder.div(parts[1], parts[0]))

    monkeypatch.setitem(complex_pairs._FORMULAS, "arg", naive)
    expected, _ = _runtime(
        _PRIMITIVES,
        {
            "a": torch.tensor([-1.2], dtype=DTYPE),
            "y": torch.tensor([1.5], dtype=DTYPE),
        },
    )
    score, _ = _pymc_latent_score(_PRIMITIVES, -1.2)
    assert score != pytest.approx(expected, rel=1e-12, abs=1e-12)
