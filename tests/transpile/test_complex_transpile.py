"""Complex numbers, Fourier transforms and complex families on every target.

Generated Pyro runs in process: a program's log density and its
gradient match the compiled runtime's at every point, and a complex
computation matches the reference arithmetic on Python numbers and on
torch tensors, keeping the gradient, and refuses where the reference
machine refuses. Every other target with a probe image is held to the
same programs in the probe tier, the targets without complex numbers
reading each complex value as the pair of its parts.
"""

from __future__ import annotations

import cmath
import pathlib
from collections.abc import Callable, Iterator
from typing import cast

import pyro
import pytest
import torch

from quivers.dsl import loads, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.transpile._entry import transpile
from tests.transpile import _docker, _equivalence, _offsets
from tests.transpile.test_numeric_equivalence import _BACKENDS_WITH_IMAGES

DTYPE = torch.float64

_SCALAR = """object One : FinSet 1
object Val : Real 1
program p(a : Real) : One -> Val
    let z = complex(a, 2.0)
    let m = re(z * conj(z)) + im(cis(a)) + arg(polar(2.0, a)) + abs(z * 0.5i)
    observe y <- Normal(loc=m, scale=1.0)
    return y
export p
"""

_SPECTRAL = """object One : FinSet 1
object Val : Real 1
program p(x : Real[Fin 8]) : One -> Val
    let spectrum = rdft(x)
    let full = dft(x, n=12, norm="ortho")
    let inverse = idft(full)
    let back = irdft(spectrum, n=8)
    let frequencies = dft_frequencies(n=8, spacing=0.5)
    let half = rdft_frequencies(n=5)
    let m = sum(abs(spectrum)) + sum(re(full * conj(inverse))) + sum(back * frequencies) + sum(half)
    observe y <- Normal(loc=m, scale=1.0)
    return y
export p
"""

_HERMITIAN = """object One : FinSet 1
object Val : Real 1
program p : One -> Val
    let a <- sample Normal(loc=0.0, scale=1.0)
    let h = complex([[4.0, 1.0], [1.0, 3.0]], [[0.0, -a], [a, 0.0]])
    let roots = eigvalsh(h)
    let m = roots[0] + 2.0 * roots[1] + logdet_pd(h)
    observe y <- Normal(loc=m, scale=1.0)
    return y
export p
"""

_RECTANGULAR_SVD = """object One : FinSet 1
object Val : Real 1
program p : One -> Val
    let a <- sample Normal(loc=0.0, scale=1.0)
    let h = complex([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0], [a, 0.0]])
    let f = svd(h, full=true)
    let u = f.u
    let singular = f.s
    let gram = matmul(adjoint(u), u)
    let error = gram - [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    let inverse = pinv(h, 1e-12)
    let residual = matmul(matmul(h, inverse), h) - h
    let diag_error = diagonal(error)
    let edge0 = error[0, 2]
    let edge1 = error[1, 2]
    let last = residual[2, 0]
    let m = singular[0] + 2.0 * singular[1] + sum(re(diag_error * conj(diag_error))) + re(edge0 * conj(edge0) + edge1 * conj(edge1) + last * conj(last))
    observe y <- Normal(loc=m, scale=1.0)
    return y
export p
"""

_COMPUTATIONS = """define f(x : Real) : Real !{} =
    let z = complex(x, x)
    let w = exp(z) / conj(z) + polar(2.0, x) * cis(x)
    return re(z * z) + im(w) + abs(w) + arg(w)

define g(z : Complex, w : Complex) : Complex !{} =
    return sqrt(z) * z / w

define h(r : Real) : Complex !{} =
    return polar(r, 0.5)
"""

_POINTS: dict[str, tuple[float, ...]] = {"a": (0.3, -1.2, 2.0)}
_SIGNAL = torch.linspace(-1.0, 2.0, 8, dtype=DTYPE).sin()


def _namespace(source: str) -> dict[str, object]:
    """The generated Pyro module's names.

    Parameters
    ----------
    source : str
        QVR source.

    Returns
    -------
    dict[str, object]
        The module's globals after it runs.
    """
    namespace: dict[str, object] = {"pyro": pyro}
    exec(transpile(parse(source), target="pyro"), namespace)
    return namespace


def _pyro_score(
    namespace: dict[str, object], argument: torch.Tensor
) -> tuple[float, torch.Tensor]:
    """The generated model's log density at ``y = 1.5`` and its gradient.

    Parameters
    ----------
    namespace : dict[str, object]
        The generated module.
    argument : torch.Tensor
        The program's parameter.

    Returns
    -------
    tuple[float, torch.Tensor]
        The log density and its gradient in the parameter.
    """
    point = argument.detach().clone().requires_grad_()
    model = cast(Callable[..., torch.Tensor], namespace["model"])
    conditioned = pyro.poutine.condition(
        model, data={"y": torch.tensor(1.5, dtype=DTYPE)}
    )
    score = pyro.poutine.trace(conditioned).get_trace(point).log_prob_sum()
    (gradient,) = torch.autograd.grad(score, point)
    return float(score), gradient


def _runtime_score(
    source: str, name: str, argument: torch.Tensor
) -> tuple[float, torch.Tensor]:
    """The compiled runtime's log density at ``y = 1.5`` and its gradient.

    Parameters
    ----------
    source : str
        QVR source.
    name : str
        The program's parameter.
    argument : torch.Tensor
        Its value.

    Returns
    -------
    tuple[float, torch.Tensor]
        The log density and its gradient in the parameter.
    """
    point = argument.detach().clone().requires_grad_()
    joint = loads(source).morphism.log_joint(
        torch.zeros(1, 1, dtype=DTYPE),
        {"y": torch.tensor([1.5], dtype=DTYPE), name: point},
    )
    score = joint.sum()
    (gradient,) = torch.autograd.grad(score, point)
    return float(score), gradient


@pytest.mark.parametrize("a", _POINTS["a"])
def test_pyro_scores_complex_builtins_as_the_runtime_does(a: float) -> None:
    argument = torch.tensor(a, dtype=DTYPE)
    score, gradient = _pyro_score(_namespace(_SCALAR), argument)
    expected, expected_gradient = _runtime_score(_SCALAR, "a", argument)
    assert score == pytest.approx(expected, rel=1e-12, abs=1e-12)
    torch.testing.assert_close(gradient, expected_gradient, rtol=1e-12, atol=1e-12)


@pytest.fixture
def float64_default() -> Iterator[None]:
    """Make float64 torch's default dtype, as the runtime computes in it.

    Yields
    ------
    None
        Control, with the previous default restored afterwards.
    """
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.usefixtures("float64_default")
def test_pyro_scores_fourier_transforms_as_the_runtime_does() -> None:
    namespace = _namespace(_SPECTRAL)
    rendered = transpile(parse(_SPECTRAL), target="pyro")
    text = rendered.decode() if isinstance(rendered, bytes) else rendered
    assert 'torch.fft.fft(x,dim=-1,n=12,norm="ortho"' in text.replace(" ", "")
    score, gradient = _pyro_score(namespace, _SIGNAL)
    expected, expected_gradient = _runtime_score(_SPECTRAL, "x", _SIGNAL)
    assert score == pytest.approx(expected, rel=1e-12, abs=1e-12)
    torch.testing.assert_close(gradient, expected_gradient, rtol=1e-12, atol=1e-12)


def _f(x: complex | float) -> float:
    """``f`` of ``_COMPUTATIONS`` in Python's complex arithmetic.

    Parameters
    ----------
    x : complex | float
        The argument.

    Returns
    -------
    float
        The value.
    """
    z = complex(x, x)
    w = cmath.exp(z) / z.conjugate() + cmath.rect(2.0, x.real) * cmath.rect(1.0, x.real)
    return (z * z).real + w.imag + abs(w) + cmath.phase(w)


def test_pyro_complex_computations_match_complex_arithmetic() -> None:
    namespace = _namespace(_COMPUTATIONS)
    f = cast(Callable[..., float], namespace["qiec_f"])
    g = cast(Callable[..., complex], namespace["qiec_g"])
    for x in (0.7, -1.3):
        assert f(x) == pytest.approx(_f(x), rel=1e-14)
    assert g(1 + 2j, 0.5 - 1j) == pytest.approx(
        cmath.sqrt(1 + 2j) * (1 + 2j) / (0.5 - 1j), rel=1e-14
    )


def test_pyro_complex_computations_keep_torch_gradients() -> None:
    namespace = _namespace(_COMPUTATIONS)
    f = cast(Callable[..., torch.Tensor], namespace["qiec_f"])
    x = torch.tensor(0.7, dtype=DTYPE, requires_grad=True)
    value = f(x)
    assert isinstance(value, torch.Tensor)
    (gradient,) = torch.autograd.grad(value, x)
    reference = torch.tensor(0.7, dtype=DTYPE, requires_grad=True)
    z = torch.complex(reference, reference)
    one = torch.ones((), dtype=DTYPE)
    w = torch.exp(z) / torch.conj(z) + torch.polar(2.0 * one, reference) * torch.polar(
        one, reference
    )
    expected = (z * z).real + w.imag + w.abs() + w.angle()
    (expected_gradient,) = torch.autograd.grad(expected, reference)
    assert float(value) == pytest.approx(float(expected), rel=1e-14)
    torch.testing.assert_close(gradient, expected_gradient, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("zero", [0j, torch.zeros((), dtype=torch.complex128)])
def test_pyro_complex_division_refuses_zero(zero: complex | torch.Tensor) -> None:
    g = cast(Callable[..., complex], _namespace(_COMPUTATIONS)["qiec_g"])
    with pytest.raises(ZeroDivisionError, match="div_complex"):
        g(1 + 1j, zero)


@pytest.mark.parametrize("modulus", [-1.0, torch.tensor(-1.0, dtype=DTYPE)])
def test_pyro_polar_refuses_a_negative_modulus(modulus: float | torch.Tensor) -> None:
    h = cast(Callable[..., complex], _namespace(_COMPUTATIONS)["qiec_h"])
    with pytest.raises(ValueError, match="nonnegative modulus"):
        h(modulus)


#: A complex normal latent, drawn by every target as the multivariate
#: normal of its coordinates (its real parts, then its imaginary parts).
_FAMILY = """object Dim : FinSet 2
object One : FinSet 1
object Val : Real 1
program p(mu : Real[Fin Dim]) : One -> Val
    let z <- sample ComplexNormal(loc=mu, covariance_matrix=[[2.0, 0.5], [0.5, 1.0]], pseudo_covariance=[[0.3, 0.1], [0.1, -0.2]]) [over=Dim]
    let m = sum(abs(z))
    observe y <- Normal(loc=m, scale=1.0)
    return y
export p
"""

_MU = torch.tensor([0.4, -0.7], dtype=DTYPE)
_LATENTS = (
    torch.tensor([0.1 - 0.4j, 0.7 + 0.2j], dtype=torch.complex128),
    torch.tensor([-1.3 + 0.9j, 0.05 - 2.0j], dtype=torch.complex128),
)


def test_real_matrix_literals_are_checked_in_the_complex_family() -> None:
    """Real entries embed into complex matrices but still require symmetry."""
    loads(_FAMILY)
    with pytest.raises(QiecDiagnosticError, match="complex symmetric matrix"):
        loads(_FAMILY.replace("[0.1, -0.2]", "[0.6, -0.2]"))


def _family_score(z: torch.Tensor) -> float:
    """The compiled runtime's log joint of `_FAMILY` at ``z``, ``y = 1.5``.

    Parameters
    ----------
    z : torch.Tensor
        The complex latent.

    Returns
    -------
    float
        The log joint.
    """
    joint = loads(_FAMILY).morphism.log_joint(
        torch.zeros(1, 1, dtype=DTYPE),
        {"mu": _MU, "z": z, "y": torch.tensor([1.5], dtype=DTYPE)},
    )
    return float(joint.sum())


#: A probe case: QVR source, the probe's points, the shape of each site,
#: and the compiled runtime's log density at each point.
type _ProbeCase = tuple[
    str,
    list[dict[str, dict[str, list[float] | float]]],
    dict[str, list[int]],
    list[float],
]


def _probe_case(name: str) -> _ProbeCase:
    """A probe case by name.

    Parameters
    ----------
    name : str
        ``scalar``, ``spectral`` or ``family``.

    Returns
    -------
    _ProbeCase
        The case.
    """
    if name in ("hermitian", "rectangular-svd"):
        source = _HERMITIAN if name == "hermitian" else _RECTANGULAR_SVD
        samples = (0.0, 0.75, -1.5)
        return (
            source,
            [{"params": {"a": a}, "data": {"y": 1.5}} for a in samples],
            {"a": [], "y": []},
            [
                _runtime_score(source, "a", torch.tensor(a, dtype=DTYPE))[0]
                for a in samples
            ],
        )
    if name == "family":
        return (
            _FAMILY,
            [
                {
                    "params": {"z": torch.cat((z.real, z.imag)).tolist()},
                    "data": {"mu": _MU.tolist(), "y": 1.5},
                }
                for z in _LATENTS
            ],
            {"z": [4], "mu": [2], "y": []},
            [_family_score(z) for z in _LATENTS],
        )
    source, parameter, points = {
        "scalar": (_SCALAR, "a", [torch.tensor(a, dtype=DTYPE) for a in _POINTS["a"]]),
        "spectral": (_SPECTRAL, "x", [_SIGNAL, 0.5 * _SIGNAL.flip(0)]),
    }[name]
    return (
        source,
        [
            {"params": {}, "data": {parameter: point.tolist(), "y": 1.5}}
            for point in points
        ],
        {parameter: list(points[0].shape), "y": []},
        [_runtime_score(source, parameter, point)[0] for point in points],
    )


#: The targets each probe case runs on: every target with a probe image,
#: except that BUGS and JAGS lift no elementwise arithmetic over a
#: vector inside a ``let``, which the transforms' real form is.
_PROBED = ("gen", "numpyro", "pyro", "stan", "turing", "pymc", "edward2", "webppl")


@pytest.mark.parametrize(
    ("target", "case"),
    [
        *((target, "scalar") for target in (*_PROBED, "bugs", "jags")),
        *((target, "spectral") for target in _PROBED),
        *((target, "family") for target in (*_PROBED, "bugs", "jags")),
        ("stan", "hermitian"),
        ("stan", "rectangular-svd"),
    ],
)
def test_target_scores_complex_programs_as_the_runtime_does(
    target: str, case: str, scratch: pathlib.Path
) -> None:
    source, points, shapes, expected = _probe_case(case)
    image, ext, script_name = _BACKENDS_WITH_IMAGES[target]
    if not _docker.probe_available(image):
        raise RuntimeError(f"docker image {image!r} not available")
    raw = _docker.run_probe(
        image=image,
        script=pathlib.Path(__file__).parent / "probes" / "_scripts" / script_name,
        source=transpile(parse(source), target=target),
        source_ext=ext,
        points=points,
        scratch=scratch / target,
        timeout=600.0,
        shapes=shapes,
        dtypes=dict.fromkeys(shapes, "float"),
    )
    _equivalence.assert_log_density_match(
        expected,
        [float(value) for value in raw["log_densities"]],
        owed=_offsets.owed_offset(
            target, parse(source), transpile(parse(source), target=target)
        ),
        atol=_equivalence.adaptive_atol(n_obs=1),
        context=f"{target}@complex-{case}",
    )


@pytest.mark.parametrize("target", ["webppl"])
def test_target_samples_complex_coordinates_as_an_array(
    target: str, scratch: pathlib.Path
) -> None:
    """A native complex-family draw feeds scalar indexing inside inference.

    Parameters
    ----------
    target : str
        The WebPPL probe target.
    scratch : pathlib.Path
        The container's writable fixture directory.
    """
    image, _, _ = _BACKENDS_WITH_IMAGES[target]
    source = transpile(parse(_FAMILY), target=target)
    (scratch / "model.wppl").write_bytes(
        source
        + b"""
var posterior = Infer({method: "SMC", particles: 2}, function() {
  return model(1.5, [0.4, -0.7]);
});
console.log(JSON.stringify(posterior.support()));
"""
    )
    script = scratch / "sample_model.py"
    script.write_text(
        """import json
from pathlib import Path
import subprocess
import sys

if sys.platform == "emscripten":
    from tests.transpile._webppl import run_webppl
    result = run_webppl(Path("model.wppl"), check=False)
else:
    result = subprocess.run(
        ["webppl", "model.wppl"], capture_output=True, text=True, timeout=60
    )
if result.returncode:
    raise RuntimeError(result.stderr)
support = next(line for line in result.stdout.splitlines() if line.startswith("["))
Path("result.json").write_text(json.dumps(json.loads(support)))
"""
    )
    result = _docker.run_probe_script(
        image=image, script=script, scratch=scratch, timeout=120
    )
    assert result == [1.5]


@pytest.mark.parametrize("target", ["gen", "turing"])
def test_julia_targets_load_fftw_only_where_a_transform_is_called(target: str) -> None:
    spectral = transpile(parse(_SPECTRAL), target=target)
    assert b"using FFTW" in spectral
    assert b'qvr_dft(x, 12, "ortho")' in spectral
    assert b"using FFTW" not in transpile(parse(_SCALAR), target=target)
