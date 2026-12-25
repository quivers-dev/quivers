"""ComplexNormal and ComplexWishart against independent references.

The complex normal is checked against SciPy's multivariate normal on the
real embedding ``(Re z, Im z)`` and against the circular closed form; the
complex Wishart against SciPy's gamma law when ``p = 1`` and against
Goodman's density evaluated here with NumPy. Samplers are checked by their
first two moments at a fixed seed with pinned Monte Carlo tolerances.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.special as sp
import scipy.stats as st
import torch

from quivers.continuous._complex import ComplexNormal, ComplexWishart
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads, parse
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec.program_runtime import run_program

_RNG = np.random.default_rng(3)
_N = 3
_G = _RNG.standard_normal((_N, _N)) + 1j * _RNG.standard_normal((_N, _N))
_GAMMA = _G @ _G.conj().T + _N * np.eye(_N)
_MU = _RNG.standard_normal(_N) + 1j * _RNG.standard_normal(_N)
_S = _RNG.standard_normal((_N, _N)) + 1j * _RNG.standard_normal((_N, _N))
_PSEUDO = 0.3 * (_S + _S.T)
_POINTS = _RNG.standard_normal((5, _N)) + 1j * _RNG.standard_normal((5, _N))


def _embedding(gamma: np.ndarray, pseudo: np.ndarray) -> np.ndarray:
    return 0.5 * np.block(
        [
            [(gamma + pseudo).real, (pseudo - gamma).imag],
            [(gamma + pseudo).imag, (gamma - pseudo).real],
        ]
    )


def _t(value: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(value)


def test_circular_density_matches_the_closed_form_and_the_real_embedding():
    law = ComplexNormal(_t(_MU), covariance_matrix=_t(_GAMMA))
    got = law.log_prob(_t(_POINTS)).numpy()
    residual = _POINTS - _MU
    quadratic = np.einsum(
        "bi,ij,bj->b", residual.conj(), np.linalg.inv(_GAMMA), residual
    ).real
    closed = -_N * math.log(math.pi) - np.linalg.slogdet(_GAMMA)[1] - quadratic
    np.testing.assert_allclose(got, closed, rtol=0, atol=1e-12)
    embedded = st.multivariate_normal.logpdf(
        np.concatenate([_POINTS.real, _POINTS.imag], -1),
        np.concatenate([_MU.real, _MU.imag]),
        _embedding(_GAMMA, np.zeros_like(_GAMMA)),  # pyright: ignore[reportArgumentType]  # SciPy stubs type cov as int
    )
    np.testing.assert_allclose(got, embedded, rtol=0, atol=1e-12)
    factor = np.linalg.cholesky(_GAMMA)
    by_factor = ComplexNormal(_t(_MU), scale_tril=_t(factor)).log_prob(_t(_POINTS))
    np.testing.assert_allclose(by_factor.numpy(), got, rtol=0, atol=1e-12)


def test_improper_density_matches_the_real_embedding():
    law = ComplexNormal(
        _t(_MU), covariance_matrix=_t(_GAMMA), pseudo_covariance=_t(_PSEUDO)
    )
    expected = st.multivariate_normal.logpdf(
        np.concatenate([_POINTS.real, _POINTS.imag], -1),
        np.concatenate([_MU.real, _MU.imag]),
        _embedding(_GAMMA, _PSEUDO),  # pyright: ignore[reportArgumentType]  # SciPy stubs type cov as int
    )
    np.testing.assert_allclose(
        law.log_prob(_t(_POINTS)).numpy(), expected, rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("pseudo", [None, _PSEUDO])
def test_complex_normal_draws_have_the_declared_moments(pseudo):
    torch.manual_seed(11)
    law = ComplexNormal(
        _t(_MU),
        covariance_matrix=_t(_GAMMA),
        pseudo_covariance=None if pseudo is None else _t(pseudo),
    )
    draws = law.rsample(torch.Size((200_000,))).numpy()
    centred = draws - _MU
    covariance = centred.T @ centred.conj() / len(draws)
    relation = centred.T @ centred / len(draws)
    scale = np.abs(_GAMMA).max()
    # 200000 draws: the Monte Carlo standard error of each entry is about
    # scale / 450, so 0.02 * scale is above four standard errors
    np.testing.assert_allclose(draws.mean(0), _MU, atol=0.02 * scale)
    np.testing.assert_allclose(covariance, _GAMMA, atol=0.02 * scale)
    expected = np.zeros_like(_GAMMA) if pseudo is None else pseudo
    np.testing.assert_allclose(relation, expected, atol=0.02 * scale)


def _goodman(df: float, sigma: np.ndarray, value: np.ndarray) -> float:
    size = sigma.shape[0]
    return (
        (df - size) * np.linalg.slogdet(value)[1]
        - np.trace(np.linalg.solve(sigma, value)).real
        - df * np.linalg.slogdet(sigma)[1]
        - size * (size - 1) / 2 * math.log(math.pi)
        - sum(sp.gammaln(df - k) for k in range(size))
    )


def test_complex_wishart_density_matches_goodman_and_the_gamma_case():
    df = 5.5
    values = []
    for _ in range(4):
        draw = _RNG.standard_normal((_N, 8)) + 1j * _RNG.standard_normal((_N, 8))
        values.append(draw @ draw.conj().T)
    stacked = np.stack(values)
    law = ComplexWishart(
        torch.tensor(df, dtype=torch.float64), covariance_matrix=_t(_GAMMA)
    )
    got = law.log_prob(_t(stacked)).numpy()
    expected = [_goodman(df, _GAMMA, value) for value in values]
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)
    scalar = ComplexWishart(
        torch.tensor(3.2, dtype=torch.float64),
        covariance_matrix=torch.tensor([[1.7 + 0j]], dtype=torch.complex128),
    )
    points = np.array([0.3, 1.0, 6.5])
    np.testing.assert_allclose(
        scalar.log_prob(torch.tensor(points + 0j).reshape(3, 1, 1)).numpy(),
        st.gamma.logpdf(points, 3.2, scale=1.7),
        rtol=0,
        atol=1e-12,
    )


def test_complex_wishart_draws_have_the_declared_mean_and_are_hermitian():
    torch.manual_seed(5)
    df = 4.5
    law = ComplexWishart(
        torch.tensor(df, dtype=torch.float64), covariance_matrix=_t(_GAMMA)
    )
    draws = law.rsample(torch.Size((100_000,))).numpy()
    np.testing.assert_allclose(draws, np.conj(np.swapaxes(draws, -1, -2)), atol=1e-12)
    assert (np.linalg.eigvalsh(draws[:100]) > 0).all()
    # Var(W_ij) = df |Sigma_ij|^2-ish, bounded by df * max|Sigma|^2: 100000
    # draws give a standard error near 0.007 * df * max|Sigma|
    np.testing.assert_allclose(
        draws.mean(0), df * _GAMMA, atol=0.03 * df * np.abs(_GAMMA).max()
    )


def test_densities_differentiate_in_every_argument():
    cholesky = np.linalg.cholesky(_GAMMA)
    loc = _t(_MU).clone().requires_grad_()
    strict = _t(np.tril(cholesky, -1)).clone().requires_grad_()
    diagonal = _t(np.diag(cholesky).real.copy()).requires_grad_()
    point = _t(_POINTS[:2]).clone().requires_grad_()

    def factor(lower: torch.Tensor, diag: torch.Tensor) -> torch.Tensor:
        return lower.tril(-1) + torch.diag_embed(diag.to(lower.dtype))

    assert torch.autograd.gradcheck(
        lambda m, f, d, z: ComplexNormal(m, scale_tril=factor(f, d)).log_prob(z),
        (loc, strict, diagonal, point),
    )
    df = torch.tensor(5.0, dtype=torch.float64, requires_grad=True)
    value = _t(_GAMMA * 2.0).clone().requires_grad_()

    def wishart(
        d: torch.Tensor, f: torch.Tensor, g: torch.Tensor, w: torch.Tensor
    ) -> torch.Tensor:
        hermitian = 0.5 * (w + w.mH)
        return ComplexWishart(d, scale_tril=factor(f, g)).log_prob(hermitian)

    assert torch.autograd.gradcheck(wishart, (df, strict, diagonal, value))


@pytest.mark.parametrize(
    "build",
    [
        lambda: ComplexNormal(_t(_MU)),
        lambda: ComplexNormal(_t(_MU), covariance_matrix=_t(-_GAMMA)),
        lambda: ComplexNormal(
            _t(_MU),
            covariance_matrix=_t(_GAMMA),
            pseudo_covariance=_t(5.0 * _GAMMA.real + 0j),
        ),
        lambda: ComplexWishart(torch.tensor(1.5), covariance_matrix=_t(_GAMMA)),
        lambda: ComplexWishart(torch.tensor(5.0)),
    ],
)
def test_ill_posed_parameters_are_refused(build):
    with pytest.raises(ValueError):
        build()


_PROGRAM = """object Dim : FinSet 2
object Row : FinSet 2
object Col : FinSet 2
object One : FinSet 1
object ComplexValues : Complex 1

program normal(mu : Complex[Fin Dim]) : One -> ComplexValues
    let z <- sample ComplexNormal(loc=mu, covariance_matrix=[[2.0, 0.5], [0.5, 1.0]]) [over=Dim]
    return z

program wishart(scale : Complex[Fin Row, Fin Col]) : One -> ComplexValues
    let w <- sample ComplexWishart(df=3.5, covariance_matrix=scale) [over=[Row, Col]]
    return w

program wishart_factor(scale : Complex[Fin Row, Fin Col]) : One -> ComplexValues
    let w <- sample ComplexWishart(df=3.5, scale_tril=scale) [over=[Row, Col]]
    return w
export normal
"""

_SCALE = ((2.0 + 0j, 0.5 - 0.5j), (0.5 + 0.5j, 1.0 + 0j))


type _Host = complex | tuple[_Host, ...]


def _host(value: torch.Tensor) -> tuple[_Host, ...]:
    """The nested Python complex values of a complex tensor.

    Parameters
    ----------
    value : torch.Tensor
        A complex tensor of rank at least one.

    Returns
    -------
    tuple[_Host, ...]
        Its entries as nested tuples of Python complex numbers.
    """
    return tuple(_host(item) if item.dim() else complex(item.item()) for item in value)


@pytest.mark.parametrize(
    ("name", "parameters", "site", "point", "law"),
    [
        (
            "normal",
            {"mu": torch.tensor([1j, 0.5 - 0.25j], dtype=torch.complex128)},
            "z",
            torch.tensor([0.3 + 0.2j, -1.0 + 1.5j], dtype=torch.complex128),
            lambda: ComplexNormal(
                torch.tensor([1j, 0.5 - 0.25j], dtype=torch.complex128),
                covariance_matrix=torch.tensor([[2.0, 0.5], [0.5, 1.0]]).double(),
            ),
        ),
        (
            "wishart",
            {"scale": torch.tensor(_SCALE, dtype=torch.complex128)},
            "w",
            torch.tensor(
                ((3.0, 0.4 + 1.1j), (0.4 - 1.1j, 2.5)), dtype=torch.complex128
            ),
            lambda: ComplexWishart(
                torch.tensor(3.5, dtype=torch.float64),
                covariance_matrix=torch.tensor(_SCALE, dtype=torch.complex128),
            ),
        ),
        (
            "wishart_factor",
            {
                "scale": torch.linalg.cholesky(
                    torch.tensor(_SCALE, dtype=torch.complex128)
                )
            },
            "w",
            torch.tensor(
                ((3.0, 0.4 + 1.1j), (0.4 - 1.1j, 2.5)), dtype=torch.complex128
            ),
            lambda: ComplexWishart(
                torch.tensor(3.5, dtype=torch.float64),
                covariance_matrix=torch.tensor(_SCALE, dtype=torch.complex128),
            ),
        ),
    ],
)
def test_programs_score_complex_draws_in_both_runtimes(
    name, parameters, site, point, law
):
    expected = float(law().log_prob(point))
    source = _PROGRAM.replace("export normal", f"export {name}")
    compiled = loads(source).morphism
    assert isinstance(compiled, MonadicProgram)
    native = compiled.log_joint(torch.zeros(1, 1), {**parameters, site: point})
    assert float(native) == pytest.approx(expected, abs=1e-12)
    reference = run_program(
        lower_qvr_to_qiec(parse(source)),
        name,
        data={key: _host(value) for key, value in parameters.items()},
        sites={site: _host(point)},
    )
    assert float(reference.log_joint) == pytest.approx(expected, abs=1e-12)
    draw = compiled.rsample(torch.zeros(1, 1), observations=dict(parameters))
    assert isinstance(draw, torch.Tensor)
    assert draw.is_complex()
