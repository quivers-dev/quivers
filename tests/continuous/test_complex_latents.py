"""Complex latents: unconstrained coordinates and posterior modes.

A complex vector is sampled in its real and imaginary parts and a
Hermitian positive-definite matrix in the log diagonal and the lower
triangle of its Cholesky factor. The volume factors are checked against
autograd Jacobians and the modes against closed forms.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch.autograd.functional import jacobian
from torch.distributions import biject_to

from quivers.continuous._complex import (
    ComplexVectorTransform,
    HermitianCholeskyTransform,
    complex_vector,
    hermitian_positive_definite,
)
from quivers.inference import ModeDraws
from quivers.modeling import Model, ModeMethod

DTYPE = torch.float64


def test_complex_vector_coordinates_are_real_then_imaginary_parts() -> None:
    transform = biject_to(complex_vector)
    assert isinstance(transform, ComplexVectorTransform)
    x = torch.randn(4, 6, dtype=DTYPE, generator=torch.Generator().manual_seed(0))
    y = transform(x)
    assert y.shape == (4, 3)
    torch.testing.assert_close(y.real, x[:, :3], rtol=0, atol=0)
    torch.testing.assert_close(y.imag, x[:, 3:], rtol=0, atol=0)
    torch.testing.assert_close(transform.inv(y), x, rtol=0, atol=0)
    assert bool((transform.log_abs_det_jacobian(x, y) == 0).all())
    assert transform.inverse_shape(torch.Size((4, 3))) == (4, 6)


@pytest.mark.parametrize("size", [1, 2, 3, 4])
def test_hermitian_volume_factor_matches_the_autograd_jacobian(size: int) -> None:
    transform = biject_to(hermitian_positive_definite)
    assert isinstance(transform, HermitianCholeskyTransform)
    x = torch.randn(
        size * size, dtype=DTYPE, generator=torch.Generator().manual_seed(size)
    )
    matrix = transform(x)
    assert bool(hermitian_positive_definite.check(matrix))
    torch.testing.assert_close(transform.inv(matrix), x, rtol=0, atol=1e-12)
    rows, columns = torch.tril_indices(size, size, offset=-1)

    def coordinates(point: torch.Tensor) -> torch.Tensor:
        image = transform(point)
        below = image[rows, columns]
        return torch.cat((image.diagonal().real, below.real, below.imag))

    _, expected = torch.linalg.slogdet(jacobian(coordinates, x))
    assert float(transform.log_abs_det_jacobian(x, matrix)) == pytest.approx(
        float(expected), abs=1e-10
    )


def test_hermitian_coordinates_refuse_a_non_square_count() -> None:
    with pytest.raises(ValueError, match="square number of coordinates"):
        HermitianCholeskyTransform().forward_shape(torch.Size((5,)))


_VECTOR = """object Dim : FinSet 2
object One : FinSet 1
object ComplexValues : Complex 1

program spectral(w : Complex[Fin Dim], mu : Complex[Fin Dim]) : One -> ComplexValues
    let z <- sample ComplexNormal(loc=mu, covariance_matrix=[[1.0, 0.0], [0.0, 1.0]]) [over=Dim]
    observe w <- ComplexNormal(loc=z, covariance_matrix=[[0.5, 0.0], [0.0, 0.5]]) [over=Dim]
    return z
export spectral
"""


def test_the_mode_of_a_complex_normal_latent_is_its_posterior_mean() -> None:
    w = torch.tensor([0.3 + 0.2j, -1.0 + 1.5j], dtype=torch.complex128)
    mu = torch.tensor([1j, 0.5], dtype=torch.complex128)
    fit = Model(_VECTOR).fit({"w": w, "mu": mu}, method=ModeMethod())
    assert isinstance(fit.posterior, ModeDraws)
    mode = ComplexVectorTransform()(fit.posterior.mode.position)
    expected = (mu / 1.0 + w / 0.5) / (1.0 / 1.0 + 1.0 / 0.5)
    torch.testing.assert_close(mode, expected, rtol=0, atol=1e-10)


_WISHART = """object Dim : FinSet 2
object One : FinSet 1
object ComplexValues : Complex 1

program spectral(scale : Complex[Fin Dim, Fin Dim]) : One -> ComplexValues
    let w <- sample ComplexWishart(df=4.5, covariance_matrix=scale) [over=[Dim, Dim]]
    return w
export spectral
"""


def test_the_mode_of_a_complex_wishart_latent_is_its_closed_form() -> None:
    scale = torch.tensor([[2.0, 0.5 - 0.5j], [0.5 + 0.5j, 1.0]], dtype=torch.complex128)
    fit = Model(_WISHART).fit({"scale": scale}, method=ModeMethod())
    assert isinstance(fit.posterior, ModeDraws)
    mode = HermitianCholeskyTransform()(fit.posterior.mode.position)
    # (nu - p) log det W - tr(scale^{-1} W) is stationary at W = (nu - p) scale.
    torch.testing.assert_close(mode, (4.5 - 2) * scale, rtol=0, atol=1e-6)
    assert math.isfinite(fit.posterior.mode.log_density)
