"""Manifold bijectors: orthonormality, round trips, volume factors, Haar law, sampling."""

import math

import pytest
import torch
from torch.distributions import biject_to

from quivers.continuous.bijectors import Bijector
from quivers.continuous.manifold_bijectors import (
    BijectorTransform,
    CayleyBijector,
    CholeskyBijector,
    HouseholderBijector,
    Stiefel,
    StiefelUniform,
    SymmetricExpBijector,
    orthogonal,
    stiefel,
    stiefel_log_volume,
    stiefel_projection,
)

DTYPE = torch.float64
SIZES = [(4, 4), (5, 2), (6, 3), (3, 1), (2, 2)]


def _volume_factor(bijector: Bijector, x: torch.Tensor) -> torch.Tensor:
    """The Hausdorff factor 1/2 log det(J^T J) from the autograd Jacobian."""
    jacobian = torch.autograd.functional.jacobian(
        lambda z: bijector.forward(z).reshape(-1), x
    )
    return 0.5 * torch.logdet(jacobian.T @ jacobian)


@pytest.mark.parametrize(("n", "k"), SIZES)
def test_cayley_frames_are_orthonormal_and_round_trip(n, k):
    torch.manual_seed(n * 10 + k)
    bijector = CayleyBijector(n, k)
    x = torch.randn(7, bijector.dimension, dtype=DTYPE)
    frames = bijector.forward(x)
    assert frames.shape == (7, n, k)
    gram = frames.transpose(-1, -2) @ frames
    assert (gram - torch.eye(k, dtype=DTYPE)).abs().max() < 1e-12
    torch.testing.assert_close(bijector.inverse(frames), x, rtol=0, atol=1e-11)
    assert bool(stiefel(n, k).check(frames).all())
    if k == n:
        assert bool(orthogonal(n).check(frames).all())


@pytest.mark.parametrize(("n", "k"), SIZES)
def test_cayley_volume_factor_matches_autograd_jacobian(n, k):
    torch.manual_seed(1)
    bijector = CayleyBijector(n, k)
    for _ in range(3):
        x = torch.randn(bijector.dimension, dtype=DTYPE)
        torch.testing.assert_close(
            bijector.forward_log_det_jacobian(x),
            _volume_factor(bijector, x),
            rtol=1e-12,
            atol=1e-12,
        )
        torch.testing.assert_close(
            bijector.inverse_log_det_jacobian(bijector.forward(x)),
            -bijector.forward_log_det_jacobian(x),
            rtol=1e-11,
            atol=1e-11,
        )


@pytest.mark.parametrize(("n", "k"), [(3, 1), (3, 2), (2, 2), (3, 3)])
def test_cayley_volume_integrates_to_manifold_volume(n, k):
    # E_t[exp(logJ(x)) / t(x)] over a spherical Student proposal with 1/2 degree
    # of freedom, whose tails are heavier than the volume factor's, estimates vol(image).
    torch.manual_seed(5)
    bijector = CayleyBijector(n, k)
    d, df, draws = bijector.dimension, 0.5, 400000
    gaussian = torch.randn(draws, d, dtype=DTYPE)
    mixing = (
        torch.distributions.Chi2(torch.tensor(df, dtype=DTYPE)).sample((draws,)) / df
    )
    x = gaussian / mixing.sqrt().unsqueeze(-1)
    log_proposal = (
        math.lgamma(0.5 * (df + d))
        - math.lgamma(0.5 * df)
        - 0.5 * d * math.log(df * math.pi)
        - 0.5 * (df + d) * torch.log1p(x.square().sum(-1) / df)
    )
    weights = bijector.forward_log_det_jacobian(x) - log_proposal
    estimate = torch.logsumexp(weights, 0) - math.log(draws)
    expected = stiefel_log_volume(n, k) - (math.log(2.0) if k == n else 0.0)
    assert abs(float(estimate) - expected) < 0.02


def test_cayley_gradients_pass_gradcheck():
    bijector = CayleyBijector(5, 2)
    x = torch.randn(bijector.dimension, dtype=DTYPE, requires_grad=True)
    assert torch.autograd.gradcheck(bijector.forward, (x,))
    assert torch.autograd.gradcheck(bijector.forward_log_det_jacobian, (x,))


def test_frame_sizes_are_refused():
    with pytest.raises(ValueError, match="1 <= k <= n"):
        CayleyBijector(2, 3)
    with pytest.raises(ValueError, match="have 7 entries"):
        CayleyBijector(5, 2).forward(torch.zeros(6, dtype=DTYPE))
    with pytest.raises(ValueError, match="only a square frame"):
        Stiefel(4, 2, rotation=True)
    with pytest.raises(ValueError, match="has 10 entries"):
        stiefel(5, 2).unconstrained_dim(9)
    reflection = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=DTYPE))
    assert bool(stiefel(3, 3).check(reflection))
    assert not bool(orthogonal(3).check(reflection))
    assert not bool(stiefel(3, 2).check(torch.ones(3, 2, dtype=DTYPE)))


def test_projection_and_haar_law():
    torch.manual_seed(2)
    frames = stiefel_projection(torch.randn(50000, 4, 2, dtype=DTYPE))
    gram = frames.transpose(-1, -2) @ frames
    assert (gram - torch.eye(2, dtype=DTYPE)).abs().max() < 1e-12
    # Haar frames have E[Q Q^T] = (k / n) I.
    torch.testing.assert_close(
        (frames @ frames.transpose(-1, -2)).mean(0),
        0.5 * torch.eye(4, dtype=DTYPE),
        rtol=0,
        atol=0.01,
    )
    with pytest.raises(ValueError, match="rank-deficient"):
        stiefel_projection(torch.zeros(3, 2, dtype=DTYPE))
    with pytest.raises(ValueError, match="at most as many columns"):
        stiefel_projection(torch.zeros(2, 3, dtype=DTYPE))
    rotations = StiefelUniform(3, rotation=True).sample((1000,))
    assert bool((torch.linalg.det(rotations) > 0).all())
    law = StiefelUniform(3, 2)
    torch.testing.assert_close(
        law.log_prob(law.sample((4,))),
        torch.full((4,), -stiefel_log_volume(3, 2), dtype=DTYPE),
    )


def test_biject_to_registers_cayley_coordinates():
    support = stiefel(5, 2)
    transform = biject_to(support)
    assert isinstance(transform, BijectorTransform)
    x = torch.randn(3, 7, dtype=DTYPE)
    y = transform(x)
    assert bool(support.check(y).all())
    torch.testing.assert_close(transform.inv(y), x, rtol=0, atol=1e-11)
    assert transform.forward_shape(torch.Size((3, 7))) == (3, 5, 2)
    assert transform.log_abs_det_jacobian(x, y).shape == (3,)


def test_hmc_on_stiefel_latent_recovers_orientation():
    """HMC in Cayley coordinates concentrates on the frame that generated the data."""
    torch.manual_seed(3)
    n, k = 5, 2
    truth = stiefel_projection(torch.randn(n, k, dtype=DTYPE))
    noise = 0.5
    scores = torch.randn(300, k, dtype=DTYPE) * torch.tensor([2.0, 1.5], dtype=DTYPE)
    data = scores @ truth.T + noise * torch.randn(300, n, dtype=DTYPE)
    bijector = CayleyBijector(n, k)

    def potential(x):
        frame = bijector.forward(x)
        residual = data - scores @ frame.transpose(-1, -2)
        # Uniform prior on V(n, k): the log density is constant, the volume factor is not.
        return (
            0.5 * residual.square().sum() / noise** 2
            - bijector.forward_log_det_jacobian(x)
        )

    def gradient(x):
        x = x.detach().requires_grad_(True)
        (grad,) = torch.autograd.grad(potential(x), x)
        return grad

    x = torch.zeros(bijector.dimension, dtype=DTYPE)
    step, leapfrog, accepted = 0.01, 30, 0
    draws = []
    for iteration in range(600):
        momentum = torch.randn_like(x)
        proposal, moving = x.clone(), momentum - 0.5 * step * gradient(x)
        for inner in range(leapfrog):
            proposal = proposal + step * moving
            if inner < leapfrog - 1:
                moving = moving - step * gradient(proposal)
        moving = moving - 0.5 * step * gradient(proposal)
        current = potential(x) + 0.5 * momentum.square().sum()
        proposed = potential(proposal) + 0.5 * moving.square().sum()
        if torch.rand(()) < torch.exp(current - proposed):
            x, accepted = proposal.detach(), accepted + 1
        if iteration >= 300:
            draws.append(bijector.forward(x))
    posterior = torch.stack(draws)
    assert accepted > 450
    # The posterior standard deviation of each entry is about 0.02.
    assert posterior.std(0).max() < 0.03
    assert (posterior.mean(0) - truth).abs().max() < 0.1
    assert (
        posterior.transpose(-1, -2) @ posterior - torch.eye(k, dtype=DTYPE)
    ).abs().max() < 1e-12


def test_householder_product_is_orthogonal_and_volume_preserving():
    torch.manual_seed(4)
    vectors = torch.randn(3, 4, dtype=DTYPE)
    bijector = HouseholderBijector(vectors)
    matrix = bijector.forward(torch.eye(4, dtype=DTYPE)).T
    torch.testing.assert_close(
        matrix.T @ matrix, torch.eye(4, dtype=DTYPE), rtol=0, atol=1e-13
    )
    expected = torch.eye(4, dtype=DTYPE)
    for vector in vectors:
        unit = vector / vector.norm()
        expected = expected @ (
            torch.eye(4, dtype=DTYPE) - 2.0 * torch.outer(unit, unit)
        )
    torch.testing.assert_close(matrix, expected, rtol=0, atol=1e-13)
    x = torch.randn(6, 4, dtype=DTYPE)
    torch.testing.assert_close(
        bijector.inverse(bijector.forward(x)), x, rtol=0, atol=1e-13
    )
    assert bool((bijector.forward_log_det_jacobian(x) == 0).all())
    assert torch.autograd.gradcheck(
        lambda v: HouseholderBijector(v).forward(x),
        (vectors.clone().requires_grad_(True),),
    )
    with pytest.raises(ValueError, match="nonzero"):
        HouseholderBijector(torch.zeros(1, 3, dtype=DTYPE))
    with pytest.raises(ValueError, match="length-4"):
        bijector.forward(torch.zeros(3, dtype=DTYPE))


@pytest.mark.parametrize("cls", [SymmetricExpBijector, CholeskyBijector])
def test_spd_bijectors_round_trip_and_match_autograd_jacobian(cls):
    torch.manual_seed(6)
    bijector = cls(3)
    x = torch.randn(6, dtype=DTYPE)
    y = bijector.forward(x)
    assert bool(torch.distributions.constraints.positive_definite.check(y))
    torch.testing.assert_close(bijector.inverse(y), x, rtol=0, atol=1e-11)
    rows, cols = torch.tril_indices(3, 3)
    jacobian = torch.autograd.functional.jacobian(
        lambda z: bijector.forward(z)[rows, cols], x
    )
    expected = torch.linalg.slogdet(jacobian)[1]
    torch.testing.assert_close(
        bijector.forward_log_det_jacobian(x), expected, rtol=1e-11, atol=1e-11
    )
    torch.testing.assert_close(
        bijector.inverse_log_det_jacobian(y), -expected, rtol=1e-10, atol=1e-10
    )
    with pytest.raises(ValueError, match="have 6 entries"):
        bijector.forward(torch.zeros(5, dtype=DTYPE))


def test_matrix_exponential_jacobian_near_repeated_eigenvalues():
    bijector = SymmetricExpBijector(2)
    x = torch.tensor([0.3, 1e-9, 0.3], dtype=DTYPE)
    # Repeated eigenvalue 0.3: every divided difference is e^0.3.
    torch.testing.assert_close(
        bijector.forward_log_det_jacobian(x),
        torch.tensor(0.9, dtype=DTYPE),
        rtol=0,
        atol=1e-8,
    )
