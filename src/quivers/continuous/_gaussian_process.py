"""The ``GP`` law: a Gaussian process evaluated at finitely many locations.

A [Gaussian process](https://en.wikipedia.org/wiki/Gaussian_process)
with a squared-exponential kernel gives its values at input locations
``x_1, ..., x_K`` the multivariate normal law with mean zero and
covariance ``amplitude^2 exp(-|x_i - x_j|^2 / (2 length_scale^2))``,
plus [`GAUSSIAN_PROCESS_JITTER`][quivers.qiec.families.GAUSSIAN_PROCESS_JITTER]
on the diagonal.
"""

from __future__ import annotations

import torch
import torch.distributions as D
from torch.distributions import constraints

from quivers.qiec.families import GAUSSIAN_PROCESS_JITTER

__all__ = ["GaussianProcess", "gaussian_process_covariance"]


def gaussian_process_covariance(
    length_scale: torch.Tensor, amplitude: torch.Tensor, inputs: torch.Tensor
) -> torch.Tensor:
    """The jittered squared-exponential covariance over input locations.

    Parameters
    ----------
    length_scale : torch.Tensor
        The positive length scales, of the batch shape.
    amplitude : torch.Tensor
        The positive amplitudes, of the batch shape.
    inputs : torch.Tensor
        The locations, of shape ``(..., K, D)``.

    Returns
    -------
    torch.Tensor
        The covariance, of shape ``(..., K, K)``.
    """
    scaled = inputs / length_scale[..., None, None]
    difference = scaled.unsqueeze(-2) - scaled.unsqueeze(-3)
    squared = (difference * difference).sum(-1)
    variance = (amplitude * amplitude)[..., None, None]
    eye = torch.eye(inputs.shape[-2], dtype=inputs.dtype, device=inputs.device)
    return variance * torch.exp(-0.5 * squared) + GAUSSIAN_PROCESS_JITTER * eye


class GaussianProcess(D.Distribution):
    """A zero-mean Gaussian process at finitely many input locations.

    Parameters
    ----------
    length_scale : torch.Tensor
        The kernel's positive length scale; its shape is the batch shape,
        or broadcasts to it.
    amplitude : torch.Tensor
        The kernel's positive amplitude, whose square scales the
        covariance.
    inputs : torch.Tensor
        The input locations, of shape ``(..., K, D)``: one row of ``D``
        features per location.
    validate_args : bool | None
        Whether to validate arguments and values.

    Raises
    ------
    ValueError
        If the inputs have no features axis, or the covariance has no
        Cholesky factor.
    """

    has_rsample = True

    @property
    def arg_constraints(self) -> dict[str, constraints.Constraint]:
        """Return the constraints on the hyperparameters."""
        return {
            "length_scale": constraints.positive,
            "amplitude": constraints.positive,
        }

    @property
    def support(self) -> constraints.Constraint:
        """Return the support, real vectors over the locations."""
        return constraints.real_vector

    def __init__(
        self,
        length_scale: torch.Tensor,
        amplitude: torch.Tensor,
        inputs: torch.Tensor,
        validate_args: bool | None = None,
    ) -> None:
        inputs = torch.as_tensor(inputs)
        length_scale = torch.as_tensor(length_scale, dtype=inputs.dtype)
        amplitude = torch.as_tensor(amplitude, dtype=inputs.dtype)
        if inputs.dim() < 2:
            raise ValueError(
                "GaussianProcess inputs have shape (..., K, D), one row of "
                f"features per location; got {tuple(inputs.shape)}"
            )
        hyper = torch.broadcast_shapes(length_scale.shape, amplitude.shape)
        batch = torch.broadcast_shapes(hyper, inputs.shape[:-2])
        self.length_scale = length_scale.expand(batch)
        self.amplitude = amplitude.expand(batch)
        self.inputs = inputs.expand(*batch, *inputs.shape[-2:])
        covariance = gaussian_process_covariance(
            self.length_scale, self.amplitude, self.inputs
        )
        factor, info = torch.linalg.cholesky_ex(covariance)
        if bool((info != 0).any()):
            raise ValueError(
                "GaussianProcess: the covariance at these inputs has no Cholesky factor"
            )
        self._factor = factor
        self._normal = D.MultivariateNormal(
            torch.zeros(
                covariance.shape[:-1], dtype=inputs.dtype, device=inputs.device
            ),
            scale_tril=factor,
        )
        super().__init__(
            batch_shape=batch,
            event_shape=self._normal.event_shape,
            validate_args=validate_args,
        )

    @property
    def mean(self) -> torch.Tensor:
        """The zero mean at every location."""
        return self._normal.loc

    @property
    def covariance_matrix(self) -> torch.Tensor:
        """The jittered covariance over the locations."""
        return self._factor @ self._factor.transpose(-1, -2)

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> torch.Tensor:
        """Draw function values reparameterized through the Cholesky factor.

        Parameters
        ----------
        sample_shape : torch.Size
            The leading shape of the draws.

        Returns
        -------
        torch.Tensor
            The draws, of shape ``sample_shape + batch_shape + (K,)``.
        """
        return self._normal.rsample(sample_shape)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        """The log density of function values.

        Parameters
        ----------
        value : torch.Tensor
            The values at the locations, with trailing axis ``K``.

        Returns
        -------
        torch.Tensor
            The multivariate normal log density.
        """
        return self._normal.log_prob(value)
