r"""The group Laplace distribution: a spherical law with an exponential radius.

The density on :math:`\mathbb{R}^d` is

.. math::

    p(x \mid \mu, b) = \frac{\Gamma(d/2)}{2\pi^{d/2}\,\Gamma(d)\,b^d}
        \exp\Bigl(-\frac{\lVert x - \mu \rVert_2}{b}\Bigr),

so that the radius :math:`\lVert x - \mu\rVert_2` is
:math:`\mathrm{Gamma}(d, 1/b)` and the direction is uniform on the sphere,
independently. For :math:`d = 1` it is the Laplace distribution. Independent
groups give the prior whose negative log density is the mixed norm
:math:`\lVert X \rVert_{2,1} / b` of the group-lasso and of mixed-norm source
estimates (Kyung, Gill, Ghosh and Casella, *Bayesian Analysis*, 2010,
[doi:10.1214/10-BA607](https://doi.org/10.1214/10-BA607)).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.distributions import Distribution, Gamma, constraints


class GroupLaplace(Distribution):
    r"""Spherical law with an exponential radius over the last axis.

    Parameters
    ----------
    loc : Tensor
        The center :math:`\mu`, whose last axis is the group of :math:`d`
        coordinates.
    scale : Tensor or float
        The positive radius scale :math:`b` of each group, broadcast against
        the leading axes of ``loc``.
    validate_args : bool or None
        Whether to validate parameters and evaluation points.

    Notes
    -----
    Sampling draws the radius by `torch.distributions.Gamma` and the
    direction as a normalized standard normal vector, so draws are
    reparameterized in both parameters.
    """

    arg_constraints = {"loc": constraints.real_vector, "scale": constraints.positive}
    support = constraints.real_vector
    has_rsample = True

    def __init__(
        self,
        loc: Tensor,
        scale: Tensor | float,
        validate_args: bool | None = None,
    ) -> None:
        loc = torch.as_tensor(loc)
        if loc.dim() < 1:
            raise ValueError("GroupLaplace: loc needs a group axis")
        scale = torch.as_tensor(scale, dtype=loc.dtype, device=loc.device)
        batch = torch.broadcast_shapes(loc.shape[:-1], scale.shape)
        self.loc = loc.expand(*batch, loc.shape[-1])
        self.scale = scale.expand(batch)
        super().__init__(
            batch_shape=batch,
            event_shape=loc.shape[-1:],
            validate_args=validate_args,
        )

    @property
    def group_size(self) -> int:
        """The number of coordinates :math:`d` in one group.

        Returns
        -------
        int
            The extent of the last axis.
        """
        return int(self.event_shape[0])

    def expand(self, batch_shape, _instance=None):
        """Expand parameter views over a new batch.

        Parameters
        ----------
        batch_shape : torch.Size
            Target batch dimensions.
        _instance : Distribution or None
            Optional reusable distribution instance.

        Returns
        -------
        GroupLaplace
            Expanded parameter views.
        """
        new = self._get_checked_instance(GroupLaplace, _instance)
        shape = torch.Size(batch_shape)
        new.loc = self.loc.expand(*shape, self.group_size)
        new.scale = self.scale.expand(shape)
        super(GroupLaplace, new).__init__(
            batch_shape=shape, event_shape=self.event_shape, validate_args=False
        )
        new._validate_args = self._validate_args
        return new

    @property
    def mean(self) -> Tensor:
        """The center.

        Returns
        -------
        Tensor
            :math:`\\mu`.
        """
        return self.loc

    @property
    def mode(self) -> Tensor:
        """The center, where the density peaks.

        Returns
        -------
        Tensor
            :math:`\\mu`.
        """
        return self.loc

    @property
    def variance(self) -> Tensor:
        """The variance of each coordinate, :math:`b^2 (d + 1)`.

        Returns
        -------
        Tensor
            One value per coordinate.
        """
        d = self.group_size
        return (self.scale.square() * (d + 1)).unsqueeze(-1).expand(self.loc.shape)

    def _log_normalizer(self) -> Tensor:
        d = self.group_size
        return (
            math.log(2.0)
            + 0.5 * d * math.log(math.pi)
            - math.lgamma(0.5 * d)
            + math.lgamma(d)
            + d * self.scale.log()
        )

    def log_prob(self, value: Tensor) -> Tensor:
        """Evaluate the log density.

        Parameters
        ----------
        value : Tensor
            Points whose last axis is a group.

        Returns
        -------
        Tensor
            One log density per group.
        """
        if self._validate_args:
            self._validate_sample(value)
        radius = torch.linalg.vector_norm(value - self.loc, dim=-1)
        return -radius / self.scale - self._log_normalizer()

    def entropy(self) -> Tensor:
        """Differential entropy of one group.

        Returns
        -------
        Tensor
            :math:`\\log Z + d`, since :math:`E\\lVert x-\\mu\\rVert/b = d`.
        """
        return self._log_normalizer() + self.group_size

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        """Draw reparameterized points: a gamma radius times a uniform direction.

        Parameters
        ----------
        sample_shape : torch.Size
            Dimensions prepended to the parameter batch.

        Returns
        -------
        Tensor
            Draws of shape ``sample_shape + batch_shape + event_shape``.
        """
        shape = self._extended_shape(sample_shape)
        direction = torch.randn(shape, dtype=self.loc.dtype, device=self.loc.device)
        direction = direction / torch.linalg.vector_norm(
            direction, dim=-1, keepdim=True
        )
        concentration = torch.full(
            shape[:-1],
            float(self.group_size),
            dtype=self.loc.dtype,
            device=self.loc.device,
        )
        radius = Gamma(concentration, torch.ones_like(concentration)).rsample()
        radius = radius * self.scale
        return self.loc + radius.unsqueeze(-1) * direction


__all__ = ["GroupLaplace"]
