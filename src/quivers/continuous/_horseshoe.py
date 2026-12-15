r"""The horseshoe distribution, scored by its closed-form marginal density.

The [horseshoe prior](https://doi.org/10.1093/biomet/asq017) draws
:math:`\lambda \sim \mathrm{HalfCauchy}(1)` and
:math:`\beta \mid \lambda \sim \mathrm{Normal}(0, \tau\lambda)`. Integrating
the local scale out gives the marginal density

.. math::

    p(\beta \mid \tau)
        = \frac{1}{\tau \sqrt{2\pi^3}}\, e^{u} E_1(u),
    \qquad u = \frac{\beta^2}{2\tau^2},

with :math:`E_1` the exponential integral, so that

.. math::

    \log p(\beta \mid \tau)
        = -\log \tau - \tfrac12 \log(2\pi^3) + \log\bigl(e^{u} E_1(u)\bigr).

The density is unbounded at :math:`\beta = 0`, where the log density is
:math:`+\infty`.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.distributions import Distribution, constraints
from torch.distributions.utils import broadcast_all

from quivers.special._exponential_integral import log_scaled_exp1

#: ``0.5 * log(2 pi^3)``.
_HALF_LOG_TWO_PI_CUBED = 0.5 * math.log(2.0 * math.pi**3)


def horseshoe_log_prob(value: Tensor, scale: Tensor) -> Tensor:
    """The horseshoe marginal log density.

    Parameters
    ----------
    value : Tensor
        Points.
    scale : Tensor
        Positive global scales, broadcast against ``value``.

    Returns
    -------
    Tensor
        ``log p(value | scale)``; ``inf`` at zero.
    """
    standardized = value / scale
    return (
        log_scaled_exp1(0.5 * standardized * standardized)
        - torch.log(scale)
        - _HALF_LOG_TWO_PI_CUBED
    )


class Horseshoe(Distribution):
    """The horseshoe distribution with global scale ``scale``.

    Parameters
    ----------
    scale : Tensor or float
        Positive global scale ``tau``.
    validate_args : bool or None
        Whether to validate parameters and values.
    """

    has_rsample = True

    def __init__(
        self, scale: Tensor | float, validate_args: bool | None = None
    ) -> None:
        (self.scale,) = broadcast_all(scale)
        super().__init__(self.scale.shape, validate_args=validate_args)

    @property
    def arg_constraints(self) -> dict[str, constraints.Constraint]:
        """Return the constraints on the distribution's parameters."""
        return {"scale": constraints.positive}

    @property
    def support(self) -> constraints.Constraint:
        """Return the support, the real line."""
        return constraints.real

    def expand(
        self, batch_shape: torch.Size, _instance: Horseshoe | None = None
    ) -> Horseshoe:
        """Expand the batch shape.

        Parameters
        ----------
        batch_shape : torch.Size
            The new batch shape.
        _instance : Horseshoe or None
            Accepted for torch's ``expand`` protocol; a new instance is
            returned.

        Returns
        -------
        Horseshoe
            The expanded distribution.
        """
        del _instance
        return Horseshoe(
            self.scale.expand(batch_shape), validate_args=self._validate_args
        )

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        """Draw reparameterized samples through the local scale.

        Parameters
        ----------
        sample_shape : torch.Size
            Leading sample shape.

        Returns
        -------
        Tensor
            ``scale * lambda * z`` with ``lambda ~ HalfCauchy(1)`` and
            ``z ~ Normal(0, 1)``.
        """
        shape = self._extended_shape(sample_shape)
        uniform = torch.rand(shape, dtype=self.scale.dtype, device=self.scale.device)
        local = torch.tan(0.5 * math.pi * uniform)
        noise = torch.randn(shape, dtype=self.scale.dtype, device=self.scale.device)
        return self.scale * local * noise

    def log_prob(self, value: Tensor) -> Tensor:
        """The closed-form marginal log density.

        Parameters
        ----------
        value : Tensor
            Points, broadcast against the batch shape.

        Returns
        -------
        Tensor
            Log densities; ``inf`` at zero.
        """
        if self._validate_args:
            self._validate_sample(value)
        return horseshoe_log_prob(value, self.scale)
