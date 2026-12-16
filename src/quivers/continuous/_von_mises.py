"""The von Mises distribution with its normalizer evaluated to working precision."""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.distributions import VonMises as _TorchVonMises

_LOG_TWO_PI = math.log(2.0 * math.pi)


class VonMises(_TorchVonMises):
    r"""The von Mises distribution on the circle, scored exactly.

    The log density is

    .. math::

        \log p(x \mid \mu, \kappa)
            = \kappa \cos(x - \mu) - \log(2\pi) - \log I_0(\kappa)
            = -2\kappa \sin^2\!\tfrac{x - \mu}{2} - \log(2\pi)
              - \log \bigl(e^{-\kappa} I_0(\kappa)\bigr),

    with the exponentially scaled Bessel function
    :func:`torch.special.i0e`, which is accurate to the working
    precision, in place of the polynomial approximation of
    :math:`\log I_0` that :class:`torch.distributions.VonMises` uses
    (relative error near ``1e-7``). The second form keeps the
    density's dependence on :math:`\kappa` free of cancellation at
    large concentrations. Sampling, moments and constraints are
    those of :class:`torch.distributions.VonMises`.
    """

    def log_prob(self, value: Tensor) -> Tensor:
        """Log density at the given angles.

        Parameters
        ----------
        value : Tensor
            Angles, broadcast against the batch shape.

        Returns
        -------
        Tensor
            Log densities.
        """
        if self._validate_args:
            self._validate_sample(value)
        half = torch.sin((value - self.loc) / 2)
        return (
            -2 * self.concentration * half * half
            - _LOG_TWO_PI
            - torch.log(torch.special.i0e(self.concentration))
        )
