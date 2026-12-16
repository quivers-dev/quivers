"""Learned-parameter kernels for the sparse Gaussian and stationary-series laws.

Each kernel reads its parameters off a parameter source at the input, as
every conditional family does, and fixes the structure a source cannot
emit from the codomain's ordered coordinates:

* ``ConditionalGaussianMarkov`` learns the mean and a first-order
  Gauss-Markov chain: the tridiagonal precision ``Q = B B^T`` with ``B``
  lower bidiagonal and positive on its diagonal, which is every positive
  definite tridiagonal precision;
* ``ConditionalArmaSeries`` learns the mean, the innovation scale and one
  partial autocorrelation in ``(-1, 1)``, a stationary AR(1) series;
* ``ConditionalCovarianceSeries`` learns the mean and a full covariance
  through its Cholesky factor;
* ``ConditionalSarSeries`` learns the mean, ``rho`` in ``(-1, 1)`` and the
  innovation scale of a simultaneous autoregression on the chain of
  coordinates with row-normalized weights, whose operator ``I - rho W`` is
  then invertible.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Distribution, constraints

from quivers._lazy import lazy_module
from quivers.continuous.gmrf import GaussianMarkov
from quivers.continuous.morphisms import AnySpace, ContinuousMorphism
from quivers.continuous.param_source import ParamSource, _make_source
from quivers.continuous.spaces import ContinuousSpace
from quivers.continuous.stationary import (
    ArmaSeries,
    CovarianceSeries,
    SarSeries,
    pacf_to_ar,
)
from quivers.core._util import EPS

if TYPE_CHECKING:
    import numpy as np

    from quivers.continuous import sparse as sp
else:
    np = lazy_module("numpy")
    sp = lazy_module("quivers.continuous.sparse")


class _ConditionalStructured(ContinuousMorphism):
    """Shared plumbing: one parameter source, a law per input, scoring and draws.

    Parameters
    ----------
    domain : AnySpace
        Source space.
    codomain : ContinuousSpace
        Real vector space of the law's ``n`` coordinates.
    heads : int
        The number of raw parameters the source emits.
    hidden_dim : int or Sequence[int] or None
        Hidden widths of the parameter source.
    param_source : ParamSource or None
        A reusable parameter source.
    param_source_option : str or None
        A parameter-source strategy.

    Raises
    ------
    ValueError
        If the codomain has no coordinates.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        heads: int,
        hidden_dim: int | Sequence[int] | None,
        param_source: ParamSource | None,
        param_source_option: str | None,
    ) -> None:
        super().__init__(domain, codomain)
        if codomain.dim < 1:
            raise ValueError(f"{type(self).__name__} needs at least one coordinate")
        self._n = int(codomain.dim)
        self.param_source = _make_source(
            domain,
            heads,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    @property
    def support(self) -> constraints.Constraint:
        """Real vectors.

        Returns
        -------
        Constraint
            The real-vector constraint.
        """
        return constraints.real_vector

    @abstractmethod
    def _law(self, raw: Tensor) -> Distribution:
        """The law at raw source outputs.

        Parameters
        ----------
        raw : torch.Tensor
            ``(..., heads)``.

        Returns
        -------
        Distribution
            The law.
        """

    def _get_dist(self, x: Tensor) -> Distribution:
        """The law at the parameters the source gives for ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Conditioning input.

        Returns
        -------
        Distribution
            The law.
        """
        return self._law(self.param_source(x))

    def log_prob(self, x: Tensor, y: Tensor) -> Tensor:
        """Score ``y`` under the law at ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Conditioning input.
        y : torch.Tensor
            Points ``(..., n)``.

        Returns
        -------
        torch.Tensor
            Log densities.
        """
        return self._get_dist(x).log_prob(y)

    def rsample(self, x: Tensor, sample_shape: torch.Size = torch.Size()) -> Tensor:
        """Draw from the law at ``x``; the draws carry no gradient.

        Parameters
        ----------
        x : torch.Tensor
            Conditioning input.
        sample_shape : torch.Size
            Leading sample axes.

        Returns
        -------
        torch.Tensor
            Draws.
        """
        return self._get_dist(x).sample(sample_shape)


def _chain_pattern(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows and columns of a symmetric tridiagonal matrix and its sub-diagonal mask.

    Parameters
    ----------
    n : int
        Order.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        Diagonal indices ``(n,)``, then the lower and upper off-diagonal
        coordinate pairs stacked as rows ``(n - 1,)`` and columns ``(n - 1,)``.
    """

    diagonal = np.arange(n)
    lower = np.arange(1, n)
    return diagonal, lower, lower - 1


class ConditionalGaussianMarkov(_ConditionalStructured):
    """Learned mean and first-order Gauss-Markov chain precision.

    Parameters
    ----------
    domain : AnySpace
        Source space.
    codomain : ContinuousSpace
        Real vector space of ``n`` coordinates.
    hidden_dim : int or Sequence[int] or None
        Hidden widths of the parameter source.
    param_source : ParamSource or None
        A reusable source emitting ``n`` means, ``n`` diagonal and ``n - 1``
        sub-diagonal factor entries.
    param_source_option : str or None
        A parameter-source strategy.
    """

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:

        n = int(codomain.dim)
        super().__init__(
            domain, codomain, 3 * n - 1, hidden_dim, param_source, param_source_option
        )
        diagonal, lower, upper = _chain_pattern(n)
        self._rows = torch.as_tensor(np.r_[diagonal, lower, upper])
        self._cols = torch.as_tensor(np.r_[diagonal, upper, lower])

    def _law(self, raw: Tensor) -> GaussianMarkov:
        """``GaussianMarkov(loc, B B^T)``.

        Parameters
        ----------
        raw : torch.Tensor
            ``(..., 3n - 1)``.

        Returns
        -------
        GaussianMarkov
            The field.
        """
        n = self._n
        loc = raw[..., :n]
        factor_diagonal = F.softplus(raw[..., n : 2 * n]) + EPS
        factor_lower = raw[..., 2 * n :]
        shifted = torch.cat(
            [torch.zeros_like(factor_lower[..., :1]), factor_lower], dim=-1
        )
        diagonal = factor_diagonal.square() + shifted.square()
        off_diagonal = factor_lower * factor_diagonal[..., :-1]
        values = torch.cat([diagonal, off_diagonal, off_diagonal], dim=-1)
        return GaussianMarkov(loc, rows=self._rows, cols=self._cols, values=values)


class ConditionalArmaSeries(_ConditionalStructured):
    """Learned mean, innovation scale and AR(1) partial autocorrelation.

    Parameters
    ----------
    domain : AnySpace
        Source space.
    codomain : ContinuousSpace
        Real vector space of the ``n`` samples.
    hidden_dim : int or Sequence[int] or None
        Hidden widths of the parameter source.
    param_source : ParamSource or None
        A reusable source emitting ``n`` means, a scale and a partial
        autocorrelation.
    param_source_option : str or None
        A parameter-source strategy.
    """

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(
            domain,
            codomain,
            int(codomain.dim) + 2,
            hidden_dim,
            param_source,
            param_source_option,
        )

    def _law(self, raw: Tensor) -> ArmaSeries:
        """``ArmaSeries(loc, scale, ar=[phi])`` with ``phi = tanh(raw)``.

        Parameters
        ----------
        raw : torch.Tensor
            ``(..., n + 2)``.

        Returns
        -------
        ArmaSeries
            The series law.
        """
        n = self._n
        return ArmaSeries(
            raw[..., :n],
            F.softplus(raw[..., n]) + EPS,
            ar=pacf_to_ar(torch.tanh(raw[..., n + 1 :])),
        )


class ConditionalCovarianceSeries(_ConditionalStructured):
    """Learned mean and full covariance through its Cholesky factor.

    Parameters
    ----------
    domain : AnySpace
        Source space.
    codomain : ContinuousSpace
        Real vector space of the ``n`` samples.
    hidden_dim : int or Sequence[int] or None
        Hidden widths of the parameter source.
    param_source : ParamSource or None
        A reusable source emitting ``n`` means and ``n (n + 1) / 2`` factor
        entries.
    param_source_option : str or None
        A parameter-source strategy.
    """

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        n = int(codomain.dim)
        super().__init__(
            domain,
            codomain,
            n + n * (n + 1) // 2,
            hidden_dim,
            param_source,
            param_source_option,
        )
        self._tril = torch.tril_indices(n, n)

    def _law(self, raw: Tensor) -> CovarianceSeries:
        """``CovarianceSeries(loc, L L^T)`` with a positive factor diagonal.

        Parameters
        ----------
        raw : torch.Tensor
            ``(..., n + n (n + 1) / 2)``.

        Returns
        -------
        CovarianceSeries
            The series law.
        """
        n = self._n
        entries = raw[..., n:]
        factor = raw.new_zeros(*raw.shape[:-1], n, n)
        factor[..., self._tril[0], self._tril[1]] = entries
        diagonal = torch.diagonal(factor, dim1=-2, dim2=-1)
        factor = (
            factor
            - torch.diag_embed(diagonal)
            + torch.diag_embed(F.softplus(diagonal) + EPS)
        )
        return CovarianceSeries(raw[..., :n], factor @ factor.transpose(-1, -2))


class ConditionalSarSeries(_ConditionalStructured):
    """Learned mean, ``rho`` and scale of a SAR on the chain of coordinates.

    Parameters
    ----------
    domain : AnySpace
        Source space.
    codomain : ContinuousSpace
        Real vector space of the ``n`` sites, ``n >= 2``.
    hidden_dim : int or Sequence[int] or None
        Hidden widths of the parameter source.
    param_source : ParamSource or None
        A reusable source emitting ``n`` means, ``rho`` and a scale.
    param_source_option : str or None
        A parameter-source strategy.

    Raises
    ------
    ValueError
        If the codomain has a single site, which has no neighbours.
    """

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:

        n = int(codomain.dim)
        if n < 2:
            raise ValueError("ConditionalSarSeries needs at least two sites")
        super().__init__(
            domain, codomain, n + 2, hidden_dim, param_source, param_source_option
        )
        _, lower, upper = _chain_pattern(n)
        rows = np.r_[lower, upper]
        cols = np.r_[upper, lower]
        degree = np.bincount(rows, minlength=n).astype(float)
        self._weights = sp.sparse_coo(
            rows, cols, torch.as_tensor(1.0 / degree[rows]), n, n
        )

    def _law(self, raw: Tensor) -> SarSeries:
        """``SarSeries(loc, tanh(raw), softplus(raw))`` on the chain.

        Parameters
        ----------
        raw : torch.Tensor
            ``(..., n + 2)``.

        Returns
        -------
        SarSeries
            The series law.
        """
        n = self._n
        weights = self._weights.with_values(self._weights.values.to(raw.dtype))
        return SarSeries(
            raw[..., :n],
            torch.tanh(raw[..., n]),
            F.softplus(raw[..., n + 1]) + EPS,
            weights=weights,
        )


__all__ = [
    "ConditionalArmaSeries",
    "ConditionalCovarianceSeries",
    "ConditionalGaussianMarkov",
    "ConditionalSarSeries",
]
