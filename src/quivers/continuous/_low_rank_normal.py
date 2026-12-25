"""The low-rank multivariate normal, on every diagonal its law exists for."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.distributions as D
from torch import Tensor
from torch.distributions.utils import lazy_property

from quivers._positions import anywhere


class LowRankMultivariateNormal(D.LowRankMultivariateNormal):
    r"""The normal law with covariance :math:`\Sigma = W W^\top + \mathrm{diag}(d)`.

    The law exists for every nonnegative :math:`d` that leaves
    :math:`\Sigma` positive definite. Where :math:`d` is positive the density
    comes from the matrix determinant lemma and the Woodbury identity, which
    factor a matrix of the size of the rank but divide by :math:`d`. Where an
    entry of :math:`d` is zero it comes from the Cholesky factor of
    :math:`\Sigma` itself. The two are one density in two formulas.

    Parameters
    ----------
    loc : Tensor
        The mean, ``(*batch, n)``.
    cov_factor : Tensor
        The factor :math:`W`, ``(*batch, n, rank)``.
    cov_diag : Tensor
        The diagonal :math:`d`, ``(*batch, n)``.
    validate_args : bool or None
        Whether to check the parameters and the points scored.

    Raises
    ------
    ValueError
        If the shapes disagree, or a checked parameter is outside its set.
    torch.linalg.LinAlgError
        If the covariance is not positive definite.
    """

    arg_constraints = {
        **D.LowRankMultivariateNormal.arg_constraints,
        "cov_diag": D.constraints.independent(D.constraints.nonnegative, 1),
    }

    def __init__(
        self,
        loc: Tensor,
        cov_factor: Tensor,
        cov_diag: Tensor,
        validate_args: bool | None = None,
    ) -> None:
        self._dense: D.MultivariateNormal | None = None
        zero = cov_diag == 0
        if not anywhere(zero):
            super().__init__(loc, cov_factor, cov_diag, validate_args=validate_args)
            return
        covariance = cov_factor @ cov_factor.mT + torch.diag_embed(cov_diag)
        dense = D.MultivariateNormal(
            loc,
            scale_tril=torch.linalg.cholesky(covariance),
            validate_args=validate_args,
        )
        # The low-rank formula is not read here; one in place of a zero keeps
        # its capacitance finite while the parent is built.
        super().__init__(
            loc,
            cov_factor,
            torch.where(zero, 1.0, cov_diag),
            validate_args=validate_args,
        )
        self._dense = dense
        self._unbroadcasted_cov_diag = cov_diag
        self.cov_diag = cov_diag.expand(self.loc.shape)

    def expand(
        self,
        batch_shape: Sequence[int],
        _instance: D.LowRankMultivariateNormal | None = None,
    ) -> LowRankMultivariateNormal:
        """The law with its batch axes expanded.

        Parameters
        ----------
        batch_shape : Sequence[int]
            The batch shape.
        _instance : D.LowRankMultivariateNormal or None
            An instance to fill, as torch's own ``expand`` takes one.

        Returns
        -------
        LowRankMultivariateNormal
            The expanded law.
        """
        new = self.__new__(type(self)) if _instance is None else _instance
        super().expand(torch.Size(batch_shape), new)
        new._dense = (
            None if self._dense is None else self._dense.expand(torch.Size(batch_shape))
        )
        return new

    def log_prob(self, value: Tensor) -> Tensor:
        """The log density at the given points.

        Parameters
        ----------
        value : Tensor
            The points, ``(*sample, *batch, n)``.

        Returns
        -------
        Tensor
            One log density per point.

        Raises
        ------
        ValueError
            If the law checks its points and one is no real vector.
        """
        if self._dense is None:
            return super().log_prob(value)
        return self._dense.log_prob(value)

    @lazy_property
    def scale_tril(self) -> Tensor:  # pyright: ignore[reportIncompatibleVariableOverride]
        """The lower Cholesky factor of the covariance.

        Returns
        -------
        Tensor
            The factor, ``(*batch, n, n)``.
        """
        if self._dense is None:
            return super().scale_tril
        return self._dense.scale_tril

    @lazy_property
    def precision_matrix(self) -> Tensor:  # pyright: ignore[reportIncompatibleVariableOverride]
        """The inverse of the covariance.

        Returns
        -------
        Tensor
            The precision matrix, ``(*batch, n, n)``.
        """
        if self._dense is None:
            return super().precision_matrix
        return self._dense.precision_matrix

    def entropy(self) -> Tensor:
        """The differential entropy.

        Returns
        -------
        Tensor
            One entropy per batch position.
        """
        return super().entropy() if self._dense is None else self._dense.entropy()


__all__ = ["LowRankMultivariateNormal"]
