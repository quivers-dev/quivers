"""Gaussian Markov random fields with sparse precision matrices.

A [Gaussian Markov random field](https://en.wikipedia.org/wiki/Markov_random_field)
(GMRF) on ``n`` sites is a Gaussian vector ``x`` whose precision ``Q`` is
sparse: ``Q_ij = 0`` exactly when ``x_i`` and ``x_j`` are conditionally
independent given the other sites. With mean ``μ``,

$$\\log p(x) = -\\tfrac{n}{2}\\log 2\\pi + \\tfrac12 \\log\\det Q
- \\tfrac12 (x-\\mu)^\\top Q (x-\\mu).$$

The log determinant comes from a sparse symmetric factorization and its
gradient from the selected inverse (`quivers.continuous._sparse_factor`), so
the density and its gradient cost about one sparse factorization, with no
dense matrix of order ``n``.

**Intrinsic fields.** A precision that is only positive semidefinite, with a
declared null space spanned by the columns of ``V`` (``n`` by ``k``,
``Q V = 0``), defines an intrinsic GMRF of rank ``n - k``: the random-walk
priors (``V`` the polynomials of degree below the order) and the intrinsic
conditional autoregression (``V`` the indicators of the graph's connected
components). Its density is the Gaussian density on ``μ + range(Q)`` with
respect to Lebesgue measure on that subspace, extended constantly along the
null space,

$$\\log p(x) = -\\tfrac{n-k}{2}\\log 2\\pi + \\tfrac12 \\log|Q|^*
- \\tfrac12 (x-\\mu)^\\top Q (x-\\mu),$$

where ``|Q|^*`` is the product of the nonzero eigenvalues. It is computed
exactly and sparsely from a principal minor: for any index set ``I`` of size
``k`` with ``V_I`` invertible,

$$\\log|Q|^* = \\log\\det Q_{-I,-I} + \\log\\det(V^\\top V) - 2\\log|\\det V_I|.$$

Draws satisfy the hard constraint ``V^T (x - μ) = 0`` (for one connected
component, the sum-to-zero constraint): a draw of the proper field
``Q_{-I,-I}`` on the slice ``x_I = μ_I`` is projected onto ``μ + range(Q)``
along the null space, which is the constrained law exactly.

**Linear constraints.** A proper field may be conditioned on ``A x = e`` for
a ``k``-by-``n`` matrix ``A`` of full row rank. The conditional law is the
Gaussian on that affine subspace with density

$$\\log p(x \\mid A x = e) = \\log p(x) - \\log \\mathcal N(e; A\\mu, A Q^{-1} A^\\top)
- \\tfrac12 \\log\\det(A A^\\top)$$

with respect to Lebesgue measure on the subspace, and conditional draws are
the unconstrained draws corrected by kriging,
``x - Q^{-1} A^T (A Q^{-1} A^T)^{-1} (A x - e)``.

**Canonical parameterization.** ``GaussianMarkov.from_canonical(b, Q)`` is
the field with mean ``Q^{-1} b``, the form in which a Gaussian prior times a
Gaussian likelihood is written.
"""

from __future__ import annotations

import math
from functools import cached_property
from typing import cast, TYPE_CHECKING

import torch
import torch.distributions as D
from torch import Tensor
from torch.distributions import constraints


if TYPE_CHECKING:
    from quivers.continuous._host_laws import LawArgument
    from quivers.continuous.sparse import SparseMatrix

_LOG_2PI = math.log(2.0 * math.pi)


def _pivot_indices(null_space: Tensor) -> tuple[int, ...]:
    """Choose ``k`` rows of the null-space basis with an invertible block.

    QR with column pivoting of ``V^T`` orders the rows of ``V`` by how much
    each adds to the span; its first ``k`` pivots give a well-conditioned
    ``V_I``.

    Parameters
    ----------
    null_space : torch.Tensor
        The ``(n, k)`` basis.

    Returns
    -------
    tuple[int, ...]
        The ``k`` chosen rows, sorted.

    Raises
    ------
    ValueError
        If the basis does not have full column rank.
    """

    import numpy as np
    import scipy.linalg as scipy_dense

    basis = null_space.detach().to(device="cpu", dtype=torch.float64).numpy()
    _, triangular, pivots = cast(
        "tuple[np.ndarray, np.ndarray, np.ndarray]",
        scipy_dense.qr(basis.T, mode="economic", pivoting=True),
    )
    k = basis.shape[1]
    diagonal = np.abs(np.diag(triangular))
    if k and diagonal.min() <= 1e-10 * max(diagonal.max(), 1.0):
        raise ValueError("the null-space basis does not have full column rank")
    return tuple(sorted(int(index) for index in pivots[:k]))


def _shared_structure(structure: Tensor, subject: str) -> Tensor:
    """The one matrix of fixed structure that leading axes may repeat.

    A program supplies a field's null space or constraint matrix as data,
    which arrives broadcast along the batch of the field; every copy must
    then be the same matrix.

    Parameters
    ----------
    structure : torch.Tensor
        A matrix ``(r, c)`` or copies of it ``(*lead, r, c)``.
    subject : str
        What the matrix is, for the diagnostic.

    Returns
    -------
    torch.Tensor
        The matrix ``(r, c)``.

    Raises
    ------
    ValueError
        If the tensor is not a matrix or its copies differ.
    """
    if structure.dim() < 2:
        raise ValueError(
            f"the {subject} is a matrix, not shape {tuple(structure.shape)}"
        )
    if structure.dim() == 2:
        return structure
    copies = structure.reshape(-1, *structure.shape[-2:])
    if not bool((copies == copies[0]).all()):
        raise ValueError(
            f"the {subject} is structure shared by the whole batch, "
            "but its copies differ"
        )
    return copies[0]


class GaussianMarkov(D.Distribution):
    """A Gaussian Markov random field with a sparse precision.

    Parameters
    ----------
    loc : torch.Tensor
        Means of shape ``(*batch, n)``.
    precision : SparseMatrix or None
        Symmetric precisions of order ``n``, with their own batch axes;
        positive definite, or positive semidefinite with the declared null
        space.
    null_space : torch.Tensor or None
        For an intrinsic field, a fixed ``(n, k)`` basis of the null space of
        every precision in the batch, or copies of it along leading batch
        axes. None for a proper field.
    constraint_matrix : torch.Tensor or None
        For a proper field conditioned on ``A x = e``, the fixed ``(k, n)``
        matrix ``A`` of full row rank, or copies of it along leading axes.
    constraint_value : torch.Tensor or None
        The right-hand sides ``e`` of shape ``(*batch, k)``; required with
        ``constraint_matrix``.
    rows, cols, values : torch.Tensor or None
        The precision as coordinate triples, in place of ``precision``:
        indices of shape ``(m,)`` or ``(*batch, m)`` and values of shape
        ``(*batch, m)``, repeated positions summed; coordinates that differ
        across the batch share the union of their positions.
    validate_args : bool or None
        Torch argument validation; when on, the null space is checked to be
        annihilated by the precision.

    Raises
    ------
    SparseStructureError
        If the precision is not square of order ``n``.
    ValueError
        If the precision is given in neither or both forms, a null space and
        constraints are both given, copies of the null space or constraint
        matrix differ across the batch, the null space requires a gradient, has the wrong shape or is not annihilated by the
        precision, or the constraint arguments are incomplete.
    """

    has_rsample = False

    @property
    def arg_constraints(self) -> dict[str, constraints.Constraint]:
        """No tensor argument is checked by torch; the precision is a sparse value.

        Returns
        -------
        dict[str, Constraint]
            The real-vector location.
        """
        return {"loc": constraints.real_vector}

    support = constraints.real_vector  # pyright: ignore[reportIncompatibleMethodOverride, reportAssignmentType]

    def __init__(
        self,
        loc: Tensor,
        precision: SparseMatrix | None = None,
        null_space: Tensor | None = None,
        constraint_matrix: Tensor | None = None,
        constraint_value: Tensor | None = None,
        *,
        rows: Tensor | None = None,
        cols: Tensor | None = None,
        values: Tensor | None = None,
        validate_args: bool | None = None,
    ) -> None:
        from quivers.continuous.sparse import SparseStructureError

        n = loc.shape[-1]
        self._arguments: dict[str, LawArgument] = {
            "loc": loc,
            "precision": precision,
            "null_space": null_space,
            "constraint_matrix": constraint_matrix,
            "constraint_value": constraint_value,
            "rows": rows,
            "cols": cols,
            "values": values,
            "validate_args": validate_args,
        }
        if precision is None:
            if rows is None or cols is None or values is None:
                raise ValueError(
                    "a GaussianMarkov precision is a sparse matrix or rows, cols "
                    "and values"
                )
            if values.dim() < 1:
                raise ValueError("precision values need a trailing entry axis")
            precision_batch = torch.broadcast_shapes(rows.shape[:-1], values.shape[:-1])
        elif rows is not None or cols is not None or values is not None:
            raise ValueError(
                "a GaussianMarkov precision is given once, as a matrix or as triples"
            )
        elif precision.shape != (n, n):
            raise SparseStructureError(
                f"GaussianMarkov precision of shape {precision.shape} for {n} sites"
            )
        else:
            precision_batch = precision.batch_shape
        self._given_precision = precision
        self._triples = (rows, cols, values)
        if null_space is not None:
            null_space = _shared_structure(null_space, "null space")
        if constraint_matrix is not None:
            constraint_matrix = _shared_structure(
                constraint_matrix, "constraint matrix"
            )
        if null_space is not None and constraint_matrix is not None:
            raise ValueError(
                "an intrinsic GaussianMarkov field is constrained by its null space; "
                "linear constraints apply to proper fields"
            )
        if (constraint_matrix is None) != (constraint_value is None):
            raise ValueError("constraint_matrix and constraint_value go together")
        self.loc = loc
        self.null_space = null_space
        self.constraint_matrix = constraint_matrix
        self.constraint_value = constraint_value
        if null_space is not None:
            if null_space.requires_grad:
                raise ValueError(
                    "the null space of an intrinsic field is fixed structure, not a parameter"
                )
            if null_space.dim() != 2 or null_space.shape[0] != n:
                raise ValueError(
                    f"null space of shape {tuple(null_space.shape)} for {n} sites"
                )
        if constraint_matrix is not None:
            if constraint_matrix.dim() != 2 or constraint_matrix.shape[1] != n:
                raise ValueError(
                    f"constraint matrix of shape {tuple(constraint_matrix.shape)} for "
                    f"{n} sites"
                )
            if (
                constraint_value is None
                or constraint_value.shape[-1] != constraint_matrix.shape[0]
            ):
                raise ValueError(
                    "constraint value must have one entry per constraint row"
                )
        batch = torch.broadcast_shapes(loc.shape[:-1], precision_batch)
        if constraint_value is not None:
            batch = torch.broadcast_shapes(batch, constraint_value.shape[:-1])
        super().__init__(
            batch_shape=batch, event_shape=torch.Size((n,)), validate_args=validate_args
        )

    @cached_property
    def precision(self) -> SparseMatrix:
        """The sparse precision.

        Coordinate triples are assembled here, on first use, since reading
        their indices is host work.

        Returns
        -------
        SparseMatrix
            The precision, with its own batch axes.

        Raises
        ------
        ValueError
            If the precision was given in neither form.
        """

        from quivers.continuous import sparse as sp

        if self._given_precision is not None:
            return self._given_precision
        rows, cols, values = self._triples
        if rows is None or cols is None or values is None:
            raise ValueError(
                "a GaussianMarkov precision is a sparse matrix or rows, cols and values"
            )
        n = self.event_shape[0]
        return sp.sparse_coo(rows, cols, values, n, n)

    @cached_property
    def _null_structure(self) -> tuple[tuple[int, ...] | None, Tensor]:
        """The kept sites and the null-space volume term of an intrinsic field.

        The pivot choice reads the basis on the host, so it is made on first
        use; so is the check that the precision annihilates the basis.

        Returns
        -------
        tuple[tuple[int, ...] or None, torch.Tensor]
            The sites outside the pivots, ``None`` for a field without a null
            space, and ``log det(V^T V) - 2 log|det V_I|``.

        Raises
        ------
        ValueError
            If the basis does not have full column rank or, under argument
            validation, the precision does not annihilate it.
        """

        from quivers.continuous import sparse as sp

        loc = self.loc
        if self.null_space is None:
            return None, loc.new_zeros(())
        n = self.event_shape[0]
        pivots = _pivot_indices(self.null_space)
        basis = self._basis
        gram = basis.T @ basis
        block = basis[list(pivots)]
        if self._validate_args:
            precision = self.precision
            residual = sp.matmul(precision, basis.to(precision.values.dtype))
            scale_q = precision.values.detach().abs().max().clamp_min(1.0)
            if residual.detach().abs().max() > 1e-8 * scale_q * n:
                raise ValueError(
                    "the declared null space is not annihilated by the precision"
                )
        return (
            tuple(sorted(set(range(n)) - set(pivots))),
            torch.logdet(gram) - 2.0 * torch.linalg.slogdet(block).logabsdet,
        )

    @property
    def _kept(self) -> tuple[int, ...] | None:
        """The sites outside the null-space pivots, ``None`` for no null space.

        Returns
        -------
        tuple[int, ...] or None
            Sorted site indices.
        """
        return self._null_structure[0]

    @property
    def _null_log_volume(self) -> Tensor:
        """``log det(V^T V) - 2 log|det V_I|``, zero without a null space.

        Returns
        -------
        torch.Tensor
            The volume term of the pseudo-determinant.
        """
        return self._null_structure[1]

    @property
    def _basis(self) -> Tensor:
        """The null-space basis in the location's dtype and device.

        Returns
        -------
        torch.Tensor
            ``(n, k)``.

        Raises
        ------
        ValueError
            If the field has no null space.
        """
        if self.null_space is None:
            raise ValueError("a proper field has no null-space basis")
        return self.null_space.to(dtype=self.loc.dtype, device=self.loc.device)

    @property
    def _gram(self) -> Tensor:
        """``V^T V``.

        Returns
        -------
        torch.Tensor
            ``(k, k)``.
        """
        basis = self._basis
        return basis.T @ basis

    @classmethod
    def from_canonical(
        cls,
        shift: Tensor,
        precision: SparseMatrix,
        validate_args: bool | None = None,
    ) -> GaussianMarkov:
        """The field with canonical parameters ``(b, Q)``, mean ``Q^{-1} b``.

        Parameters
        ----------
        shift : torch.Tensor
            The canonical shift ``b`` of shape ``(*batch, n)``.
        precision : SparseMatrix
            Positive-definite precisions.
        validate_args : bool or None
            Torch argument validation.

        Returns
        -------
        GaussianMarkov
            The proper field.
        """

        from quivers.continuous._sparse_factor import solve

        return cls(
            solve(precision, shift, positive_definite=True),
            precision,
            validate_args=validate_args,
        )

    @property
    def mean(self) -> Tensor:
        """The mean, or for an intrinsic field the location of its subspace.

        Returns
        -------
        torch.Tensor
            ``loc`` broadcast to the batch, kriged onto the constraint for a
            constrained field.
        """
        loc = self.loc.expand(*self.batch_shape, self.event_shape[0])
        if self.constraint_matrix is None:
            return loc
        return self._krige(loc)

    @property
    def rank(self) -> int:
        """The dimension of the subspace the field lives on.

        Returns
        -------
        int
            ``n`` minus the null-space dimension or the number of constraints.
        """
        n = self.event_shape[0]
        if self.null_space is not None:
            return n - self.null_space.shape[1]
        if self.constraint_matrix is not None:
            return n - self.constraint_matrix.shape[0]
        return n

    def log_determinant(self) -> Tensor:
        """``log det Q``, or ``log|Q|^*`` for an intrinsic field.

        Returns
        -------
        torch.Tensor
            Log (pseudo-)determinants of the precision batch.
        """

        from quivers.continuous._sparse_factor import logdet
        from quivers.continuous import sparse as sp

        if self._kept is None:
            return logdet(self.precision)
        return logdet(sp.principal_submatrix(self.precision, self._kept)) + (
            self._null_log_volume
        )

    def log_prob(self, value: Tensor) -> Tensor:
        """The log density at a point.

        Parameters
        ----------
        value : torch.Tensor
            Points of shape ``(*sample, *batch, n)``.

        Returns
        -------
        torch.Tensor
            Log densities of shape ``(*sample, *batch)``.
        """

        from quivers.continuous._host_laws import host_log_prob

        if self._validate_args:
            self._validate_sample(value)
        return host_log_prob(type(self), self._arguments, value)

    def _host_log_prob(self, value: Tensor) -> Tensor:
        """Score eagerly, assembling and factoring the precision on the host.

        Parameters
        ----------
        value : torch.Tensor
            Points of shape ``(*sample, *batch, n)``.

        Returns
        -------
        torch.Tensor
            Log densities of shape ``(*sample, *batch)``.
        """

        from quivers.continuous._sparse_factor import solve_columns
        from quivers.continuous import sparse as sp

        residual = value - self.loc
        quadratic = sp.quadratic_form(self.precision, residual)
        # The unconditioned density of a constrained field has full rank; the
        # constraint terms below remove the constrained directions.
        dimension = (
            self.event_shape[0] if self.constraint_matrix is not None else self.rank
        )
        result = (
            -0.5 * dimension * _LOG_2PI + 0.5 * self.log_determinant() - 0.5 * quadratic
        )
        if self.constraint_matrix is None or self.constraint_value is None:
            return result
        matrix = self.constraint_matrix.to(dtype=value.dtype, device=value.device)
        covariance = matrix @ solve_columns(
            self.precision, matrix.T, positive_definite=True
        )
        constraint = D.MultivariateNormal(
            torch.einsum("kn,...n->...k", matrix, self.loc),
            covariance_matrix=covariance,
        )
        return (
            result
            - constraint.log_prob(self.constraint_value)
            - 0.5 * torch.logdet(matrix @ matrix.T)
        )

    def _krige(self, draws: Tensor) -> Tensor:
        """Correct draws onto the constraint ``A x = e``.

        Parameters
        ----------
        draws : torch.Tensor
            Unconstrained draws of shape ``(*sample, *batch, n)``.

        Returns
        -------
        torch.Tensor
            ``x - Q^{-1} A^T (A Q^{-1} A^T)^{-1} (A x - e)``.
        """

        from quivers.continuous._sparse_factor import solve_columns

        matrix = self.constraint_matrix
        value = self.constraint_value
        if matrix is None or value is None:
            raise ValueError("kriging needs a constrained field")
        matrix = matrix.to(dtype=draws.dtype, device=draws.device)
        gain = solve_columns(self.precision, matrix.T, positive_definite=True)
        covariance = matrix @ gain
        misfit = torch.einsum("kn,...n->...k", matrix, draws) - value
        weights = torch.linalg.solve(covariance, misfit[..., None])[..., 0]
        return draws - torch.einsum("...nk,...k->...n", gain, weights)

    def sample(
        self, sample_shape: torch.Size | tuple[int, ...] = torch.Size()
    ) -> Tensor:
        """Draw from the field by sparse factorization and back-substitution.

        Parameters
        ----------
        sample_shape : torch.Size or tuple[int, ...]
            Leading sample axes.

        Returns
        -------
        torch.Tensor
            Draws of shape ``(*sample_shape, *batch, n)``, without gradient.
        """

        from quivers.continuous._host_laws import host_sample

        return host_sample(type(self), self._arguments, torch.Size(sample_shape))

    def _host_sample(self, sample_shape: torch.Size) -> Tensor:
        """Draw eagerly, factoring the precision on the host.

        Parameters
        ----------
        sample_shape : torch.Size
            Leading sample axes.

        Returns
        -------
        torch.Tensor
            Draws of shape ``(*sample_shape, *batch, n)``, without gradient.
        """

        from quivers.continuous._sparse_factor import factor_symmetric
        import numpy as np
        from quivers.continuous import sparse as sp

        n = self.event_shape[0]
        count = int(math.prod(sample_shape))
        precision = self.precision
        kept: tuple[int, ...] = tuple(range(n)) if self._kept is None else self._kept
        if self._kept is not None:
            precision = sp.principal_submatrix(precision, kept)
        dtype = self.loc.dtype
        with torch.no_grad():
            values = precision.values.detach().expand(
                *self.batch_shape, precision.pattern.nnz
            )
            flat = (
                values.reshape(-1, precision.pattern.nnz)
                .to(device="cpu", dtype=torch.float64)
                .numpy()
            )
            draws = np.zeros((flat.shape[0], n, count))
            noise = torch.randn(flat.shape[0], len(kept), count, dtype=torch.float64)
            for member, row in enumerate(flat):
                factor = factor_symmetric(precision.pattern, row)
                product = factor.precision_factor_product(noise[member].numpy())
                draws[member][list(kept)] = factor.solve(product)
            result = torch.as_tensor(draws, dtype=dtype, device=self.loc.device)
            result = result.reshape(*self.batch_shape, n, count).movedim(-1, 0)
            result = result.reshape(*sample_shape, *self.batch_shape, n)
            if self.null_space is not None:
                basis = self._basis
                coefficients = torch.linalg.solve(
                    self._gram, torch.einsum("nk,...n->...k", basis, result)[..., None]
                )[..., 0]
                result = result - torch.einsum("nk,...k->...n", basis, coefficients)
            result = result + self.loc.detach()
            if self.constraint_matrix is not None:
                result = self._krige(result)
        return result

    def entropy(self) -> Tensor:
        """The differential entropy on the field's subspace.

        Returns
        -------
        torch.Tensor
            ``(rank / 2)(1 + log 2π) - (1/2) log|Q|^*`` for a proper or
            intrinsic field; for a field conditioned on ``A x = e``, with
            ``S = A Q^{-1} A^T``, the pseudo-determinant of the conditional
            covariance is ``det(A A^T) / (det Q det S)``.
        """

        from quivers.continuous._sparse_factor import solve_columns

        base = 0.5 * self.rank * (1.0 + _LOG_2PI) - 0.5 * self.log_determinant()
        if self.constraint_matrix is None:
            return base
        matrix = self.constraint_matrix.to(dtype=self.loc.dtype, device=self.loc.device)
        covariance = matrix @ solve_columns(
            self.precision, matrix.T, positive_definite=True
        )
        return (
            base
            - 0.5 * torch.logdet(covariance)
            + 0.5 * torch.logdet(matrix @ matrix.T)
        )


__all__ = ["GaussianMarkov"]
