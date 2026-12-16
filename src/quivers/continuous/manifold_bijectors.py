"""Bijectors onto matrix manifolds: Stiefel and rotation groups, SPD cones.

A latent on a manifold $\\mathcal{M}$ embedded in $\\mathbb{R}^{n \\times k}$
is sampled by Hamiltonian Monte Carlo in unconstrained coordinates
$x \\in \\mathbb{R}^d$, $d = \\dim \\mathcal{M}$, pushed onto the manifold by
a smooth injective map $f$ whose image has full measure.

**Jacobian convention.** Densities on a manifold are taken with respect to
its *Hausdorff measure*: the $d$-dimensional volume that the Frobenius
inner product $\\langle U, V \\rangle = \\operatorname{tr}(U^\\top V)$ of the
ambient matrix space induces on $\\mathcal{M}$. For a map $f$ with ambient
Jacobian $J_f(x) \\in \\mathbb{R}^{nk \\times d}$ the volume factor is

$$\\log \\bigl|\\det J_f(x)\\bigr| := \\tfrac{1}{2} \\log \\det
\\bigl(J_f(x)^\\top J_f(x)\\bigr),$$

so the pushforward of a density $p$ on $\\mathbb{R}^d$ has Hausdorff density
$p(f^{-1}(Q)) \\exp(-\\log|\\det J_f|)$, and an unconstrained sampler
targeting $\\pi(f(x)) \\exp(\\log|\\det J_f(x)|)$ samples $\\pi$ on the
manifold. The uniform law on $\\mathcal{M}$ is the constant density
$1 / \\operatorname{vol}(\\mathcal{M})$ in this measure
([`stiefel_log_volume`][quivers.continuous.manifold_bijectors.stiefel_log_volume]).
For the SPD cone the reference measure is Lebesgue measure on the lower
triangle, the convention of
[`PositiveDefiniteTransform`][quivers.continuous._matrix.PositiveDefiniteTransform].

**Cayley coordinates of the Stiefel manifold.** Let
$E = [I_k; 0] \\in \\mathbb{R}^{n \\times k}$ and

$$A = \\begin{pmatrix} B & -C^\\top \\\\ C & 0 \\end{pmatrix},
\\quad B \\in \\mathfrak{so}(k),\\ C \\in \\mathbb{R}^{(n-k) \\times k},$$

with $x$ the strict lower triangle of $B$ (row-major) followed by $C$
(row-major), $d = nk - k(k+1)/2$. The
[Cayley transform](https://en.wikipedia.org/wiki/Cayley_transform)
$Q = (I - A)(I + A)^{-1} E$ is a diffeomorphism from $\\mathbb{R}^d$ onto
the open dense subset of the
[Stiefel manifold](https://en.wikipedia.org/wiki/Stiefel_manifold)
$V(n, k) = \\{Q : Q^\\top Q = I_k\\}$ on which $I_k + Q_{1:k}$ is
invertible ([Jauch, Hoff and Dunson 2020](https://doi.org/10.3150/19-BEJ1176)).
Its volume factor is

$$\\log |\\det J| = \\bigl(d + \\tfrac{k(k-1)}{4}\\bigr) \\log 2
- (n - 1) \\log \\det (I_n + A).$$

For $k = n$ the image is the rotation group $SO(n)$, the identity component
of $O(n)$: a continuous latent cannot cross between the two components of
$O(n)$, so an orthogonal latent ranges over rotations, which loses nothing
when the likelihood is invariant under reflecting a column.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import cast

import torch
from torch import Tensor
from torch.distributions import Distribution, constraints
from torch.distributions.constraint_registry import biject_to, transform_to
from torch.distributions.transforms import Transform

from quivers.continuous._batch_selection import select_parameter
from quivers.continuous._matrix import PositiveDefiniteTransform
from quivers.continuous.bijectors import Bijector
from quivers.qiec.bijectors import BijectorContract
from quivers.qiec.families import FamilyParameter
from quivers.qiec.kinds import NAT
from quivers.qiec.types import (
    IndexLiteral,
    IndexTerm,
    IndexVariable,
    evaluate_index,
    render_static,
)

__all__ = [
    "BijectorTransform",
    "CayleyBijector",
    "CholeskyBijector",
    "HouseholderBijector",
    "StiefelUniform",
    "SymmetricExpBijector",
    "orthogonal",
    "stiefel",
    "stiefel_log_volume",
    "stiefel_projection",
    "StiefelConstraint",
]


def _dimension(n: int, k: int) -> int:
    """The dimension of the Stiefel manifold ``V(n, k)``.

    Parameters
    ----------
    n, k : int
        Ambient rows and frame columns.

    Returns
    -------
    int
        ``n k - k (k + 1) / 2``.
    """
    return n * k - k * (k + 1) // 2


def _frame_sizes(n: int, k: int | None) -> tuple[int, int]:
    """Validate a frame size.

    Parameters
    ----------
    n : int
        Ambient rows.
    k : int or None
        Frame columns; ``None`` for ``n``.

    Returns
    -------
    tuple[int, int]
        ``(n, k)``.

    Raises
    ------
    ValueError
        If ``k`` is not in ``1..n``.
    """
    columns = n if k is None else int(k)
    if n < 1 or not 1 <= columns <= n:
        raise ValueError(f"a Stiefel frame needs 1 <= k <= n, not n={n}, k={columns}")
    return int(n), columns


def _unsized(variable: IndexVariable) -> int:
    """Refuse to count an axis whose extent is a size variable.

    Parameters
    ----------
    variable : IndexVariable
        The variable the extent mentions.

    Returns
    -------
    int
        Never returns.

    Raises
    ------
    ValueError
        Always: a manifold map fixes its coordinate count at construction,
        so the axis it maps must have a known extent.
    """
    raise ValueError(
        f"the coordinate axis has the symbolic extent {render_static(variable)}, "
        "not a known count"
    )


def _coordinate_count(name: str, domain: tuple[IndexTerm, ...]) -> int:
    """The number of coordinates on the last axis a manifold map takes.

    Parameters
    ----------
    name : str
        The bijector's name, for the message.
    domain : tuple[IndexTerm, ...]
        The shape of the coordinates.

    Returns
    -------
    int
        The extent of the last axis.

    Raises
    ------
    ValueError
        If the domain has no axis, or its last axis is not a natural-number
        extent of known size.
    """
    if not domain:
        raise ValueError(f"{name} maps a vector of coordinates, not a scalar")
    try:
        return evaluate_index(domain[-1], _unsized)
    except TypeError as error:
        raise ValueError(
            f"{name} maps an axis counting coordinates, not {render_static(domain[-1])}"
        ) from error


def _static_size(name: str, parameter: str, static: Mapping[str, int]) -> int:
    """An integer parameter fixed at construction.

    Parameters
    ----------
    name : str
        The bijector's name, for the message.
    parameter : str
        The parameter's name.
    static : Mapping[str, int]
        The values of the integer parameters given as literals.

    Returns
    -------
    int
        The parameter's value.

    Raises
    ------
    ValueError
        If the parameter is not given as an integer literal, or is not
        positive.
    """
    if parameter not in static:
        raise ValueError(
            f"{name} takes {parameter!r} as an integer literal, which fixes the "
            "shape it maps onto"
        )
    value = static[parameter]
    if value < 1:
        raise ValueError(f"{name} takes a positive {parameter!r}, not {value}")
    return value


def _matrix_shape(
    domain: tuple[IndexTerm, ...], rows: int, columns: int
) -> tuple[IndexTerm, ...]:
    """The shape of matrices replacing a domain's coordinate axis.

    Parameters
    ----------
    domain : tuple[IndexTerm, ...]
        The shape of the coordinates; its leading axes are kept.
    rows, columns : int
        The matrix's sides.

    Returns
    -------
    tuple[IndexTerm, ...]
        The leading axes followed by ``(rows, columns)``.
    """
    return (
        *domain[:-1],
        IndexLiteral(value=rows, sort=NAT),
        IndexLiteral(value=columns, sort=NAT),
    )


def stiefel_log_volume(n: int, k: int | None = None) -> float:
    """The log Hausdorff volume of ``V(n, k)`` under the Frobenius metric.

    $\\operatorname{vol} V(n, k) = 2^{k(k-1)/4} \\prod_{i=n-k+1}^{n}
    \\frac{2 \\pi^{i/2}}{\\Gamma(i/2)}$: the product of sphere volumes is the
    volume under the metric in which the fibration by first columns is a
    Riemannian submersion, and each of the $k(k-1)/2$ skew directions has
    Frobenius length $\\sqrt{2}$ times its length there. For ``k = n`` this is
    the volume of $O(n)$; the rotation group has half of it.

    Parameters
    ----------
    n : int
        Ambient rows.
    k : int or None
        Frame columns; ``None`` for ``n``.

    Returns
    -------
    float
        The log volume.

    Raises
    ------
    ValueError
        If ``k`` is not in ``1..n``.
    """
    n, k = _frame_sizes(n, k)
    spheres = sum(
        math.log(2.0) + 0.5 * i * math.log(math.pi) - math.lgamma(0.5 * i)
        for i in range(n - k + 1, n + 1)
    )
    return 0.25 * k * (k - 1) * math.log(2.0) + spheres


def stiefel_projection(matrix: Tensor) -> Tensor:
    """The orthonormal frame of a full-rank matrix by sign-corrected QR.

    ``matrix = Q R`` with ``R``'s diagonal made positive by flipping the
    matching columns of ``Q``. The result is unique, and a Gaussian matrix
    maps to a Haar-uniform frame
    ([Mezzadri 2007](https://doi.org/10.48550/arXiv.math-ph/0609050)).

    Parameters
    ----------
    matrix : torch.Tensor
        Matrices of shape ``(..., n, k)`` with ``k <= n``.

    Returns
    -------
    torch.Tensor
        Frames of the same shape with orthonormal columns.

    Raises
    ------
    ValueError
        If the matrices have more columns than rows or are rank deficient.
    """
    if matrix.dim() < 2 or matrix.shape[-1] > matrix.shape[-2]:
        raise ValueError(
            f"a Stiefel frame needs at most as many columns as rows, not {tuple(matrix.shape)}"
        )
    q, r = torch.linalg.qr(matrix)
    diagonal = torch.diagonal(r, dim1=-2, dim2=-1)
    if bool((diagonal == 0).any()):
        raise ValueError("a rank-deficient matrix has no orthonormal frame")
    return q * torch.sign(diagonal).unsqueeze(-2)


class Stiefel(constraints.Constraint):
    """The constraint ``Q^T Q = I_k`` on ``n x k`` matrices.

    With ``rotation`` (only for ``k = n``) it also requires ``det Q = 1``:
    the image of the Cayley transform.

    Parameters
    ----------
    n : int
        Ambient rows.
    k : int or None
        Frame columns; ``None`` for ``n``.
    rotation : bool
        Require determinant one; needs ``k = n``.
    tolerance : float
        The largest entry of ``Q^T Q - I`` accepted.

    Raises
    ------
    ValueError
        If ``k`` is not in ``1..n`` or ``rotation`` is asked of a non-square
        frame.
    """

    event_dim = 2
    is_discrete = False

    def __init__(
        self,
        n: int,
        k: int | None = None,
        *,
        rotation: bool = False,
        tolerance: float = 1e-8,
    ) -> None:
        self.n, self.k = _frame_sizes(n, k)
        if rotation and self.k != self.n:
            raise ValueError("only a square frame can be a rotation")
        self.rotation = rotation
        self.tolerance = float(tolerance)
        super().__init__()

    def check(self, value: Tensor) -> Tensor:
        """Whether each matrix is an orthonormal frame of the declared size.

        Parameters
        ----------
        value : torch.Tensor
            Matrices of shape ``(..., n, k)``.

        Returns
        -------
        torch.Tensor
            Booleans of shape ``value.shape[:-2]``.
        """
        if value.shape[-2:] != (self.n, self.k):
            return torch.zeros(value.shape[:-2], dtype=torch.bool, device=value.device)
        eye = torch.eye(self.k, dtype=value.dtype, device=value.device)
        gram = value.transpose(-1, -2) @ value
        ok = (gram - eye).abs().amax((-1, -2)) <= self.tolerance
        if self.rotation:
            ok = ok & (torch.linalg.det(value) > 0)
        return ok

    def unconstrained_dim(self, constrained_dim: int) -> int:
        """The manifold's dimension.

        Parameters
        ----------
        constrained_dim : int
            The ambient size ``n k`` of a site.

        Returns
        -------
        int
            ``n k - k (k + 1) / 2``.

        Raises
        ------
        ValueError
            If the site's ambient size is not ``n k``.
        """
        if constrained_dim != self.n * self.k:
            raise ValueError(
                f"a {self.n} x {self.k} Stiefel site has {self.n * self.k} entries, "
                f"not {constrained_dim}"
            )
        return _dimension(self.n, self.k)

    def __eq__(self, other: object) -> bool:
        """Equal constraints declare the same frame.

        Parameters
        ----------
        other : object
            The other constraint.

        Returns
        -------
        bool
            Whether sizes, rotation and tolerance agree.
        """
        return isinstance(other, Stiefel) and (
            other.n,
            other.k,
            other.rotation,
            other.tolerance,
        ) == (self.n, self.k, self.rotation, self.tolerance)

    def __hash__(self) -> int:
        """A hash agreeing with equality.

        Returns
        -------
        int
            The hash of the declared frame.
        """
        return hash((Stiefel, self.n, self.k, self.rotation, self.tolerance))

    def __repr__(self) -> str:
        """The constraint's spelling.

        Returns
        -------
        str
            ``Stiefel(n, k)`` or ``Rotation(n)``.
        """
        if self.rotation:
            return f"Rotation({self.n})"
        return f"Stiefel({self.n}, {self.k})"


def stiefel(n: int, k: int) -> Stiefel:
    """The Stiefel constraint ``V(n, k)``.

    Parameters
    ----------
    n, k : int
        Ambient rows and frame columns.

    Returns
    -------
    Stiefel
        The constraint.
    """
    return Stiefel(n, k)


def orthogonal(n: int) -> Stiefel:
    """The rotation constraint ``SO(n)``, the support of an orthogonal latent.

    Parameters
    ----------
    n : int
        The matrix order.

    Returns
    -------
    Stiefel
        The square frame constraint with determinant one.
    """
    return Stiefel(n, n, rotation=True)


class CayleyBijector(Bijector):
    """The Cayley map from ``R^d`` onto the Stiefel manifold ``V(n, k)``.

    See the module documentation for the coordinates and the volume factor.

    Parameters
    ----------
    n : int
        Ambient rows.
    k : int or None
        Frame columns; ``None`` for the rotation group ``SO(n)``.

    Raises
    ------
    ValueError
        If ``k`` is not in ``1..n``.
    """

    contract = BijectorContract(
        name="Cayley",
        parameters=(
            FamilyParameter(name="n", constraint="nonnegative_integer", rank=0),
            FamilyParameter(name="k", constraint="nonnegative_integer", rank=0),
        ),
        codomain="stiefel",
        event_rank=1,
    )
    _batch_parameter_names = ()
    jacobian_event_dim = 1

    def __init__(self, n: int, k: int | None = None) -> None:
        self.n, self.k = _frame_sizes(n, k)
        self.dimension = _dimension(self.n, self.k)
        self._lower = torch.tril_indices(self.k, self.k, -1)
        self._constant = (self.dimension + 0.25 * self.k * (self.k - 1)) * math.log(2.0)

    @classmethod
    def codomain_shape(
        cls,
        domain: tuple[IndexTerm, ...],
        parameters: Mapping[str, tuple[IndexTerm, ...]],
        static: Mapping[str, int],
    ) -> tuple[IndexTerm, ...]:
        """Vectors of ``d = n k - k (k + 1) / 2`` coordinates map to ``n x k`` frames.

        Parameters
        ----------
        domain : tuple[IndexTerm, ...]
            The shape of the coordinates.
        parameters : Mapping[str, tuple[IndexTerm, ...]]
            Unused: both parameters are integers.
        static : Mapping[str, int]
            The values of ``n`` and ``k``.

        Returns
        -------
        tuple[IndexTerm, ...]
            The domain's leading axes followed by ``(n, k)``.

        Raises
        ------
        ValueError
            If ``n`` or ``k`` is not an integer literal, ``k`` is not in
            ``1..n``, or the last axis of the domain does not count ``d``
            coordinates.
        """
        n, k = _frame_sizes(
            _static_size("Cayley", "n", static), _static_size("Cayley", "k", static)
        )
        count = _coordinate_count("Cayley", domain)
        if count != _dimension(n, k):
            raise ValueError(
                f"Cayley coordinates of V({n}, {k}) have {_dimension(n, k)} "
                f"entries, not {count}"
            )
        return _matrix_shape(domain, n, k)

    def forward_shape(self, shape: torch.Size) -> torch.Size:
        """Coordinates to frames.

        Parameters
        ----------
        shape : torch.Size
            ``(..., d)``.

        Returns
        -------
        torch.Size
            ``(..., n, k)``.

        Raises
        ------
        ValueError
            If the last axis is not ``d``.
        """
        if not shape or shape[-1] != self.dimension:
            raise ValueError(
                f"Cayley coordinates of V({self.n}, {self.k}) have {self.dimension} "
                f"entries, not shape {tuple(shape)}"
            )
        return torch.Size((*shape[:-1], self.n, self.k))

    def inverse_shape(self, shape: torch.Size) -> torch.Size:
        """Frames to coordinates.

        Parameters
        ----------
        shape : torch.Size
            ``(..., n, k)``.

        Returns
        -------
        torch.Size
            ``(..., d)``.

        Raises
        ------
        ValueError
            If the trailing axes are not ``(n, k)``.
        """
        if len(shape) < 2 or tuple(shape[-2:]) != (self.n, self.k):
            raise ValueError(
                f"frames of V({self.n}, {self.k}) have shape (..., {self.n}, {self.k}), "
                f"not {tuple(shape)}"
            )
        return torch.Size((*shape[:-2], self.dimension))

    def skew(self, x: Tensor) -> Tensor:
        """The skew-symmetric generator ``A`` of coordinates.

        Parameters
        ----------
        x : torch.Tensor
            Coordinates ``(..., d)``.

        Returns
        -------
        torch.Tensor
            ``A`` of shape ``(..., n, n)``.
        """
        self.forward_shape(x.shape)
        n, k = self.n, self.k
        inner = self._lower.shape[1]
        lower = x.new_zeros(*x.shape[:-1], n, n)
        lower[..., self._lower[0], self._lower[1]] = x[..., :inner]
        lower[..., k:, :k] = x[..., inner:].reshape(*x.shape[:-1], n - k, k)
        return lower - lower.transpose(-1, -2)

    def forward(self, x: Tensor) -> Tensor:
        """``Q = (I - A)(I + A)^{-1} E = 2 (I + A)^{-1} E - E``.

        Parameters
        ----------
        x : torch.Tensor
            Coordinates ``(..., d)``.

        Returns
        -------
        torch.Tensor
            Frames ``(..., n, k)``.
        """
        generator = self.skew(x)
        eye = torch.eye(self.n, dtype=x.dtype, device=x.device)
        frame = eye[:, : self.k]
        return (
            2.0
            * torch.linalg.solve(
                eye + generator, frame.expand_as(generator[..., : self.k])
            )
            - frame
        )

    def inverse(self, y: Tensor) -> Tensor:
        """Coordinates of frames, from ``(I + A)(Q + E) = 2 E``.

        With ``P = Q + E`` split into its first ``k`` rows ``P_1`` and the rest
        ``P_2``: ``C = -P_2 P_1^{-1}`` and ``B = (2 I + C^T P_2) P_1^{-1} - I``.

        Parameters
        ----------
        y : torch.Tensor
            Frames ``(..., n, k)``.

        Returns
        -------
        torch.Tensor
            Coordinates ``(..., d)``.
        """
        self.inverse_shape(y.shape)
        k = self.k
        eye = torch.eye(k, dtype=y.dtype, device=y.device)
        top = y[..., :k, :] + eye
        bottom = y[..., k:, :]
        # X P_1 = R  <=>  P_1^T X^T = R^T.
        coupling = -torch.linalg.solve(
            top.transpose(-1, -2), bottom.transpose(-1, -2)
        ).transpose(-1, -2)
        block = (
            torch.linalg.solve(
                top.transpose(-1, -2),
                (2.0 * eye + coupling.transpose(-1, -2) @ bottom).transpose(-1, -2),
            ).transpose(-1, -2)
            - eye
        )
        block = 0.5 * (block - block.transpose(-1, -2))
        inner = block[..., self._lower[0], self._lower[1]]
        return torch.cat([inner, coupling.reshape(*y.shape[:-2], -1)], dim=-1)

    def forward_log_det_jacobian(self, x: Tensor) -> Tensor:
        """``(d + k(k-1)/4) log 2 - (n - 1) log det(I + A)``.

        Parameters
        ----------
        x : torch.Tensor
            Coordinates ``(..., d)``.

        Returns
        -------
        torch.Tensor
            Log volume factors of shape ``x.shape[:-1]``.
        """
        generator = self.skew(x)
        eye = torch.eye(self.n, dtype=x.dtype, device=x.device)
        # det(I + A) = det(I + A^T A) ^ (1/2) > 0 for skew A.
        _, logabsdet = torch.linalg.slogdet(eye + generator)
        return self._constant - (self.n - 1) * logabsdet

    def inverse_log_det_jacobian(self, y: Tensor) -> Tensor:
        """Minus the forward factor at the frame's coordinates.

        Parameters
        ----------
        y : torch.Tensor
            Frames ``(..., n, k)``.

        Returns
        -------
        torch.Tensor
            Log volume factors of shape ``y.shape[:-2]``.
        """
        return -self.forward_log_det_jacobian(self.inverse(y))


class HouseholderBijector(Bijector):
    """A product of Householder reflections, ``y = H_1 H_2 ... H_m x``.

    ``H_i = I - 2 v_i v_i^T / |v_i|^2``. Every product of reflections is
    orthogonal, so the map preserves volume (log Jacobian zero) and its
    inverse applies the reflections in reverse order. Any element of
    ``O(n)`` is a product of at most ``n`` reflections.

    Parameters
    ----------
    vectors : torch.Tensor
        Reflection normals of shape ``(*batch, m, n)``, nonzero.

    Raises
    ------
    ValueError
        If ``vectors`` has fewer than two axes or a zero normal.
    """

    contract = BijectorContract(
        name="Householder",
        parameters=(FamilyParameter(name="vectors", constraint="real", rank=2),),
        event_rank=1,
    )
    jacobian_event_dim = 1
    _batch_parameter_names = ("vectors",)

    @classmethod
    def codomain_shape(
        cls,
        domain: tuple[IndexTerm, ...],
        parameters: Mapping[str, tuple[IndexTerm, ...]],
        static: Mapping[str, int],
    ) -> tuple[IndexTerm, ...]:
        """Vectors of the normals' length map to vectors of that length.

        Parameters
        ----------
        domain : tuple[IndexTerm, ...]
            The shape of the vectors mapped.
        parameters : Mapping[str, tuple[IndexTerm, ...]]
            The intrinsic shape ``(m, n)`` of the normals.
        static : Mapping[str, int]
            Unused.

        Returns
        -------
        tuple[IndexTerm, ...]
            The domain shape.

        Raises
        ------
        ValueError
            If the normals are not a matrix, or the vectors are not of
            their length.
        """
        normals = parameters["vectors"]
        if len(normals) != 2:
            raise ValueError("Householder takes its normals as the rows of a matrix")
        if not domain or domain[-1] != normals[-1]:
            raise ValueError(
                "Householder reflects vectors of its normals' length, not values "
                f"of shape {tuple(render_static(axis) for axis in domain)}"
            )
        return domain

    def __init__(self, vectors: Tensor) -> None:
        vectors = torch.as_tensor(vectors)
        if vectors.dim() < 2:
            raise ValueError("Householder normals need shape (..., m, n)")
        norms = vectors.square().sum(-1)
        if bool((norms == 0).any()):
            raise ValueError("a Householder normal must be nonzero")
        self.vectors = vectors
        self._units = vectors / norms.sqrt().unsqueeze(-1)

    def select_batch(self, batch_shape, active, *, event_shape=(), output_shape=None):
        """Select the normals of active batch rows.

        Parameters
        ----------
        batch_shape : torch.Size
            Batch of the measure before transformation.
        active : torch.Tensor
            Boolean selection over that batch.
        event_shape : tuple[int, ...]
            Intrinsic event axes; unused, the normals have their own.
        output_shape : torch.Size or None
            Optional shape for the selected batch axes.

        Returns
        -------
        HouseholderBijector
            The reflections of the selected rows.
        """
        del event_shape
        expanded = self.vectors.expand(*batch_shape, *self.vectors.shape[-2:])
        return HouseholderBijector(
            select_parameter(
                expanded, batch_shape, 2, active, output_shape=output_shape
            )
        )

    def _apply(self, x: Tensor, order: range) -> Tensor:
        """Reflect ``x`` by the normals in an order.

        Parameters
        ----------
        x : torch.Tensor
            Vectors ``(..., n)``.
        order : range
            Indices of the normals, the first applied first.

        Returns
        -------
        torch.Tensor
            Reflected vectors.

        Raises
        ------
        ValueError
            If the vectors are not of the normals' length.
        """
        if x.shape[-1] != self._units.shape[-1]:
            raise ValueError(
                f"Householder reflections act on length-{self._units.shape[-1]} vectors, "
                f"not {tuple(x.shape)}"
            )
        units = self._units.to(dtype=x.dtype, device=x.device)
        for index in order:
            unit = units[..., index, :]
            x = x - 2.0 * (x * unit).sum(-1, keepdim=True) * unit
        return x

    def forward(self, x: Tensor) -> Tensor:
        """Apply ``H_m`` first and ``H_1`` last.

        Parameters
        ----------
        x : torch.Tensor
            Vectors ``(..., n)``.

        Returns
        -------
        torch.Tensor
            ``H_1 ... H_m x``.
        """
        return self._apply(x, range(self._units.shape[-2] - 1, -1, -1))

    def inverse(self, y: Tensor) -> Tensor:
        """Apply ``H_1`` first: each reflection is its own inverse.

        Parameters
        ----------
        y : torch.Tensor
            Vectors ``(..., n)``.

        Returns
        -------
        torch.Tensor
            ``H_m ... H_1 y``.
        """
        return self._apply(y, range(self._units.shape[-2]))

    def forward_log_det_jacobian(self, x: Tensor) -> Tensor:
        """Zero: orthogonal maps preserve volume.

        Parameters
        ----------
        x : torch.Tensor
            Vectors ``(..., n)``.

        Returns
        -------
        torch.Tensor
            Zeros of shape ``x.shape[:-1]``.
        """
        return x.new_zeros(x.shape[:-1])

    def inverse_log_det_jacobian(self, y: Tensor) -> Tensor:
        """Zero: orthogonal maps preserve volume.

        Parameters
        ----------
        y : torch.Tensor
            Vectors ``(..., n)``.

        Returns
        -------
        torch.Tensor
            Zeros of shape ``y.shape[:-1]``.
        """
        return y.new_zeros(y.shape[:-1])


def _lower_size(n: int) -> int:
    """The number of lower-triangular entries of an order-``n`` matrix.

    Parameters
    ----------
    n : int
        The order.

    Returns
    -------
    int
        ``n (n + 1) / 2``.
    """
    return n * (n + 1) // 2


class _SymmetricCoordinates(Bijector):
    """Shared shape logic of maps from lower-triangle coordinates to matrices.

    Parameters
    ----------
    n : int
        The matrix order.

    Raises
    ------
    ValueError
        If ``n`` is not positive.
    """

    _batch_parameter_names = ()
    jacobian_event_dim = 1

    def __init__(self, n: int) -> None:
        if n < 1:
            raise ValueError(f"a matrix order must be positive, not {n}")
        self.n = int(n)
        self._rows, self._cols = torch.tril_indices(self.n, self.n)

    @classmethod
    def codomain_shape(
        cls,
        domain: tuple[IndexTerm, ...],
        parameters: Mapping[str, tuple[IndexTerm, ...]],
        static: Mapping[str, int],
    ) -> tuple[IndexTerm, ...]:
        """Vectors of ``n (n + 1) / 2`` coordinates map to ``n x n`` matrices.

        Parameters
        ----------
        domain : tuple[IndexTerm, ...]
            The shape of the lower-triangle coordinates.
        parameters : Mapping[str, tuple[IndexTerm, ...]]
            Unused: the order is an integer.
        static : Mapping[str, int]
            The value of ``n``.

        Returns
        -------
        tuple[IndexTerm, ...]
            The domain's leading axes followed by ``(n, n)``.

        Raises
        ------
        ValueError
            If ``n`` is not a positive integer literal, or the last axis of
            the domain does not count ``n (n + 1) / 2`` coordinates.
        """
        name = cls.__name__
        n = _static_size(name, "n", static)
        count = _coordinate_count(name, domain)
        if count != _lower_size(n):
            raise ValueError(
                f"order-{n} lower-triangle coordinates have {_lower_size(n)} "
                f"entries, not {count}"
            )
        return _matrix_shape(domain, n, n)

    def forward_shape(self, shape: torch.Size) -> torch.Size:
        """Coordinates to matrices.

        Parameters
        ----------
        shape : torch.Size
            ``(..., n (n + 1) / 2)``.

        Returns
        -------
        torch.Size
            ``(..., n, n)``.

        Raises
        ------
        ValueError
            If the last axis is not ``n (n + 1) / 2``.
        """
        if not shape or shape[-1] != _lower_size(self.n):
            raise ValueError(
                f"order-{self.n} lower-triangle coordinates have {_lower_size(self.n)} "
                f"entries, not shape {tuple(shape)}"
            )
        return torch.Size((*shape[:-1], self.n, self.n))

    def inverse_shape(self, shape: torch.Size) -> torch.Size:
        """Matrices to coordinates.

        Parameters
        ----------
        shape : torch.Size
            ``(..., n, n)``.

        Returns
        -------
        torch.Size
            ``(..., n (n + 1) / 2)``.

        Raises
        ------
        ValueError
            If the trailing axes are not ``(n, n)``.
        """
        if len(shape) < 2 or tuple(shape[-2:]) != (self.n, self.n):
            raise ValueError(
                f"order-{self.n} matrices have shape (..., {self.n}, {self.n}), "
                f"not {tuple(shape)}"
            )
        return torch.Size((*shape[:-2], _lower_size(self.n)))

    def _symmetric(self, x: Tensor) -> Tensor:
        """The symmetric matrix whose lower triangle is ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Coordinates ``(..., n (n + 1) / 2)``.

        Returns
        -------
        torch.Tensor
            Matrices ``(..., n, n)``.
        """
        self.forward_shape(x.shape)
        lower = x.new_zeros(*x.shape[:-1], self.n, self.n)
        lower[..., self._rows, self._cols] = x
        return (
            lower
            + lower.transpose(-1, -2)
            - torch.diag_embed(torch.diagonal(lower, dim1=-2, dim2=-1))
        )


class SymmetricExpBijector(_SymmetricCoordinates):
    """The matrix exponential from symmetric matrices onto the SPD cone.

    $Y = \\exp(S) = U e^{\\Lambda} U^\\top$ for $S = U \\Lambda U^\\top$, with
    $S$ given by its lower triangle. By the Daleckii-Krein formula the
    differential acts on the orthonormal eigenbasis of symmetric matrices
    by the divided differences of $\\exp$, so in lower-triangle coordinates

    $$\\log |\\det J| = \\sum_i \\lambda_i + \\sum_{i<j}
    \\log \\frac{e^{\\lambda_i} - e^{\\lambda_j}}{\\lambda_i - \\lambda_j}.$$

    The inverse is the matrix logarithm.

    Parameters
    ----------
    n : int
        The matrix order.
    """

    contract = BijectorContract(
        name="SymmetricExp",
        parameters=(
            FamilyParameter(name="n", constraint="nonnegative_integer", rank=0),
        ),
        codomain="positive_definite",
        event_rank=1,
    )

    def forward(self, x: Tensor) -> Tensor:
        """``exp(S)``.

        Parameters
        ----------
        x : torch.Tensor
            Coordinates ``(..., n (n + 1) / 2)``.

        Returns
        -------
        torch.Tensor
            SPD matrices ``(..., n, n)``.
        """
        values, vectors = torch.linalg.eigh(self._symmetric(x))
        return (vectors * values.exp().unsqueeze(-2)) @ vectors.transpose(-1, -2)

    def inverse(self, y: Tensor) -> Tensor:
        """The lower triangle of ``log(Y)``.

        Parameters
        ----------
        y : torch.Tensor
            SPD matrices ``(..., n, n)``.

        Returns
        -------
        torch.Tensor
            Coordinates ``(..., n (n + 1) / 2)``.
        """
        self.inverse_shape(y.shape)
        values, vectors = torch.linalg.eigh(y)
        logged = (vectors * values.log().unsqueeze(-2)) @ vectors.transpose(-1, -2)
        return logged[..., self._rows, self._cols]

    def forward_log_det_jacobian(self, x: Tensor) -> Tensor:
        """Eigenvalues plus log divided differences of ``exp``.

        Parameters
        ----------
        x : torch.Tensor
            Coordinates ``(..., n (n + 1) / 2)``.

        Returns
        -------
        torch.Tensor
            Log Jacobians of shape ``x.shape[:-1]``.
        """
        values = torch.linalg.eigvalsh(self._symmetric(x))
        upper, lower = torch.triu_indices(self.n, self.n, 1)
        high = torch.maximum(values[..., upper], values[..., lower])
        gap = (values[..., upper] - values[..., lower]).abs()
        # log((e^a - e^b) / (a - b)) = a + log(-expm1(-h) / h) for h = a - b >= 0.
        small = gap < 1e-6
        safe = torch.where(small, torch.ones_like(gap), gap)
        ratio = torch.where(small, 1.0 - 0.5 * gap, -torch.expm1(-safe) / safe)
        return values.sum(-1) + (high + ratio.log()).sum(-1)

    def inverse_log_det_jacobian(self, y: Tensor) -> Tensor:
        """Minus the forward factor at the matrix logarithm.

        Parameters
        ----------
        y : torch.Tensor
            SPD matrices ``(..., n, n)``.

        Returns
        -------
        torch.Tensor
            Log Jacobians of shape ``y.shape[:-2]``.
        """
        return -self.forward_log_det_jacobian(self.inverse(y))


class CholeskyBijector(_SymmetricCoordinates):
    """Lower-triangle coordinates to ``L L^T`` with ``L``'s diagonal exponentiated.

    The bijector form of
    [`PositiveDefiniteTransform`][quivers.continuous._matrix.PositiveDefiniteTransform],
    the map an SPD latent is sampled through.

    Parameters
    ----------
    n : int
        The matrix order.
    """

    contract = BijectorContract(
        name="CholeskyProduct",
        parameters=(
            FamilyParameter(name="n", constraint="nonnegative_integer", rank=0),
        ),
        codomain="positive_definite",
        event_rank=1,
    )

    def __init__(self, n: int) -> None:
        super().__init__(n)
        self._transform = PositiveDefiniteTransform(self.n)

    def forward(self, x: Tensor) -> Tensor:
        """``L L^T``.

        Parameters
        ----------
        x : torch.Tensor
            Coordinates ``(..., n (n + 1) / 2)``.

        Returns
        -------
        torch.Tensor
            SPD matrices ``(..., n, n)``.
        """
        self.forward_shape(x.shape)
        return cast(Tensor, self._transform(x))

    def inverse(self, y: Tensor) -> Tensor:
        """The coordinates of the Cholesky factor.

        Parameters
        ----------
        y : torch.Tensor
            SPD matrices ``(..., n, n)``.

        Returns
        -------
        torch.Tensor
            Coordinates ``(..., n (n + 1) / 2)``.
        """
        self.inverse_shape(y.shape)
        return cast(Tensor, self._transform.inv(y))

    def forward_log_det_jacobian(self, x: Tensor) -> Tensor:
        """``n log 2 + sum_i (n - i + 2) x_ii``.

        Parameters
        ----------
        x : torch.Tensor
            Coordinates ``(..., n (n + 1) / 2)``.

        Returns
        -------
        torch.Tensor
            Log Jacobians of shape ``x.shape[:-1]``.
        """
        return self._transform.log_abs_det_jacobian(x, x)

    def inverse_log_det_jacobian(self, y: Tensor) -> Tensor:
        """Minus the forward factor at the matrix's coordinates.

        Parameters
        ----------
        y : torch.Tensor
            SPD matrices ``(..., n, n)``.

        Returns
        -------
        torch.Tensor
            Log Jacobians of shape ``y.shape[:-2]``.
        """
        return -self.forward_log_det_jacobian(self.inverse(y))


class BijectorTransform(Transform):
    """A [`Bijector`][quivers.continuous.bijectors.Bijector] as a Torch transform.

    Inference samples a constrained latent in unconstrained coordinates
    through ``biject_to(support)``; this adapter lets a manifold bijector
    serve there. Its domain is real vectors and its codomain the given
    support.

    Parameters
    ----------
    bijector : Bijector
        A bijector from real vectors (``jacobian_event_dim = 1``).
    codomain : Constraint
        The support the bijector maps onto.
    cache_size : int
        The size of the transform's cache, as `Transform` takes it.

    Raises
    ------
    ValueError
        If the bijector does not act on vector events.
    """

    domain = constraints.independent(constraints.real, 1)
    bijective = True

    def __init__(
        self, bijector: Bijector, codomain: constraints.Constraint, cache_size: int = 0
    ) -> None:
        if bijector.jacobian_event_dim != 1:
            raise ValueError(
                "a transform from real vectors needs a vector-event bijector"
            )
        super().__init__(cache_size=cache_size)
        self.bijector = bijector
        self.codomain = codomain

    def __eq__(self, other: object) -> bool:
        """Equal adapters wrap the same bijector onto the same support.

        Parameters
        ----------
        other : object
            The other transform.

        Returns
        -------
        bool
            Whether bijector and codomain are the same.
        """
        return (
            isinstance(other, BijectorTransform)
            and other.bijector is self.bijector
            and other.codomain == self.codomain
        )

    def __hash__(self) -> int:
        """A hash agreeing with equality.

        Returns
        -------
        int
            The hash of the bijector's identity and the codomain.
        """
        return hash((BijectorTransform, id(self.bijector), self.codomain))

    def _call(self, x: Tensor) -> Tensor:
        """The bijector's forward map.

        Parameters
        ----------
        x : torch.Tensor
            Coordinates.

        Returns
        -------
        torch.Tensor
            Points of the support.
        """
        return self.bijector.forward(x)

    def _inverse(self, y: Tensor) -> Tensor:
        """The bijector's inverse map.

        Parameters
        ----------
        y : torch.Tensor
            Points of the support.

        Returns
        -------
        torch.Tensor
            Coordinates.
        """
        return self.bijector.inverse(y)

    def log_abs_det_jacobian(self, x: Tensor, y: Tensor) -> Tensor:
        """The bijector's forward volume factor.

        Parameters
        ----------
        x : torch.Tensor
            Coordinates.
        y : torch.Tensor
            Their image, which the factor does not need.

        Returns
        -------
        torch.Tensor
            Log volume factors of shape ``x.shape[:-1]``.
        """
        del y
        return self.bijector.forward_log_det_jacobian(x)

    def forward_shape(self, shape: torch.Size) -> torch.Size:
        """The bijector's forward shape.

        Parameters
        ----------
        shape : torch.Size
            Coordinate shape.

        Returns
        -------
        torch.Size
            Support shape.
        """
        return self.bijector.forward_shape(shape)

    def inverse_shape(self, shape: torch.Size) -> torch.Size:
        """The bijector's inverse shape.

        Parameters
        ----------
        shape : torch.Size
            Support shape.

        Returns
        -------
        torch.Size
            Coordinate shape.
        """
        return self.bijector.inverse_shape(shape)


@biject_to.register(Stiefel)
def _biject_stiefel(support: Stiefel) -> Transform:
    """Cayley coordinates for a Stiefel or rotation latent.

    Parameters
    ----------
    support : Stiefel
        The frame constraint.

    Returns
    -------
    Transform
        The Cayley map onto the support.
    """
    return BijectorTransform(CayleyBijector(support.n, support.k), support)


@transform_to.register(Stiefel)
def _transform_stiefel(support: Stiefel) -> Transform:
    """The same Cayley coordinates for optimization.

    Parameters
    ----------
    support : Stiefel
        The frame constraint.

    Returns
    -------
    Transform
        The Cayley map onto the support.
    """
    return _biject_stiefel(support)


class StiefelUniform(Distribution):
    """The uniform (Haar) law on ``V(n, k)``, or on ``SO(n)`` for a rotation.

    The density is ``-log vol`` in the Hausdorff measure of the module's
    convention; draws are sign-corrected QR frames of Gaussian matrices,
    with the first column's sign flipped where needed to land in ``SO(n)``.

    Parameters
    ----------
    n : int
        Ambient rows.
    k : int or None
        Frame columns; ``None`` for ``n``.
    rotation : bool
        The rotation group ``SO(n)`` rather than ``O(n)`` (needs ``k = n``).
    dtype : torch.dtype
        The dtype of draws and densities.
    validate_args : bool or None
        Check values against the support in ``log_prob``.

    Raises
    ------
    ValueError
        If the sizes are invalid.
    """

    has_rsample = False

    def __init__(
        self,
        n: int,
        k: int | None = None,
        *,
        rotation: bool = False,
        dtype: torch.dtype = torch.float64,
        validate_args: bool | None = None,
    ) -> None:
        self._support = Stiefel(n, k, rotation=rotation)
        self.n, self.k = self._support.n, self._support.k
        self.dtype = dtype
        volume = stiefel_log_volume(self.n, self.k)
        self._log_density = -(volume - math.log(2.0) if rotation else volume)
        super().__init__(
            torch.Size(), torch.Size((self.n, self.k)), validate_args=validate_args
        )

    @property
    def arg_constraints(self) -> dict[str, constraints.Constraint]:
        """No tensor parameters.

        Returns
        -------
        dict[str, Constraint]
            Empty.
        """
        return {}

    @property
    def support(self) -> constraints.Constraint:
        """The frame constraint.

        Returns
        -------
        Constraint
            ``Stiefel(n, k)`` or ``Rotation(n)``.
        """
        return self._support

    def log_prob(self, value: Tensor) -> Tensor:
        """The constant log density.

        Parameters
        ----------
        value : torch.Tensor
            Frames ``(..., n, k)``.

        Returns
        -------
        torch.Tensor
            ``-log vol`` of shape ``value.shape[:-2]``.
        """
        if self._validate_args:
            self._validate_sample(value)
        return value.new_full(value.shape[:-2], self._log_density)

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        """Haar draws by sign-corrected QR.

        Parameters
        ----------
        sample_shape : torch.Size
            Leading sample axes.

        Returns
        -------
        torch.Tensor
            Frames of shape ``(*sample_shape, n, k)``.
        """
        with torch.no_grad():
            gaussian = torch.randn(*sample_shape, self.n, self.k, dtype=self.dtype)
            frames = stiefel_projection(gaussian)
            if self._support.rotation:
                sign = torch.sign(torch.linalg.det(frames))
                frames = torch.cat(
                    [frames[..., :1] * sign[..., None, None], frames[..., 1:]], dim=-1
                )
            return frames


StiefelConstraint = Stiefel
"""A constraint for orthonormal frames."""
