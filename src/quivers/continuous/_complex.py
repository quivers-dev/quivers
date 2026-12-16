"""Distribution families on complex vectors and Hermitian matrices.

`ComplexNormal` is the normal law on ``C^n``: with a covariance
``Gamma = E[(z - mu)(z - mu)^H]`` only it is the circularly symmetric law,
and with a pseudo-covariance ``C = E[(z - mu)(z - mu)^T]`` as well it is
the general (improper) complex normal. `ComplexWishart` is the law of
``sum_k z_k z_k^H`` for independent circular draws, extended to real
degrees of freedom above ``p - 1``.

Densities are with respect to Lebesgue measure on the real coordinates:
``(Re z, Im z)`` for a vector, and the diagonal entries with the real and
imaginary parts of the strict lower triangle for a Hermitian matrix. A
complex normal is thus exactly the real normal of its embedding
``(Re z, Im z)`` in ``R^{2n}`` with covariance

.. math::

    \\Sigma = \\frac{1}{2}
    \\begin{pmatrix}
        \\operatorname{Re}(\\Gamma + C) & \\operatorname{Im}(C - \\Gamma) \\\\
        \\operatorname{Im}(\\Gamma + C) & \\operatorname{Re}(\\Gamma - C)
    \\end{pmatrix},

and its circular density reduces to

.. math::

    \\log p(z) = -n \\log \\pi - \\log\\det\\Gamma
        - (z - \\mu)^{\\mathsf H} \\Gamma^{-1} (z - \\mu).

The complex Wishart density (Goodman's) is

.. math::

    \\log p(W) = (\\nu - p) \\log\\det W - \\operatorname{tr}(\\Sigma^{-1} W)
        - \\nu \\log\\det\\Sigma - \\log\\tilde\\Gamma_p(\\nu),
    \\qquad
    \\log\\tilde\\Gamma_p(\\nu) = \\tfrac{p(p-1)}{2}\\log\\pi
        + \\sum_{k=1}^{p} \\log\\Gamma(\\nu - k + 1).

Both families sample by reparameterization: the complex normal as
``mu + L eps`` (circular) or through its real embedding, the complex
Wishart by the complex Bartlett decomposition ``W = L A A^H L^H``.
"""

from __future__ import annotations

import math

from collections.abc import Callable
from typing import cast

import torch
import torch.distributions as D
from torch import Tensor
from torch.distributions import constraints
from torch.distributions.constraint_registry import biject_to
from torch.distributions.transforms import Transform
from torch.distributions.utils import lazy_property


def _tensor_lazy_property[Owner](getter: Callable[[Owner], Tensor]) -> Tensor:
    """Expose a Torch lazy Tensor property with its instance-facing type.

    Parameters
    ----------
    getter : Callable
        Computation cached by Torch's lazy descriptor.

    Returns
    -------
    torch.Tensor
        Descriptor whose instance access returns the computed Tensor.
    """
    return cast(Tensor, lazy_property(getter))


class ComplexConstraint(constraints.Constraint):
    """A constraint on complex values, named in the registry's vocabulary.

    Attributes
    ----------
    symbol : str
        The symbolic constraint the family registry writes for it.
    """

    symbol: str = ""
    is_discrete = False


class _ComplexNumber(ComplexConstraint):
    """Finite complex numbers, one at a time."""

    symbol = "complex_number"
    event_dim = 0

    def check(self, value: Tensor) -> Tensor:
        """Whether each entry is a finite complex number.

        Parameters
        ----------
        value : torch.Tensor
            The numbers.

        Returns
        -------
        torch.Tensor
            One truth value per entry.
        """
        return torch.isfinite(value) & value.is_complex()


class _ComplexVector(ComplexConstraint):
    """Complex vectors with finite entries."""

    symbol = "complex"
    event_dim = 1

    def check(self, value: Tensor) -> Tensor:
        """Whether every entry is a finite complex number.

        Parameters
        ----------
        value : torch.Tensor
            The vectors.

        Returns
        -------
        torch.Tensor
            One truth value per vector.
        """
        return value.is_complex() & torch.isfinite(value).all(-1)

    def unconstrained_dim(self, constrained_dim: int) -> int:
        """Count the real coordinates of a complex vector.

        Parameters
        ----------
        constrained_dim : int
            The vector's length.

        Returns
        -------
        int
            Twice the length: the real parts, then the imaginary parts.
        """
        return 2 * constrained_dim


class _ComplexSymmetric(ComplexConstraint):
    """Finite complex symmetric matrices, ``M = M^T``."""

    symbol = "complex_symmetric"
    event_dim = 2

    def check(self, value: Tensor) -> Tensor:
        """Whether every matrix is finite and equals its transpose.

        Parameters
        ----------
        value : torch.Tensor
            The matrices.

        Returns
        -------
        torch.Tensor
            One truth value per matrix.
        """
        finite = torch.isfinite(value).all(-1).all(-1)
        symmetric = torch.isclose(value, value.mT, rtol=1e-6, atol=1e-8).all(-1).all(-1)
        return value.is_complex() & finite & symmetric


class _HermitianPositiveDefinite(ComplexConstraint):
    """Hermitian positive-definite complex matrices."""

    symbol = "hermitian_positive_definite"
    event_dim = 2

    def check(self, value: Tensor) -> Tensor:
        """Whether each matrix equals its adjoint and has a Cholesky factor.

        Parameters
        ----------
        value : torch.Tensor
            The matrices.

        Returns
        -------
        torch.Tensor
            One truth value per matrix.
        """
        hermitian = torch.isclose(value, value.mH, rtol=1e-6, atol=1e-8).all(-1).all(-1)
        _, info = torch.linalg.cholesky_ex(value)
        return hermitian & (info == 0)

    def unconstrained_dim(self, constrained_dim: int) -> int:
        """Count the real coordinates of a Hermitian positive-definite matrix.

        Parameters
        ----------
        constrained_dim : int
            The matrix size ``p``.

        Returns
        -------
        int
            ``p * p``: the ``p`` log diagonal entries of its Cholesky
            factor and the real and imaginary parts of the ``p (p - 1) / 2``
            entries below the diagonal.
        """
        return constrained_dim * constrained_dim


class _ComplexLowerCholesky(ComplexConstraint):
    """Complex lower-triangular matrices with a positive real diagonal."""

    symbol = "complex_lower_cholesky"
    event_dim = 2

    def check(self, value: Tensor) -> Tensor:
        """Whether each matrix is lower triangular with positive real diagonal.

        Parameters
        ----------
        value : torch.Tensor
            The matrices.

        Returns
        -------
        torch.Tensor
            One truth value per matrix.
        """
        lower = (value.triu(1) == 0).all(-1).all(-1)
        diagonal = value.diagonal(dim1=-2, dim2=-1)
        positive = ((diagonal.real > 0) & (diagonal.imag == 0)).all(-1)
        return lower & positive


#: Finite complex numbers.
complex_number = _ComplexNumber()
#: Finite complex vectors.
complex_vector = _ComplexVector()
#: Finite complex symmetric matrices, such as a pseudo-covariance.
complex_symmetric = _ComplexSymmetric()
#: Hermitian positive-definite matrices.
hermitian_positive_definite = _HermitianPositiveDefinite()
#: Lower-triangular complex matrices with a positive real diagonal.
complex_lower_cholesky = _ComplexLowerCholesky()


def _complex_dtype(*values: Tensor | None) -> torch.dtype:
    """The complex dtype of the given operands' precision.

    Parameters
    ----------
    *values : torch.Tensor or None
        The operands.

    Returns
    -------
    torch.dtype
        ``complex128`` when any operand is double precision, else
        ``complex64``.
    """
    double = any(
        value is not None and value.dtype in (torch.float64, torch.complex128)
        for value in values
    )
    return torch.complex128 if double else torch.complex64


def _standard_complex(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> Tensor:
    """Standard circular complex normal draws, ``E|e|^2 = 1``.

    Parameters
    ----------
    shape : tuple[int, ...]
        The shape.
    dtype : torch.dtype
        A complex dtype.
    device : torch.device
        The device.

    Returns
    -------
    torch.Tensor
        ``(a + i b) / sqrt(2)`` with ``a, b`` standard normal.
    """
    real = dtype.to_real()
    parts = torch.randn((*shape, 2), dtype=real, device=device) / math.sqrt(2.0)
    return torch.complex(parts[..., 0], parts[..., 1])


def _embedding(covariance: Tensor, pseudo: Tensor) -> Tensor:
    """The real ``2n x 2n`` covariance of ``(Re z, Im z)``.

    Parameters
    ----------
    covariance : torch.Tensor
        ``Gamma``, ``(..., n, n)``.
    pseudo : torch.Tensor
        ``C``, ``(..., n, n)``.

    Returns
    -------
    torch.Tensor
        The embedded covariance.
    """
    top = torch.cat(((covariance + pseudo).real, (pseudo - covariance).imag), -1)
    bottom = torch.cat(((covariance + pseudo).imag, (covariance - pseudo).real), -1)
    return 0.5 * torch.cat((top, bottom), -2)


class ComplexNormal(D.Distribution):
    """The complex normal law on ``C^n``.

    Parameters
    ----------
    loc : torch.Tensor
        The mean, ``(..., n)``.
    covariance_matrix : torch.Tensor or None
        ``Gamma``, Hermitian positive definite, ``(..., n, n)``.
    scale_tril : torch.Tensor or None
        A lower factor ``L`` with ``Gamma = L L^H`` (exactly one of the two
        is given).
    pseudo_covariance : torch.Tensor or None
        ``C``, complex symmetric, with ``[[Gamma, C], [conj(C), conj(Gamma)]]``
        positive definite; ``None`` for the circular law.
    validate_args : bool | None
        Whether to validate the arguments and values.

    Raises
    ------
    ValueError
        If not exactly one of ``covariance_matrix`` and ``scale_tril`` is
        given, or the pseudo-covariance makes the embedded covariance
        singular.
    """

    # torch declares these as properties and documents class attributes
    # as the way a distribution overrides them.
    arg_constraints: dict[str, constraints.Constraint] = {  # pyright: ignore[reportIncompatibleMethodOverride]
        "loc": complex_vector,
        "covariance_matrix": hermitian_positive_definite,
        "scale_tril": complex_lower_cholesky,
        "pseudo_covariance": complex_symmetric,
    }
    support: constraints.Constraint = complex_vector  # pyright: ignore[reportIncompatibleMethodOverride]
    has_rsample = True

    def __init__(
        self,
        loc: Tensor,
        covariance_matrix: Tensor | None = None,
        scale_tril: Tensor | None = None,
        pseudo_covariance: Tensor | None = None,
        validate_args: bool | None = None,
    ) -> None:
        if (covariance_matrix is None) == (scale_tril is None):
            raise ValueError(
                "ComplexNormal takes exactly one of covariance_matrix and scale_tril"
            )
        dtype = _complex_dtype(loc, covariance_matrix, scale_tril, pseudo_covariance)
        self.loc = loc.to(dtype)
        if scale_tril is not None:
            self.scale_tril = scale_tril.to(dtype)
            self.covariance_matrix = self.scale_tril @ self.scale_tril.mH
        else:
            assert covariance_matrix is not None
            self.covariance_matrix = covariance_matrix.to(dtype)
            factor, info = torch.linalg.cholesky_ex(self.covariance_matrix)
            if bool((info != 0).any()):
                raise ValueError(
                    "ComplexNormal covariance_matrix is not Hermitian positive definite"
                )
            self.scale_tril = factor
        self._embedded: Tensor | None = None
        if pseudo_covariance is not None:
            self.pseudo_covariance = pseudo_covariance.to(dtype)
            embedded = _embedding(self.covariance_matrix, self.pseudo_covariance)
            factor, info = torch.linalg.cholesky_ex(embedded)
            if bool((info != 0).any()):
                raise ValueError(
                    "ComplexNormal pseudo_covariance makes the real covariance "
                    "of (Re z, Im z) singular or indefinite"
                )
            self._embedded = factor
        size = self.loc.shape[-1]
        batch = torch.broadcast_shapes(
            self.loc.shape[:-1], self.covariance_matrix.shape[:-2]
        )
        super().__init__(
            batch_shape=batch,
            event_shape=torch.Size((size,)),
            validate_args=validate_args,
        )

    @_tensor_lazy_property
    def pseudo_covariance(self) -> Tensor:
        """The pseudo-covariance, zero for the circular law.

        Returns
        -------
        torch.Tensor
            ``E[(z - mu)(z - mu)^T]``, ``(..., n, n)``.
        """
        return torch.zeros_like(self.covariance_matrix)

    @property
    def mean(self) -> Tensor:
        """The mean.

        Returns
        -------
        torch.Tensor
            ``mu`` broadcast to the batch.
        """
        return self.loc.expand(*self.batch_shape, *self.event_shape)

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        """Draw by reparameterization.

        Parameters
        ----------
        sample_shape : torch.Size
            Leading sample axes.

        Returns
        -------
        torch.Tensor
            The draws, ``(*sample_shape, *batch_shape, n)``.
        """
        shape = self._extended_shape(torch.Size(sample_shape))
        size = self.event_shape[0]
        if self._embedded is None:
            noise = _standard_complex(shape, self.loc.dtype, self.loc.device)
            return self.loc + (self.scale_tril @ noise.unsqueeze(-1)).squeeze(-1)
        real = self.loc.dtype.to_real()
        noise = torch.randn((*shape[:-1], 2 * size), dtype=real, device=self.loc.device)
        draw = (self._embedded @ noise.unsqueeze(-1)).squeeze(-1)
        return self.loc + torch.complex(draw[..., :size], draw[..., size:])

    def log_prob(self, value: Tensor) -> Tensor:
        """The log density at complex vectors.

        Parameters
        ----------
        value : torch.Tensor
            The points, ``(..., n)``.

        Returns
        -------
        torch.Tensor
            The log densities with respect to Lebesgue measure on
            ``(Re z, Im z)``.
        """
        if self._validate_args:
            self._validate_sample(value)
        residual = value.to(self.loc.dtype) - self.loc
        size = self.event_shape[0]
        if self._embedded is None:
            whitened = torch.linalg.solve_triangular(
                self.scale_tril, residual.unsqueeze(-1), upper=False
            ).squeeze(-1)
            log_det = 2.0 * self.scale_tril.diagonal(dim1=-2, dim2=-1).real.log().sum(
                -1
            )
            return -size * math.log(math.pi) - log_det - (whitened.abs() ** 2).sum(-1)
        stacked = torch.cat((residual.real, residual.imag), -1)
        whitened = torch.linalg.solve_triangular(
            self._embedded, stacked.unsqueeze(-1), upper=False
        ).squeeze(-1)
        log_det = 2.0 * self._embedded.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        return (
            -size * math.log(2 * math.pi) - 0.5 * log_det - 0.5 * (whitened**2).sum(-1)
        )


def log_complex_multivariate_gamma(value: Tensor, size: int) -> Tensor:
    """The log of the complex multivariate gamma function.

    Parameters
    ----------
    value : torch.Tensor
        The argument, greater than ``size - 1``.
    size : int
        The dimension ``p``.

    Returns
    -------
    torch.Tensor
        ``p (p - 1) / 2 log(pi) + sum_{k=1}^{p} lgamma(value - k + 1)``.
    """
    offsets = torch.arange(size, dtype=value.dtype, device=value.device)
    return size * (size - 1) / 2 * math.log(math.pi) + torch.lgamma(
        value.unsqueeze(-1) - offsets
    ).sum(-1)


class ComplexWishart(D.Distribution):
    """The complex Wishart law on ``p x p`` Hermitian positive-definite matrices.

    Parameters
    ----------
    df : torch.Tensor
        Degrees of freedom ``nu > p - 1``.
    covariance_matrix : torch.Tensor or None
        The scale ``Sigma``, Hermitian positive definite, ``(..., p, p)``.
    scale_tril : torch.Tensor or None
        A lower factor ``L`` with ``Sigma = L L^H`` (exactly one of the two
        is given).
    validate_args : bool | None
        Whether to validate the arguments and values.

    Raises
    ------
    ValueError
        If not exactly one scale is given, the scale is not positive
        definite, or ``df`` is not above ``p - 1``.
    """

    arg_constraints: dict[str, constraints.Constraint] = {  # pyright: ignore[reportIncompatibleMethodOverride]
        "df": constraints.positive,
        "covariance_matrix": hermitian_positive_definite,
        "scale_tril": complex_lower_cholesky,
    }
    support: constraints.Constraint = hermitian_positive_definite  # pyright: ignore[reportIncompatibleMethodOverride]
    has_rsample = True

    def __init__(
        self,
        df: Tensor,
        covariance_matrix: Tensor | None = None,
        scale_tril: Tensor | None = None,
        validate_args: bool | None = None,
    ) -> None:
        if (covariance_matrix is None) == (scale_tril is None):
            raise ValueError(
                "ComplexWishart takes exactly one of covariance_matrix and scale_tril"
            )
        dtype = _complex_dtype(df, covariance_matrix, scale_tril)
        if scale_tril is not None:
            self.scale_tril = scale_tril.to(dtype)
            self.covariance_matrix = self.scale_tril @ self.scale_tril.mH
        else:
            assert covariance_matrix is not None
            self.covariance_matrix = covariance_matrix.to(dtype)
            factor, info = torch.linalg.cholesky_ex(self.covariance_matrix)
            if bool((info != 0).any()):
                raise ValueError(
                    "ComplexWishart covariance_matrix is not Hermitian positive definite"
                )
            self.scale_tril = factor
        size = self.covariance_matrix.shape[-1]
        degrees = torch.as_tensor(df, device=self.covariance_matrix.device)
        if degrees.is_complex():
            # Parameters packed beside complex ones arrive complex; the
            # degrees of freedom are real, so a nonzero imaginary part is
            # refused rather than discarded.
            if bool((degrees.imag != 0).any()):
                raise ValueError("ComplexWishart df must be real")
            degrees = degrees.real
        self.df = degrees.to(dtype.to_real())
        if bool((self.df <= size - 1).any()):
            raise ValueError(f"ComplexWishart df must exceed p - 1 = {size - 1}")
        batch = torch.broadcast_shapes(self.df.shape, self.covariance_matrix.shape[:-2])
        super().__init__(
            batch_shape=batch,
            event_shape=torch.Size((size, size)),
            validate_args=validate_args,
        )

    @property
    def mean(self) -> Tensor:
        """The mean ``nu Sigma``.

        Returns
        -------
        torch.Tensor
            The mean, broadcast to the batch.
        """
        return (self.df[..., None, None] * self.covariance_matrix).expand(
            *self.batch_shape, *self.event_shape
        )

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        """Draw by the complex Bartlett decomposition.

        Parameters
        ----------
        sample_shape : torch.Size
            Leading sample axes.

        Returns
        -------
        torch.Tensor
            The draws, ``(*sample_shape, *batch_shape, p, p)``.
        """
        shape = self._extended_shape(torch.Size(sample_shape))
        size = self.event_shape[0]
        device = self.covariance_matrix.device
        dtype = self.covariance_matrix.dtype
        offsets = torch.arange(size, dtype=self.df.dtype, device=device)
        shapes = (self.df.expand(shape[:-2]).unsqueeze(-1) - offsets).expand(
            *shape[:-2], size
        )
        diagonal = D.Gamma(shapes, torch.ones_like(shapes)).rsample().sqrt()
        lower = _standard_complex(shape, dtype, device).tril(-1)
        bartlett = lower + torch.diag_embed(diagonal.to(dtype))
        factor = self.scale_tril @ bartlett
        draw = factor @ factor.mH
        return 0.5 * (draw + draw.mH)

    def log_prob(self, value: Tensor) -> Tensor:
        """The log density at Hermitian positive-definite matrices.

        Parameters
        ----------
        value : torch.Tensor
            The matrices, ``(..., p, p)``.

        Returns
        -------
        torch.Tensor
            The log densities with respect to Lebesgue measure on the
            diagonal and the real and imaginary parts of the strict lower
            triangle.
        """
        if self._validate_args:
            self._validate_sample(value)
        value = value.to(self.covariance_matrix.dtype)
        size = self.event_shape[0]
        point = torch.linalg.cholesky(value)
        log_det_value = 2.0 * point.diagonal(dim1=-2, dim2=-1).real.log().sum(-1)
        log_det_scale = 2.0 * self.scale_tril.diagonal(dim1=-2, dim2=-1).real.log().sum(
            -1
        )
        solved = torch.cholesky_solve(value, self.scale_tril)
        trace = solved.diagonal(dim1=-2, dim2=-1).sum(-1).real
        return (
            (self.df - size) * log_det_value
            - trace
            - self.df * log_det_scale
            - log_complex_multivariate_gamma(self.df, size)
        )


class ComplexVectorTransform(Transform):
    """Real coordinates onto complex vectors: ``(x, y) -> x + i y``.

    The last axis of a coordinate holds the ``n`` real parts and then the
    ``n`` imaginary parts of a complex ``n``-vector. Lebesgue measure on the
    coordinates is Lebesgue measure on the complex vector's real and
    imaginary parts, the measure the complex families' densities are
    stated against, so the volume factor is one.
    """

    domain = constraints.independent(constraints.real, 1)
    codomain = complex_vector
    bijective = True

    def __eq__(self, other: object) -> bool:
        """Every instance is the same map.

        Parameters
        ----------
        other : object
            The other transform.

        Returns
        -------
        bool
            Whether it is a `ComplexVectorTransform`.
        """
        return isinstance(other, ComplexVectorTransform)

    def __hash__(self) -> int:
        """A hash agreeing with equality.

        Returns
        -------
        int
            The hash of the class.
        """
        return hash(ComplexVectorTransform)

    def _call(self, x: Tensor) -> Tensor:
        """The complex vectors of the coordinates.

        Parameters
        ----------
        x : torch.Tensor
            Coordinates ``(..., 2 n)``.

        Returns
        -------
        torch.Tensor
            Complex vectors ``(..., n)``.
        """
        real, imaginary = x.chunk(2, dim=-1)
        return torch.complex(real, imaginary)

    def _inverse(self, y: Tensor) -> Tensor:
        """The coordinates of complex vectors.

        Parameters
        ----------
        y : torch.Tensor
            Complex vectors ``(..., n)``.

        Returns
        -------
        torch.Tensor
            Coordinates ``(..., 2 n)``.
        """
        return torch.cat((y.real, y.imag), dim=-1)

    def log_abs_det_jacobian(self, x: Tensor, y: Tensor) -> Tensor:
        """Zero: the map only relabels coordinates.

        Parameters
        ----------
        x : torch.Tensor
            Coordinates.
        y : torch.Tensor
            Their image.

        Returns
        -------
        torch.Tensor
            Zeros of shape ``x.shape[:-1]``.
        """
        del y
        return x.new_zeros(x.shape[:-1])

    def forward_shape(self, shape: torch.Size) -> torch.Size:
        """The shape of the complex vectors.

        Parameters
        ----------
        shape : torch.Size
            Coordinate shape ``(..., 2 n)``.

        Returns
        -------
        torch.Size
            ``(..., n)``.

        Raises
        ------
        ValueError
            If the last axis has odd length.
        """
        if shape[-1] % 2:
            raise ValueError(f"complex coordinates come in pairs, not {shape[-1]}")
        return torch.Size((*shape[:-1], shape[-1] // 2))

    def inverse_shape(self, shape: torch.Size) -> torch.Size:
        """The shape of the coordinates.

        Parameters
        ----------
        shape : torch.Size
            Complex vector shape ``(..., n)``.

        Returns
        -------
        torch.Size
            ``(..., 2 n)``.
        """
        return torch.Size((*shape[:-1], 2 * shape[-1]))


def _matrix_size(coordinates: int) -> int:
    """The size ``p`` of a Hermitian matrix with ``p * p`` coordinates.

    Parameters
    ----------
    coordinates : int
        The number of real coordinates.

    Returns
    -------
    int
        ``p``.

    Raises
    ------
    ValueError
        If ``coordinates`` is not a square.
    """
    size = math.isqrt(coordinates)
    if size * size != coordinates:
        raise ValueError(
            f"a Hermitian matrix has a square number of coordinates, not {coordinates}"
        )
    return size


class HermitianCholeskyTransform(Transform):
    r"""Real coordinates onto Hermitian positive-definite matrices.

    A coordinate vector of length ``p * p`` holds the ``p`` logarithms of
    the diagonal of a lower-triangular factor ``L`` and then the real and
    imaginary parts of its ``p (p - 1) / 2`` entries below the diagonal,
    row by row; its image is ``W = L L^*``. The volume factor against the
    real coordinates of ``W`` (its diagonal and the real and imaginary parts
    below it) is

    $$
    \log \lvert J \rvert = p \log 2 + \sum_{k=1}^{p} (2 (p - k) + 2)
    \log L_{kk},
    $$

    the complex Cholesky factor's $2^p \prod_k L_{kk}^{2 (p - k) + 1}$
    times the $L_{kk}$ of the exponential on the diagonal.
    """

    domain = constraints.independent(constraints.real, 1)
    codomain = hermitian_positive_definite
    bijective = True

    def __eq__(self, other: object) -> bool:
        """Every instance is the same map.

        Parameters
        ----------
        other : object
            The other transform.

        Returns
        -------
        bool
            Whether it is a `HermitianCholeskyTransform`.
        """
        return isinstance(other, HermitianCholeskyTransform)

    def __hash__(self) -> int:
        """A hash agreeing with equality.

        Returns
        -------
        int
            The hash of the class.
        """
        return hash(HermitianCholeskyTransform)

    @staticmethod
    def _factor(x: Tensor) -> Tensor:
        """The lower-triangular factor the coordinates spell.

        Parameters
        ----------
        x : torch.Tensor
            Coordinates ``(..., p * p)``.

        Returns
        -------
        torch.Tensor
            Complex lower-triangular factors ``(..., p, p)`` with a positive
            real diagonal.
        """
        size = _matrix_size(x.shape[-1])
        rows, columns = torch.tril_indices(size, size, offset=-1, device=x.device)
        below = rows.numel()
        dtype = _complex_dtype(x)
        entries = torch.cat(
            (
                x[..., :size].exp().to(dtype),
                torch.complex(x[..., size : size + below], x[..., size + below :]),
            ),
            dim=-1,
        )
        diagonal = torch.arange(size, device=x.device) * (size + 1)
        positions = torch.cat((diagonal, rows * size + columns)).expand(entries.shape)
        flat = entries.new_zeros(*x.shape[:-1], size * size)
        return flat.scatter(-1, positions, entries).reshape(*x.shape[:-1], size, size)

    def _call(self, x: Tensor) -> Tensor:
        """The Hermitian matrices of the coordinates.

        Parameters
        ----------
        x : torch.Tensor
            Coordinates ``(..., p * p)``.

        Returns
        -------
        torch.Tensor
            ``L L^*``, ``(..., p, p)``.
        """
        factor = self._factor(x)
        return factor @ factor.mH

    def _inverse(self, y: Tensor) -> Tensor:
        """The coordinates of Hermitian positive-definite matrices.

        Parameters
        ----------
        y : torch.Tensor
            Matrices ``(..., p, p)``.

        Returns
        -------
        torch.Tensor
            Coordinates ``(..., p * p)``.
        """
        factor = torch.linalg.cholesky(y)
        size = y.shape[-1]
        rows, columns = torch.tril_indices(size, size, offset=-1, device=y.device)
        below = factor[..., rows, columns]
        return torch.cat(
            (
                factor.diagonal(dim1=-2, dim2=-1).real.log(),
                below.real,
                below.imag,
            ),
            dim=-1,
        )

    def log_abs_det_jacobian(self, x: Tensor, y: Tensor) -> Tensor:
        """The volume factor of the map at the coordinates.

        Parameters
        ----------
        x : torch.Tensor
            Coordinates ``(..., p * p)``.
        y : torch.Tensor
            Their image, which the factor does not need.

        Returns
        -------
        torch.Tensor
            Log volume factors of shape ``x.shape[:-1]``.
        """
        del y
        size = _matrix_size(x.shape[-1])
        powers = (
            2.0 * (size - torch.arange(1, size + 1, dtype=x.dtype, device=x.device))
            + 2.0
        )
        return size * math.log(2.0) + (powers * x[..., :size]).sum(-1)

    def forward_shape(self, shape: torch.Size) -> torch.Size:
        """The shape of the matrices.

        Parameters
        ----------
        shape : torch.Size
            Coordinate shape ``(..., p * p)``.

        Returns
        -------
        torch.Size
            ``(..., p, p)``.
        """
        size = _matrix_size(shape[-1])
        return torch.Size((*shape[:-1], size, size))

    def inverse_shape(self, shape: torch.Size) -> torch.Size:
        """The shape of the coordinates.

        Parameters
        ----------
        shape : torch.Size
            Matrix shape ``(..., p, p)``.

        Returns
        -------
        torch.Size
            ``(..., p * p)``.
        """
        return torch.Size((*shape[:-2], shape[-1] * shape[-1]))


@biject_to.register(_ComplexVector)
def _biject_complex_vector(support: _ComplexVector) -> Transform:
    """Real and imaginary coordinates for a complex latent.

    Parameters
    ----------
    support : _ComplexVector
        The complex-vector constraint.

    Returns
    -------
    Transform
        `ComplexVectorTransform`.
    """
    del support
    return ComplexVectorTransform()


@biject_to.register(_HermitianPositiveDefinite)
def _biject_hermitian(support: _HermitianPositiveDefinite) -> Transform:
    """Cholesky coordinates for a Hermitian positive-definite latent.

    Parameters
    ----------
    support : _HermitianPositiveDefinite
        The constraint.

    Returns
    -------
    Transform
        `HermitianCholeskyTransform`.
    """
    del support
    return HermitianCholeskyTransform()


__all__ = [
    "ComplexNormal",
    "ComplexVectorTransform",
    "HermitianCholeskyTransform",
    "ComplexWishart",
    "complex_lower_cholesky",
    "ComplexConstraint",
    "complex_number",
    "complex_symmetric",
    "complex_vector",
    "hermitian_positive_definite",
    "log_complex_multivariate_gamma",
]
