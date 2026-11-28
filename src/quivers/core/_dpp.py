"""Log probabilities for finite determinantal point processes in Gram form."""

from __future__ import annotations

from itertools import product
import math

import torch

from quivers._positions import demand


_RANK_PRIME = 2**31 - 1


def _integer_rows(selected: torch.Tensor) -> list[list[int]]:
    """Clear each row's dyadic denominators without changing its exact rank."""
    rows = []
    for row in selected.detach().tolist():
        ratios = [entry.as_integer_ratio() for entry in row]
        denominator = max(bottom for _, bottom in ratios)
        rows.append([top * (denominator // bottom) for top, bottom in ratios])
    return rows


def _full_row_rank(rows: list[list[int]], modulus: int | None = None) -> bool:
    """Eliminate in a prime field, or over the rationals using integer rows."""
    if modulus is not None:
        rows = [[entry % modulus for entry in row] for row in rows]
    rank = 0
    for column in range(len(rows[0])):
        pivot = next((i for i in range(rank, len(rows)) if rows[i][column]), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        leading = rows[rank][column:]
        for i in range(rank + 1, len(rows)):
            current = rows[i][column:]
            if not current[0]:
                continue
            tail = [
                leading[0] * value - current[0] * upper
                for value, upper in zip(current, leading, strict=True)
            ]
            if modulus is not None:
                tail = [entry % modulus for entry in tail]
            elif (divisor := math.gcd(*tail)) > 1:
                tail = [entry // divisor for entry in tail]
            rows[i][column:] = tail
        rank += 1
        if rank == len(rows):
            return True
    return False


def _check_condition(singular: torch.Tensor, columns: torch.Tensor) -> None:
    """Refuse unusable positive determinants without deciding exact support."""
    limits = torch.finfo(columns.dtype)
    floor = 4 * limits.eps * max(columns.shape)
    demand(
        singular.isfinite().all()
        & (singular[-1] > limits.tiny)
        & (singular[-1] > floor * singular[0]),
        lambda: ValueError("DPP determinant is ill-conditioned in the working dtype"),
    )


def _log_gram_determinant(columns: torch.Tensor) -> torch.Tensor:
    """Use reduced QR for a certified full-column-rank matrix's log volume."""
    try:
        _, upper = torch.linalg.qr(columns, mode="reduced")
        singular = torch.linalg.svdvals(upper.detach())
    except torch.linalg.LinAlgError as error:
        raise ValueError("DPP factorization failed in the working dtype") from error
    _check_condition(singular, columns)
    return 2 * upper.diagonal().abs().log().sum()


def _log_normalizer(features: torch.Tensor) -> torch.Tensor:
    """Keep log1p accuracy and differentiate through a nonsingular QR factor."""
    n, r = features.shape
    tall = features if n >= r else features.T
    try:
        singular = torch.linalg.svdvals(tall.detach())
        augmented_singular = torch.hypot(singular, torch.ones_like(singular))
        _check_condition(augmented_singular, tall)
        primal = singular.square().log1p().sum()
        if not torch.is_grad_enabled() or not features.requires_grad:
            return primal
        identity = torch.eye(tall.shape[1], dtype=tall.dtype, device=tall.device)
        _, upper = torch.linalg.qr(torch.cat((identity, tall), dim=0), mode="reduced")
    except torch.linalg.LinAlgError as error:
        raise ValueError("DPP factorization failed in the working dtype") from error
    live = 2 * upper.diagonal().abs().log().sum()
    # Both expressions are identically log det(I + X Xᵀ). QR supplies
    # the live derivative without differentiating singular vectors at
    # ties. log1p supplies the primal, including small nonzero masses.
    return primal + (live - live.detach())


def _inventory_log_prob(
    features: torch.Tensor, membership: torch.Tensor
) -> torch.Tensor:
    """Score one inventory, preserving exactly certified support zeros."""
    n, r = features.shape
    zero = features[:0].sum()
    count = int(membership.count_nonzero())
    if count > r:
        return zero - math.inf
    numerator = zero
    if count:
        selected = features[membership]
        rows = _integer_rows(selected)
        if not _full_row_rank(rows, _RANK_PRIME) and not _full_row_rank(rows):
            return zero - math.inf
        numerator = _log_gram_determinant(selected.T)
    if min(n, r) == 0:
        return zero
    result = numerator - _log_normalizer(features)
    demand(
        result.isfinite()
        & (result <= 0)
        & ((result != 0) | ~features.detach().ne(0).any()),
        lambda: ValueError("DPP log probability is unusable in the working dtype"),
    )
    return result


def dpp_log_prob(features: torch.Tensor, membership: torch.Tensor) -> torch.Tensor:
    """Score a subset under the finite L-ensemble with kernel ``X @ X.T``.

    The log probability is the selected principal minor's log determinant
    minus ``log(det(I + X @ X.T))``. Exact rank deficiency gives negative
    infinity and a zero adjoint by convention. Positive mass uses live
    floating-point factors. The numerical condition test refuses an
    unusable positive determinant without changing its support.

    Parameters
    ----------
    features
        Finite float32 or float64 embeddings, one row per ground item and
        one column per feature. The last two axes are the event axes.
    membership
        Boolean selection with one entry per ground item on the same
        device. Leading axes broadcast against those of ``features``.

    Returns
    -------
    torch.Tensor
        One log probability per broadcast batch position, in the
        embeddings' dtype and device.

    Raises
    ------
    ValueError
        If the shape, numeric carrier, or working factorization is outside
        the admitted domain.
    """
    if features.ndim < 2 or membership.ndim < 1:
        raise ValueError("DPP needs a feature matrix and a Boolean membership vector")
    if features.dtype not in (torch.float32, torch.float64):
        raise ValueError("DPP features require float32 or float64")
    n, r = features.shape[-2:]
    if membership.dtype != torch.bool or membership.shape[-1] != n:
        raise ValueError(
            "DPP membership must be Boolean with one entry per feature row"
        )
    if features.device != membership.device:
        raise ValueError("DPP features and membership must use one device")
    limit = math.sqrt(torch.finfo(features.dtype).max) / max(1, n, r)
    demand(
        features.detach().abs() <= limit,
        lambda: ValueError("DPP features must be finite and within the working range"),
    )
    try:
        batch = torch.broadcast_shapes(features.shape[:-2], membership.shape[:-1])
    except RuntimeError as error:
        raise ValueError(
            "DPP features and membership have incompatible batch shapes"
        ) from error
    if not batch:
        return _inventory_log_prob(features, membership)
    if 0 in batch:
        return features[..., :0, :].sum((-2, -1)).expand(batch)
    features = features.expand(*batch, n, r)
    membership = membership.expand(*batch, n)
    return torch.stack(
        [
            _inventory_log_prob(features[index], membership[index])
            for index in product(*(range(size) for size in batch))
        ]
    ).reshape(batch)


__all__: list[str] = []
