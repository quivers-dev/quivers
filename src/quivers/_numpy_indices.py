"""Keep tensor indices wide until a NumPy operation requires np.intp."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quivers._lazy import lazy_module

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
else:
    np = lazy_module("numpy")
    npt = lazy_module("numpy.typing")


def _indices(
    values: npt.NDArray[np.int64] | npt.NDArray[np.int32],
) -> npt.NDArray[np.intp]:
    """Convert count and index vectors only at NumPy's pointer-width boundary."""
    if values.dtype == np.intp:
        return values
    if values.dtype.kind not in "iu":
        raise TypeError("indices must be integers")
    limit = np.iinfo(np.intp)
    if values.size and (values.min() < limit.min or values.max() > limit.max):
        raise OverflowError("index exceeds this platform's address range")
    return values.astype(np.intp, copy=False)
