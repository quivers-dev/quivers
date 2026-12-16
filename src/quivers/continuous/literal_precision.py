"""The working precision of a run, for the numeric literals it builds.

A numeric literal in a program is an exact double-precision number. A
run fixes a working precision, the promotion of its input's floating
dtype with those of the values given to it (see
[`literal_dtype_for`][quivers.continuous.inline.literal_dtype_for]).
A literal evaluated while the run computes a binding is built at that
precision when it meets no floating value of its own, so a computed
binding is never rounded below the density it enters.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_RUN_DTYPE: ContextVar[torch.dtype | None] = ContextVar(
    "quivers_run_literal_dtype", default=None
)


def run_literal_dtype() -> torch.dtype | None:
    """The working precision of the run under way.

    Returns
    -------
    torch.dtype or None
        The floating dtype set by the innermost
        [`literal_precision`][quivers.continuous.literal_precision.literal_precision];
        ``None`` outside a run.
    """
    return _RUN_DTYPE.get()


@contextmanager
def literal_precision(dtype: torch.dtype) -> Iterator[None]:
    """Build the literals evaluated in this block at ``dtype``.

    Parameters
    ----------
    dtype : torch.dtype
        The run's floating working precision.

    Yields
    ------
    None
        Control, with the precision set until the block exits.

    Raises
    ------
    ValueError
        If ``dtype`` is not a floating dtype.
    """
    if not dtype.is_floating_point:
        raise ValueError(f"a working precision is a floating dtype, got {dtype}")
    token = _RUN_DTYPE.set(dtype)
    try:
        yield
    finally:
        _RUN_DTYPE.reset(token)


using_literal_precision = literal_precision
"""Set the floating dtype read by literals evaluated within this context."""

__all__ = ["run_literal_dtype", "using_literal_precision"]
