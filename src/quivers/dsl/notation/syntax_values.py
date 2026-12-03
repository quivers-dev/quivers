"""The values a generic walk over syntax nodes meets."""

from __future__ import annotations

import didactic.api as dx

type SyntaxValue = dx.Model | tuple[SyntaxValue, ...] | str | int | float | bool | None
"""A syntax node, a tuple of them, or a leaf of one."""

__all__ = ["SyntaxValue"]
