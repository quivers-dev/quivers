"""The shipped semirings a kernel handler may name, by the subject of their claims.

A foreign handler's declaration and an authored relation each name their
scalar algebra by the subject of its law claims; both read the member from
this one table.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from quivers.core.algebras import (
    BOOLEAN,
    COUNTING,
    GODEL,
    LOG_PROB,
    MARKOV,
    MAX_PLUS,
    REAL,
    TROPICAL,
    Semiring,
)

KERNEL_ALGEBRAS: Mapping[str, Semiring] = MappingProxyType(
    {
        member.subject.name: member
        for member in (
            LOG_PROB,
            MAX_PLUS,
            TROPICAL,
            BOOLEAN,
            GODEL,
            COUNTING,
            REAL,
            MARKOV,
        )
    }
)
"""The shipped semirings with a scalar carrier, by the subject of their claims."""

__all__ = ["KERNEL_ALGEBRAS"]
