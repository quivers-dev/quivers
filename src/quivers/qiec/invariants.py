"""The error a term the compiler elaborated raises when it breaks an invariant.

A refusal of user source carries a published diagnostic code
(`quivers.qiec.checking.KernelError`). A core term the compiler itself
elaborated keeps invariants no source can break: every term is of a class
the kernel defines, every binder of a known kind. A term that breaks one is
a defect of the compiler, not of the source, so it is reported as an
internal error that asks for a report, never under a user code.
"""

from __future__ import annotations

REPORT_URL = "https://github.com/quivers-dev/quivers/issues"
"""Where an internal error asks to be reported."""


class InternalInvariantError(RuntimeError):
    """A term the compiler elaborated breaks an invariant every such term keeps.

    Parameters
    ----------
    invariant : str
        What was found, such as ``unknown value term ...``.
    """

    def __init__(self, invariant: str) -> None:
        self.invariant = invariant
        super().__init__(
            f"internal error: {invariant}; this is a defect of Quivers, not of "
            f"the program; please report it at {REPORT_URL}"
        )


__all__ = ["InternalInvariantError", "REPORT_URL"]
