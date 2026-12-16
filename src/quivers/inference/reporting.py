"""Posteriors that state their own diagnostics.

An estimator whose result carries convergence or acceptance figures of its
own exposes them through `ReportsDiagnostics.diagnostics`, as JSON values, so
an experiment's record reports them without knowing the estimator.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from quivers.qiec._json import JsonValue


@runtime_checkable
class ReportsDiagnostics(Protocol):
    """A posterior that states its estimator's diagnostics."""

    def diagnostics(self) -> dict[str, JsonValue]:
        """The diagnostics as JSON values.

        Returns
        -------
        dict[str, JsonValue]
            Each diagnostic by name.
        """
        ...


__all__ = ["ReportsDiagnostics"]
