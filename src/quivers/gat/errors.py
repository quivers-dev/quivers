"""Refusals of panproto's theory engine, carrying typed detail.

panproto raises its own exception classes with a variant name and a
serialized payload. [`quivers.gat.engine`][quivers.gat.engine] catches
them at its boundary and raises these instead, so a caller sees the
refusal as a typed record from [`quivers.gat.records`][quivers.gat.records]
and never has to read a payload dictionary.
"""

from __future__ import annotations

from quivers.gat.records import CompositionConflict


class GatRefusal(Exception):
    """The theory engine refused a request.

    Parameters
    ----------
    message : str
        The engine's rendered message.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class CompositionRefused(GatRefusal):
    """A diagram has no colimit the engine can build, or a cocone does not factor.

    Parameters
    ----------
    conflict : CompositionConflict
        The obstruction, with both sources of a clash or conflict.
    message : str
        The engine's rendered message.
    """

    def __init__(self, conflict: CompositionConflict, message: str) -> None:
        super().__init__(message)
        self.conflict = conflict


class ViewRefused(GatRefusal):
    """A proposed view is not a theory morphism.

    Raised when the signature part of a view fails: a sort or operation
    is unmapped, an image has the wrong sort, a derived term does not
    typecheck, or a directed equation is not preserved. Equations are
    obligations and are reported per equation instead.

    Parameters
    ----------
    reason : str
        The engine's variant name for the failure, such as
        ``"missing_sort_mapping"`` or ``"op_type_mismatch"``.
    message : str
        The engine's rendered message.
    """

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class ModelRefused(GatRefusal):
    """A model operation was refused.

    Parameters
    ----------
    reason : str
        The engine's variant name: ``"derived_term_needs_domain"``,
        ``"model_budget_exhausted"``, or ``"model_construction_unsupported"``.
    message : str
        The engine's rendered message.
    """

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


__all__ = ["CompositionRefused", "GatRefusal", "ModelRefused", "ViewRefused"]
