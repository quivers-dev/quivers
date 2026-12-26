"""Refuse, before anything is written, a construct the compiler now refuses.

Some changes of the release are decisions the compiler now makes about
source v0.97.0 accepted: a claim it now checks, a form it now rejects
where it is written. No rewrite keeps such a source's meaning, since the
meaning it had is what the compiler now refuses, so the hop refuses the
file at the construct, naming the change, the compiler's finding and what
the author can write instead. Whether a construct is refused is the
compiler's verdict, so the row reads it from the target compiler's check
of the migrated file (`quivers.cli.migrations._unit.MigrationUnit.checked`)
and matches the diagnostic's code and line against the constructs the
row is about. A file that fails for another reason is left to the row
that reads it, or to ``qvr check`` once migrated.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import didactic.api as dx

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import Edit, line_column
from quivers.cli.migrations._unit import FileContext

__all__ = ["NewRefusal", "refused_at", "no_sites"]


class NewRefusal(dx.Model):
    """A decision the compiler now makes about source v0.97.0 accepted.

    Parameters
    ----------
    kinds : tuple[str, ...]
        The target grammar's vertex kinds of the constructs the decision is
        about; a diagnostic is the row's when its line lies within one.
    codes : tuple[str, ...]
        The diagnostic codes the compiler refuses such a construct with.
    change : str
        The decision, as a clause completing "line L, column C: ".
    remedy : str
        What the author can write instead, as a clause.
    requires : tuple[str, ...]
        Fields a construct must have to be one the decision is about.
    at : tuple[str, ...]
        Fields of the construct the diagnostic must start on the line of,
        any one of them; when empty, any line the construct spans.
    exact : bool
        Whether the diagnostic must be located at the construct's first
        character, line and column, as a diagnostic the compiler places at
        a call is; ``at`` is then not read.
    enclosing : bool
        Whether the diagnostic must be located between the construct's first
        and last characters, as one the compiler places at a part of the
        construct is; ``at`` is then not read.
    """

    kinds: tuple[str, ...]
    codes: tuple[str, ...]
    change: str
    remedy: str
    requires: tuple[str, ...] = ()
    at: tuple[str, ...] = ()
    exact: bool = False
    enclosing: bool = False


def _lines(view: SchemaView, vid: str) -> tuple[int, int]:
    """The first and last 1-based lines a vertex spans."""
    start, end = view.span(vid)
    return (
        line_column(view.source, start)[0],
        line_column(view.source, max(start, end - 1))[0],
    )


def _holds(view: SchemaView, vid: str, at: tuple[str, ...], line: int) -> bool:
    """Whether a diagnostic on a line is placed at a construct.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    vid : str
        The construct.
    at : tuple[str, ...]
        Fields of the construct the line must be the first line of, any one
        of them; when empty, any line the construct spans.
    line : int
        The diagnostic's 1-based line.

    Returns
    -------
    bool
        Whether the diagnostic is the construct's.
    """
    if not at:
        first, last = _lines(view, vid)
        return first <= line <= last
    for name in at:
        field = view.field(vid, name)
        if field is not None and _lines(view, field)[0] == line:
            return True
    return False


def refused_at(
    refusal: NewRefusal,
) -> Callable[[SchemaView, FileContext], list[Edit]]:
    """The unit collector that refuses a file where the compiler refuses.

    Parameters
    ----------
    refusal : NewRefusal
        The decision the collector enforces.

    Returns
    -------
    Callable[[SchemaView, FileContext], list[Edit]]
        A collector returning no edits, raising where a construct of the
        file is refused by one of the decision's codes.
    """

    def collect(view: SchemaView, context: FileContext) -> list[Edit]:
        """Refuse the file at the construct the compiler refuses.

        Parameters
        ----------
        view : SchemaView
            The target revision's parse of the migrated file.
        context : FileContext
            The file's place in the unit, through which the target
            compiler checks it.

        Returns
        -------
        list[Edit]
            Nothing: such a construct is never rewritten.

        Raises
        ------
        MigrationError
            If the compiler refuses a construct of the file with one of the
            decision's codes, located at the innermost construct holding
            the diagnostic's line.
        """
        sites = [
            vertex.id
            for vertex in view.schema.vertices
            if view.kind(vertex.id) in refusal.kinds
            and all(
                view.field(vertex.id, name) is not None for name in refusal.requires
            )
        ]
        if not sites:
            return []
        checked = context.unit.checked(context.path)
        if (
            checked.failure is None
            or checked.failure_code not in refusal.codes
            or checked.failure_file is None
        ):
            return []
        here = Path(context.path).resolve(strict=False)
        if Path(checked.failure_file).resolve(strict=False) != here:
            return []
        if refusal.exact:
            place = (checked.failure_line, checked.failure_column + 1)
            holding = [
                vid
                for vid in sites
                if line_column(view.source, view.span(vid)[0]) == place
            ]
        elif refusal.enclosing:
            place = (checked.failure_line, checked.failure_column + 1)
            holding = [
                vid
                for vid in sites
                if line_column(view.source, view.span(vid)[0])
                <= place
                < line_column(view.source, view.span(vid)[1])
            ]
        else:
            holding = [
                vid
                for vid in sites
                if _holds(view, vid, refusal.at, checked.failure_line)
            ]
        if not holding:
            return []
        site = max(holding, key=lambda vid: view.span(vid)[0])
        line, column = line_column(view.source, view.span(site)[0])
        raise MigrationError(
            f"line {line}, column {column}: {refusal.change}: {checked.failure}; "
            f"{refusal.remedy}"
        )

    return collect


def no_sites(view: SchemaView) -> int:
    """The sites a refusal row can rewrite in a file: none.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        Zero.
    """
    del view
    return 0
