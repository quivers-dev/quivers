"""A draw that takes its length from the codomain states it.

A family whose one parameter is a vector, given a single number and no axis,
as ``sample Dirichlet(concentration=1.0)``, draws a vector as long as the
codomain of the program: three entries in a program into ``FinSet 3`` or
``Real 3``. The codomain is also the object the program returns at, which
``codomain_objects`` gives a new object where the return does not fit, and
the draw would then take the new object's length and be another model.

The row writes the length at the draw, where it no longer depends on the
arrow. A codomain written as one name is the draw's axis, ``[over=Cat]``.
Under any other codomain, and in a ``marginalize`` step, where ``over``
names a grouping axis, the number is written once per entry.

Which draws take a length from the codomain is the compiler's report
(`quivers.cli.migrations._unit.MigrationUnit.checked`). A program drawn in
place has its steps read under the codomain of the program that draws it, so
one step may be read at several lengths; no one spelling keeps them all, and
the hop refuses the step.
"""

from __future__ import annotations

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    insert_at,
    line_column,
    replace_span,
)
from quivers.cli.migrations._unit import FileContext

__all__: list[str] = []

_DRAWS = frozenset({"sample_step", "observe_step", "marginalize_step"})
"""The steps that draw from a family."""


def _draws(view: SchemaView) -> dict[str, str]:
    """Every drawing step of a file, with the program that holds it.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.

    Returns
    -------
    dict[str, str]
        Each step's program, steps nested in blocks included.
    """
    found: dict[str, str] = {}
    pending = [
        (vertex.id, vertex.id)
        for vertex in view.schema.vertices
        if view.kind(vertex.id) == "program_decl"
    ]
    while pending:
        vid, program = pending.pop()
        if view.kind(vid) in _DRAWS:
            found[vid] = program
        for field in ("steps", "scope"):
            pending.extend((step, program) for step in view.fields(vid, field))
    return found


def _numbers(view: SchemaView, step: str) -> list[str]:
    """The numbers written as whole arguments of a step's family.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    step : str
        The step.

    Returns
    -------
    list[str]
        Each argument that is a number, or the number a named argument has.
    """
    found: list[str] = []
    for argument in view.fields(step, "args"):
        for item in view.fields(argument, "value") or (argument,):
            if view.kind(item) in ("signed_number", "let_literal"):
                found.append(item)
            elif view.kind(item) == "let_unary":
                operand = view.field(item, "operand")
                if operand and view.kind(operand) == "let_literal":
                    found.append(item)
    return found


def site_bound(view: SchemaView) -> int:
    """The sites this feature can rewrite in a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        The drawing steps given one number.
    """
    return sum(1 for step in _draws(view) if len(_numbers(view, step)) == 1)


def stated_lengths(
    view: SchemaView, context: FileContext, *, program_line: int | None = None
) -> list[Edit]:
    """Write the length of each draw that takes it from the codomain.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the migrated file.
    context : FileContext
        The file's place in the unit, through which the target compiler
        checks it.
    program_line : int or None
        Limit the rewrite to the program whose codomain changes in this round.

    Returns
    -------
    list[Edit]
        One axis option, or one list of entries, per draw.

    Raises
    ------
    MigrationError
        At a step read at several lengths, or at one the compiler reports
        and the source does not write.
    """
    steps = _draws(view)
    if site_bound(view) == 0:
        return []
    lengths: dict[tuple[int, int], set[int]] = {}
    for draw in context.unit.checked(context.path).draws:
        if draw.line and draw.codomain_length is not None:
            lengths.setdefault((draw.line, draw.column), set()).add(
                draw.codomain_length
            )
    placed = {
        line_column(view.source, view.span(step)[0]): step
        for step in steps
        if len(_numbers(view, step)) == 1
    }
    edits: list[Edit] = []
    for (line, column), found in sorted(lengths.items()):
        step = placed.get((line, column + 1))
        if step is None:
            raise MigrationError(
                f"line {line}, column {column + 1}: the compiler reports a draw "
                "whose length is the codomain's here, and the source has no "
                "drawing step given one number"
            )
        if (
            program_line is not None
            and line_column(view.source, view.span(steps[step])[0])[0] != program_line
        ):
            continue
        if len(found) > 1:
            read = " and ".join(str(item) for item in sorted(found))
            raise MigrationError(
                f"line {line}, column {column + 1}: this draw takes its length from "
                f"the codomain of the program that runs it, and is read at {read} "
                "entries; write its axis, as `[over=...]`, in a program for each "
                "length"
            )
        edits.append(_stated(view, step, steps[step], found.pop()))
    return edits


def _stated(view: SchemaView, step: str, program: str, length: int) -> Edit:
    """The rewrite of one draw at its length.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    step : str
        The drawing step.
    program : str
        The program that holds it.
    length : int
        The length the compiler reads.

    Returns
    -------
    Edit
        The axis option, first in the step's options, or the entries.
    """
    (number,) = _numbers(view, step)
    codomain = view.field(program, "codomain")
    if (
        view.kind(step) == "marginalize_step"
        or codomain is None
        or view.kind(codomain) != "object_atom"
    ):
        entries = ", ".join([view.text(number)] * length)
        return replace_span(view, number, f"[{entries}]")
    axis = f"over={view.text(codomain)}"
    options = view.field(step, "options")
    if options is not None:
        return insert_at(view.span(options)[0] + 1, f"{axis}, ")
    close = view.source.index(b")", view.span(number)[1]) + 1
    return insert_at(close, f" [{axis}]")


FEATURE = Feature(
    name="codomain_sized_draws",
    unit_collectors=(stated_lengths,),
    site_bound=site_bound,
    probes=(
        IdentityProbe(
            name="stated-lengths",
            source=b"""object Cat : FinSet 3
object Point : Real 3

program prior : Cat -> Point
    let flat <- sample Dirichlet(concentration=1.0) [over=Cat]
    let skewed <- sample Dirichlet(concentration=[1.0, 2.0, 3.0])
    let mixed = 0.5 * flat + 0.5 * skewed
    return mixed
""",
        ),
    ),
)
