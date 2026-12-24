"""A class draw at a finite codomain is an element, read as an integer by ``int``.

A kernel whose family has a class count (``Categorical``'s ``probs`` or
``logits``), drawn at a codomain ``FinSet K``, now draws an element of
``Fin K``. At v0.97.0 the draw was the ``Int`` position itself; the held
value is the same position, and ``int(x)`` reads it, so writing a use of
the binder as ``int(x)`` gives it exactly the value v0.97.0 read.

Which draws are elements, and which uses an element no longer serves, are
the compiler's verdicts, so the row reads both from the target check of the
migrated file (`quivers.cli.migrations._unit.MigrationUnit.checked`): the
draws it reads at their codomain, and its refusal. A use the target refuses
where v0.97.0 read an ``Int`` (an operand of arithmetic or of a comparison
with an ``Int``, an argument of a builtin taking a number) is written
``int(x)``, one refusal per check, until the file checks. A use the target
accepts keeps its spelling: ``return x`` at the codomain, a comparison with
an integer literal, which reads the literal as an element, and an argument
of a ``Fin K`` parameter. A selection ``v[x]`` the target accepts selects
the axis whose extent is ``K``; the row writes ``v[int(x)]``, which selects
the first positional axis as v0.97.0 did, wherever a program elaborating
the selection matches ``x`` to another axis than that, or a check that
succeeds elaborates it in no program. A selection the check did not reach
before its refusal is decided in a later round.

A draw argument holds no call. A use inside one the target refuses
(``loc=x``) is refused at its step, and a subscript ``v[x]`` among a draw's
arguments, which selects as the let expression does, is refused where a
program matches ``x`` to another axis than v0.97.0 did. Any other refusal
located at a use of the binder is refused there.
"""

from __future__ import annotations

from pathlib import Path
from typing import NoReturn

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    insert_at,
    line_column,
)
from quivers.cli.migrations._unit import CheckedFile, FileContext
from quivers.dsl._axis_elaboration import SelectionObservation
from quivers.cli.migrations.v0_97_0_to_v0_98_0._axis_reads import (
    released_selection,
    selections,
)

__all__: list[str] = []

_DRAWS = frozenset({"sample_step", "observe_step"})
"""The steps that draw from a kernel and bind the draw."""

_BINDING_FIELDS: dict[str, tuple[str, ...]] = {
    "let_step": ("name",),
    "score_step": ("name",),
    "report_step": ("name",),
    "sample_step": ("vars",),
    "observe_step": ("vars",),
    "call_step": ("vars",),
    "marginalize_step": ("var",),
}
"""The fields of each program step that name what it binds."""

_SHADOWING: dict[str, str] = {
    "let_lambda": "param",
    "let_case_branch": "binder",
    "let_factor_binder": "var",
    "let_axis_binder": "name",
}
"""The binding expressions inside a step, and the field naming what each binds."""

_WRAPPED = frozenset({"qiec-primitive"})
"""The refusal of an element where a number is read."""


def _bound_names(view: SchemaView, vid: str) -> set[str]:
    """The names a step binds."""
    names: set[str] = set()
    for field in _BINDING_FIELDS.get(view.kind(vid), ()):
        for item in view.fields(vid, field):
            if view.kind(item) == "identifier":
                names.add(view.text(item))
            else:
                names.update(
                    view.text(child)
                    for child in view.outgoing_vids(item)
                    if view.kind(child) == "identifier"
                )
    return names


def _subtree(view: SchemaView, vid: str) -> list[str]:
    """Every vertex below a vertex, itself included."""
    found: list[str] = []
    stack = [vid]
    while stack:
        current = stack.pop()
        found.append(current)
        stack.extend(view.outgoing_vids(current))
    return found


def _steps(view: SchemaView) -> list[str]:
    """Every program step of a file, nested steps included, in document order."""
    return sorted(
        (
            vertex.id
            for vertex in view.schema.vertices
            if view.kind(vertex.id) in _BINDING_FIELDS
            or view.kind(vertex.id) == "return_step"
        ),
        key=view.span,
    )


def site_bound(view: SchemaView) -> int:
    """The sites this feature can rewrite in a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        The names read in let expressions of program steps; each use is
        written ``int(x)`` at most once.
    """
    return sum(
        1
        for step in _steps(view)
        for vid in _subtree(view, step)
        if view.kind(vid) == "let_var"
    )


def _draw_step(view: SchemaView, line: int, column: int, binder: str) -> str:
    """The step a reported class draw is made at.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    line : int
        The step's 1-based line.
    column : int
        Its 0-based character column.
    binder : str
        The name the compiler reports the step binds.

    Returns
    -------
    str
        The step.

    Raises
    ------
    MigrationError
        If no drawing step binding that name starts there.
    """
    for vid in _steps(view):
        if view.kind(vid) not in _DRAWS:
            continue
        if line_column(view.source, view.span(vid)[0]) == (line, column + 1):
            if binder in _bound_names(view, vid):
                return vid
    raise MigrationError(
        f"line {line}, column {column + 1}: the compiler reports a draw bound to "
        f"`{binder}` here, and the source has no drawing step binding it"
    )


def _program(view: SchemaView, parents: dict[str, str], vid: str) -> str:
    """The program declaration a step belongs to."""
    current = vid
    while view.kind(current) != "program_decl":
        current = parents[current]
    return current


def _uses(
    view: SchemaView, parents: dict[str, str], step: str, binder: str
) -> list[str]:
    """The reads of a draw's binder: identifiers after its step, in its scope.

    A read is a ``let_var``'s identifier, a bare identifier among a draw's
    arguments, or a returned name. The scope ends at the next step of the
    program that binds the name again, and a binding expression of the
    same name (a lambda parameter, a case binder, a factor variable, a
    tabulation or reduction binder) shadows it in its body.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    parents : dict[str, str]
        Each vertex's parent.
    step : str
        The drawing step.
    binder : str
        The name it binds.

    Returns
    -------
    list[str]
        The identifiers that read the draw, in document order.
    """
    program = _program(view, parents, step)
    end = view.span(step)[1]
    later = [
        vid
        for vid in _steps(view)
        if view.span(vid)[0] >= end and _program(view, parents, vid) == program
    ]
    limit = view.span(program)[1]
    for vid in later:
        if binder in _bound_names(view, vid):
            limit = view.span(vid)[0]
            break
    shadowed: list[tuple[int, int]] = []
    for vid in _subtree(view, program):
        field = _SHADOWING.get(view.kind(vid))
        if field is None:
            continue
        name = view.field(vid, field)
        if name is None or view.text(name) != binder:
            continue
        holder = parents[vid] if view.kind(vid) == "let_axis_binder" else vid
        shadowed.append(view.span(holder))
    found: list[str] = []
    for vid in _subtree(view, program):
        if view.kind(vid) != "identifier" or view.text(vid) != binder:
            continue
        start = view.span(vid)[0]
        if not end <= start < limit:
            continue
        if any(low <= start < high for low, high in shadowed):
            continue
        parent = parents.get(vid)
        if parent is None:
            continue
        if view.kind(parent) == "let_var" or _draw_read(view, parents, vid):
            found.append(vid)
    return sorted(found, key=view.span)


def _draw_read(view: SchemaView, parents: dict[str, str], vid: str) -> bool:
    """Whether an identifier is read as a draw argument or a returned name."""
    parent = parents[vid]
    kind = view.kind(parent)
    if kind == "return_step" or kind in ("return_tuple", "return_labeled_tuple"):
        return True
    if kind in _DRAWS or kind == "marginalize_step" or kind == "family_call_arg":
        return vid in view.fields(parent, "args")
    if kind == "named_draw_arg":
        return vid == view.field(parent, "value")
    if kind == "list_arg":
        return True
    if kind == "bracket_index_arg":
        return vid != view.field(parent, "name")
    if kind == "object_atom":
        return view.kind(parents[parent]) == "bracket_index_arg"
    return False


def _converted(view: SchemaView, parents: dict[str, str], use: str) -> bool:
    """Whether a read is already the argument of ``int``."""
    var = parents[use]
    call = parents.get(var)
    if call is None or view.kind(call) != "let_call":
        return False
    head = view.field(call, "func")
    return (
        head is not None
        and view.text(head) == "int"
        and view.fields(call, "args") == [var]
    )


def _refused(checked: CheckedFile, path: str) -> tuple[int, int] | None:
    """The 1-based place of the check's refusal, when it lies in this file."""
    if checked.failure is None or checked.failure_line == 0:
        return None
    if checked.failure_file is None or Path(checked.failure_file).resolve(
        strict=False
    ) != Path(path).resolve(strict=False):
        return None
    return checked.failure_line, checked.failure_column + 1


def element_positions(view: SchemaView, context: FileContext) -> list[Edit]:
    """Write a class draw's binder as ``int(x)`` where it is read as an integer.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the migrated file.
    context : FileContext
        The file's place in the unit, through which the target compiler
        checks it.

    Returns
    -------
    list[Edit]
        ``int(`` and ``)`` around each read the target refuses as an
        element, and around each selection index the target matches to
        another axis than v0.97.0 did.

    Raises
    ------
    MigrationError
        If the compiler's report does not match the source, or the target
        refuses a read it is not an integer read of, or one inside a draw's
        arguments.
    """
    checked = context.unit.checked(context.path)
    if not checked.class_draws:
        return []
    parents = {edge.tgt: edge.src for edge in view.schema.edges}
    reads: list[str] = []
    for draw in checked.class_draws:
        step = _draw_step(view, draw.line, draw.column, draw.binder)
        reads.extend(
            use
            for use in _uses(view, parents, step, draw.binder)
            if not (
                view.kind(parents[use]) == "let_var" and _converted(view, parents, use)
            )
        )
    if not reads:
        return []
    wrapped: set[str] = set()
    observed = selections(view, checked)
    for use in reads:
        var = parents[use]
        if view.kind(var) != "let_var":
            _guard_argument_index(view, parents, use, observed)
            continue
        selection = parents.get(var)
        if selection is None or view.kind(selection) != "let_index":
            continue
        indices = view.fields(selection, "indices")
        if var not in indices:
            continue
        position = indices.index(var)
        readings = observed.get(view.span(selection)[0], [])
        if not readings and checked.failure is not None:
            continue
        if not readings or any(
            position >= len(reading.indices)
            or reading.indices[position].position
            != released_selection(reading)[position]
            for reading in readings
        ):
            wrapped.add(var)
    place = _refused(checked, context.path)
    if place is not None:
        wrapped.update(_refused_reads(view, parents, checked, place, reads, wrapped))
    edits: list[Edit] = []
    for var in sorted(wrapped, key=view.span):
        start, end = view.span(var)
        edits.append(insert_at(start, "int("))
        edits.append(insert_at(end, ")"))
    return edits


def _guard_argument_index(
    view: SchemaView,
    parents: dict[str, str],
    use: str,
    observed: dict[int, list[SelectionObservation]],
) -> None:
    """Refuse a draw argument's subscript a class draw selects another axis of.

    A subscript among a draw's arguments selects as the let expression
    does, and holds no call, so where a program elaborating it matches the
    draw to another axis than v0.97.0's rule, the file is refused there.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    parents : dict[str, str]
        Each vertex's parent.
    use : str
        A read of a class draw that is not in a let expression.
    observed : dict[int, list[SelectionObservation]]
        The file's observed selections, by offset.

    Raises
    ------
    MigrationError
        If the read indexes a draw argument's subscript that some program
        matches to another axis than v0.97.0 did.
    """
    subscript = parents[use]
    if view.kind(subscript) == "object_atom":
        subscript = parents[subscript]
    if view.kind(subscript) != "bracket_index_arg":
        return
    index = view.field(subscript, "index")
    if index is None:
        return
    names = [item.strip() for item in view.text(index).split(",")]
    position = names.index(view.text(use))
    start = view.span(subscript)[0]
    for reading in observed.get(start, []):
        if (
            position >= len(reading.indices)
            or reading.indices[position].position
            != released_selection(reading)[position]
        ):
            line, column = line_column(view.source, start)
            raise MigrationError(
                f"line {line}, column {column}: this draw argument selects the "
                f"axis of `{view.text(use)}`'s finite codomain, where v0.97.0 "
                "selected the first positional axis by its integer position, and "
                "a draw's arguments hold no call; bind the selection with "
                f"`int({view.text(use)})` in a let step before and pass its name"
            )


def _refused_reads(
    view: SchemaView,
    parents: dict[str, str],
    checked: CheckedFile,
    place: tuple[int, int],
    reads: list[str],
    wrapped: set[str],
) -> list[str]:
    """The reads of class draws the check's refusal names.

    The target locates a refused binary expression at its start and a
    refused call at the call; the innermost such expression starting at
    the refusal with a class draw read as an operand or argument is the
    one refused.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    parents : dict[str, str]
        Each vertex's parent.
    checked : CheckedFile
        The check, whose refusal lies in the file at ``place``.
    place : tuple[int, int]
        The refusal's 1-based line and column.
    reads : list[str]
        Every read of a class draw in the file.
    wrapped : set[str]
        The ``let_var`` reads already written ``int(x)`` in this round.

    Returns
    -------
    list[str]
        The ``let_var`` reads to write ``int(x)``; empty when the refusal
        names none.

    Raises
    ------
    MigrationError
        If a refusal other than an integer read lies at an expression a
        class draw is read in, or a refusal lies at a step a class draw is
        a draw argument of.
    """
    line, column = place
    at = sorted(
        (
            vertex.id
            for vertex in view.schema.vertices
            if line_column(view.source, view.span(vertex.id)[0]) == place
        ),
        key=lambda vid: view.span(vid)[1] - view.span(vid)[0],
    )
    read_vars = {parents[use] for use in reads if view.kind(parents[use]) == "let_var"}
    for vid in at:
        kind = view.kind(vid)
        if kind == "let_binop":
            operands = [item for item in view.outgoing_vids(vid) if item in read_vars]
        elif kind == "let_call":
            head = view.field(vid, "func")
            if head is not None and view.text(head) == "int":
                continue
            operands = [item for item in view.fields(vid, "args") if item in read_vars]
        else:
            continue
        if not operands:
            continue
        if checked.failure_code in _WRAPPED:
            return [item for item in operands if item not in wrapped]
        _refuse(place, view.text(view.outgoing_vids(operands[0])[0]), checked)
    for vid in at:
        if view.kind(vid) not in _DRAWS and view.kind(vid) != "marginalize_step":
            continue
        low, high = view.span(vid)
        inside = [
            use
            for use in reads
            if low <= view.span(use)[0] < high and view.kind(parents[use]) != "let_var"
        ]
        if inside:
            binder = view.text(inside[0])
            raise MigrationError(
                f"line {line}, column {column}: the target reads `{binder}`, a "
                "draw from a kernel at a finite codomain, as an element of that "
                "codomain, where v0.97.0 read its integer position, and refuses "
                f"it as a draw argument: {checked.failure}; a draw's arguments "
                f"hold no call, so bind `let p = int({binder})` in a step before "
                "and pass `p`"
            )
    for use in reads:
        if line_column(view.source, view.span(use)[0]) == place:
            _refuse(place, view.text(use), checked)
    return []


def _refuse(place: tuple[int, int], binder: str, checked: CheckedFile) -> NoReturn:
    """Refuse a read of a class draw the target refuses other than as a number.

    Parameters
    ----------
    place : tuple[int, int]
        The refusal's 1-based line and column.
    binder : str
        The draw's binder.
    checked : CheckedFile
        The check.

    Raises
    ------
    MigrationError
        Always.
    """
    line, column = place
    raise MigrationError(
        f"line {line}, column {column}: the target reads `{binder}`, a draw from "
        "a kernel at a finite codomain, as an element of that codomain, where "
        f"v0.97.0 read its integer position, and refuses this read: "
        f"{checked.failure}; write the read as the element or as its position "
        f"`int({binder})`, whichever the program means"
    )


FEATURE = Feature(
    name="class_draw_positions",
    emits=("int",),
    unit_collectors=(element_positions,),
    site_bound=site_bound,
    semantic=(
        "a class draw at a finite codomain is an element at the target, and the "
        "rewrite converts each read the target refuses as an element to its Int "
        "position, so the core gains the conversion"
    ),
    probes=(
        IdentityProbe(
            name="returned-class-draw",
            source=b"""object In : Real 2
object Out : FinSet 4

morphism kernel : In -> Out ~ Categorical

program prog : In -> Out
    let x <- sample kernel
    return x
""",
        ),
    ),
)
