"""A kernel's draw is a value of its codomain, read as v0.97.0 read it where it is bound.

A kernel ``k : A -> B ~ F`` now binds a value of ``B``. At v0.97.0 the
binder held the sample of ``F`` itself, whose type three pairs of a family
and a codomain change:

* a class position at ``FinSet K`` (``Categorical``'s ``probs`` or
  ``logits``) was an ``Int`` and is an element of ``Fin K``, which
  ``int(x)`` reads as the same position;
* a count at a coordinate space (``Poisson`` at ``Real 1``) was an ``Int``
  and is a ``Real``, which ``int(x)`` reads as the same count;
* a truth value at a set of two elements (``Bernoulli`` at ``FinSet 2``)
  was a ``Bool`` and is an element of ``Fin 2``, which is ``1`` exactly
  where the draw was true, so ``x == 1`` reads the same truth value.

Some reads of the new value are refused, as ``x % 2`` is, and some are
accepted with another meaning: ``x / 2`` divided two integers and rounded
down, and divides reals at the target. So the row decides no read by what
it does. After the step that binds such a draw it writes a ``let`` holding
the released value, ``let x_count = int(x)``, and every read of ``x`` in the
step's scope reads that name. Each then has the value and the type it had
at v0.97.0, whatever operator, computation, draw or lambda it stands in.

The step keeps its binder, so the draw keeps its site, its law and its
axes. A returned name keeps its spelling, ``return x``: the program's result
is the draw itself, and a program that draws this one in place names the
draw's site by it. The name such a program binds holds the draw as well, so
the row writes the same ``let`` after that step, in whichever file it is.

A returned count or truth value is therefore a value of the program's
codomain at the target, ``2.0`` or ``1``, where v0.97.0 gave the integer
``2`` or the truth value ``true``. The row notes each such ``return``, with
the value to return instead. A returned class is the same integer at both
releases and needs no note.

Which draws change type is the compiler's report, read from the target
check of the migrated file
(`quivers.cli.migrations._unit.MigrationUnit.checked`).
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
from quivers.cli.migrations._unit import FileContext, LocatedCodomainDraw
from quivers.qiec.types import BOOL, INT

__all__: list[str] = []

_DRAWS = frozenset({"sample_step", "observe_step"})
"""The steps that draw from a kernel and bind the draw."""

_RETURNED = frozenset(
    {"let_var", "let_tuple", "return_labeled_tuple", "return_label_entry"}
)
"""What stands between a returned name and its ``return`` step."""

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
        The steps that bind a draw; each name is converted once.
    """
    return sum(
        len(_bound_names(view, step))
        for step in _steps(view)
        if view.kind(step) in _DRAWS
    )


def _released_value(draw: LocatedCodomainDraw) -> tuple[str, str]:
    """How a draw's value at v0.97.0 is written, and the suffix of its name.

    Parameters
    ----------
    draw : LocatedCodomainDraw
        A draw the compiler reads at its kernel's codomain.

    Returns
    -------
    tuple[str, str]
        The expression, with ``{}`` for the binder, and what the value is.

    Raises
    ------
    MigrationError
        If the family's samples are neither integers nor truth values, which
        no conversion the compiler reports reads at a codomain.
    """
    if draw.element == INT:
        return "int({})", "position" if draw.extent is not None else "count"
    if draw.element == BOOL:
        return "{} == 1", "truth"
    raise MigrationError(
        f"line {draw.line}, column {draw.column + 1}: the compiler reads the draw "
        f"`{draw.binder}` at its kernel's codomain from values of a type with no "
        "released reading here"
    )


def _returned_note(binder: str, conversion: str, draw: LocatedCodomainDraw) -> str:
    """What a program that returns a count or truth value now returns.

    Parameters
    ----------
    binder : str
        The returned name.
    conversion : str
        The expression whose value is the one v0.97.0 returned.
    draw : LocatedCodomainDraw
        The draw the name holds.

    Returns
    -------
    str
        The note's message.
    """
    if draw.element == BOOL:
        released, target, kind = "the truth value", "0 or 1", "Bool"
    else:
        released, target, kind = "an integer", "the same number as a real", "Int"
    return (
        f"`{binder}` is returned as a value of the codomain, {target}; v0.97.0 "
        f"returned {released}; to return that, bind `{conversion}` with a `let` and "
        f"return its name at an object of `{kind}`; a program that draws this one in "
        f"place then names the draw's site `z${binder}` and not `z`"
    )


def _fresh(stem: str, taken: set[str]) -> str:
    """The stem, or the first numbered form of it, that no name takes."""
    name, number = stem, 2
    while name in taken:
        name, number = f"{stem}_{number}", number + 1
    taken.add(name)
    return name


def _is_conversion(
    view: SchemaView, parents: dict[str, str], use: str, conversion: str
) -> bool:
    """Whether a read is the one of a ``let`` that holds the released value."""
    current = use
    while view.kind(current) not in _BINDING_FIELDS:
        above = parents.get(current)
        if above is None:
            return False
        current = above
    if view.kind(current) != "let_step":
        return False
    return view.text(current).partition("=")[2].strip() == conversion


def _is_returned(view: SchemaView, parents: dict[str, str], use: str) -> bool:
    """Whether a read is a name a ``return`` step returns, alone or in a tuple."""
    holder = parents[use]
    while view.kind(holder) in _RETURNED:
        holder = parents[holder]
    return view.kind(holder) == "return_step"


def released_values(view: SchemaView, context: FileContext) -> list[Edit]:
    """Bind the released value of each draw whose type changed, and read that.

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
        For each name bound to such a draw and read other than by a
        ``return``: a ``let`` after its step, and the new name at each read.

    Raises
    ------
    MigrationError
        If the compiler's report does not match the source.
    """
    draws = context.unit.checked(context.path).codomain_draws
    if not draws:
        return []
    parents = {edge.tgt: edge.src for edge in view.schema.edges}
    bindings: dict[tuple[str, str], LocatedCodomainDraw] = {}
    for draw in draws:
        if draw.line:
            bindings.setdefault(_drawn_at(view, draw), draw)
        held = _held_by(view, draw, parents)
        if held is not None:
            bindings.setdefault(held, draw)
    taken = {
        view.text(vertex.id)
        for vertex in view.schema.vertices
        if view.kind(vertex.id) == "identifier"
    }
    written: dict[int, str] = {}
    edits: list[Edit] = []
    for (step, binder), draw in sorted(
        bindings.items(), key=lambda item: (view.span(item[0][0]), item[0][1])
    ):
        spelling, meaning = _released_value(draw)
        conversion = spelling.format(binder)
        uses = _uses(view, parents, step, binder)
        returned = [use for use in uses if _is_returned(view, parents, use)]
        for use in returned if draw.extent is None or draw.element == BOOL else ():
            line, column = line_column(view.source, view.span(use)[0])
            context.note(line, column, _returned_note(binder, conversion, draw))
        reads = [
            use
            for use in uses
            if use not in returned
            and not _is_conversion(view, parents, use, conversion)
        ]
        if not reads:
            continue
        name = _fresh(f"{binder}_{meaning}", taken)
        edits.extend(replace_span(view, use, name) for use in reads)
        start, end = view.span(step)
        margin = view.source.rfind(b"\n", 0, start) + 1
        indent = view.source[margin:start].decode("utf-8")
        last = start + len(view.source[start:end].rstrip())
        line_end = view.source.find(b"\n", last)
        place = len(view.source) if line_end < 0 else line_end
        written[place] = written.get(place, "") + f"\n{indent}let {name} = {conversion}"
    edits.extend(insert_at(place, text) for place, text in written.items())
    return edits


def _drawn_at(view: SchemaView, draw: LocatedCodomainDraw) -> tuple[str, str]:
    """The step a reported draw is made at, and the name the source binds it to.

    The compiler renames the locals of a program it draws in place, so that
    ``x`` of a program drawn as ``z`` is reported as ``z$x``, or as ``z`` when
    the program returns it. The step's place identifies it, and the source's
    own name is the one its reads are written with.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    draw : LocatedCodomainDraw
        The draw the compiler reports.

    Returns
    -------
    tuple[str, str]
        The step, and the name it binds the draw to.

    Raises
    ------
    MigrationError
        If no drawing step starts there, or one binding several names
        starts there and none of them is the reported one.
    """
    place = (draw.line, draw.column + 1)
    for vid in _steps(view):
        if (
            view.kind(vid) not in _DRAWS
            or line_column(view.source, view.span(vid)[0]) != place
        ):
            continue
        names = _bound_names(view, vid)
        written = draw.binder.rpartition("$")[2]
        if written in names:
            return vid, written
        if len(names) == 1:
            return vid, names.pop()
    raise MigrationError(
        f"line {draw.line}, column {draw.column + 1}: the compiler reports a draw "
        f"bound to `{draw.binder}` here, and the source has no drawing step "
        "binding it"
    )


def _held_by(
    view: SchemaView, draw: LocatedCodomainDraw, parents: dict[str, str]
) -> tuple[str, str] | None:
    """The step of a drawing program whose name holds a draw made in place.

    A program drawn as ``z`` names its locals ``z$x`` in the drawing program
    and the draw it returns ``z``, so a draw reported under a name without
    ``$`` is the value of the step that binds that name.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    draw : LocatedCodomainDraw
        A draw.
    parents : dict[str, str]
        Each vertex's parent.

    Returns
    -------
    tuple[str, str] | None
        The step of the program the draw is reported in that binds its
        name, and the name; ``None`` when this file declares no such step.
    """
    for step in _steps(view):
        if view.kind(step) not in _DRAWS or draw.binder not in _bound_names(view, step):
            continue
        declared = view.field(_program(view, parents, step), "name")
        if declared is not None and view.text(declared) == draw.program:
            return step, draw.binder
    return None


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
    if kind == "bracket_index_arg":
        return vid == view.field(parent, "name")
    if kind == "return_label_entry":
        return vid == view.field(parent, "var")
    if kind == "list_arg":
        return True
    return False


FEATURE = Feature(
    name="kernel_draw_readings",
    emits=("int",),
    unit_collectors=(released_values,),
    site_bound=site_bound,
    semantic=(
        "a kernel's draw is a value of its codomain at the target, and the "
        "rewrite binds the family's own value beside it and reads that, so the "
        "core gains the conversion"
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
        IdentityProbe(
            name="returned-count",
            source=b"""object In : Real 2
object Out : Real 1

morphism kernel : In -> Out ~ Poisson

program prog : In -> Out
    let x <- sample kernel
    return x
""",
        ),
        IdentityProbe(
            name="returned-truth-value",
            source=b"""object In : Real 2
object Out : FinSet 2

morphism kernel : In -> Out ~ Bernoulli

program prog : In -> Out
    let x <- sample kernel
    return x
""",
        ),
    ),
)
