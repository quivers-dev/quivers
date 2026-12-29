"""A draw is a value of the type its step names, read as v0.97.0 read it.

A step that draws, observes or marginalizes a class binds an element of the
finite type that names the classes, and a kernel ``k : A -> B ~ F`` binds a
value of ``B``. A program's domain parameter at a finite object is an element
of that object. At v0.97.0 each of these names held the family's own value:

* a class (``Categorical``, or a kernel of it at ``FinSet K``) and a finite
  domain parameter were an ``Int``, and ``int(x)`` is the same position;
* a count at a coordinate space (``Poisson`` at ``Real 1``) was an ``Int``
  and is a ``Real``, which ``int(x)`` reads as the same count;
* a truth value at a set of two elements (``Bernoulli`` at ``FinSet 2``)
  was a ``Bool`` and is an element of ``Fin 2``, which is ``1`` exactly
  where the draw was true, so ``x == 1`` reads the same truth value.

Some reads of the new value are refused, as ``x % 2`` is, and some are
accepted with another meaning: ``x / 2`` divided two integers and rounded
down, and divides reals at the target; ``t[x]`` took the first axis free at
the index, and takes the axis over the type of ``x``. The row writes a
``let`` holding the released value, ``let x_position = int(x)``, and uses
that name for reads of the position. A class indexing a vector directly
keeps its type when the compiler reports that its sole axis is open.
The choice of axis is then fixed and the type can constrain an open
extent at a caller.

For a marginalization whose annotation disagrees with the number of
classes in a Categorical's argument, the released compiler enumerated the
argument's classes. The target checks the annotation too. In this case
the hop removes the inconsistent annotation and reports the change.

Where the ``let`` stands follows what binds the name. It follows a sampled
step, opens the block of a marginalized one, and is the first step of a
program for a domain parameter. An observed name is a datum at each read when
the caller supplies it, and is drawn by its step when a composite runs the
program without data, so its ``let`` follows its step unless a read precedes
that step.

A header that declares an observed class ``v : Int`` declares it at the
class's type, ``v : Fin 3``, and ``v : Int[Fin n]`` a table of them.

An observed name a ``let`` binds to an integer, ``let v = codes[t]``, is bound
to the element there, ``let v = from_int[Fin K](codes[t])``, so the program
takes the integers it took. Reads of ``v`` as a number read the integer, bound
before it. An observed integer that is no class had the log density ``-inf`` at
v0.97.0 and is refused as the program runs at the target, which the row notes
where it writes the element's type.

A program run in place, as a scan runs its cell, can observe a class whose
number only its caller knows. Such a program takes that number as one more
static parameter ``K : Nat``, which a scan or a call infers from the weights. A
draw lists every static argument of the program it draws, so one that draws such
a program is refused, and its author adds the number of classes.

The step keeps its binder, so a draw keeps its site, its law and its axes. A
returned draw keeps its spelling, ``return x``: the program's result is the
draw itself, and a program that draws this one in place names the draw's site
by it. The name such a program binds holds the draw as well, so the row
writes the same ``let`` after that step, in whichever file it is. A returned
datum or domain parameter reads the ``let``, unless the codomain takes the
element itself.

A program whose codomain holds a returned class keeps returning the element,
which is what a kernel composed after it takes. Its callers took an ``Int``,
so each reads the result through ``int(...)``: a program that draws or calls it
binds the position after that step, and a computation binds the result, at a
tail call too, and reads the position from there on.

A returned count or truth value is therefore a value of the program's
codomain at the target, ``2.0`` or ``1``, where v0.97.0 gave the integer
``2`` or the truth value ``true``. The row notes each such ``return``, with
the value to return instead. A returned class is the same integer at both
releases and needs no note.

A step that runs a program at an integer it observes as a class runs it at
the element there: the argument is bound before the step,
``let k_element = from_int[Fin 3](k)``. An observed argument must name a runtime
value, so a literal argument is bound too. In a computation that calls
the program, the kernel identifies the argument that needs the conversion.
The computation takes the expression directly.

Which names change type is the compiler's report, read from the target
check of the migrated file
(`quivers.cli.migrations._unit.MigrationUnit.checked`).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

from typing import Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    declaration_line,
    Edit,
    Feature,
    IdentityProbe,
    insert_at,
    line_column,
    replace_span,
)
from quivers.cli.migrations._unit import (
    CheckedFile,
    FileContext,
    LocatedCodomainDraw,
    LocatedElementParameter,
    MigrationUnit,
    _same_file,
)
from quivers.cli.migrations.v0_97_0_to_v0_98_0._axis_reads import selections
from quivers.cli.migrations.v0_97_0_to_v0_98_0._refusals import NewRefusal, refused_at
from quivers.dsl._axis_elaboration import SelectionObservation
from quivers.dsl.ast_nodes import CallStep, LetStep, ProgramDecl, SampleStep
from quivers.dsl.modules.interpret import FlatProgram
from quivers.qiec.types import (
    BOOL,
    COMPLEX,
    INT,
    REAL,
    IndexVariable,
    TypeExpr,
    fin_extent,
    render_static,
)

__all__: list[str] = []

type _Role = Literal["draw", "block", "datum"]
"""How a name is bound: by a step that samples it, by one that marginalizes it
over its block, or as a value the program is given."""

_ROLES: dict[str, _Role] = {
    "sample_step": "draw",
    "marginalize_step": "block",
    "observe_step": "datum",
}
"""The steps that name a draw, and how each binds the name."""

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


def step_bindings(view: SchemaView, vid: str) -> set[str]:
    """Read the names bound by one program step.

    Parameters
    ----------
    view : SchemaView
        The file being migrated.
    vid : str
        A step in that file.

    Returns
    -------
    set[str]
        The names introduced by the step.
    """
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
        The names the drawing steps bind, each converted once and declared
        at most once in a header, the arguments of those steps, each bound
        at an element once, the arguments of calls in computations,
        the results of those calls, and the parameters of the programs.
    """
    return (
        sum(
            2 * len(step_bindings(view, step)) + len(view.fields(step, "args"))
            for step in _steps(view)
            if view.kind(step) in _ROLES or view.kind(step) == "call_step"
        )
        + sum(
            len(view.fields(vertex.id, "params"))
            for vertex in view.schema.vertices
            if view.kind(vertex.id) == "program_decl"
        )
        + sum(
            1 + len(view.fields(vertex.id, "arguments"))
            for vertex in view.schema.vertices
            if view.kind(vertex.id) == "qiec_call_computation"
        )
    )


class _Binding(ValueModel):
    """A name whose value has another type at the target.

    Parameters
    ----------
    program : str
        The program declaration's vertex.
    name : str
        The name, as the source writes it.
    step : str or None
        The step that binds it, or ``None`` for a domain parameter.
    role : _Role
        How it is bound; a domain parameter is a datum.
    element : TypeExpr
        The type its values had at v0.97.0.
    read : TypeExpr
        The element type they have at the target.
    """

    program: str
    name: str
    step: str | None
    role: _Role
    element: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    read: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


def _is_class(element: TypeExpr, read: TypeExpr) -> bool:
    """Whether a value was the position of the element it now is."""
    return element == INT and read not in (REAL, COMPLEX)


def _released_value(binding: _Binding) -> tuple[str, str]:
    """How a name's value at v0.97.0 is written, and the suffix of its name.

    Parameters
    ----------
    binding : _Binding
        The name.

    Returns
    -------
    tuple[str, str]
        The expression, and what the value is.

    Raises
    ------
    MigrationError
        If the family's samples are neither integers nor truth values, which
        no conversion the compiler reports reads at another type.
    """
    if binding.element == INT:
        counted = not _is_class(binding.element, binding.read)
        return f"int({binding.name})", "count" if counted else "position"
    if binding.element == BOOL:
        return f"{binding.name} == 1", "truth"
    raise MigrationError(
        f"the compiler reads `{binding.name}` at `{render_static(binding.read)}` from "
        "values of a type with no released reading here"
    )


def _returned_note(binder: str, conversion: str, element: TypeExpr) -> str:
    """What a program that returns a count or truth value now returns.

    Parameters
    ----------
    binder : str
        The returned name.
    conversion : str
        The expression whose value is the one v0.97.0 returned.
    element : TypeExpr
        The type the name's values had at v0.97.0.

    Returns
    -------
    str
        The note's message.
    """
    if element == BOOL:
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


def _inconsistent_class_count(
    view: SchemaView, context: FileContext, checked: CheckedFile
) -> list[Edit]:
    """Keep the class count v0.97.0 inferred from the Categorical argument."""
    if (
        checked.failure_code != "qiec-program"
        or checked.failure is None
        or "'Categorical' draws one of " not in checked.failure
        or "which names them, has" not in checked.failure
        or checked.failure_file is None
        or Path(checked.failure_file).resolve() != Path(context.path).resolve()
    ):
        return []
    for step in _steps(view):
        if view.kind(step) != "marginalize_step":
            continue
        line, col = line_column(view.source, view.span(step)[0])
        if (line, col) != (checked.failure_line, checked.failure_column + 1):
            continue
        var, index = view.field(step, "var"), view.field(step, "index")
        if var is None or index is None:
            continue
        start, end = view.span(var)[1], view.span(index)[1]
        if view.source[start : view.span(index)[0]].strip() != b":":
            continue
        reason = (
            f"removed `{view.text(index)}` from `{view.text(var)}`. "
            "v0.97.0 used the number of Categorical weights, which differs "
            "from the number of elements in this annotation"
        )
        return [Edit(start=start, end=end, replacement="", note=reason)]
    return []


def _open_vector_index(
    view: SchemaView,
    parents: dict[str, str],
    observed: dict[int, list[SelectionObservation]],
    use: str,
) -> bool:
    """Whether every elaboration used this index for the sole open axis."""
    value = parents[use]
    if view.kind(value) != "let_var":
        return False
    selected = parents[value]
    if view.kind(selected) != "let_index" or view.fields(selected, "indices") != [
        value
    ]:
        return False
    readings = observed.get(view.span(selected)[0])
    # A draw argument can carry the step's location. Only associate it
    # with that step's observation if the selection is unambiguous.
    if not readings:
        step = selected
        while step in parents and view.kind(step) not in _BINDING_FIELDS:
            step = parents[step]
        if [v for v in _subtree(view, step) if view.kind(v) == "let_index"] != [
            selected
        ]:
            return False
        readings = observed.get(view.span(step)[0])
    return bool(readings) and all(
        len(item.dimensions) == len(item.indices) == 1
        and isinstance(item.dimensions[0], IndexVariable)
        and item.indices[0].position == 0
        for item in readings or ()
    )


def released_values(view: SchemaView, context: FileContext) -> list[Edit]:
    """Bind the released value of each name whose type changed, and read that.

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
        For each such name and read of it: a ``let`` where the name's scope
        begins, and the new name at each read; the element type in a header
        that declares an observed class an ``Int``; and a ``let`` before each
        step that runs a program at an integer.

    Raises
    ------
    MigrationError
        If the compiler's report does not match the source, or one datum is
        observed at two types.
    """
    checked = context.unit.checked(context.path)
    # Casting a cell's index to Int would erase the extent mismatch that
    # the chain-entry collector refuses. Keep it visible through the last
    # round even when another feature still edits the file.
    if checked.failure_code == "qiec-chain-entry":
        return []
    if changes := _inconsistent_class_count(view, context, checked):
        return changes
    observed = selections(view, checked)
    parents = {edge.tgt: edge.src for edge in view.schema.edges}
    returns = _class_returns(context, checked)
    runs = _runs(view, context) if returns else {}
    bindings = _bindings(view, checked, parents, runs, returns)
    entered = _entered(view, context, checked)
    taken = {
        view.text(vertex.id)
        for vertex in view.schema.vertices
        if view.kind(vertex.id) == "identifier"
    }
    written: dict[int, list[str]] = {}
    edits = _converted_calls(view, parents, runs, returns, taken, written)
    if not bindings and not entered and not edits:
        return []
    renamed: set[str] = set()
    for binding in bindings:
        held = _refused_let(view, parents, checked, binding)
        if held is not None:
            edits.extend(_converted_let(view, context, parents, binding, held, taken))
            continue
        conversion, meaning = _released_value(binding)
        edits.extend(_declared(view, context, binding))
        uses = _uses(view, parents, binding)
        returned = [use for use in uses if _is_returned(view, parents, use)]
        if (
            binding.role == "datum" or _is_class(binding.element, binding.read)
        ) and not _fits(view, checked, binding):
            returned = []
        elif not _is_class(binding.element, binding.read):
            for use in returned:
                line, column = line_column(view.source, view.span(use)[0])
                context.note(
                    line,
                    column,
                    _returned_note(binding.name, conversion, binding.element),
                )
        reads = [
            use
            for use in uses
            if use not in returned
            and not _is_conversion(view, parents, use, conversion)
            and not (
                # An open weight vector can determine a latent's extent.
                # A named class has its own extent, so its old positional
                # read must stay independent of the table's host axis.
                _is_class(binding.element, binding.read)
                and isinstance(fin_extent(binding.read), IndexVariable)
                and _open_vector_index(view, parents, observed, use)
            )
        ]
        if not reads:
            continue
        renamed.update(reads)
        place, before = _placed(view, parents, binding, reads)
        name = _holding(view, uses, parents, conversion)
        if name is None:
            name = _fresh(f"{binding.name}_{meaning}", taken)
            _write(view, written, place, before, f"let {name} = {conversion}")
        edits.extend(replace_span(view, use, name) for use in reads)
    for argument, step, type_ in entered:
        within = set(_subtree(view, argument))
        if within & renamed or (
            view.kind(step) != "qiec_call_computation"
            and _is_element(view, parents, argument, step)
        ):
            continue
        line, _ = line_column(view.source, view.span(step)[0])
        element = context.unit.spelled(context.path, line, render_static(type_))
        if element is None:
            raise MigrationError(
                f"line {line}: this step runs a program at an element of "
                f"`{render_static(type_)}`, for which the file has no name"
            )
        text = view.text(argument)
        if view.kind(step) == "qiec_call_computation":
            edits.append(replace_span(view, argument, f"from_int[{element}]({text})"))
            continue
        stem = (
            "observed"
            if view.kind(argument) == "let_literal"
            else text.partition("[")[0]
        )
        name = _fresh(f"{stem}_element", taken)
        _write(view, written, step, True, f"let {name} = from_int[{element}]({text})")
        edits.append(replace_span(view, argument, name))
    edits.extend(
        insert_at(place, "".join(lines)) for place, lines in sorted(written.items())
    )
    return edits


def _bindings(
    view: SchemaView,
    checked: CheckedFile,
    parents: dict[str, str],
    runs: dict[str, str],
    returns: dict[str, tuple[TypeExpr | None, ...]],
) -> list[_Binding]:
    """The names of a file whose values have another type at the target.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    checked : CheckedFile
        The target compiler's report.
    parents : dict[str, str]
        Each vertex's parent.
    runs : dict[str, str]
        What each step runs (`_runs`).
    returns : dict[str, tuple[TypeExpr | None, ...]]
        The classes programs return (`_class_returns`).

    Returns
    -------
    list[_Binding]
        The names, in the order of what binds them.

    Raises
    ------
    MigrationError
        If the report does not match the source, or one datum is observed at
        two types.
    """
    found: dict[tuple[str, str], _Binding] = {}
    reported: dict[tuple[str, str, str], _Binding] = {}

    def add(key: str, program: str, binder: str, binding: _Binding) -> None:
        """Keep a name's first reading, and hold each reported name to one type.

        A step of a program with a static parameter is reported again, at the
        parameter's value, for each program that draws it in place.
        """
        found.setdefault((key, binding.name), binding)
        first = reported.setdefault((key, program, binder), binding)
        # A cell can score its own input using an open emission table.
        # Its domain fixes the input type. The inferred table width is
        # not a second declaration of the datum.
        if (
            first.step is None
            and binding.step is not None
            and binding.role == "datum"
            and checked.failure is None
            and isinstance(fin_extent(binding.read), IndexVariable)
        ):
            return
        if first.read != binding.read:
            line, column = line_column(view.source, view.span(binding.step or key)[0])
            if binding.role != "datum":
                raise MigrationError(
                    f"line {line}, column {column}: `{binding.name}` is a list of "
                    f"draws, one an element of `{render_static(first.read)}` and one "
                    f"of `{render_static(binding.read)}`, and the entries of a list "
                    "share one type; draw each branch in a step of its own"
                )
            raise MigrationError(
                f"line {line}, column {column}: `{binding.name}` is observed here as an "
                f"element of `{render_static(binding.read)}` and in an earlier step as "
                f"one of `{render_static(first.read)}`; a datum has one type, so give "
                "one of the steps a datum of its own"
            )

    for item in checked.element_parameters:
        # A composite scan's generated step binds private names such as
        # h$x_t at the apply site. Only the original cell and the caller
        # have source binders to rewrite.
        if not item.line or "$" in item.name:
            continue
        program = _declared_at(view, item)
        add(
            program,
            item.program,
            item.name,
            _Binding(
                program=program,
                name=item.name,
                step=None,
                role="datum",
                element=INT,
                read=item.type,
            ),
        )
    for draw in checked.codomain_draws:
        at = _drawn_at(view, draw) if draw.line else None
        places = [] if at is None else [at]
        held = _held_by(view, draw, parents)
        if held is not None and held not in places:
            places.append(held)
        for step, name in places:
            program = _program(view, parents, step)
            role = _ROLES[view.kind(step)]
            add(
                program if role == "datum" else step,
                draw.program,
                draw.binder,
                _Binding(
                    program=program,
                    name=name,
                    step=step,
                    role=role,
                    element=draw.element,
                    read=draw.read,
                ),
            )
    for step in _steps(view):
        for name, element in zip(
            _bound_names(view, step), returns.get(runs.get(step, ""), ()), strict=False
        ):
            if element is not None:
                found.setdefault(
                    (step, name),
                    _Binding(
                        program=_program(view, parents, step),
                        name=name,
                        step=step,
                        role="draw",
                        element=INT,
                        read=element,
                    ),
                )
    return sorted(
        found.values(),
        key=lambda item: (view.span(item.step or item.program), item.name),
    )


def _bound_names(view: SchemaView, step: str) -> tuple[str, ...]:
    """The names a step binds, in the order it writes them."""
    names = step_bindings(view, step)
    written = [
        view.text(vid)
        for field in _BINDING_FIELDS.get(view.kind(step), ())
        for item in view.fields(step, field)
        for vid in sorted(_subtree(view, item), key=view.span)
        if view.kind(vid) == "identifier" and view.text(vid) in names
    ]
    return tuple(dict.fromkeys(written))


def _runs(view: SchemaView, context: FileContext) -> dict[str, str]:
    """The program or computation each step and call of a file runs.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    context : FileContext
        The file's place in the unit.

    Returns
    -------
    dict[str, str]
        By the vertex of a drawing step, a calling step or a call, the flat
        name of what it runs.
    """
    referents = context.unit.referents(context.path)
    found: dict[str, str] = {}
    for vertex in view.schema.vertices:
        kind = view.kind(vertex.id)
        if kind == "sample_step":
            named = view.field(vertex.id, "morphism")
        elif kind == "qiec_call_computation":
            named = view.field(vertex.id, "callee")
        elif kind == "call_step":
            call = view.field(vertex.id, "call")
            named = None if call is None else view.field(call, "callee")
        else:
            continue
        if named is not None and view.span(named)[0] in referents:
            found[vertex.id] = referents[view.span(named)[0]]
    return found


def _undecided(
    unit: MigrationUnit, flat: FlatProgram, programs: Mapping[str, ProgramDecl]
) -> set[str]:
    """The programs whose return a later round may still write as an integer.

    The check of the file that declares a program compares its return with its
    codomain, so that file's report decides, whichever file calls the program.
    A refused codomain is reported in place of any error met after it, so
    while one is refused the report decides no later program of the file.
    An earlier one it does decide, since the check went on past it.

    Parameters
    ----------
    unit : MigrationUnit
        The files migrated together.
    flat : FlatProgram
        The program of the calling file.
    programs : Mapping[str, ProgramDecl]
        Programs of it that return a class, by flat name.

    Returns
    -------
    set[str]
        Those whose codomain, or that of a program before them in their file,
        does not hold what is returned there, and those the check of their
        file is refused inside, whose return it has not compared. A program
        of a file outside the unit is never one.
    """
    starts: dict[str, set[int]] = defaultdict(set)
    for module in (flat.checking, flat.module):
        for item in () if module is None else module.statements:
            place = flat.source_map.locate(item.line, item.col)
            if place is not None:
                starts[place.file].add(place.line)
    found: set[str] = set()
    for name, program in programs.items():
        place = flat.source_map.locate(program.line, program.col)
        path = (
            None
            if place is None
            else next(
                (item.path for item in unit.files if _same_file(place.file, item.path)),
                None,
            )
        )
        if place is None or path is None:
            continue
        checked = unit.checked(path)
        refused_in = max(
            (line for line in starts[place.file] if line <= checked.failure_line),
            default=0,
        )
        if any(
            not factor.fits and factor.program_line <= place.line
            for factor in checked.codomains
        ) or (checked.failure_file == path and refused_in == place.line):
            found.add(name)
    return found


def _class_returns(
    context: FileContext, checked: CheckedFile
) -> dict[str, tuple[TypeExpr | None, ...]]:
    """The class each value a program returns is an element of.

    A returned name is an element when the compiler reports the draw or the
    domain parameter it names as one, or when it holds the result of a
    program that returns one.

    Parameters
    ----------
    context : FileContext
        The file's place in the unit.
    checked : CheckedFile
        The target compiler's report.

    Returns
    -------
    dict[str, tuple[TypeExpr | None, ...]]
        For each program that returns a class, by its flat name, the type of
        each value it returns, ``None`` for one that is no class. A program
        whose return may still be written as an integer is left out
        (`_undecided`).
    """
    elements: dict[tuple[str, str], TypeExpr] = {
        (item.program, item.name): item.type for item in checked.element_parameters
    }
    elements.update(
        ((draw.program, draw.binder), draw.read)
        for draw in checked.codomain_draws
        if _is_class(draw.element, draw.read)
    )
    if not elements:
        return {}
    flat = context.unit.flat_program(context.path)
    programs = {
        item.name: item
        for module in (flat.checking, flat.module)
        if module is not None
        for item in module.statements
        if isinstance(item, ProgramDecl)
    }
    found: dict[str, tuple[TypeExpr | None, ...]] = {}

    def held(program: ProgramDecl, name: str) -> TypeExpr | None:
        """The class a returned name of a program holds an element of."""
        for step in reversed(program.draws):
            if isinstance(step, LetStep) and step.name == name:
                return None
            if isinstance(step, SampleStep) and name in step.vars:
                values = returned(step.morphism)
                place = step.vars.index(name)
            elif isinstance(step, CallStep) and step.name == name:
                values, place = returned(step.call.callee), 0
            else:
                continue
            if len(values) > place:
                return values[place]
            break
        return elements.get((program.name, name))

    def returned(name: str) -> tuple[TypeExpr | None, ...]:
        """The classes of a program's values, empty for anything else."""
        if name not in found:
            found[name] = ()
            program = programs.get(name)
            if program is not None:
                found[name] = tuple(held(program, item) for item in program.return_vars)
        return found[name]

    for name in programs:
        returned(name)
    returning = {
        name: programs[name]
        for name, values in found.items()
        if any(item is not None for item in values)
    }
    undecided = _undecided(context.unit, flat, returning)
    return {
        name: values
        for name, values in found.items()
        if name in returning and name not in undecided
    }


def _converted_calls(
    view: SchemaView,
    parents: dict[str, str],
    runs: dict[str, str],
    returns: dict[str, tuple[TypeExpr | None, ...]],
    taken: set[str],
    written: dict[int, list[str]],
) -> list[Edit]:
    """Read the class a computation's call returns as its position.

    A call stands where a computation binds its result, where the result is
    dropped, or last, where its result is the computation's.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    parents : dict[str, str]
        Each vertex's parent.
    runs : dict[str, str]
        What each call runs (`_runs`).
    returns : dict[str, tuple[TypeExpr | None, ...]]
        The classes programs return (`_class_returns`).
    taken : set[str]
        The names the file uses, extended here.
    written : dict[int, list[str]]
        The text to insert at each byte, extended here.

    Returns
    -------
    list[Edit]
        The names the results are bound to.
    """
    edits: list[Edit] = []
    for call in sorted(runs, key=view.span):
        values = returns.get(runs[call], ())
        parent = parents[call]
        if (
            view.kind(call) != "qiec_call_computation"
            or not values
            or view.kind(parent) == "call_step"
        ):
            continue
        callee = view.field(call, "callee")
        assert callee is not None
        stem = view.text(callee).rpartition(".")[2]
        if view.field(parent, "first") != call:
            name = _fresh(f"{stem}_class", taken)
            edits.append(insert_at(view.span(call)[0], f"let {name} <- "))
            _write(view, written, call, False, f"return {_positions(name, values)}")
            continue
        if view.kind(parent) != "qiec_bind_computation":
            continue
        binder, rest = view.field(parent, "binder"), view.field(parent, "then")
        assert binder is not None and rest is not None
        if _reads_positions(view, binder, rest, values):
            continue
        name = _fresh(f"{stem}_class", taken)
        edits.append(replace_span(view, binder, name))
        _write(
            view,
            written,
            rest,
            True,
            f"let {view.text(binder)} = {_positions(name, values)}",
        )
    return edits


def _positions(name: str, values: tuple[TypeExpr | None, ...]) -> str:
    """The value v0.97.0 gave a call, read from the name of its result."""
    if len(values) == 1:
        return f"int({name})"
    parts = (
        f"{name}[{place}]" if element is None else f"int({name}[{place}])"
        for place, element in enumerate(values)
    )
    return f"({', '.join(parts)})"


def _reads_positions(
    view: SchemaView, binder: str, rest: str, values: tuple[TypeExpr | None, ...]
) -> bool:
    """Whether the step after a call is the only one that reads its result.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    binder : str
        What the call's result is bound to.
    rest : str
        The computation after the call.
    values : tuple[TypeExpr | None, ...]
        The classes the call returns.

    Returns
    -------
    bool
        Whether that step reads the positions, and nothing else reads the
        elements.
    """
    name = view.text(binder)
    value = view.field(rest, "value")
    if value is None or view.text(value) != _positions(name, values):
        return False

    def reads(vid: str) -> int:
        """The identifiers below a vertex that are the name."""
        return sum(
            view.kind(item) == "identifier" and view.text(item) == name
            for item in _subtree(view, vid)
        )

    return reads(rest) == reads(value)


def _declared_name(view: SchemaView, program: str) -> str:
    """The name a program declaration gives the program.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    program : str
        The declaration.

    Returns
    -------
    str
        The name.
    """
    name = view.field(program, "name")
    assert name is not None
    return view.text(name)


def _declared_at(view: SchemaView, item: LocatedElementParameter) -> str:
    """The program declaration that has a reported domain parameter.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    item : LocatedElementParameter
        The parameter the compiler reports.

    Returns
    -------
    str
        The declaration.

    Raises
    ------
    MigrationError
        If no declaration at that line has the parameter.
    """
    for vertex in view.schema.vertices:
        if view.kind(vertex.id) != "program_decl":
            continue
        names = [view.text(name) for name in view.fields(vertex.id, "params")]
        header = view.field(vertex.id, "name")
        # A scan binds the lowercased domain name implicitly if the
        # program omits the parameter list. The elaborator reports that
        # binding at the program's own declaration.
        if (
            header is not None
            and declaration_line(view, vertex.id) == item.line
            and (
                item.name in names or (not names and view.text(header) == item.program)
            )
        ):
            return vertex.id
    raise MigrationError(
        f"line {item.line}: the compiler reports the domain parameter `{item.name}` "
        "here, and the source has no program with it"
    )


def _declared(view: SchemaView, context: FileContext, binding: _Binding) -> list[Edit]:
    """Declare an observed class at its type where a header says ``Int``.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    context : FileContext
        The file's place in the unit.
    binding : _Binding
        The name.

    Returns
    -------
    list[Edit]
        The element type in place of ``Int``, or nothing for a name no
        header declares, or one it declares at another type.

    Raises
    ------
    MigrationError
        If the file has no name for the type.
    """
    parameter = _parameter(view, binding)
    if parameter is None or not _is_class(binding.element, binding.read):
        return []
    type_ = view.field(parameter, "type")
    assert type_ is not None
    text = view.text(type_)
    if text != "Int" and not text.startswith("Int["):
        return []
    start = view.span(type_)[0]
    line, column = line_column(view.source, start)
    element = context.unit.spelled(context.path, line, render_static(binding.read))
    if element is None:
        raise MigrationError(
            f"line {line}, column {column}: `{binding.name}` is observed as an element "
            f"of `{render_static(binding.read)}`, for which the file has no name"
        )
    if text != "Int" and " " in element:
        element = f"({element})"
    return [
        Edit(
            start=start,
            end=start + len("Int"),
            replacement=element,
            note=_outside_note(binding.name, element),
        )
    ]


def _outside_note(name: str, element: str) -> str:
    """What becomes of an observed integer that is no class.

    Parameters
    ----------
    name : str
        The observed name.
    element : str
        The finite type it is read at.

    Returns
    -------
    str
        The note's message.
    """
    return (
        f"`{name}` is read as an element of `{element}`, so an integer outside it is "
        "refused as the program runs; v0.97.0 gave it the log density `-inf`"
    )


def static_draws(_view: SchemaView, context: FileContext) -> list[Edit]:
    """Refuse a draw that lists fewer static arguments than its program takes.

    v0.97.0 held a draw to the static parameters its program declares, so the
    one it does not list is a number of classes the hop gave the program.

    Parameters
    ----------
    _view : SchemaView
        The target revision's parse of the migrated file, which the refusal's
        place makes unneeded.
    context : FileContext
        The file's place in the unit.

    Returns
    -------
    list[Edit]
        Nothing.

    Raises
    ------
    MigrationError
        If the check is refused at such a draw; located at the draw.
    """
    checked = context.unit.checked(context.path)
    if (
        checked.failure is None
        or checked.failure_code != "qiec-program"
        or "static argument(s); the static application supplies" not in checked.failure
        or checked.failure_file is None
        or Path(checked.failure_file).resolve() != Path(context.path).resolve()
    ):
        return []
    raise MigrationError(
        f"line {checked.failure_line}, column {checked.failure_column + 1}: this "
        "step draws a program that observes a class whose number it does not name, "
        "and the program now takes that number as its last static parameter: "
        f"{checked.failure}; list the number of classes after the step's other "
        "static arguments"
    )


def _refused_let(
    view: SchemaView, parents: dict[str, str], checked: CheckedFile, binding: _Binding
) -> str | None:
    """The ``let`` that binds an observed class to an integer.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    parents : dict[str, str]
        Each vertex's parent.
    checked : CheckedFile
        The target compiler's report.
    binding : _Binding
        The name.

    Returns
    -------
    str | None
        The last ``let`` of the name whose scope holds the step that observes
        it, when the check is refused at that step because the name holds an
        integer; None otherwise.
    """
    step = binding.step
    if (
        step is None
        or view.kind(step) != "observe_step"
        or not _is_class(binding.element, binding.read)
        or checked.failure is None
        or checked.failure_code != "qiec-program"
        or f"program input '{binding.name}' is read as " not in checked.failure
        or " here but as Int elsewhere" not in checked.failure
        or line_column(view.source, view.span(step)[0])
        != (checked.failure_line, checked.failure_column + 1)
    ):
        return None
    start = view.span(step)[0]
    lets = [
        vid
        for vid in _steps(view)
        if view.kind(vid) == "let_step"
        and binding.name in step_bindings(view, vid)
        and view.span(vid)[1] <= start
        and _is_within(view, step, parents[vid])
        and _is_within(view, vid, binding.program)
    ]
    return lets[-1] if lets else None


def _converted_let(
    view: SchemaView,
    context: FileContext,
    parents: dict[str, str],
    binding: _Binding,
    held: str,
    taken: set[str],
) -> list[Edit]:
    """Bind an observed class to the element at the integer its ``let`` holds.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    context : FileContext
        The file's place in the unit.
    parents : dict[str, str]
        Each vertex's parent.
    binding : _Binding
        The name.
    held : str
        The ``let`` that binds it.
    taken : set[str]
        The names the file uses, extended here.

    Returns
    -------
    list[Edit]
        The conversion of the bound value, or, when something else reads the
        name, the integer's ``let`` and those reads under a name of their own
        and the element's ``let`` after it; and the static parameter the
        element's type names, when the program has no name for it.

    Raises
    ------
    MigrationError
        If the file has no name for the type.
    """
    value = view.field(held, "value")
    assert value is not None
    line, column = line_column(view.source, view.span(held)[0])
    edits: list[Edit] = []
    element = _element_of(view, context, binding, line)
    if element is None and fin_extent(binding.read) is not None:
        size = _fresh("K", _names_in(view, binding.program))
        element = f"Fin {size}"
        note = (
            f"`{_declared_name(view, binding.program)}` takes the number of classes "
            f"`{binding.name}` is one of as a static parameter `{size}`, which "
            "scans and calls infer; a draw of it that lists its static arguments "
            "lists this one after them"
        )
        edits.append(_static_parameter(view, binding.program, size).with_(note=note))
    if element is None:
        raise MigrationError(
            f"line {line}, column {column}: `{binding.name}` is observed as an element "
            f"of `{render_static(binding.read)}`, for which the file has no name"
        )
    note = _outside_note(binding.name, element)
    stated = view.field(held, "type")
    reads = _uses(view, parents, binding.with_(step=held))
    if reads:
        # The integer keeps its own `let`, and the element follows it.
        bound = view.field(held, "name")
        assert bound is not None
        name = _fresh(f"{binding.name}_position", taken)
        edits.extend(replace_span(view, use, name) for use in (bound, *reads))
        written: dict[int, list[str]] = {}
        _write(
            view,
            written,
            held,
            False,
            f"let {binding.name} = from_int[{element}]({name})",
        )
        edits.extend(
            insert_at(place, "".join(new)).with_(note=note)
            for place, new in written.items()
        )
        return edits
    if stated is not None:
        edits.append(replace_span(view, stated, element))
    start, end = view.span(value)
    edits.append(insert_at(start, f"from_int[{element}](").with_(note=note))
    edits.append(insert_at(end, ")"))
    return edits


def _element_of(
    view: SchemaView, context: FileContext, binding: _Binding, line: int
) -> str | None:
    """The type of an observed class as its program writes it.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    context : FileContext
        The file's place in the unit.
    binding : _Binding
        The name.
    line : int
        A 1-based line of the program.

    Returns
    -------
    str | None
        The type; None when nothing in scope names it, as when its size is a
        variable of an instance of the program and not of the program.
    """
    extent = fin_extent(binding.read)
    # A variable of a program that runs this one in place has a name no source
    # writes, so a name the binders bind is this program's own.
    if isinstance(extent, IndexVariable) and extent.name not in _static_names(
        view, binding.program
    ):
        return None
    return context.unit.spelled(context.path, line, render_static(binding.read))


def _static_names(view: SchemaView, program: str) -> set[str]:
    """The names a program's static binders bind.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    program : str
        The program declaration.

    Returns
    -------
    set[str]
        The names.
    """
    return {
        view.text(name)
        for binder in view.fields(program, "binders")
        for name in view.fields(binder, "name")
    }


def _names_in(view: SchemaView, program: str) -> set[str]:
    """The names a new static parameter of a program could capture.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    program : str
        The program declaration.

    Returns
    -------
    set[str]
        Every identifier the declaration writes.
    """
    return {
        view.text(vid)
        for vid in _subtree(view, program)
        if view.kind(vid) == "identifier"
    }


def _static_parameter(view: SchemaView, program: str, name: str) -> Edit:
    """Give a program one more static parameter, its last.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    program : str
        The program declaration.
    name : str
        The parameter, a natural number.

    Returns
    -------
    Edit
        The binder's insertion.
    """
    binders = view.fields(program, "binders")
    if binders:
        last = max(view.span(binder)[1] for binder in binders)
        return insert_at(last, f", {name} : Nat")
    header = view.field(program, "name")
    assert header is not None
    return insert_at(view.span(header)[1], f"[{name} : Nat]")


def _parameter(view: SchemaView, binding: _Binding) -> str | None:
    """The header's declaration of a datum, or ``None``."""
    if binding.role != "datum":
        return None
    for parameter in view.fields(binding.program, "parameters"):
        name = view.field(parameter, "name")
        if name is not None and view.text(name) == binding.name:
            return parameter
    return None


def _fits(view: SchemaView, checked: CheckedFile, binding: _Binding) -> bool:
    """Whether the program's codomain takes a returned datum as it stands.

    An element of ``Fin K`` is the integer v0.97.0 returned, so it stays
    unless the codomain has another number of elements. An element of a
    declared type is no integer, so it stays only at that type.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    checked : CheckedFile
        The target compiler's report.
    binding : _Binding
        The datum.

    Returns
    -------
    bool
        Whether the name is returned as it is; a program the check did not
        reach the return of keeps it until a later round does.
    """
    start, end = view.span(binding.program)
    first, last = (line_column(view.source, place)[0] for place in (start, end))
    compared = [
        factor.fits
        for factor in checked.codomains
        if first <= factor.program_line <= last
        and binding.name in factor.returned.split(", ")
    ]
    if compared:
        return all(compared)
    return fin_extent(binding.read) is not None or checked.failure is not None


def _first_step(view: SchemaView, program: str) -> str:
    """The step a program begins with, its ``return`` if it has no other."""
    steps = [vid for vid in _steps(view) if _is_within(view, vid, program)]
    return steps[0]


def _is_within(view: SchemaView, vid: str, holder: str) -> bool:
    """Whether a vertex lies in the bytes of another."""
    start, end = view.span(holder)
    return start <= view.span(vid)[0] < end


def _placed(
    view: SchemaView, parents: dict[str, str], binding: _Binding, reads: list[str]
) -> tuple[str, bool]:
    """The step beside which a name's released value is bound.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    parents : dict[str, str]
        Each vertex's parent.
    binding : _Binding
        The name.
    reads : list[str]
        Its reads, in document order.

    Returns
    -------
    tuple[str, bool]
        The step, and whether the ``let`` stands before it.
    """
    step = binding.step
    if step is not None and binding.role == "block":
        return view.fields(step, "scope")[0], True
    if step is not None and binding.role == "draw":
        return step, False
    first = _first_step(view, binding.program), True
    if step is None:
        return first
    # A composite supplies no data, and the step draws the value there, so the
    # `let` follows the step unless a read precedes it. A datum observed in a
    # block and read after it is bound after the block.
    while True:
        start, end = view.span(step)
        holder = parents[step]
        limit = view.span(holder)[1]
        if all(end <= view.span(read)[0] < limit for read in reads):
            return step, False
        if view.kind(holder) != "marginalize_step":
            return first
        step = holder


def _write(
    view: SchemaView, written: dict[int, list[str]], step: str, before: bool, text: str
) -> None:
    """Add a step beside another, at its indentation.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    written : dict[int, list[str]]
        The text to insert at each byte, extended here.
    step : str
        The step.
    before : bool
        Whether the new one stands before it.
    text : str
        The new step.
    """
    start, end = view.span(step)
    margin = view.source.rfind(b"\n", 0, start) + 1
    indent = view.source[margin:start].decode("utf-8")
    if before:
        written.setdefault(margin, []).append(f"{indent}{text}\n")
        return
    last = start + len(view.source[start:end].rstrip())
    line_end = view.source.find(b"\n", last)
    place = len(view.source) if line_end < 0 else line_end
    written.setdefault(place, []).append(f"\n{indent}{text}")


def _holding(
    view: SchemaView, uses: list[str], parents: dict[str, str], conversion: str
) -> str | None:
    """The name a ``let`` in scope already gives the released value, if one does."""
    for use in uses:
        if _is_conversion(view, parents, use, conversion):
            current = use
            while view.kind(current) != "let_step":
                current = parents[current]
            name = view.field(current, "name")
            return None if name is None else view.text(name)
    return None


def _entered(
    view: SchemaView, context: FileContext, checked: CheckedFile
) -> list[tuple[str, str, TypeExpr]]:
    """The arguments at which a file runs programs that observe a class.

    The header declares the observed datum. A program step passes the
    datum by name. A computation can pass an expression, whose required
    type the checker reports after instantiating the callee.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    context : FileContext
        The file's place in the unit.
    checked : CheckedFile
        The target compiler's report.

    Returns
    -------
    list[tuple[str, str, TypeExpr]]
        Each observed argument, its step or computation call, and the type of
        the parameter that takes it.
    """
    observed = {
        (draw.program, draw.binder): draw.read
        for draw in checked.codomain_draws
        if draw.kind == "observe" and _is_class(draw.element, draw.read)
    }
    if not observed and checked.position_argument is None:
        return []
    flat = context.unit.flat_program(context.path)
    declared = {
        item.name: tuple(parameter.name for parameter in item.value_parameters)
        for module in (flat.checking, flat.module)
        if module is not None
        for item in module.statements
        if isinstance(item, ProgramDecl)
    }
    referents = context.unit.referents(context.path)
    found: list[tuple[str, str, TypeExpr]] = []
    if checked.position_argument is not None:
        position, expected = checked.position_argument
        for call in _refused_calls(view, checked):
            callee = view.field(call, "callee")
            if callee is None:
                continue
            program = referents.get(view.span(callee)[0], "")
            parameters = declared.get(program, ())
            arguments = view.fields(call, "arguments")
            if position is None:
                # A scan with one implicit finite domain parameter takes
                # the sequence before its explicit arguments. from_int
                # acts pointwise on the sequence and preserves its length.
                domains = [
                    item.type
                    for item in checked.element_parameters
                    if item.program == program
                ]
                if (
                    program in declared
                    and len(arguments) == len(parameters) + 1
                    and domains == [expected]
                ):
                    found.append((arguments[0], call, expected))
            elif program in declared and position < len(arguments):
                # The values of the program's domain come first.
                slot = position - (len(arguments) - len(parameters))
                converted = view.text(arguments[position]).startswith("from_int[")
                if not converted and (
                    slot < 0 or (program, parameters[slot]) in observed
                ):
                    found.append((arguments[position], call, expected))
                    break
    for step in _steps(view):
        run = view.field(step, "morphism") if view.kind(step) in _ROLES else None
        if run is None:
            continue
        program = referents.get(view.span(run)[0], "")
        for name, argument in zip(
            declared.get(program, ()), view.fields(step, "args"), strict=False
        ):
            type_ = observed.get((program, name))
            if type_ is not None and view.kind(argument) in (
                "identifier",
                "bracket_index_arg",
                "let_index",
                "let_var",
                "let_literal",
            ):
                found.append((argument, step, type_))
    return found


def _refused_calls(view: SchemaView, checked: CheckedFile) -> list[str]:
    """The calls a refusal of a call's argument can be about.

    The kernel places the refusal at the computation it checks, which can hold
    the call: a handler's, or one whose earlier steps are `let` bindings.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    checked : CheckedFile
        The target compiler's report, whose check is refused.

    Returns
    -------
    list[str]
        The calls at or below the refused place whose callee the refusal names,
        in document order, which is the order the kernel checks them in.
    """
    location = (checked.failure_line, checked.failure_column + 1)
    calls: set[str] = set()
    for vertex in view.schema.vertices:
        if (
            not view.kind(vertex.id).startswith("qiec_")
            or line_column(view.source, view.span(vertex.id)[0]) != location
        ):
            continue
        for vid in _subtree(view, vertex.id):
            callee = (
                view.field(vid, "callee")
                if view.kind(vid) == "qiec_call_computation"
                else None
            )
            if callee is not None and f"'{view.text(callee)}'" in (
                checked.failure or ""
            ):
                calls.add(vid)
    return sorted(calls, key=view.span)


def _is_element(
    view: SchemaView, parents: dict[str, str], argument: str, step: str
) -> bool:
    """Whether an argument names a ``let`` that is an element by position."""
    program = _program(view, parents, step)
    return any(
        view.kind(vid) == "let_step"
        and view.span(program)[0] <= view.span(vid)[0] < view.span(step)[0]
        and view.text(argument) in step_bindings(view, vid)
        and view.text(vid).partition("=")[2].strip().startswith("from_int[")
        for vid in _steps(view)
    )


def _drawn_at(view: SchemaView, draw: LocatedCodomainDraw) -> tuple[str, str] | None:
    """The step a reported draw is made at, and the name the source binds it to.

    The step's place identifies it, and the source's own name is the one its
    reads are written with. The compiler renames the locals of a program it
    draws in place, so that ``x`` of a program drawn as ``z`` is reported as
    ``z$x``, or as ``z`` when the program returns it; it reports the program
    by itself too, with the draw under its own name. A step that draws a
    composite makes the draws of all its parts, and the source names the last
    part's value only.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    draw : LocatedCodomainDraw
        The draw the compiler reports.

    Returns
    -------
    tuple[str, str] | None
        The step, and the name it binds the draw to; ``None`` when the step
        does not name the draw, or the value is a list a ``let`` writes,
        whose entries are read by their own names.

    Raises
    ------
    MigrationError
        If the step binds several names and the draw is none of them.
    RuntimeError
        If no step starts at the reported place.
    """
    place = (draw.line, draw.column + 1)
    for vid in _steps(view):
        if line_column(view.source, view.span(vid)[0]) != place:
            continue
        if view.kind(vid) not in _ROLES:
            return None
        names = step_bindings(view, vid)
        written = draw.binder.rpartition("$")[2]
        if written in names:
            return vid, written
        if len(names) > 1:
            raise MigrationError(
                f"line {draw.line}, column {draw.column + 1}: this step binds "
                f"{', '.join(f'`{name}`' for name in sorted(names))} to the value of "
                "one draw, which has no parts to bind; bind one name and read its "
                "entries by position"
            )
        return None
    raise RuntimeError(
        f"line {draw.line}, column {draw.column + 1}: the draw `{draw.binder}` is "
        "reported where no step starts, and every draw is made by a step"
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
        if view.kind(step) not in _ROLES or draw.binder not in step_bindings(
            view, step
        ):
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


def _uses(view: SchemaView, parents: dict[str, str], binding: _Binding) -> list[str]:
    """The reads of a name in its scope.

    A read is a ``let_var``'s identifier, a bare identifier among a draw's
    arguments, or a returned name. The scope of a draw starts after its
    step, that of a marginalized name is its block, and that of a datum is
    the program. It ends at the next step that binds the name again, which
    an observation of a datum does not, and a datum a ``let`` binds is read
    from that ``let`` to the end of the block that holds it. A binding expression of the same
    name (a lambda parameter, a case binder, a factor variable, a tabulation
    or reduction binder) shadows it in its body.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    parents : dict[str, str]
        Each vertex's parent.
    binding : _Binding
        The name.

    Returns
    -------
    list[str]
        The identifiers that read it, in document order.
    """
    program, binder = binding.program, binding.name
    limit = view.span(program)[1]
    if binding.step is not None and view.kind(binding.step) == "let_step":
        end = view.span(binding.step)[1]
        limit = view.span(parents[binding.step])[1]
    elif binding.role == "datum":
        end = view.span(_first_step(view, program))[0]
    elif binding.role == "block":
        assert binding.step is not None
        end = view.span(view.fields(binding.step, "scope")[0])[0]
        limit = view.span(binding.step)[1]
    else:
        assert binding.step is not None
        end = view.span(binding.step)[1]
    for vid in _steps(view):
        if (
            end <= view.span(vid)[0] < limit
            and binder in step_bindings(view, vid)
            and (binding.role != "datum" or view.kind(vid) != "observe_step")
        ):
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
    if kind in _ROLES or kind == "family_call_arg":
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
    handles=(
        "qiec-program",
        "qiec-chain-entry",
    ),
    emits=("int", "from_int"),
    unit_collectors=(
        released_values,
        static_draws,
        refused_at(
            NewRefusal(
                kinds=("sample_step",),
                codes=("qiec-chain-entry",),
                exact=True,
                change="a chain runs its cell at the elements of the program's domain",
                remedy="give the program the domain its cell reads",
            )
        ),
    ),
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
