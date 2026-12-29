"""An argument the source release normalized is normalized in the source.

The release this hop reads divided some family arguments by their sum. The
``probs`` of ``Categorical``, ``Multinomial``, ``OneHotCategorical`` and
``RelaxedOneHotCategorical`` could be any nonnegative weights with a positive
sum, and ``MixtureNormal`` scored its ``weights`` divided by theirs. The
target requires those ``probs`` to be a point of the simplex, and reads the
``weights`` of a ``MixtureNormal`` as the masses of a measure, whose density
carries their sum: ``log_prob(MixtureNormal(weights=[1.0, 3.0], ...), x)`` is
larger by ``log(4)`` at the target.

The hop states the division at each such argument, whatever the argument is:

* A list of closed numbers is written divided by its sum, computed exactly:
  ``[1, 3]`` becomes ``[0.25, 0.75]`` and ``[1.0, 2.0]`` becomes
  ``[1.0 / 3.0, 2.0 / 3.0]``. Each innermost row of a nested list is one
  vector. A vector whose sum is one is kept.
* A value that is on the simplex by its construction is kept: a one-argument
  ``softmax`` or ``normalize``, a draw of a family over the simplex, a row of
  such a draw repeated over ``iid_over`` axes, a list of closed numbers whose
  sum is one, or a name all of whose bindings in the declaration are such
  values.
* Anything else is wrapped where it is used, ``normalize(value)``, which both
  releases define as the value divided by its sum along the last axis. The
  binding of the value, and every other use of it, keep the weights.

A scan whose cell sums its state out, ``scan(cell, init=start)``, draws the
state before the first position from the weights the applying step binds to
``start``, which the source release divided as it did ``probs``. The row binds
them divided before that step and gives the scan the new name:
``apply chain [start]`` becomes ``let start_shares = normalize(start)`` and
``apply chain [start = start_shares]``.

``MixtureNormal`` at the head of a draw step is kept, since a step divides a
measure by its mass at either revision. ``Mixture`` is kept everywhere: its
density carried the sum of its weights at both.

A morphism's initializer admits only literal arguments, and no arithmetic. A
vector whose shares have no decimal expansion is therefore written there as
``logits``, the logarithms of the weights relative to the largest, which name
the same law up to the rounding of the logarithm.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from fractions import Fraction

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
    insert_at,
    line_column,
    refusal,
    replace_span,
)
from quivers.cli.migrations._unit import FileContext
from quivers.dsl.ast_nodes import (
    DefineDecl,
    ExprIdent,
    ExprScan,
    Module,
)
from quivers.dsl.markov_chains import chain_cells

__all__: list[str] = []

NORMALIZED_ARGUMENTS: dict[str, str] = {
    "Categorical": "probs",
    "MixtureNormal": "weights",
    "Multinomial": "probs",
    "OneHotCategorical": "probs",
    "RelaxedOneHotCategorical": "probs",
}
"""The families whose argument the source release divided by its sum, with
the argument. The table states a fact of that release and is not read from the
current registry."""

_MEASURES = frozenset({"MixtureNormal"})
"""The families of the table that are measures at the target."""

_SIMPLEX_LAWS = frozenset(
    {
        "AdditiveLogRatioNormal",
        "Dirichlet",
        "LogisticNormal",
        "RelaxedOneHotCategorical",
    }
)
"""The families of the source release whose draws are points of a simplex."""

_ONTO_SIMPLEX = frozenset({"normalize", "softmax"})
"""The one-argument builtins whose value sums to one along its last axis."""

_STEPS = frozenset({"sample_step", "observe_step", "marginalize_step"})
_LISTS = frozenset({"let_list", "list_arg"})
_NAMED = frozenset({"let_named_argument", "named_draw_arg"})
_APPLICATIONS: dict[str, str] = {
    "family_call_arg": "family",
    "let_call": "func",
    "marginalize_step": "morphism",
    "morphism_init_family": "family",
    "observe_step": "morphism",
    "sample_step": "morphism",
}
"""Each rule that applies a family to arguments, with the field naming it."""

_READS: frozenset[tuple[str, str]] = frozenset(
    {
        ("bracket_index_arg", "name"),
        ("family_call_arg", "args"),
        ("family_call_arg", "family"),
        ("let_call", "func"),
        ("let_named_argument", "name"),
        ("let_var", "child_of"),
        ("list_arg", "child_of"),
        ("marginalize_step", "args"),
        ("marginalize_step", "morphism"),
        ("named_draw_arg", "parameter"),
        ("named_draw_arg", "value"),
        ("object_atom", "child_of"),
        ("observe_step", "args"),
        ("observe_step", "morphism"),
        ("option_entry", "key"),
        ("option_entry", "value"),
        ("return_step", "return"),
        ("return_tuple", "child_of"),
        ("sample_step", "args"),
        ("sample_step", "morphism"),
        ("sample_step", "operation"),
    }
)
"""The places in which an identifier binds no value: its parent's rule and
the field it fills. An identifier anywhere else is taken to bind its name."""


class _File(ValueModel):
    """The parse of one file, with each vertex's parent.

    Parameters
    ----------
    view : SchemaView
        The parse.
    parents : dict[str, tuple[str, str]]
        Each vertex's parent and the field it fills there.
    names : dict[str, tuple[str, ...]]
        The identifier vertices of each spelling.
    """

    view: SchemaView = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    parents: dict[str, tuple[str, str]] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    names: dict[str, tuple[str, ...]] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


def _read_file(view: SchemaView) -> _File:
    """Index a parse by parent and by identifier.

    Parameters
    ----------
    view : SchemaView
        The parse.

    Returns
    -------
    _File
        The indexed parse.
    """
    names: dict[str, list[str]] = {}
    for vertex in view.schema.vertices:
        if view.kind(vertex.id) == "identifier":
            names.setdefault(view.text(vertex.id), []).append(vertex.id)
    return _File(
        view=view,
        parents={edge.tgt: (edge.src, edge.kind) for edge in view.schema.edges},
        names={name: tuple(found) for name, found in names.items()},
    )


def _children(view: SchemaView, vid: str) -> list[str]:
    """A vertex's named children, in document order."""
    return sorted(view.outgoing_vids(vid), key=view.span)


def _scope(file: _File, vid: str) -> str:
    """The declaration whose bindings a vertex can read.

    Parameters
    ----------
    file : _File
        The file.
    vid : str
        A vertex.

    Returns
    -------
    str
        The innermost program or computation holding it, or its outermost
        ancestor below the file.
    """
    current = vid
    while (parent := file.parents.get(current)) is not None:
        if file.view.kind(current) in ("computation_decl", "program_decl"):
            return current
        if file.parents.get(parent[0]) is None:
            return current
        current = parent[0]
    return current


def _bindings(file: _File, scope: str, name: str) -> list[str]:
    """The places a name is bound, or may be, in one declaration.

    Parameters
    ----------
    file : _File
        The file.
    scope : str
        The declaration.
    name : str
        The name.

    Returns
    -------
    list[str]
        Every identifier of that spelling within the declaration that does
        not stand where a name is only read.
    """
    start, end = file.view.span(scope)
    found: list[str] = []
    for vid in file.names.get(name, ()):
        at, _end = file.view.span(vid)
        parent = file.parents.get(vid)
        if not start <= at < end or parent is None:
            continue
        if (file.view.kind(parent[0]), parent[1]) not in _READS:
            found.append(vid)
    return found


def _declared(file: _File, name: str) -> bool:
    """Whether a file gives a name a meaning of its own anywhere.

    Parameters
    ----------
    file : _File
        The file.
    name : str
        The name of a builtin.

    Returns
    -------
    bool
        Whether an identifier of that spelling stands where it may bind the
        name: a declaration, a parameter, a local or an import's list.
    """
    return any(
        (parent := file.parents.get(vid)) is not None
        and (file.view.kind(parent[0]), parent[1]) not in _READS
        for vid in file.names.get(name, ())
    )


def _repeated_axes(view: SchemaView, step: str) -> int:
    """The axes a draw's ``iid_over`` clause repeats it over, at least.

    Parameters
    ----------
    view : SchemaView
        The parse.
    step : str
        The draw step.

    Returns
    -------
    int
        The number of axes the clause names; zero without one.
    """
    options = view.field(step, "options")
    if options is None:
        return 0
    for entry in view.outgoing_vids(options):
        key, value = view.field(entry, "key"), view.field(entry, "value")
        if key is None or value is None or view.text(key) != "iid_over":
            continue
        return 1 if view.kind(value) == "identifier" else len(_children(view, value))
    return 0


def _bound_rows(file: _File, vid: str, pending: frozenset[str]) -> int | None:
    """The leading axes over which a binding holds simplex points.

    Parameters
    ----------
    file : _File
        The file.
    vid : str
        The bound identifier.
    pending : frozenset[str]
        The names whose bindings are being read.

    Returns
    -------
    int or None
        A number of leading axes the value is known to have before the axis
        that sums to one, or None if it is not known to be on the simplex.
    """
    view = file.view
    parent, role = file.parents[vid]
    kind = view.kind(parent)
    if kind == "let_step" and role == "name":
        value = view.field(parent, "value")
        return None if value is None else _simplex_rows(file, value, pending)
    if kind == "qiec_local_binding" and role == "name":
        # Only a binding of a value has this field: one of a computation, and a
        # parameter of a handler's clause, name none.
        binding = file.parents.get(parent)
        value = None if binding is None else view.field(binding[0], "value")
        return None if value is None else _simplex_rows(file, value, pending)
    if kind == "sample_step" and role == "vars":
        operation = view.field(parent, "operation")
        family = view.field(parent, "morphism")
        arguments = view.fields(parent, "args")
        if (
            operation is not None
            and view.text(operation) == "sample"
            and family is not None
            and view.text(family) in _SIMPLEX_LAWS
            and arguments
            and all(view.kind(argument) in _NAMED for argument in arguments)
        ):
            return _repeated_axes(view, parent)
    return None


def _literal_rows(view: SchemaView, vid: str) -> int | None:
    """The leading axes of a list whose innermost rows each sum to one.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        A list.

    Returns
    -------
    int or None
        How deep its rows are nested, or None if an entry is no closed
        number, a row is no point of the simplex, or the rows are not
        nested alike.
    """
    depths: set[int] = set()
    pending = [(vid, 0)]
    while pending:
        row, depth = pending.pop()
        entries = _children(view, row)
        nested = [entry for entry in entries if view.kind(entry) in _LISTS]
        if nested and len(nested) == len(entries):
            pending.extend((entry, depth + 1) for entry in nested)
            continue
        values = [None if nested else _value(view, entry) for entry in entries]
        masses = [value for value in values if value is not None]
        if len(masses) < len(entries) or sum(masses) != 1 or min(masses) < 0:
            return None
        depths.add(depth)
    return depths.pop() if len(depths) == 1 else None


def _simplex_rows(
    file: _File, vid: str, pending: frozenset[str] = frozenset()
) -> int | None:
    """The leading axes over which a value holds simplex points.

    Parameters
    ----------
    file : _File
        The file.
    vid : str
        The value.
    pending : frozenset[str]
        The names whose bindings are being read, which ends a cycle.

    Returns
    -------
    int or None
        A number of leading axes the value is known to have before the axis
        that sums to one, or None if it is not known to be on the simplex.
    """
    view = file.view
    kind = view.kind(vid)
    children = _children(view, vid)
    if kind in ("let_paren", "let_var") and len(children) == 1:
        return _simplex_rows(file, children[0], pending)
    if kind in ("let_call", "family_call_arg"):
        called = view.field(vid, _APPLICATIONS[kind])
        arguments = view.fields(vid, "args")
        if (
            called is not None
            and view.text(called) in _ONTO_SIMPLEX
            and len(arguments) == 1
            and view.kind(arguments[0]) not in _NAMED
            and not _declared(file, view.text(called))
        ):
            return 0
        return None
    if kind in ("bracket_index_arg", "let_index"):
        array = view.field(vid, "name" if kind == "bracket_index_arg" else "array")
        indices = view.fields(
            vid, "index" if kind == "bracket_index_arg" else "indices"
        )
        rows = None if array is None else _simplex_rows(file, array, pending)
        return None if rows is None or rows < len(indices) else rows - len(indices)
    if kind in _LISTS:
        return _literal_rows(view, vid)
    if kind != "identifier":
        return None
    name = view.text(vid)
    if name in pending:
        return None
    bound = [
        _bound_rows(file, place, pending | {name})
        for place in _bindings(file, _scope(file, vid), name)
    ]
    known = [rows for rows in bound if rows is not None]
    return min(known) if known and len(known) == len(bound) else None


def _value(view: SchemaView, vid: str) -> Fraction | None:
    """The exact value of a closed number, or None if the source fixes none.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The entry's vertex.

    Returns
    -------
    Fraction or None
        The value of a literal number, or of ``+``, ``-``, ``*``, ``/``,
        negation and parentheses over literal numbers; None for anything
        else, or a division by zero.
    """
    kind = view.kind(vid)
    if kind in ("signed_number", "let_literal", "integer", "float"):
        try:
            return Fraction(view.text(vid).replace("_", ""))
        except ValueError:
            return None
    children = _children(view, vid)
    if kind == "let_paren" and len(children) == 1:
        return _value(view, children[0])
    if kind == "let_unary" and len(children) == 1:
        if view.text(vid).lstrip().startswith("-"):
            inner = _value(view, children[0])
            return None if inner is None else -inner
        return None
    if kind == "let_binop" and len(children) == 2:
        left, right = children
        op = view.source[view.span(left)[1] : view.span(right)[0]].decode().strip()
        a, b = _value(view, left), _value(view, right)
        if a is None or b is None:
            return None
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            return None if b == 0 else a / b
    return None


def _decimal(value: Fraction) -> str | None:
    """A decimal literal of exactly a value, or None if it has none."""
    rest = value.denominator
    twos = fives = 0
    while rest % 2 == 0:
        rest //= 2
        twos += 1
    while rest % 5 == 0:
        rest //= 5
        fives += 1
    if rest != 1:
        return None
    places = max(twos, fives)
    scaled = value.numerator * 10**places // value.denominator
    digits = str(abs(scaled)).rjust(places + 1, "0")
    whole = digits[: len(digits) - places]
    fraction = digits[len(digits) - places :].rstrip("0") or "0"
    sign = "-" if scaled < 0 else ""
    return f"{sign}{whole}.{fraction}"


def _spelled(value: Fraction) -> str:
    """A number as an expression of exactly its value."""
    return _decimal(value) or f"{value.numerator}.0 / {value.denominator}.0"


def _rows(view: SchemaView, vid: str) -> Iterator[tuple[str, tuple[Fraction, ...]]]:
    """The innermost rows of a list, when every entry is a closed number.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        A list.

    Yields
    ------
    tuple[str, tuple[Fraction, ...]]
        Each innermost row with its entries.

    Raises
    ------
    _OpenEntry
        If an entry is no closed number, or stands beside a list.
    """
    entries = _children(view, vid)
    if entries and all(view.kind(entry) in _LISTS for entry in entries):
        for entry in entries:
            yield from _rows(view, entry)
        return
    values: list[Fraction] = []
    for entry in entries:
        value = None if view.kind(entry) in _LISTS else _value(view, entry)
        if value is None:
            raise _OpenEntry
        values.append(value)
    if not values:
        raise _OpenEntry
    yield vid, tuple(values)


class _OpenEntry(Exception):
    """A list entry whose value the source does not fix."""


def _refuse_no_law(view: SchemaView, vid: str, values: tuple[Fraction, ...]) -> None:
    """Refuse weights that no release reads as a law.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The row.
    values : tuple[Fraction, ...]
        Its entries.

    Raises
    ------
    MigrationError
        If an entry is negative or the entries sum to zero.
    """
    if sum(values) > 0 and min(values) >= 0:
        return
    line, column = line_column(view.source, view.span(vid)[0])
    raise MigrationError(
        f"line {line}, column {column}: these weights name no distribution at "
        "either revision, since they are divided by their sum and here an entry "
        "is negative or the sum is not positive; write the masses the program "
        "means"
    )


def _literal_edits(
    view: SchemaView, rows: list[tuple[str, tuple[Fraction, ...]]]
) -> list[Edit]:
    """Write each row of closed numbers divided by its sum.

    Parameters
    ----------
    view : SchemaView
        The parse.
    rows : list[tuple[str, tuple[Fraction, ...]]]
        The rows and their entries.

    Returns
    -------
    list[Edit]
        One edit per entry of each row whose sum is not one.
    """
    edits: list[Edit] = []
    for vid, values in rows:
        total = sum(values, Fraction(0))
        if total == 1:
            continue
        edits.extend(
            replace_span(view, entry, _spelled(value / total))
            for entry, value in zip(_children(view, vid), values, strict=True)
        )
    return edits


def _wrapped(view: SchemaView, vid: str) -> list[Edit]:
    """Wrap a value in ``normalize``.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The value.

    Returns
    -------
    list[Edit]
        The call around it. A closed number in a list it is written as is
        spelled as a real, which the parameter's type no longer asks of the
        list once it is the call's argument.
    """
    start, end = view.span(vid)
    edits = [insert_at(start, "normalize("), insert_at(end, ")")]
    pending = [vid]
    while pending:
        current = pending.pop()
        if view.kind(current) not in _LISTS:
            value = _value(view, current)
            if value is not None and value.denominator == 1:
                spelled = _spelled(value)
                if view.text(current) != spelled:
                    edits.append(replace_span(view, current, spelled))
            continue
        pending.extend(_children(view, current))
    return edits


def _initializer_edits(
    view: SchemaView,
    argument: str,
    parameter: str,
    rows: list[tuple[str, tuple[Fraction, ...]]],
) -> list[Edit]:
    """Write an initializer's weights as the law they were divided into.

    Parameters
    ----------
    view : SchemaView
        The parse.
    argument : str
        The named argument.
    parameter : str
        The vertex of its name.
    rows : list[tuple[str, tuple[Fraction, ...]]]
        Its rows of weights.

    Returns
    -------
    list[Edit]
        The shares, when each has a decimal expansion, and otherwise the
        argument written as ``logits``.

    Raises
    ------
    MigrationError
        If the shares have no decimal expansion and a weight is zero, whose
        logarithm is no number.
    """
    shares = [
        value / total
        for _vid, values in rows
        if (total := sum(values, Fraction(0))) != 1
        for value in values
    ]
    if all(_decimal(share) is not None for share in shares):
        return _literal_edits(view, rows)
    edits = [replace_span(view, parameter, "logits")]
    for vid, values in rows:
        largest = max(values)
        for entry, value in zip(_children(view, vid), values, strict=True):
            if value == 0:
                raise refusal(
                    view,
                    view.span(argument)[0],
                    "the shares of these weights have no decimal expansion, and "
                    "an initializer admits neither a quotient nor the logarithm "
                    "of the zero weight",
                    "decimal shares that sum to one, each rounded as the model "
                    "can bear, or draw the family in a program step, whose "
                    "argument may be `[0.0, 1.0 / 3.0, 2.0 / 3.0]`,",
                )
            edits.append(
                replace_span(view, entry, repr(math.log(value / largest) + 0.0))
            )
    return edits


def _argument_edits(file: _File, argument: str) -> list[Edit]:
    """State the division of one family argument.

    Parameters
    ----------
    file : _File
        The file.
    argument : str
        A named argument.

    Returns
    -------
    list[Edit]
        The edits; none for an argument that no release divided, or that is
        on the simplex already.

    Raises
    ------
    MigrationError
        If literal weights name no distribution, or an initializer has no
        spelling of theirs.
    """
    view = file.view
    owner = file.parents.get(argument)
    if owner is None or owner[1] != "args":
        return []
    application, kind = owner[0], view.kind(owner[0])
    applied = view.field(application, _APPLICATIONS.get(kind, ""))
    parameter = view.field(
        argument, "name" if view.kind(argument) == "let_named_argument" else "parameter"
    )
    value = view.field(argument, "value")
    if applied is None or parameter is None or value is None:
        return []
    family = view.text(applied)
    if NORMALIZED_ARGUMENTS.get(family) != view.text(parameter):
        return []
    initializer = view.kind(_scope(file, argument)) == "morphism_decl"
    if family in _MEASURES and (kind in _STEPS or kind == "morphism_init_family"):
        return []
    if view.kind(value) in _LISTS:
        try:
            rows = list(_rows(view, value))
        except _OpenEntry:
            return [] if initializer else _wrapped(view, value)
        for vid, values in rows:
            _refuse_no_law(view, vid, values)
        if initializer:
            return _initializer_edits(view, argument, parameter, rows)
        return _literal_edits(view, rows)
    if initializer or _simplex_rows(file, value) is not None:
        return []
    return _wrapped(view, value)


def normalized_arguments(view: SchemaView) -> list[Edit]:
    """State the division of every argument the source release divided.

    Parameters
    ----------
    view : SchemaView
        The source revision's parse of the file.

    Returns
    -------
    list[Edit]
        The edits, in document order of the arguments.

    Raises
    ------
    MigrationError
        If literal weights name no distribution, or an initializer has no
        spelling of theirs.
    """
    arguments = sorted(
        (v.id for v in view.schema.vertices if view.kind(v.id) in _NAMED),
        key=view.span,
    )
    if not arguments:
        return []
    file = _read_file(view)
    return [edit for argument in arguments for edit in _argument_edits(file, argument)]


def _started_labels(module: Module) -> dict[str, str]:
    """The label naming the first state's weights in each such scan.

    A scan whose cell sums its state out is a whole ``define``: v0.97.0 gave
    a composite of one with anything else no density.

    Parameters
    ----------
    module : Module
        The flat program.

    Returns
    -------
    dict[str, str]
        The ``init=`` label of each ``define`` that is such a scan;
        ``zeros`` and ``learned`` are no label.
    """
    cells = chain_cells(module)
    return {
        statement.name: statement.expr.init
        for statement in module.statements
        if isinstance(statement, DefineDecl)
        and isinstance(statement.expr, ExprScan)
        and isinstance(statement.expr.expr, ExprIdent)
        and statement.expr.expr.name in cells
        and statement.expr.init not in ("zeros", "learned")
    }


def started_scans(view: SchemaView, context: FileContext) -> list[Edit]:
    """State the division of the weights a scan's first state is drawn from.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the migrated file.
    context : FileContext
        The file's place in the unit, whose flat program says which composites
        scan a cell that sums its state out.

    Returns
    -------
    list[Edit]
        For each step that applies such a composite to weights not on the
        simplex by their construction: the ``let`` that divides them, before
        the step, and its name where the step binds the scan's label.
    """
    steps = _applied(view)
    if not steps:
        return []
    flat = context.unit.flat_program(context.path)
    started: dict[str, str] = {}
    for module in (flat.checking, flat.module):
        if module is not None:
            started.update(_started_labels(module))
    if not started:
        return []
    referents = context.unit.referents(context.path)
    file = _read_file(view)
    taken = set(file.names)
    edits: list[Edit] = []
    for step in steps:
        composite, options = view.field(step, "morphism"), view.field(step, "options")
        if composite is None or options is None:
            continue
        label = started.get(referents.get(view.span(composite)[0], ""))
        for entry in view.outgoing_vids(options):
            key, value = view.field(entry, "key"), view.field(entry, "value")
            if key is None or view.text(key) != label:
                continue
            weights = key if value is None else value
            if (
                view.kind(weights) != "identifier"
                or _simplex_rows(file, weights) is not None
            ):
                continue
            name = view.text(weights)
            shares, number = f"{name}_shares", 2
            while shares in taken:
                shares, number = f"{name}_shares_{number}", number + 1
            taken.add(shares)
            start = view.span(step)[0]
            margin = view.source.rfind(b"\n", 0, start) + 1
            indent = view.source[margin:start].decode("utf-8")
            edits.append(
                insert_at(margin, f"{indent}let {shares} = normalize({name})\n")
            )
            edits.append(
                insert_at(view.span(key)[1], f" = {shares}")
                if value is None
                else replace_span(view, value, shares)
            )
    return edits


def _applied(view: SchemaView) -> list[str]:
    """The steps of a file that apply a composite, in document order."""
    return sorted(
        (
            vertex.id
            for vertex in view.schema.vertices
            if view.kind(vertex.id) == "sample_step"
            and (operation := view.field(vertex.id, "operation")) is not None
            and view.text(operation) == "apply"
        ),
        key=view.span,
    )


def _bound_labels(view: SchemaView) -> int:
    """The entries of the applying steps' brackets, each rewritten once."""
    return sum(
        len(view.outgoing_vids(options))
        for step in _applied(view)
        if (options := view.field(step, "options")) is not None
    )


_MEASURE = """define density(x : Real) : Real !{{}} =
    return weight_value(log_prob(MixtureNormal(weights={weights}, loc=[0.0, 1.0], scale=[1.0, 1.0]), x))
"""

FEATURE = Feature(
    name="simplex_literals",
    file_collectors=(normalized_arguments,),
    unit_collectors=(started_scans,),
    site_bound=_bound_labels,
    emits=("normalize",),
    semantic=(
        "an argument the source release divided by its sum is written divided, "
        "so the core states the division the runtime performed"
    ),
    probes=(
        IdentityProbe(
            name="vector-on-the-simplex",
            source=b"""define mass() : Real !{} =
    return exp(weight_value(log_prob(Categorical(probs=[0.25, 0.75]), 0)))
""",
        ),
        IdentityProbe(
            name="mixture-of-laws",
            source=b"""define density() : Real !{} =
    return weight_value(log_prob(Mixture(weights=[1.0, 3.0], components=[Normal(loc=0.0, scale=1.0), Normal(loc=1.0, scale=1.0)]), 0.0))
""",
        ),
    ),
    rewrites=(
        RewriteExample(
            name="measure-weights",
            source=_MEASURE.format(weights="[1.0, 3.0]").encode(),
            expected=_MEASURE.format(weights="[0.25, 0.75]").encode(),
        ),
    ),
    cuts=(
        Cut(
            name="zero-weight-in-an-initializer",
            source=b"""object A : FinSet 3

morphism m : A -> A ~ Categorical(probs=[0.0, 1.0, 2.0])
""",
            line=3,
            column=35,
            replacement="decimal shares that sum to one",
        ),
    ),
)
