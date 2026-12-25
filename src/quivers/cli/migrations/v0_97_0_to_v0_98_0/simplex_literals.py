"""A literal mass vector off the simplex is written normalized.

A simplex-constrained mass parameter, such as ``Categorical``'s ``probs``,
given a closed literal vector whose entries do not sum to one is now
refused when the program is checked. v0.97.0 accepted such a vector and
normalized it: ``Categorical(probs=[1/4, 1/8, 1/8])`` scored the mass
``1/2`` at ``0``, under exact and ``float64`` numbers alike. The hop keeps
that meaning by writing each entry divided by the vector's sum, computed
exactly: ``[1.0 / 4.0, 1.0 / 8.0, 1.0 / 8.0]`` becomes ``[0.5, 0.25, 0.25]``.
An entry is written as a decimal when its normalized value has one, and
otherwise, where the argument admits arithmetic, as ``p.0 / q.0``.

A draw reports a named argument or the vector itself. A family expression
reports the vector. The latter may contain arithmetic, in which case the
check is deferred until the program runs. For those expressions, the row
reads the simplex constraint from the same family registry as the compiler.
A list of rows is normalized one row at a time. For a weight vector
sampled entry by entry, or a table of weights built by
a factor, the hop makes the last-axis normalization explicit at the use.
The draw and any other uses keep their original values. A parameter read
directly from data is left for the runtime check.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

from quivers._family_schemas import PARAMETER_ALIASES
from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    line_column,
    replace_span,
)
from quivers.cli.migrations._unit import FileContext
from quivers.cli.migrations.v0_97_0_to_v0_98_0.kernel_draw_readings import (
    _subtree,
    step_bindings,
)
from quivers.dsl.static_parameters import SIMPLEX_CODE
from quivers.qiec.families import FAMILIES

__all__: list[str] = []


def _arithmetic_sites(view: SchemaView) -> set[str]:
    """The lists passed to simplex parameters of family expressions."""
    found: set[str] = set()
    for vertex in view.schema.vertices:
        if view.kind(vertex.id) != "let_call":
            continue
        func = view.field(vertex.id, "func")
        if func is None:
            continue
        name = view.text(func)
        family = FAMILIES.get(name)
        if family is None:
            continue
        for argument in view.fields(vertex.id, "args"):
            if view.kind(argument) != "let_named_argument":
                continue
            target = view.field(argument, "name")
            value = view.field(argument, "value")
            if target is None or value is None or view.kind(value) != "let_list":
                continue
            written = view.text(target)
            parameter = PARAMETER_ALIASES.get(name, {}).get(written, written)
            if any(
                p.name == parameter and p.constraint == "simplex"
                for p in family.parameters
            ):
                found.add(value)
    return found


def _from_weights(view: SchemaView, value: str, weights: set[str]) -> bool:
    """Whether a variable or gather reads a table of weights."""
    if view.kind(value) == "let_index":
        array = view.field(value, "array")
        return array is not None and view.text(array) in weights
    return view.kind(value) == "let_var" and view.text(value) in weights


def _weight_edits(view: SchemaView, steps: list[str], outer: set[str]) -> list[Edit]:
    """Preserve the old row normalization of computed categorical weights."""
    weights = outer.copy()
    edits: list[Edit] = []
    for step in steps:
        kind = view.kind(step)
        name = view.field(step, "morphism")
        family = FAMILIES.get(view.text(name)) if name is not None else None
        if family is not None and "probs" in family.class_count:
            for argument in view.fields(step, "args"):
                label = view.field(argument, "name")
                value = view.field(argument, "value")
                if (
                    label is not None
                    and view.text(label) == "probs"
                    and value is not None
                    and _from_weights(view, value, weights)
                ):
                    start, end = view.span(value)
                    edits.append(
                        Edit(
                            start=start,
                            end=end,
                            replacement=f"normalize({view.text(value)})",
                        )
                    )
        bound = step_bindings(view, step)
        rhs = view.field(step, "value")
        produces = (
            kind == "sample_step"
            and family is not None
            and family.event_rank == 0
            and not family.discrete
            and family.support in ("nonnegative", "positive", "unit_interval")
        ) or (
            kind == "let_step"
            and rhs is not None
            and (view.kind(rhs) == "let_factor" or _from_weights(view, rhs, weights))
        )
        if kind == "marginalize_step":
            edits.extend(
                _weight_edits(view, view.fields(step, "scope"), weights - bound)
            )
        else:
            weights.difference_update(bound)
            if produces:
                weights.update(bound)
    return edits


type _Slot = tuple[str, int, int]
"""A top-level computation or program, its arity, and one argument position."""


def _only_use_parameters(view: SchemaView, decl: str) -> dict[str, _Slot]:
    """Index formals with just one occurrence besides their declaration.

    Counting even shadowing binders and unrelated uses of the spelling
    excludes ambiguous paths. Normalizing before another read of the same
    vector could change the other read.
    """
    name = view.field(decl, "name")
    parameters = view.fields(decl, "parameters")
    if name is None or any(view.kind(p) != "qiec_value_parameter" for p in parameters):
        return {}
    counts = Counter(
        view.text(v).partition(".")[0]
        for v in _subtree(view, decl)
        if view.kind(v) == "identifier"
    )
    return {
        view.text(binder): (view.text(name), len(parameters), index)
        for index, p in enumerate(parameters)
        if (binder := view.field(p, "name")) is not None
        and counts[view.text(binder)] == 2
    }


def _calls(
    view: SchemaView, decl: str, names: dict[int, str]
) -> Iterator[tuple[_Slot, str, bool]]:
    """Read simple calls along the spine of a computation.

    Yield each argument passed by name and whether its binding traversed
    a collection. Stop where a pattern or a branch changes the scope.
    """
    computed: set[str] = set()
    node = view.field(decl, "body")
    while node is not None:
        kind = view.kind(node)
        if kind == "qiec_handle_computation":
            node = view.field(node, "body")
            continue
        if kind not in (
            "qiec_bind_computation",
            "qiec_pure_binding",
            "qiec_call_computation",
            "qiec_sequence_computation",
        ):
            return
        call = node if kind == "qiec_call_computation" else view.field(node, "first")
        traversal = False
        if call is not None and view.kind(call) == "qiec_call_computation":
            called = view.field(call, "callee")
            if called is None:
                return
            target = names.get(view.span(called)[0])
            traversal = target is None and view.text(called) == "traverse"
            if target is not None:
                args = view.fields(call, "arguments")
                for index, arg in enumerate(args):
                    if view.kind(arg) == "let_var":
                        yield (
                            (target, len(args), index),
                            arg,
                            view.text(arg) in computed,
                        )
        binder = view.field(node, "binder")
        if binder is not None:
            if (
                view.kind(binder) != "qiec_local_binding"
                or (name := view.field(binder, "name")) is None
            ):
                return
            computed.discard(view.text(name))
            if traversal:
                computed.add(view.text(name))
        node = view.field(node, "then")


def _passed_weights(view: SchemaView, context: FileContext) -> list[Edit]:
    """Normalize a computed vector only on the path to a class draw.

    Start with a formal read solely as the class weights. Follow calls
    backwards through any number of single-use forwarding parameters,
    even when the declarations follow their callers. Stop at a traversal
    and normalize its result at that call. Direct data and literal
    arguments still undergo the usual simplex checks.
    """
    if b"traverse" not in view.source or b"probs" not in view.source:
        return []
    needed: set[_Slot] = set()
    declarations = view.top_level_decls()
    for decl in declarations:
        if view.kind(decl) != "program_decl":
            continue
        formals = _only_use_parameters(view, decl)
        for edit in _weight_edits(view, view.fields(decl, "steps"), set(formals)):
            name = view.source[edit.start : edit.end].decode()
            if name in formals:
                needed.add(formals[name])
    if not needed:
        return []
    names = context.unit.referents(context.path)
    forwarded: dict[_Slot, list[_Slot]] = {}
    traversed: list[tuple[_Slot, str]] = []
    for decl in declarations:
        if view.kind(decl) != "computation_decl":
            continue
        formals = _only_use_parameters(view, decl)
        for slot, argument, computed in _calls(view, decl, names):
            if computed:
                traversed.append((slot, argument))
            elif view.text(argument) in formals:
                forwarded.setdefault(slot, []).append(formals[view.text(argument)])
    pending = list(needed)
    while pending:
        for source in forwarded.get(pending.pop(), ()):
            if source not in needed:
                needed.add(source)
                pending.append(source)
    return [
        replace_span(view, argument, f"normalize({view.text(argument)})")
        for slot, argument in traversed
        if slot in needed
    ]


def site_bound(view: SchemaView) -> int:
    """The sites this feature can rewrite in a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        Each list, named argument and passed variable can be normalized at most once.
    """
    return sum(
        view.kind(v.id) in ("let_list", "list_arg", "let_named_argument", "let_var")
        for v in view.schema.vertices
    )


def _children(view: SchemaView, vid: str) -> list[str]:
    """A vertex's named children, in document order."""
    return sorted(view.outgoing_vids(vid), key=view.span)


def _value(view: SchemaView, vid: str) -> Fraction | None:
    """The exact value of a closed literal entry, or None if it is not one.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The entry's vertex.

    Returns
    -------
    Fraction or None
        The value of a literal number, or of literal ``+``, ``-``, ``*``,
        ``/``, negation and parentheses over literal numbers; None for
        anything else, or a division by zero.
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


def _spelled(value: Fraction, arithmetic: bool) -> str | None:
    """An entry's literal spelling, or None if the argument admits none."""
    decimal = _decimal(value)
    if decimal is not None:
        return decimal
    if not arithmetic:
        return None
    return f"{value.numerator}.0 / {value.denominator}.0"


def normalized_literals(view: SchemaView, context: FileContext) -> list[Edit]:
    """Write a refused literal mass vector divided by its sum.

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
        The rewritten entries of the vector the compiler refuses and
        explicit normalizations of computed weights.

    Raises
    ------
    MigrationError
        If the refused vector's entries are not all literal, one is
        negative or their sum is not positive, or an entry of a draw
        argument has no decimal expansion.
    """
    weights = [
        edit
        for v in view.schema.vertices
        if view.kind(v.id) == "program_decl"
        for edit in _weight_edits(view, view.fields(v.id, "steps"), set())
    ]
    weights.extend(_passed_weights(view, context))
    sites = _arithmetic_sites(view)
    lists = [
        v.id
        for v in view.schema.vertices
        if view.kind(v.id)
        in ("list_arg", "let_list", "named_draw_arg", "let_named_argument")
    ]
    if not lists:
        return weights
    checked = context.unit.checked(context.path)
    refused: set[str] = set()
    if (
        checked.failure_code == SIMPLEX_CODE
        and checked.failure_file is not None
        and Path(checked.failure_file).resolve(strict=False)
        == Path(context.path).resolve(strict=False)
    ):
        place = (checked.failure_line, checked.failure_column + 1)
        for vid in lists:
            if line_column(view.source, view.span(vid)[0]) == place:
                vector = (
                    view.field(vid, "value")
                    if view.kind(vid) in ("let_named_argument", "named_draw_arg")
                    else vid
                )
                if vector is not None and view.kind(vector) in ("let_list", "list_arg"):
                    refused.add(vector)
    return weights + [
        edit
        for vector in sorted(sites | refused, key=view.span)
        for edit in _normalized_rows(view, vector, vector in refused)
    ]


def _normalized_rows(view: SchemaView, vector: str, refused: bool) -> list[Edit]:
    """Normalize each closed row along its last axis."""
    line, column = line_column(view.source, view.span(vector)[0])
    entries = _children(view, vector)
    if entries and all(view.kind(child) == view.kind(vector) for child in entries):
        return [
            edit for child in entries for edit in _normalized_rows(view, child, refused)
        ]
    prefix = (
        f"line {line}, column {column}: the compiler now refuses a mass vector "
        "off the simplex, which v0.97.0 normalized. The hop "
        "writes the vector divided by its sum"
    )
    values: list[Fraction] = []
    for number, entry in enumerate(entries, start=1):
        value = _value(view, entry)
        if value is None:
            if not refused:
                return []
            raise MigrationError(
                f"{prefix} where every entry is a literal number, and entry "
                f"{number} is not; write the entries divided by their sum"
            )
        values.append(value)
    total = sum(values, Fraction(0))
    if total <= 0 or any(value < 0 for value in values):
        raise MigrationError(
            f"{prefix} where the entries are not negative and their sum is "
            "positive, and here they are not, so v0.97.0's normalization was no "
            "distribution; write the masses the program means"
        )
    if total == 1:
        return []
    arithmetic = view.kind(vector) == "let_list"
    edits: list[Edit] = []
    for number, (entry, value) in enumerate(zip(entries, values, strict=True), 1):
        spelled = _spelled(value / total, arithmetic)
        if spelled is None:
            raise MigrationError(
                f"{prefix}, and entry {number}'s share, {value / total}, has no "
                "decimal expansion, which a draw argument needs; compute the "
                "masses in a let binding and pass its name"
            )
        start, end = view.span(entry)
        edits.append(Edit(start=start, end=end, replacement=spelled))
    return edits


FEATURE = Feature(
    name="simplex_literals",
    emits=("normalize",),
    unit_collectors=(normalized_literals,),
    site_bound=site_bound,
    semantic=(
        "an off-simplex literal mass vector is refused at the target, and the "
        "rewrite writes the vector v0.97.0 normalized it to, so the core's "
        "literal changes. Computed weights are normalized along their final axis."
    ),
    probes=(
        IdentityProbe(
            name="vector-on-the-simplex",
            source=b"""define mass() : Real !{} =
    return exp(weight_value(log_prob(Categorical(probs=[0.25, 0.75]), 0)))
""",
        ),
    ),
)
