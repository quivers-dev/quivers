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

Which vector the compiler refuses is its verdict, so the row reads the
refusal's code and place from the target check of the migrated file
(`quivers.cli.migrations._unit.MigrationUnit.checked`) and rewrites the
named argument that starts there. The entries' values are read from the
literal numbers and the arithmetic written between them. The file is
refused at the argument where an entry is not a literal number or literal
arithmetic over numbers, where an entry is negative or the sum is not
positive (v0.97.0's normalization of such a vector was no distribution),
and where a draw argument, which admits only numbers, would need an entry
without a decimal expansion.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import Edit, Feature, IdentityProbe, line_column
from quivers.cli.migrations._unit import FileContext

__all__: list[str] = []

_CODE = "qiec-simplex"

_ARGUMENTS = {"let_named_argument": "let_list", "named_draw_arg": "list_arg"}
"""Each named-argument kind, with the kind of a list literal as its value."""


def _arguments(view: SchemaView) -> list[str]:
    """The named arguments of a file whose value is a list literal."""
    found: list[str] = []
    for vertex in view.schema.vertices:
        listed = _ARGUMENTS.get(view.kind(vertex.id))
        if listed is None:
            continue
        value = view.field(vertex.id, "value")
        if value is not None and view.kind(value) == listed:
            found.append(vertex.id)
    return sorted(found, key=view.span)


def site_bound(view: SchemaView) -> int:
    """The sites this feature can rewrite in a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        The named arguments whose value is a list literal; each is
        rewritten at most once, since its rewrite sums to one.
    """
    return len(_arguments(view))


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
        return Fraction(view.text(vid).replace("_", ""))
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
        The rewritten entries of the vector the compiler refuses.

    Raises
    ------
    MigrationError
        If the refused vector's entries are not all literal, one is
        negative or their sum is not positive, or an entry of a draw
        argument has no decimal expansion.
    """
    sites = _arguments(view)
    if not sites:
        return []
    checked = context.unit.checked(context.path)
    if checked.failure is None or checked.failure_code != _CODE:
        return []
    if checked.failure_file is None or Path(checked.failure_file).resolve(
        strict=False
    ) != Path(context.path).resolve(strict=False):
        return []
    place = (checked.failure_line, checked.failure_column + 1)
    refused = [
        vid for vid in sites if line_column(view.source, view.span(vid)[0]) == place
    ]
    if not refused:
        return []
    (site,) = refused
    line, column = place
    vector = view.field(site, "value")
    if vector is None:
        raise MigrationError(f"line {line}, column {column}: the argument has no value")
    entries = _children(view, vector)
    prefix = (
        f"line {line}, column {column}: the compiler now refuses a mass vector "
        f"off the simplex, which v0.97.0 normalized: {checked.failure}; the hop "
        "writes the vector divided by its sum"
    )
    values: list[Fraction] = []
    for number, entry in enumerate(entries, start=1):
        value = _value(view, entry)
        if value is None:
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
    arithmetic = view.kind(site) == "let_named_argument"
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
    unit_collectors=(normalized_literals,),
    site_bound=site_bound,
    semantic=(
        "an off-simplex literal mass vector is refused at the target, and the "
        "rewrite writes the vector v0.97.0 normalized it to, so the core's "
        "literal changes"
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
