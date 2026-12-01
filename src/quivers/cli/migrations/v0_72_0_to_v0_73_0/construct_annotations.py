"""Constructor applications are ordinary values, checked by annotation.

At v0.72.0 every constructor application was written
``construct c[args](fields) as T``. At the target a constructor is an
ordinary name: ``c(fields)`` is a call, ``c[args](fields)`` applies it to
explicit static arguments, and ``(e : T)`` checks any value against a
type. The ``construct`` keyword is cut.

Hop kind: rewriting. Each ``construct c[args](fields) as T`` becomes the
annotation ``(c[args](fields) : T)`` by four token edits: the keyword and
the space after it are replaced by ``(``, ``as`` by ``:``, and ``)`` is
inserted after the type. The rewrite needs no type information and keeps
the meaning exactly: the annotated value is checked against ``T`` with the
same explicit static arguments, so it elaborates to the same core
constructor value. Nested applications are rewritten independently, since
each one's edits lie in its own span. Dropping annotations the elaborator
does not need is a separate cleanup and never part of the hop.

Probe: ``qiec_constructor_value`` survives with a new shape (no keyword,
no ``as``, fields are let expressions). Every v0.72.0 spelling of it was
migrated at v0.72.0 and parsed at the target: with and without static
arguments, nullary, nested in fields, as a ``return`` value, a ``let``
value, a call argument, an effect request argument, and a ``program``
call step argument.

Keywords: none new; ``construct`` stops being a keyword, which can only
turn a former keyword into a name.

Cuts: a ``construct`` whose static or field list spans several lines is
refused at the keyword, since the annotation form takes its lists on one
line; the refusal gives the one-line annotation to write.
"""

from __future__ import annotations

from collections.abc import Iterable

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    RewriteExample,
    insert_at,
    refusal,
    token_edit,
)


def _collect_construct(view: SchemaView, vid: str) -> Iterable[Edit]:
    """Rewrite one ``construct c[..](..) as T`` to ``(c[..](..) : T)``.

    Parameters
    ----------
    view : SchemaView
        The v0.72.0 parse of the file.
    vid : str
        A ``qiec_constructor_value`` vertex.

    Returns
    -------
    Iterable[Edit]
        The four token edits.

    Raises
    ------
    MigrationError
        If the application spans several lines.
    """
    start, end = view.span(vid)
    name = view.field(vid, "constructor")
    if name is None:
        raise refusal(
            view, start, "a construct form without a constructor", "(c(...) : T)"
        )
    name_start, _ = view.span(name)
    text = view.source[start:end].decode("utf-8")
    if "\n" in text:
        result = view.field(vid, "result")
        type_text = "T" if result is None else view.text(result)
        raise refusal(
            view,
            start,
            "construct is cut, and a constructor application whose lists span "
            "several lines has no one-line annotation to rewrite it to",
            f"({view.text(name)}[...](...) : {type_text}) with its lists on one line",
        )
    return (
        Edit(start=start, end=name_start, replacement="("),
        token_edit(view, vid, "as", ":"),
        insert_at(end, ")"),
    )


_DECLARATIONS = b"""index Nat = Z | S(Nat)

family Vec[A : Type](n : Nat) : Type
    constructor Nil : Vec[A](Z)
    constructor Cons[m : Nat] : A * Vec[A](m) -> Vec[A](S(m))
"""

_NESTED_SOURCE = (
    _DECLARATIONS
    + b"""
define triple(a : Real, b : Real) : Vec[Real](S(S(Z))) !{} =
    let last = construct Cons[Real, Z](b, construct Nil[Real]() as Vec[Real](Z)) as Vec[Real](S(Z))
    return construct Cons[Real, S(Z)](a, last) as Vec[Real](S(S(Z)))
"""
)

_NESTED_EXPECTED = (
    _DECLARATIONS
    + b"""
define triple(a : Real, b : Real) : Vec[Real](S(S(Z))) !{} =
    let last = (Cons[Real, Z](b, (Nil[Real]() : Vec[Real](Z))) : Vec[Real](S(Z)))
    return (Cons[Real, S(Z)](a, last) : Vec[Real](S(S(Z))))
"""
)

_MEASUREMENT = b"""index Status = Observed | Missing

family Measurement(s : Status) : Type
    constructor Present : Real -> Measurement(Observed)
    constructor Absent : Measurement(Missing)

define account[s : Status](m : Measurement(s)) : Real !{} =
    case m motive (t : Status) => Real
        Present(value) =>
            return value
        Absent =>
            return 0.0
"""

_CALL_SOURCE = (
    _MEASUREMENT
    + b"""
define both() : Real !{} =
    let seen <- account[Observed](construct Present(2.0) as Measurement(Observed))
    let held <- account[Missing](construct Absent() as Measurement(Missing))
    return seen + held
"""
)

_CALL_EXPECTED = (
    _MEASUREMENT
    + b"""
define both() : Real !{} =
    let seen <- account[Observed]((Present(2.0) : Measurement(Observed)))
    let held <- account[Missing]((Absent() : Measurement(Missing)))
    return seen + held
"""
)

_PROGRAM_SOURCE = (
    _MEASUREMENT
    + b"""
object Resp : FinSet 2

program model : Resp -> Resp
    let mu <- sample Normal(loc=0.0, scale=1.0)
    let seen <- account[Observed](construct Present(mu) as Measurement(Observed))
    return seen

export model
"""
)

_PROGRAM_EXPECTED = (
    _MEASUREMENT
    + b"""
object Resp : FinSet 2

program model : Resp -> Resp
    let mu <- sample Normal(loc=0.0, scale=1.0)
    let seen <- account[Observed]((Present(mu) : Measurement(Observed)))
    return seen

export model
"""
)

_MULTILINE = (
    _DECLARATIONS
    + b"""
define single(a : Real) : Vec[Real](S(Z)) !{} =
    return construct Cons[
        Real,
        Z,
    ](a, construct Nil[Real]() as Vec[Real](Z)) as Vec[Real](S(Z))
"""
)


FEATURE = Feature(
    name="construct_annotations",
    vertex_collectors={"qiec_constructor_value": _collect_construct},
    source_rule_coverage=frozenset({"qiec_constructor_value"}),
    rewrites=(
        RewriteExample(
            name="nested-static", source=_NESTED_SOURCE, expected=_NESTED_EXPECTED
        ),
        RewriteExample(
            name="call-arguments", source=_CALL_SOURCE, expected=_CALL_EXPECTED
        ),
        RewriteExample(
            name="program-call-step",
            source=_PROGRAM_SOURCE,
            expected=_PROGRAM_EXPECTED,
        ),
    ),
    cuts=(
        Cut(
            name="multi-line-construct",
            source=_MULTILINE,
            line=8,
            column=12,
            replacement="(Cons[...](...) : Vec[Real](S(Z))) with its lists on one line",
        ),
    ),
)
"""The rewrite of ``construct`` applications to annotations."""

__all__: list[str] = []
