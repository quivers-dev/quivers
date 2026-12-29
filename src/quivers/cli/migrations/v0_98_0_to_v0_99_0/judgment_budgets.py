"""A search that no input bounds states the greatest height of its derivations.

A judgment whose premises pose a smaller input at every turn of every cycle
of rules is searched to the end of its input. At v0.98.0 any other judgment
was searched too, and a search that went deeper than 200 premises below its
goal ended in an execution error. Such a judgment now states its bound where
it is declared, ``[budget=201]``, when the program searches it: when it
types the lexicon of a deduction, by its own ``[lexicon=G]`` or by the
deduction's ``semantics``, or is a premise of one that does.

The goal of a search was at depth 0, and each premise, a ``lookup``
included, one deeper than its rule's conclusion. A premise at depth 200 was
still derived, so the derivations v0.98.0 could build are those of height at
most 201, where a fact has height 1. A budget counts the height the same
way.

Which judgments those are is the compiler's verdict
(`quivers.structural.theories.judgments.JudgmentSystem.unbounded`), asked of
every program of the unit, since a judgment may be searched from another
file. One no program searches is left as it is.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
    insert_at,
    line_column,
    token_edit,
)
from quivers.cli.migrations._unit import (
    COMPILER_REFUSALS,
    FileContext,
    MigrationUnit,
    UnitReading,
)
from quivers.dsl._object_languages import searched_judgments
from quivers.dsl.ast_nodes import JudgmentDecl
from quivers.dsl.lexical.semantics import judgment_systems

__all__: list[str] = []

_BUDGET = "budget=201"
"""The option that admits the derivations v0.98.0 could build."""


class _Unbounded(UnitReading):
    """The judgments a unit's programs search without a bound.

    Parameters
    ----------
    places : frozenset[tuple[str, int]]
        The file and the 1-based line each declaration starts at, its doc
        comment included.
    """

    places: frozenset[tuple[str, int]] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


def _names_unbounded(statements: Sequence[object]) -> frozenset[str]:
    """The judgments of a program that a search needs a budget for.

    Parameters
    ----------
    statements : Sequence[object]
        The program's statements.

    Returns
    -------
    frozenset[str]
        Their names.
    """
    searched = searched_judgments(statements)
    if not searched:
        return frozenset()
    systems = judgment_systems(statements)
    return frozenset(
        name
        for judgment in searched & systems.keys()
        for name in systems[judgment].unbounded(judgment)
    )


def _read(unit: MigrationUnit) -> _Unbounded:
    """Ask the compiler which judgments of a unit need a budget.

    A file that resolves to no program, or whose judgments do not compile,
    searches nothing in either release.

    Parameters
    ----------
    unit : MigrationUnit
        The unit.

    Returns
    -------
    _Unbounded
        Their places.
    """
    places: set[tuple[str, int]] = set()
    for item in (*unit.files, *unit.context):
        try:
            flat = unit.flat_program(item.path)
            programs = [flat.module] + ([flat.checking] if flat.checking else [])
            for program in programs:
                names = _names_unbounded(program.statements)
                for statement in program.statements:
                    if (
                        not isinstance(statement, JudgmentDecl)
                        or statement.name not in names
                    ):
                        continue
                    place = flat.source_map.locate(statement.line, statement.col)
                    if place is not None:
                        path = str(Path(place.file).resolve(strict=False))
                        places.add((path, place.line))
        except (MigrationError, *COMPILER_REFUSALS):
            continue
    return _Unbounded(places=frozenset(places))


def _judgments(view: SchemaView) -> Iterator[str]:
    """Every judgment a file declares, in module bodies too.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.

    Yields
    ------
    str
        A declaration.
    """
    pending = list(view.top_level_decls())
    while pending:
        vertex = pending.pop()
        if view.kind(vertex) == "judgment_decl":
            yield vertex
        else:
            pending.extend(view.outgoing_vids(vertex))


def _state_budgets(view: SchemaView, context: FileContext) -> Iterator[Edit]:
    """Write the bound of each search v0.98.0 bounded itself.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    context : FileContext
        The file's place in the unit.

    Yields
    ------
    Edit
        The option, after the judgment's arguments or among its options.
    """
    if b"judgment" not in view.source:
        return
    here = str(Path(context.path).resolve(strict=False))
    places = context.unit.reading(_Unbounded, lambda: _read(context.unit)).places
    lines = {line for path, line in places if path == here}
    for declaration in _judgments(view):
        if line_column(view.source, view.span(declaration)[0])[0] not in lines:
            continue
        options = view.field(declaration, "options")
        if options is not None:
            first = min(
                view.span(entry)[0]
                for entry in view.outgoing_vids(options)
                if view.kind(entry) == "option_entry"
            )
            yield insert_at(first, f"{_BUDGET}, ")
            continue
        last = max(
            view.span(argument)[1] for argument in view.fields(declaration, "arguments")
        )
        yield token_edit(view, declaration, ")", f") [{_BUDGET}]", lo=last)


_LANGUAGE = b"""syntax Lambda
    sorts
        Term : object
        Type : object
    constructors
        Star : Term
        Lam : (x : Term).Term -> Term
        App : Term, Term -> Term
        O : Type
        Arr : Type, Type -> Type

"""

_TYPING = b"""judgment Ty(ctx : Context[Type] in, t : Term in, ty : Type out)
    rule star : |- Ty(ctx, Star, O)
    rule app : Ty(ctx, F, Arr(A, B)), Ty(ctx, N, A) |- Ty(ctx, App(F, N), B)
"""

_CONTRACTION = b"""    rule beta : Ty(ctx, M[N], A) |- Ty(ctx, App(Lam(x. M[x]), N), A)
"""

_DEDUCTION = b"""
object Word : FinSet 3

deduction G : Word -> Word [start=S, depth=2]
    atoms S, NP, Star
    rule app : span(I, K, NP), span(K, J, S) |- span(I, J, S)
    lexicon
        "c" : NP = Star
"""

_CHECKED = _TYPING.replace(b"out)\n", b"out) [lexicon=G]\n")

FEATURE = Feature(
    name="judgment_budgets",
    unit_collectors=(_state_budgets,),
    site_bound=lambda view: sum(1 for _ in _judgments(view)),
    semantic=(
        "a judgment that checks a lexicon and whose premises need not descend "
        "states the bound v0.98.0 searched it to, budget=201: derivations of "
        "height at most 201, since v0.98.0 derived a premise up to 200 below "
        "the goal and a lookup counts as one"
    ),
    probes=(
        IdentityProbe(
            name="a-search-that-descends",
            source=_LANGUAGE
            + _CHECKED
            + b"    rule lam : Ty((ctx, x : A), M[x], B) "
            + b"|- Ty(ctx, Lam(x. M[x]), Arr(A, B))\n"
            + b"    rule var : lookup(ctx, i, A) |- Ty(ctx, Term.var(i), A)\n"
            + _DEDUCTION,
        ),
        IdentityProbe(
            name="a-judgment-no-program-searches",
            source=_LANGUAGE + _TYPING + _CONTRACTION,
        ),
    ),
    rewrites=(
        RewriteExample(
            name="a-contracted-redex",
            source=_LANGUAGE + _CHECKED + _CONTRACTION + _DEDUCTION,
            expected=_LANGUAGE
            + _CHECKED.replace(b"[lexicon=G]", b"[budget=201, lexicon=G]")
            + _CONTRACTION
            + _DEDUCTION,
        ),
        RewriteExample(
            name="a-premise-of-the-judgment-searched",
            source=_LANGUAGE
            + _CHECKED
            + b"    rule conv : Ty(ctx, t, A), Eq(A, B) |- Ty(ctx, Lam(x. t), B)\n"
            + b"\njudgment Eq(a : Type in, b : Type out)\n"
            + b"    rule base : |- Eq(O, O)\n"
            + b"    rule swap : Eq(Arr(B, A), C) |- Eq(Arr(A, B), C)\n"
            + _DEDUCTION,
            expected=_LANGUAGE
            + _CHECKED
            + b"    rule conv : Ty(ctx, t, A), Eq(A, B) |- Ty(ctx, Lam(x. t), B)\n"
            + b"\njudgment Eq(a : Type in, b : Type out) [budget=201]\n"
            + b"    rule base : |- Eq(O, O)\n"
            + b"    rule swap : Eq(Arr(B, A), C) |- Eq(Arr(A, B), C)\n"
            + _DEDUCTION,
        ),
    ),
)
