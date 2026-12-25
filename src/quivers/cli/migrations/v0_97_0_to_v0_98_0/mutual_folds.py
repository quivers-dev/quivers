"""The fold of a family in a mutually recursive group folds the whole group.

``deriving (Fold)`` for a family generates its catamorphism. For a family
that shares a cycle of fields with others, as the terms and the argument
lists of a first-order language do, that is one fold of the group: it takes
a carrier for each family of the group and a function for each constructor
of each, and passes a constructor's function its fields folded. v0.97.0
generated a fold of the one family. It took that family's carrier and
functions alone, folded the fields of that family, and passed a field of
another family of the group unfolded.

No rewrite of a call keeps that reading. A function of the released fold
receives the terms of the other families, and the group's fold gives it
their folded values. The hop refuses the file at the first call the compiler
refuses for its number of arguments, with the call the group's fold takes.
A fold of a family outside such a group has the carriers and the functions
it had, and its calls migrate unchanged.
"""

from __future__ import annotations

import re
from pathlib import Path

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    line_column,
)
from quivers.cli.migrations._unit import FileContext
from quivers.cli.migrations.v0_97_0_to_v0_98_0._refusals import no_sites
from quivers.dsl.ast_nodes import (
    Module,
    QiecCaseComputation,
    QiecComputationDecl,
    QiecConstructorPattern,
)
from quivers.dsl.emit import module_to_source
from quivers.dsl.meta import expand_meta

__all__: list[str] = []

_CALLS = frozenset({"let_call", "qiec_call_computation"})
"""The calls of a computation, in an expression and as a computation."""

_FOLD = ".fold"
"""How the name of a derived fold ends."""

_ARITY = "qiec-call-arity"
"""The refusal of a call with another number of arguments."""


def _own(name: str) -> str:
    """A declaration's name in its own module, without the module's path."""
    return name.rpartition(":")[2]


def _carriers(fold: QiecComputationDecl) -> tuple[str, ...]:
    """The static binders of a fold, the family's own parameters included."""
    return tuple(binder.name for binder in fold.binders)


def _functions(fold: QiecComputationDecl) -> tuple[str, ...]:
    """The names of a fold's parameters before the value it folds."""
    return tuple(parameter.name for parameter in fold.parameters[:-1])


def _constructors(fold: QiecComputationDecl) -> tuple[str, ...]:
    """The constructors of the family a fold is of, in declaration order."""
    if not isinstance(fold.body, QiecCaseComputation):
        return ()
    return tuple(
        _own(branch.pattern.constructor)
        for branch in fold.body.branches
        if isinstance(branch.pattern, QiecConstructorPattern)
    )


def _group(
    fold: QiecComputationDecl, folds: dict[str, QiecComputationDecl]
) -> tuple[QiecComputationDecl, ...]:
    """The folds of the families a fold shares its carriers and functions with.

    Parameters
    ----------
    fold : QiecComputationDecl
        A derived fold.
    folds : dict[str, QiecComputationDecl]
        Every derived fold of the program, by name.

    Returns
    -------
    tuple[QiecComputationDecl, ...]
        The folds its body reaches that take the same carriers and
        functions, itself included, in the order of their carriers.
    """
    found: dict[str, QiecComputationDecl] = {}
    pending = [fold]
    while pending:
        current = pending.pop()
        if current.name in found:
            continue
        found[current.name] = current
        text = module_to_source(Module(statements=(current,)))
        for name in re.findall(r"<- (\S+?\.fold)[\[(]", text):
            other = folds.get(name)
            if (
                other is not None
                and _carriers(other) == _carriers(fold)
                and _functions(other) == _functions(fold)
            ):
                pending.append(other)
    carriers = _carriers(fold)
    order = {
        name: _header(member).rpartition(" : ")[2].partition(" !{")[0]
        for name, member in found.items()
    }
    return tuple(
        sorted(found.values(), key=lambda member: carriers.index(order[member.name]))
    )


def _header(fold: QiecComputationDecl) -> str:
    """The first line of a fold's declaration, as source writes it."""
    return module_to_source(Module(statements=(fold,))).partition("\n")[0]


def _call_of(
    written: str, fold: QiecComputationDecl, group: tuple[QiecComputationDecl, ...]
) -> str:
    """The call of a group's fold, a constructor's name for its function."""
    functions = ", ".join(name for member in group for name in _constructors(member))
    return (
        f"{written}[{', '.join(_carriers(fold))}]({functions}, "
        f"{fold.parameters[-1].name})"
    )


def group_folds(view: SchemaView, context: FileContext) -> list[Edit]:
    """Refuse a file that calls the fold of one family of a mutual group.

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
        Nothing: a call the compiler refuses is not rewritten.

    Raises
    ------
    MigrationError
        If the compiler refuses a call of a derived fold of a mutual group
        for its number of arguments, at the call.
    """
    calls = {
        vertex.id: name
        for vertex in view.schema.vertices
        if view.kind(vertex.id) in _CALLS
        and (name := _callee(view, vertex.id)).endswith(_FOLD)
    }
    if not calls:
        return []
    checked = context.unit.checked(context.path)
    if (
        checked.failure_code != _ARITY
        or checked.failure_file is None
        or Path(checked.failure_file).resolve(strict=False)
        != Path(context.path).resolve(strict=False)
    ):
        return []
    place = (checked.failure_line, checked.failure_column + 1)
    refused = [
        name
        for vid, name in calls.items()
        if line_column(view.source, view.span(vid)[0]) == place
    ]
    if not refused:
        return []
    written = refused[0]
    flat = context.unit.flat_program(context.path)
    expanded = expand_meta(
        flat.module, module_name=flat.root_name, file_path=context.path
    ).module
    folds = {
        statement.name: statement
        for statement in expanded.statements
        if isinstance(statement, QiecComputationDecl) and statement.name.endswith(_FOLD)
    }
    named = [
        fold
        for name, fold in folds.items()
        if written == (own := _own(name)) or written.endswith(f".{own}")
    ]
    for fold in named:
        group = _group(fold, folds)
        if len(group) < 2:
            continue
        families = ", ".join(_own(member.name).removesuffix(_FOLD) for member in group)
        carriers = ", ".join(_carriers(fold)[-len(group) :])
        raise MigrationError(
            f"line {place[0]}, column {place[1]}: the fold of a family in a "
            "mutually recursive group now folds the group: it takes a carrier for "
            "each family and a function for each constructor of each, and passes a "
            "function every field folded, where v0.97.0 passed a field of another "
            f"family of the group unfolded; {families} are one group, with "
            f"carriers {carriers}, and this call is written "
            f"`{_call_of(written, fold, group)}`, a function in the place of each "
            "constructor"
        )
    return []


def _callee(view: SchemaView, vid: str) -> str:
    """The name a call is written with, or an empty string if it has none."""
    head = view.field(vid, "func") or view.field(vid, "callee")
    return "" if head is None else view.text(head)


_LANGUAGE = b"""syntax FirstOrder
    sorts
        Term : object
        Arguments : object
        Name : data
    constructors
        Function : Name, Arguments -> Term
        Variable : Name -> Term
        None : -> Arguments
        More : Term, Arguments -> Arguments

"""

FEATURE = Feature(
    name="mutual_folds",
    unit_collectors=(group_folds,),
    site_bound=no_sites,
    probes=(
        IdentityProbe(
            name="a-family-recursive-in-itself",
            source=b"""family Tree : Type deriving (Fold)
    constructor Leaf : Int -> Tree
    constructor Node : Tree -> Tree

define depth(t : Tree) : Int !{} =
    Tree.fold[Int](leaf, node, t)
where
    define leaf(n : Int) : Int !{} =
        return 0
    define node(inner : Int) : Int !{} =
        return inner + 1

test "depth" =
    expect depth(Node(Node(Leaf(7)))) == 2 exactly
""",
        ),
    ),
    cuts=(
        Cut(
            name="fold-of-the-first-family",
            source=_LANGUAGE
            + b"""deriving (Fold) for FirstOrder.Term

define size(t : FirstOrder.Term) : Int !{} =
    FirstOrder.Term.fold[Int](function, variable, t)
where
    define function(name : String, xs : FirstOrder.Arguments) : Int !{} =
        return 1
    define variable(name : String) : Int !{} =
        return 1
""",
            line=15,
            column=5,
            replacement="`FirstOrder.Term.fold[R0, R1](Function, Variable, None, "
            "More, x)`",
        ),
        Cut(
            name="fold-of-the-second-family",
            source=_LANGUAGE
            + b"""deriving (Fold) for FirstOrder.Arguments

define count(xs : FirstOrder.Arguments) : Int !{} =
    FirstOrder.Arguments.fold[Int](none, more, xs)
where
    define none(u : Unit) : Int !{} =
        return 0
    define more(first : FirstOrder.Term, rest : Int) : Int !{} =
        return rest + 1
""",
            line=15,
            column=5,
            replacement="`FirstOrder.Arguments.fold[R0, R1](",
        ),
    ),
)
