"""Read released de Bruijn indices in the scope of each variable sort.

A released syntax numbered all its variables together. A call of shift or
occurs over one sort keeps its indices and now names the sort. With several
sorts the caller has to choose which space to act on. A written index under
known binders loses the binders of other sorts before it. Nested constructor
scopes and index fields are the ones the deduction elaborator reads.

All indices in a file are renumbered together. The new index is itself a
literal, so the next round must not read it as a released index again.
"""

from __future__ import annotations

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    line_column,
    replace_span,
)
from quivers.cli.migrations._unit import FileContext
from quivers.dsl.ast_nodes import QiecTypeName
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.deduction_data import (
    DataFamilies,
    DataTypeError,
    SyntaxSort,
    _Describer,
    data_families,
    occurring_variable_sorts,
)

__all__: list[str] = []

_CALLS = {
    "let_call": ("func", "args"),
    "qiec_call_computation": ("callee", "arguments"),
    "object_effect_apply": ("effect", "args"),
    "qiec_constructor_pattern": ("constructor", "arguments"),
}


def _error(view: SchemaView, vid: str, message: str) -> MigrationError:
    line, column = line_column(view.source, view.span(vid)[0])
    return MigrationError(f"line {line}, column {column}: {message}")


def _index(view: SchemaView, arg: str, sort: str, stack: tuple[str, ...]) -> list[Edit]:
    """Count the binders of this sort nearer than the referenced variable."""
    text = view.text(arg)
    if text == "_":
        return []
    if not text.isdecimal() or not stack:
        raise _error(
            view,
            arg,
            f"this index counts variables of every sort in v0.97.0. Write its position among the variables of {sort} alone",
        )
    index = int(text)
    if index < len(stack) and stack[index] != sort:
        raise _error(
            view,
            arg,
            f"this index names a binder of {stack[index]}, but an index of {sort} is required",
        )
    removed = sum(held != sort for held in stack[:index])
    return [replace_span(view, arg, str(index - removed))] if removed else []


def _bounds(
    view: SchemaView,
    vid: str,
    family: str,
    families: DataFamilies,
) -> list[Edit]:
    """Refuse an index identifying multiple bounds with one rule variable."""
    bounds = view.fields(vid, "scope")
    if len(bounds) != 1:
        return []
    (bound,) = bounds
    name = view.text(bound)
    layout = _Describer(families)
    layout.describe(
        QiecTypeName(name=family),
        family,
        family,
        line_column(view.source, view.span(vid)[0]),
    )
    variables = occurring_variable_sorts(layout.described, family)
    if len(variables) < 2:
        return []
    # The released grammar requires an identifier. Its type checker
    # requires that same name in a premise or conclusion. Duplicating it
    # would thus silently change the relationship to an item of the rule.
    raise _error(
        view,
        bound,
        f"the bound {name} also occurs in the rule's data. Write one bound for each of {', '.join(variables)}, in that order",
    )


def _renumber(view: SchemaView, context: FileContext) -> list[Edit]:
    """Rewrite one file using resolved syntax declarations across the unit."""
    if not any(
        mark in view.source
        for mark in (
            b".shift",
            b".occurs",
            b".var",
            b".subst",
            b".clashes",
            b": index",
            b"import ",
            b"rule ",
        )
    ):
        return []
    families = data_families(context.unit.flat_program(context.path).module.statements)
    sorts = {sort.family: sort for sort in families.syntax_sorts if sort.variable_sorts}
    if not sorts:
        return []
    names = context.unit.referents(context.path)
    edits: list[Edit] = []

    def walk(vid: str, stack: tuple[str, ...]) -> None:
        kind = view.kind(vid)
        name = names.get(view.span(vid)[0], "")
        if kind == "qiec_user_index_sort" and name in sorts:
            edits.extend(_bounds(view, vid, name, families))
        if kind in _CALLS:
            function, arguments = _CALLS[kind]
            head = view.field(vid, function)
            if head is not None:
                name = names.get(view.span(head)[0], "")
                args = view.fields(vid, arguments)
                family, _, member = name.rpartition(".")
                sort = sorts.get(family)
                if sort and member in ("shift", "occurs"):
                    if len(sort.variable_sorts) != 1:
                        raise _error(
                            view,
                            head,
                            f"v0.97.0 counted every binder. Choose which sort to {member} over: {', '.join(sort.variable_sorts)}",
                        )
                    suffix = sort.variable_sorts[0].rpartition(".")[2]
                    edits.append(
                        replace_span(view, head, f"{view.text(head)}.{suffix}")
                    )
                if sort and member == "var" and len(sort.variable_sorts) > 1 and args:
                    edits.extend(_index(view, args[0], family, stack))
                owner, _, op = family.rpartition(".")
                if owner in sorts and op == "clashes":
                    raise _error(
                        view,
                        head,
                        "indices of different sorts no longer meet. Delete the clashes test",
                    )
                if (
                    owner in sorts
                    and op == "subst"
                    and len(sorts[owner].variable_sorts) > 1
                    and len(args) > 1
                    and view.text(args[1]) != "0"
                ):
                    raise _error(
                        view,
                        args[1],
                        f"write the substitution index among variables of {member} alone",
                    )
                scopes, references = _fields(sorts, name)
                for i, arg in enumerate(args):
                    if i < len(references) and references[i]:
                        edits.extend(_index(view, arg, references[i], stack))
                    held = scopes[i] if i < len(scopes) else ()
                    walk(arg, (*reversed(held), *stack))
                return
        for child in view.outgoing_vids(vid):
            walk(child, stack)

    for decl in view.top_level_decls():
        walk(decl, ())
    return edits


def _fields(
    sorts: dict[str, SyntaxSort], name: str
) -> tuple[tuple[tuple[str, ...], ...], tuple[str, ...]]:
    """A resolved constructor's binders and index fields, in argument order."""
    scopes: tuple[tuple[str, ...], ...] = ()
    references: tuple[str, ...] = ()
    for family, sort in sorts.items():
        if len(sort.variable_sorts) < 2:
            continue
        owner = family.rpartition(".")[0]
        for scope in sort.scopes:
            if name in (
                scope.constructor,
                f"{owner}.{scope.constructor}",
                f"{family}.{scope.constructor}",
            ):
                scopes = scope.binds
        for field in sort.references:
            if name in (
                field.constructor,
                f"{owner}.{field.constructor}",
                f"{family}.{field.constructor}",
            ):
                references = field.sorts
    return scopes, references


def _migrate(view: SchemaView, context: FileContext) -> list[Edit]:
    try:
        return _renumber(view, context)
    except (CompileError, DataTypeError) as error:
        raise MigrationError(str(error)) from error


FEATURE = Feature(
    name="sorted_scopes",
    unit_collectors=(_migrate,),
    once_per_file=True,
    reads_settled=True,
    site_bound=lambda _view: 1,
    semantic="the checked operations and the indices they read now identify a variable sort",
    probes=(
        IdentityProbe(
            name="one-variable-sort",
            source=b"""syntax L
    sorts
        Term : object
    constructors
        Lam : (x : Term).Term -> Term

define closed() : L.Term !{} =
    return L.Term.Lam(L.Term.var(0))
""",
        ),
    ),
)
