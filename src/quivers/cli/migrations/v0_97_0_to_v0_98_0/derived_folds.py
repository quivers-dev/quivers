"""A derived fold folds every field that holds a member of the family's group.

``deriving (Fold)`` for a family generates its catamorphism. v0.97.0 folded
the fields whose type is the family itself and passed every other field as
it was. The target folds a family's whole recursive group, through the type
of each field, which changes the fold of two kinds of family:

* a family in a mutually recursive group, as the terms and the argument
  lists of a first-order language are. The fold takes a carrier for each
  family of the group and a function for each constructor of each, where
  v0.97.0 took those of the one family and passed the fields of the others
  unfolded. One request derives the folds of the group, so a second one is
  refused;
* a family that a field holds inside another type, as ``Node`` does in
  ``Node : Int, List[Rose] -> Rose``. The function receives a ``List[R]``
  where v0.97.0 passed the ``List[Rose]`` unfolded. The call takes the same
  number of arguments, so where ``R`` is ``Rose`` it checks at both releases
  and returns another value.

Any other fold has the carriers, the functions and the values it had.

A function written for the released fold may take apart the field it
receives, so no rewrite of the call alone gives it the target's. The row
writes the released fold beside the declaration that calls it, as the
definition v0.97.0 generated, and the calls name that definition. A
request the group's first one already answers is removed. Each edit has a
note, which names what the target derives.

The written definition's recursion is structural: each call of itself is at a
field of its argument. The target's totality check proves it with total
computations in place of the function arguments, and follows no function a
computation is passed. The definition is thus total on the assumption that
the functions passed in are total, which is the standing of the derived fold
it replaces.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import didactic.api as dx

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    insert_at,
    line_column,
    replace_span,
)
from quivers.cli.migrations._unit import FileContext, MemberRead, MigrationUnit
from quivers.dsl.ast_nodes import (
    Module,
    QiecCaseComputation,
    QiecComputationDecl,
    QiecConstructorPattern,
    QiecFunctionType,
    QiecProductType,
    QiecTypeExpr,
    QiecTypeName,
)
from quivers.dsl.emit import module_to_source
from quivers.dsl.meta import expand_meta
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

__all__: list[str] = []

_CLASS = "Fold"
"""The derived class."""

_MEMBER = "fold"
"""The computation an instance of the class generates."""

_CALLS = {
    "let_call": ("func", "args"),
    "qiec_call_computation": ("callee", "arguments"),
}
"""The calls of a computation, with the fields of the callee and the arguments."""

_BODIES = frozenset({"source_file", "module_decl"})
"""What holds the declarations a definition may be written beside."""


class _Constructor(dx.Model):
    """A constructor of a family, as its fold takes it apart.

    Parameters
    ----------
    name : str
        The constructor, as the flat program names it.
    function : str
        The fold's parameter for it.
    fields : tuple[QiecTypeExpr, ...]
        What the function takes for each field, over the carriers.
    """

    name: str
    function: str
    fields: tuple[dx.Embed[QiecTypeExpr], ...]


def _requests(view: SchemaView) -> list[tuple[str, str]]:
    """Each request of the class in a file: its class vertex and its family."""
    found: list[tuple[str, str]] = []
    parents = {edge.tgt: edge.src for edge in view.schema.edges}
    for vertex in view.schema.vertices:
        if view.kind(vertex.id) != "deriving_class":
            continue
        name = view.field(vertex.id, "name")
        if name is None or view.text(name) != _CLASS:
            continue
        holder = parents[parents[vertex.id]]
        family = view.field(holder, "family") or view.field(holder, "name")
        if family is not None:
            found.append((vertex.id, view.text(family)))
    return sorted(found, key=lambda item: view.span(item[0]))


def _without(view: SchemaView, request: str) -> Edit:
    """Remove a class from its clause, and the clause if it has no other.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    request : str
        The class vertex.

    Returns
    -------
    Edit
        The removal, with the line break of a declaration it empties.
    """
    parents = {edge.tgt: edge.src for edge in view.schema.edges}
    clause = parents[request]
    classes = sorted(view.fields(clause, "classes"), key=view.span)
    if len(classes) > 1:
        place = classes.index(request)
        if place:
            return Edit(
                start=view.span(classes[place - 1])[1],
                end=view.span(request)[1],
                replacement="",
            )
        return Edit(
            start=view.span(request)[0], end=view.span(classes[1])[0], replacement=""
        )
    holder = parents[clause]
    if view.kind(holder) == "deriving_decl":
        start, end = view.span(holder)
        line = view.source.rfind(b"\n", 0, start) + 1
        after = view.source.find(b"\n", start + len(view.source[start:end].rstrip()))
        return Edit(
            start=line,
            end=len(view.source) if after < 0 else after + 1,
            replacement="",
        )
    start, end = view.span(clause)
    return Edit(start=len(view.source[:start].rstrip()), end=end, replacement="")


def _folds(unit: MigrationUnit, path: str) -> dict[str, QiecComputationDecl]:
    """Every fold the program of a file derives, by its flat name.

    Parameters
    ----------
    unit : MigrationUnit
        The unit.
    path : str
        A file of it.

    Returns
    -------
    dict[str, QiecComputationDecl]
        The generated folds.

    Raises
    ------
    QiecDiagnosticError
        If the target's meta phase refuses the program.
    """
    flat = unit.flat_program(path)
    written = {
        statement.name
        for statement in flat.module.statements
        if isinstance(statement, QiecComputationDecl)
    }
    expanded = expand_meta(flat.module, module_name=flat.root_name, file_path=path)
    return {
        statement.name: statement
        for statement in expanded.module.statements
        if isinstance(statement, QiecComputationDecl)
        and statement.name.endswith(f".{_MEMBER}")
        and statement.name not in written
    }


def answered_requests(view: SchemaView, context: FileContext) -> list[Edit]:
    """Remove a request that an earlier one of the same group answers.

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
        The removal of the request the compiler refuses, if the file with
        the earlier request alone derives the instance it asks for.
    """
    requests = _requests(view)
    if len(requests) < 2:
        return []
    checked = context.unit.checked(context.path)
    if (
        checked.failure_code != "qiec-deriving"
        or checked.failure_file is None
        or Path(checked.failure_file).resolve(strict=False)
        != Path(context.path).resolve(strict=False)
    ):
        return []
    for place, (request, family) in enumerate(requests):
        if line_column(view.source, view.span(request)[0])[0] != checked.failure_line:
            continue
        for earlier, first in requests[:place]:
            alone = _alone(view, requests, earlier)
            unit = context.unit.with_sources(
                (item.path, alone if item.path == context.path else item.source)
                for item in context.unit.files
            )
            instances = _folds(unit, context.path)
            instance = f"{family}.{_MEMBER}"
            if any(
                name == instance or name.endswith((f":{instance}", f".{instance}"))
                for name in instances
            ):
                return [
                    _without(view, request).with_(
                        note=f"`{instance}` is derived with the recursive group of "
                        f"`{first}`, whose request answers this one, which is "
                        "removed; it takes a carrier for each family of the group "
                        "and a function for each of their constructors"
                    )
                ]
    return []


def _alone(view: SchemaView, requests: list[tuple[str, str]], kept: str) -> bytes:
    """The file with one request of the class, the others removed."""
    source = view.source
    for request, _ in reversed(requests):
        if request != kept:
            edit = _without(view, request)
            source = source[: edit.start] + source[edit.end :]
    return source


def _group(
    fold: QiecComputationDecl, folds: Mapping[str, QiecComputationDecl]
) -> tuple[QiecComputationDecl, ...]:
    """The folds derived with one, itself included, in the order of their carriers.

    One request derives the folds of a group, which take the same carriers
    and functions and differ in the carrier each returns.

    Parameters
    ----------
    fold : QiecComputationDecl
        A derived fold.
    folds : Mapping[str, QiecComputationDecl]
        Every derived fold of the program.

    Returns
    -------
    tuple[QiecComputationDecl, ...]
        The group's folds.
    """
    order = [binder.name for binder in fold.binders]
    return tuple(
        sorted(
            (
                other
                for other in folds.values()
                if (other.line, other.col) == (fold.line, fold.col)
                and other.binders == fold.binders
                and other.parameters[:-1] == fold.parameters[:-1]
            ),
            key=lambda member: order.index(_carrier(member)),
        )
    )


def _carrier(fold: QiecComputationDecl) -> str:
    """The carrier a fold returns."""
    result = fold.result_type
    if not isinstance(result, QiecTypeName):
        raise MigrationError(f"the derived `{fold.name}` returns no carrier")
    return result.name


def _constructors(
    group: tuple[QiecComputationDecl, ...], fold: QiecComputationDecl
) -> tuple[_Constructor, ...]:
    """The constructors of a fold's own family, with their functions.

    Parameters
    ----------
    group : tuple[QiecComputationDecl, ...]
        The folds derived together.
    fold : QiecComputationDecl
        One of them.

    Returns
    -------
    tuple[_Constructor, ...]
        The constructors, in declaration order.

    Raises
    ------
    MigrationError
        If the derived definition is not a case over the constructors.
    """
    place = 0
    for member in group:
        if not isinstance(member.body, QiecCaseComputation):
            raise MigrationError(f"the derived `{member.name}` is not a case")
        if member.name != fold.name:
            place += len(member.body.branches)
            continue
        found: list[_Constructor] = []
        for branch, parameter in zip(
            member.body.branches, fold.parameters[place:], strict=False
        ):
            pattern, function = branch.pattern, parameter.type_expr
            if not isinstance(pattern, QiecConstructorPattern) or not isinstance(
                function, QiecFunctionType
            ):
                raise MigrationError(f"the derived `{member.name}` is not a case")
            taken = function.parameter
            if len(pattern.arguments) == 0:
                fields: tuple[QiecTypeExpr, ...] = ()
            elif len(pattern.arguments) == 1:
                fields = (taken,)
            elif isinstance(taken, QiecProductType):
                fields = tuple(
                    item for item in taken.components if isinstance(item, QiecTypeExpr)
                )
            else:
                fields = ()
            if len(fields) != len(pattern.arguments):
                raise MigrationError(
                    f"the function of `{pattern.constructor}` in the derived "
                    f"`{member.name}` does not take a value for each field"
                )
            found.append(
                _Constructor(
                    name=pattern.constructor, function=parameter.name, fields=fields
                )
            )
        return tuple(found)
    raise MigrationError(f"`{fold.name}` is not of the group it is derived with")


def _over[Node: dx.Model](node: Node, types: Mapping[str, QiecTypeExpr]) -> Node:
    """A type with the family each carrier stands for in the carrier's place."""
    if isinstance(node, QiecTypeName) and node.name in types:
        return types[node.name]
    changed = {}
    for field in type(node).__field_specs__:
        value = getattr(node, field)
        if isinstance(value, dx.Model):
            changed[field] = _over(value, types)
        elif isinstance(value, tuple):
            changed[field] = tuple(
                _over(item, types) if isinstance(item, dx.Model) else item
                for item in value
            )
    return node.with_(**changed) if changed else node


def _definition(
    name: str,
    group: tuple[QiecComputationDecl, ...],
    fold: QiecComputationDecl,
) -> str:
    """The definition v0.97.0 generated for a fold, under a name of the file's.

    Parameters
    ----------
    name : str
        The definition's name.
    group : tuple[QiecComputationDecl, ...]
        The folds the target derives together.
    fold : QiecComputationDecl
        The one the file reads.

    Returns
    -------
    str
        The declaration's source over the flat program's names, which ends
        in a line break.
    """
    carrier = _carrier(fold)
    families = {_carrier(item): item.parameters[-1].type_expr for item in group}
    statics = [item for item in fold.binders if item.name not in families]
    result = _unused("R", {str(item.name) for item in statics})
    constructors = _constructors(group, fold)
    functions = [f"algebra{place}" for place in range(len(constructors))]
    own = {item.name: item for item in fold.parameters}
    parameters = []
    for constructor, function in zip(constructors, functions, strict=True):
        parameter = own[constructor.function]
        arrow = parameter.type_expr
        if not isinstance(arrow, QiecFunctionType):
            raise MigrationError(f"`{fold.name}` takes `{parameter.name}`, no function")
        fields = tuple(
            QiecTypeName(name=result)
            if _is_carrier(field, carrier)
            else _over(field, families)
            for field in constructor.fields
        )
        if len(fields) > 1:
            taken: QiecTypeExpr = QiecProductType(components=fields)
        else:
            taken = fields[0] if fields else arrow.parameter
        parameters.append(
            parameter.with_(
                name=function,
                type_expr=arrow.with_(
                    parameter=taken, result=QiecTypeName(name=result)
                ),
            )
        )
    binders = tuple(
        item.with_(name=result) if item.name == carrier else item
        for item in fold.binders
        if item.name == carrier or item.name not in families
    )
    header = module_to_source(
        Module(
            statements=(
                fold.with_(
                    name=name,
                    binders=binders,
                    parameters=(*parameters, fold.parameters[-1]),
                    result_type=QiecTypeName(name=result),
                ),
            )
        )
    ).partition("\n")[0]
    again = f"{name}[{', '.join(str(item.name) for item in binders)}]({', '.join(functions)}, "
    lines = [header, f"    case {fold.parameters[-1].name}"]
    for constructor, function in zip(constructors, functions, strict=True):
        names = [f"x{place}" for place in range(len(constructor.fields))]
        lines.append(f"        {constructor.name}({', '.join(names)}) =>")
        passed = []
        for place, field in enumerate(constructor.fields):
            if _is_carrier(field, carrier):
                lines.append(f"            let r{place} <- {again}x{place})")
                passed.append(f"r{place}")
            else:
                passed.append(f"x{place}")
        argument = (
            "unit"
            if not passed
            else passed[0]
            if len(passed) == 1
            else f"({', '.join(passed)})"
        )
        lines.append(f"            {function}({argument})")
    return "\n".join(lines) + "\n"


def _is_carrier(field: QiecTypeExpr, carrier: str) -> bool:
    """Whether a function takes a field as the family's own folded value."""
    return isinstance(field, QiecTypeName) and field.name == carrier


def _holds(node: dx.Model, name: str) -> bool:
    """Whether a type mentions a name."""
    if isinstance(node, QiecTypeName) and node.name == name:
        return True
    return any(
        _holds(item, name)
        for field in type(node).__field_specs__
        for value in (getattr(node, field),)
        for item in (value if isinstance(value, tuple) else (value,))
        if isinstance(item, dx.Model)
    )


def released_folds(view: SchemaView, context: FileContext) -> list[Edit]:
    """Write the released fold beside each declaration that reads a changed one.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the migrated file.
    context : FileContext
        The file's place in the unit, through which the target compiler
        derives its folds.

    Returns
    -------
    list[Edit]
        For each derived fold that changed and that the file reads: a
        definition of the released one after the first declaration that
        reads it, and that definition's name at each read.

    Raises
    ------
    MigrationError
        If a type of the released fold has no name in the file.
    """
    if not any(
        view.kind(vertex.id) == "identifier"
        and view.text(vertex.id).endswith(f".{_MEMBER}")
        for vertex in view.schema.vertices
    ):
        return []
    try:
        folds = _folds(context.unit, context.path)
    except QiecDiagnosticError:
        # The check of the file reports the refusal, and a request that an
        # earlier one answers is removed first.
        return []
    reads: dict[str, list[MemberRead]] = {}
    for read in context.unit.member_reads(context.path, _MEMBER):
        if read.name in folds:
            reads.setdefault(read.name, []).append(read)
    vertices = {
        view.span(vertex.id)[0]: vertex.id
        for vertex in view.schema.vertices
        if view.kind(vertex.id) == "identifier"
    }
    parents = {edge.tgt: edge.src for edge in view.schema.edges}
    taken = {view.text(vertex) for vertex in vertices.values()}
    edits: list[Edit] = []
    for name, found in reads.items():
        fold = folds[name]
        group = _group(fold, folds)
        constructors = _constructors(group, fold)
        carrier = _carrier(fold)
        within = [
            item
            for item in constructors
            if any(
                _holds(field, carrier) and not _is_carrier(field, carrier)
                for field in item.fields
            )
        ]
        if len(group) == 1 and not within:
            continue
        released = [
            read
            for read in found
            if len(group) == 1
            or _arguments(view, parents, vertices[read.start])
            in (None, len(constructors) + 1)
        ]
        if not released:
            continue
        first = released[0]
        helper = _fresh(name, taken)
        line, column = line_column(view.source, first.start)
        text = context.unit.spelled(
            context.path, line, _definition(helper, group, fold)
        )
        advice = _advice(view, first, group, fold, within)
        if text is None:
            raise MigrationError(
                f"line {line}, column {column}: {advice}; the released fold cannot "
                "be written here, since the file has no name for a type it takes"
            )
        for read in released:
            edits.append(
                replace_span(view, vertices[read.start], helper).with_(
                    note=f"{advice}; the call keeps the released fold, which "
                    f"`{helper}` states"
                )
            )
        edits.append(_beside(view, parents, vertices[first.start], first, text))
    return edits


def _arguments(view: SchemaView, parents: dict[str, str], vid: str) -> int | None:
    """How many arguments a call passes the name at a vertex, or ``None``."""
    holder = parents[vid]
    fields = _CALLS.get(view.kind(holder))
    if fields is None or view.field(holder, fields[0]) != vid:
        return None
    return len(view.fields(holder, fields[1]))


def _fresh(name: str, taken: set[str]) -> str:
    """A name for the released fold of a family that nothing in the file has."""
    family = name.rpartition(":")[2].removesuffix(f".{_MEMBER}").rpartition(".")[2]
    stem = f"{family[0].lower()}{family[1:]}_{_MEMBER}"
    fresh = _unused(stem, taken)
    taken.add(fresh)
    return fresh


def _unused(stem: str, taken: set[str]) -> str:
    """The stem, or the first numbered form of it, that no name takes."""
    name, number = stem, 2
    while name in taken:
        name, number = f"{stem}_{number}", number + 1
    return name


def _advice(
    view: SchemaView,
    read: MemberRead,
    group: tuple[QiecComputationDecl, ...],
    fold: QiecComputationDecl,
    within: list[_Constructor],
) -> str:
    """What the target's fold takes, for an author who wants that one.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    read : MemberRead
        A read of the fold.
    group : tuple[QiecComputationDecl, ...]
        The folds derived together.
    fold : QiecComputationDecl
        The one read.
    within : list[_Constructor]
        The constructors with a field that holds the family inside another
        type.

    Returns
    -------
    str
        The sentence, without a final stop.
    """
    written = view.source[read.start : read.end].decode("utf-8")
    if len(group) == 1:
        names = ", ".join(f"`{_plain(item.name)}`" for item in within)
        return (
            f"`{written}` now folds the family inside the other types of the fields "
            f"of {names} as well, which v0.97.0 passed unfolded"
        )
    functions = ", ".join(
        _plain(item.name) for member in group for item in _constructors(group, member)
    )
    statics = ", ".join(str(binder.name) for binder in fold.binders)
    return (
        f"`{written}` now folds its mutually recursive group and is called "
        f"`{written}[{statics}]({functions}, {fold.parameters[-1].name})`, a function "
        "in the place of each constructor, with every field folded; v0.97.0 passed a "
        "field of another family of the group unfolded"
    )


def _plain(name: str) -> str:
    """A constructor's name without the flat program's module prefix."""
    return name.rpartition(":")[2]


def _beside(
    view: SchemaView, parents: dict[str, str], vid: str, read: MemberRead, text: str
) -> Edit:
    """Write a definition after the declaration a name stands in.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    parents : dict[str, str]
        Each vertex's parent.
    vid : str
        The name.
    read : MemberRead
        How the file names the fold.
    text : str
        The definition.

    Returns
    -------
    Edit
        The insertion, at the declaration's indentation.
    """
    declaration = vid
    while view.kind(parents[declaration]) not in _BODIES:
        declaration = parents[declaration]
    start, end = view.span(declaration)
    margin = view.source.rfind(b"\n", 0, start) + 1
    indent = view.source[margin:start].decode("utf-8")
    last = start + len(view.source[start:end].rstrip())
    family = view.source[read.start : read.end].decode().removesuffix(f".{_MEMBER}")
    lines = (
        f"# The fold of {family} alone: it folds the fields of that type and passes "
        "every other field as it is.",
        *text.rstrip("\n").split("\n"),
    )
    return insert_at(last, "\n\n" + "\n".join(f"{indent}{line}" for line in lines))


def site_bound(view: SchemaView) -> int:
    """The sites this feature can rewrite in a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        The requests of the class and the names that read a fold.
    """
    return len(_requests(view)) + sum(
        view.kind(vertex.id) == "identifier"
        and view.text(vertex.id).endswith(f".{_MEMBER}")
        for vertex in view.schema.vertices
    )


FEATURE = Feature(
    name="derived_folds",
    handles=("qiec-deriving",),
    unit_collectors=(answered_requests, released_folds),
    site_bound=site_bound,
    semantic=(
        "a derived fold folds its family's whole recursive group through every "
        "field type at the target, and the rewrite states the released fold, which "
        "the core did not hold as a declaration of the file"
    ),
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
)
