"""Structural views: the equations of a theory as laws of a deduction.

A ``view`` whose codomain is a deduction signature sends each sort of its
domain theory to ``Item`` and each operation to an item term of the
signature:

    view plain_lp : LP -> Sequents
        Structure => Item
        fork(x, y) => fork(plain, x, y)

A deduction (or a deduction signature) that ``extends`` the view is taken
modulo the image of every equation of the view's domain. The domain is
chosen by the author with the theory operations: ``include``, sums over a
shared theory, ``renaming`` and ``hiding``. Each equation keeps the origin
it has in the domain, the theory that declares it.

`structural_views` finds these views in a flat module, and
`read_structural_view` checks one against the composed deduction and reads
it into a `DeductionStructure`:

* every sort of the domain is sent to ``Item``, and the domain has no
  dependent sorts, parameters or rewriting rules;
* every operation with inputs is sent, once, to an application of an atom
  the codomain declares or includes, in which each of the operation's
  variables occurs exactly once and every other name is an atom, and every
  constant is sent, once, to an atom or to such an application without
  variables;
* the templates of two operations never match one term;
* every equation is a *unit law* or *permutative*. A unit law states that a
  binary operation applied to a constant, its unit, and a variable, on one
  side or the other, is that variable. The two sides of a permutative
  equation are applications whose operations and variables agree as
  multisets, so its classes are finite and their members have one size.
  Idempotence and absorption are neither and are refused, naming the
  equation and its origin;
* the unit laws respect the permutative ones
  (`quivers.qiec.structural_laws.StructuralQuotient.incoherence`), so a
  class has one member without units up to the permutative laws;
* the view assumes nothing, since the quotient establishes every equation
  in the deduction's items.

The quotient establishes the view's obligations. It establishes nothing
about an interpretation of the deduction's proofs, which
`quivers.qiec._structural_obligations.check_interpretation_laws` and
`quivers.qiec._structural_obligations.check_index_map_laws` check
separately.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping

from quivers.dsl.ast_nodes import (
    DeductionSignatureDecl,
    DeductionStructure,
    Module,
    ObjectEffectApply,
    ObjectExpr,
    ObjectText,
    StructuralLawDecl,
    StructuralOperationDecl,
    TheoryDecl,
    TypeName,
    ViewDecl,
)
from quivers.dsl.theories import TheoryError, TheoryLayer, TheoryValue
from quivers.dsl.theories.presentation import (
    is_dependent,
    operation_entries,
    sort_parameters,
    sorts_of,
)
from quivers.gat.engine import Json
from quivers.structural.patterns import PatternSyntax

ITEM_SORT = "Item"
"""The sort of a deduction's item terms, the image of every theory sort."""

__all__ = [
    "ITEM_SORT",
    "StructureError",
    "read_structural_view",
    "merge_structures",
    "structural_theories",
    "structural_views",
]


class StructureError(ValueError):
    """A structural view that cannot give a deduction its laws.

    Parameters
    ----------
    message : str
        What is wrong, naming the view, the operation or the equation and
        its origin.
    line, col : int
        Where.
    """

    def __init__(self, message: str, line: int, col: int) -> None:
        super().__init__(message)
        self.message = message
        self.line = line
        self.col = col


def structural_views(module: Module) -> dict[str, ViewDecl]:
    """The views of a flat module whose codomain is a deduction signature.

    Parameters
    ----------
    module : Module
        The module.

    Returns
    -------
    dict of str to ViewDecl
        Each such view by name.
    """
    signatures = {
        statement.name
        for statement in module.statements
        if isinstance(statement, DeductionSignatureDecl)
    }
    return {
        statement.name: statement
        for statement in module.statements
        if isinstance(statement, ViewDecl) and statement.codomain in signatures
    }


def structural_theories(module: Module) -> Callable[[ViewDecl], TheoryValue]:
    """The domains of a module's structural views, elaborated on demand.

    The theories and the other views of the module are elaborated once, in
    source order, by a theory layer of their own, the first time a domain
    is asked for.

    Parameters
    ----------
    module : Module
        The flat module.

    Returns
    -------
    Callable
        The domain theory of a view.

    Raises
    ------
    StructureError
        From the returned callable, if the theory layer refuses a theory
        the domain depends on, or the domain is not a theory.
    """
    structural = structural_views(module)
    layer: list[TheoryLayer] = []

    def domain(view: ViewDecl) -> TheoryValue:
        if not layer:
            built = TheoryLayer()
            try:
                for statement in module.statements:
                    if isinstance(statement, TheoryDecl) or (
                        isinstance(statement, ViewDecl)
                        and statement.name not in structural
                    ):
                        built.declare(statement)
            except TheoryError as error:
                raise StructureError(error.message, error.line, error.col) from error
            layer.append(built)
        found = layer[0].theories.get(view.domain)
        if found is None:
            raise StructureError(
                f"view {view.name!r}: {view.domain!r} is not a theory declared "
                "before this point",
                view.line,
                view.col,
            )
        return found

    return domain


_STATE_AS_RULES = (
    "The chart keeps one entry per class and enumerates a class's members, "
    "which an idempotence or absorption law makes infinite; state such a "
    "law as rules of the deduction, which derive the items it relates"
)
"""What a refusal of an inadmissible law tells its author to do instead."""


def _object(
    pattern: PatternSyntax,
    variables: Mapping[str, str],
    atoms: frozenset[str],
    where: str,
    root: bool = True,
) -> ObjectExpr:
    """An item term written in a view, as a deduction pattern.

    Below its head a template may also hold data: a constructor of a data
    type, applied or not, or a string. The deduction's data inference types
    each such position by the slot it fills and refuses a name that is no
    atom, no constructor of that slot's type and no variable.

    Parameters
    ----------
    pattern : PatternSyntax
        The written term.
    variables : Mapping of str to str
        The operation's variables and the names they are renamed to.
    atoms : frozenset of str
        The atoms in scope.
    where : str
        The mapping, for refusals.
    root : bool
        Whether the term is the image itself, whose head is an atom.

    Returns
    -------
    ObjectExpr
        The pattern: applications are `ObjectEffectApply`, names are
        `TypeName`, strings are `ObjectText`.

    Raises
    ------
    StructureError
        If the image's head is not an atom of the codomain, or the term
        has a form a deduction pattern cannot write.
    """
    if pattern.kind == "name":
        return TypeName(
            name=variables.get(pattern.name, pattern.name),
            line=pattern.line,
            col=pattern.col,
        )
    if pattern.kind == "leaf" and isinstance(pattern.leaf, int):
        return TypeName(name=str(pattern.leaf), line=pattern.line, col=pattern.col)
    if pattern.kind == "leaf" and isinstance(pattern.leaf, str):
        return ObjectText(value=pattern.leaf, line=pattern.line, col=pattern.col)
    if pattern.kind == "apply":
        if root and pattern.name not in atoms:
            raise StructureError(
                f"{where}: {pattern.name!r} is not an atom of the codomain",
                pattern.line,
                pattern.col,
            )
        return ObjectEffectApply(
            effect=pattern.name,
            args=tuple(
                _object(item, variables, atoms, where, root=False)
                for item in pattern.args
            ),
            line=pattern.line,
            col=pattern.col,
        )
    raise StructureError(
        f"{where}: the image of an operation is an application of an atom to the "
        "operation's variables and to data",
        pattern.line,
        pattern.col,
    )


def _names(expr: ObjectExpr) -> Iterable[str]:
    """Every identifier a deduction pattern mentions, with repetitions.

    Parameters
    ----------
    expr : ObjectExpr
        A pattern built by `_object`.

    Yields
    ------
    str
        Each identifier occurrence.
    """
    if isinstance(expr, TypeName):
        yield expr.name
    elif isinstance(expr, ObjectEffectApply):
        for item in expr.args:
            yield from _names(item)


def _unifiable(left: ObjectExpr, right: ObjectExpr, holes: frozenset[str]) -> bool:
    """Whether two linear templates with disjoint variables have a common instance.

    Parameters
    ----------
    left, right : ObjectExpr
        The templates.
    holes : frozenset of str
        Their variables.

    Returns
    -------
    bool
        Whether some term matches both.
    """
    if isinstance(left, TypeName) and left.name in holes:
        return True
    if isinstance(right, TypeName) and right.name in holes:
        return True
    if isinstance(left, ObjectEffectApply) and isinstance(right, ObjectEffectApply):
        return (
            left.effect == right.effect
            and len(left.args) == len(right.args)
            and all(
                _unifiable(a, b, holes)
                for a, b in zip(left.args, right.args, strict=True)
            )
        )
    if isinstance(left, TypeName) and isinstance(right, TypeName):
        return left.name == right.name
    if isinstance(left, ObjectText) and isinstance(right, ObjectText):
        return left.value == right.value
    return False


def _operations_of(term: Json) -> Iterable[str]:
    """The operations of a serialized term, with repetitions.

    Parameters
    ----------
    term : Json
        A term in panproto's serialized shape.

    Yields
    ------
    str
        Each operation occurrence.
    """
    if isinstance(term, dict):
        application = term.get("App")
        if isinstance(application, dict):
            yield str(application.get("op"))
            arguments = application.get("args")
            for item in arguments if isinstance(arguments, list) else []:
                yield from _operations_of(item)


def _variables_of(term: Json) -> Iterable[str]:
    """The variables of a serialized term, with repetitions.

    Parameters
    ----------
    term : Json
        A term in panproto's serialized shape.

    Yields
    ------
    str
        Each variable occurrence.
    """
    if isinstance(term, dict):
        if "Var" in term:
            yield str(term["Var"])
            return
        application = term.get("App")
        if isinstance(application, dict):
            arguments = application.get("args")
            for item in arguments if isinstance(arguments, list) else []:
                yield from _variables_of(item)


def _is_unit_law(lhs: Json, rhs: Json) -> bool:
    """Whether an equation states that a constant is a unit of a binary operation.

    Parameters
    ----------
    lhs, rhs : Json
        Its sides, in panproto's serialized shape.

    Returns
    -------
    bool
        Whether one side is a variable and the other a binary operation
        applied to that variable and to a constant, in either order.
    """
    for kept, applied in ((lhs, rhs), (rhs, lhs)):
        if not (isinstance(kept, dict) and "Var" in kept):
            continue
        application = applied.get("App") if isinstance(applied, dict) else None
        if not isinstance(application, dict):
            continue
        arguments = application["args"]
        assert isinstance(arguments, list)
        constants = [
            isinstance(item, dict)
            and isinstance(inner := item.get("App"), dict)
            and not inner["args"]
            for item in arguments
        ]
        if len(arguments) == 2 and any(
            constants[slot] and arguments[1 - slot] == kept for slot in (0, 1)
        ):
            return True
    return False


def _fresh(name: str, taken: set[str]) -> str:
    """A variable name that no atom and no earlier variable uses.

    Parameters
    ----------
    name : str
        The name as declared.
    taken : set of str
        The names in use, extended with the result.

    Returns
    -------
    str
        ``name`` in upper case, suffixed by a number when needed.
    """
    base = name.upper()
    candidate = base
    index = 1
    while candidate in taken:
        candidate = f"{base}{index}"
        index += 1
    taken.add(candidate)
    return candidate


def read_structural_view(
    view: ViewDecl,
    domain: TheoryValue,
    visible: frozenset[str],
    taken: Iterable[str],
) -> DeductionStructure:
    """Check a structural view and read its laws for one deduction.

    Parameters
    ----------
    view : ViewDecl
        The view.
    domain : TheoryValue
        Its domain theory.
    visible : frozenset of str
        The atoms the view's codomain declares or includes, which the
        templates may use.
    taken : Iterable of str
        Every symbol of the composed deduction, from which the laws'
        variables are renamed apart.

    Returns
    -------
    DeductionStructure
        The operations with their templates, and the laws with their origins.

    Raises
    ------
    StructureError
        If a check in the module docstring fails.
    """
    where = f"view {view.name!r}"
    theory = domain.theory
    if domain.parameters:
        raise StructureError(
            f"{where}: {domain.name!r} is a generic theory; instantiate it before "
            "taking its equations as structural laws",
            view.line,
            view.col,
        )
    if is_dependent(theory) or any(sort_parameters(theory).values()):
        raise StructureError(
            f"{where}: {domain.name!r} has dependent sorts; a structural law relates "
            "items of one sort",
            view.line,
            view.col,
        )
    rules = [member for member in domain.members if member.kind == "rule"]
    if rules:
        raise StructureError(
            f"{where}: {rules[0].name!r} of {rules[0].origin!r} is a rewriting "
            "rule; a deduction is taken modulo equations only",
            rules[0].line,
            rules[0].col,
        )
    if view.assumptions:
        assumption = view.assumptions[0]
        raise StructureError(
            f"{where}: a view into a deduction signature assumes nothing; the "
            f"deduction is taken modulo {assumption.equation!r}, which establishes it",
            assumption.line,
            assumption.col,
        )
    for equation in theory.eqs:
        assert isinstance(equation, dict)
        flat = str(equation["name"])
        member = domain.member("eq", flat)
        origin = member.origin if member is not None else domain.name
        local = member.local if member is not None else flat
        line = member.line if member is not None else view.line
        col = member.col if member is not None else view.col
        lhs, rhs = equation["lhs"], equation["rhs"]
        described = f"equation {local!r} of {origin!r}"
        if _is_unit_law(lhs, rhs):
            continue
        for side in (lhs, rhs):
            if not (isinstance(side, dict) and "App" in side):
                raise StructureError(
                    f"{where}: {described} has a variable as a side and is no unit "
                    "law, so its classes need not be finite; a structural law is "
                    "permutative, with operations on both sides, or states that "
                    "a binary operation applied to a constant and a variable is "
                    f"the variable. {_STATE_AS_RULES}",
                    line,
                    col,
                )
        if Counter(_operations_of(lhs)) != Counter(_operations_of(rhs)):
            raise StructureError(
                f"{where}: {described} is not permutative: its sides apply "
                f"different operations, so its classes need not be finite. "
                f"{_STATE_AS_RULES}",
                line,
                col,
            )
        if Counter(_variables_of(lhs)) != Counter(_variables_of(rhs)):
            raise StructureError(
                f"{where}: {described} is not permutative: its sides use "
                "different variables or the same variable a different number of "
                f"times, so its classes need not be finite. {_STATE_AS_RULES}",
                line,
                col,
            )
    sorts = set(sorts_of(theory))
    entries = operation_entries(theory)
    sent_sorts: set[str] = set()
    templates: dict[str, StructuralOperationDecl] = {}
    names_in_use = set(taken)
    for mapping in view.mappings:
        source = mapping.source
        if source.kind == "name" and source.name in sorts:
            if source.name in sent_sorts:
                raise StructureError(
                    f"{where} sends the sort {source.name!r} twice",
                    mapping.line,
                    mapping.col,
                )
            if mapping.target.kind != "name" or mapping.target.name != ITEM_SORT:
                raise StructureError(
                    f"{where}: the sort {source.name!r} is sent to {ITEM_SORT}, the "
                    "sort of the deduction's item terms",
                    mapping.line,
                    mapping.col,
                )
            sent_sorts.add(source.name)
            continue
        if source.kind not in ("name", "apply") or source.name not in entries:
            raise StructureError(
                f"{where}: {source.name!r} is no sort or operation of "
                f"{domain.name!r}; an operation is written applied to its "
                "variables, as in `fork(x, y) => fork(plain, x, y)`",
                mapping.line,
                mapping.col,
            )
        entry = entries[source.name]
        inputs = entry["inputs"] if isinstance(entry, dict) else []
        assert isinstance(inputs, list)
        names = [argument.name for argument in source.args]
        if (
            len(names) != len(inputs)
            or any(argument.kind != "name" for argument in source.args)
            or len(set(names)) != len(names)
        ):
            raise StructureError(
                f"{where}: {source.name!r} takes {len(inputs)} inputs; write it "
                "applied to that many distinct variables",
                mapping.line,
                mapping.col,
            )
        if source.name in templates:
            raise StructureError(
                f"{where} sends the operation {source.name!r} twice",
                mapping.line,
                mapping.col,
            )
        renamed = {name: _fresh(name, names_in_use) for name in names}
        operation = f"{where}, operation {source.name!r}"
        template = _object(mapping.target, renamed, visible, operation)
        if not isinstance(template, ObjectEffectApply) and not (
            not inputs and isinstance(template, TypeName) and template.name in visible
        ):
            raise StructureError(
                f"{operation}: its image is "
                + (
                    "an application of an atom"
                    if inputs
                    else "an atom or its application"
                )
                + f" of {view.codomain!r}",
                mapping.line,
                mapping.col,
            )
        used = Counter(name for name in _names(template) if name in renamed.values())
        for name in names:
            if used[renamed[name]] != 1:
                raise StructureError(
                    f"{operation}: the variable {name!r} occurs "
                    f"{used[renamed[name]]} times in the image; each input occurs "
                    "exactly once, so that the image determines the arguments",
                    mapping.line,
                    mapping.col,
                )
        member = domain.member("op", source.name)
        templates[source.name] = StructuralOperationDecl(
            name=source.name,
            origin=member.origin if member is not None else domain.name,
            template=template,
            holes=tuple(renamed[name] for name in names),
            line=mapping.line,
            col=mapping.col,
        )
    for sort in sorted(sorts - sent_sorts):
        raise StructureError(
            f"{where} does not send the sort {sort!r}", view.line, view.col
        )
    for name in entries:
        if name not in templates:
            raise StructureError(
                f"{where} does not send the operation {name!r}", view.line, view.col
            )
    ordered = list(templates.values())
    for index, first in enumerate(ordered):
        for second in ordered[index + 1 :]:
            holes = frozenset((*first.holes, *second.holes))
            if _unifiable(first.template, second.template, holes):
                raise StructureError(
                    f"{where}: the images of {first.name!r} and {second.name!r} "
                    "match a common term, so an item would not determine its "
                    "operation",
                    second.line,
                    second.col,
                )
    laws: list[StructuralLawDecl] = []
    for equation in theory.eqs:
        assert isinstance(equation, dict)
        flat = str(equation["name"])
        member = domain.member("eq", flat)
        origin = member.origin if member is not None else domain.name
        local = member.local if member is not None else flat
        line = member.line if member is not None else view.line
        col = member.col if member is not None else view.col
        lhs, rhs = equation["lhs"], equation["rhs"]
        # A unit law has its one variable on both sides, and the sides of a
        # permutative law have the same variables.
        variables = list(dict.fromkeys(_variables_of(lhs)))
        renamed = {name: _fresh(name, names_in_use) for name in variables}

        def image(term: Json) -> ObjectExpr:
            if isinstance(term, dict) and "Var" in term:
                return TypeName(name=renamed[str(term["Var"])], line=line, col=col)
            assert isinstance(term, dict)
            application = term["App"]
            assert isinstance(application, dict)
            operation = templates[str(application["op"])]
            arguments = application["args"]
            assert isinstance(arguments, list)
            values = dict(
                zip(operation.holes, (image(item) for item in arguments), strict=True)
            )
            return _substituted(operation.template, values)

        laws.append(
            StructuralLawDecl(
                name=flat,
                origin=origin,
                local=local,
                variables=tuple(renamed[name] for name in variables),
                lhs=image(lhs),
                rhs=image(rhs),
                line=line,
                col=col,
            )
        )
    return DeductionStructure(
        view=view.name,
        theory=domain.name,
        codomain=view.codomain,
        operations=tuple(ordered),
        laws=tuple(laws),
        line=view.line,
        col=view.col,
    )


def _substituted(template: ObjectExpr, values: Mapping[str, ObjectExpr]) -> ObjectExpr:
    """A template with its variables replaced.

    Parameters
    ----------
    template : ObjectExpr
        The template.
    values : Mapping of str to ObjectExpr
        A value for each variable.

    Returns
    -------
    ObjectExpr
        The instance.
    """
    if isinstance(template, TypeName):
        return values.get(template.name, template)
    if isinstance(template, ObjectEffectApply):
        return template.with_(
            args=tuple(_substituted(item, values) for item in template.args)
        )
    return template


def merge_structures(
    structures: Iterable[DeductionStructure],
) -> tuple[tuple[StructuralOperationDecl, ...], tuple[StructuralLawDecl, ...]]:
    """The operations and laws of several structural views, identified by origin.

    Two views may share an operation of one origin, such as ``fork`` of a
    base theory that both domains include, when they send it to the same
    template; they then share the equations of that origin too.

    Parameters
    ----------
    structures : Iterable of DeductionStructure
        The views' structures, in order.

    Returns
    -------
    tuple of two tuples
        Every operation once, and every law once.

    Raises
    ------
    StructureError
        If two views send one operation to different templates, or the
        templates of two different operations match a common term.
    """
    operations: dict[tuple[str, str], tuple[StructuralOperationDecl, str]] = {}
    laws: dict[tuple[str, str], StructuralLawDecl] = {}
    for structure in structures:
        for operation in structure.operations:
            key = (operation.origin, operation.name)
            earlier = operations.get(key)
            if earlier is None:
                for other, view in operations.values():
                    holes = frozenset((*other.holes, *operation.holes))
                    if _unifiable(other.template, operation.template, holes):
                        raise StructureError(
                            f"views {view!r} and {structure.view!r} send "
                            f"{other.name!r} of {other.origin!r} and "
                            f"{operation.name!r} of {operation.origin!r} to "
                            "templates that match a common term",
                            operation.line,
                            operation.col,
                        )
                operations[key] = (operation, structure.view)
                continue
            if _renamed_apart(earlier[0]) != _renamed_apart(operation):
                raise StructureError(
                    f"views {earlier[1]!r} and {structure.view!r} send the operation "
                    f"{operation.name!r} of {operation.origin!r} to different templates",
                    operation.line,
                    operation.col,
                )
        for law in structure.laws:
            laws.setdefault((law.origin, law.local), law)
    return (
        tuple(operation for operation, _ in operations.values()),
        tuple(laws.values()),
    )


def _renamed_apart(operation: StructuralOperationDecl) -> ObjectExpr:
    """An operation's template with its variables numbered by input.

    Parameters
    ----------
    operation : StructuralOperationDecl
        The operation.

    Returns
    -------
    ObjectExpr
        The template with the ``k``-th input's variable named ``"k"``,
        without positions, so that two views' templates compare by shape.
    """
    numbered = {
        hole: TypeName(name=str(index)) for index, hole in enumerate(operation.holes)
    }
    return _stripped(_substituted(operation.template, numbered))


def _stripped(expr: ObjectExpr) -> ObjectExpr:
    """A pattern without source positions.

    Parameters
    ----------
    expr : ObjectExpr
        A pattern built by `_object`.

    Returns
    -------
    ObjectExpr
        The same pattern with every line and column zero.
    """
    if isinstance(expr, ObjectEffectApply):
        return ObjectEffectApply(
            effect=expr.effect, args=tuple(_stripped(item) for item in expr.args)
        )
    if isinstance(expr, TypeName):
        return TypeName(name=expr.name)
    return expr
