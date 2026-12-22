"""Describe the first-order data types a deduction's items hold.

An item constructor's slot holds a chart position (``Int``), an item
(``Item``), a string (``String``), or a value of a declared data type, such
as a logic's ``Formula`` or a functor parameter's ``F.Formula``. A data
slot's type must be *first-order data*: a closed application of a declared
family without indices, whose constructors bind nothing locally, return the
family at its own parameters, and have fields that are ``Int``, ``String``
or first-order data again. Such a value is a finite tree of constructors,
integers and strings, so equality, hashing and rendering are determined by
the description, and a rule can match it by its constructors, and a string
by its text, as it matches an item.

`describe_data` resolves every data slot of a deduction once, on the flat
program, and records the description closed under field types on the
deduction (`DeductionDecl.data`). Every engine reads that description: the
rule presentation adds the constructors to its closed term sort, the
checked elaboration types the item family's fields and derives equality
from it, and the witness bridge reads and writes values by it.

Every other type is refused, with the property it lacks: ``Real`` (its
equality is not reflexive, so it cannot decide which items are one), ``Bool``
(a value, not a constructor; a two-constructor family states the same data),
and function, tensor, record, variant, and indexed types. A real-valued
payload belongs in an item's weight, which is compared by its semiring, not
in a slot that decides the item's identity.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import NoReturn

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    INT_FIELD,
    TEXT_FIELD,
    DataSlot,
    DeductionDataConstructor,
    DeductionDataSlot,
    DeductionDataType,
    DeductionDecl,
    DeductionItemConstructor,
    LexiconCategoryFixed,
    ObjectEffectApply,
    ObjectExpr,
    ObjectProduct,
    ObjectSlash,
    ObjectText,
    QiecFamilyConstructor,
    QiecFamilyDecl,
    QiecTypeApplication,
    QiecTypeBinder,
    QiecTypeExpr,
    QiecTypeKind,
    QiecTypeName,
    SequentRule,
    Statement,
    SyntaxDecl,
    TypeName,
)
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.compiler.structural import _signature_from_declaration
from quivers.dsl.compiler._deduction_positions import (
    is_pattern_variable,
    pattern_arguments,
    pattern_symbol,
)
from quivers.qiec.names import member_name
from quivers.qiec.types import INT, REAL, STRING
from quivers.structural.families import data_value_type


class DataTypeError(ValueError):
    """A data slot whose type is not first-order data.

    Parameters
    ----------
    message : str
        What is wrong.
    line : int
        Where.
    col : int
        Where.
    """

    def __init__(self, message: str, line: int, col: int) -> None:
        super().__init__(message)
        self.line = line
        self.col = col


type _Where = tuple[int, int]
"""The source line and column a diagnostic blames."""


def type_key(type_expr: QiecTypeExpr, where: _Where) -> str:
    """Write a slot's type canonically.

    Parameters
    ----------
    type_expr : QiecTypeExpr
        A type name or a type application.
    where : tuple[int, int]
        The declaration that writes the type, which a refusal blames.

    Returns
    -------
    str
        ``Name`` or ``Name[Arg, ...]`` with each argument written the same way.

    Raises
    ------
    DataTypeError
        If the type is neither a name nor an application of types.
    """
    if isinstance(type_expr, QiecTypeName):
        return type_expr.name
    if isinstance(type_expr, QiecTypeApplication) and not type_expr.indices:
        arguments: list[str] = []
        for argument in type_expr.static_arguments:
            if not isinstance(argument, QiecTypeExpr):
                raise DataTypeError(
                    f"{type_expr.constructor!r} is applied to an index, and a "
                    "deduction's data slot holds a type of values without indices",
                    *where,
                )
            arguments.append(type_key(argument, where))
        return f"{type_expr.constructor}[{', '.join(arguments)}]"
    raise DataTypeError(
        f"a deduction's data slot holds a declared family, not a "
        f"{type(type_expr).__name__}",
        *where,
    )


_REFUSED_PRIMITIVES: Mapping[str, str] = {
    "Real": (
        "its equality is not reflexive (NaN differs from itself), so it "
        "cannot decide which items are one; a real payload belongs in the "
        "item's weight"
    ),
    "Bool": (
        "it is a primitive value, not a constructor; declare a family with two "
        "constructors for the same data"
    ),
    "Nat": "it is an index sort; use Int",
}


class DataRefusal(dx.Model):
    """A presented family a slot cannot hold, with the reason.

    Attributes
    ----------
    family : str
        The family's name.
    reason : str
        Why no slot holds it.
    """

    family: str
    reason: str


class DataFamilies(dx.Model):
    """The families a deduction's data slots may name, in one flat program.

    Attributes
    ----------
    families : tuple[QiecFamilyDecl, ...]
        Every declared family, and every object sort of a term syntax
        presented as the family elaboration declares for it
        (`syntax_families`).
    refusals : tuple[DataRefusal, ...]
        Each presented family a slot cannot hold, with the reason.
    """

    families: tuple[QiecFamilyDecl, ...] = ()
    refusals: tuple[DataRefusal, ...] = ()


def data_families(statements: Iterable[Statement]) -> DataFamilies:
    """Collect the families a flat program's deductions may hold.

    Parameters
    ----------
    statements : Iterable[Statement]
        The flat program's statements.

    Returns
    -------
    DataFamilies
        Its families, with each term syntax's object sorts presented as
        families (`syntax_families`).

    Raises
    ------
    DataTypeError
        If a term syntax does not build (a duplicate or unknown sort).
    """
    families: list[QiecFamilyDecl] = []
    refusals: list[DataRefusal] = []
    for statement in statements:
        if isinstance(statement, QiecFamilyDecl):
            families.append(statement)
        elif (
            isinstance(statement, SyntaxDecl)
            and not statement.vertex_kinds
            and not statement.edge_kinds
        ):
            presented, refused = syntax_families(statement)
            families.extend(presented)
            refusals.extend(refused)
    return DataFamilies(families=tuple(families), refusals=tuple(refusals))


def syntax_families(
    syntax: SyntaxDecl,
) -> tuple[tuple[QiecFamilyDecl, ...], tuple[DataRefusal, ...]]:
    """Present a term syntax's object sorts as the families they elaborate to.

    Elaboration declares each object sort ``S`` of a syntax ``Sig`` as the
    closed family ``Sig.S`` (`quivers.structural.families`), with one
    constructor per syntax constructor into ``S`` and one field per
    argument: an object argument is a field of its sort's family, a data
    argument a field of the data sort's value type, and an index argument
    an ``Int``. A slot reads that family as it reads a declared one, so
    an item holds a syntax term and two items are one exactly when their
    terms are built alike.

    Parameters
    ----------
    syntax : SyntaxDecl
        A term syntax, with no vertex or edge kinds.

    Returns
    -------
    tuple[QiecFamilyDecl, ...]
        One family per object sort.
    tuple[DataRefusal, ...]
        The families a slot cannot hold, each with the reason: every sort
        of a syntax that states equations, and a sort with a constructor
        that binds variables.

    Raises
    ------
    DataTypeError
        If the syntax does not build.
    """
    try:
        signature = _signature_from_declaration(syntax)
    except CompileError as error:
        raise DataTypeError(error.message, error.line, error.col) from error
    kinds = {sort.name: sort.kind for sort in syntax.sorts}

    def field(sort: str) -> QiecTypeExpr:
        if kinds[sort] == "object":
            return QiecTypeName(name=member_name(syntax.name, sort))
        value = data_value_type(signature, sort)
        if value == STRING:
            return QiecTypeName(name=TEXT_FIELD)
        if value == INT:
            return QiecTypeName(name=INT_FIELD)
        if value == REAL:
            return QiecTypeName(name="Real")
        return QiecTypeName(name=member_name(syntax.name, sort))

    families: list[QiecFamilyDecl] = []
    refusals: list[DataRefusal] = []
    for sort in syntax.sorts:
        if sort.kind != "object":
            continue
        name = member_name(syntax.name, sort.name)
        constructors = tuple(
            constructor
            for constructor in syntax.constructors
            if constructor.codomain == sort.name
        )
        binding = next(
            (
                constructor
                for constructor in constructors
                if any(argument.binds for argument in constructor.arguments)
            ),
            None,
        )
        if syntax.equations:
            refusals.append(
                DataRefusal(
                    family=name,
                    reason=f"syntax {syntax.name!r} states equations, so terms built "
                    "differently may be equal, and a slot tells items apart by how "
                    "their terms are built",
                )
            )
        elif binding is not None:
            refusals.append(
                DataRefusal(
                    family=name,
                    reason=f"its constructor {binding.name!r} binds a variable, and "
                    "a slot holds a syntax term only when no constructor of its "
                    "sort binds",
                )
            )
        families.append(
            QiecFamilyDecl(
                name=name,
                result_kind=QiecTypeKind(),
                constructors=tuple(
                    QiecFamilyConstructor(
                        name=constructor.name,
                        arguments=tuple(
                            field(argument.sort) for argument in constructor.arguments
                        ),
                        result=QiecTypeName(name=name),
                        line=constructor.line,
                        col=constructor.col,
                    )
                    for constructor in constructors
                ),
                line=sort.line,
                col=sort.col,
            )
        )
    return tuple(families), tuple(refusals)


class _Describer:
    """Resolve data types against one flat program's families.

    Parameters
    ----------
    families : DataFamilies
        The program's families.
    """

    def __init__(self, families: DataFamilies) -> None:
        self.families = {family.name: family for family in families.families}
        self.refusals = {
            refusal.family: refusal.reason for refusal in families.refusals
        }
        self.described: dict[str, DeductionDataType] = {}

    def field_key(self, type_expr: QiecTypeExpr, culprit: str, where: _Where) -> str:
        """Resolve one field or slot type to its key, describing it if data.

        Parameters
        ----------
        type_expr : QiecTypeExpr
            The type.
        culprit : str
            The slot or field the type belongs to, for diagnostics.
        where : tuple[int, int]
            The declaration that writes the type, which a refusal blames.

        Returns
        -------
        str
            ``"Int"``, ``"String"``, or the key of a described data type.

        Raises
        ------
        DataTypeError
            If the type is not first-order data.
        """
        if isinstance(type_expr, QiecTypeName) and type_expr.name in (
            INT_FIELD,
            TEXT_FIELD,
        ):
            return type_expr.name
        if (
            isinstance(type_expr, QiecTypeName)
            and type_expr.name in _REFUSED_PRIMITIVES
        ):
            raise DataTypeError(
                f"{culprit} has type {type_expr.name}, which a deduction's item "
                f"cannot hold: {_REFUSED_PRIMITIVES[type_expr.name]}",
                *where,
            )
        key = type_key(type_expr, where)
        if key not in self.described:
            self.describe(type_expr, key, culprit, where)
        return key

    def describe(
        self, type_expr: QiecTypeExpr, key: str, culprit: str, where: _Where
    ) -> None:
        """Describe a data type and, recursively, its field types.

        Parameters
        ----------
        type_expr : QiecTypeExpr
            The type.
        key : str
            Its key.
        culprit : str
            The slot or field the type belongs to, for diagnostics.
        where : tuple[int, int]
            The declaration that writes the type, which a refusal blames.

        Raises
        ------
        DataTypeError
            If the type, or a field type reached from it, is not first-order
            data.
        """
        name = (
            type_expr.name
            if isinstance(type_expr, QiecTypeName)
            else type_expr.constructor
            if isinstance(type_expr, QiecTypeApplication)
            else ""
        )
        arguments = (
            type_expr.static_arguments
            if isinstance(type_expr, QiecTypeApplication)
            else ()
        )
        family = self.families.get(name)
        if name in self.refusals:
            raise DataTypeError(
                f"{culprit} has type {key}, which a slot cannot hold: "
                f"{self.refusals[name]}",
                *where,
            )
        if family is None:
            raise DataTypeError(
                f"{culprit} has type {key}, which is not a declared family; a "
                "deduction's item holds Int, Item, or first-order data",
                *where,
            )
        if family.indices:
            raise DataTypeError(
                f"{culprit} has type {key}, an indexed family, whose values are not "
                "first-order data of one type",
                *where,
            )
        if len(family.parameters) != len(arguments) or not all(
            isinstance(binder, QiecTypeBinder) for binder in family.parameters
        ):
            raise DataTypeError(
                f"{culprit} has type {key}, but {family.name!r} takes "
                f"{len(family.parameters)} type parameters",
                *where,
            )
        substitution = {
            binder.name: argument
            for binder, argument in zip(family.parameters, arguments, strict=True)
            if isinstance(binder, QiecTypeBinder) and isinstance(argument, QiecTypeExpr)
        }
        # Recorded before the fields are read, so a recursive field finds it.
        self.described[key] = DeductionDataType(key=key, type=type_expr)
        constructors: list[DeductionDataConstructor] = []
        for constructor in family.constructors:
            owner = f"constructor {constructor.name!r} of {key}"
            if constructor.binders:
                raise DataTypeError(
                    f"{culprit} has type {key}, whose {owner} binds static "
                    "variables of its own, so its values are not first-order data",
                    constructor.line,
                    constructor.col,
                )
            if _substituted(constructor.result, {}) != _substituted(
                _applied(family), {}
            ):
                raise DataTypeError(
                    f"{culprit} has type {key}, whose {owner} refines the family's "
                    "result type, so its values are not first-order data of one type",
                    constructor.line,
                    constructor.col,
                )
            constructors.append(
                DeductionDataConstructor(
                    name=constructor.name,
                    fields=tuple(
                        self.field_key(
                            _substituted(field, substitution),
                            f"field {position} of {owner}",
                            (constructor.line, constructor.col),
                        )
                        for position, field in enumerate(constructor.arguments, 1)
                    ),
                )
            )
        self.described[key] = DeductionDataType(
            key=key, type=type_expr, constructors=tuple(constructors)
        )


def _applied(family: QiecFamilyDecl) -> QiecTypeExpr:
    """The family applied to its own parameters.

    Parameters
    ----------
    family : QiecFamilyDecl
        The family.

    Returns
    -------
    QiecTypeExpr
        ``F`` or ``F[a, b]``.
    """
    if not family.parameters:
        return QiecTypeName(name=family.name)
    return QiecTypeApplication(
        constructor=family.name,
        static_arguments=tuple(
            QiecTypeName(name=binder.name)
            for binder in family.parameters
            if isinstance(binder, QiecTypeBinder)
        ),
    )


def _substituted(
    type_expr: QiecTypeExpr, substitution: Mapping[str, QiecTypeExpr]
) -> QiecTypeExpr:
    """Replace type parameters by arguments and drop source positions.

    Parameters
    ----------
    type_expr : QiecTypeExpr
        A field type.
    substitution : Mapping[str, QiecTypeExpr]
        The family's parameters' arguments.

    Returns
    -------
    QiecTypeExpr
        The type at the arguments, without positions, so two equal types
        compare equal.
    """
    if isinstance(type_expr, QiecTypeName):
        found = substitution.get(type_expr.name)
        return QiecTypeName(name=type_expr.name) if found is None else found
    if isinstance(type_expr, QiecTypeApplication):
        return QiecTypeApplication(
            constructor=type_expr.constructor,
            static_arguments=tuple(
                _substituted(argument, substitution)
                if isinstance(argument, QiecTypeExpr)
                else argument
                for argument in type_expr.static_arguments
            ),
            indices=type_expr.indices,
        )
    return type_expr


def slot_key(slot: QiecTypeExpr, where: _Where) -> str:
    """The key a data slot's type is described under.

    Parameters
    ----------
    slot : QiecTypeExpr
        A data slot's type.
    where : tuple[int, int]
        The item constructor that declares the slot.

    Returns
    -------
    str
        Its canonical key.
    """
    return type_key(_substituted(slot, {}), where)


def describe_data(
    statements: tuple[Statement, ...], deduction: DeductionDecl
) -> DeductionDecl:
    """Record the data types a deduction's item slots hold.

    Parameters
    ----------
    statements : tuple[Statement, ...]
        The flat program's statements, which declare the families.
    deduction : DeductionDecl
        A deduction, composed.

    Returns
    -------
    DeductionDecl
        The deduction with ``data`` describing every data type its slots
        reach, in the order a depth-first walk from the slots reaches them,
        and its patterns typed (`type_patterns`), which also finds the
        implicit slots a string fills.

    Raises
    ------
    DataTypeError
        If a data slot's type, or a field type reached from it, is not
        first-order data.
    """
    data_slots = [
        (constructor, position, slot.type)
        for constructor in deduction.item_constructors
        for position, slot in enumerate(constructor.slots, 1)
        if isinstance(slot, DataSlot)
    ]
    describer = _Describer(data_families(statements))
    for constructor, position, slot in data_slots:
        describer.field_key(
            _substituted(slot, {}),
            f"slot {position} of item constructor {constructor.name!r}",
            (constructor.line, constructor.col),
        )
    return type_patterns(deduction.with_(data=tuple(describer.described.values())))


def data_constructors(
    families: DataFamilies,
    constructors: tuple[DeductionItemConstructor, ...],
) -> frozenset[str]:
    """The names of the constructors of the data item constructors hold.

    Parameters
    ----------
    families : DataFamilies
        The program's families (`data_families`).
    constructors : tuple[DeductionItemConstructor, ...]
        Item constructors.

    Returns
    -------
    frozenset[str]
        The constructor names of every data type their slots reach.

    Raises
    ------
    DataTypeError
        If a data slot's type, or a field type reached from it, is not
        first-order data.
    """
    describer = _Describer(families)
    for constructor in constructors:
        for position, slot in enumerate(constructor.slots, 1):
            if isinstance(slot, DataSlot):
                describer.field_key(
                    _substituted(slot.type, {}),
                    f"slot {position} of item constructor {constructor.name!r}",
                    (constructor.line, constructor.col),
                )
    return frozenset(
        constructor.name
        for data in describer.described.values()
        for constructor in data.constructors
    )


def slot_data_keys(constructor: DeductionItemConstructor) -> tuple[str | None, ...]:
    """The data type key of each slot of an item constructor.

    Parameters
    ----------
    constructor : DeductionItemConstructor
        A declared item constructor.

    Returns
    -------
    tuple[str | None, ...]
        The key of each data slot's type, and ``None`` for ``Int`` and
        ``Item`` slots.
    """
    return tuple(
        slot_key(slot.type, (constructor.line, constructor.col))
        if isinstance(slot, DataSlot)
        else None
        for slot in constructor.slots
    )


type _Kind = tuple[str, ...]
"""A slot's kind in the data inference: ``("data", key)`` for a data type,
``("text",)`` for a string, ``("plain",)`` for a position or an item."""

_PLAIN: _Kind = ("plain",)

_TEXT: _Kind = ("text",)


def _field_kind(field: str) -> _Kind:
    """The kind of a slot or field of a resolved type key.

    Parameters
    ----------
    field : str
        ``"Int"``, ``"String"``, or a data type's key.

    Returns
    -------
    tuple[str, ...]
        Plain for an integer, text for a string, data otherwise.
    """
    if field == INT_FIELD:
        return _PLAIN
    if field == TEXT_FIELD:
        return _TEXT
    return _data_kind(field)


def _data_kind(key: str) -> _Kind:
    """The kind of a slot that holds values of a data type.

    Parameters
    ----------
    key : str
        The data type's key.

    Returns
    -------
    tuple[str, ...]
        ``("data", key)``.
    """
    return ("data", key)


class _Typing:
    """Infer which slots of a deduction's patterns hold data, and of which type.

    The inference is the least fixed point of four clauses over the slots a
    shared variable connects: a declared item constructor fixes each slot; a
    data constructor written in a slot fixes the slot to its type and its
    arguments to its field types; an atom, a declared item constructor or a
    numeral fixes a plain slot; a variable gives every slot it fills one
    kind. A slot no clause fixes is plain, as every slot was before data
    slots existed.

    Parameters
    ----------
    deduction : DeductionDecl
        The deduction, with its data described.
    """

    def __init__(self, deduction: DeductionDecl) -> None:
        self.deduction = deduction
        self.types = {data.key: data for data in deduction.data}
        self.items: dict[str, list[_Kind | None]] = {
            constructor.name: [
                _field_kind(slot_key(slot.type, (constructor.line, constructor.col)))
                if isinstance(slot, DataSlot)
                else _PLAIN
                for slot in constructor.slots
            ]
            for constructor in deduction.item_constructors
        }
        self.declared = frozenset(self.items)
        self.atoms = frozenset((*deduction.atoms, *deduction.binders))
        self.owners: dict[str, list[str]] = {}
        for data in deduction.data:
            for constructor in data.constructors:
                self.owners.setdefault(constructor.name, []).append(data.key)
        self.changed = True

    def fail(self, message: str, node: SequentRule | DeductionDecl) -> NoReturn:
        """Refuse the deduction at a rule or at the declaration.

        Parameters
        ----------
        message : str
            What is wrong.
        node : SequentRule | DeductionDecl
            Where.

        Raises
        ------
        DataTypeError
            Always.
        """
        raise DataTypeError(
            f"deduction {self.deduction.name!r}: {message}", node.line, node.col
        )

    def constructor(
        self, key: str, name: str, node: SequentRule | DeductionDecl
    ) -> DeductionDataConstructor:
        """The constructor of a data type that a pattern names.

        Parameters
        ----------
        key : str
            The data type's key.
        name : str
            The name written.
        node : SequentRule | DeductionDecl
            Where, for diagnostics.

        Returns
        -------
        DeductionDataConstructor
            The constructor.

        Raises
        ------
        DataTypeError
            If the type has no constructor of that name.
        """
        for constructor in self.types[key].constructors:
            if constructor.name == name:
                return constructor
        self.fail(
            f"{name!r} is written where a {key} is expected, and {key} has no "
            "constructor of that name",
            node,
        )

    def unify(
        self,
        known: _Kind | None,
        found: _Kind,
        what: str,
        node: SequentRule | DeductionDecl,
    ) -> _Kind:
        """Join a slot's kind with a new constraint.

        Parameters
        ----------
        known : tuple[str, ...] | None
            The kind so far, or ``None`` when nothing has fixed it.
        found : tuple[str, ...]
            The constraint.
        what : str
            The slot or variable, for diagnostics.
        node : SequentRule | DeductionDecl
            Where.

        Returns
        -------
        tuple[str, ...]
            The kind.

        Raises
        ------
        DataTypeError
            If the two kinds differ.
        """
        if known is None:
            self.changed = True
            return found
        if known != found:
            self.fail(f"{what} holds both {_spell(known)} and {_spell(found)}", node)
        return known

    def walk(
        self,
        expr: ObjectExpr,
        expected: _Kind | None,
        variables: dict[str, _Kind | None],
        node: SequentRule | DeductionDecl,
    ) -> _Kind | None:
        """Constrain the slots of one pattern written where a kind is expected.

        Parameters
        ----------
        expr : ObjectExpr
            The pattern.
        expected : tuple[str, ...] | None
            The kind of the slot it fills, or ``None`` when not yet known.
        variables : dict[str, tuple[str, ...] | None]
            The rule's variables' kinds, updated in place.
        node : SequentRule | DeductionDecl
            The rule, for diagnostics.

        Returns
        -------
        tuple[str, ...] | None
            The pattern's own kind, when it determines one.
        """
        if isinstance(expr, ObjectText):
            if expected is not None and expected != _TEXT:
                self.fail(
                    f"the string {_quoted(expr)} is written where "
                    f"{_spell(expected)} is expected",
                    node,
                )
            return _TEXT
        if expected == _TEXT and not is_pattern_variable(expr, self.atoms):
            self.fail(
                f"{_written(expr)} is written where a string is expected",
                node,
            )
        if isinstance(expr, TypeName):
            if expected is not None and expected[0] == "data":
                key = expected[1]
                if expr.name.isdigit():
                    self.fail(
                        f"the numeral {expr.name} is written where a {key} is expected",
                        node,
                    )
                if expr.name in self.atoms:
                    self.fail(
                        f"{expr.name!r} is an atom, written where a {key} is expected",
                        node,
                    )
                if any(
                    constructor.name == expr.name and not constructor.fields
                    for constructor in self.types[key].constructors
                ):
                    return expected
            if expr.name.isdigit() or expr.name in self.atoms:
                return _PLAIN
            if is_pattern_variable(expr, self.atoms):
                known = variables.get(expr.name)
                if expected is not None:
                    variables[expr.name] = self.unify(
                        known, expected, f"variable {expr.name!r}", node
                    )
                return variables.get(expr.name)
            return _PLAIN
        symbol = pattern_symbol(expr)
        arguments = pattern_arguments(expr)
        if symbol is None:
            return _PLAIN
        if expected is not None and expected[0] == "data":
            if not isinstance(expr, ObjectEffectApply):
                self.fail(
                    f"a {expected[1]} is expected, and {symbol!r} builds an item",
                    node,
                )
            constructor = self.constructor(expected[1], symbol, node)
            self.arguments(constructor, arguments, variables, node)
            return expected
        if (
            isinstance(expr, ObjectEffectApply)
            and symbol not in self.declared
            and symbol not in self.atoms
            and symbol in self.owners
        ):
            owners = self.owners[symbol]
            if len(owners) > 1:
                self.fail(
                    f"{symbol!r} is a constructor of {', '.join(owners)}, and the "
                    "slot it fills does not say which",
                    node,
                )
            constructor = self.constructor(owners[0], symbol, node)
            self.arguments(constructor, arguments, variables, node)
            return _data_kind(owners[0])
        kinds = self.items.setdefault(symbol, [None] * len(arguments))
        if len(kinds) < len(arguments):
            kinds.extend([None] * (len(arguments) - len(kinds)))
        for index, argument in enumerate(arguments):
            found = self.walk(argument, kinds[index], variables, node)
            if found is not None:
                kinds[index] = self.unify(
                    kinds[index], found, f"slot {index + 1} of {symbol!r}", node
                )
        return _PLAIN

    def arguments(
        self,
        constructor: DeductionDataConstructor,
        arguments: tuple[ObjectExpr, ...],
        variables: dict[str, _Kind | None],
        node: SequentRule | DeductionDecl,
    ) -> None:
        """Constrain the arguments of a data constructor by its field types.

        Parameters
        ----------
        constructor : DeductionDataConstructor
            The constructor.
        arguments : tuple[ObjectExpr, ...]
            Its arguments as written.
        variables : dict[str, tuple[str, ...] | None]
            The rule's variables' kinds.
        node : SequentRule | DeductionDecl
            The rule.

        Raises
        ------
        DataTypeError
            If the constructor is applied at the wrong arity, or an argument
            has another kind than its field.
        """
        if len(arguments) != len(constructor.fields):
            self.fail(
                f"{constructor.name!r} takes {len(constructor.fields)} arguments "
                f"and is applied to {len(arguments)}",
                node,
            )
        for index, (argument, field) in enumerate(
            zip(arguments, constructor.fields, strict=True), 1
        ):
            kind = _field_kind(field)
            found = self.walk(argument, kind, variables, node)
            if found is not None:
                self.unify(
                    kind,
                    found,
                    f"argument {index} of {constructor.name!r}",
                    node,
                )

    def patterns(self) -> tuple[tuple[SequentRule | DeductionDecl, ObjectExpr], ...]:
        """Every item pattern of the deduction, with the node that writes it.

        Returns
        -------
        tuple[tuple[SequentRule | DeductionDecl, ObjectExpr], ...]
            The premises and conclusion of each rule, then each fixed
            lexical category.
        """
        found: list[tuple[SequentRule | DeductionDecl, ObjectExpr]] = []
        for rule in self.deduction.rules:
            found.extend((rule, premise) for premise in rule.premises)
            found.append((rule, rule.conclusion))
        for entry in self.deduction.lexicon:
            if isinstance(entry.category, LexiconCategoryFixed):
                found.append((self.deduction, entry.category.category))
        return tuple(found)

    def solve(self) -> dict[int, dict[str, _Kind | None]]:
        """Run the inference to its fixed point.

        Returns
        -------
        dict[int, dict[str, tuple[str, ...] | None]]
            The kinds of each pattern group's variables, keyed by the
            identity of the rule or declaration that writes the patterns.
        """
        scopes: dict[int, dict[str, _Kind | None]] = {}
        while self.changed:
            self.changed = False
            for node, pattern in self.patterns():
                variables = scopes.setdefault(id(node), {})
                self.walk(pattern, _PLAIN, variables, node)
        return scopes


def _spell(kind: _Kind) -> str:
    """Name a kind in a diagnostic.

    Parameters
    ----------
    kind : tuple[str, ...]
        The kind.

    Returns
    -------
    str
        ``a value of KEY``, ``a string``, or ``a position or an item``.
    """
    if kind[0] == "data":
        return f"a value of {kind[1]}"
    if kind == _TEXT:
        return "a string"
    return "a position or an item"


def _quoted(expr: ObjectText) -> str:
    """Write a string pattern as source writes it.

    Parameters
    ----------
    expr : ObjectText
        The string.

    Returns
    -------
    str
        The string between double quotes.
    """
    return f'"{expr.value}"'


def _written(expr: ObjectExpr) -> str:
    """Name a pattern that is not a string in a diagnostic.

    Parameters
    ----------
    expr : ObjectExpr
        The pattern.

    Returns
    -------
    str
        The identifier quoted, or the applied symbol's application.
    """
    if isinstance(expr, TypeName):
        return f"{expr.name!r}"
    symbol = pattern_symbol(expr)
    return f"an application of {symbol!r}" if symbol else f"a {expr.kind}"


class _Labeler:
    """Rewrite the data constructors of a deduction's patterns to their labels.

    Parameters
    ----------
    typing : _Typing
        The solved inference.
    """

    def __init__(self, typing: _Typing) -> None:
        self.typing = typing

    def rewrite(self, expr: ObjectExpr, expected: _Kind | None) -> ObjectExpr:
        """Rewrite one pattern filling a slot of a known kind.

        Parameters
        ----------
        expr : ObjectExpr
            The pattern.
        expected : tuple[str, ...] | None
            The kind of the slot it fills.

        Returns
        -------
        ObjectExpr
            The pattern with every data constructor spelled by its label;
            a nullary one stays an identifier, which names a constant.
        """
        typing = self.typing
        if isinstance(expr, TypeName):
            if (
                expected is not None
                and expected[0] == "data"
                and expr.name not in typing.atoms
                and any(
                    constructor.name == expr.name and not constructor.fields
                    for constructor in typing.types[expected[1]].constructors
                )
            ):
                return expr.with_(name=typing.types[expected[1]].label(expr.name))
            return expr
        symbol = pattern_symbol(expr)
        if symbol is None:
            return expr
        arguments = pattern_arguments(expr)
        if isinstance(expr, ObjectEffectApply) and (
            (expected is not None and expected[0] == "data")
            or (
                symbol not in typing.declared
                and symbol not in typing.atoms
                and symbol in typing.owners
            )
        ):
            key = (
                expected[1]
                if expected is not None and expected[0] == "data"
                else typing.owners[symbol][0]
            )
            constructor = next(
                item for item in typing.types[key].constructors if item.name == symbol
            )
            return ObjectEffectApply(
                effect=typing.types[key].label(symbol),
                args=tuple(
                    self.rewrite(argument, _field_kind(field))
                    for argument, field in zip(
                        arguments, constructor.fields, strict=True
                    )
                ),
                line=expr.line,
                col=expr.col,
            )
        kinds = typing.items.get(symbol, [])
        rewritten = tuple(
            self.rewrite(argument, kinds[index] if index < len(kinds) else None)
            for index, argument in enumerate(arguments)
        )
        if isinstance(expr, ObjectEffectApply):
            return expr.with_(args=rewritten)
        if isinstance(expr, ObjectSlash):
            return expr.with_(result=rewritten[0], argument=rewritten[1])
        if isinstance(expr, ObjectProduct):
            return expr.with_(components=rewritten)
        return expr


def _resolved_slots(typing: _Typing) -> tuple[DeductionDataSlot, ...]:
    """The data slots of every item symbol, declared or implicit.

    Parameters
    ----------
    typing : _Typing
        The solved inference.

    Returns
    -------
    tuple[DeductionDataSlot, ...]
        One entry per slot that holds data or a string, in symbol then slot
        order; a string slot's key is ``"String"``.
    """
    return tuple(
        DeductionDataSlot(
            symbol=symbol, slot=index, key=TEXT_FIELD if kind == _TEXT else kind[1]
        )
        for symbol, kinds in typing.items.items()
        for index, kind in enumerate(kinds)
        if kind is not None and kind[0] in ("data", "text")
    )


def type_patterns(deduction: DeductionDecl) -> DeductionDecl:
    """Fix which slots hold data and spell data constructors by their labels.

    Parameters
    ----------
    deduction : DeductionDecl
        A deduction whose data types `describe_data` has described.

    Returns
    -------
    DeductionDecl
        The deduction with each rule and fixed lexical category rewritten so
        that a data constructor is applied under its label, and with
        ``data_slots`` recording every item slot, declared or implicit, that
        holds a value of a data type or a string.

    Raises
    ------
    DataTypeError
        If a slot or a variable holds two kinds, a data constructor is
        applied at the wrong arity or names no constructor of the type its
        slot holds, or a constructor name is ambiguous between two types.
    """
    typing = _Typing(deduction)
    typing.solve()
    labeler = _Labeler(typing)
    rules = tuple(
        rule.with_(
            premises=tuple(
                labeler.rewrite(premise, _PLAIN) for premise in rule.premises
            ),
            conclusion=labeler.rewrite(rule.conclusion, _PLAIN),
        )
        for rule in deduction.rules
    )
    lexicon = tuple(
        entry.with_(
            category=entry.category.with_(
                category=labeler.rewrite(entry.category.category, _PLAIN)
            )
        )
        if isinstance(entry.category, LexiconCategoryFixed)
        else entry
        for entry in deduction.lexicon
    )
    return deduction.with_(
        rules=rules, lexicon=lexicon, data_slots=_resolved_slots(typing)
    )


__all__ = [
    "DataTypeError",
    "DataFamilies",
    "DataRefusal",
    "data_families",
    "describe_data",
    "syntax_families",
    "slot_data_keys",
    "slot_key",
    "type_key",
    "type_patterns",
]
