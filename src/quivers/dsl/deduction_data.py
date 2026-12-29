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

from collections.abc import Iterable, Iterator, Mapping
from types import MappingProxyType
from typing import NoReturn

import didactic.api as dx

from quivers.dsl.let_expr_traversal import (
    free_let_callees,
    free_let_names,
    substitute_let_expr,
)
from quivers.dsl.ast_nodes import (
    INT_FIELD,
    ITEM_FIELD,
    ITEM_SORT,
    LABEL_SEPARATOR,
    NAT_FIELD,
    SCALAR_FIELDS,
    TEXT_FIELD,
    DataSlot,
    DeductionDataConstructor,
    DeductionDataSlot,
    DeductionDataType,
    constructor_spellings,
    DeductionDecl,
    DeductionSignatureDecl,
    DeductionItemConstructor,
    DeductionView,
    LetExprVar,
    LexiconCategoryFixed,
    ObjectCoproduct,
    ObjectEffectApply,
    ObjectExpr,
    ObjectFeatures,
    OptionName,
    ObjectInstantiation,
    ObjectNegated,
    ObjectOffset,
    ObjectProduct,
    ObjectScope,
    ObjectSlash,
    ObjectText,
    QiecComputationDecl,
    QiecFamilyConstructor,
    QiecFamilyDecl,
    QiecFunctionType,
    QiecTypeApplication,
    QiecTypeBinder,
    QiecTypeExpr,
    QiecTypeKind,
    QiecTypeName,
    QiecUserIndexSort,
    RuleView,
    SequentRule,
    Statement,
    StructuralLawDecl,
    StructuralOperationDecl,
    SyntaxDecl,
    TypeName,
)
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.compiler.structural import (
    _signature_from_declaration,
    constant_type_expressions,
)
from quivers.dsl.compiler._deduction_positions import (
    is_pattern_variable,
    pattern_arguments,
    pattern_symbol,
)
from quivers.dsl.deduction_schemata import scoped_binders
from quivers.dsl.emit import _emit_object_expr, _emit_qiec_type
from quivers.dsl.step_resolution import located
from quivers.qiec.names import member_name, module_qualified, split_module
from quivers.qiec.types import INT, REAL, STRING
from quivers.structural.families import (
    VARIABLE_MEMBER,
    data_value_type,
    variable_name,
)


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


class ConstructorPlaceError(DataTypeError):
    """A constructor's name written where its value cannot stand.

    Parameters
    ----------
    message : str
        What is wrong.
    line : int
        Where.
    col : int
        Where.
    constructor : str
        The constructor's name, as written.
    slot : str
        What the place holds, as the message spells it.
    """

    def __init__(
        self, message: str, line: int, col: int, *, constructor: str, slot: str
    ) -> None:
        super().__init__(message, line, col)
        self.constructor = constructor
        self.slot = slot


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
    reason = (
        "; a function has no decidable equality, so a decision a rule depends on "
        "is a guard that calls a computation, which may be a member of a module "
        "parameter"
        if isinstance(type_expr, QiecFunctionType)
        else ""
    )
    raise DataTypeError(
        f"an item cannot hold `{_emit_qiec_type(type_expr)}`: a slot holds Int, "
        "String or a declared family, whose values the chart compares for "
        f"equality{reason}",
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
    """A presented family a slot holds only under a stated reading.

    A slot tells items apart by their terms. The terms of a sort that an
    equation of its syntax reaches may be equal though built differently,
    so a slot holds them only when its item constructor states how it
    tells them apart (`TERM_READINGS`).

    Attributes
    ----------
    family : str
        The family's name.
    reason : str
        Why no slot holds it without a reading.
    syntax : str
        The syntax whose equations reach the family's sort.
    unoriented : tuple[str, ...]
        The syntax's equations stated with ``=`` rather than ``~>``, which
        give no normal form, so a ``normalized`` reading is refused while
        any is stated.
    """

    family: str
    reason: str
    syntax: str = ""
    unoriented: tuple[str, ...] = ()


TERMS_OPTION = "terms"
"""The item-constructor option that states how a slot tells terms apart."""

NORMALIZED = "normalized"
"""The reading whose slots replace each term by its normal form."""

TERM_READINGS: Mapping[str, str] = {
    "built": "tells them apart by how they are built",
    NORMALIZED: "tells them apart by their normal forms under the syntax's "
    "oriented equations",
}
"""Each value of the ``terms`` option, with how a slot reads its terms."""


class ConstructorScope(dx.Model):
    """The variables each argument of a syntax constructor binds.

    Attributes
    ----------
    constructor : str
        The constructor's name.
    binds : tuple[tuple[str, ...], ...]
        Per argument, the sorts of the variables it binds, ``Sig.S``,
        outermost first; empty for an argument that binds none.
    """

    constructor: str
    binds: tuple[tuple[str, ...], ...] = ()


class ConstructorReferences(dx.Model):
    """The arguments of a syntax constructor that name a variable.

    An argument of an index sort holds the de Bruijn index of a variable of
    that sort in scope, so shifting renumbers it as it does a variable
    term.

    Attributes
    ----------
    constructor : str
        The constructor's name.
    sorts : tuple[str, ...]
        Per argument, its sort, ``Sig.S``, when that is an index sort, and
        empty otherwise.
    """

    constructor: str
    sorts: tuple[str, ...]


class ConstructorVocabularies(dx.Model):
    """The vocabularies that close the data fields of a syntax constructor.

    Attributes
    ----------
    constructor : str
        The constructor's name.
    values : tuple[tuple[int | str | float, ...], ...]
        Per argument, the values the vocabulary of its data sort admits;
        empty for an argument no vocabulary closes.
    """

    constructor: str
    values: tuple[tuple[int | str | float, ...], ...]


class SyntaxSort(dx.Model):
    """A family presented from an object sort of a term syntax.

    Its terms are de Bruijn terms: a slot that holds one tells items apart
    up to renaming of bound variables, and a rule may bind a constructor's
    scope and instantiate it.

    Attributes
    ----------
    family : str
        The family's name, ``Sig.S``.
    variable : str or None
        The name of its variable constructor ``Sig.S.var``, when some
        argument of the syntax binds a variable of the sort.
    scopes : tuple[ConstructorScope, ...]
        The constructors into the sort that bind variables.
    references : tuple[ConstructorReferences, ...]
        The constructors into the sort with an argument of an index sort,
        which names a variable.
    vocabularies : tuple[ConstructorVocabularies, ...]
        The constructors into the sort with an argument of a data sort that
        declares a vocabulary.
    variable_sorts : tuple[str, ...]
        Every sort of the syntax some argument binds a variable of, in the
        order the syntax declares them, each ``Sig.S``.
    """

    family: str
    variable: str | None = None
    scopes: tuple[ConstructorScope, ...] = ()
    references: tuple[ConstructorReferences, ...] = ()
    vocabularies: tuple[ConstructorVocabularies, ...] = ()
    variable_sorts: tuple[str, ...] = ()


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
    syntax_sorts : tuple[SyntaxSort, ...]
        The presented families, with their variables and binders.
    item : str
        The item family of the deduction whose slots are described, which a
        field of a family may hold; empty when none is.
    """

    families: tuple[QiecFamilyDecl, ...] = ()
    refusals: tuple[DataRefusal, ...] = ()
    syntax_sorts: tuple[SyntaxSort, ...] = ()
    item: str = ""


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
    sorts: list[SyntaxSort] = []
    for statement in statements:
        if isinstance(statement, QiecFamilyDecl):
            families.append(statement)
        elif isinstance(statement, SyntaxDecl) and not any(
            part.vertex_kinds or part.edge_kinds for part in statement.parts
        ):
            presented = syntax_families(statement)
            families.extend(presented.families)
            refusals.extend(presented.refusals)
            sorts.extend(presented.syntax_sorts)
    return DataFamilies(
        families=tuple(families), refusals=tuple(refusals), syntax_sorts=tuple(sorts)
    )


def _equated_sorts(syntax: SyntaxDecl) -> dict[str, str]:
    """The object sorts whose terms an equation of a syntax may equate.

    An equation acts on terms of the sort of its sides, the codomain of a
    side's head constructor. A term of a sort is then equal to a term built
    differently exactly when it contains a term of a sort an equation acts
    on: the sort itself, or one its constructors' arguments reach.

    Parameters
    ----------
    syntax : SyntaxDecl
        The syntax.

    Returns
    -------
    dict[str, str]
        Each object sort whose terms may be equated, with the sort an
        equation acts on that it reaches (itself when an equation acts on
        it), quoted for a diagnostic. An equation whose sides both lack a
        constructor head acts on terms of no known sort, so it makes every
        object sort equated.
    """
    codomains = {
        constructor.name: constructor.codomain
        for part in syntax.parts
        for constructor in part.constructors
    }
    objects = [
        sort.name
        for part in syntax.parts
        for sort in part.sorts
        if sort.kind == "object"
    ]
    acted: set[str] = set()
    for equation in (item for part in syntax.parts for item in part.equations):
        heads = {
            codomains[side.name]
            for side in (equation.left, equation.right)
            if side.kind == "apply" and side.name in codomains
        }
        if not heads:
            return {
                sort: f"every sort, since equation {equation.name!r} has no constructor at the head of a side"
                for sort in objects
            }
        acted |= heads
    edges: dict[str, set[str]] = {sort: set() for sort in objects}
    for constructor in (item for part in syntax.parts for item in part.constructors):
        if constructor.codomain not in edges:
            continue
        for argument in constructor.arguments:
            if argument.sort in edges:
                edges[constructor.codomain].add(argument.sort)
            for variable in argument.binds:
                if variable.sort in edges:
                    edges[constructor.codomain].add(variable.sort)
    owner = {sort.name: base.name for base in syntax.bases for sort in base.sorts}
    equated: dict[str, str] = {}
    for sort in objects:
        seen = {sort}
        pending = [sort]
        while pending:
            current = pending.pop()
            if current in acted:
                equated[sort] = member_name(owner.get(current, syntax.name), current)
                break
            for reached in sorted(edges[current] - seen):
                seen.add(reached)
                pending.append(reached)
    return equated


def syntax_families(syntax: SyntaxDecl) -> DataFamilies:
    """Present a term syntax's object sorts as the families they elaborate to.

    Elaboration declares each object sort ``S`` of a syntax ``Sig`` as the
    closed family ``Sig.S`` (`quivers.structural.families`), with one
    constructor per syntax constructor into ``S`` and one field per
    argument: an object argument is a field of its sort's family, a data
    argument a field of the data sort's value type, and an index argument
    an ``Int``. An argument that binds variables is the body in the
    extended scope, and every sort some argument binds has the variable
    constructor ``Sig.S.var(index : Int)``, a de Bruijn index. A slot reads
    that family as it reads a declared one, so an item holds a syntax term
    and two items are one exactly when their terms are alpha-equivalent.

    Parameters
    ----------
    syntax : SyntaxDecl
        A term syntax, with no vertex or edge kinds.

    Returns
    -------
    DataFamilies
        One family per object sort it declares, with its variable constructor and
        binders; and a refusal of each sort whose terms contain terms of a
        sort an equation of the syntax acts on, since terms built
        differently may then be equal.

    Raises
    ------
    DataTypeError
        If the syntax does not build.
    """
    try:
        signature = _signature_from_declaration(syntax)
    except CompileError as error:
        raise DataTypeError(error.message, error.line, error.col) from error
    # the signature's sorts, which hold a constant's implicit sort beside
    # the declared ones
    kinds = {name: sort.kind for name, sort in signature.sorts.items()}
    written = constant_type_expressions(syntax)

    def qualified(sort: str) -> str:
        return member_name(signature.owner(sort), sort)

    def field(sort: str) -> QiecTypeExpr:
        declared = signature.sorts[sort]
        if declared.kind == "object":
            return QiecTypeName(name=qualified(sort))
        if declared.constant is not None:
            # a constant holds values of its written type, which a slot
            # reads as it reads a declared family's field type
            return written[sort]
        value = data_value_type(signature, sort)
        if value == STRING:
            return QiecTypeName(name=TEXT_FIELD)
        if value == INT:
            return QiecTypeName(name=INT_FIELD)
        if value == REAL:
            return QiecTypeName(name="Real")
        return QiecTypeName(name=qualified(sort))

    variables = signature.variable_sorts
    families: list[QiecFamilyDecl] = []
    refusals: list[DataRefusal] = []
    sorts: list[SyntaxSort] = []
    equal_by_equations = _equated_sorts(syntax)
    for sort in syntax.sorts:
        if sort.kind != "object":
            continue
        name = member_name(syntax.name, sort.name)
        constructors = tuple(
            constructor
            for constructor in syntax.constructors
            if constructor.codomain == sort.name
        )
        equated = equal_by_equations.get(sort.name)
        if equated is not None:
            refusals.append(
                DataRefusal(
                    family=name,
                    reason=f"its terms contain terms of {equated}, on which an "
                    f"equation of syntax {syntax.name!r} acts, so terms built "
                    "differently may be equal",
                    syntax=syntax.name,
                    unoriented=tuple(
                        equation.name
                        for part in syntax.parts
                        for equation in part.equations
                        if not equation.oriented
                    ),
                )
            )
        variable = (
            variable_name(syntax.name, sort.name) if sort.name in variables else None
        )
        presented = tuple(
            QiecFamilyConstructor(
                name=constructor.member,
                arguments=tuple(
                    field(argument.sort) for argument in constructor.arguments
                ),
                result=QiecTypeName(name=name),
                line=constructor.line,
                col=constructor.col,
            )
            for constructor in constructors
        )
        if variable is not None:
            presented = (
                *presented,
                QiecFamilyConstructor(
                    name=variable,
                    arguments=(QiecTypeName(name=INT_FIELD),),
                    result=QiecTypeName(name=name),
                    line=sort.line,
                    col=sort.col,
                ),
            )
        families.append(
            QiecFamilyDecl(
                name=name,
                result_kind=QiecTypeKind(),
                constructors=presented,
                line=sort.line,
                col=sort.col,
            )
        )
        sorts.append(
            SyntaxSort(
                family=name,
                variable=variable,
                scopes=tuple(
                    ConstructorScope(
                        constructor=constructor.member,
                        binds=tuple(
                            tuple(qualified(bound.sort) for bound in argument.binds)
                            for argument in constructor.arguments
                        ),
                    )
                    for constructor in constructors
                    if any(argument.binds for argument in constructor.arguments)
                ),
                references=tuple(
                    ConstructorReferences(
                        constructor=constructor.member,
                        sorts=tuple(
                            qualified(argument.sort)
                            if kinds[argument.sort] == "index"
                            else ""
                            for argument in constructor.arguments
                        ),
                    )
                    for constructor in constructors
                    if any(
                        kinds[argument.sort] == "index"
                        for argument in constructor.arguments
                    )
                ),
                vocabularies=tuple(
                    ConstructorVocabularies(
                        constructor=constructor.member,
                        values=tuple(
                            signature.sorts[argument.sort].vocab_values
                            for argument in constructor.arguments
                        ),
                    )
                    for constructor in constructors
                    if any(
                        signature.sorts[argument.sort].vocab
                        for argument in constructor.arguments
                    )
                ),
                variable_sorts=tuple(qualified(sort) for sort in variables),
            )
        )
    return DataFamilies(
        families=tuple(families), refusals=tuple(refusals), syntax_sorts=tuple(sorts)
    )


def term_reading(constructor: DeductionItemConstructor) -> str | None:
    """The ``terms`` reading an item constructor states, if any.

    Parameters
    ----------
    constructor : DeductionItemConstructor
        The item constructor.

    Returns
    -------
    str or None
        A key of `TERM_READINGS`, or None when it states none.

    Raises
    ------
    DataTypeError
        If it states another option, the ``terms`` option twice, or a
        value that is not a reading.
    """
    reading: str | None = None
    for entry in constructor.options:
        where = (
            (entry.line, entry.col)
            if entry.line
            else (
                constructor.line,
                constructor.col,
            )
        )
        if entry.key != TERMS_OPTION:
            raise DataTypeError(
                f"item constructor {constructor.name!r}: unknown option "
                f"{entry.key!r}; an item constructor takes `{TERMS_OPTION}`",
                *where,
            )
        if reading is not None:
            raise DataTypeError(
                f"item constructor {constructor.name!r} states `{TERMS_OPTION}` twice",
                *where,
            )
        value = entry.value
        if not isinstance(value, OptionName) or value.value not in TERM_READINGS:
            raise DataTypeError(
                f"item constructor {constructor.name!r}: `{TERMS_OPTION}` is one of "
                + ", ".join(TERM_READINGS),
                *where,
            )
        reading = value.value
    return reading


class _Describer:
    """Resolve data types against one flat program's families.

    Parameters
    ----------
    families : DataFamilies
        The program's families.
    """

    def __init__(self, families: DataFamilies) -> None:
        self.families = {family.name: family for family in families.families}
        self.refusals = {refusal.family: refusal for refusal in families.refusals}
        self.syntax = {sort.family: sort for sort in families.syntax_sorts}
        self.item = families.item
        self.described: dict[str, DeductionDataType] = {}

    def reached_refusals(self, key: str) -> tuple[DataRefusal, ...]:
        """The refused families a described type's values may contain.

        Parameters
        ----------
        key : str
            A described type's key, or ``"Int"`` or ``"String"``.

        Returns
        -------
        tuple[DataRefusal, ...]
            The refusal of each family the type reaches through its
            constructors' fields and bound variables, itself included, in
            the order they are reached.
        """
        found: dict[str, DataRefusal] = {}
        seen = {key}
        pending = [key]
        while pending:
            current = self.described.get(pending.pop(0))
            if current is None:
                continue
            name = (
                current.type.name
                if isinstance(current.type, QiecTypeName)
                else current.type.constructor
                if isinstance(current.type, QiecTypeApplication)
                else ""
            )
            refusal = self.refusals.get(name)
            if refusal is not None:
                found.setdefault(name, refusal)
            for constructor in current.constructors:
                for reached in (
                    *constructor.fields,
                    *(bound for scope in constructor.binds for bound in scope),
                ):
                    if reached not in seen:
                        seen.add(reached)
                        pending.append(reached)
        return tuple(found.values())

    def item_slots(self, constructor: DeductionItemConstructor) -> None:
        """Describe an item constructor's data slots under its term reading.

        A slot whose type reaches a sort an equation of its syntax acts on
        holds those terms only when the constructor states a ``terms``
        reading (`TERM_READINGS`).

        Parameters
        ----------
        constructor : DeductionItemConstructor
            The item constructor.

        Raises
        ------
        DataTypeError
            If a slot's type is not first-order data, a slot reaches an
            equated sort and the constructor states no reading, the
            reading is unknown, or the constructor states a reading and no
            slot reaches an equated sort.
        """
        where = (constructor.line, constructor.col)
        reading = term_reading(constructor)
        reached: list[DataRefusal] = []
        for position, slot in enumerate(constructor.slots, 1):
            if not isinstance(slot, DataSlot):
                continue
            culprit = f"slot {position} of item constructor {constructor.name!r}"
            key = self.field_key(substituted_type(slot.type, {}), culprit, where)
            refusals = self.reached_refusals(key)
            if refusals and reading is None:
                raise DataTypeError(
                    f"{culprit} has type {key}, which a slot cannot hold as it "
                    f"stands: {refusals[0].reason}. State how the slot tells its "
                    "terms apart after the arity: "
                    + "; ".join(
                        f"`[{TERMS_OPTION}={value}]` {meaning}"
                        for value, meaning in TERM_READINGS.items()
                    ),
                    *where,
                )
            reached.extend(refusals)
        if reading is None:
            return
        entry = next(o for o in constructor.options if o.key == TERMS_OPTION)
        located = (entry.line, entry.col) if entry.line else where
        if not reached:
            raise DataTypeError(
                f"item constructor {constructor.name!r} states "
                f"`{TERMS_OPTION}={reading}`, and no slot of it holds terms of a "
                "sort an equation of its syntax reaches, so every reading tells "
                "its terms apart by how they are built; remove the option",
                *located,
            )
        if reading == NORMALIZED:
            for refusal in reached:
                if refusal.unoriented:
                    names = ", ".join(repr(name) for name in refusal.unoriented)
                    raise DataTypeError(
                        f"item constructor {constructor.name!r} states "
                        f"`{TERMS_OPTION}={NORMALIZED}`, and syntax "
                        f"{refusal.syntax!r} states the equation(s) {names} with "
                        "`=`, which give a term no normal form; orient them with "
                        "`~>` (with the syntax terminating) or read the slot "
                        f"`[{TERMS_OPTION}=built]`",
                        *located,
                    )

    def view_codomains(self, deduction: DeductionDecl) -> None:
        """Describe the codomain of each view through which a slot's values are read.

        A view (`DeductionView`) reads a value of an abstract type as a
        value of a declared family, whose constructors a pattern then
        writes; its codomain is described when a slot of the deduction
        holds the view's abstract type.

        Parameters
        ----------
        deduction : DeductionDecl
            The deduction, its item slots described.

        Raises
        ------
        DataTypeError
            If a codomain is not first-order data.
        """
        self.rule_views(
            tuple(
                dict.fromkeys(
                    view for rule in deduction.rules for view in rule.readable
                )
            ),
            deduction.item_constructors,
            (deduction.line, deduction.col),
        )

    def rule_views(
        self,
        views: tuple[DeductionView, ...],
        constructors: tuple[DeductionItemConstructor, ...],
        where: _Where,
    ) -> None:
        """Describe the codomains of the views of the types some slots hold.

        Parameters
        ----------
        views : tuple of DeductionView
            The views in scope.
        constructors : tuple of DeductionItemConstructor
            The item constructors, their slots described.
        where : tuple[int, int]
            What a refusal blames.

        Raises
        ------
        DataTypeError
            If a codomain is not first-order data.
        """
        pending = list(views)
        while pending:
            held = {
                *self.described,
                *(
                    field
                    for data in self.described.values()
                    for constructor in data.constructors
                    for field in constructor.fields
                ),
                *(key for item in constructors for key in slot_data_keys(item)),
            }
            found = [view for view in pending if slot_key(view.type, where) in held]
            if not found:
                return
            for view in found:
                pending.remove(view)
                self.field_key(
                    substituted_type(view.codomain, {}),
                    f"the codomain of view {view.member!r}",
                    where,
                )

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
            ``"Int"``, ``"String"``, `ITEM_FIELD` for the deduction's own
            items, or the key of a described data type.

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
        if isinstance(type_expr, QiecTypeName) and type_expr.name == self.item:
            return ITEM_FIELD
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
        syntax = self.syntax.get(name)
        self.described[key] = DeductionDataType(
            key=key,
            type=type_expr,
            syntax=syntax is not None,
            variable_sorts=() if syntax is None else syntax.variable_sorts,
        )
        scopes = (
            {} if syntax is None else {s.constructor: s.binds for s in syntax.scopes}
        )
        references = (
            {}
            if syntax is None
            else {r.constructor: r.sorts for r in syntax.references}
        )
        vocabularies = (
            {}
            if syntax is None
            else {v.constructor: v.values for v in syntax.vocabularies}
        )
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
            if substituted_type(constructor.result, {}) != substituted_type(
                _applied(family), {}
            ):
                raise DataTypeError(
                    f"{culprit} has type {key}, whose {owner} refines the family's "
                    "result type, so its values are not first-order data of one type",
                    constructor.line,
                    constructor.col,
                )
            binds = tuple(
                tuple(
                    self.field_key(
                        QiecTypeName(name=bound),
                        f"a variable bound by {owner}",
                        (constructor.line, constructor.col),
                    )
                    if bound in self.families
                    else bound
                    for bound in variables
                )
                for variables in scopes.get(constructor.name, ())
            )
            variable = syntax is not None and constructor.name == syntax.variable
            indexing = references.get(constructor.name, ())
            constructors.append(
                DeductionDataConstructor(
                    name=constructor.name,
                    fields=tuple(
                        NAT_FIELD
                        if variable or (indexing and indexing[position - 1])
                        else self.field_key(
                            substituted_type(field, substitution),
                            f"field {position} of {owner}",
                            (constructor.line, constructor.col),
                        )
                        for position, field in enumerate(constructor.arguments, 1)
                    ),
                    binds=binds if any(binds) else (),
                    variable=variable,
                    references=indexing,
                    vocabularies=vocabularies.get(constructor.name, ()),
                )
            )
        self.described[key] = DeductionDataType(
            key=key,
            type=type_expr,
            constructors=tuple(constructors),
            syntax=syntax is not None,
            variable_sorts=() if syntax is None else syntax.variable_sorts,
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


def substituted_type(
    type_expr: QiecTypeExpr,
    substitution: Mapping[str, QiecTypeExpr],
    bare_names: Mapping[tuple[int, int], str] = MappingProxyType({}),
) -> QiecTypeExpr:
    """Replace type parameters by arguments and drop source positions.

    Parameters
    ----------
    type_expr : QiecTypeExpr
        A field type.
    substitution : Mapping[str, QiecTypeExpr]
        The family's parameters' arguments.
    bare_names : Mapping[tuple[int, int], str]
        Unqualified occurrences that first name sorts bound by the deduction.

    Returns
    -------
    QiecTypeExpr
        The type at the arguments, without positions, so two equal types
        compare equal.
    """
    if isinstance(type_expr, QiecTypeName):
        written = bare_names.get((type_expr.line, type_expr.col), type_expr.name)
        found = substitution.get(written)
        return QiecTypeName(name=type_expr.name) if found is None else found
    if isinstance(type_expr, QiecTypeApplication):
        return QiecTypeApplication(
            constructor=type_expr.constructor,
            static_arguments=tuple(
                substituted_type(argument, substitution, bare_names)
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
    return type_key(substituted_type(slot, {}), where)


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
    return rule_variable_keys(statements, deduction)[0]


def _local(module: str, name: str) -> str:
    """The flat name of what a module writes by a name of its own.

    Parameters
    ----------
    module : str
        The module's dotted path.
    name : str
        The name as written there.

    Returns
    -------
    str
        The name in that module, or the name itself when it is flat already.
    """
    return name if split_module(name)[0] is not None else module_qualified(module, name)


def called_members(
    deductions: Iterable[DeductionDecl | DeductionSignatureDecl],
    families: DataFamilies,
) -> frozenset[str]:
    """The members of families that rules call, by flat name.

    A name below a family that is no constructor of it, such as ``Shape.eq``
    or ``Tree.show``, is a computation a deriving clause gives the family. The
    meta phase generates it once a computation calls it, so a rule is composed
    before any declaration of it exists.

    Parameters
    ----------
    deductions : Iterable[DeductionDecl | DeductionSignatureDecl]
        The deductions and the signatures whose rules are read.
    families : DataFamilies
        The program's families.

    Returns
    -------
    frozenset[str]
        The members that some conclusion or condition applies.
    """
    constructors = {
        family.name: {split_module(item.name)[1] for item in family.constructors}
        for family in families.families
    }
    found: set[str] = set()
    for deduction in deductions:
        home = split_module(deduction.name)[0]
        modules = (
            {
                origin.symbol: split_module(origin.origin)[0]
                for origin in deduction.rule_origins
            }
            if isinstance(deduction, DeductionDecl)
            else {}
        )
        for rule in deduction.rules:
            module = modules.get(rule.name, home)
            heads = set(_applied_names(rule.conclusion))
            if rule.guard is not None:
                heads.update(free_let_callees(rule.guard))
            for head in heads:
                for name in (head,) if module is None else (head, _local(module, head)):
                    family, separator, member = name.rpartition(".")
                    if (
                        separator
                        and family in constructors
                        and member not in constructors[family]
                    ):
                        found.add(name)
    return frozenset(found)


def _applied_names(expr: ObjectExpr) -> Iterator[str]:
    """The heads a conclusion applies, at any depth.

    Parameters
    ----------
    expr : ObjectExpr
        The conclusion, or a part of one.

    Yields
    ------
    str
        Each head, as written.
    """
    if isinstance(expr, ObjectEffectApply):
        yield expr.effect
    if isinstance(expr, ObjectCoproduct):
        parts = expr.components
    elif isinstance(expr, ObjectNegated):
        parts = (expr.value,)
    elif isinstance(expr, ObjectScope):
        parts = (expr.body,)
    else:
        parts = pattern_arguments(expr)
    for part in parts:
        yield from _applied_names(part)


def rule_variable_keys(
    statements: tuple[Statement, ...], deduction: DeductionDecl
) -> tuple[DeductionDecl, dict[str, dict[str, str | None]]]:
    """Describe a deduction's data and read the kind of each rule variable.

    Parameters
    ----------
    statements : tuple[Statement, ...]
        The flat program's statements, which declare the families.
    deduction : DeductionDecl
        A deduction, composed.

    Returns
    -------
    tuple of DeductionDecl and dict
        The deduction as `describe_data` returns it, and for each rule by
        name, the kind of each of its pattern variables: ``"Int"`` for an
        integer, ``"String"`` for a string, a data type's key for a value
        of that type, and
        ``None`` for a position or an item of the deduction.

    Raises
    ------
    DataTypeError
        As `describe_data`.
    """
    families = data_families(statements).with_(
        item=member_name(deduction.name, ITEM_SORT)
    )
    describer = _Describer(families)
    for constructor in deduction.item_constructors:
        describer.item_slots(constructor)
    describer.view_codomains(deduction)
    described, scopes = _typed(
        deduction.with_(data=tuple(describer.described.values())),
        families,
        _refined_atoms(statements, deduction),
        {
            **dict.fromkeys(called_members((deduction,), families)),
            **{
                statement.name: statement.result_type
                for statement in statements
                if isinstance(statement, QiecComputationDecl)
            },
        },
    )
    return described, {
        rule.name: {
            name: None if kind is None or kind == _PLAIN else kind[1]
            for name, kind in scopes.get(_node_key(rule), {}).items()
        }
        for rule in deduction.rules
    }


def _refined_atoms(
    statements: tuple[Statement, ...], deduction: DeductionDecl
) -> frozenset[str]:
    """The atoms and binders a deduction takes from the deductions it refines.

    A refinement writes its base's vocabulary as well as its own: a lexical
    category of ``Agree refines CCG`` may name ``S``, an atom of ``CCG``.
    Lexicon expansion merges the base later; the chain is followed here
    through the flat program's deductions, stopping where it repeats, since
    expansion reports a cycle with its own diagnostic.

    Parameters
    ----------
    statements : tuple[Statement, ...]
        The flat program's statements.
    deduction : DeductionDecl
        The deduction.

    Returns
    -------
    frozenset[str]
        The atoms and binders of every deduction on its ``refines`` chain,
        empty when it refines none or the chain names no deduction.
    """
    deductions = {
        statement.name: statement
        for statement in statements
        if isinstance(statement, DeductionDecl)
    }
    inherited: set[str] = set()
    seen = {deduction.name}
    base = deductions.get(deduction.refines) if deduction.refines else None
    while base is not None and base.name not in seen:
        seen.add(base.name)
        inherited.update(base.atoms)
        inherited.update(base.binders)
        base = deductions.get(base.refines) if base.refines else None
    return frozenset(inherited)


def data_constructors(
    families: DataFamilies,
    constructors: tuple[DeductionItemConstructor, ...],
    module: str | None,
    views: tuple[DeductionView, ...] = (),
    where: _Where = (0, 0),
    *,
    reader: str | None = None,
) -> dict[str, tuple[str, ...]]:
    """The spellings of the constructors of the data item constructors hold.

    Parameters
    ----------
    families : DataFamilies
        The program's families (`data_families`).
    constructors : tuple[DeductionItemConstructor, ...]
        Item constructors.
    module : str | None
        The module whose rules spell them, ``None`` for the root.
    views : tuple[DeductionView, ...]
        The views through which the rules read values of the slots' types,
        whose codomains' constructors the rules spell as well.
    where : tuple[int, int]
        What a refusal of a view's codomain blames.
    reader : str | None
        The module that reads the spelling given for each.

    Returns
    -------
    dict[str, tuple[str, ...]]
        Each spelling the module's rules name a constructor of a data type
        the slots reach by (`constructor_spellings`), with the ones that name
        the constructors through their types in the reading module, which no
        variable shares: several when types share the constructor's name.

    Raises
    ------
    DataTypeError
        If a data slot's type, a field type reached from it, or a view's
        codomain is not first-order data.
    """
    describer = _Describer(families)
    for constructor in constructors:
        describer.item_slots(constructor)
    describer.rule_views(views, constructors, where)
    spelled: dict[str, tuple[str, ...]] = {}
    for data in describer.described.values():
        for constructor in data.constructors:
            owner, local = split_module(constructor.name)
            type_name = split_module(data.key)[1] if owner == reader else data.key
            for spelling in constructor_spellings(constructor.name, data.key, module):
                spelled[spelling] = (
                    *spelled.get(spelling, ()),
                    f"{type_name}.{local}",
                )
    return spelled


def slot_data_keys(constructor: DeductionItemConstructor) -> tuple[str | None, ...]:
    """The data type key of each slot of an item constructor.

    Parameters
    ----------
    constructor : DeductionItemConstructor
        A declared item constructor.

    Returns
    -------
    tuple[str | None, ...]
        The key of each data slot's type, and ``None`` for ``Nat`` and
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
``("scalar", key)`` for data without constructors, an integer or a string,
``("reference", sort)`` for a bound variable of an index sort of a syntax,
and ``("plain",)`` for a position or an item."""

_PLAIN: _Kind = ("plain",)

_TEXT: _Kind = ("scalar", TEXT_FIELD)

_INT: _Kind = ("scalar", INT_FIELD)


def _pattern_literal(argument: ObjectExpr) -> int | str | None:
    """The value a pattern argument writes as a literal, if it is one.

    Parameters
    ----------
    argument : ObjectExpr
        A pattern argument.

    Returns
    -------
    int or str or None
        The number of a numeral, the string of a string literal, or
        ``None`` for any other pattern.
    """
    if isinstance(argument, TypeName) and argument.name.isdigit():
        return int(argument.name)
    if isinstance(argument, ObjectText):
        return argument.value
    return None


def _field_kind(field: str) -> _Kind:
    """The kind of a slot or field of a resolved type key.

    Parameters
    ----------
    field : str
        ``"Nat"``, ``"Int"``, ``"String"``, `ITEM_FIELD`, or a data type's
        key.

    Returns
    -------
    tuple[str, ...]
        Plain for a variable's index or an item, scalar for an integer or a
        string, data otherwise.
    """
    if field in (NAT_FIELD, ITEM_FIELD):
        return _PLAIN
    if field in SCALAR_FIELDS:
        return ("scalar", field)
    return _data_kind(field)


def _variable_kind(sort: str, types: Mapping[str, DeductionDataType]) -> _Kind:
    """The kind of a variable a scope binds.

    Parameters
    ----------
    sort : str
        The variable's sort.
    types : Mapping[str, DeductionDataType]
        The deduction's data types, by key.

    Returns
    -------
    tuple[str, ...]
        Data for an object sort, whose variables are terms, and a reference
        for an index sort, whose variables only its fields name.
    """
    return _data_kind(sort) if sort in types else ("reference", sort)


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


type _Node = SequentRule | DeductionDecl | StructuralOperationDecl | StructuralLawDecl
"""What writes a group of patterns: a rule, the declaration (its lexicon), or
a structural view's operation template or law."""

type _NodeKey = tuple[str, str]
"""A rule or the declaration, by kind and name: patterns read in different
passes are different objects, so the inference keys what it learns of a
rule's variables by name."""


def _node_key(node: _Node) -> _NodeKey:
    """The key of the rule, declaration, template or law that writes a pattern.

    Parameters
    ----------
    node : _Node
        The rule, the declaration for a lexicon category, or a structural
        operation or law.

    Returns
    -------
    tuple[str, str]
        ``("rule", NAME)``, ``("deduction", NAME)``, or ``("operation",
        ORIGIN.NAME)`` and ``("law", ORIGIN.NAME)``.
    """
    if isinstance(node, StructuralOperationDecl):
        return ("operation", f"{node.origin}.{node.name}")
    if isinstance(node, StructuralLawDecl):
        return ("law", f"{node.origin}.{node.name}")
    return ("rule" if isinstance(node, SequentRule) else "deduction", node.name)


class _Typing:
    """Infer which slots of a deduction's patterns hold data, and of which type.

    The inference is the least fixed point of four clauses over the slots a
    shared variable connects: a declared item constructor fixes each slot; a
    data constructor written in a slot fixes the slot to its type and its
    arguments to its field types; an atom, a declared item constructor or an
    offset fixes a plain slot; a variable gives every slot it fills one
    kind. A numeral fits a position and an integer alike, so it fixes
    nothing. A slot no clause fixes is plain.

    Parameters
    ----------
    deduction : DeductionDecl
        The deduction, with its data described.
    families : DataFamilies
        The program's families, whose constructors a pattern may name.
    inherited : frozenset[str]
        The atoms and binders it takes from the deductions it refines.
    computations : Mapping[str, QiecTypeExpr | None]
        The program's computations by name, each with its result type, or
        ``None`` for a member not yet generated (`called_members`). A
        conclusion may call one; a pattern may not.
    """

    def __init__(
        self,
        deduction: DeductionDecl,
        families: DataFamilies,
        inherited: frozenset[str] = frozenset(),
        computations: Mapping[str, QiecTypeExpr | None] = MappingProxyType({}),
    ) -> None:
        self.deduction = deduction
        # The types with a constructor of each flat name.
        self.constructed: dict[str, tuple[str, ...]] = {}
        for family in families.families:
            for constructor in family.constructors:
                local = split_module(constructor.name)[1]
                for name in (constructor.name, f"{family.name}.{local}"):
                    self.constructed[name] = (
                        *self.constructed.get(name, ()),
                        family.name,
                    )
        self.computations = computations
        self.types = {data.key: data for data in deduction.data}
        self.home = split_module(deduction.name)[0]
        self.rule_modules = {
            origin.symbol: split_module(origin.origin)[0]
            for origin in deduction.rule_origins
        }
        # A view writes the templates of its operations, and so the images
        # of its laws, in the view's module.
        self.view_modules: dict[_NodeKey, str | None] = {
            _node_key(node): split_module(structure.view)[0]
            for structure in deduction.structure
            for node in (*structure.operations, *structure.laws)
        }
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
        self.atoms = frozenset((*deduction.atoms, *deduction.binders, *inherited))
        # The atoms and constructors of the deduction's declared sorts, each
        # with the constructor of the sort's family it is, and the keys of
        # those families.
        self.sorted = {
            symbol: member_name(deduction.name, symbol)
            for sort in deduction.declared_sorts
            for symbol in sort.symbols
        }
        self.sorts = {sort.family: sort.name for sort in deduction.declared_sorts}
        # The bare labels an open reads as imported constructors, by the
        # module that writes them.
        self.opened: dict[tuple[str | None, str], str] = {
            (split_module(item.origin)[0], item.name): item.reference
            for item in deduction.opened
        }
        # Each spelling a constructor has in some module a rule may come
        # from, with the types it names a constructor of.
        self.owners: dict[str, list[str]] = {}
        modules = {
            self.home,
            *self.rule_modules.values(),
            *self.view_modules.values(),
        }
        for data in deduction.data:
            for constructor in data.constructors:
                for spelling in sorted(
                    {
                        spelled
                        for module in modules
                        for spelled in constructor_spellings(
                            constructor.name, data.key, module
                        )
                    }
                ):
                    if data.key not in self.owners.get(spelling, []):
                        self.owners.setdefault(spelling, []).append(data.key)
        # Per rule, the kinds of the values each variable is instantiated
        # at: a variable holding the body of a scope with ``n`` variables
        # is written ``A[t_1, ..., t_n]`` at a term of a syntax, and a bare
        # one there holds a term with no parameters.
        self.parameters: dict[_NodeKey, dict[str, list[_Kind | None]]] = {}
        # Per rule, the names its scopes bind.
        self.scoped: dict[_NodeKey, set[str]] = {}
        # Per rule, the views through which its patterns read a value of an
        # abstract type, by that type's key, each with its codomain's key.
        self.views: dict[_NodeKey, dict[str, list[tuple[DeductionView, str]]]] = {}
        for rule in deduction.rules:
            for view in rule.readable:
                codomain = slot_key(view.codomain, (rule.line, rule.col))
                if codomain in self.types:
                    self.views.setdefault(_node_key(rule), {}).setdefault(
                        slot_key(view.type, (rule.line, rule.col)), []
                    ).append((view, codomain))
        # Per rule, each distinct pattern it reads through a view, by the
        # view's operation and the pattern as written, in the order the
        # rule writes them.
        self.view_uses: dict[
            _NodeKey, dict[tuple[str, str], tuple[ObjectExpr, DeductionView, str]]
        ] = {}
        # Whether an application at a slot whose kind is not yet known is
        # left for later: under views a constructor reads differently at a
        # slot of an abstract type, so it is read once the other clauses
        # have fixed what they can (`solve`).
        self.deferring = bool(self.views)
        # The rule's conclusion being read, whose arguments may be computed
        # from what the premises matched; None while reading a pattern that
        # is matched.
        self.conclusion: ObjectExpr | None = None
        self.changed = True

    def refusal(
        self, message: str, node: _Node, at: ObjectExpr | None = None
    ) -> tuple[str, int, int]:
        """The text and the place of a refusal at a rule or at the declaration.

        Parameters
        ----------
        message : str
            What is wrong.
        node : _Node
            Where.
        at : ObjectExpr or None
            The term to blame, when it has a location of its own. A term
            written off the rule's line, as the clause of a former is, is
            blamed where it is written, and the text names the rule.

        Returns
        -------
        tuple[str, int, int]
            The text, with the deduction and any rule that reads the term
            named in it, and the line and column to blame.
        """
        place = node if at is None or not at.line else at
        reader = (
            f" (read in rule {node.name!r} on line {node.line})"
            if isinstance(node, SequentRule) and place.line != node.line
            else ""
        )
        return (
            f"deduction {self.deduction.name!r}: {message}{reader}",
            place.line,
            place.col,
        )

    def fail(self, message: str, node: _Node, at: ObjectExpr | None = None) -> NoReturn:
        """Refuse the deduction at a rule or at the declaration.

        Parameters
        ----------
        message : str
            What is wrong.
        node : _Node
            Where.
        at : ObjectExpr or None
            The term to blame, as in `refusal`.

        Raises
        ------
        DataTypeError
            Always.
        """
        raise DataTypeError(*self.refusal(message, node, at))

    def module(self, node: _Node) -> str | None:
        """The module whose names a pattern is written in.

        Parameters
        ----------
        node : _Node
            The rule, declaration, operation or law writing the pattern.

        Returns
        -------
        str | None
            The module that declares a rule (its origin in a composed
            deduction) or the view that sends an operation or a law, and
            otherwise the deduction's; ``None`` for the root module.
        """
        if isinstance(node, StructuralOperationDecl | StructuralLawDecl):
            return self.view_modules[_node_key(node)]
        if isinstance(node, SequentRule) and node.name in self.rule_modules:
            return self.rule_modules[node.name]
        return self.home

    def spelling(self, written: str, node: _Node) -> str:
        """The spelling a label names a constructor by in its module.

        A bare label an ``open`` of the writing module reads as an imported
        constructor is that constructor's flat name; any other label is as
        written. The typing reads the deduction's atoms, binders and item
        constructors before it asks for a constructor, so the vocabulary
        takes a name first. A symbol of a declared sort is vocabulary too,
        and names the constructor of the sort's family it is.

        Parameters
        ----------
        written : str
            The label as written.
        node : _Node
            The rule, declaration, operation or law writing it.

        Returns
        -------
        str
            The spelling `constructor_spellings` reads.
        """
        if written in self.sorted:
            return self.sorted[written]
        return self.opened.get((self.module(node), written), written)

    def named(
        self, key: str, written: str, node: _Node
    ) -> DeductionDataConstructor | None:
        """The constructor of a data type a label names, read where it is written.

        Parameters
        ----------
        key : str
            The data type's key.
        written : str
            The label as written.
        node : _Node
            The rule, declaration, operation or law writing it.

        Returns
        -------
        DeductionDataConstructor | None
            The constructor, if the label names one of the type's.
        """
        return self.types[key].named(self.spelling(written, node), self.module(node))

    def constructs(self, name: str, node: _Node) -> tuple[str, ...]:
        """The types whose constructor a bare name denotes where it is written.

        A name is read as a variable the rule or the operation declares, a
        symbol of the deduction's vocabulary, a constructor the writing
        module declares or one it opens, and only then as a pattern
        variable; the slot it fills has no part in it.

        Parameters
        ----------
        name : str
            The name as written.
        node : _Node
            The rule, declaration, operation or law writing it.

        Returns
        -------
        tuple[str, ...]
            The types, several when they share the constructor's name, and
            none when the name denotes no constructor.
        """
        if name in self.atoms:
            return ()
        if isinstance(node, StructuralOperationDecl | StructuralLawDecl):
            declared = _holes(node)
        elif isinstance(node, SequentRule):
            declared = tuple(binder.name for binder in node.parameters)
        else:
            declared = ()
        if name in declared:
            return ()
        if name in self.sorted:
            return self.constructed[self.sorted[name]]
        return self.constructed.get(self.flat(name, node), ())

    def flat(self, name: str, node: _Node) -> str:
        """The flat name a bare name has where it is written.

        Parameters
        ----------
        name : str
            The name as written.
        node : _Node
            The rule, declaration, operation or law writing it.

        Returns
        -------
        str
            What an ``open`` of the writing module reads the name as, or the
            name as a declaration of that module.
        """
        module = self.module(node)
        return self.opened.get(
            (module, name),
            name if module is None else _local(module, name),
        )

    def read(self, name: str, node: _Node, *, applied: bool) -> str:
        """The name a value expression of a rule reads.

        A name of the deduction stays, as it hides a computation's and a
        constructor's; `_resolved_condition` spells it as the member it is.

        Parameters
        ----------
        name : str
            The name as written.
        node : _Node
            The rule.
        applied : bool
            Whether it is the head of a call, which alone may name a
            computation.

        Returns
        -------
        str
            The flat name of the constructor or the computation it denotes,
            and otherwise the name as written.
        """
        if name in self.declared or name in self.atoms or name in self.sorted:
            return name
        flat = self.flat(name, node)
        if self.constructs(name, node) or (applied and flat in self.computations):
            return flat
        return self.spelling(name, node)

    def free(self, name: str, node: _Node) -> bool:
        """Whether a name of an expression is a variable the premises must bind.

        Parameters
        ----------
        name : str
            The name, as `read` gives it.
        node : _Node
            The rule.

        Returns
        -------
        bool
            Whether it is an identifier that names no symbol of the
            deduction and no constructor.
        """
        named = TypeName(name=name)
        return (
            is_pattern_variable(named, self.atoms)
            and name not in self.declared
            and not self.constant(named, node)
        )

    def constant(self, expr: ObjectExpr, node: _Node) -> bool:
        """Whether an identifier of a pattern names a constructor, never a variable.

        Parameters
        ----------
        expr : ObjectExpr
            A pattern.
        node : _Node
            The rule, declaration, operation or law writing it.

        Returns
        -------
        bool
            Whether it is a name written through a type or an import, or a
            bare one that denotes a constructor (`constructs`).
        """
        return (
            isinstance(expr, TypeName)
            and expr.name not in self.atoms
            and LABEL_SEPARATOR not in expr.name
            and (
                "." in expr.name
                or split_module(expr.name)[0] is not None
                or bool(self.constructs(expr.name, node))
            )
        )

    def described(self, types: Iterable[str]) -> str:
        """What a constructor's name denotes, for a refusal.

        Parameters
        ----------
        types : Iterable[str]
            The keys of the data types it is a constructor of.

        Returns
        -------
        str
            ``of sort Mode`` for a declared sort, ``a constructor of KEY``
            for other data.
        """
        keys = tuple(types)
        sorts = [f"of sort {self.sorts[key]}" for key in keys if key in self.sorts]
        data = [f"of {key}" for key in keys if key not in self.sorts]
        if data:
            data[0] = f"a constructor {data[0]}"
        return " and ".join((*sorts, *data))

    def named_constructor(
        self, expr: TypeName, expected: _Kind | None, node: _Node
    ) -> _Kind | None:
        """Read an identifier that names a constructor in the slot it fills.

        Parameters
        ----------
        expr : TypeName
            The identifier (`constant`).
        expected : tuple[str, ...] or None
            The kind of the slot, when known.
        node : _Node
            The rule, declaration, operation or law writing it.

        Returns
        -------
        tuple[str, ...] | None
            The kind of the constructor's type, or ``None`` while neither
            the slot nor the name says which type that is.

        Raises
        ------
        DataTypeError
            If the slot holds no value of the constructor's type, or the
            constructor takes arguments; a `ConstructorPlaceError` when the
            name is a constructor in scope where it is written.
        """
        name = expr.name
        denoted = self.constructs(name, node)
        owners = self.owners_of(name, node)
        advice = (
            "; a name in scope as a constructor is that constructor, never a "
            "variable, so rename the variable if one is meant"
            if denoted
            else ""
        )
        if expected is None:
            if self.deferring or len(owners) > 1:
                return None
            if owners:
                expected = _data_kind(owners[0])
        found = (
            self.named(expected[1], name, node)
            if expected is not None and expected[0] == "data"
            else None
        )
        slot = (
            "a symbol of the deduction or a position"
            if expected is None or expected == _PLAIN
            else _spell(expected)
        )
        if found is None:
            types = denoted or tuple(owners)
            if not types and expected is not None and expected[0] == "data":
                self.constructor(expected[1], name, node, expr)
            if not types:
                self.fail(
                    f"{name!r} is no symbol of the deduction and no constructor of "
                    "the data its items hold",
                    node,
                    expr,
                )
            wrong = (
                f"{name!r} is {self.described(types)}, written where {slot} is "
                f"expected{advice}"
            )
        elif found.fields:
            wrong = (
                f"{name!r} takes {len(found.fields)} arguments and is written with "
                f"none{advice}"
            )
        else:
            return expected
        if not denoted:
            self.fail(wrong, node, expr)
        raise ConstructorPlaceError(
            *self.refusal(wrong, node, expr), constructor=name, slot=slot
        )

    def owners_of(self, symbol: str, node: _Node) -> list[str]:
        """The data types a head names a constructor of, read where it is written.

        Parameters
        ----------
        symbol : str
            The head as written.
        node : _Node
            The rule, declaration, operation or law writing it.

        Returns
        -------
        list[str]
            The keys of the types with a constructor of that spelling in the
            node's module (`constructor_spellings`).
        """
        spelled = self.spelling(symbol, node)
        return [
            key
            for key in self.owners.get(spelled, [])
            if self.named(key, symbol, node) is not None
        ]

    def constructor(
        self, key: str, name: str, node: _Node, at: ObjectExpr | None = None
    ) -> DeductionDataConstructor:
        """The constructor of a data type that a pattern names.

        Parameters
        ----------
        key : str
            The data type's key.
        name : str
            The name written.
        node : _Node
            Where, for diagnostics.
        at : ObjectExpr or None
            The term applying the name, for a more precise location.

        Returns
        -------
        DeductionDataConstructor
            The constructor.

        Raises
        ------
        DataTypeError
            If the type has no constructor of that name.
        """
        found = self.named(key, name, node)
        if found is not None:
            return found
        data = self.types[key]
        if (
            data.syntax
            and data.variable() is None
            and name.rsplit(".", 1)[-1] == VARIABLE_MEMBER
        ):
            self.fail(
                f"{name!r} is written where a {key} is expected, and {key} has no "
                f"variables: a sort of a syntax has the variable constructor "
                f"`{key}.{VARIABLE_MEMBER}` when a constructor of the syntax binds "
                f"a {key}, and none does",
                node,
            )
        if self.spelling(name, node) in self.computations:
            self.fail(
                f"{name!r} is a computation, applied where a {key} is expected; a "
                "pattern names values by constructors and variables and does not "
                f"call a computation, so write a constructor of {key} or a variable",
                node,
            )
        self.fail(
            f"{name!r} is written where a {key} is expected, and {key} has no "
            "constructor of that name",
            node,
            at,
        )

    def unify(
        self,
        known: _Kind | None,
        found: _Kind,
        what: str,
        node: _Node,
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
        node : _Node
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
            hint = (
                "; an item constructor's slot written `Nat` holds a position and "
                "one written `Int` an integer, and a rule matches neither with "
                "the other"
                if {known, found} == {_INT, _PLAIN}
                else ""
            )
            self.fail(
                f"{what} holds both {_spell(known)} and {_spell(found)}{hint}", node
            )
        return known

    def offset(
        self, argument: ObjectExpr, kind: _Kind | None, what: str, node: _Node
    ) -> None:
        """Refuse an offset written in a slot that holds an integer.

        Parameters
        ----------
        argument : ObjectExpr
            The argument as written.
        kind : tuple[str, ...] | None
            The kind of the slot it fills, when known.
        what : str
            The slot, for the diagnostic.
        node : _Node
            The rule.

        Raises
        ------
        DataTypeError
            If the argument is an offset and the slot holds an integer.
        """
        if isinstance(argument, ObjectOffset) and kind == _INT:
            self.fail(
                f"`{argument.variable} + {argument.offset}` is written in {what}, "
                "which holds an integer; an offset matches a natural number, "
                "which an item constructor's slot written `Nat` holds",
                node,
            )

    def lexical(
        self, expr: ObjectExpr, expected: _Kind | None, node: DeductionDecl
    ) -> None:
        """Refuse a part of a lexical category that is no atom's application.

        A lexical category is a closed term built from the deduction's atoms,
        so its labels name atoms and nothing else: no string, no constructor
        of a data type, and no variable. A symbol of a declared sort is one of
        the atoms, written in a slot of that sort. A label is read as the
        deduction's vocabulary first, so an atom keeps its name beside a
        constructor.

        Parameters
        ----------
        expr : ObjectExpr
            A part of the category.
        expected : tuple[str, ...] | None
            The kind of the slot it fills, when known.
        node : DeductionDecl
            The deduction whose lexicon writes it.

        Raises
        ------
        DataTypeError
            If the part is a string, fills a slot that holds data, or is a
            variable.
        """
        written = (
            f"the string {_quoted(expr)}"
            if isinstance(expr, ObjectText)
            else f"{_written(expr)}, a value of {_spell(expected)},"
            if expected is not None
            and expected != _PLAIN
            and expected[1] not in self.sorts
            and not (expected == _INT and _is_numeral(expr))
            else None
        )
        if written is not None:
            self.fail(
                f"the lexicon of {node.name!r} writes {written} in a category; a "
                "lexical category is built from the deduction's atoms and holds "
                "no data, so a rule states the data an entry's item carries",
                node,
            )
        if (
            isinstance(expr, TypeName)
            and not expr.name.isdigit()
            and expr.name not in self.sorted
            and is_pattern_variable(expr, self.atoms)
        ):
            self.fail(
                f"the lexicon of {node.name!r} writes {expr.name!r}, which is no "
                "atom of the deduction; a lexical category is a closed term "
                "built from its atoms",
                node,
            )

    def walk(
        self,
        expr: ObjectExpr,
        expected: _Kind | None,
        variables: dict[str, _Kind | None],
        node: _Node,
        bound: tuple[tuple[str, _Kind], ...] = (),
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
        node : _Node
            The rule, for diagnostics.
        bound : tuple[tuple[str, tuple[str, ...]], ...]
            The names the scopes around the pattern bind, with the kind of
            each, innermost last.

        Returns
        -------
        tuple[str, ...] | None
            The pattern's own kind, when it determines one.
        """
        if isinstance(expr, ObjectScope):
            self.fail(
                f"the scope '{' '.join(expr.names)}. ...' is written where no "
                "constructor binds a variable",
                node,
            )
        if isinstance(node, DeductionDecl):
            self.lexical(expr, expected, node)
        if isinstance(expr, TypeName):
            found = next(
                (kind for name, kind in reversed(bound) if name == expr.name), None
            )
            if found is not None:
                if expected is not None and expected != found:
                    self.fail(
                        f"the bound variable {expr.name!r} is {_spell(found)}, "
                        f"written where {_spell(expected)} is expected",
                        node,
                    )
                return found
        if (
            isinstance(expr, TypeName)
            and self.constant(expr, node)
            and self.through_view(expr, expected, node) is None
        ):
            return self.named_constructor(expr, expected, node)
        if isinstance(expr, ObjectOffset | ObjectFeatures):
            name = expr.variable if isinstance(expr, ObjectOffset) else expr.atom
            types = self.constructs(name, node)
            if types and all(name != other for other, _ in bound):
                self.fail(
                    f"`{_emit_object_expr(expr)}` reads {name!r} as a variable, and "
                    f"it is {self.described(types)}; a name in scope as a "
                    "constructor is that constructor, so rename the variable",
                    node,
                    expr,
                )
        if self.computes(expr, expected, node):
            if bound:
                self.fail(
                    f"`{_emit_object_expr(expr)}` is computed under the binder of "
                    f"{bound[-1][0]!r}; a conclusion computes from what the "
                    "premises matched, and a bound variable has no value",
                    node,
                )
            return self.computed(expr, expected, node)
        syntax = (
            expected is not None
            and expected[0] == "data"
            and self.types[expected[1]].syntax
        )
        if isinstance(expr, ObjectFeatures):
            if expected is not None and expected[0] == "scalar":
                self.fail(
                    f"{expr.atom}[...] is written where {_spell(expected)} is expected; "
                    "brackets instantiate only a term of a syntax",
                    node,
                )
            if expected is not None and expected[0] == "data":
                if not syntax:
                    self.fail(
                        f"{expr.atom}[...] is written where a value of {expected[1]} "
                        "is expected; brackets instantiate only a term of a syntax, "
                        f"and {expected[1]} is a declared family",
                        node,
                    )
                return self.instantiation(expr, expected, variables, node, bound)
            return _PLAIN
        if (
            syntax
            and is_pattern_variable(expr, self.atoms)
            and isinstance(expr, TypeName)
            and expected is not None
            and self.named(expected[1], expr.name, node) is None
        ):
            self.instantiated(expr.name, 0, expected, node)
        if isinstance(expr, ObjectOffset):
            if expected is not None and expected != _PLAIN:
                self.fail(
                    f"`{expr.variable} + {expr.offset}` is a number, written where "
                    f"{_spell(expected)} is expected",
                    node,
                    expr,
                )
            variables[expr.variable] = self.unify(
                variables.get(expr.variable),
                _PLAIN,
                f"variable {expr.variable!r}",
                node,
            )
            return _PLAIN
        if isinstance(expr, ObjectText):
            if expected is not None and expected != _TEXT:
                self.fail(
                    f"the string {_quoted(expr)} is written where "
                    f"{_spell(expected)} is expected",
                    node,
                    expr,
                )
            return _TEXT
        if self.through_view(expr, expected, node) is not None:
            assert expected is not None
            return self.view_pattern(expr, expected, variables, node, bound)
        if expected == _INT and _is_numeral(expr):
            return _INT
        if expr is self.conclusion and isinstance(expr, ObjectCoproduct):
            self.fail(
                f"the conclusion `{_emit_object_expr(expr)}` is a sum; a conclusion "
                "is an item, and it computes the values the item holds",
                node,
            )
        if isinstance(expr, ObjectCoproduct | ObjectNegated):
            self.fail(
                f"`{_emit_object_expr(expr)}` is an expression written where a "
                "rule matches a value; a premise names values and does not compute "
                "them, except that `I + 1` matches a position. Write a variable "
                "here and the expression in the conclusion",
                node,
            )
        if (
            expected is not None
            and expected[0] == "scalar"
            and not is_pattern_variable(expr, self.atoms)
        ):
            scalar = _spell(expected)
            self.fail(
                f"{_written(expr)} is written where {scalar} is expected; "
                f"{scalar} slot of a pattern holds {scalar} literal or a variable"
                + (
                    ", and a conclusion may compute it with `+`, `-` and calls of "
                    "the program's computations"
                    if self.conclusion is not None
                    else ""
                ),
                node,
            )
        if isinstance(expr, TypeName):
            if expected is not None and expected[0] == "data":
                key = expected[1]
                if expr.name.isdigit():
                    self.fail(
                        f"the numeral {expr.name} is written where a {key} is expected",
                        node,
                        expr,
                    )
                if expr.name in self.atoms:
                    self.fail(
                        f"{expr.name!r} is an atom of sort {ITEM_SORT}, written where a "
                        f"{key} is expected",
                        node,
                        expr,
                    )
                named = self.named(key, expr.name, node)
                if named is not None and not named.fields:
                    return expected
            if expr.name.isdigit():
                return expected
            if expr.name in self.atoms:
                return _PLAIN
            if is_pattern_variable(expr, self.atoms):
                known = variables.get(expr.name)
                if (
                    isinstance(node, StructuralOperationDecl | StructuralLawDecl)
                    and expected is not None
                    and expected != _PLAIN
                    and expr.name in _holes(node)
                ):
                    what = (
                        "operation"
                        if isinstance(node, StructuralOperationDecl)
                        else "equation"
                    )
                    self.fail(
                        f"variable {_holes(node).index(expr.name) + 1} of {what} "
                        f"{node.name!r} stands for a structure, an item, and is "
                        f"written where {_spell(expected)} is expected",
                        node,
                    )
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
            constructor = self.constructor(expected[1], symbol, node, expr)
            self.arguments(constructor, arguments, variables, node, bound, expr)
            return expected
        if (
            self.deferring
            and expected is None
            and isinstance(expr, ObjectEffectApply)
            and symbol not in self.declared
            and symbol not in self.atoms
        ):
            return None
        owners = self.owners_of(symbol, node)
        if (
            isinstance(expr, ObjectEffectApply)
            and symbol not in self.declared
            and symbol not in self.atoms
            and owners
        ):
            if len(owners) > 1:
                self.fail(
                    f"{symbol!r} is a constructor of {', '.join(owners)}, and the "
                    "slot it fills does not say which",
                    node,
                )
            constructor = self.constructor(owners[0], symbol, node)
            self.arguments(constructor, arguments, variables, node, bound, expr)
            return _data_kind(owners[0])
        kinds = self.items.setdefault(symbol, [None] * len(arguments))
        if len(kinds) < len(arguments):
            kinds.extend([None] * (len(arguments) - len(kinds)))
        for index, argument in enumerate(arguments):
            if not self.computes(argument, kinds[index], node):
                self.offset(
                    argument, kinds[index], f"slot {index + 1} of {symbol!r}", node
                )
            found = self.walk(argument, kinds[index], variables, node, bound)
            if found is not None:
                kinds[index] = self.unify(
                    kinds[index], found, f"slot {index + 1} of {symbol!r}", node
                )
        return _PLAIN

    def computes(self, expr: ObjectExpr, expected: _Kind | None, node: _Node) -> bool:
        """Whether an argument of a rule's conclusion is computed.

        A sum of numbers or of strings is, a difference or a negative number
        is, and so is a call of one of the program's computations,
        which a name of the deduction or a constructor of a data type
        hides. ``N + 1`` in a slot that holds an integer is a sum; in any
        other slot it is the position after ``N``.

        Parameters
        ----------
        expr : ObjectExpr
            The argument.
        expected : tuple[str, ...] or None
            The slot's kind, when known.
        node : _Node
            What writes it.

        Returns
        -------
        bool
            Whether the rule computes its value.
        """
        if self.conclusion is None or expr is self.conclusion:
            return False
        if isinstance(expr, ObjectCoproduct | ObjectNegated):
            return True
        if isinstance(expr, ObjectOffset):
            return expected == _INT
        return (
            isinstance(expr, ObjectEffectApply)
            and self.read(expr.effect, node, applied=True) in self.computations
            and expr.effect not in self.declared
            and expr.effect not in self.atoms
            and not self.owners_of(expr.effect, node)
        )

    def computed(
        self, expr: ObjectExpr, expected: _Kind | None, node: _Node
    ) -> _Kind | None:
        """Constrain the slot a computed argument of a conclusion fills.

        Parameters
        ----------
        expr : ObjectExpr
            The argument, an expression (`computes`).
        expected : tuple[str, ...] or None
            The slot's kind, when known.
        node : _Node
            The rule.

        Returns
        -------
        tuple[str, ...] | None
            The kind of the expression's value, when the expression or the
            slot fixes it.

        Raises
        ------
        DataTypeError
            If the slot holds a value of another type.
        """
        if isinstance(expr, ObjectEffectApply):
            result = self.computations[self.read(expr.effect, node, applied=True)]
            if result is None:
                return expected
            if isinstance(result, QiecTypeName) and result.name in (
                INT_FIELD,
                NAT_FIELD,
            ):
                # A position is computed as the integer it is, so the result
                # does not say whether an undeclared slot holds one.
                if expected is None or expected == _PLAIN:
                    return expected
                found = _INT
            else:
                key = slot_key(result, (expr.line, expr.col))
                found = (
                    _TEXT
                    if key == TEXT_FIELD
                    else _data_kind(key)
                    if key in self.types
                    else _PLAIN
                )
        else:
            if expected in (None, _INT, _PLAIN, _TEXT):
                return expected
            self.fail(
                f"`{_emit_object_expr(expr)}` is a sum, a number or a string, "
                f"written where {_spell(expected)} is expected",
                node,
            )
        if expected is not None and found != expected:
            assert found is not None
            self.fail(
                f"`{_emit_object_expr(expr)}` computes {_spell(found)}, written "
                f"where {_spell(expected)} is expected",
                node,
            )
        return found

    def through_view(
        self, expr: ObjectExpr, expected: _Kind | None, node: _Node
    ) -> tuple[DeductionView, str] | None:
        """The view a pattern written at a slot of an abstract type reads through.

        A slot of a type that a view reads (`DeductionView`) holds values
        no pattern can take apart directly, since the type has no
        constructors where the deduction is written. A constructor
        written there is a constructor of a view's codomain, and the
        pattern matches a value whose image under that view it matches.
        A name that is no constructor of a codomain is a variable.

        Parameters
        ----------
        expr : ObjectExpr
            The pattern.
        expected : tuple[str, ...] or None
            The slot's kind, when known.
        node : _Node
            What writes it.

        Returns
        -------
        tuple[DeductionView, str] | None
            The view and its codomain's key, or ``None`` when no view of
            the rule reads the slot's type or the pattern is a variable or
            a literal.

        Raises
        ------
        DataTypeError
            If the pattern applies a constructor of no codomain of the
            type's views or a constructor of several.
        """
        if expected is None or expected == _PLAIN:
            return None
        key = expected[1]
        views = self.views.get(_node_key(node), {}).get(key, [])
        if not views:
            return None
        symbol = expr.name if isinstance(expr, TypeName) else pattern_symbol(expr)
        if symbol is None or symbol.isdigit() or symbol in self.atoms:
            return None
        found = [
            (view, codomain)
            for view, codomain in views
            if self.named(codomain, symbol, node) is not None
        ]
        if isinstance(expr, TypeName) and (
            not found or any(self.named(c, symbol, node).fields for _, c in found)
        ):
            return None
        if not found:
            if not isinstance(expr, ObjectEffectApply):
                return None
            readings = ", ".join(
                f"`{view.member}` to {codomain}" for view, codomain in views
            )
            self.fail(
                f"{symbol!r} is written where a {key} is expected; {key} is "
                f"abstract here, so a pattern reads it through a view of its "
                f"signature ({readings}), and no codomain has a constructor "
                f"{symbol!r}",
                node,
            )
        if len(found) > 1:
            self.fail(
                f"{symbol!r} is written where a {key} is expected, and it is a "
                "constructor of the codomain of several views of the signature ("
                + ", ".join(f"`{view.member}` to {c}" for view, c in found)
                + "), so the pattern does not say which one reads the value",
                node,
            )
        return found[0]

    def view_pattern(
        self,
        expr: ObjectExpr,
        expected: _Kind,
        variables: dict[str, _Kind | None],
        node: _Node,
        bound: tuple[tuple[str, _Kind], ...],
    ) -> _Kind:
        """Constrain a pattern that reads a value of an abstract type through a view.

        Parameters
        ----------
        expr : ObjectExpr
            The pattern, a constructor of the view's codomain.
        expected : tuple[str, ...]
            The slot's kind, a data type a view reads.
        variables : dict[str, tuple[str, ...] | None]
            The rule's variables' kinds.
        node : _Node
            The rule.
        bound : tuple[tuple[str, tuple[str, ...]], ...]
            The names bound around the pattern.

        Returns
        -------
        tuple[str, ...]
            The slot's kind: the pattern stands for a value of the
            abstract type.

        Raises
        ------
        DataTypeError
            As `arguments`, for the codomain's constructor.
        """
        found = self.through_view(expr, expected, node)
        assert found is not None
        view, codomain = found
        uses = self.view_uses.setdefault(_node_key(node), {})
        written = (view.operation, _emit_object_expr(expr))
        if written not in uses:
            uses[written] = (expr, view, codomain)
            self.changed = True
        if isinstance(expr, TypeName):
            return expected
        symbol = pattern_symbol(expr)
        assert symbol is not None
        constructor = self.constructor(codomain, symbol, node)
        self.arguments(constructor, pattern_arguments(expr), variables, node, bound)
        return expected

    def arguments(
        self,
        constructor: DeductionDataConstructor,
        arguments: tuple[ObjectExpr, ...],
        variables: dict[str, _Kind | None],
        node: _Node,
        bound: tuple[tuple[str, _Kind], ...] = (),
        at: ObjectExpr | None = None,
    ) -> None:
        """Constrain the arguments of a data constructor by its field types.

        An argument that binds variables is written as a scope
        ``x y. body``, one name per variable, and its body is read with the
        names bound at the kinds of the variables.

        Parameters
        ----------
        constructor : DeductionDataConstructor
            The constructor.
        arguments : tuple[ObjectExpr, ...]
            Its arguments as written.
        variables : dict[str, tuple[str, ...] | None]
            The rule's variables' kinds.
        node : _Node
            The rule.
        bound : tuple[tuple[str, tuple[str, ...]], ...]
            The names bound around the application, innermost last.
        at : ObjectExpr or None
            The application, for the location of a wrong arity.

        Raises
        ------
        DataTypeError
            If the constructor is applied at the wrong arity, an argument
            has another kind than its field, an argument that binds is not
            a scope with one name per variable, or a scope fills an
            argument that binds nothing.
        """
        if len(arguments) != len(constructor.fields):
            self.fail(
                f"{constructor.name!r} takes {len(constructor.fields)} arguments "
                f"and is applied to {len(arguments)}",
                node,
                at,
            )
        binds = constructor.binds or ((),) * len(constructor.fields)
        references = constructor.references or ("",) * len(constructor.fields)
        for index, (argument, field, scope, referred) in enumerate(
            zip(arguments, constructor.fields, binds, references, strict=True), 1
        ):
            kind = _field_kind(field)
            named = (
                dict(bound).get(argument.name)
                if isinstance(argument, TypeName)
                else None
            )
            if referred and named is not None:
                self.unify(
                    ("reference", referred),
                    named,
                    f"argument {index} of {constructor.name!r}",
                    node,
                )
                continue
            inner = bound
            if scope:
                if not isinstance(argument, ObjectScope) or len(argument.names) != len(
                    scope
                ):
                    self.fail(
                        f"argument {index} of {constructor.name!r} binds "
                        f"{len(scope)} variable{'s' if len(scope) > 1 else ''}; "
                        f"write it as a scope with {len(scope)} name"
                        f"{'s' if len(scope) > 1 else ''}, as in "
                        f"'{' '.join(f'x{i}' for i in range(len(scope)))}. ...'",
                        node,
                    )
                assert isinstance(argument, ObjectScope)
                for name in argument.names:
                    if name in self.atoms:
                        self.fail(
                            f"the scope of argument {index} of {constructor.name!r} "
                            f"binds {name!r}, which is an atom",
                            node,
                        )
                self.scoped.setdefault(_node_key(node), set()).update(argument.names)
                inner = (
                    *bound,
                    *zip(
                        argument.names,
                        (_variable_kind(sort, self.types) for sort in scope),
                    ),
                )
                argument = argument.body
            elif isinstance(argument, ObjectScope):
                self.fail(
                    f"argument {index} of {constructor.name!r} binds no variable, "
                    "and a scope is written there",
                    node,
                )
            vocabulary = (
                constructor.vocabularies[index - 1] if constructor.vocabularies else ()
            )
            literal = _pattern_literal(argument)
            if (
                vocabulary
                and literal is not None
                and not any(
                    type(value) is type(literal) and value == literal
                    for value in vocabulary
                )
            ):
                self.fail(
                    f"argument {index} of {constructor.name!r} is {literal!r}, "
                    f"outside the vocabulary of its data sort, "
                    f"[{', '.join(repr(value) for value in vocabulary)}]",
                    node,
                )
            self.offset(
                argument, kind, f"argument {index} of {constructor.name!r}", node
            )
            found = self.walk(argument, kind, variables, node, inner)
            if found is not None:
                self.unify(
                    kind,
                    found,
                    f"argument {index} of {constructor.name!r}",
                    node,
                )

    def instantiated(
        self, name: str, count: int, kind: _Kind, node: _Node
    ) -> list[_Kind | None]:
        """Record that a variable is used at a term of a syntax with ``count`` values.

        Parameters
        ----------
        name : str
            The variable.
        count : int
            The number of values it is instantiated at; zero for a bare use.
        kind : tuple[str, ...]
            The kind of the position.
        node : _Node
            The rule.

        Returns
        -------
        list[tuple[str, ...] | None]
            The kinds of its parameters so far, updated in place by the
            caller.

        Raises
        ------
        DataTypeError
            If the variable is used with another number of values elsewhere.
        """
        parameters = self.parameters.setdefault(_node_key(node), {})
        known = parameters.setdefault(name, [None] * count)
        if len(known) != count:
            held, used = len(known), count
            if not used:
                self.fail(
                    f"variable {name!r} holds the body of a scope with {held} "
                    f"variable{'s' if held > 1 else ''}, and is used without "
                    f"values; write {name}[...] with {held}",
                    node,
                )
            self.fail(
                f"variable {name!r} is instantiated at {used} "
                f"value{'s' if used > 1 else ''} here and at {held} elsewhere",
                node,
            )
        return known

    def instantiation(
        self,
        expr: ObjectFeatures,
        expected: _Kind,
        variables: dict[str, _Kind | None],
        node: _Node,
        bound: tuple[tuple[str, _Kind], ...],
    ) -> _Kind:
        """Constrain an instantiation ``A[t, ...]`` at a term of a syntax.

        Parameters
        ----------
        expr : ObjectFeatures
            The instantiation, as parsed.
        expected : tuple[str, ...]
            The kind of the position, a data type of a syntax.
        variables : dict[str, tuple[str, ...] | None]
            The rule's variables' kinds.
        node : _Node
            The rule.
        bound : tuple[tuple[str, tuple[str, ...]], ...]
            The names bound around it.

        Returns
        -------
        tuple[str, ...]
            The position's kind.

        Raises
        ------
        DataTypeError
            If the instantiated name is no pattern variable, a value is not
            a variable's type of the syntax, or the variable has another
            kind or number of values elsewhere.
        """
        name = expr.atom
        head = TypeName(name=name, line=expr.line, col=expr.col)
        if (
            not is_pattern_variable(head, self.atoms)
            or any(name == other for other, _ in bound)
            or self.owners_of(name, node)
        ):
            self.fail(
                f"{name}[...] is written at a term of {expected[1]}, a syntax, where "
                "brackets instantiate the body a pattern variable holds, and "
                f"{name!r} is not a pattern variable",
                node,
            )
        variables[name] = self.unify(
            variables.get(name), expected, f"variable {name!r}", node
        )
        parameters = self.instantiated(name, len(expr.features), expected, node)
        for index, value in enumerate(expr.features):
            found = self.walk(value, parameters[index], variables, node, bound)
            if found is not None:
                parameters[index] = self.unify(
                    parameters[index], found, f"value {index + 1} of {name!r}", node
                )
            kind = parameters[index]
            if kind is not None and (
                kind[0] != "data" or self.types[kind[1]].variable() is None
            ):
                self.fail(
                    f"value {index + 1} of {name}[...] is {_spell(kind)}, and a "
                    "body is instantiated only at terms of a sort whose variables "
                    "a syntax binds",
                    node,
                )
        return expected

    def patterns(self) -> tuple[tuple[_Node, ObjectExpr, bool], ...]:
        """Every item pattern of the deduction, with the node that writes it.

        Returns
        -------
        tuple[tuple[_Node, ObjectExpr, bool], ...]
            Each pattern with whether it is a rule's conclusion: the premises and conclusion of each rule, each fixed lexical
            category, and each structural template and both sides of each
            structural law.
        """
        found: list[tuple[_Node, ObjectExpr, bool]] = []
        for rule in self.deduction.rules:
            found.extend((rule, premise, False) for premise in rule.premises)
            found.append((rule, rule.conclusion, True))
        templates = frozenset(item.name for item in self.deduction.templates)
        for entry in self.deduction.lexicon:
            if isinstance(entry.category, LexiconCategoryFixed) and _writes_category(
                entry.category, templates
            ):
                found.append((self.deduction, entry.category.category, False))
        for structure in self.deduction.structure:
            found.extend(
                (operation, operation.template, False)
                for operation in structure.operations
            )
            for law in structure.laws:
                found.extend(((law, law.lhs, False), (law, law.rhs, False)))
        return tuple(found)

    def solve(self) -> dict[_NodeKey, dict[str, _Kind | None]]:
        """Run the inference to its fixed point.

        Returns
        -------
        dict[tuple[str, str], dict[str, tuple[str, ...] | None]]
            The kinds of each pattern group's variables, keyed by the rule
            or declaration that writes the patterns (`_node_key`).
        """
        scopes: dict[_NodeKey, dict[str, _Kind | None]] = {}
        while self.changed:
            self.changed = False
            for node, pattern, concluded in self.patterns():
                self.conclusion = pattern if concluded else None
                variables = scopes.setdefault(_node_key(node), {})
                self.walk(pattern, _PLAIN, variables, node)
            self.conclusion = None
            if not self.changed and self.deferring:
                self.deferring = False
                self.changed = True
        for node, _, _ in self.patterns():
            both = sorted(
                self.scoped.get(_node_key(node), set()) & set(scopes[_node_key(node)])
            )
            if both:
                self.fail(
                    f"{both[0]!r} is bound by a scope and also used as a pattern "
                    "variable outside it",
                    node,
                )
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
        ``a value of KEY``, ``a variable of SORT``, ``a string``, ``an
        integer``, or ``a position or an item``.
    """
    if kind[0] == "reference":
        return f"a variable of {kind[1]}"
    if kind[0] == "data":
        return f"a value of {kind[1]}"
    if kind == _TEXT:
        return "a string"
    if kind == _INT:
        return "an integer"
    return "a position or an item"


def _is_numeral(expr: ObjectExpr) -> bool:
    """Whether a pattern is an integer literal.

    Parameters
    ----------
    expr : ObjectExpr
        The pattern.

    Returns
    -------
    bool
        ``True`` for a numeral.
    """
    return isinstance(expr, TypeName) and expr.name.isdigit()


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
        The identifier quoted, the applied symbol's application, or the
        pattern as written.
    """
    if isinstance(expr, TypeName):
        return f"{expr.name!r}"
    symbol = None if isinstance(expr, ObjectProduct) else pattern_symbol(expr)
    return f"an application of {symbol!r}" if symbol else f"`{_emit_object_expr(expr)}`"


class _Labeler:
    """Rewrite the data constructors of a deduction's patterns to their labels.

    Parameters
    ----------
    typing : _Typing
        The solved inference.
    scopes : dict[tuple[str, str], dict[str, tuple[str, ...] | None]]
        The kinds of each rule's variables, to which the hidden variables of
        its computed arguments are added.
    """

    def __init__(
        self, typing: _Typing, scopes: dict[_NodeKey, dict[str, _Kind | None]]
    ) -> None:
        self.typing = typing
        self.scopes = scopes
        # Per rule, the hidden variable each pattern it reads through a
        # view stands for, by the view's operation and the written pattern.
        self.hidden: dict[_NodeKey, dict[tuple[str, str], str]] = {}
        # Per rule, the hidden variable each expression of its conclusion
        # stands for, by the expression as written and the slot's kind.
        self.computed: dict[
            _NodeKey, dict[tuple[str, _Kind | None], tuple[str, ObjectExpr]]
        ] = {}

    def resolved(self, expr: ObjectExpr, node: _Node) -> ObjectExpr:
        """An expression with each name it reads resolved where it is written.

        Parameters
        ----------
        expr : ObjectExpr
            The expression, or a part of one.
        node : _Node
            The rule.

        Returns
        -------
        ObjectExpr
            The expression, each computation and each constructor under its
            flat name (`_Typing.read`), and each variable as written.
        """
        typing = self.typing
        if isinstance(expr, ObjectCoproduct):
            return expr.with_(
                components=tuple(self.resolved(item, node) for item in expr.components)
            )
        if isinstance(expr, ObjectNegated):
            return expr.with_(value=self.resolved(expr.value, node))
        if isinstance(expr, TypeName):
            return (
                expr.with_(name=typing.read(expr.name, node, applied=False))
                if typing.constant(expr, node)
                else expr
            )
        if not isinstance(expr, ObjectEffectApply):
            return expr
        return expr.with_(
            effect=typing.read(expr.effect, node, applied=True),
            args=tuple(self.resolved(item, node) for item in expr.args),
        )

    def guarded(self, rule: SequentRule) -> SequentRule:
        """A rule whose condition reads each name as its patterns do.

        Parameters
        ----------
        rule : SequentRule
            The rule.

        Returns
        -------
        SequentRule
            The rule, each constructor and each computation its condition
            names under its flat name (`_Typing.read`). A symbol of the
            deduction and a variable stay as written.
        """
        if rule.guard is None:
            return rule
        typing = self.typing
        values = {
            name: LetExprVar(name=flat)
            for name in free_let_names(rule.guard)
            if typing.constant(TypeName(name=name), rule)
            and (flat := typing.read(name, rule, applied=False)) != name
        }
        callees = {
            name: flat
            for name in free_let_callees(rule.guard)
            if (flat := typing.read(name, rule, applied=True)) != name
        }
        if not values and not callees:
            return rule
        return rule.with_(
            guard=substitute_let_expr(rule.guard, values, callees=callees)
        )

    def result(self, expr: ObjectExpr, expected: _Kind | None, node: _Node) -> TypeName:
        """The hidden variable that holds a computed argument's value.

        Parameters
        ----------
        expr : ObjectExpr
            The expression.
        expected : tuple[str, ...] or None
            The kind of the slot it fills.
        node : _Node
            The rule.

        Returns
        -------
        TypeName
            The variable, one for each distinct expression at each kind.
        """
        key = _node_key(node)
        uses = self.computed.setdefault(key, {})
        written = (_emit_object_expr(expr), expected)
        if written not in uses:
            variables = self.scopes[key]
            index = len(uses)
            while f"__value{index}" in variables:
                index += 1
            uses[written] = (f"__value{index}", self.resolved(expr, node))
            variables[f"__value{index}"] = expected
        at = located(expr)
        return TypeName(name=uses[written][0], line=at.line, col=at.col)

    def rewrite(
        self,
        expr: ObjectExpr,
        expected: _Kind | None,
        node: _Node,
        bound: tuple[str, ...] = (),
    ) -> ObjectExpr:
        """Rewrite one pattern filling a slot of a known kind.

        Parameters
        ----------
        expr : ObjectExpr
            The pattern.
        expected : tuple[str, ...] | None
            The kind of the slot it fills.
        node : _Node
            The rule or declaration that writes it.
        bound : tuple[str, ...]
            The names the scopes around it bind, innermost last.

        Returns
        -------
        ObjectExpr
            The pattern with every data constructor spelled by its label (a
            nullary one stays an identifier, which names a constant), each
            scope recording the labels of its variables' constructors, and
            each term of a syntax that a pattern variable fills written as
            an instantiation: ``A[t]`` at its values, and a bare variable
            under a scope at none.
        """
        typing = self.typing
        if typing.computes(expr, expected, node):
            return self.result(expr, expected, node)
        read = typing.through_view(expr, expected, node)
        if read is not None:
            written = (read[0].operation, _emit_object_expr(expr))
            at = located(expr)
            return TypeName(
                name=self.hidden[_node_key(node)][written],
                line=at.line,
                col=at.col,
            )
        syntax = (
            expected is not None
            and expected[0] == "data"
            and typing.types[expected[1]].syntax
        )
        if isinstance(expr, ObjectFeatures) and syntax:
            assert expected is not None
            parameters = typing.parameters[_node_key(node)][expr.atom]
            labels: list[str] = []
            for kind in parameters:
                assert kind is not None and kind[0] == "data"
                variable = typing.types[kind[1]].variable()
                assert variable is not None
                labels.append(typing.types[kind[1]].label(variable.name))
            return ObjectInstantiation(
                variable=expr.atom,
                values=tuple(
                    self.rewrite(value, kind, node, bound)
                    for value, kind in zip(expr.features, parameters, strict=True)
                ),
                parameters=tuple(labels),
                line=expr.line,
                col=expr.col,
            )
        if (
            isinstance(expr, TypeName)
            and syntax
            and bound
            and expr.name not in bound
            and is_pattern_variable(expr, typing.atoms)
            and expected is not None
            and typing.named(expected[1], expr.name, node) is None
        ):
            return ObjectInstantiation(variable=expr.name, line=expr.line, col=expr.col)
        if isinstance(expr, TypeName):
            named = (
                typing.named(expected[1], expr.name, node)
                if expected is not None
                and expected[0] == "data"
                and expr.name not in typing.atoms
                else None
            )
            if named is not None and not named.fields:
                assert expected is not None
                return expr.with_(name=typing.types[expected[1]].label(named.name))
            if expr.name not in bound and typing.constant(expr, node):
                types = typing.owners_of(expr.name, node)
                typing.fail(
                    f"{expr.name!r} is a constructor of {', '.join(types)}, and the "
                    "slot it fills does not say which",
                    node,
                    expr,
                )
            return expr
        symbol = pattern_symbol(expr)
        if symbol is None:
            return expr
        arguments = pattern_arguments(expr)
        owners = typing.owners_of(symbol, node)
        if isinstance(expr, ObjectEffectApply) and (
            (expected is not None and expected[0] == "data")
            or (symbol not in typing.declared and symbol not in typing.atoms and owners)
        ):
            key = (
                expected[1]
                if expected is not None and expected[0] == "data"
                else owners[0]
            )
            constructor = typing.constructor(key, symbol, node)
            binds = constructor.binds or ((),) * len(constructor.fields)
            return ObjectEffectApply(
                effect=typing.types[key].label(constructor.name),
                args=tuple(
                    self.scope(argument, _field_kind(field), scope, node, bound)
                    for argument, field, scope in zip(
                        arguments, constructor.fields, binds, strict=True
                    )
                ),
                line=expr.line,
                col=expr.col,
            )
        kinds = typing.items.get(symbol, [])
        rewritten = tuple(
            self.rewrite(argument, kinds[index] if index < len(kinds) else None, node)
            for index, argument in enumerate(arguments)
        )
        if isinstance(expr, ObjectEffectApply):
            return expr.with_(args=rewritten)
        if isinstance(expr, ObjectSlash):
            return expr.with_(result=rewritten[0], argument=rewritten[1])
        if isinstance(expr, ObjectProduct):
            return expr.with_(components=rewritten)
        return expr

    def scope(
        self,
        argument: ObjectExpr,
        kind: _Kind,
        binds: tuple[str, ...],
        node: _Node,
        bound: tuple[str, ...],
    ) -> ObjectExpr:
        """Rewrite one argument of a data constructor.

        Parameters
        ----------
        argument : ObjectExpr
            The argument; a scope when the field binds variables.
        kind : tuple[str, ...]
            The field's kind.
        binds : tuple[str, ...]
            The sorts of the variables the field binds.
        node : _Node
            The rule that writes it.
        bound : tuple[str, ...]
            The names bound around the application.

        Returns
        -------
        ObjectExpr
            The argument rewritten; a scope records its variables' sorts.
        """
        if not binds:
            return self.rewrite(argument, kind, node, bound)
        assert isinstance(argument, ObjectScope)
        return argument.with_(
            body=self.rewrite(argument.body, kind, node, (*bound, *argument.names)),
            variables=binds,
        )


def _resolved_slots(typing: _Typing) -> tuple[DeductionDataSlot, ...]:
    """The data slots of every item symbol, declared or implicit.

    Parameters
    ----------
    typing : _Typing
        The solved inference.

    Returns
    -------
    tuple[DeductionDataSlot, ...]
        One entry per slot that holds data, in symbol then slot order; the
        key of an integer slot is ``"Int"`` and of a string slot
        ``"String"``.
    """
    return tuple(
        DeductionDataSlot(symbol=symbol, slot=index, key=kind[1])
        for symbol, kinds in typing.items.items()
        for index, kind in enumerate(kinds)
        if kind is not None and kind != _PLAIN
    )


def type_patterns(
    deduction: DeductionDecl,
    families: DataFamilies,
    inherited: frozenset[str] = frozenset(),
) -> DeductionDecl:
    """Fix which slots hold data and spell data constructors by their labels.

    Parameters
    ----------
    deduction : DeductionDecl
        A deduction whose data types `describe_data` has described.
    families : DataFamilies
        The program's families, whose constructors a pattern may name.
    inherited : frozenset[str]
        The atoms and binders it takes from the deductions it refines,
        which its patterns may write beside its own.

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
    return _typed(deduction, families, inherited)[0]


def _typed(
    deduction: DeductionDecl,
    families: DataFamilies,
    inherited: frozenset[str] = frozenset(),
    computations: Mapping[str, QiecTypeExpr | None] = MappingProxyType({}),
) -> tuple[DeductionDecl, dict[_NodeKey, dict[str, _Kind | None]]]:
    """Fix which slots hold data and spell data constructors by their labels.

    Parameters
    ----------
    deduction : DeductionDecl
        A deduction whose data types `describe_data` has described.
    families : DataFamilies
        The program's families, whose constructors a pattern may name.
    inherited : frozenset[str]
        The atoms and binders it takes from the deductions it refines,
        which its patterns may write beside its own.
    computations : Mapping[str, QiecTypeExpr | None]
        The program's computations by name, each with its result type, or
        ``None`` for a member not yet generated (`called_members`). A
        conclusion may call one; a pattern may not.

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
    typing = _Typing(deduction, families, inherited, computations)
    scopes = typing.solve()
    for structure in deduction.structure:
        for node in (*structure.operations, *structure.laws):
            for name in scopes[_node_key(node)]:
                if name not in _holes(node):
                    typing.fail(
                        f"view {structure.view!r}: {name!r} is neither an atom of "
                        f"{structure.codomain!r}, a constructor of a data type its "
                        "slot holds, nor a variable of the operation",
                        node,
                    )
    for rule in deduction.rules:
        _check_scoped(typing, rule, scopes.get(_node_key(rule), {}))
    labeler = _Labeler(typing, scopes)
    for rule in deduction.rules:
        key = _node_key(rule)
        uses = typing.view_uses.get(key, {})
        variables = scopes.setdefault(key, {})
        names = labeler.hidden.setdefault(key, {})
        for written, (_, view, _) in uses.items():
            index = len(names)
            while f"__view{index}" in variables:
                index += 1
            names[written] = f"__view{index}"
            variables[names[written]] = _field_kind(
                slot_key(view.type, (rule.line, rule.col))
            )
    rules = tuple(
        labeler.guarded(_viewed(typing, labeler, rule)) for rule in deduction.rules
    )
    templates = frozenset(item.name for item in deduction.templates)
    lexicon = tuple(
        entry.with_(
            category=entry.category.with_(
                category=labeler.rewrite(entry.category.category, _PLAIN, deduction)
            )
        )
        if isinstance(entry.category, LexiconCategoryFixed)
        and _writes_category(entry.category, templates)
        else entry
        for entry in deduction.lexicon
    )
    structure = tuple(
        item.with_(
            operations=tuple(
                operation.with_(
                    template=labeler.rewrite(operation.template, _PLAIN, operation)
                )
                for operation in item.operations
            ),
            laws=tuple(
                law.with_(
                    lhs=labeler.rewrite(law.lhs, _PLAIN, law),
                    rhs=labeler.rewrite(law.rhs, _PLAIN, law),
                )
                for law in item.laws
            ),
        )
        for item in deduction.structure
    )
    return (
        deduction.with_(
            rules=rules,
            lexicon=lexicon,
            structure=structure,
            data_slots=_resolved_slots(typing),
        ),
        scopes,
    )


def _viewed(typing: _Typing, labeler: _Labeler, rule: SequentRule) -> SequentRule:
    """Rewrite a rule's patterns, each read through a view as its hidden variable.

    A pattern a rule reads through a view stands for one hidden variable,
    bound where the pattern occurs in a premise; the rule matches the
    value the variable holds when the view's image of it matches the
    pattern. A pattern written several times in a rule is one variable,
    so its occurrences hold one value. The views are ordered so that each
    reads a variable a premise or an earlier view binds. An expression the
    conclusion writes likewise stands for one hidden variable, which holds
    its value; the expressions follow the views, whose patterns may bind
    what they read.

    Parameters
    ----------
    typing : _Typing
        The solved inference.
    labeler : _Labeler
        The labeler, holding each rule's hidden variables.
    rule : SequentRule
        The rule as written.

    Returns
    -------
    SequentRule
        The rule with its patterns labeled and its views recorded.

    Raises
    ------
    DataTypeError
        If a pattern read through a view occurs where no premise, and no
        pattern of another view the rule matches, holds its value, or an
        expression reads a variable none of them binds.
    """
    premises = tuple(
        labeler.rewrite(premise, _PLAIN, rule) for premise in rule.premises
    )
    typing.conclusion = concluded = rule.conclusion
    conclusion = labeler.rewrite(concluded, _PLAIN, rule)
    typing.conclusion = None
    key = _node_key(rule)
    uses = typing.view_uses.get(key, {})
    expressions = labeler.computed.get(key, {})
    if not uses and not expressions:
        return rule.with_(premises=premises, conclusion=conclusion)
    names = labeler.hidden[key]
    pending = [
        RuleView(
            hidden=names[written],
            arguments=(names[written],),
            view=view,
            codomain=codomain,
            pattern=labeler.rewrite(expr, _data_kind(codomain), rule),
        )
        for written, (expr, view, codomain) in uses.items()
    ]
    bound = {name for premise in premises for name in _pattern_names(premise)}
    ordered: list[RuleView] = []
    while pending:
        ready = [view for view in pending if view.hidden in bound]
        if not ready:
            unbound, member = next(
                (expr, view.member)
                for written, (expr, view, _) in uses.items()
                if names[written] == pending[0].hidden
            )
            typing.fail(
                f"rule {rule.name!r} reads {_emit_object_expr(unbound)} through "
                f"view `{member}` where no premise holds the value; "
                "a view is applied to a value a premise matched and is never "
                "inverted, so a premise must hold the value it reads",
                rule,
            )
        for view in ready:
            ordered.append(view)
            bound.update(_pattern_names(view.pattern))
            pending.remove(view)
    for name, expression in expressions.values():
        arguments = tuple(
            item
            for item in dict.fromkeys(_expression_names(expression))
            if typing.free(item, rule)
        )
        unmatched = [item for item in arguments if item not in bound]
        if unmatched:
            typing.fail(
                f"rule {rule.name!r} computes `{_emit_object_expr(expression)}` "
                f"from {unmatched[0]!r}, which no premise binds",
                rule,
            )
        ordered.append(
            RuleView(
                hidden=name,
                arguments=arguments,
                pattern=TypeName(name=name, line=rule.line, col=rule.col),
                expression=expression,
            )
        )
    return rule.with_(premises=premises, conclusion=conclusion, views=tuple(ordered))


def _expression_names(expr: ObjectExpr) -> Iterator[str]:
    """The identifiers an expression reads, in the order it writes them.

    Parameters
    ----------
    expr : ObjectExpr
        The expression.

    Yields
    ------
    str
        Each identifier that is no numeral, as often as it is written.
    """
    if isinstance(expr, TypeName):
        if not expr.name.isdigit():
            yield expr.name
    elif isinstance(expr, ObjectOffset):
        yield expr.variable
    elif isinstance(expr, ObjectNegated):
        yield from _expression_names(expr.value)
    else:
        for part in (
            expr.components
            if isinstance(expr, ObjectCoproduct)
            else pattern_arguments(expr)
        ):
            yield from _expression_names(part)


def _pattern_names(expr: ObjectExpr) -> set[str]:
    """The identifiers a pattern writes, each atom and variable among them.

    Parameters
    ----------
    expr : ObjectExpr
        The pattern.

    Returns
    -------
    set[str]
        The names of its identifiers, the variable of each offset, and the
        variable of each instantiation.
    """
    found: set[str] = set()
    pending = [expr]
    while pending:
        current = pending.pop()
        if isinstance(current, TypeName):
            found.add(current.name)
        elif isinstance(current, ObjectOffset):
            found.add(current.variable)
        elif isinstance(current, ObjectInstantiation):
            found.add(current.variable)
            pending.extend(current.values)
        elif isinstance(current, ObjectScope):
            pending.append(current.body)
        else:
            pending.extend(pattern_arguments(current))
    return found


def variable_sorts(data: Iterable[DeductionDataType]) -> tuple[str, ...]:
    """The variable sorts of a deduction's data, whose order numbers its spaces.

    Parameters
    ----------
    data : Iterable[DeductionDataType]
        The deduction's data types.

    Returns
    -------
    tuple[str, ...]
        Each syntax's variable sorts, in the order the types first list
        them.
    """
    return tuple(dict.fromkeys(sort for item in data for sort in item.variable_sorts))


def occurring_variable_sorts(
    types: Mapping[str, DeductionDataType], key: str
) -> tuple[str, ...]:
    """The sorts whose variables can occur free in a data type's terms.

    A variable of an object sort is a term of that sort, so it can occur
    where such a term can, and a variable of an index sort is named by a
    field of that sort.

    Parameters
    ----------
    types : Mapping[str, DeductionDataType]
        The deduction's data types, by key.
    key : str
        A data type's key.

    Returns
    -------
    tuple[str, ...]
        The sorts, in the order their syntaxes declare them; a syntax
        reached first comes first.
    """
    reached: dict[str, None] = {}
    named: set[str] = set()
    pending = [key]
    while pending:
        current = pending.pop(0)
        if current in reached or current not in types:
            continue
        reached[current] = None
        data = types[current]
        if data.variable() is not None:
            named.add(current)
        for constructor in data.constructors:
            named.update(filter(None, constructor.references))
            pending.extend(constructor.fields)
    return tuple(
        dict.fromkeys(
            sort
            for current in reached
            for sort in types[current].variable_sorts
            if sort in named
        )
    )


def _check_scoped(
    typing: _Typing, rule: SequentRule, kinds: Mapping[str, _Kind | None]
) -> None:
    """Refuse a scoped variable its rule's patterns do not type as declared.

    ``rule r[T : S[N, H]]`` declares ``T`` a term of a sort ``S`` and bounds
    its free variables: one bound for each sort whose variables can occur in
    such a term (`occurring_variable_sorts`), in the order the syntax
    declares those sorts.

    Parameters
    ----------
    typing : _Typing
        The solved typing of the deduction's patterns.
    rule : SequentRule
        A rule.
    kinds : Mapping[str, tuple[str, ...] or None]
        The kinds of its variables.

    Raises
    ------
    DataTypeError
        If a scoped variable or a bound is no variable of the rule, the
        variable's positions hold another kind than the declared sort, a
        bound's hold no number, no variable can occur in the sort's terms,
        or the bounds are not one for each sort whose variables can.
    """
    for binder in scoped_binders(rule):
        sort = binder.sort
        assert isinstance(sort, QiecUserIndexSort)
        declared = f"{binder.name} : {sort.name}[{', '.join(sort.scopes)}]"
        for name in (binder.name, *sort.scopes):
            if name not in kinds:
                typing.fail(
                    f"rule {rule.name!r} declares `{declared}`, and {name!r} is no "
                    "variable of its premises or its conclusion",
                    rule,
                )
        occurring = occurring_variable_sorts(typing.types, sort.name)
        if not occurring:
            typing.fail(
                f"rule {rule.name!r} declares `{declared}`, and {sort.name!r} is "
                "no sort of a syntax whose terms have variables; a scope bounds "
                "the free variables of such a term",
                rule,
            )
        if len(sort.scopes) != len(occurring):
            typing.fail(
                f"rule {rule.name!r} declares `{declared}`, with "
                f"{len(sort.scopes)} bound{'s' if len(sort.scopes) > 1 else ''}, "
                f"and a term of {sort.name!r} can hold variables of "
                f"{len(occurring)} sort{'s' if len(occurring) > 1 else ''}; "
                f"write one bound for each, in this order: {', '.join(occurring)}",
                rule,
            )
        kind = kinds[binder.name]
        if kind != _data_kind(sort.name):
            typing.fail(
                f"rule {rule.name!r} declares `{declared}`, and its patterns "
                f"write {binder.name!r} where "
                f"{'nothing fixes a kind' if kind is None else _spell(kind)} is "
                "expected",
                rule,
            )
        for scope in sort.scopes:
            bound = kinds[scope]
            if bound != _PLAIN:
                typing.fail(
                    f"rule {rule.name!r} declares `{declared}`, and its patterns "
                    f"write {scope!r} where "
                    f"{'nothing fixes a kind' if bound is None else _spell(bound)} "
                    "is expected; the bound is a natural number, which an item "
                    "constructor's slot written `Nat` holds",
                    rule,
                )


def _holes(node: StructuralOperationDecl | StructuralLawDecl) -> tuple[str, ...]:
    """The variables of a structural operation's template or of a law.

    Parameters
    ----------
    node : StructuralOperationDecl or StructuralLawDecl
        The operation or the law.

    Returns
    -------
    tuple[str, ...]
        Its variables, each standing for a structure.
    """
    if isinstance(node, StructuralOperationDecl):
        return node.holes
    return node.variables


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


def _writes_category(category: LexiconCategoryFixed, templates: frozenset[str]) -> bool:
    """Whether an entry's category position holds a category, not a template.

    An entry ``"dog" : noun = dog`` names the template ``noun`` where a
    category is written; lexicon expansion gives it the template's
    category, so the name is no part of a category.

    Parameters
    ----------
    category : LexiconCategoryFixed
        The entry's category position.
    templates : frozenset of str
        The names of the deduction's templates.

    Returns
    -------
    bool
        Whether the position holds a category.
    """
    written = category.category
    return not (isinstance(written, TypeName) and written.name in templates)
