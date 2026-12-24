"""Reflection between checked declarations, quoted syntax, and source syntax.

Three directions meet here:

* a checked family, user-declared or generated, becomes a ``Desc`` value,
  the code of the sum of products the family is (`describe_family`);
* a source type becomes a ``SynType`` value (`syn_type`), so a deriving
  class's static arguments reach its handler as data;
* a ``SynDecl`` value a meta computation returns becomes source declarations
  (`read_declarations`), which are then checked like hand-written ones.

The quoted-syntax families are the single representation of quoted code:
a typed quotation elaborates to their constructor trees, and an
antiquotation is a value of the same families.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeIs, get_args

from quivers.dsl.ast_nodes import Statement
from quivers.dsl.ast_nodes.testing import TestBinder, TestDecl, TestExpect
from quivers.dsl.ast_nodes.let_expressions import (
    LetBinaryOperator,
    LetExprBinOp,
    LetExprBool,
    LetExprCall,
    LetExprIndex,
    LetExprLambda,
    LetExprLiteral,
    LetExprNode,
    LetExprString,
    LetExprTuple,
    LetExprUnaryOp,
    LetExprUnit,
    LetExprVar,
)
from quivers.dsl.ast_nodes.axes import (
    LetAxisBinder,
    LetExprReduction,
    LetExprTabulation,
    QiecFinType,
    QiecTensorType,
)
from quivers.dsl.ast_nodes.rows import (
    LetExprInjection,
    LetExprProjection,
    LetExprRecord,
    LetExprRecordField,
    QiecRecordDecl,
    QiecRecordType,
    QiecRowField,
    QiecVariantType,
)
from quivers.dsl.ast_nodes.qiec import (
    QiecAnnotatedValue,
    QiecBindComputation,
    QiecBinder,
    QiecCallComputation,
    QiecCaseBranch,
    QiecCaseComputation,
    QiecCaseMotive,
    QiecComputation,
    QiecComputationDecl,
    QiecConstructorPattern,
    QiecConstructorValue,
    QiecContextSort,
    QiecEffectBinder,
    QiecEffectRequest,
    QiecEffectRow,
    QiecFamilyConstructor,
    QiecFamilyDecl,
    QiecFunctionType,
    QiecIfComputation,
    QiecIndexApplication,
    QiecIndexBinder,
    QiecIndexConstructor,
    QiecIndexDecl,
    QiecIndexExpr,
    QiecIndexLiteral,
    QiecIndexName,
    QiecIndexSort,
    QiecNamePattern,
    QiecNatSort,
    QiecPattern,
    QiecPatternSynonymDecl,
    QiecPerformComputation,
    QiecProductType,
    QiecSumType,
    QiecPureBinding,
    QiecReturnComputation,
    QiecRowEntry,
    QiecShapeIndex,
    QiecShapeSort,
    QiecStaticArgument,
    QiecTypeApplication,
    QiecTypeBinder,
    QiecTypeExpr,
    QiecTypeKind,
    QiecTypeName,
    QiecUserIndexSort,
    QiecValueParameter,
    QiecWildcardPattern,
    QiecLiteralPattern,
    QiecLocalBinding,
)
from quivers.dsl.meta.universe import (
    MetaUniverse,
    MetaValueError,
    read_bool,
    read_int,
    read_real,
    read_string,
)
from quivers._values import HeldValue
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.kinds import (
    ContextSort,
    EffectBinder,
    IndexBinder,
    IndexSort,
    NatSort,
    ShapeSort,
    TelescopeBinder,
    TypeBinder,
    UserIndexSort,
)
from quivers.qiec.axes import product_components
from quivers.qiec.types import (
    sum_summands,
    EqualityType,
    FunctionType,
    IndexConstructor,
    IndexLiteral,
    IndexProduct,
    IndexSum,
    IndexVariable,
    RecordType,
    ShapeIndex,
    StaticArgument,
    AxisExtent,
    TypeApplication,
    TypeExpr,
    TypeRow,
    TypeVariable,
    VariantType,
)
from quivers.qiec.canonical import TENSOR_CONSTRUCTOR
from quivers.qiec.names import hidden_member, is_hidden_name, split_module


class ReflectionError(ValueError):
    """A declaration or a quoted value has no reflection in the other stratum."""


def _read_name(value: HeldValue, helpers: frozenset[str] = frozenset()) -> str:
    """Read a ``String`` field that names a declaration, a binder or a label.

    A quoted name is read as an identifier written in the module would be,
    so it cannot name what no identifier names: a member a declaration
    generates with a hidden name (`quivers.qiec.names.hidden_member_name`).
    The one exception is a helper the same batch of generated declarations
    declares as a hidden member of another declaration of the batch, as a
    derived fold declares the helpers it acts through containers with; the
    batch's own code may name it, and nothing else can.

    Parameters
    ----------
    value : HeldValue
        The field.
    helpers : frozenset[str]
        The hidden helpers the batch being read declares.

    Returns
    -------
    str
        The name.

    Raises
    ------
    MetaValueError
        If the field is not a string.
    ReflectionError
        If it names a hidden member.
    """
    name = read_string(value)
    if is_hidden_name(name) and name not in helpers:
        raise ReflectionError(
            f"{name!r} is hidden: no source names a helper a declaration "
            "generates, and a program reaches it through the members the "
            "declaration exposes"
        )
    return name


# ----------------------------------------------------------------------
# checked declarations -> quoted values
# ----------------------------------------------------------------------


def describe_family(
    universe: MetaUniverse,
    family: FamilyDecl,
    constructors: Sequence[ConstructorDecl],
    written: Mapping[str, tuple[QiecTypeExpr, ...]],
    records: Mapping[str, QiecRecordDecl],
) -> RuntimeConstructor:
    """The description of a checked family, as a ``Desc`` value.

    A checked row lists its labels in alphabetical order, so a record or
    variant field type is quoted with its entries in the order its source
    writes them: the order of the record type written in the field, or of
    the ``record`` declaration the field names.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe the value is built in.
    family : FamilyDecl
        The family, declared in source or generated by a declaration.
    constructors : Sequence[ConstructorDecl]
        Its constructors, in any order; they are described in the order
        the family lists them.
    written : Mapping[str, tuple[QiecTypeExpr, ...]]
        The field types each constructor's source declaration writes, by
        the constructor's declared name; empty for a family a declaration
        generates, whose checked fields are its declaration.
    records : Mapping[str, QiecRecordDecl]
        The ``record`` declarations of the program, by name.

    Returns
    -------
    RuntimeConstructor
        ``Desc(name, parameters, indices, constructors)``.

    Raises
    ------
    ReflectionError
        If a constructor is missing, or a field type has no quoted form.
    """
    by_id = {constructor.id: constructor for constructor in constructors}
    missing = [identity for identity in family.constructors if identity not in by_id]
    if missing:
        raise ReflectionError(
            f"family {family.name!r} lists constructors that were not given"
        )
    parameters = {
        binder.name for binder in family.parameters if isinstance(binder, TypeBinder)
    }
    binder_type = universe.family_type("SynBinder")
    described = tuple(
        _describe_constructor(
            universe,
            family,
            by_id[identity],
            parameters,
            written.get(split_module(by_id[identity].name)[1], ()),
            records,
        )
        for identity in family.constructors
    )
    return universe.make(
        "Desc",
        (
            family.name,
            universe.seq(_binders(universe, family.parameters), binder_type),
            universe.seq(_binders(universe, family.indices), binder_type),
            universe.seq(described, universe.family_type("CtorDesc")),
        ),
    )


def _describe_constructor(
    universe: MetaUniverse,
    family: FamilyDecl,
    constructor: ConstructorDecl,
    parameters: set[str],
    written: tuple[QiecTypeExpr, ...],
    records: Mapping[str, QiecRecordDecl],
) -> RuntimeConstructor:
    """Describe one constructor of a family.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    family : FamilyDecl
        The owning family.
    constructor : ConstructorDecl
        The constructor.
    parameters : set[str]
        The names of the family's type parameters.
    written : tuple[QiecTypeExpr, ...]
        The field types its source declaration writes, one per field, or
        none for a generated constructor.
    records : Mapping[str, QiecRecordDecl]
        The ``record`` declarations of the program, by name.

    Returns
    -------
    RuntimeConstructor
        ``CtorDesc(name, telescope, fields, result indices, declared name)``:
        the name as the program refers to the constructor, and the name its
        own module declares it under, which renderings print.
    """
    if written and len(written) != len(constructor.fields):
        raise ReflectionError(
            f"constructor {constructor.name!r} writes {len(written)} fields but "
            f"has {len(constructor.fields)}"
        )
    fields = tuple(
        universe.make(
            "FieldDesc",
            (
                field.name,
                _syn_written_type(universe, field.type, written[position], records, {})
                if written
                else syn_type_of_kernel(universe, field.type),
                _field_role(universe, family, field.type, parameters),
            ),
        )
        for position, field in enumerate(constructor.fields)
    )
    return universe.make(
        "CtorDesc",
        (
            constructor.name,
            universe.seq(
                _binders(universe, constructor.telescope),
                universe.family_type("SynBinder"),
            ),
            universe.seq(fields, universe.family_type("FieldDesc")),
            universe.seq(
                tuple(
                    _syn_index_of_kernel(universe, index)
                    for index in constructor.result_indices
                ),
                universe.family_type("SynIndex"),
            ),
            split_module(constructor.name)[1],
        ),
    )


def _syn_written_type(
    universe: MetaUniverse,
    type_: TypeExpr,
    written: QiecTypeExpr,
    records: Mapping[str, QiecRecordDecl],
    bindings: Mapping[str, QiecTypeExpr],
) -> RuntimeConstructor:
    """Quote a checked type with each row in the order its source writes it.

    The checked type and the written one are walked together through
    records, variants, and products: a written record or variant type, or a
    ``record`` declaration's name, gives its row's order, and the type
    parameters of a declaration stand for the static arguments written with
    its name. Any other written form fixes no row order of its own, so the
    checked type is quoted as it is.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    type_ : TypeExpr
        The checked type.
    written : QiecTypeExpr
        The type as the source writes it.
    records : Mapping[str, QiecRecordDecl]
        The ``record`` declarations of the program, by name.
    bindings : Mapping[str, QiecTypeExpr]
        The written static arguments a record declaration's type
        parameters stand for, while walking its row.

    Returns
    -------
    RuntimeConstructor
        The quoted type.

    Raises
    ------
    ReflectionError
        If the written type is a record, variant, or product and the
        checked one is not the same kind of type, or their labels differ.
    """
    if isinstance(written, QiecTypeName) and written.name in bindings:
        return _syn_written_type(universe, type_, bindings[written.name], records, {})
    named = (
        written.name
        if isinstance(written, QiecTypeName)
        else written.constructor
        if isinstance(written, QiecTypeApplication)
        else None
    )
    if named is not None and named in records:
        if not isinstance(type_, RecordType):
            raise ReflectionError(f"the record {named!r} checks as {type_!r}")
        declaration = records[named]
        arguments = (
            written.static_arguments if isinstance(written, QiecTypeApplication) else ()
        )
        parameters = tuple(
            binder.name
            for binder in declaration.binders
            if isinstance(binder, QiecTypeBinder)
        )
        inner = {
            parameter: bindings.get(argument.name, argument)
            if isinstance(argument, QiecTypeName)
            else argument
            for parameter, argument in zip(parameters, arguments, strict=False)
            if not isinstance(argument, QiecIndexLiteral)
        }
        return universe.make(
            "TypeRecord",
            (_syn_written_row(universe, type_.row, declaration.type, records, inner),),
        )
    if isinstance(written, QiecRecordType | QiecVariantType):
        if isinstance(written, QiecRecordType) and isinstance(type_, RecordType):
            row = _syn_written_row(universe, type_.row, written, records, bindings)
            return universe.make("TypeRecord", (row,))
        if isinstance(written, QiecVariantType) and isinstance(type_, VariantType):
            row = _syn_written_row(universe, type_.row, written, records, bindings)
            return universe.make("TypeVariant", (row,))
        raise ReflectionError(f"the written {written.kind} checks as {type_!r}")
    if isinstance(written, QiecProductType | QiecSumType):
        is_sum = isinstance(written, QiecSumType)
        parts = (
            written.summands if isinstance(written, QiecSumType) else written.components
        )
        checked_parts = sum_summands(type_) if is_sum else product_components(type_)
        if checked_parts is None or len(checked_parts) != len(parts):
            raise ReflectionError(f"the written {written.kind} checks as {type_!r}")
        operands: list[RuntimeConstructor] = []
        for checked, part in zip(checked_parts, parts, strict=True):
            if isinstance(part, QiecIndexLiteral) or not _is_type(checked):
                raise ReflectionError(
                    f"the written {written.kind} has a size operand where a type "
                    "is checked"
                )
            operands.append(
                universe.make(
                    "StaticType",
                    (_syn_written_type(universe, checked, part, records, bindings),),
                )
            )
        return universe.make(
            "TypeSum" if is_sum else "TypeProduct",
            (universe.seq(tuple(operands), universe.family_type("SynStatic")),),
        )
    return syn_type_of_kernel(universe, type_)


def _is_type(argument: StaticArgument) -> TypeIs[TypeExpr]:
    """Whether a checked static argument is a type.

    Parameters
    ----------
    argument : StaticArgument
        An operand of a checked product or sum.

    Returns
    -------
    TypeIs[TypeExpr]
        True for a type expression, false for a size or another static.
    """
    return isinstance(
        argument,
        TypeVariable
        | TypeApplication
        | FunctionType
        | EqualityType
        | RecordType
        | VariantType,
    )


def _syn_written_row(
    universe: MetaUniverse,
    row: TypeRow,
    written: QiecRecordType | QiecVariantType,
    records: Mapping[str, QiecRecordDecl],
    bindings: Mapping[str, QiecTypeExpr],
) -> RuntimeConstructor:
    """Quote a checked row with its entries in the order the source writes.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    row : TypeRow
        The checked row.
    written : QiecRecordType | QiecVariantType
        The row as the source writes it; a bare label carries ``Unit``.
    records : Mapping[str, QiecRecordDecl]
        The ``record`` declarations of the program, by name.
    bindings : Mapping[str, QiecTypeExpr]
        The written static arguments of an enclosing record declaration.

    Returns
    -------
    RuntimeConstructor
        ``TypeRowClosed(entries)`` or ``TypeRowOpen(entries, tail)``.

    Raises
    ------
    ReflectionError
        If the written labels are not the checked row's.
    """
    checked = {field.label: field.type for field in row.fields}
    labels = [field.label for field in written.fields]
    if sorted(labels) != sorted(checked):
        raise ReflectionError(
            f"the written row {labels} checks with the labels {sorted(checked)}"
        )
    entries = universe.seq(
        tuple(
            universe.make(
                "LabeledType",
                (
                    field.label,
                    syn_type_of_kernel(universe, checked[field.label])
                    if field.type is None
                    else _syn_written_type(
                        universe, checked[field.label], field.type, records, bindings
                    ),
                ),
            )
            for field in written.fields
        ),
        universe.family_type("SynLabeled"),
    )
    if row.tail is None:
        return universe.make("TypeRowClosed", (entries,))
    return universe.make("TypeRowOpen", (entries, row.tail.name))


def _field_role(
    universe: MetaUniverse,
    family: FamilyDecl,
    type_: TypeExpr,
    parameters: set[str],
) -> RuntimeConstructor:
    """Classify a field type against its family.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    family : FamilyDecl
        The owning family.
    type_ : TypeExpr
        The field's type.
    parameters : set[str]
        The names of the family's type parameters.

    Returns
    -------
    RuntimeConstructor
        ``RoleRecursive`` for an application of the family itself,
        ``RoleParameter(name)`` for one of its type parameters, and
        ``RoleOther`` otherwise.
    """
    if (
        isinstance(type_, TypeApplication)
        and type_.constructor.id == family.type_constructor.id
    ):
        return universe.make("RoleRecursive")
    if isinstance(type_, TypeVariable) and type_.name in parameters:
        return universe.make("RoleParameter", (type_.name,))
    return universe.make("RoleOther")


def _binders(
    universe: MetaUniverse, telescope: Sequence[TelescopeBinder]
) -> tuple[RuntimeConstructor, ...]:
    """Quote the binders of a checked telescope.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    telescope : Sequence[TelescopeBinder]
        The binders.

    Returns
    -------
    tuple[RuntimeConstructor, ...]
        One ``SynBinder`` per binder.

    Raises
    ------
    ReflectionError
        If a binder has a kind with no quoted form.
    """
    quoted: list[RuntimeConstructor] = []
    for binder in telescope:
        if isinstance(binder, TypeBinder):
            quoted.append(universe.make("BindType", (binder.name,)))
        elif isinstance(binder, EffectBinder):
            quoted.append(universe.make("BindEffect", (binder.name,)))
        elif isinstance(binder, IndexBinder):
            quoted.append(
                universe.make(
                    "BindIndex", (binder.name, _syn_sort(universe, binder.sort))
                )
            )
        else:
            raise ReflectionError(f"binder {binder!r} has no quoted form")
    return tuple(quoted)


def _syn_sort(universe: MetaUniverse, sort: IndexSort) -> RuntimeConstructor:
    """Quote an index sort.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    sort : IndexSort
        The sort.

    Returns
    -------
    RuntimeConstructor
        The ``SynSort`` value.
    """
    if isinstance(sort, NatSort):
        return universe.make("SortNat")
    if isinstance(sort, ShapeSort):
        if sort.rank is None:
            return universe.make("SortShape")
        return universe.make("SortShapeOf", (sort.rank,))
    if isinstance(sort, ContextSort):
        return universe.make("SortContext", (sort.signature,))
    assert isinstance(sort, UserIndexSort)
    return universe.make("SortNamed", (sort.name,))


def syn_type_of_kernel(universe: MetaUniverse, type_: TypeExpr) -> RuntimeConstructor:
    """Quote a checked type as a ``SynType`` value.

    An argument whose binder is refinable, or which is a shape, is written
    in parentheses after the bracketed static arguments, as source writes
    ``Vec[A](n)`` and ``Real[Fin 3]``.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    type_ : TypeExpr
        The checked type.

    Returns
    -------
    RuntimeConstructor
        The quoted type.

    Raises
    ------
    ReflectionError
        If the type has no quoted form.
    """
    if isinstance(type_, TypeVariable):
        return universe.make("TypeName", (type_.name,))
    if isinstance(type_, RecordType):
        return universe.make("TypeRecord", (_syn_row_of_kernel(universe, type_.row),))
    if isinstance(type_, VariantType):
        return universe.make("TypeVariant", (_syn_row_of_kernel(universe, type_.row),))
    if isinstance(type_, FunctionType):
        parameter = syn_type_of_kernel(universe, type_.parameter)
        result = syn_type_of_kernel(universe, type_.result)
        row = type_.effects
        if not row.entries and row.tail is None:
            return universe.make("TypeFunction", (parameter, result))
        if row.entries or row.tail is None:
            raise ReflectionError(
                "a field whose type is a function performing named instances has "
                "no quoted form"
            )
        quoted_row = universe.make("RowOpen", (universe.strings(()), row.tail.name))
        return universe.make("TypeEffectful", (parameter, result, quoted_row))
    if (
        isinstance(type_, TypeApplication)
        and type_.constructor.id == TENSOR_CONSTRUCTOR.id
    ):
        return _syn_tensor_of_kernel(universe, type_)
    if isinstance(type_, TypeApplication):
        constructor = type_.constructor
        components = product_components(type_)
        summands = sum_summands(type_)
        if components is not None or summands is not None:
            operands: list[RuntimeConstructor] = []
            for operand in components if components is not None else summands or ():
                if not _is_type(operand):
                    raise ReflectionError(f"a {constructor.name} operand is not a type")
                operands.append(
                    universe.make(
                        "StaticType", (syn_type_of_kernel(universe, operand),)
                    )
                )
            return universe.make(
                "TypeProduct" if components is not None else "TypeSum",
                (universe.seq(tuple(operands), universe.family_type("SynStatic")),),
            )
        statics: list[RuntimeConstructor] = []
        indices: list[RuntimeConstructor] = []
        binders = constructor.telescope
        for position, argument in enumerate(type_.arguments):
            binder = binders[position] if position < len(binders) else None
            parenthesized = isinstance(argument, ShapeIndex) or (
                isinstance(binder, IndexBinder)
                and (binder.refinable or isinstance(binder.sort, ShapeSort))
            )
            if parenthesized:
                indices.append(_syn_index_of_kernel(universe, argument))
            else:
                statics.append(_syn_static_of_kernel(universe, argument))
        if not statics and not indices:
            return universe.make("TypeName", (constructor.name,))
        return universe.make(
            "TypeApply",
            (
                constructor.name,
                universe.seq(tuple(statics), universe.family_type("SynStatic")),
                universe.seq(tuple(indices), universe.family_type("SynIndex")),
            ),
        )
    raise ReflectionError(f"type {type_!r} has no quoted form")


def _syn_row_of_kernel(universe: MetaUniverse, row: TypeRow) -> RuntimeConstructor:
    """Quote a checked row of types as a ``SynTypeRow``.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    row : TypeRow
        The row: its fields in label order, and its row variable if open.

    Returns
    -------
    RuntimeConstructor
        ``TypeRowClosed(entries)`` or ``TypeRowOpen(entries, tail)``.
    """
    entries = universe.seq(
        tuple(
            universe.make(
                "LabeledType", (field.label, syn_type_of_kernel(universe, field.type))
            )
            for field in row.fields
        ),
        universe.family_type("SynLabeled"),
    )
    if row.tail is None:
        return universe.make("TypeRowClosed", (entries,))
    return universe.make("TypeRowOpen", (entries, row.tail.name))


def _syn_tensor_of_kernel(
    universe: MetaUniverse, type_: TypeApplication
) -> RuntimeConstructor:
    """Quote a checked tensor type as ``TypeTensor``.

    Each dimension becomes an axis: a dimension named by a finite type or
    index sort is that type, and a positional one is ``Fin n``.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    type_ : TypeApplication
        ``Tensor[element](shape)``.

    Returns
    -------
    RuntimeConstructor
        ``TypeTensor(element, axes)``.

    Raises
    ------
    ReflectionError
        If the shape is not a list of dimensions.
    """
    element, shape = type_.arguments
    if not isinstance(shape, ShapeIndex):
        raise ReflectionError(f"a tensor of shape {shape!r} has no quoted form")
    axes: list[RuntimeConstructor] = []
    for dimension in shape.dimensions:
        if isinstance(dimension, AxisExtent):
            axes.append(syn_type_of_kernel(universe, dimension.axis))
        else:
            axes.append(
                universe.make("TypeFin", (_syn_index_of_kernel(universe, dimension),))
            )
    return universe.make(
        "TypeTensor",
        (
            syn_type_of_kernel(universe, _as_type(element)),
            universe.seq(tuple(axes), universe.family_type("SynType")),
        ),
    )


def _syn_static_of_kernel(
    universe: MetaUniverse, argument: StaticArgument
) -> RuntimeConstructor:
    """Quote one bracketed static argument.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    argument : StaticArgument
        The argument.

    Returns
    -------
    RuntimeConstructor
        ``StaticType`` for a type, ``StaticIndex`` for an index term.
    """
    if isinstance(
        argument,
        IndexVariable
        | IndexLiteral
        | IndexConstructor
        | IndexSum
        | IndexProduct
        | ShapeIndex,
    ):
        return universe.make("StaticIndex", (_syn_index_of_kernel(universe, argument),))
    return universe.make(
        "StaticType", (syn_type_of_kernel(universe, _as_type(argument)),)
    )


def _as_type(argument: StaticArgument) -> TypeExpr:
    """Narrow a static argument that is not an index term to a type.

    Parameters
    ----------
    argument : StaticArgument
        The argument.

    Returns
    -------
    TypeExpr
        The argument as a type.

    Raises
    ------
    ReflectionError
        If the argument is an effect or a row, which a field type never
        carries.
    """
    if isinstance(argument, TypeVariable | TypeApplication | FunctionType):
        return argument
    raise ReflectionError(f"static argument {argument!r} has no quoted form")


def _syn_index_of_kernel(
    universe: MetaUniverse, index: StaticArgument
) -> RuntimeConstructor:
    """Quote a checked index term.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    index : StaticArgument
        The index term.

    Returns
    -------
    RuntimeConstructor
        The ``SynIndex`` value.

    Raises
    ------
    ReflectionError
        If the term is not an index term.
    """
    index_type = universe.family_type("SynIndex")
    if isinstance(index, IndexVariable):
        return universe.make("IndexName", (index.name,))
    if isinstance(index, IndexLiteral):
        if isinstance(index.value, str):
            return universe.make("IndexName", (index.value,))
        return universe.make("IndexLiteral", (index.value,))
    if isinstance(index, IndexConstructor):
        if not index.arguments:
            return universe.make("IndexName", (index.name,))
        return universe.make(
            "IndexApply",
            (
                index.name,
                universe.seq(
                    tuple(_syn_index_of_kernel(universe, a) for a in index.arguments),
                    index_type,
                ),
            ),
        )
    if isinstance(index, IndexProduct):
        result = _syn_index_of_kernel(universe, index.factors[0])
        for factor in index.factors[1:]:
            result = universe.make(
                "IndexApply",
                (
                    "nat_mul",
                    universe.seq(
                        (result, _syn_index_of_kernel(universe, factor)), index_type
                    ),
                ),
            )
        return result
    if isinstance(index, IndexSum):
        parts = [_syn_index_of_kernel(universe, term) for term in index.terms]
        if index.constant or not parts:
            parts.append(universe.make("IndexLiteral", (index.constant,)))
        result = parts[0]
        for part in parts[1:]:
            result = universe.make(
                "IndexApply", ("nat_add", universe.seq((result, part), index_type))
            )
        return result
    if isinstance(index, ShapeIndex):
        return universe.make(
            "IndexShape",
            (
                universe.seq(
                    tuple(_syn_index_of_kernel(universe, d) for d in index.dimensions),
                    index_type,
                ),
            ),
        )
    raise ReflectionError(f"index term {index!r} has no quoted form")


# ----------------------------------------------------------------------
# source types -> quoted values
# ----------------------------------------------------------------------


def syn_type(universe: MetaUniverse, type_: QiecTypeExpr) -> RuntimeConstructor:
    """Quote a source type as a ``SynType`` value.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    type_ : QiecTypeExpr
        The type as written.

    Returns
    -------
    RuntimeConstructor
        The quoted type.

    Raises
    ------
    ReflectionError
        If the type has no quoted form.
    """
    if isinstance(type_, QiecTypeName):
        return universe.make("TypeName", (type_.name,))
    if isinstance(type_, QiecTypeApplication):
        return universe.make(
            "TypeApply",
            (
                type_.constructor,
                universe.seq(
                    tuple(syn_static(universe, a) for a in type_.static_arguments),
                    universe.family_type("SynStatic"),
                ),
                universe.seq(
                    tuple(_syn_index(universe, i) for i in type_.indices),
                    universe.family_type("SynIndex"),
                ),
            ),
        )
    if isinstance(type_, QiecProductType | QiecSumType):
        operands = (
            type_.summands if isinstance(type_, QiecSumType) else type_.components
        )
        return universe.make(
            "TypeSum" if isinstance(type_, QiecSumType) else "TypeProduct",
            (
                universe.seq(
                    tuple(syn_static(universe, operand) for operand in operands),
                    universe.family_type("SynStatic"),
                ),
            ),
        )
    if isinstance(type_, QiecFunctionType):
        parameter = syn_type(universe, type_.parameter)
        result = syn_type(universe, type_.result)
        if type_.row is None:
            return universe.make("TypeFunction", (parameter, result))
        entries = universe.strings(tuple(entry.instance for entry in type_.row.entries))
        quoted_row = (
            universe.make("RowClosed", (entries,))
            if type_.row.tail is None
            else universe.make("RowOpen", (entries, type_.row.tail))
        )
        return universe.make("TypeEffectful", (parameter, result, quoted_row))
    if isinstance(type_, QiecFinType):
        return universe.make("TypeFin", (_syn_index(universe, type_.extent),))
    if isinstance(type_, QiecTensorType):
        return universe.make(
            "TypeTensor",
            (
                syn_type(universe, type_.element),
                universe.seq(
                    tuple(syn_type(universe, axis) for axis in type_.axes),
                    universe.family_type("SynType"),
                ),
            ),
        )
    if isinstance(type_, QiecRecordType):
        return universe.make("TypeRecord", (_syn_row(universe, type_),))
    if isinstance(type_, QiecVariantType):
        return universe.make("TypeVariant", (_syn_row(universe, type_),))
    raise ReflectionError(f"type {type_!r} has no quoted form")


def _syn_row(
    universe: MetaUniverse, type_: QiecRecordType | QiecVariantType
) -> RuntimeConstructor:
    """Quote the row of a written record or variant type as a ``SynTypeRow``.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    type_ : QiecRecordType | QiecVariantType
        The type; a bare label carries ``Unit``.

    Returns
    -------
    RuntimeConstructor
        ``TypeRowClosed(entries)`` or ``TypeRowOpen(entries, tail)``.
    """
    entries = universe.seq(
        tuple(
            universe.make(
                "LabeledType",
                (
                    field.label,
                    syn_type(universe, field.type)
                    if field.type is not None
                    else universe.make("TypeName", ("Unit",)),
                ),
            )
            for field in type_.fields
        ),
        universe.family_type("SynLabeled"),
    )
    if type_.tail is None:
        return universe.make("TypeRowClosed", (entries,))
    return universe.make("TypeRowOpen", (entries, type_.tail))


def syn_static(
    universe: MetaUniverse, argument: QiecStaticArgument
) -> RuntimeConstructor:
    """Quote a source static argument.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    argument : QiecStaticArgument
        The argument as written.

    Returns
    -------
    RuntimeConstructor
        The ``SynStatic`` value.
    """
    if isinstance(argument, QiecIndexLiteral):
        return universe.make(
            "StaticIndex", (universe.make("IndexLiteral", (argument.value,)),)
        )
    return universe.make("StaticType", (syn_type(universe, argument),))


def _syn_index(universe: MetaUniverse, index: QiecIndexExpr) -> RuntimeConstructor:
    """Quote a source index term.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    index : QiecIndexExpr
        The term as written.

    Returns
    -------
    RuntimeConstructor
        The ``SynIndex`` value.

    Raises
    ------
    ReflectionError
        If the term has no quoted form.
    """
    index_type = universe.family_type("SynIndex")
    if isinstance(index, QiecIndexName):
        return universe.make("IndexName", (index.name,))
    if isinstance(index, QiecIndexLiteral):
        return universe.make("IndexLiteral", (index.value,))
    if isinstance(index, QiecIndexApplication):
        return universe.make(
            "IndexApply",
            (
                index.constructor,
                universe.seq(
                    tuple(_syn_index(universe, a) for a in index.arguments), index_type
                ),
            ),
        )
    if isinstance(index, QiecShapeIndex):
        return universe.make(
            "IndexShape",
            (
                universe.seq(
                    tuple(_syn_index(universe, d) for d in index.dimensions),
                    index_type,
                ),
            ),
        )
    raise ReflectionError(f"index term {index!r} has no quoted form")


# ----------------------------------------------------------------------
# quoted values -> source declarations
# ----------------------------------------------------------------------


class _Reader:
    """Read quoted-syntax values into source syntax at one location.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe the values were built in.
    line : int
        The source line every read node carries: the splice or deriving
        site the declarations are checked at.
    col : int
        The source column every read node carries.
    """

    def __init__(
        self,
        universe: MetaUniverse,
        line: int,
        col: int,
        helpers: frozenset[str] = frozenset(),
    ) -> None:
        self.universe = universe
        self.line = line
        self.col = col
        self.helpers = helpers

    def _name(self, value: HeldValue) -> str:
        """Read a name, admitting the batch's own hidden helpers.

        Parameters
        ----------
        value : HeldValue
            The ``String`` field.

        Returns
        -------
        str
            The name.
        """
        return _read_name(value, self.helpers)

    def _case(self, value: object) -> tuple[str, tuple[object, ...]]:
        """Split a constructor value into its constructor's name and fields.

        Parameters
        ----------
        value : object
            The value.

        Returns
        -------
        tuple[str, tuple[object, ...]]
            The constructor's name and the fields.
        """
        name = self.universe.name_of(value)
        assert isinstance(value, RuntimeConstructor)
        return name, value.fields

    def seq(self, value: object) -> tuple[object, ...]:
        """Read a sequence.

        Parameters
        ----------
        value : object
            The ``Seq`` value.

        Returns
        -------
        tuple[object, ...]
            Its elements.
        """
        return self.universe.read_seq(value)

    def strings(self, value: object) -> tuple[str, ...]:
        """Read a sequence of strings.

        Parameters
        ----------
        value : object
            The ``Seq[String]`` value.

        Returns
        -------
        tuple[str, ...]
            The strings.
        """
        return tuple(self._name(item) for item in self.seq(value))

    def declaration(self, value: object) -> Statement | TestDecl:
        """Read one ``SynDecl``.

        Parameters
        ----------
        value : object
            The declaration value.

        Returns
        -------
        Statement | TestDecl
            A source declaration or a property, which a module keeps beside
            its declarations.

        Raises
        ------
        ReflectionError
            If the value is not a declaration.
        """
        name, fields = self._case(value)
        if name == "DeclComputation":
            (
                decl_name,
                binders,
                parameters,
                result,
                row,
                body,
            ) = fields
            return QiecComputationDecl(
                name=self._name(decl_name),
                binders=tuple(self.binder(b) for b in self.seq(binders)),
                parameters=tuple(self.parameter(p) for p in self.seq(parameters)),
                result_type=self.type_(result),
                effects=self.row(row),
                body=self.computation(body),
                line=self.line,
                col=self.col,
            )
        if name == "DeclFamily":
            decl_name, parameters, indices, constructors = fields
            index_binders: list[QiecIndexBinder] = []
            for binder in self.seq(indices):
                read = self.binder(binder)
                if not isinstance(read, QiecIndexBinder):
                    raise ReflectionError("a family index must be an index binder")
                index_binders.append(read)
            return QiecFamilyDecl(
                name=self._name(decl_name),
                parameters=tuple(self.binder(b) for b in self.seq(parameters)),
                indices=tuple(index_binders),
                result_kind=QiecTypeKind(line=self.line, col=self.col),
                constructors=tuple(self.constructor(c) for c in self.seq(constructors)),
                line=self.line,
                col=self.col,
            )
        if name == "DeclIndex":
            decl_name, constructors = fields
            return QiecIndexDecl(
                name=self._name(decl_name),
                constructors=tuple(
                    self.index_constructor(c) for c in self.seq(constructors)
                ),
                line=self.line,
                col=self.col,
            )
        if name == "DeclPattern":
            decl_name, binders, parameters, pattern = fields
            return QiecPatternSynonymDecl(
                name=self._name(decl_name),
                static_binders=tuple(
                    QiecTypeName(name=binder, line=self.line, col=self.col)
                    for binder in self.strings(binders)
                ),
                parameters=self.strings(parameters),
                pattern=self.pattern(pattern),
                line=self.line,
                col=self.col,
            )
        if name == "DeclProperty":
            title, variables, condition = fields
            return TestDecl(
                kind="property",
                name=read_string(title),
                steps=(
                    TestExpect(
                        subject=self.value(condition), line=self.line, col=self.col
                    ),
                ),
                binders=tuple(
                    TestBinder(
                        name=parameter.name,
                        type=parameter.type_expr,
                        line=self.line,
                        col=self.col,
                    )
                    for parameter in (
                        self.parameter(item) for item in self.seq(variables)
                    )
                ),
                line=self.line,
                col=self.col,
            )
        raise ReflectionError(f"{name} is not a declaration")

    def index_constructor(self, value: object) -> QiecIndexConstructor:
        """Read one ``SynIndexConstructor``.

        Parameters
        ----------
        value : object
            The constructor value.

        Returns
        -------
        QiecIndexConstructor
            The constructor signature, including its argument sorts.

        Raises
        ------
        ReflectionError
            If the value is not an index constructor signature.
        """
        name, fields = self._case(value)
        if name != "IndexConstructorSig":
            raise ReflectionError(f"{name} is not an index constructor signature")
        constructor, arguments = fields
        return QiecIndexConstructor(
            name=self._name(constructor),
            arguments=tuple(self.sort(a) for a in self.seq(arguments)),
            line=self.line,
            col=self.col,
        )

    def row(self, value: object) -> QiecEffectRow:
        """Read one ``SynRow``.

        Parameters
        ----------
        value : object
            The row value.

        Returns
        -------
        QiecEffectRow
            The effect row, closed or with its row variable.

        Raises
        ------
        ReflectionError
            If the value is not a row.
        """
        name, fields = self._case(value)
        entries = tuple(
            QiecRowEntry(instance=entry, line=self.line, col=self.col)
            for entry in self.strings(fields[0])
        )
        if name == "RowClosed":
            return QiecEffectRow(entries=entries, line=self.line, col=self.col)
        if name == "RowOpen":
            return QiecEffectRow(
                entries=entries,
                tail=self._name(fields[1]),
                line=self.line,
                col=self.col,
            )
        raise ReflectionError(f"{name} is not an effect row")

    def constructor(self, value: object) -> QiecFamilyConstructor:
        """Read one ``SynConstructor``.

        Parameters
        ----------
        value : object
            The constructor signature value.

        Returns
        -------
        QiecFamilyConstructor
            The constructor declaration.
        """
        name, binders, arguments, result = self.universe.fields_of(
            value, "ConstructorSig", 4
        )
        return QiecFamilyConstructor(
            name=self._name(name),
            binders=tuple(self.binder(b) for b in self.seq(binders)),
            arguments=tuple(self.type_(a) for a in self.seq(arguments)),
            result=self.type_(result),
            line=self.line,
            col=self.col,
        )

    def parameter(self, value: object) -> QiecValueParameter:
        """Read one ``SynParam``.

        Parameters
        ----------
        value : object
            The parameter value.

        Returns
        -------
        QiecValueParameter
            The value parameter.
        """
        name, type_ = self.universe.fields_of(value, "Param", 2)
        return QiecValueParameter(
            name=self._name(name),
            type_expr=self.type_(type_),
            line=self.line,
            col=self.col,
        )

    def binder(self, value: object) -> QiecBinder:
        """Read one ``SynBinder``.

        Parameters
        ----------
        value : object
            The binder value.

        Returns
        -------
        QiecBinder
            The telescope binder.

        Raises
        ------
        ReflectionError
            If the value is not a binder.
        """
        name, fields = self._case(value)
        if name == "BindType":
            return QiecTypeBinder(
                name=self._name(fields[0]),
                binder_kind=QiecTypeKind(line=self.line, col=self.col),
                line=self.line,
                col=self.col,
            )
        if name == "BindEffect":
            return QiecEffectBinder(
                name=self._name(fields[0]), line=self.line, col=self.col
            )
        if name == "BindIndex":
            return QiecIndexBinder(
                name=self._name(fields[0]),
                sort=self.sort(fields[1]),
                line=self.line,
                col=self.col,
            )
        raise ReflectionError(f"{name} is not a binder")

    def sort(self, value: object) -> QiecIndexSort:
        """Read one ``SynSort``.

        Parameters
        ----------
        value : object
            The sort value.

        Returns
        -------
        QiecIndexSort
            The index sort.

        Raises
        ------
        ReflectionError
            If the value is not a sort.
        """
        name, fields = self._case(value)
        if name == "SortNat":
            return QiecNatSort(line=self.line, col=self.col)
        if name == "SortShape":
            return QiecShapeSort(line=self.line, col=self.col)
        if name == "SortShapeOf":
            return QiecShapeSort(rank=read_int(fields[0]), line=self.line, col=self.col)
        if name == "SortContext":
            return QiecContextSort(
                signature=self._name(fields[0]), line=self.line, col=self.col
            )
        if name == "SortNamed":
            return QiecUserIndexSort(
                name=self._name(fields[0]), line=self.line, col=self.col
            )
        raise ReflectionError(f"{name} is not an index sort")

    def index(self, value: object) -> QiecIndexExpr:
        """Read one ``SynIndex``.

        Parameters
        ----------
        value : object
            The index value.

        Returns
        -------
        QiecIndexExpr
            The index term.

        Raises
        ------
        ReflectionError
            If the value is not an index term.
        """
        name, fields = self._case(value)
        if name == "IndexName":
            return QiecIndexName(
                name=self._name(fields[0]), line=self.line, col=self.col
            )
        if name == "IndexLiteral":
            return QiecIndexLiteral(
                value=read_int(fields[0]), line=self.line, col=self.col
            )
        if name == "IndexApply":
            return QiecIndexApplication(
                constructor=self._name(fields[0]),
                arguments=tuple(self.index(a) for a in self.seq(fields[1])),
                line=self.line,
                col=self.col,
            )
        if name == "IndexShape":
            return QiecShapeIndex(
                dimensions=tuple(self.index(d) for d in self.seq(fields[0])),
                line=self.line,
                col=self.col,
            )
        raise ReflectionError(f"{name} is not an index term")

    def type_(self, value: object) -> QiecTypeExpr:
        """Read one ``SynType``.

        Parameters
        ----------
        value : object
            The type value.

        Returns
        -------
        QiecTypeExpr
            The type.

        Raises
        ------
        ReflectionError
            If the value is not a type.
        """
        name, fields = self._case(value)
        if name == "TypeName":
            return QiecTypeName(
                name=self._name(fields[0]), line=self.line, col=self.col
            )
        if name == "TypeApply":
            return QiecTypeApplication(
                constructor=self._name(fields[0]),
                static_arguments=tuple(self.static(s) for s in self.seq(fields[1])),
                indices=tuple(self.index(i) for i in self.seq(fields[2])),
                line=self.line,
                col=self.col,
            )
        if name == "TypeProduct":
            return QiecProductType(
                components=tuple(self.static(c) for c in self.seq(fields[0])),
                line=self.line,
                col=self.col,
            )
        if name == "TypeSum":
            return QiecSumType(
                summands=tuple(self.static(c) for c in self.seq(fields[0])),
                line=self.line,
                col=self.col,
            )
        if name == "TypeFunction":
            return QiecFunctionType(
                parameter=self.type_(fields[0]),
                result=self.type_(fields[1]),
                line=self.line,
                col=self.col,
            )
        if name == "TypeEffectful":
            return QiecFunctionType(
                parameter=self.type_(fields[0]),
                result=self.type_(fields[1]),
                row=self.row(fields[2]),
                line=self.line,
                col=self.col,
            )
        if name == "TypeFin":
            return QiecFinType(
                extent=self.index(fields[0]), line=self.line, col=self.col
            )
        if name == "TypeTensor":
            element = self.type_(fields[0])
            axes = tuple(self.type_(axis) for axis in self.seq(fields[1]))
            if isinstance(element, QiecTypeName):
                return QiecTypeApplication(
                    constructor=element.name,
                    static_arguments=axes,
                    line=self.line,
                    col=self.col,
                )
            return QiecTensorType(
                element=element, axes=axes, line=self.line, col=self.col
            )
        if name == "TypeRecord":
            fields, tail = self.type_row(fields[0])
            return QiecRecordType(
                fields=fields, tail=tail, line=self.line, col=self.col
            )
        if name == "TypeVariant":
            fields, tail = self.type_row(fields[0])
            return QiecVariantType(
                fields=fields, tail=tail, line=self.line, col=self.col
            )
        raise ReflectionError(f"{name} is not a type")

    def type_row(self, value: object) -> tuple[tuple[QiecRowField, ...], str | None]:
        """Read one ``SynTypeRow``.

        Parameters
        ----------
        value : object
            The row.

        Returns
        -------
        tuple[tuple[QiecRowField, ...], str | None]
            Its labelled entries, and its row variable if it is open.

        Raises
        ------
        ReflectionError
            If the value is not a row of types.
        """
        name, fields = self._case(value)
        if name == "TypeRowClosed":
            return self.labeled(fields[0]), None
        if name == "TypeRowOpen":
            return self.labeled(fields[0]), self._name(fields[1])
        raise ReflectionError(f"{name} is not a row of types")

    def labeled(self, value: object) -> tuple[QiecRowField, ...]:
        """Read a sequence of ``SynLabeled`` entries.

        Parameters
        ----------
        value : object
            The sequence.

        Returns
        -------
        tuple[QiecRowField, ...]
            The entries, each with its label and type.

        Raises
        ------
        ReflectionError
            If an entry is not a labelled type.
        """
        entries: list[QiecRowField] = []
        for entry in self.seq(value):
            name, fields = self._case(entry)
            if name != "LabeledType":
                raise ReflectionError(f"{name} is not a labelled type")
            entries.append(
                QiecRowField(
                    label=self._name(fields[0]),
                    type=self.type_(fields[1]),
                    line=self.line,
                    col=self.col,
                )
            )
        return tuple(entries)

    def static(self, value: object) -> QiecStaticArgument:
        """Read one ``SynStatic``.

        Parameters
        ----------
        value : object
            The static argument value.

        Returns
        -------
        QiecStaticArgument
            A type, or an index term written in type position.

        Raises
        ------
        ReflectionError
            If the value is not a static argument.
        """
        name, fields = self._case(value)
        if name == "StaticType":
            return self.type_(fields[0])
        if name == "StaticIndex":
            index = self.index(fields[0])
            if isinstance(index, QiecIndexLiteral):
                return index
            if isinstance(index, QiecIndexName):
                return QiecTypeName(name=index.name, line=self.line, col=self.col)
            if isinstance(index, QiecIndexApplication):
                return QiecTypeApplication(
                    constructor=index.constructor,
                    indices=index.arguments,
                    line=self.line,
                    col=self.col,
                )
            raise ReflectionError("a shape cannot stand as a bracketed static argument")
        raise ReflectionError(f"{name} is not a static argument")

    def value(self, value: object) -> LetExprNode:
        """Read one ``SynValue``.

        Parameters
        ----------
        value : object
            The value.

        Returns
        -------
        LetExprNode
            The pure expression.

        Raises
        ------
        ReflectionError
            If the value is not a quoted value.
        """
        name, fields = self._case(value)
        if name == "ValueVar":
            return LetExprVar(name=self._name(fields[0]), line=self.line, col=self.col)
        if name == "ValueInt":
            return LetExprLiteral(
                value=read_int(fields[0]), integral=True, line=self.line, col=self.col
            )
        if name == "ValueReal":
            return LetExprLiteral(
                value=read_real(fields[0]), line=self.line, col=self.col
            )
        if name == "ValueBool":
            return LetExprBool(value=read_bool(fields[0]), line=self.line, col=self.col)
        if name == "ValueString":
            return LetExprString(
                value=read_string(fields[0]), line=self.line, col=self.col
            )
        if name == "ValueUnit":
            return LetExprUnit(line=self.line, col=self.col)
        if name == "ValueBinary":
            return LetExprBinOp(
                op=_binary_operator(read_string(fields[0])),
                left=self.value(fields[1]),
                right=self.value(fields[2]),
                line=self.line,
                col=self.col,
            )
        if name == "ValueUnary":
            operator = read_string(fields[0])
            if operator not in ("-", "not"):
                raise ReflectionError(f"{operator!r} is not a unary operator")
            return LetExprUnaryOp(
                op="-" if operator == "-" else "not",
                operand=self.value(fields[1]),
                line=self.line,
                col=self.col,
            )
        if name == "ValueCall":
            return LetExprCall(
                func=self._name(fields[0]),
                args=tuple(self.value(a) for a in self.seq(fields[1])),
                line=self.line,
                col=self.col,
            )
        if name == "ValueTuple":
            return LetExprTuple(
                items=tuple(self.value(item) for item in self.seq(fields[0])),
                line=self.line,
                col=self.col,
            )
        if name == "ValueField":
            return LetExprProjection(
                record=self.value(fields[0]),
                label=self._name(fields[1]),
                line=self.line,
                col=self.col,
            )
        if name == "ValueProject":
            return LetExprIndex(
                array=self.value(fields[0]),
                indices=(
                    LetExprLiteral(
                        value=read_int(fields[1]),
                        integral=True,
                        line=self.line,
                        col=self.col,
                    ),
                ),
                line=self.line,
                col=self.col,
            )
        if name == "ValueConstruct":
            constructor, statics, arguments, result = fields
            return QiecAnnotatedValue(
                value=QiecConstructorValue(
                    constructor=self._name(constructor),
                    static_arguments=tuple(self.static(s) for s in self.seq(statics)),
                    fields=tuple(self.value(a) for a in self.seq(arguments)),
                    line=self.line,
                    col=self.col,
                ),
                type_expr=self.type_(result),
                line=self.line,
                col=self.col,
            )
        if name == "ValueLambda":
            return LetExprLambda(
                param=self._name(fields[0]),
                body=self.value(fields[1]),
                line=self.line,
                col=self.col,
            )
        if name == "ValueIndex":
            return LetExprIndex(
                array=self.value(fields[0]),
                indices=tuple(self.value(item) for item in self.seq(fields[1])),
                line=self.line,
                col=self.col,
            )
        if name == "ValueReduce":
            return LetExprReduction(
                operator=read_string(fields[0]),
                binders=self.axis_binders(fields[1]),
                body=self.value(fields[2]),
                line=self.line,
                col=self.col,
            )
        if name == "ValueTabulate":
            return LetExprTabulation(
                binders=self.axis_binders(fields[0]),
                body=self.value(fields[1]),
                line=self.line,
                col=self.col,
            )
        if name == "ValueRecord":
            return LetExprRecord(
                fields=self.record_fields(fields[0]), line=self.line, col=self.col
            )
        if name == "ValueExtend":
            return LetExprRecord(
                fields=self.record_fields(fields[1]),
                base=self.value(fields[0]),
                line=self.line,
                col=self.col,
            )
        if name == "ValueInject":
            return LetExprInjection(
                label=self._name(fields[0]),
                payload=self.value(fields[1]),
                line=self.line,
                col=self.col,
            )
        if name == "ValueAscribe":
            return QiecAnnotatedValue(
                value=self.value(fields[0]),
                type_expr=self.type_(fields[1]),
                line=self.line,
                col=self.col,
            )
        raise ReflectionError(f"{name} is not a value")

    def record_fields(self, value: object) -> tuple[LetExprRecordField, ...]:
        """Read the fields of a record value.

        Parameters
        ----------
        value : object
            A ``Seq[SynLabeledValue]``.

        Returns
        -------
        tuple[LetExprRecordField, ...]
            The fields, in order.

        Raises
        ------
        ReflectionError
            If an element is not a labeled value.
        """
        read: list[LetExprRecordField] = []
        for item in self.seq(value):
            name, fields = self._case(item)
            if name != "LabeledValue":
                raise ReflectionError(f"{name} is not a field of a record value")
            read.append(
                LetExprRecordField(
                    label=self._name(fields[0]),
                    value=self.value(fields[1]),
                    line=self.line,
                    col=self.col,
                )
            )
        return tuple(read)

    def axis_binders(self, value: object) -> tuple[LetAxisBinder, ...]:
        """Read the binders of a tabulation or a reduction.

        Parameters
        ----------
        value : object
            A ``Seq[SynParam]``, each binder named and typed by its axis.

        Returns
        -------
        tuple[LetAxisBinder, ...]
            The binders.
        """
        return tuple(
            LetAxisBinder(
                name=parameter.name,
                axis=parameter.type_expr,
                line=self.line,
                col=self.col,
            )
            for parameter in (self.parameter(item) for item in self.seq(value))
        )

    def pattern(self, value: object) -> QiecPattern:
        """Read one ``SynPattern``.

        Parameters
        ----------
        value : object
            The pattern value.

        Returns
        -------
        QiecPattern
            The pattern.

        Raises
        ------
        ReflectionError
            If the value is not a pattern.
        """
        name, fields = self._case(value)
        if name == "PatternConstructor":
            return QiecConstructorPattern(
                constructor=self._name(fields[0]),
                static_binders=tuple(
                    QiecTypeName(name=binder, line=self.line, col=self.col)
                    for binder in self.strings(fields[1])
                ),
                arguments=tuple(self.pattern(p) for p in self.seq(fields[2])),
                line=self.line,
                col=self.col,
            )
        if name == "PatternName":
            return QiecNamePattern(
                name=self._name(fields[0]), line=self.line, col=self.col
            )
        if name == "PatternWildcard":
            return QiecWildcardPattern(line=self.line, col=self.col)
        if name == "PatternLiteral":
            return QiecLiteralPattern(
                value=self.value(fields[0]), line=self.line, col=self.col
            )
        if name == "PatternInjection":
            return QiecConstructorPattern(
                constructor="inj",
                positions=(read_int(fields[0]),),
                arguments=(self.pattern(fields[1]),),
                line=self.line,
                col=self.col,
            )
        raise ReflectionError(f"{name} is not a pattern")

    def computation(self, value: object) -> QiecComputation:
        """Read one ``SynComp``.

        Parameters
        ----------
        value : object
            The computation value.

        Returns
        -------
        QiecComputation
            The computation.

        Raises
        ------
        ReflectionError
            If the value is not a computation, or a bind's first step is
            not a call or a request.
        """
        name, fields = self._case(value)
        if name == "CompReturn":
            return QiecReturnComputation(
                value=self.value(fields[0]), line=self.line, col=self.col
            )
        if name == "CompLet":
            return QiecPureBinding(
                binder=QiecLocalBinding(
                    name=self._name(fields[0]), line=self.line, col=self.col
                ),
                value=self.value(fields[1]),
                then=self.computation(fields[2]),
                line=self.line,
                col=self.col,
            )
        if name == "CompBind":
            first = self.computation(fields[1])
            if not isinstance(first, QiecCallComputation | QiecPerformComputation):
                raise ReflectionError(
                    "the first step of a quoted bind must be a call or a request"
                )
            return QiecBindComputation(
                binder=QiecLocalBinding(
                    name=self._name(fields[0]), line=self.line, col=self.col
                ),
                first=first,
                then=self.computation(fields[2]),
                line=self.line,
                col=self.col,
            )
        if name == "CompCall":
            return QiecCallComputation(
                callee=self._name(fields[0]),
                static_arguments=tuple(self.static(s) for s in self.seq(fields[1])),
                arguments=tuple(self.value(a) for a in self.seq(fields[2])),
                line=self.line,
                col=self.col,
            )
        if name == "CompPerform":
            return QiecPerformComputation(
                request=QiecEffectRequest(
                    instance=self._name(fields[0]),
                    operation=self._name(fields[1]),
                    static_arguments=tuple(self.static(s) for s in self.seq(fields[2])),
                    arguments=tuple(self.value(a) for a in self.seq(fields[3])),
                    line=self.line,
                    col=self.col,
                ),
                line=self.line,
                col=self.col,
            )
        if name == "CompIf":
            return QiecIfComputation(
                condition=self.value(fields[0]),
                then=self.computation(fields[1]),
                otherwise=self.computation(fields[2]),
                line=self.line,
                col=self.col,
            )
        if name == "CompCase":
            scrutinee, motive, branches = fields
            return QiecCaseComputation(
                scrutinee=self.value(scrutinee),
                motive=self.motive(motive),
                branches=tuple(self.branch(b) for b in self.seq(branches)),
                line=self.line,
                col=self.col,
            )
        if name == "CompMatch":
            scrutinee, branches = fields
            return QiecCaseComputation(
                scrutinee=self.value(scrutinee),
                branches=tuple(self.branch(b) for b in self.seq(branches)),
                line=self.line,
                col=self.col,
            )
        raise ReflectionError(f"{name} is not a computation")

    def motive(self, value: object) -> QiecCaseMotive:
        """Read one ``SynMotive``.

        Parameters
        ----------
        value : object
            The motive value.

        Returns
        -------
        QiecCaseMotive
            The case motive.

        Raises
        ------
        ReflectionError
            If a motive binder is not an index binder.
        """
        binders, result = self.universe.fields_of(value, "Motive", 2)
        indices: list[QiecIndexBinder] = []
        for binder in self.seq(binders):
            read = self.binder(binder)
            if not isinstance(read, QiecIndexBinder):
                raise ReflectionError("a motive binds index variables only")
            indices.append(read)
        return QiecCaseMotive(
            indices=tuple(indices),
            result_type=self.type_(result),
            line=self.line,
            col=self.col,
        )

    def branch(self, value: object) -> QiecCaseBranch:
        """Read one ``SynBranch``.

        Parameters
        ----------
        value : object
            The branch value.

        Returns
        -------
        QiecCaseBranch
            The case branch.
        """
        pattern, body = self.universe.fields_of(value, "Branch", 2)
        return QiecCaseBranch(
            pattern=self.pattern(pattern),
            body=self.computation(body),
            line=self.line,
            col=self.col,
        )


_BINARY_OPERATORS: dict[str, LetBinaryOperator] = {
    operator: operator for operator in get_args(LetBinaryOperator.__value__)
}
"""Each binary operator's spelling, as the operator it names."""


def _binary_operator(operator: str) -> LetBinaryOperator:
    """Check a quoted binary operator.

    Parameters
    ----------
    operator : str
        The operator's spelling.

    Returns
    -------
    str
        The operator.

    Raises
    ------
    ReflectionError
        If the language has no binary operator of that spelling.
    """
    named = _BINARY_OPERATORS.get(operator)
    if named is None:
        raise ReflectionError(f"{operator!r} is not a binary operator")
    return named


def read_declarations(
    universe: MetaUniverse, value: object, *, line: int, col: int
) -> tuple[Statement | TestDecl, ...]:
    """Read the declarations a meta computation returned.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe the value was built in.
    value : object
        A ``SynDecl`` value or a ``Seq[SynDecl]`` value.
    line : int
        The source line the declarations are checked at.
    col : int
        The source column the declarations are checked at.

    Returns
    -------
    tuple[Statement | TestDecl, ...]
        The source declarations and properties, in order.

    Raises
    ------
    ReflectionError
        If the value is not quoted declarations.
    """
    try:
        items = (
            universe.read_seq(value)
            if universe.name_of(value) in ("SeqNil", "SeqCons")
            else (value,)
        )
        reader = _Reader(universe, line, col, _batch_helpers(universe, items))
        return tuple(reader.declaration(item) for item in items)
    except MetaValueError as error:
        raise ReflectionError(str(error)) from error


def _batch_helpers(universe: MetaUniverse, items: Sequence[object]) -> frozenset[str]:
    """The hidden helpers a batch of quoted declarations declares.

    A helper is a computation whose name is a hidden member of another
    declaration of the same batch.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    items : Sequence[object]
        The ``SynDecl`` values of the batch.

    Returns
    -------
    frozenset[str]
        The helpers' names.

    Raises
    ------
    MetaValueError
        If a declaration's name is not a string.
    """
    declared: set[str] = set()
    for item in items:
        if universe.name_of(item) in ("DeclComputation", "DeclFamily", "DeclProperty"):
            assert isinstance(item, RuntimeConstructor)
            declared.add(read_string(item.fields[0]))
    return frozenset(
        name
        for name in declared
        if (parent := hidden_member(name)) is not None
        and parent[0] in declared
        and not is_hidden_name(parent[0])
    )


__all__ = [
    "ReflectionError",
    "describe_family",
    "read_declarations",
    "syn_static",
    "syn_type",
    "syn_type_of_kernel",
]
