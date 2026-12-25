"""Elaboration of rows, records, variants, and function values.

The QIEC elaborator mixes this pass in. It lowers record and variant types
over rows, the row binders and predicates of a static telescope, record
and variant expressions, first-class ``case`` functions, function values
and their applications, and ``where`` blocks of local definitions.

Two rules keep the core's value stratum pure. Applying a function is a
computation, so an application written inside a pure expression is bound
before the statement that contains it, in source order: the statement is
put in A-normal form. A collection operation whose function is a function
value, or whose function applies one, is expanded at its fixed extent into
one application per item, the way ``traverse`` already is. A name a pure
``let`` binds to a lambda stays a definition elaborated at each use, so
each use is checked at its own type.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

import didactic.api as dx

from quivers.dsl import ast_nodes as surface
from quivers.dsl._import_scope import in_own_module
from quivers.dsl.ast_nodes.rows import (
    LetExprCaseBranch,
    LetExprCaseValue,
    LetExprInjection,
    LetExprProjection,
    LetExprRecord,
    LetExprRecordField,
    QiecRecordDecl,
    QiecRecordType,
    QiecRowField,
    QiecRowPredicate,
    QiecVariantType,
)
from quivers.dsl.let_expr_traversal import substitute_let_expr
from quivers.dsl.row_inference import InferenceError, principal_type
from quivers.qiec.axes import permuted_axes_note
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.checking import (
    CheckContext,
    ComputationSignature,
    KernelError,
    infer_computation,
    infer_value,
)
from quivers.qiec._models import QiecModel
from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.identifiers import (
    ComputationId,
    EffectInstanceId,
)
from quivers.qiec.kinds import DATA_ROW, Telescope, TypeBinder
from quivers.qiec.module import NamedComputation
from quivers.qiec.rows import (
    RowCombination,
    RowContainment,
    RowOptional,
    RowPredicate,
    RowTheory,
    concatenated,
    entails,
    overlapping_labels,
    render_predicate,
    render_type_row,
    without_labels,
)
from quivers.qiec.substitution import (
    instantiate_telescope,
    match_function_rows,
    substitute_predicate,
    substitute_row,
    substitute_type,
    substitute_value,
)
from quivers.qiec.terms import (
    Apply,
    Bind,
    Call,
    Computation,
    FieldProjection,
    Lambda,
    LetRec,
    LetValue,
    LiteralValue,
    Local,
    Projection,
    RecordConcat,
    RecordDefaults,
    RecordFieldValue,
    RecordRestriction,
    RecordValue,
    RecursiveBinding,
    Return,
    SumBranch,
    SumCase,
    TupleValue,
    Value,
    Var,
    VariantBranch,
    VariantCase,
    VariantEmbed,
    VariantInjection,
    VariantRest,
    VariantSplit,
)
from quivers.qiec.axes import product_components
from quivers.qiec.types import (
    UNIT,
    AxisExtent,
    FunctionType,
    IndexConstructor,
    IndexLiteral,
    EffectVariable,
    IndexSum,
    IndexTerm,
    IndexVariable,
    RecordType,
    ShapeIndex,
    RowField,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    TypeRow,
    TypeVariable,
    VariantType,
    product_type,
    render_static,
    sum_summands,
)
from quivers.qiec.phrases import (
    Mention,
    joined,
    mention_name,
    mention_row,
    mention_static,
    phrase,
)
from quivers.qiec.names import declaration_of

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator


type _Hoisted = tuple[str, surface.QiecComputation | surface.LetExprNode]
"""A binding placed before a statement: a computation bound with ``<-``, or
an expression bound with ``=``."""

_ITERATORS: Mapping[str, int] = {
    "fold_fields": 3,
    "map_fields": 2,
    "get_field": 2,
    "case_alternatives": 2,
    "if_alternative": 4,
}
"""The operations that iterate over the labels of a closed row, with arities."""


def _iterates_over_labels(node: dx.Model, signatures: Mapping[str, object]) -> bool:
    """Whether a declaration applies an operation over the labels of a row.

    Parameters
    ----------
    node : dx.Model
        The authored declaration.
    signatures : Mapping[str, object]
        The module's computations, whose names shadow the operations.

    Returns
    -------
    bool
        True when some expression in it calls ``fold_fields``,
        ``map_fields``, ``get_field``, ``case_alternatives``, or
        ``if_alternative`` and the module declares no computation of
        that name.
    """
    pending: list[dx.Model | tuple[dx.Model, ...]] = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, tuple):
            pending.extend(
                item for item in current if isinstance(item, dx.Model | tuple)
            )
            continue
        if (
            isinstance(current, surface.LetExprCall)
            and current.func in _ITERATORS
            and current.func not in signatures
        ):
            return True
        for name in type(current).__field_specs__:
            child = getattr(current, name)
            if isinstance(child, dx.Model | tuple):
                pending.append(child)
    return False


def _branch_name(branch: LetExprCaseBranch) -> str:
    """A ``case`` function branch's alternative as the branch writes it.

    Parameters
    ----------
    branch : LetExprCaseBranch
        The branch.

    Returns
    -------
    str
        Its label, with the positions in brackets when it writes any.
    """
    if not branch.positions:
        return branch.label
    return f"{branch.label}[{', '.join(map(str, branch.positions))}]"


def _branch_stem(branch: LetExprCaseBranch) -> str:
    """The stem of the fresh name for a branch's ignored payload.

    Parameters
    ----------
    branch : LetExprCaseBranch
        The branch.

    Returns
    -------
    str
        Its label, followed by its positions when it writes any.
    """
    return "".join((branch.label, *map(str, branch.positions)))


def _render_argument(static: StaticArgument) -> tuple[str | Mention, ...]:
    """A static argument as the pieces of a phrase, a row in braces.

    Parameters
    ----------
    static : StaticArgument
        The argument.

    Returns
    -------
    tuple[str | Mention, ...]
        A mention of it, or a row's text in braces.
    """
    if isinstance(static, TypeRow):
        return ("{" + render_type_row(static) + "}",)
    return (mention_static(static),)


def _unknown_part(static: StaticArgument) -> str | None:
    """What a static argument leaves to be fixed by a later call, if anything.

    Parameters
    ----------
    static : StaticArgument
        A static argument of a call.

    Returns
    -------
    str or None
        A clause naming the open row tail or the static variable the
        argument mentions, or None when it is fully known.
    """
    if isinstance(static, TypeRow) and static.tail is not None:
        return (
            f"whose labels end in the row variable {static.tail.name!r}, "
            "known only where a caller fixes it"
        )
    pending: list[QiecModel | tuple[QiecModel, ...]] = [static]
    while pending:
        current = pending.pop()
        if isinstance(current, tuple):
            pending.extend(
                item for item in current if isinstance(item, QiecModel | tuple)
            )
            continue
        if isinstance(current, TypeVariable | IndexVariable | EffectVariable):
            return (
                f"which mentions the static variable {current.name!r}, known only "
                "where a caller fixes it"
            )
        for name in type(current).__field_specs__:
            child = getattr(current, name)
            if isinstance(child, QiecModel | tuple):
                pending.append(child)
    return None


_UNROLLED = frozenset({"map", "fold", "scan", "logsumexp_over"})
"""Collection operations that apply functions: ``fold`` and ``scan`` become
loops, and ``map`` and ``logsumexp_over`` expand at their extent."""


def function_domain(parameters: tuple[TypeExpr, ...]) -> TypeExpr:
    """The parameter type of a function taking several values.

    Parameters
    ----------
    parameters : tuple[TypeExpr, ...]
        The value parameter types, in order.

    Returns
    -------
    TypeExpr
        ``Unit`` for none, the type itself for one, else their product.
    """
    if not parameters:
        return UNIT
    if len(parameters) == 1:
        return parameters[0]
    return product_type(*parameters)


def match_static(
    pattern: TypeExpr | TypeRow,
    actual: TypeExpr | TypeRow,
    binders: frozenset[str],
    solved: dict[str, StaticArgument],
) -> bool:
    """Match a declared type against an actual one, solving binders.

    The matching is first order: a binder of ``pattern`` is solved to the
    part of ``actual`` at its position, and a row's tail binder to the
    entries the actual row has beyond the pattern's explicit ones.

    Parameters
    ----------
    pattern : TypeExpr or TypeRow
        The declared type, over the binders.
    actual : TypeExpr or TypeRow
        The type it is matched against.
    binders : frozenset[str]
        The names of the binders being solved.
    solved : dict[str, StaticArgument]
        Solutions found so far, extended in place.

    Returns
    -------
    bool
        Whether the types match under one consistent solution.
    """
    if isinstance(pattern, TypeVariable) and pattern.identity is None:
        if pattern.name not in binders:
            return pattern == actual
        previous = solved.setdefault(pattern.name, actual)
        return previous == actual
    if isinstance(pattern, TypeRow):
        if not isinstance(actual, TypeRow):
            return False
        for field in pattern.fields:
            other = actual.lookup(field.label)
            if other is None or not match_static(field.type, other, binders, solved):
                return False
        rest = without_labels(actual, pattern.labels)
        tail = pattern.tail
        if tail is None:
            return not rest.fields and rest.tail is None
        if tail.identity is None and tail.name in binders:
            previous = solved.setdefault(tail.name, rest)
            return previous == rest
        return not rest.fields and rest.tail == tail
    if isinstance(pattern, RecordType):
        return isinstance(actual, RecordType) and match_static(
            pattern.row, actual.row, binders, solved
        )
    if isinstance(pattern, VariantType):
        return isinstance(actual, VariantType) and match_static(
            pattern.row, actual.row, binders, solved
        )
    if isinstance(pattern, FunctionType):
        return (
            isinstance(actual, FunctionType)
            and match_static(pattern.parameter, actual.parameter, binders, solved)
            and match_static(pattern.result, actual.result, binders, solved)
        )
    if isinstance(pattern, TypeApplication):
        if (
            not isinstance(actual, TypeApplication)
            or pattern.constructor != actual.constructor
            or len(pattern.arguments) != len(actual.arguments)
        ):
            return False
        for left, right in zip(pattern.arguments, actual.arguments, strict=True):
            if isinstance(left, IndexVariable | ShapeIndex):
                if not isinstance(right, _INDEX_TERMS) or not _match_index(
                    left, right, binders, solved
                ):
                    return False
                continue
            if isinstance(
                left,
                TypeVariable
                | TypeApplication
                | FunctionType
                | RecordType
                | VariantType,
            ):
                if not isinstance(
                    right,
                    TypeVariable
                    | TypeApplication
                    | FunctionType
                    | RecordType
                    | VariantType,
                ) or not match_static(left, right, binders, solved):
                    return False
                continue
            if left != right:
                return False
        return True
    return pattern == actual


_INDEX_TERMS = (
    IndexVariable,
    IndexLiteral,
    AxisExtent,
    IndexConstructor,
    IndexSum,
    ShapeIndex,
)
"""The classes of an index term, for telling an index argument from a type."""


def _match_index(
    pattern: IndexTerm,
    actual: IndexTerm,
    binders: frozenset[str],
    solved: dict[str, StaticArgument],
) -> bool:
    """Match a declared index against an actual one, solving binders.

    A binder is solved to the index at its position, and a shape is
    matched dimension by dimension, so the extent of a tensor's axis is
    read off a tensor of that shape.

    Parameters
    ----------
    pattern : IndexTerm
        The declared index, over the binders.
    actual : IndexTerm
        The index it is matched against.
    binders : frozenset[str]
        The names of the binders being solved.
    solved : dict[str, StaticArgument]
        Solutions found so far, extended in place.

    Returns
    -------
    bool
        Whether the indices match under one consistent solution.
    """
    if (
        isinstance(pattern, IndexVariable)
        and pattern.identity is None
        and pattern.name in binders
    ):
        return solved.setdefault(pattern.name, actual) == actual
    if isinstance(pattern, ShapeIndex):
        return (
            isinstance(actual, ShapeIndex)
            and len(pattern.dimensions) == len(actual.dimensions)
            and all(
                _match_index(left, right, binders, solved)
                for left, right in zip(
                    pattern.dimensions, actual.dimensions, strict=True
                )
            )
        )
    return pattern == actual


def _arrow_rows(
    type_: TypeExpr, names: Mapping[EffectInstanceId, str]
) -> tuple[str | Mention, ...]:
    """The effect rows of a type's arrows, as pieces of a phrase.

    Parameters
    ----------
    type_ : TypeExpr
        A parameter or argument type.
    names : Mapping[EffectInstanceId, str]
        The source name of each instance.

    Returns
    -------
    tuple[str | Mention, ...]
        A mention of the row of each arrow in the type, outermost first,
        separated by commas, to be spread into `phrase`; ``!{}`` for a
        type with no arrow.
    """
    rows: list[Mention] = []
    pending: list[TypeExpr] = [type_]
    while pending:
        current = pending.pop(0)
        if isinstance(current, FunctionType):
            rows.append(mention_row(current.effects, names))
            pending.extend((current.parameter, current.result))
    return joined(rows, ", ") if rows else ("!{}",)


class _RowElaboration:
    """Rows, records, variants, and function values, mixed into the elaborator.

    Attributes
    ----------
    record_types : dict[str, tuple[Telescope, RecordType]]
        Each ``record`` declaration's binders and the type it names.
    _record_declarations : dict[str, QiecRecordDecl]
        The first ``record`` declaration of each name, in source order.
    _record_sources : dict[str, QiecRecordDecl]
        The declaration each lowered or lowering record name came from.
    _record_defaults : dict[str, RecordValue]
        The record of field defaults of each lowered record declaration
        that gives any, over the declaration's binders, and of each
        generated record that gives any.
    """

    record_types: dict[str, tuple[Telescope, RecordType]]
    _record_defaults: dict[str, RecordValue]
    _record_declarations: dict[str, QiecRecordDecl]
    _record_sources: dict[str, QiecRecordDecl]
    _case_macros: dict[str, LetExprCaseValue]
    _arrow_row_path: tuple[str | int, ...]
    _anf_serial: int
    _generic_instances: dict[tuple[str, tuple[str, ...]], ComputationSignature]
    _generic_bodies: list[NamedComputation]
    _instance_statics: dict[str, StaticArgument]
    _instantiating: list[tuple[str, int]]

    def _init_rows(self: _Elaborator) -> None:
        """Start the pass's tables empty."""
        self.record_types = {}
        self._record_declarations = {}
        for item in self.statements:
            if isinstance(item, QiecRecordDecl):
                self._record_declarations.setdefault(item.name, item)
        self._record_sources = {}
        self._record_defaults = {}
        self._case_macros = {}
        self._arrow_row_path = ("rows",)
        self._anf_serial = 0
        self._generic_instances = {}
        self._generic_bodies = []
        self._instance_statics = {}
        self._instantiating = []

    # -----------------------------------------------------------------
    # computations generic over the labels of their rows
    # -----------------------------------------------------------------

    def _with_instance(
        self: _Elaborator, static_bindings: Mapping[str, StaticArgument] | None
    ) -> Mapping[str, StaticArgument] | None:
        """Add the static arguments of the instance being lowered, if any.

        Parameters
        ----------
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        Mapping[str, StaticArgument] or None
            The bindings, over the instance's static arguments.
        """
        if not self._instance_statics:
            return static_bindings
        return {**self._instance_statics, **(static_bindings or {})}

    def _generic_declaration(
        self: _Elaborator, name: str
    ) -> surface.QiecComputationDecl | None:
        """The declaration of a computation generic over its rows' labels.

        Parameters
        ----------
        name : str
            A computation's name.

        Returns
        -------
        surface.QiecComputationDecl or None
            The declaration when it binds a row and iterates over the
            labels of one; None otherwise.
        """
        for declaration in cast(
            tuple[surface.QiecComputationDecl, ...],
            self._items(surface.QiecComputationDecl),
        ):
            if declaration.name == name:
                return declaration if self._is_generic(declaration) else None
        return None

    def _is_generic(
        self: _Elaborator, declaration: surface.QiecComputationDecl
    ) -> bool:
        """Whether a computation is elaborated once per call's rows.

        A computation that binds a row and applies an operation over the
        labels of a row is generic: its body is elaborated at the closed
        rows of each call, and only those instances enter the module.

        Parameters
        ----------
        declaration : surface.QiecComputationDecl
            The declaration.

        Returns
        -------
        bool
            True for a generic computation.
        """
        signature = self.computation_signatures.get(declaration.name)
        if signature is None or not any(
            isinstance(binder, TypeBinder) and binder.kind == DATA_ROW
            for binder in signature.telescope
        ):
            return False
        return _iterates_over_labels(declaration, self.computation_signatures)

    def _generic_computations(self: _Elaborator) -> tuple[NamedComputation, ...]:
        """The instances of generic computations elaborated so far.

        Returns
        -------
        tuple[NamedComputation, ...]
            One computation per generic computation and closed static
            arguments it was called at, in the order they were needed.
        """
        return tuple(self._generic_bodies)

    def _generic_instance(
        self: _Elaborator,
        signature: ComputationSignature,
        statics: tuple[StaticArgument, ...],
        authored: object,
    ) -> ComputationSignature:
        """The instance of a generic computation at a call's static arguments.

        Parameters
        ----------
        signature : ComputationSignature
            The generic computation's signature.
        statics : tuple[StaticArgument, ...]
            The call's static arguments, one per binder.
        authored : object
            The call, blamed by a diagnostic.

        Returns
        -------
        ComputationSignature
            The signature of the instance, which takes no static
            arguments. Its body is elaborated the first time it is needed.

        Raises
        ------
        QiecDiagnosticError
            If a static argument is not fully known, since the labels to
            iterate over must be; if the call's rows fail a predicate; or
            if the computation calls itself at rows no smaller than those
            of an instance in progress, which would not end.
        """
        declaration = self._generic_declaration(signature.name)
        assert declaration is not None
        for binder, static in zip(signature.telescope, statics, strict=True):
            unknown = _unknown_part(static)
            if unknown is not None:
                self._fail(
                    authored,
                    phrase(
                        f"`{signature.name}` iterates over the labels of its rows, which "
                        "needs a closed row: every label is known only once each static "
                        f"argument is, but here {binder.name!r} is ",
                        *_render_argument(static),
                        f", {unknown}",
                    ),
                    code="qiec-row-open",
                )
        key = (signature.name, tuple(render_static(static) for static in statics))
        found = self._generic_instances.get(key)
        if found is not None:
            return found
        size = sum(len(render_static(static)) for static in statics)
        if any(
            name == signature.name and size >= depth
            for name, depth in self._instantiating
        ):
            arguments: list[str | Mention] = []
            for static in statics:
                arguments.extend((", ",) if arguments else ())
                arguments.extend(_render_argument(static))
            self._fail(
                authored,
                phrase(
                    f"`{signature.name}` calls itself at [",
                    *arguments,
                    "] while its instance at rows no larger is being elaborated, "
                    "so its instances would not end",
                ),
                code="qiec-row",
            )
        try:
            substitution = instantiate_telescope(signature.telescope, statics)
        except (TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(authored, error, fallback="qiec-kind")
        for predicate in signature.predicates:
            closed = substitute_predicate(predicate, substitution)
            if not entails(closed):
                self._fail(
                    authored,
                    f"the call of `{signature.name}` needs "
                    f"{render_predicate(closed)}, which does not hold",
                    code="qiec-row-overlap",
                )
        count = 1 + sum(
            1 for item in self._generic_instances if item[0] == signature.name
        )
        name = f"{signature.name}__fields_{count}"
        instance = ComputationSignature(
            id=ComputationId.owned(self.source.module_name, name, "computation", name),
            name=name,
            telescope=(),
            parameters=tuple(
                substitute_type(parameter, substitution)
                for parameter in signature.parameters
            ),
            result=substitute_type(signature.result, substitution),
            effects=substitute_row(signature.effects, substitution),
        )
        try:
            self.registry.register_computation(instance)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(authored, error, fallback="qiec-route")
        self.computation_signatures[name] = instance
        self._generic_instances[key] = instance
        saved_statics, saved_path = self._instance_statics, self._arrow_row_path
        self._instance_statics = {
            binder.name: static
            for binder, static in zip(signature.telescope, statics, strict=True)
        }
        self._instantiating.append((signature.name, size))
        try:
            computation = self._lower_declared_computation(declaration, name, ())
        finally:
            self._instantiating.pop()
            self._instance_statics = saved_statics
            self._arrow_row_path = saved_path
        self._generic_bodies.append(computation.with_(predicates=()))
        return instance

    # -----------------------------------------------------------------
    # declarations and static language
    # -----------------------------------------------------------------

    def _declare_records(self: _Elaborator) -> None:
        """Lower every ``record`` declaration not yet lowered on first use.

        Raises
        ------
        QiecDiagnosticError
            If a record's name repeats or is already a family's, or its
            telescope states a row predicate.
        """
        for declaration in cast(
            tuple[QiecRecordDecl, ...], self._items(QiecRecordDecl)
        ):
            if self._record_sources.get(declaration.name) is not declaration:
                self._declare_record(declaration)

    def _record_named(
        self: _Elaborator, name: str
    ) -> tuple[Telescope, RecordType] | None:
        """The binders and type a record name declares, lowered on first use.

        A record is lowered when a type first names it, so a declaration
        lowered before the records, such as a family constructor's field,
        may name a record declared anywhere in the source.

        Parameters
        ----------
        name : str
            A type name.

        Returns
        -------
        tuple[Telescope, RecordType] or None
            The record's binders and type, or None when no record declares
            the name or its declaration is being lowered.

        Raises
        ------
        QiecDiagnosticError
            If the record's declaration is refused.
        """
        if name not in self._record_sources:
            declaration = self._record_declarations.get(name)
            if declaration is not None:
                self._declare_record(declaration)
        return self.record_types.get(name)

    def _declare_record(self: _Elaborator, declaration: QiecRecordDecl) -> None:
        """Lower one ``record`` declaration to the type it names.

        Parameters
        ----------
        declaration : QiecRecordDecl
            The declaration.

        Raises
        ------
        QiecDiagnosticError
            If the record's name is already a record's or a family's, or its
            telescope states a row predicate.
        """
        if declaration.name in self._record_sources or declaration.name in (
            self.families
        ):
            self._fail(
                declaration,
                f"record type {declaration.name!r} is already declared",
                code="qiec-duplicate",
            )
        if any(isinstance(binder, QiecRowPredicate) for binder in declaration.binders):
            self._fail(
                declaration,
                f"record type {declaration.name!r} states a row predicate; a "
                "predicate belongs to the computation that relies on it",
                code="qiec-row",
            )
        self._record_sources[declaration.name] = declaration
        authored = declaration.type
        defaulted = tuple(
            field for field in authored.fields if field.default is not None
        )
        saved_path = self._arrow_row_path
        try:
            telescope = self._lower_telescope(declaration.binders)
            self._arrow_row_path = ("records", declaration.name)
            record = cast(
                RecordType,
                self._lower_type(
                    authored.with_(
                        fields=tuple(
                            field.with_(default=None) for field in authored.fields
                        )
                    ),
                    telescope,
                ),
            )
        finally:
            self._arrow_row_path = saved_path
        self.record_types[declaration.name] = (telescope, record)
        if defaulted:
            self._record_defaults[declaration.name] = self._lowered_defaults(
                declaration, defaulted, telescope, record
            )

    def _lowered_defaults(
        self: _Elaborator,
        declaration: QiecRecordDecl,
        defaulted: tuple[QiecRowField, ...],
        telescope: Telescope,
        record: RecordType,
    ) -> RecordValue:
        """Lower the defaults a ``record`` declaration gives its fields.

        Parameters
        ----------
        declaration : QiecRecordDecl
            The declaration.
        defaulted : tuple[QiecRowField, ...]
            Its fields that give a default.
        telescope : Telescope
            The declaration's binders, which a default may mention.
        record : RecordType
            The type the declaration names.

        Returns
        -------
        RecordValue
            The record of the defaults, at the defaulted fields' types.

        Raises
        ------
        QiecDiagnosticError
            If a default reads a local or does not have its field's type.
        """
        fields: list[RecordFieldValue] = []
        types: list[RowField] = []
        for field in defaulted:
            assert field.default is not None
            type_ = record.row.lookup(field.label)
            assert type_ is not None
            value = self._lower_value(
                field.default,
                telescope,
                CheckContext(),
                None,
                ("records", declaration.name, "defaults", field.label),
                type_,
            )
            try:
                actual = infer_value(value, self.registry, CheckContext())
            except KernelError as error:
                self._fail(
                    field,
                    phrase(
                        f"the default of field {field.label!r} of record type ",
                        mention_name(declaration.name, quoted=True),
                        " is not a closed value: ",
                        error.message if error.phrase is None else error.phrase,
                    ),
                    code=error.code,
                )
            if actual != type_:
                self._fail(
                    field,
                    phrase(
                        f"the default of field {field.label!r} of record type "
                        f"{declaration.name!r} has type ",
                        mention_static(actual),
                        ", expected ",
                        mention_static(type_),
                    ),
                    code="qiec-row",
                )
            fields.append(RecordFieldValue(label=field.label, value=value))
            types.append(RowField(label=field.label, type=type_))
        return RecordValue(
            fields=tuple(fields),
            result_type=RecordType(row=TypeRow(fields=tuple(types))),
        )

    def _defaults_at(
        self: _Elaborator, expected: RecordType, authored: object
    ) -> RecordValue | None:
        """The field defaults a record value at a record type may rely on.

        A ``record`` declaration's defaults apply wherever its type is
        expected, at any instance of its binders, since a declaration names
        a type rather than introducing one. A generated record, such as the
        observations of a string graph, gives its defaults the same way.

        Parameters
        ----------
        expected : RecordType
            The type the position calls for.
        authored : object
            The source node to blame.

        Returns
        -------
        RecordValue or None
            The defaults, instantiated at ``expected``, or None when no
            declaration that gives defaults names the type.

        Raises
        ------
        QiecDiagnosticError
            If declarations naming the type give different defaults.
        """
        for name, declaration in self._record_declarations.items():
            # lowering a declaration records its defaults
            if any(field.default is not None for field in declaration.type.fields):
                self._record_named(name)
        found: list[tuple[RecordValue, str]] = []
        for name in self._record_defaults:
            declared = self.record_types.get(name)
            if declared is None:
                continue
            telescope, record = declared
            solved: dict[str, StaticArgument] = {}
            if not match_static(
                record, expected, frozenset(binder.name for binder in telescope), solved
            ):
                continue
            if any(binder.name not in solved for binder in telescope):
                continue
            substitution = instantiate_telescope(
                telescope, tuple(solved[binder.name] for binder in telescope)
            )
            defaults = substitute_value(self._record_defaults[name], substitution)
            assert isinstance(defaults, RecordValue)
            if all(defaults != other for other, _ in found):
                found.append((defaults, name))
        if len(found) > 1:
            self._fail(
                authored,
                phrase(
                    f"record types {', '.join(sorted(name for _, name in found))} name ",
                    mention_static(expected),
                    " with different field defaults; "
                    "annotate the value with every field",
                ),
                code="qiec-row",
            )
        return found[0][0] if found else None

    def _lower_type_row(
        self: _Elaborator,
        fields: tuple[QiecRowField, ...],
        tail: str | None,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None,
        authored: object,
    ) -> TypeRow:
        """Lower the entries and tail of an authored row.

        Parameters
        ----------
        fields : tuple[QiecRowField, ...]
            The entries; a bare label carries ``Unit``.
        tail : str or None
            The row variable's name, or None for a closed row.
        scope : Telescope
            Static binders in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing refinement or record declaration.
        authored : object
            The source node to blame.

        Returns
        -------
        TypeRow
            The row.

        Raises
        ------
        QiecDiagnosticError
            If a label repeats, or the tail is not a row binder in scope.
        """
        static_bindings = self._with_instance(static_bindings)
        for field in fields:
            if field.default is not None:
                self._fail(
                    field,
                    f"field {field.label!r} gives a default outside a record "
                    "declaration; a default belongs to a field of `record NAME "
                    "{...}`",
                    code="qiec-row",
                )
        lowered = [
            RowField(
                label=field.label,
                type=UNIT
                if field.type is None
                else self._lower_type(field.type, scope, static_bindings),
            )
            for field in fields
        ]
        labels = [field.label for field in lowered]
        repeated = sorted({label for label in labels if labels.count(label) > 1})
        if repeated:
            self._fail(
                authored,
                f"a row repeats the label(s) {', '.join(repeated)}; a row has each "
                "label once",
                code="qiec-row",
            )
        if tail is None:
            return TypeRow(fields=tuple(lowered))
        bound = (static_bindings or {}).get(tail)
        if bound is None and any(
            isinstance(binder, TypeBinder)
            and binder.name == tail
            and binder.kind == DATA_ROW
            for binder in scope
        ):
            bound = TypeRow(tail=TypeVariable(name=tail, kind=DATA_ROW))
        if not isinstance(bound, TypeRow):
            self._fail(
                authored,
                f"{tail!r} is not a row binder in scope; a row's tail names a "
                "binder declared `: Row`",
                code="qiec-row",
            )
        clash = sorted(set(labels) & set(bound.labels))
        if clash:
            self._fail(
                authored,
                f"the row variable {tail!r} stands for a row that already has the "
                f"label(s) {', '.join(clash)}",
                code="qiec-row",
            )
        return TypeRow(fields=(*lowered, *bound.fields), tail=bound.tail)

    def _lower_row_type(
        self: _Elaborator,
        authored: surface.QiecTypeExpr,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> TypeExpr | None:
        """Lower a record, variant, or function type, or a record name.

        Parameters
        ----------
        authored : surface.QiecTypeExpr
            The authored type.
        scope : Telescope
            Static binders in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        TypeExpr or None
            The lowered type, or None for a type this pass does not own.

        Raises
        ------
        QiecDiagnosticError
            If a row is malformed, or a record name is applied to the wrong
            number of static arguments.
        """
        if isinstance(authored, QiecRecordType):
            return RecordType(
                row=self._lower_type_row(
                    authored.fields, authored.tail, scope, static_bindings, authored
                )
            )
        if isinstance(authored, QiecVariantType):
            return VariantType(
                row=self._lower_type_row(
                    authored.fields, authored.tail, scope, static_bindings, authored
                )
            )
        if isinstance(authored, surface.QiecFunctionType):
            return FunctionType(
                parameter=self._lower_type(authored.parameter, scope, static_bindings),
                result=self._lower_type(authored.result, scope, static_bindings),
                effects=EMPTY_ROW
                if authored.row is None
                else self._lower_row(authored.row, self._arrow_row_path),
            )
        name = (
            authored.name
            if isinstance(authored, surface.QiecTypeName)
            else authored.constructor
            if isinstance(authored, surface.QiecTypeApplication)
            else None
        )
        if name is None:
            return None
        if isinstance(authored, surface.QiecTypeName) and (
            (static_bindings or {}).get(name) is not None
            or any(binder.name == name for binder in scope)
        ):
            return None
        declared = self._record_named(name)
        if declared is None:
            return None
        telescope, record = declared
        written = (
            authored.static_arguments
            if isinstance(authored, surface.QiecTypeApplication)
            else ()
        )
        if isinstance(authored, surface.QiecTypeApplication) and authored.indices:
            self._fail(
                authored, f"record type {name!r} takes no indices", code="qiec-kind"
            )
        if len(written) != len(telescope):
            self._fail(
                authored,
                f"record type {name!r} expects {len(telescope)} static argument(s), "
                f"got {len(written)}",
                code="qiec-kind",
            )
        arguments = tuple(
            self._lower_static_argument(argument, binder, scope, static_bindings)
            for argument, binder in zip(written, telescope, strict=True)
        )
        try:
            substitution = instantiate_telescope(telescope, arguments)
            return substitute_type(record, substitution)
        except (TypeError, ValueError, dx.ValidationError) as error:
            self._fail(authored, str(error), code="qiec-row")

    def _lower_row_argument(
        self: _Elaborator,
        authored: surface.QiecStaticArgument,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> TypeRow:
        """Lower the argument of a row binder.

        Parameters
        ----------
        authored : surface.QiecStaticArgument
            ``{l : T, ... | r}``, or the name of a row binder in scope.
        scope : Telescope
            Static binders in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        TypeRow
            The row.

        Raises
        ------
        QiecDiagnosticError
            If the argument is not a row.
        """
        if isinstance(authored, QiecRecordType):
            return self._lower_type_row(
                authored.fields, authored.tail, scope, static_bindings, authored
            )
        if isinstance(authored, surface.QiecTypeName):
            return self._lower_type_row(
                (), authored.name, scope, static_bindings, authored
            )
        self._fail(
            authored,
            "a row binder takes a row in braces, `{l : T | r}`, or a row binder",
            code="qiec-kind",
        )

    def _lower_row_predicates(
        self: _Elaborator,
        binders: tuple[surface.QiecBinder, ...],
        telescope: Telescope,
    ) -> tuple[RowPredicate, ...]:
        """Lower the row predicates a static telescope states.

        Parameters
        ----------
        binders : tuple[surface.QiecBinder, ...]
            The authored telescope.
        telescope : Telescope
            Its lowered binders, over which the predicates range.

        Returns
        -------
        tuple[RowPredicate, ...]
            The predicates, in source order.
        """
        predicates: list[RowPredicate] = []
        for binder in binders:
            if not isinstance(binder, QiecRowPredicate):
                continue

            def row(operand: QiecRecordType) -> TypeRow:
                return self._lower_type_row(
                    operand.fields, operand.tail, telescope, None, operand
                )

            if binder.larger is not None:
                predicates.append(
                    RowContainment(smaller=row(binder.left), larger=row(binder.larger))
                )
            elif binder.right is not None and binder.result is not None:
                predicates.append(
                    RowCombination(
                        left=row(binder.left),
                        right=row(binder.right),
                        result=row(binder.result),
                    )
                )
        return tuple(predicates)

    # -----------------------------------------------------------------
    # computations: local definitions and A-normal form
    # -----------------------------------------------------------------

    @in_own_module
    def _lower_computation(
        self: _Elaborator,
        authored: surface.QiecComputation,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
        static_bindings: Mapping[str, StaticArgument] | None = None,
    ) -> Computation:
        """Lower a computation, binding its function applications first.

        Parameters
        ----------
        authored : surface.QiecComputation
            The authored computation.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path, entering derived identities and provenance.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        Computation
            The lowered computation.

        Raises
        ------
        QiecDiagnosticError
            If the kernel rejects the computation's own step, such as a
            binder that rebinds a name already in scope, located at the
            step.
        """
        static_bindings = self._with_instance(static_bindings)
        if isinstance(authored, surface.QiecPureBinding) and isinstance(
            authored.value, surface.LetExprLambda | LetExprCaseValue
        ):
            if authored.binder.type_expr is not None:
                annotated = self._lower_type(
                    authored.binder.type_expr, scope, static_bindings
                )
                binder = Local(name=authored.binder.name, type=annotated)
                return Bind(
                    binder=binder,
                    first=Return(
                        value=self._lower_value(
                            authored.value,
                            scope,
                            context,
                            static_bindings,
                            (*path, "value"),
                            annotated,
                        )
                    ),
                    then=self._lower_computation(
                        authored.then,
                        scope,
                        context.extend(binder),
                        (*path, "then"),
                        static_bindings,
                    ),
                )
            if isinstance(authored.value, LetExprCaseValue):
                previous = self._case_macros.get(authored.binder.name)
                self._case_macros[authored.binder.name] = authored.value
                try:
                    return self._lower_computation(
                        authored.then, scope, context, (*path, "then"), static_bindings
                    )
                finally:
                    if previous is None:
                        del self._case_macros[authored.binder.name]
                    else:
                        self._case_macros[authored.binder.name] = previous
        hoisted, rewritten = self._normal_statement(
            authored, scope, context, path, static_bindings
        )
        if hoisted:
            rewritten = _prepend(hoisted, rewritten)
        try:
            return self._lower_computation_head(
                rewritten, scope, context, path, static_bindings
            )
        except KernelError as error:
            # A rejection the step's lowering leaves unlocated, such as
            # extending the context with a binder already in scope, is the
            # step's: an inner step reports its own before reaching here.
            self._fail_kernel(rewritten, error)

    def _lower_computation_body(
        self: _Elaborator,
        declaration: surface.QiecComputationDecl,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
    ) -> Computation:
        """Lower a declaration's body inside its ``where`` definitions.

        Parameters
        ----------
        declaration : surface.QiecComputationDecl
            The declaration.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            The parameters in scope.
        path : tuple[str | int, ...]
            The body's structural path.

        Returns
        -------
        Computation
            The body, under a group of local definitions when there are
            any.
        """
        if not declaration.locals:
            return self._lower_computation(declaration.body, scope, context, path)
        bindings, inner = self._lower_local_definitions(
            declaration.locals, scope, context, (*path, "where")
        )
        body = self._lower_computation(declaration.body, scope, inner, path)
        return LetRec(bindings=bindings, body=body)

    def _lower_local_definitions(
        self: _Elaborator,
        locals_: tuple[surface.QiecComputationDecl, ...],
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
    ) -> tuple[tuple[RecursiveBinding, ...], CheckContext]:
        """Lower one ``where`` block to a group of recursive functions.

        A local definition is specialized with the computation it is local
        to, so a row variable in its signature is the enclosing
        signature's variable of that name: ``!{| rho}`` in a local
        definition's type names the enclosing definition's ``rho``.

        Parameters
        ----------
        locals_ : tuple[surface.QiecComputationDecl, ...]
            The local definitions, in source order.
        scope : Telescope
            Static binders in scope; a local definition takes none of its
            own.
        context : CheckContext
            The bindings the definitions capture.
        path : tuple[str | int, ...]
            The block's structural path.

        Returns
        -------
        tuple[tuple[RecursiveBinding, ...], CheckContext]
            The definitions, and the context with each bound to its
            function.

        Raises
        ------
        QiecDiagnosticError
            If a definition takes static binders, repeats a name in scope,
            or its body does not have its declared type.
        """
        signatures: list[tuple[surface.QiecComputationDecl, Local]] = []
        group = context
        # The enclosing signature's rows were lowered under this path, and
        # a row variable's identity is derived from its path and name.
        enclosing_rows = self._arrow_row_path
        for local in locals_:
            if local.binders:
                self._fail(
                    local,
                    f"local definition {local.name!r} takes static binders; a local "
                    "definition is specialized with the computation it is local to",
                    code="qiec-function",
                )
            if group.local_type(local.name) is not None:
                self._fail(
                    local,
                    f"local definition {local.name!r} repeats a name already in scope",
                    code="qiec-function",
                )
            self._arrow_row_path = enclosing_rows
            parameters = tuple(
                self._lower_type(parameter.type_expr, scope)
                for parameter in local.parameters
            )
            function_type = FunctionType(
                parameter=function_domain(parameters),
                result=self._lower_type(local.result_type, scope),
                effects=self._lower_row(local.effects, enclosing_rows),
            )
            binder = Local(name=local.name, type=function_type)
            signatures.append((local, binder))
            group = group.extend(binder)
        bindings: list[RecursiveBinding] = []
        for local, binder in signatures:
            function = self._lower_function_definition(
                local,
                cast(FunctionType, binder.type),
                scope,
                group,
                (*path, local.name),
            )
            bindings.append(RecursiveBinding(binder=binder, function=function))
        return tuple(bindings), group

    def _lower_function_definition(
        self: _Elaborator,
        local: surface.QiecComputationDecl,
        function_type: FunctionType,
        scope: Telescope,
        group: CheckContext,
        path: tuple[str | int, ...],
    ) -> Lambda:
        """Lower one local definition to a function value.

        Parameters
        ----------
        local : surface.QiecComputationDecl
            The definition.
        function_type : FunctionType
            Its type.
        scope : Telescope
            Static binders in scope.
        group : CheckContext
            The captured bindings and its group's functions.
        path : tuple[str | int, ...]
            Its structural path.

        Returns
        -------
        Lambda
            The function.

        Raises
        ------
        QiecDiagnosticError
            If a parameter repeats a name in scope, or the body does not
            have the declared result and row.
        """
        names = [parameter.name for parameter in local.parameters]
        for parameter in local.parameters:
            if (
                group.local_type(parameter.name) is not None
                or names.count(parameter.name) > 1
            ):
                self._fail(
                    parameter,
                    f"parameter {parameter.name!r} of local definition "
                    f"{local.name!r} repeats a name already in scope",
                    code="qiec-function",
                )
        types = (
            (function_type.parameter,)
            if len(names) == 1
            else product_components(function_type.parameter) or ()
        )
        if len(names) == 1:
            argument = Local(name=names[0], type=function_type.parameter)
            inner = group.extend(argument)
            fields: tuple[Local, ...] = ()
        else:
            argument = self._shared_local(
                f"{local.name}_arguments", function_type.parameter, group
            )
            inner = group.extend(argument)
            fields = tuple(
                Local(name=name, type=type_)
                for name, type_ in zip(names, types, strict=True)
            )
            for field in fields:
                inner = inner.extend(field)
        saved = self._expected_result
        self._expected_result = function_type.result
        try:
            body = self._lower_computation_body(local, scope, inner, path)
        finally:
            self._expected_result = saved
        for position, field in reversed(tuple(enumerate(fields))):
            body = Bind(
                binder=field,
                first=Return(
                    value=Projection(
                        value=Var(local=argument),
                        position=position,
                        result_type=field.type,
                    )
                ),
                then=body,
            )
        function = Lambda(
            code=ComputationId.owned(
                self.source.module_name, declaration_of(path), "function", *path
            ),
            name=local.name,
            parameter=argument,
            body=body,
            result_type=function_type,
            origin=self._origin(local, path, "function"),
        )
        try:
            infer_value(function, self.registry, group)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(local, error, fallback="qiec-function")
        return function

    def _normal_statement(
        self: _Elaborator,
        authored: surface.QiecComputation,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> tuple[list[_Hoisted], surface.QiecComputation]:
        """Put the expressions a statement evaluates first in A-normal form.

        Parameters
        ----------
        authored : surface.QiecComputation
            The statement.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path of the statement.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        tuple[list[_Hoisted], surface.QiecComputation]
            The bindings to place before the statement, and the statement
            with each application replaced by the name it is bound to.
        """
        normal = _NormalForm(self, scope, context, path, static_bindings)
        if isinstance(authored, surface.QiecReturnComputation):
            value = normal.expression(authored.value)
            return normal.hoisted, authored.with_(value=value)
        if isinstance(authored, surface.QiecPureBinding):
            if isinstance(authored.value, surface.LetExprLambda):
                return [], authored
            value = normal.expression(authored.value)
            return normal.hoisted, authored.with_(value=value)
        if isinstance(authored, surface.QiecIfComputation):
            condition = normal.expression(authored.condition)
            return normal.hoisted, authored.with_(condition=condition)
        if isinstance(
            authored, surface.QiecBindComputation | surface.QiecSequenceComputation
        ):
            first = normal.statement(authored.first)
            return normal.hoisted, authored.with_(first=first)
        if isinstance(authored, surface.QiecCallComputation):
            return normal.hoisted, normal.statement(authored)
        return [], authored

    def _normal_expression(
        self: _Elaborator,
        authored: surface.LetExprNode,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
    ) -> tuple[list[_Hoisted], surface.LetExprNode]:
        """Put an expression bound on its own in A-normal form.

        Parameters
        ----------
        authored : surface.LetExprNode
            The expression.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path of the binding.

        Returns
        -------
        tuple[list[_Hoisted], surface.LetExprNode]
            The bindings to place before the expression, each a
            computation bound with ``<-`` or an expression bound with
            ``=``, and the expression with each application replaced by
            the name it is bound to.
        """
        normal = _NormalForm(self, scope, context, path, None)
        value = normal.expression(authored)
        return normal.hoisted, value

    # -----------------------------------------------------------------
    # function values and applications
    # -----------------------------------------------------------------

    def _function_value(
        self: _Elaborator, name: str, context: CheckContext
    ) -> tuple[Value, FunctionType] | None:
        """Resolve a name to a function value in scope.

        Parameters
        ----------
        name : str
            A local, or a dotted path of fields of a record local.
        context : CheckContext
            Value bindings in scope.

        Returns
        -------
        tuple[Value, FunctionType] or None
            The value and its function type, or None when the name is not
            a function in scope.
        """
        # Resolution has already expanded an imported computation to
        # its canonical module-qualified name.
        if ":" in name and name in self.computation_signatures:
            return None
        resolved = self._member_value(name, context)
        if resolved is None:
            return None
        value, type_ = resolved
        if not isinstance(type_, FunctionType):
            return None
        return value, type_

    def _member_value(
        self: _Elaborator, name: str, context: CheckContext
    ) -> tuple[Value, TypeExpr] | None:
        """Resolve a local or a dotted path of fields of a record local.

        Parameters
        ----------
        name : str
            ``x`` or ``x.l.m``.
        context : CheckContext
            Value bindings in scope.

        Returns
        -------
        tuple[Value, TypeExpr] or None
            The value and its type, or None when the head is not a local.
        """
        head, *labels = name.split(".")
        local = next(
            (item for item in reversed(context.locals) if item.name == head), None
        )
        if local is None:
            return None
        value: Value = self._readings.get(local, Var(local=local))
        type_: TypeExpr = (
            local.type
            if isinstance(value, Var)
            else self._value_type(value, context, name)
        )
        for label in labels:
            projection, type_ = self._project(value, type_, label, context, name)
            value = next(
                (
                    field.value
                    for field in (
                        value.fields if isinstance(value, RecordValue) else ()
                    )
                    if field.label == label
                ),
                projection,
            )
        return value, type_

    def _project(
        self: _Elaborator,
        value: Value,
        type_: TypeExpr,
        label: str,
        context: CheckContext,
        authored: object,
    ) -> tuple[FieldProjection, TypeExpr]:
        """Project one field of a record.

        Parameters
        ----------
        value : Value
            The record.
        type_ : TypeExpr
            Its type.
        label : str
            The field.
        context : CheckContext
            Bindings and row predicates in scope.
        authored : object
            The source node to blame.

        Returns
        -------
        tuple[FieldProjection, TypeExpr]
            The projection and the field's type.

        Raises
        ------
        QiecDiagnosticError
            If the value is not a record, or neither its row nor a stated
            containment gives it the field.
        """
        if not isinstance(type_, RecordType):
            self._fail(
                authored,
                phrase(
                    f"field {label!r} is read from a value of type ",
                    mention_static(type_),
                    ", which is not a record",
                ),
                code="qiec-row",
                operand=type_,
            )
        field = type_.row.lookup(label)
        if field is None:
            field = _field_from_theory(label, type_.row, context.rows)
        if field is None:
            self._fail(
                authored,
                phrase(
                    "a record of type ",
                    mention_static(type_),
                    f" has no field {label!r}",
                ),
                code="qiec-row",
            )
        return FieldProjection(record=value, label=label, result_type=field), field

    def _lower_lambda(
        self: _Elaborator,
        authored: surface.LetExprLambda,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        expected: TypeExpr | None,
        name: str | None = None,
        parameter_type: TypeExpr | None = None,
    ) -> Lambda:
        """Lower a lambda used as a value.

        Parameters
        ----------
        authored : surface.LetExprLambda
            The lambda.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            The bindings it captures.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Its structural path.
        expected : TypeExpr or None
            The function type the position calls for, which gives the
            parameter its type.
        name : str or None
            The local name it was bound to, for its code's display name.
        parameter_type : TypeExpr or None
            The parameter's type when no function type is expected, as at an
            application, which leaves the result and row to the body.

        Returns
        -------
        Lambda
            The function. Its body is a call when the lambda's body calls a
            computation or applies a function, and returns the body's value
            otherwise.

        Raises
        ------
        QiecDiagnosticError
            If neither a function type nor the parameter's type is known,
            since the parameter's type is not written, or the body does not
            fit the expected type.
        """
        if not isinstance(expected, FunctionType) and parameter_type is None:
            parameter_type = self._inferred_parameter(authored, context)
        domain = (
            expected.parameter if isinstance(expected, FunctionType) else parameter_type
        )
        assert domain is not None
        parameter_name = authored.param
        body_syntax = authored.body
        if context.local_type(parameter_name) is not None:
            renamed = self._fresh_anf_name(parameter_name, context)
            body_syntax = substitute_let_expr(
                body_syntax,
                {
                    parameter_name: surface.LetExprVar(
                        name=renamed, line=authored.line, col=authored.col
                    )
                },
            )
            parameter_name = renamed
        parameter = Local(name=parameter_name, type=domain)
        inner = context.extend(parameter)
        statement: surface.QiecComputation
        if isinstance(body_syntax, surface.LetExprCall) and self._is_call(
            body_syntax, inner
        ):
            statement = surface.QiecCallComputation(
                callee=body_syntax.func,
                arguments=body_syntax.args,
                line=body_syntax.line,
                col=body_syntax.col,
            )
        else:
            statement = surface.QiecReturnComputation(
                value=body_syntax,
                line=int(getattr(body_syntax, "line", 0)),
                col=int(getattr(body_syntax, "col", 0)),
            )
        saved = self._expected_result
        self._expected_result = (
            expected.result if isinstance(expected, FunctionType) else None
        )
        try:
            body = self._lower_computation(
                statement, scope, inner, (*path, "body"), static_bindings
            )
        finally:
            self._expected_result = saved
        function_type = (
            expected
            if isinstance(expected, FunctionType)
            else self._synthesized_function_type(domain, body, inner, authored)
        )
        function = Lambda(
            code=ComputationId.owned(
                self.source.module_name, declaration_of(path), "function", *path
            ),
            name=name or self._fresh_anf_name("lambda", context),
            parameter=parameter,
            body=body,
            result_type=function_type,
            origin=self._origin(authored, path, "function"),
        )
        self._value_type(function, context, authored)
        return function

    def _inferred_parameter(
        self: _Elaborator,
        authored: surface.LetExprLambda | LetExprCaseValue,
        context: CheckContext,
    ) -> TypeExpr:
        """The parameter type of a function whose type nothing states.

        Parameters
        ----------
        authored : surface.LetExprLambda or LetExprCaseValue
            The function.
        context : CheckContext
            The bindings in scope, whose types inference reads.

        Returns
        -------
        TypeExpr
            The parameter type of the function's principal type.

        Raises
        ------
        QiecDiagnosticError
            If the principal type is polymorphic, so no single parameter
            type is determined, or inference cannot type the function.
        """
        try:
            scheme = principal_type(
                authored, {local.name: local.type for local in context.locals}
            )
        except InferenceError as error:
            self._fail(
                authored,
                "a function's parameter type is not written, so it needs a known "
                "function type: annotate it, `(x -> e : A -> B)`, or pass it where "
                f"a function type is expected ({error})",
                code="qiec-function",
            )
        if scheme.binders or not isinstance(scheme.type, FunctionType):
            self._fail(
                authored,
                f"the function has the polymorphic type `{scheme.render()}`; use it "
                "where a function type fixes its parameter, or annotate it",
                code="qiec-function",
            )
        return scheme.type.parameter

    def _synthesized_function_type(
        self: _Elaborator,
        parameter: TypeExpr,
        body: Computation,
        context: CheckContext,
        authored: object,
    ) -> FunctionType:
        """The type of a function whose parameter type alone was given.

        Parameters
        ----------
        parameter : TypeExpr
            The parameter type.
        body : Computation
            The lowered body.
        context : CheckContext
            The bindings in scope in the body, the parameter included.
        authored : object
            The source node to blame.

        Returns
        -------
        FunctionType
            The parameter type, and the body's result type and row.
        """
        try:
            inferred = infer_computation(body, self.registry, context)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(authored, error, fallback="qiec-function")
        return FunctionType(
            parameter=parameter, result=inferred.result, effects=inferred.effects
        )

    def _is_call(
        self: _Elaborator, authored: surface.LetExprCall, context: CheckContext
    ) -> bool:
        """Whether an expression calls a computation or applies a function.

        Parameters
        ----------
        authored : surface.LetExprCall
            The application.
        context : CheckContext
            Value bindings in scope.

        Returns
        -------
        bool
            True when its head names a computation or a function in scope.
        """
        if authored.arg_names:
            return False
        if self._function_value(authored.func, context) is not None:
            return True
        return (
            authored.func not in self._lambda_macros
            and self._value_computation(authored.func, context) is not None
        )

    def _computation_as_function(
        self: _Elaborator,
        authored: surface.LetExprVar,
        signature: ComputationSignature,
        context: CheckContext,
        path: tuple[str | int, ...],
        expected: TypeExpr | None,
    ) -> Lambda:
        """A named computation used as a function value.

        Parameters
        ----------
        authored : surface.LetExprVar
            The name.
        signature : ComputationSignature
            The computation's signature.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            The position's structural path.
        expected : TypeExpr or None
            The function type the position calls for, which fixes the
            static arguments of a polymorphic computation.

        Returns
        -------
        Lambda
            The function applying the computation to its parameter, whose
            fields are the computation's arguments when it takes several.

        Raises
        ------
        QiecDiagnosticError
            If the computation is polymorphic and the expected type does
            not determine its static arguments.
        """
        statics: tuple[StaticArgument, ...] = ()
        if signature.telescope:
            solved: dict[str, StaticArgument] = {}
            binders = frozenset(binder.name for binder in signature.telescope)
            generic = FunctionType(
                parameter=function_domain(signature.parameters),
                result=signature.result,
                effects=EMPTY_ROW,
            )
            if not isinstance(expected, FunctionType) or not (
                match_static(generic.parameter, expected.parameter, binders, solved)
                and match_static(generic.result, expected.result, binders, solved)
            ):
                self._fail(
                    authored,
                    f"computation {signature.name!r} is polymorphic; use it where a "
                    "function type fixes its static arguments",
                    code="qiec-function",
                )
            missing = [
                binder.name
                for binder in signature.telescope
                if binder.name not in solved
            ]
            if missing:
                self._fail(
                    authored,
                    f"the expected function type does not determine "
                    f"{', '.join(missing)} of computation {signature.name!r}",
                    code="qiec-function",
                )
            statics = tuple(solved[binder.name] for binder in signature.telescope)
        if self._generic_declaration(signature.name) is not None:
            signature = self._generic_instance(signature, statics, authored)
            statics = ()
        try:
            substitution = instantiate_telescope(signature.telescope, statics)
        except (TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(authored, error, fallback="qiec-function")
        parameters = tuple(
            substitute_type(parameter, substitution)
            for parameter in signature.parameters
        )
        result = substitute_type(signature.result, substitution)
        effects = signature.effects
        function_type = FunctionType(
            parameter=function_domain(parameters), result=result, effects=effects
        )
        argument = self._shared_local(
            f"{signature.name}_argument", function_type.parameter, context
        )
        if len(parameters) == 1:
            arguments: tuple[Value, ...] = (Var(local=argument),)
        else:
            arguments = tuple(
                Projection(
                    value=Var(local=argument), position=position, result_type=type_
                )
                for position, type_ in enumerate(parameters)
            )
        return Lambda(
            code=ComputationId.owned(
                self.source.module_name,
                declaration_of(path),
                "function",
                *path,
                signature.name,
            ),
            name=signature.name,
            parameter=argument,
            body=Call(
                callee=signature.id,
                name=signature.name,
                static_arguments=statics,
                arguments=arguments,
                result_type=result,
                effects=effects,
                origin=self._origin(authored, path, "call"),
            ),
            result_type=function_type,
            origin=self._origin(authored, path, "function"),
        )

    def _lower_application(
        self: _Elaborator,
        authored: surface.QiecCallComputation,
        function: Value,
        function_type: FunctionType,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> Computation:
        """Lower the application of a function value.

        Parameters
        ----------
        authored : surface.QiecCallComputation
            The application, written as a call.
        function : Value
            The function.
        function_type : FunctionType
            Its type.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Its structural path.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        Computation
            The application; several arguments make the tuple of a product
            parameter.

        Raises
        ------
        QiecDiagnosticError
            If static arguments are given, or the arguments do not fit the
            parameter type.
        """
        if authored.static_arguments:
            self._fail(
                authored,
                "a function value takes no static arguments",
                code="qiec-function",
            )
        parameter = function_type.parameter
        written = authored.arguments
        if len(written) == 1:
            expectations: tuple[TypeExpr, ...] = (parameter,)
        elif not written:
            expectations = ()
            if parameter != UNIT:
                self._fail(
                    authored,
                    phrase(
                        "function of type ",
                        mention_static(function_type),
                        " is applied to no argument",
                    ),
                    code="qiec-function",
                )
        else:
            components = product_components(parameter)
            if components is None or len(components) != len(written):
                self._fail(
                    authored,
                    phrase(
                        "function of type ",
                        mention_static(function_type),
                        f" is applied to {len(written)} arguments",
                    ),
                    code="qiec-function",
                )
            expectations = components
        values = tuple(
            self._lower_value(
                argument, scope, context, static_bindings, (*path, position), expected
            )
            for position, (argument, expected) in enumerate(
                zip(written, expectations, strict=True)
            )
        )
        if not values:
            argument: Value = LiteralValue(value=None, type=UNIT)
        elif len(values) == 1:
            argument = values[0]
        else:
            argument = TupleValue(items=values, result_type=parameter)
        return Apply(
            function=function,
            argument=argument,
            result_type=function_type.result,
            effects=function_type.effects,
            origin=self._origin(authored, path, "apply"),
        )

    def _lower_call_with_functions(
        self: _Elaborator,
        authored: surface.QiecCallComputation,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> Computation | None:
        """Lower a call this pass owns: of a function value, or with inferred rows.

        Parameters
        ----------
        authored : surface.QiecCallComputation
            The call.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Its structural path.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        Computation or None
            The application of a function in scope; or the call of a
            computation that takes function or row parameters, with its
            arguments checked against the parameter types and its row
            binders inferred when no static argument is written; or None
            for any other call.
        """
        target = self._function_value(authored.callee, context)
        if target is not None:
            return self._lower_application(
                authored, *target, scope, context, path, static_bindings
            )
        if authored.callee in self._case_macros or (
            authored.callee in self._lambda_macros
            and context.local_type(authored.callee) is None
        ):
            return self._lower_definition_application(
                authored, scope, context, path, static_bindings
            )
        signature = self._value_computation(authored.callee, context)
        if signature is None or not _takes_rows_or_functions(signature):
            return None
        statics: tuple[StaticArgument, ...]
        if authored.static_arguments or not signature.telescope:
            if len(authored.static_arguments) != len(signature.telescope):
                return None
            statics = tuple(
                self._lower_static_argument(argument, binder, scope, static_bindings)
                for argument, binder in zip(
                    authored.static_arguments, signature.telescope, strict=True
                )
            )
        else:
            statics = self._infer_row_statics(
                authored, signature, scope, context, path, static_bindings
            )
        if self._generic_declaration(signature.name) is not None:
            signature = self._generic_instance(signature, statics, authored)
            statics = ()
        try:
            substitution = instantiate_telescope(signature.telescope, statics)
        except (TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(authored, error, fallback="qiec-kind")
        if len(authored.arguments) != len(signature.parameters):
            self._fail(
                authored,
                phrase(
                    "call to ",
                    mention_name(signature.name, quoted=True),
                    f" supplies {len(authored.arguments)} argument(s); the "
                    f"declaration takes {len(signature.parameters)}",
                ),
                code="qiec-call-arity",
            )
        expectations = tuple(
            substitute_type(parameter, substitution)
            for parameter in signature.parameters
        )
        arguments = tuple(
            self._lower_value(
                argument, scope, context, static_bindings, (*path, position), expected
            )
            for position, (argument, expected) in enumerate(
                zip(authored.arguments, expectations, strict=True)
            )
        )
        actual = tuple(
            self._value_type(value, context, argument)
            for value, argument in zip(arguments, authored.arguments, strict=True)
        )
        for position, (expected, found) in enumerate(
            zip(expectations, actual, strict=True)
        ):
            try:
                substitute_row(
                    signature.effects,
                    substitution.with_(
                        effect_rows=match_function_rows((expected,), (found,))
                    ),
                )
            except ValueError:
                names = self.registry.instance_names
                self._fail(
                    authored.arguments[position],
                    phrase(
                        f"argument {position + 1} of {signature.name!r} is a "
                        "function with effects ",
                        *_arrow_rows(found, names),
                        ", which the parameter's ",
                        *_arrow_rows(expected, names),
                        " does not allow: an open row cannot take an instance it lacks",
                    ),
                    code="qiec-row",
                )
        try:
            substitution = substitution.with_(
                effect_rows=match_function_rows(expectations, actual)
            )
            effects = substitute_row(signature.effects, substitution)
        except ValueError as error:
            self._fail(
                authored,
                f"the function arguments of {signature.name!r} give its row "
                f"variables no common binding: {error}",
                code="qiec-row",
            )
        return Call(
            callee=signature.id,
            name=signature.name,
            static_arguments=statics,
            arguments=arguments,
            result_type=substitute_type(signature.result, substitution),
            effects=effects,
            origin=self._origin(authored, path, "call"),
        )

    def _lower_definition_application(
        self: _Elaborator,
        authored: surface.QiecCallComputation,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> Computation:
        """Apply a name a pure ``let`` bound to a lambda or a ``case``.

        The definition is elaborated at this use, at the type of the
        argument, and applied to it.

        Parameters
        ----------
        authored : surface.QiecCallComputation
            The application.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Its structural path.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        Computation
            The application of the elaborated function.
        """
        case = self._case_macros.get(authored.callee)
        definition = case or self._lambda_macros[authored.callee]
        try:
            scheme = principal_type(
                definition, {local.name: local.type for local in context.locals}
            )
        except InferenceError:
            scheme = None
        expectations: tuple[TypeExpr | None, ...] = (None,) * len(authored.arguments)
        if (
            scheme is not None
            and not scheme.binders
            and isinstance(scheme.type, FunctionType)
        ):
            parameter = scheme.type.parameter
            components = product_components(parameter)
            if len(authored.arguments) == 1:
                expectations = (parameter,)
            elif components is not None and len(components) == len(authored.arguments):
                expectations = components
        values = tuple(
            self._lower_value(
                argument, scope, context, static_bindings, (*path, position), expected
            )
            for position, (argument, expected) in enumerate(
                zip(authored.arguments, expectations, strict=True)
            )
        )
        types = tuple(
            self._value_type(value, context, argument)
            for value, argument in zip(values, authored.arguments, strict=True)
        )
        domain = function_domain(types)
        function: Lambda = (
            self._lower_case_value(
                case, scope, context, static_bindings, (*path, "function"), None, domain
            )
            if case is not None
            else self._lower_lambda(
                self._lambda_macros[authored.callee],
                scope,
                context,
                static_bindings,
                (*path, "function"),
                None,
                authored.callee,
                domain,
            )
        )
        function_type = cast(FunctionType, function.result_type)
        if not values:
            argument: Value = LiteralValue(value=None, type=UNIT)
        elif len(values) == 1:
            argument = values[0]
        else:
            argument = TupleValue(items=values, result_type=domain)
        return Apply(
            function=function,
            argument=argument,
            result_type=function_type.result,
            effects=function_type.effects,
            origin=self._origin(authored, path, "apply"),
        )

    def _infer_row_statics(
        self: _Elaborator,
        authored: surface.QiecCallComputation,
        signature: ComputationSignature,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> tuple[StaticArgument, ...]:
        """Solve a call's omitted static arguments from its arguments.

        Each argument's type is matched against its parameter's declared
        type; a combination predicate whose two parts are solved then
        determines its result.

        Parameters
        ----------
        authored : surface.QiecCallComputation
            The call, which writes no static argument.
        signature : ComputationSignature
            The callee.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Its structural path.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        tuple[StaticArgument, ...]
            One argument per binder, in telescope order.

        Raises
        ------
        QiecDiagnosticError
            If an argument does not match its parameter's shape, or a
            binder is left unsolved.
        """
        binders = frozenset(binder.name for binder in signature.telescope)
        solved: dict[str, StaticArgument] = {}
        # An injection has every variant type with its alternative, so it
        # is matched last, and only for binders no other argument fixes.
        ordered = sorted(
            enumerate(zip(authored.arguments, signature.parameters, strict=False)),
            key=lambda item: isinstance(item[1][0], LetExprInjection),
        )
        for position, (argument, declared) in ordered:
            if isinstance(argument, surface.LetExprLambda | LetExprCaseValue):
                continue
            if isinstance(argument, LetExprInjection) and _solved_type(
                declared, binders, solved
            ):
                continue
            # a parameter of a closed record type that mentions no binder is
            # known before the binders are solved, so a record value written
            # there is completed with the defaults of its type
            ground = (
                declared
                if isinstance(declared, RecordType)
                and declared.row.closed
                and _solved_type(declared, binders, {})
                else _required_record(declared, signature.predicates, binders)
            )
            value = self._lower_value(
                argument, scope, context, static_bindings, (*path, position), ground
            )
            actual = self._value_type(value, context, argument)
            if not match_static(declared, actual, binders, solved):
                self._fail(
                    argument,
                    phrase(
                        f"argument {position + 1} of {signature.name!r} has type ",
                        mention_static(actual),
                        ", which does not have the shape of ",
                        mention_static(declared),
                        *permuted_axes_note(actual, declared),
                    ),
                    code="qiec-call",
                )
        for predicate in signature.predicates:
            if not isinstance(predicate, RowCombination):
                continue
            result_tail = predicate.result.tail
            if (
                result_tail is None
                or result_tail.name in solved
                or predicate.result.fields
            ):
                continue
            parts = []
            for part in (predicate.left, predicate.right):
                row = _solved_row(part, solved)
                if row is None:
                    break
                parts.append(row)
            else:
                combined = concatenated(parts[0], parts[1], context.rows)
                if combined is None:
                    shared = overlapping_labels(parts[0], parts[1])
                    self._fail(
                        authored,
                        f"call to {signature.name!r} combines rows that both have "
                        f"the label(s) {', '.join(shared)}",
                        code="qiec-row-overlap",
                    )
                solved[result_tail.name] = combined
        missing = [
            binder.name for binder in signature.telescope if binder.name not in solved
        ]
        if missing:
            self._fail(
                authored,
                f"call to {signature.name!r} leaves {', '.join(missing)} undetermined; "
                "write its static arguments",
                code="qiec-ambiguous",
            )
        return tuple(solved[binder.name] for binder in signature.telescope)

    def _fresh_anf_name(self: _Elaborator, stem: str, context: CheckContext) -> str:
        """A name for a generated binding, unused in scope and in the source.

        Parameters
        ----------
        stem : str
            What the binding holds.
        context : CheckContext
            Value bindings in scope.

        Returns
        -------
        str
            ``__<stem>_<n>`` for the next free ``n``.
        """
        occupied = {local.name for local in context.locals}
        while True:
            self._anf_serial += 1
            name = f"__{stem}_{self._anf_serial}"
            if name not in occupied and name not in self._authored_names:
                return name

    # -----------------------------------------------------------------
    # values
    # -----------------------------------------------------------------

    @in_own_module
    def _lower_value(
        self: _Elaborator,
        authored: surface.QiecValue,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None = None,
        path: tuple[str | int, ...] = (),
        expected: TypeExpr | None = None,
    ) -> Value:
        """Lower a value, owning the forms this pass adds.

        Parameters
        ----------
        authored : surface.QiecValue
            The authored value.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the position.
        expected : TypeExpr or None
            The type the position calls for, when known.

        Returns
        -------
        Value
            The lowered value; a variant where a wider variant is expected
            is embedded into it.
        """
        static_bindings = self._with_instance(static_bindings)
        arrow = self._arrow_operation(authored, context)
        if arrow is not None:
            return self._lower_arrow_operation(
                authored, arrow, scope, context, static_bindings, path
            )
        lowered = self._lower_row_value(
            authored, scope, context, static_bindings, path, expected
        )
        if lowered is None:
            lowered = self._lower_value_head(
                authored, scope, context, static_bindings, path, expected
            )
        if isinstance(expected, VariantType):
            actual = infer_value(lowered, self.registry, context)
            if (
                isinstance(actual, VariantType)
                and not context.converts(actual, expected)
                and context.entails_row(
                    RowContainment(smaller=actual.row, larger=expected.row)
                )
            ):
                return VariantEmbed(variant=lowered, result_type=expected)
        if isinstance(expected, RecordType) and expected.row.closed:
            return self._completed_record(lowered, expected, context, authored)
        return lowered

    def _completed_record(
        self: _Elaborator,
        lowered: Value,
        expected: RecordType,
        context: CheckContext,
        authored: object,
    ) -> Value:
        """Complete a record that omits fields its expected type defaults.

        Parameters
        ----------
        lowered : Value
            The lowered value.
        expected : RecordType
            The closed record type the position calls for.
        context : CheckContext
            Value bindings in scope.
        authored : object
            The source node to blame.

        Returns
        -------
        Value
            The value itself, unless it is a closed record whose fields are
            some of the expected type's, at their types, and every field it
            omits has a default; then the record completed with the
            defaults.

        Raises
        ------
        QiecDiagnosticError
            If declarations naming the type give different defaults.
        """
        actual = infer_value(lowered, self.registry, context)
        if (
            not isinstance(actual, RecordType)
            or actual == expected
            or not actual.row.closed
            or any(
                expected.row.lookup(field.label) != field.type
                for field in actual.row.fields
            )
        ):
            return lowered
        defaults = self._defaults_at(expected, authored)
        if defaults is None:
            return lowered
        omitted = set(expected.row.labels) - set(actual.row.labels)
        if not omitted <= {field.label for field in defaults.fields}:
            return lowered
        return RecordDefaults(record=lowered, defaults=defaults, result_type=expected)

    def _lower_row_value(
        self: _Elaborator,
        authored: surface.QiecValue,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        expected: TypeExpr | None,
    ) -> Value | None:
        """Lower a record, variant, or function value, or a field read.

        Parameters
        ----------
        authored : surface.QiecValue
            The authored value.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the position.
        expected : TypeExpr or None
            The type the position calls for, when known.

        Returns
        -------
        Value or None
            The value, or None for a form this pass does not own.

        Raises
        ------
        QiecDiagnosticError
            If a record repeats a label or extends one with a label it has,
            a concatenation's rows overlap, a restriction names a label the
            record lacks, a case function has no expected type or misses or
            repeats an alternative, or a function is applied where no
            computation can run it.
        """
        if isinstance(authored, LetExprRecord):
            return self._lower_record(
                authored, scope, context, static_bindings, path, expected
            )
        if isinstance(authored, LetExprProjection):
            record = self._lower_value(
                authored.record, scope, context, static_bindings, (*path, "record")
            )
            record_type = self._value_type(record, context, authored.record)
            projection, field = self._project(
                record, record_type, authored.label, context, authored
            )
            if isinstance(record, RecordValue):
                # A field of a record written in place is that field's value.
                for item in record.fields:
                    if item.label == authored.label:
                        return item.value
            if isinstance(record, LetValue) and isinstance(record.body, RecordValue):
                # A field of a record written in place is that field's
                # value, under the bindings the record reads.
                for item in record.body.fields:
                    if item.label == authored.label:
                        return LetValue(
                            bindings=record.bindings, body=item.value, result_type=field
                        )
            return projection
        if isinstance(authored, LetExprInjection):
            return self._lower_injection(
                authored, scope, context, static_bindings, path, expected
            )
        if isinstance(authored, LetExprCaseValue):
            return self._lower_case_value(
                authored, scope, context, static_bindings, path, expected
            )
        if isinstance(authored, surface.LetExprLambda):
            return self._lower_lambda(
                authored, scope, context, static_bindings, path, expected
            )
        if isinstance(authored, surface.LetExprBinOp) and authored.op in ("++", "\\"):
            return self._lower_row_operator(
                authored, scope, context, static_bindings, path, expected
            )
        if isinstance(authored, surface.LetExprVar):
            macro = self._lambda_macros.get(authored.name)
            if macro is not None:
                _, definition_depth = self._lambda_macro_scopes[id(macro)]
                if not any(
                    local.name == authored.name
                    for local in context.locals[definition_depth:]
                ):
                    return self._lower_lambda(
                        macro,
                        scope,
                        context,
                        static_bindings,
                        path,
                        expected,
                        authored.name,
                    )
            if authored.name in self._case_macros:
                return self._lower_case_value(
                    self._case_macros[authored.name],
                    scope,
                    context,
                    static_bindings,
                    path,
                    expected,
                )
            # A name that is exactly a computation's names it, dotted or not:
            # a generated member (`Term.eq`) or an imported declaration
            # (`lib.data:sort`, whose module path has dots of its own),
            # unless a constructor has the name (`value_reading`).
            signature = self._value_computation(authored.name, context)
            if signature is not None:
                return self._computation_as_function(
                    authored, signature, context, path, expected
                )
            if "." in authored.name:
                member = self._member_value(authored.name, context)
                return None if member is None else member[0]
            return None
        if isinstance(authored, surface.LetExprCall):
            if self._function_value(authored.func, context) is not None:
                self._fail(
                    authored,
                    f"`{authored.func}` is a function applied where no computation "
                    "runs, such as inside `factor`; bind its result with `<-` first",
                    code="qiec-function",
                )
        return None

    def _lower_record(
        self: _Elaborator,
        authored: LetExprRecord,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        expected: TypeExpr | None,
    ) -> Value:
        """Lower a record, or the extension of one by further fields.

        Parameters
        ----------
        authored : LetExprRecord
            The record expression.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the position.
        expected : TypeExpr or None
            The record type the position calls for, when known, which
            gives each field its expected type.

        Returns
        -------
        Value
            The record, or the concatenation of the new fields and the
            extended record.

        Raises
        ------
        QiecDiagnosticError
            If a label repeats, or the extended record already has one.
        """
        labels = [field.label for field in authored.fields]
        repeated = sorted({label for label in labels if labels.count(label) > 1})
        if repeated:
            self._fail(
                authored,
                f"a record repeats the field(s) {', '.join(repeated)}",
                code="qiec-row",
            )
        hints = expected.row if isinstance(expected, RecordType) else None
        fields = tuple(
            RecordFieldValue(
                label=field.label,
                value=self._lower_value(
                    field.value,
                    scope,
                    context,
                    static_bindings,
                    (*path, field.label),
                    None if hints is None else hints.lookup(field.label),
                ),
            )
            for field in authored.fields
        )
        types = tuple(
            (field.label, self._value_type(field.value, context, authored))
            for field in fields
        )
        record = RecordValue(
            fields=fields,
            result_type=RecordType(
                row=TypeRow(
                    fields=tuple(
                        RowField(label=label, type=type_) for label, type_ in types
                    )
                )
            ),
        )
        if authored.base is None:
            return record
        base = self._lower_value(
            authored.base, scope, context, static_bindings, (*path, "base")
        )
        base_type = self._value_type(base, context, authored.base)
        if not isinstance(base_type, RecordType):
            self._fail(
                authored.base,
                phrase(
                    "`with` extends a record, not a value of type ",
                    mention_static(base_type),
                ),
                code="qiec-row",
            )
        added = cast(RecordType, record.result_type).row
        shared = overlapping_labels(added, base_type.row)
        if shared:
            self._fail(
                authored,
                f"the extended record already has the field(s) {', '.join(shared)}; "
                f"remove them first with `\\`",
                code="qiec-row-overlap",
            )
        combined = concatenated(added, base_type.row, context.rows)
        if combined is None:
            self._fail(
                authored,
                f"{render_type_row(added)} cannot extend {render_type_row(base_type.row)}: "
                "its tail is not known to lack the new fields",
                code="qiec-row",
            )
        return RecordConcat(
            left=record, right=base, result_type=RecordType(row=combined)
        )

    def _lower_injection(
        self: _Elaborator,
        authored: LetExprInjection,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        expected: TypeExpr | None,
    ) -> Value:
        """Lower an injection into one alternative of a variant.

        Parameters
        ----------
        authored : LetExprInjection
            The injection.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the position.
        expected : TypeExpr or None
            The variant type the position calls for, when known.

        Returns
        -------
        Value
            The injection at the expected variant type when one is given,
            else at the variant type of the one alternative.

        Raises
        ------
        QiecDiagnosticError
            If the expected variant type has no such alternative.
        """
        hint = (
            expected.row.lookup(authored.label)
            if isinstance(expected, VariantType)
            else None
        )
        if isinstance(expected, VariantType) and hint is None and expected.row.closed:
            self._fail(
                authored,
                phrase(
                    "the variant type ",
                    mention_static(expected),
                    f" has no alternative {authored.label!r}",
                ),
                code="qiec-row",
            )
        payload = (
            LiteralValue(value=None, type=UNIT)
            if authored.payload is None
            else self._lower_value(
                authored.payload,
                scope,
                context,
                static_bindings,
                (*path, "payload"),
                hint,
            )
        )
        payload_type = self._value_type(payload, context, authored)
        target = (
            expected
            if isinstance(expected, VariantType)
            else VariantType(
                row=TypeRow(fields=(RowField(label=authored.label, type=payload_type),))
            )
        )
        return VariantInjection(
            label=authored.label, payload=payload, result_type=target
        )

    def _lower_case_value(
        self: _Elaborator,
        authored: LetExprCaseValue,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        expected: TypeExpr | None,
        parameter_type: TypeExpr | None = None,
    ) -> Lambda:
        """Lower a first-class case to a function on a variant.

        Parameters
        ----------
        authored : LetExprCaseValue
            The case function.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            The bindings its branches capture.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the position.
        expected : TypeExpr or None
            The function type the position calls for, whose parameter is the
            variant type the branches cover.
        parameter_type : TypeExpr or None
            The variant type when no function type is expected, as at an
            application, which leaves the result to the branches.

        Returns
        -------
        Lambda
            The function, whose body is a variant case on its parameter.

        Raises
        ------
        QiecDiagnosticError
            If no variant type is known, or the branches miss or repeat an
            alternative of it.
        """
        variant = (
            expected.parameter if isinstance(expected, FunctionType) else parameter_type
        )
        if variant is None:
            variant = self._inferred_parameter(authored, context)
        if isinstance(variant, TypeApplication) and sum_summands(variant) is not None:
            return self._lower_sum_case_value(
                authored, variant, scope, context, static_bindings, path, expected
            )
        if not isinstance(variant, VariantType):
            self._fail(
                authored,
                "a `case` function needs a known type `<...> -> T`; annotate it or "
                "use it where such a type is expected",
                code="qiec-function",
            )
        labels = [branch.label for branch in authored.branches]
        repeated = sorted({label for label in labels if labels.count(label) > 1})
        if repeated:
            self._fail(
                authored,
                f"a `case` function repeats the alternative(s) {', '.join(repeated)}",
                code="qiec-coverage",
            )
        missing = [label for label in variant.row.labels if label not in labels]
        if missing or not variant.row.closed:
            self._fail(
                authored,
                phrase(
                    "a `case` function on ",
                    mention_static(variant),
                    " misses "
                    f"{', '.join(missing) or 'the alternatives of its row variable'}",
                ),
                code="qiec-coverage",
            )
        parameter = Local(name=self._fresh_anf_name("variant", context), type=variant)
        inner = context.extend(parameter)
        branches: list[VariantBranch] = []
        saved = self._expected_result
        self._expected_result = (
            expected.result if isinstance(expected, FunctionType) else None
        )
        try:
            for position, branch in enumerate(authored.branches):
                payload = variant.row.lookup(branch.label)
                if payload is None or branch.positions:
                    self._fail(
                        branch,
                        phrase(
                            mention_static(variant),
                            f" has no alternative {_branch_name(branch)!r}",
                        ),
                        code="qiec-coverage",
                    )
                binder, body = self._case_branch(
                    branch, payload, inner, scope, static_bindings, path, position
                )
                branches.append(
                    VariantBranch(label=branch.label, binder=binder, body=body)
                )
        finally:
            self._expected_result = saved
        result_type = (
            expected.result
            if isinstance(expected, FunctionType)
            else self._branch_result(branches, inner, authored)
        )
        body = VariantCase(
            scrutinee=Var(local=parameter),
            branches=tuple(branches),
            result_type=result_type,
        )
        function = Lambda(
            code=ComputationId.owned(
                self.source.module_name, declaration_of(path), "function", *path
            ),
            name=self._fresh_anf_name("case", context),
            parameter=parameter,
            body=body,
            result_type=expected
            if isinstance(expected, FunctionType)
            else self._synthesized_function_type(variant, body, inner, authored),
            origin=self._origin(authored, path, "function"),
        )
        self._value_type(function, context, authored)
        return function

    def _case_branch(
        self: _Elaborator,
        branch: LetExprCaseBranch,
        payload: TypeExpr,
        inner: CheckContext,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        position: int,
    ) -> tuple[Local, Computation]:
        """Lower one branch of a ``case`` function to its binder and body.

        Parameters
        ----------
        branch : LetExprCaseBranch
            The branch.
        payload : TypeExpr
            The type of what the branch binds.
        inner : CheckContext
            The bindings in scope, the function's parameter among them.
        scope : Telescope
            Static binders in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the function.
        position : int
            The branch's place among the written branches.

        Returns
        -------
        tuple[Local, Computation]
            The local the payload is bound to, renamed apart from the
            bindings in scope, and the branch's body.
        """
        if branch.binder is None:
            binder_name = self._fresh_anf_name(_branch_stem(branch), inner)
            body_syntax = branch.body
        elif inner.local_type(branch.binder) is not None:
            binder_name = self._fresh_anf_name(branch.binder, inner)
            body_syntax = substitute_let_expr(
                branch.body,
                {
                    branch.binder: surface.LetExprVar(
                        name=binder_name, line=branch.line, col=branch.col
                    )
                },
            )
        else:
            binder_name = branch.binder
            body_syntax = branch.body
        binder = Local(name=binder_name, type=payload)
        branch_context = inner.extend(binder)
        statement: surface.QiecComputation
        if isinstance(body_syntax, surface.LetExprCall) and self._is_call(
            body_syntax, branch_context
        ):
            statement = surface.QiecCallComputation(
                callee=body_syntax.func,
                arguments=body_syntax.args,
                line=body_syntax.line,
                col=body_syntax.col,
            )
        else:
            statement = surface.QiecReturnComputation(
                value=body_syntax,
                line=int(getattr(body_syntax, "line", 0)),
                col=int(getattr(body_syntax, "col", 0)),
            )
        body = self._lower_computation(
            statement,
            scope,
            branch_context,
            (*path, "branches", position),
            static_bindings,
        )
        return binder, body

    def _lower_sum_case_value(
        self: _Elaborator,
        authored: LetExprCaseValue,
        sum_: TypeApplication,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        expected: TypeExpr | None,
    ) -> Lambda:
        """Lower a first-class case on a positional sum, one branch per summand.

        Parameters
        ----------
        authored : LetExprCaseValue
            The case function, whose branches are ``inj[k](x) => e``.
        sum_ : TypeApplication
            The sum its branches cover.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            The bindings its branches capture.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the position.
        expected : TypeExpr or None
            The function type the position calls for, if any.

        Returns
        -------
        Lambda
            The function, whose body is a sum case on its parameter.

        Raises
        ------
        QiecDiagnosticError
            If a branch is not an injection at one position of the sum, or
            the branches miss or repeat a summand.
        """
        summands = tuple(cast(TypeExpr, item) for item in sum_summands(sum_) or ())
        chosen: dict[int, LetExprCaseBranch] = {}
        for branch in authored.branches:
            if branch.label != "inj" or len(branch.positions) != 1:
                self._fail(
                    branch,
                    phrase(
                        "a `case` function on ",
                        mention_static(sum_),
                        " has a branch "
                        f"`inj[k](x) => ...` for each summand k, 0 to "
                        f"{len(summands) - 1}, not {_branch_name(branch)!r}",
                    ),
                    code="qiec-coverage",
                )
            (position,) = branch.positions
            if not 0 <= position < len(summands):
                self._fail(
                    branch,
                    phrase(
                        mention_static(sum_),
                        " has summands at positions 0 to "
                        f"{len(summands) - 1}, not {position}",
                    ),
                    code="qiec-coverage",
                )
            if position in chosen:
                self._fail(
                    branch,
                    f"a `case` function repeats the summand inj[{position}]",
                    code="qiec-coverage",
                )
            chosen[position] = branch
        missing = [
            f"inj[{position}]"
            for position in range(len(summands))
            if position not in chosen
        ]
        if missing:
            self._fail(
                authored,
                phrase(
                    "a `case` function on ",
                    mention_static(sum_),
                    f" misses {', '.join(missing)}",
                ),
                code="qiec-coverage",
            )
        parameter = Local(name=self._fresh_anf_name("element", context), type=sum_)
        inner = context.extend(parameter)
        branches: list[SumBranch] = []
        saved = self._expected_result
        self._expected_result = (
            expected.result if isinstance(expected, FunctionType) else None
        )
        try:
            for position, summand in enumerate(summands):
                binder, body = self._case_branch(
                    chosen[position],
                    summand,
                    inner,
                    scope,
                    static_bindings,
                    path,
                    authored.branches.index(chosen[position]),
                )
                branches.append(SumBranch(binder=binder, body=body))
        finally:
            self._expected_result = saved
        result_type = (
            expected.result
            if isinstance(expected, FunctionType)
            else self._branch_result(branches, inner, authored)
        )
        body = SumCase(
            scrutinee=Var(local=parameter),
            branches=tuple(branches),
            result_type=result_type,
        )
        function = Lambda(
            code=ComputationId.owned(
                self.source.module_name, declaration_of(path), "function", *path
            ),
            name=self._fresh_anf_name("case", context),
            parameter=parameter,
            body=body,
            result_type=expected
            if isinstance(expected, FunctionType)
            else self._synthesized_function_type(sum_, body, inner, authored),
            origin=self._origin(authored, path, "function"),
        )
        self._value_type(function, context, authored)
        return function

    def _branch_result(
        self: _Elaborator,
        branches: list[VariantBranch] | list[SumBranch],
        context: CheckContext,
        authored: object,
    ) -> TypeExpr:
        """The type the first branch of a variant or sum case returns.

        Parameters
        ----------
        branches : list[VariantBranch] or list[SumBranch]
            The lowered branches.
        context : CheckContext
            The bindings in scope around the case.
        authored : object
            The source node to blame.

        Returns
        -------
        TypeExpr
            The first branch's result type, which the checker requires of
            every branch.
        """
        first = branches[0]
        try:
            return infer_computation(
                first.body, self.registry, context.extend(first.binder)
            ).result
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(authored, error, fallback="qiec-function")

    def _lower_row_operator(
        self: _Elaborator,
        authored: surface.LetExprBinOp,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        expected: TypeExpr | None,
    ) -> Value:
        """Lower a concatenation ``x ++ y`` or a restriction ``x \\ l``.

        Concatenation joins two records with disjoint rows, or two case
        functions on disjoint variant rows with one result type.

        Parameters
        ----------
        authored : surface.LetExprBinOp
            The operation.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the position.
        expected : TypeExpr or None
            The type the position calls for, when known.

        Returns
        -------
        Value
            A record concatenation or restriction, or the function that
            splits a variant between two case functions.

        Raises
        ------
        QiecDiagnosticError
            If the operands are not records or variant functions, their rows
            overlap, or a restricted label is not in the record.
        """
        left = self._lower_value(
            authored.left,
            scope,
            context,
            static_bindings,
            (*path, "left"),
        )
        left_type = self._value_type(left, context, authored.left)
        if authored.op == "\\":
            if not isinstance(authored.right, surface.LetExprVar) or "." in (
                authored.right.name
            ):
                self._fail(
                    authored.right,
                    "`\\` removes a field written as a bare label, as in `x \\ weight`",
                    code="qiec-row",
                )
            if not isinstance(left_type, RecordType):
                self._fail(
                    authored.left,
                    phrase(
                        "`\\` removes a field from a record, not from a value of type ",
                        mention_static(left_type),
                    ),
                    code="qiec-row",
                )
            label = authored.right.name
            remaining = _restricted(left_type.row, label, context.rows)
            if remaining is None:
                self._fail(
                    authored,
                    phrase(
                        "a record of type ",
                        mention_static(left_type),
                        f" has no field {label!r}",
                    ),
                    code="qiec-row",
                )
            return RecordRestriction(record=left, result_type=RecordType(row=remaining))
        if isinstance(left_type, RecordType):
            right = self._lower_value(
                authored.right, scope, context, static_bindings, (*path, "right")
            )
            right_type = self._value_type(right, context, authored.right)
            if not isinstance(right_type, RecordType):
                self._fail(
                    authored.right,
                    phrase(
                        "`++` joins two records, but the right operand has type ",
                        mention_static(right_type),
                    ),
                    code="qiec-row",
                )
            combined = self._combined(left_type.row, right_type.row, context, authored)
            return RecordConcat(
                left=left, right=right, result_type=RecordType(row=combined)
            )
        if isinstance(left_type, FunctionType) and isinstance(
            left_type.parameter, VariantType
        ):
            if isinstance(authored.right, LetExprCaseValue):
                written = {branch.label for branch in authored.right.branches}
                shared = sorted(written & set(left_type.parameter.row.labels))
                if shared:
                    self._fail(
                        authored,
                        f"`++` combines case functions that both have the "
                        f"alternative(s) {', '.join(shared)}",
                        code="qiec-row-overlap",
                    )
            remainder = (
                _remainder(expected.parameter, left_type.parameter)
                if isinstance(expected, FunctionType)
                and isinstance(expected.parameter, VariantType)
                else None
            )
            right = self._lower_value(
                authored.right,
                scope,
                context,
                static_bindings,
                (*path, "right"),
                None
                if remainder is None
                else FunctionType(
                    parameter=remainder,
                    result=left_type.result,
                    effects=cast(FunctionType, expected).effects,
                ),
            )
            right_type = self._value_type(right, context, authored.right)
            if not isinstance(right_type, FunctionType) or not isinstance(
                right_type.parameter, VariantType
            ):
                self._fail(
                    authored.right,
                    phrase(
                        "`++` joins two case functions, but the right operand has type ",
                        mention_static(right_type),
                    ),
                    code="qiec-row",
                )
            if not context.converts(right_type.result, left_type.result):
                self._fail(
                    authored,
                    phrase(
                        "`++` joins case functions returning ",
                        mention_static(left_type.result),
                        " and ",
                        mention_static(right_type.result),
                        "; both must agree",
                    ),
                    code="qiec-function",
                )
            combined = self._combined(
                left_type.parameter.row, right_type.parameter.row, context, authored
            )
            return self._split_function(
                left,
                left_type,
                right,
                right_type,
                combined,
                context,
                path,
                authored,
                expected,
            )
        self._fail(
            authored.left,
            phrase(
                "`++` joins records or case functions, not a value of type ",
                mention_static(left_type),
            ),
            code="qiec-row",
        )

    def _combined(
        self: _Elaborator,
        left: TypeRow,
        right: TypeRow,
        context: CheckContext,
        authored: object,
    ) -> TypeRow:
        """The row two disjoint rows combine into.

        Parameters
        ----------
        left : TypeRow
            The first row.
        right : TypeRow
            The second row.
        context : CheckContext
            Bindings and row predicates in scope.
        authored : object
            The source node to blame.

        Returns
        -------
        TypeRow
            The combined row.

        Raises
        ------
        QiecDiagnosticError
            If the rows both name a label, or two open rows have no stated
            combination.
        """
        shared = overlapping_labels(left, right)
        if shared:
            self._fail(
                authored,
                f"`++` combines rows that both have the label(s) {', '.join(shared)}: "
                f"{render_type_row(left)} and {render_type_row(right)}",
                code="qiec-row-overlap",
            )
        combined = concatenated(left, right, context.rows)
        if combined is None:
            self._fail(
                authored,
                f"`++` cannot combine {render_type_row(left)} and {render_type_row(right)}: "
                "state the combination as a predicate, `r ++ s ~ t`",
                code="qiec-row",
            )
        return combined

    def _split_function(
        self: _Elaborator,
        left: Value,
        left_type: FunctionType,
        right: Value,
        right_type: FunctionType,
        combined: TypeRow,
        context: CheckContext,
        path: tuple[str | int, ...],
        authored: surface.LetExprBinOp,
        expected: TypeExpr | None,
    ) -> Lambda:
        """The case function on a combined row that splits between two.

        Parameters
        ----------
        left : Value
            The function on the left part.
        left_type : FunctionType
            Its type.
        right : Value
            The function on the right part.
        right_type : FunctionType
            Its type.
        combined : TypeRow
            The combined row.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path of the position.
        authored : surface.LetExprBinOp
            The concatenation, for provenance.
        expected : TypeExpr or None
            The type the position calls for, whose row the result takes
            when it is a function type of the same shape.

        Returns
        -------
        Lambda
            The function: it splits its variant into the two parts and
            applies the matching function.
        """
        effects = left_type.effects.union(right_type.effects)
        result_type = FunctionType(
            parameter=VariantType(row=combined),
            result=left_type.result,
            effects=effects,
        )
        if (
            isinstance(expected, FunctionType)
            and context.converts(expected.parameter, result_type.parameter)
            and context.converts(expected.result, result_type.result)
        ):
            result_type = expected
        parameter = Local(
            name=self._fresh_anf_name("variant", context), type=result_type.parameter
        )
        inner = context.extend(parameter)
        left_part = Local(
            name=self._fresh_anf_name("left", inner), type=left_type.parameter
        )
        right_part = Local(
            name=self._fresh_anf_name("right", inner.extend(left_part)),
            type=right_type.parameter,
        )

        def apply(
            function: Value, type_: FunctionType, part: Local, side: str
        ) -> Apply:
            return Apply(
                function=function,
                argument=Var(local=part),
                result_type=type_.result,
                effects=type_.effects,
                origin=self._origin(authored, (*path, side), "apply"),
            )

        return Lambda(
            code=ComputationId.owned(
                self.source.module_name, declaration_of(path), "function", *path
            ),
            name=self._fresh_anf_name("cases", context),
            parameter=parameter,
            body=VariantSplit(
                scrutinee=Var(local=parameter),
                left=VariantRest(
                    binder=left_part, body=apply(left, left_type, left_part, "left")
                ),
                right=VariantRest(
                    binder=right_part,
                    body=apply(right, right_type, right_part, "right"),
                ),
                result_type=left_type.result,
            ),
            result_type=result_type,
            origin=self._origin(authored, path, "function"),
        )


class _NormalForm:
    """One statement's A-normal form desugaring.

    Applications of function values in the statement's expressions are
    bound, in evaluation order, to fresh names, and collection operations
    that apply functions are expanded at their extent.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, for name resolution and types.
    scope : Telescope
        Static binders in scope.
    context : CheckContext
        Value bindings in scope, extended with each binding made.
    path : tuple[str | int, ...]
        The statement's structural path.
    static_bindings : Mapping[str, StaticArgument] or None
        Bindings from an enclosing case refinement.
    """

    def __init__(
        self,
        elaborator: _Elaborator,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> None:
        self.elaborator = elaborator
        self.scope = scope
        self.context = context
        self.path = path
        self.static_bindings = static_bindings
        self.hoisted: list[_Hoisted] = []

    def statement(self, authored: surface.QiecComputation) -> surface.QiecComputation:
        """Normalize the arguments of a call, request, or resumption.

        Parameters
        ----------
        authored : surface.QiecComputation
            The inline computation.

        Returns
        -------
        surface.QiecComputation
            It with each argument normalized.
        """
        if isinstance(authored, surface.QiecCallComputation):
            if authored.callee == "traverse" or (
                authored.callee in ("fold", "scan")
                and authored.callee not in self.elaborator.computation_signatures
                and self.context.local_type(authored.callee) is None
            ):
                return authored
            return authored.with_(
                arguments=tuple(self.expression(item) for item in authored.arguments)
            )
        if isinstance(authored, surface.QiecPerformComputation):
            request = authored.request
            return authored.with_(
                request=request.with_(
                    arguments=tuple(self.expression(item) for item in request.arguments)
                )
            )
        if isinstance(authored, surface.QiecResumeComputation):
            if authored.value is None:
                return authored
            return authored.with_(value=self.expression(authored.value))
        return authored

    def expression(self, authored: surface.LetExprNode) -> surface.LetExprNode:
        """Normalize one expression.

        Parameters
        ----------
        authored : surface.LetExprNode
            The expression.

        Returns
        -------
        surface.LetExprNode
            The expression with each application of a function value
            replaced by the name its result is bound to, or the expression
            itself when it applies none.
        """
        if not self._applies(authored, frozenset()):
            return authored
        return self._rewrite(authored)

    def _function_type(self, name: str, bound: frozenset[str]) -> FunctionType | None:
        """The type of a function value a name refers to, if it is one.

        Parameters
        ----------
        name : str
            The name.
        bound : frozenset[str]
            Names an enclosing lambda binds, which shadow the context.

        Returns
        -------
        FunctionType or None
            Its function type.
        """
        if name.split(".")[0] in bound:
            return None
        found = self.elaborator._function_value(name, self.context)
        return None if found is None else found[1]

    def _named_function(
        self, name: str, bound: frozenset[str]
    ) -> ComputationSignature | None:
        """The computation a name in a function position refers to, if any.

        Parameters
        ----------
        name : str
            The name.
        bound : frozenset[str]
            Names an enclosing lambda binds, which shadow the module.

        Returns
        -------
        ComputationSignature or None
            The signature of the named computation when the name is not
            a local and the computation takes no static arguments; None
            otherwise.
        """
        head = name.split(".")[0]
        if head in bound or self.context.local_type(head) is not None:
            return None
        signature = self.elaborator._value_computation(name, self.context)
        if signature is None or signature.telescope:
            return None
        return signature

    def _computation_call(
        self,
        authored: surface.LetExprCall | surface.QiecConstructorValue,
        bound: frozenset[str],
    ) -> surface.QiecCallComputation | None:
        """The call of a named computation in a function value's body.

        A function value's body is the computation its application runs,
        so a call there of a named computation, with or without static
        arguments, is an application the A-normal form binds. Outside a
        function value's body such a call in value position is refused,
        naming the binding it needs.

        Parameters
        ----------
        authored : surface.LetExprCall or surface.QiecConstructorValue
            ``f(x, ...)`` or ``f[n](x, ...)``.
        bound : frozenset[str]
            Names an enclosing lambda binds; a body is a function value's
            when some lambda encloses it or the statement is the step of
            an application.

        Returns
        -------
        surface.QiecCallComputation or None
            The call, or ``None`` when the expression calls no named
            computation or is not in a function value's body.
        """
        if not (bound or self.elaborator._in_function_body):
            return None
        head = (
            authored.constructor
            if isinstance(authored, surface.QiecConstructorValue)
            else authored.func
        )
        if head.split(".")[0] in bound or self._function_type(head, bound) is not None:
            return None
        call = self.elaborator._function_body_call(authored, self.context)
        if call is None or call.callee not in self.elaborator.computation_signatures:
            return None
        return call

    def _bound_call(
        self, call: surface.QiecCallComputation, authored: surface.LetExprNode
    ) -> surface.LetExprVar:
        """Bind a pure call of a named computation in a function value's body.

        Parameters
        ----------
        call : surface.QiecCallComputation
            The call, its arguments normalized.
        authored : surface.LetExprNode
            The call as written, for diagnostics.

        Returns
        -------
        surface.LetExprVar
            A reference to the bound result.

        Raises
        ------
        QiecDiagnosticError
            If the call does not lower, or performs effects, which only a
            call that is the whole body may perform.
        """
        elaborator = self.elaborator
        lowered = elaborator._lower_computation(
            call, self.scope, self.context, (*self.path, "apply"), self.static_bindings
        )
        try:
            inferred = infer_computation(lowered, elaborator.registry, self.context)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            elaborator._fail_kernel(authored, error)
        if inferred.effects.entries or inferred.effects.tail is not None:
            elaborator._fail(
                authored,
                phrase(
                    f"`{call.callee}` performs effects (",
                    mention_row(inferred.effects, elaborator.registry.instance_names),
                    "); bind its result with `<-` in a statement of its own",
                ),
                code="qiec-function",
            )
        return self._bind("apply", call, inferred.result, authored)

    def _applies(self, authored: surface.LetExprNode, bound: frozenset[str]) -> bool:
        """Whether an expression applies a function value outside a lambda.

        Parameters
        ----------
        authored : surface.LetExprNode
            The expression.
        bound : frozenset[str]
            Names bound by enclosing lambdas.

        Returns
        -------
        bool
            True when the desugaring has something to bind.
        """
        if isinstance(authored, surface.LetExprCall | surface.QiecConstructorValue):
            if self._computation_call(authored, bound) is not None:
                return True
        if isinstance(authored, surface.LetExprCall):
            if self._iterates(authored, bound):
                return True
            if not authored.arg_names and self._function_type(authored.func, bound):
                return True
            if authored.func in _UNROLLED and self._expands(authored, bound):
                return True
            macro = self.elaborator._lambda_macros.get(authored.func)
            if (
                macro is not None
                and not authored.arg_names
                and authored.func not in bound
            ):
                with self.elaborator._lambda_definition_scope(macro):
                    if self._applies(macro.body, bound | {macro.param}):
                        return True
            return any(self._applies(item, bound) for item in authored.args)
        if isinstance(authored, surface.LetExprLambda | LetExprCaseValue):
            return False
        if isinstance(authored, surface.LetExprFactor):
            return False
        return any(self._applies(child, bound) for child in _children(authored))

    def _expands(self, authored: surface.LetExprCall, bound: frozenset[str]) -> bool:
        """Whether a collection operation must be expanded at its extent.

        Parameters
        ----------
        authored : surface.LetExprCall
            ``map``, ``fold``, or ``logsumexp_over``.
        bound : frozenset[str]
            Names bound by enclosing lambdas.

        Returns
        -------
        bool
            True when its function is a function value, or a lambda whose
            body applies one.
        """
        position = 2 if authored.func in ("fold", "scan") else 1
        if len(authored.args) <= position:
            return False
        function = authored.args[position]
        if isinstance(function, surface.LetExprVar):
            if self._function_type(function.name, bound) is not None:
                return True
            macro = self.elaborator._lambda_macros.get(function.name)
            if macro is None:
                return self._named_function(function.name, bound) is not None
            function = macro
        if not isinstance(function, surface.LetExprLambda):
            return False
        inner = bound | {function.param}
        body = function.body
        while isinstance(body, surface.LetExprLambda):
            inner = inner | {body.param}
            body = body.body
        return self._applies(body, inner)

    def _rewrite(self, authored: surface.LetExprNode) -> surface.LetExprNode:
        """Bind the applications of an expression, innermost first.

        Parameters
        ----------
        authored : surface.LetExprNode
            An expression that applies a function value.

        Returns
        -------
        surface.LetExprNode
            The expression over the bound names.
        """
        if isinstance(authored, surface.LetExprCall | surface.QiecConstructorValue):
            call = self._computation_call(authored, frozenset())
            if call is not None:
                return self._bound_call(
                    call.with_(
                        arguments=tuple(
                            self.expression(item) for item in call.arguments
                        )
                    ),
                    authored,
                )
        if isinstance(authored, surface.LetExprCall):
            if self._iterates(authored, frozenset()):
                return self._iterate(authored)
            if authored.func in _UNROLLED and self._expands(authored, frozenset()):
                return self._expand(authored)
            arguments = tuple(self.expression(item) for item in authored.args)
            function_type = (
                None
                if authored.arg_names
                else self._function_type(authored.func, frozenset())
            )
            if function_type is not None:
                if (
                    function_type.effects.entries
                    or function_type.effects.tail is not None
                ):
                    self.elaborator._fail(
                        authored,
                        f"`{authored.func}` performs effects; bind its result with "
                        f"`<-` in a statement of its own",
                        code="qiec-function",
                    )
                return self._bind(
                    "apply",
                    surface.QiecCallComputation(
                        callee=authored.func,
                        arguments=arguments,
                        line=authored.line,
                        col=authored.col,
                    ),
                    function_type.result,
                    authored,
                )
            macro = self.elaborator._lambda_macros.get(authored.func)
            if macro is not None and not authored.arg_names and len(arguments) == 1:
                return self.expression(
                    substitute_let_expr(macro.body, {macro.param: arguments[0]})
                )
            return authored.with_(args=arguments)
        if isinstance(authored, surface.LetExprLambda | LetExprCaseValue):
            return authored
        children = _children(authored)
        return _rebuild(authored, tuple(self.expression(child) for child in children))

    def _iterates(self, authored: surface.LetExprCall, bound: frozenset[str]) -> bool:
        """Whether a call is an operation over the labels of a row.

        Parameters
        ----------
        authored : surface.LetExprCall
            The call.
        bound : frozenset[str]
            Names an enclosing lambda binds, which shadow the operations.

        Returns
        -------
        bool
            True when it names one of the operations and no local, lambda,
            case, or computation of the module has that name.
        """
        name = authored.func
        elaborator = self.elaborator
        return (
            name in _ITERATORS
            and name not in bound
            and self.context.local_type(name) is None
            and name not in elaborator.computation_signatures
            and name not in elaborator._lambda_macros
            and name not in elaborator._case_macros
        )

    def _iterate(self, authored: surface.LetExprCall) -> surface.LetExprNode:
        """Expand an operation over the labels of a closed row, label by label.

        Parameters
        ----------
        authored : surface.LetExprCall
            ``fold_fields``, ``map_fields``, ``get_field``,
            ``case_alternatives``, or ``if_alternative``.

        Returns
        -------
        surface.LetExprNode
            For ``fold_fields``, the last accumulator; for ``map_fields``,
            the record of the body at each field; for ``get_field``, the
            field; for the two variant operations, the name the case over
            the alternatives is bound to.

        Raises
        ------
        QiecDiagnosticError
            If the arity is wrong, an argument is not of the required
            shape, or the row is not closed.
        """
        name = authored.func
        if authored.arg_names or len(authored.args) != _ITERATORS[name]:
            self.elaborator._fail(
                authored,
                f"{name} takes {_ITERATORS[name]} arguments, got {len(authored.args)}",
                code="qiec-primitive",
            )
        variant = name in ("case_alternatives", "if_alternative")
        source, row = self._iteration_source(authored, variant)
        line, col = authored.line, authored.col
        if name == "get_field":
            return LetExprProjection(
                record=source,
                label=self._label_argument(authored.args[1], row, authored),
                line=line,
                col=col,
            )
        if name == "fold_fields":
            (accumulator_name, label_name, value_name), body = self._lambda_parameters(
                authored.args[2], 3, authored
            )
            accumulator = self.expression(authored.args[1])
            for field in row.fields:
                step = substitute_let_expr(
                    body,
                    {
                        accumulator_name: accumulator,
                        label_name: surface.LetExprString(
                            value=field.label, line=line, col=col
                        ),
                        value_name: LetExprProjection(
                            record=source, label=field.label, line=line, col=col
                        ),
                    },
                )
                value = self.expression(step)
                value_type = self.elaborator._value_type(
                    self.elaborator._lower_value(
                        value, self.scope, self.context, self.static_bindings, self.path
                    ),
                    self.context,
                    authored,
                )
                accumulator = self._bind("fold", value, value_type, authored)
            return accumulator
        if name == "map_fields":
            (label_name, value_name), body = self._lambda_parameters(
                authored.args[1], 2, authored
            )
            return LetExprRecord(
                fields=tuple(
                    LetExprRecordField(
                        label=field.label,
                        value=self.expression(
                            substitute_let_expr(
                                body,
                                {
                                    label_name: surface.LetExprString(
                                        value=field.label, line=line, col=col
                                    ),
                                    value_name: LetExprProjection(
                                        record=source,
                                        label=field.label,
                                        line=line,
                                        col=col,
                                    ),
                                },
                            )
                        ),
                        line=line,
                        col=col,
                    )
                    for field in row.fields
                ),
                line=line,
                col=col,
            )
        if name == "case_alternatives":
            (label_name, payload_name), body = self._lambda_parameters(
                authored.args[1], 2, authored
            )
            branches = tuple(
                self._alternative_branch(
                    field,
                    payload_name,
                    substitute_let_expr(
                        body,
                        {
                            label_name: surface.LetExprString(
                                value=field.label, line=line, col=col
                            )
                        },
                    ),
                    authored,
                )
                for field in row.fields
            )
        else:
            chosen = self._label_argument(authored.args[1], row, authored)
            (payload_name,), body = self._lambda_parameters(
                authored.args[2], 1, authored
            )
            otherwise = authored.args[3]
            branches = tuple(
                self._alternative_branch(field, payload_name, body, authored)
                if field.label == chosen
                else LetExprCaseBranch(
                    label=field.label,
                    binder=None
                    if field.type == UNIT
                    else self.elaborator._fresh_anf_name("other", self.context),
                    body=otherwise,
                    line=line,
                    col=col,
                )
                for field in row.fields
            )
        macro = self.elaborator._fresh_anf_name("alternatives", self.context)
        self.elaborator._case_macros[macro] = LetExprCaseValue(
            branches=branches, line=line, col=col
        )
        call = surface.QiecCallComputation(
            callee=macro, arguments=(source,), line=line, col=col
        )
        lowered = self.elaborator._lower_computation(
            call, self.scope, self.context, self.path, self.static_bindings
        )
        try:
            result = infer_computation(
                lowered, self.elaborator.registry, self.context
            ).result
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self.elaborator._fail_kernel(authored, error, fallback="qiec-row")
        return self._bind("alternatives", call, result, authored)

    def _alternative_branch(
        self,
        field: RowField,
        payload_name: str,
        body: surface.LetExprNode,
        authored: surface.LetExprCall,
    ) -> LetExprCaseBranch:
        """The branch of an expanded variant operation at one alternative.

        Parameters
        ----------
        field : RowField
            The alternative and its payload type.
        payload_name : str
            The name the operation's function gives the payload.
        body : surface.LetExprNode
            The function's body at this alternative.
        authored : surface.LetExprCall
            The operation, for positions.

        Returns
        -------
        LetExprCaseBranch
            The branch, binding the payload; a bare alternative binds
            nothing, and its payload reads as the unit value.
        """
        if field.type == UNIT:
            return LetExprCaseBranch(
                label=field.label,
                binder=None,
                body=substitute_let_expr(
                    body,
                    {
                        payload_name: surface.LetExprUnit(
                            line=authored.line, col=authored.col
                        )
                    },
                ),
                line=authored.line,
                col=authored.col,
            )
        return LetExprCaseBranch(
            label=field.label,
            binder=payload_name,
            body=body,
            line=authored.line,
            col=authored.col,
        )

    def _iteration_source(
        self, authored: surface.LetExprCall, variant: bool
    ) -> tuple[surface.LetExprVar, TypeRow]:
        """Bind the record or variant an operation iterates over, with its row.

        Parameters
        ----------
        authored : surface.LetExprCall
            The operation.
        variant : bool
            Whether the operation takes a variant rather than a record.

        Returns
        -------
        tuple[surface.LetExprVar, TypeRow]
            A name for the operand and the operand's closed row.

        Raises
        ------
        QiecDiagnosticError
            If the operand is not a record (or variant), or its row ends in
            a row variable.
        """
        elaborator = self.elaborator
        argument = authored.args[0]
        syntax = self.expression(argument)
        type_ = elaborator._value_type(
            elaborator._lower_value(
                syntax, self.scope, self.context, self.static_bindings, self.path
            ),
            self.context,
            argument,
        )
        kind = VariantType if variant else RecordType
        what = "alternatives of a variant" if variant else "fields of a record"
        if not isinstance(type_, kind):
            elaborator._fail(
                argument,
                phrase(
                    f"{authored.func} iterates over the {what}, but its first argument "
                    "has type ",
                    mention_static(type_),
                ),
                code="qiec-row",
            )
        row = type_.row
        if row.tail is not None:
            elaborator._fail(
                argument,
                phrase(
                    f"{authored.func} needs a closed row, since it expands once per "
                    "label, but its argument has type ",
                    mention_static(type_),
                    ", whose "
                    f"labels end in the row variable {row.tail.name!r}; iterate inside "
                    "a computation that binds the row, so that each call fixes it",
                ),
                code="qiec-row-open",
            )
        if not isinstance(syntax, surface.LetExprVar):
            syntax = self._bind("fields", syntax, type_, authored)
        return syntax, row

    def _label_argument(
        self,
        argument: surface.LetExprNode,
        row: TypeRow,
        authored: surface.LetExprCall,
    ) -> str:
        """The label an operation names, which the row must have.

        Parameters
        ----------
        argument : surface.LetExprNode
            A string literal, such as the label an enclosing operation
            binds.
        row : TypeRow
            The operand's row.
        authored : surface.LetExprCall
            The operation.

        Returns
        -------
        str
            The label.

        Raises
        ------
        QiecDiagnosticError
            If the argument is not a string literal or the row lacks it.
        """
        if not isinstance(argument, surface.LetExprString):
            self.elaborator._fail(
                argument,
                f"{authored.func} takes a label known before the program runs: a "
                "string literal, or the label an enclosing `fold_fields`, "
                "`map_fields`, or `case_alternatives` binds",
                code="qiec-row",
            )
        if argument.value not in row.labels:
            self.elaborator._fail(
                argument,
                f"{authored.func}: the row {render_type_row(row)} has no label "
                f"{argument.value!r}",
                code="qiec-row",
            )
        return argument.value

    def _lambda_parameters(
        self,
        function: surface.LetExprNode,
        count: int,
        authored: surface.LetExprCall,
    ) -> tuple[tuple[str, ...], surface.LetExprNode]:
        """The parameters and body of a curried lambda an operation applies.

        Parameters
        ----------
        function : surface.LetExprNode
            An inline lambda, or the name of one bound with ``let``.
        count : int
            How many parameters it takes.
        authored : surface.LetExprCall
            The operation.

        Returns
        -------
        tuple[tuple[str, ...], surface.LetExprNode]
            The parameter names, outermost first, and the innermost body.

        Raises
        ------
        QiecDiagnosticError
            If the function is not a lambda of that many parameters.
        """
        if isinstance(function, surface.LetExprVar):
            macro = self.elaborator._lambda_macros.get(function.name)
            if macro is not None:
                function = macro
        names: list[str] = []
        body = function
        while len(names) < count and isinstance(body, surface.LetExprLambda):
            names.append(body.param)
            body = body.body
        if len(names) != count:
            shape = {
                1: "p -> body",
                2: "l -> v -> body",
                3: "acc -> l -> v -> body",
            }[count]
            self.elaborator._fail(
                function,
                f"{authored.func} applies a lambda of {count} parameter(s), `{shape}`",
                code="qiec-primitive",
            )
        return tuple(names), body

    def _bind(
        self,
        stem: str,
        bound: surface.QiecComputation | surface.LetExprNode,
        type_: TypeExpr,
        authored: object,
    ) -> surface.LetExprVar:
        """Bind a computation or expression to a fresh name.

        Parameters
        ----------
        stem : str
            What the name holds.
        bound : surface.QiecComputation or surface.LetExprNode
            The computation bound with ``<-`` or expression bound with ``=``.
        type_ : TypeExpr
            The type of what is bound.
        authored : object
            The source node, for its position.

        Returns
        -------
        surface.LetExprVar
            A reference to the name.
        """
        name = self.elaborator._fresh_anf_name(stem, self.context)
        self.hoisted.append((name, bound))
        self.context = self.context.extend(Local(name=name, type=type_))
        return surface.LetExprVar(
            name=name,
            line=getattr(authored, "line", 0),
            col=getattr(authored, "col", 0),
        )

    def _expand(self, authored: surface.LetExprCall) -> surface.LetExprNode:
        """Apply a function value over the leading axis of a tensor.

        ``map(xs, f)`` is the tensor of ``f``'s results at the items of
        ``xs``, and ``logsumexp_over(xs, f)`` their log-sum-exp. When
        ``f`` is a function value, or a lambda whose body applies one or
        calls a named computation, the applications are the traversal
        ``traverse(xs, f)``, bound before the statement, which checks the
        application once at any extent, literal, static, or one the data
        fixes. The operation is pure, so the applications perform no
        effect. ``fold`` and ``scan`` are loops (`_loop`).

        Parameters
        ----------
        authored : surface.LetExprCall
            The collection operation.

        Returns
        -------
        surface.LetExprNode
            A reference to the bound tensor of the applications for
            ``map``, and their log-sum-exp for ``logsumexp_over``.

        Raises
        ------
        QiecDiagnosticError
            If the arity is wrong, the source is not a tensor with a
            leading axis, or the applications perform effects.
        """
        elaborator = self.elaborator
        if authored.func in ("fold", "scan"):
            return self._loop(authored)
        position = 1
        if len(authored.args) != position + 1:
            elaborator._fail(
                authored,
                f"{authored.func} takes {position + 1} arguments, got {len(authored.args)}",
                code="qiec-primitive",
            )
        source_syntax = self.expression(authored.args[0])
        source = elaborator._lower_value(
            source_syntax,
            self.scope,
            self.context,
            self.static_bindings,
            (*self.path, "source"),
        )
        source_type = elaborator._value_type(source, self.context, authored.args[0])
        shape = tensor_shape(source_type)
        if shape is None or not shape[1]:
            elaborator._fail(
                authored,
                phrase(
                    f"{authored.func} applies its function over the leading axis of "
                    "a tensor, but its source has type ",
                    mention_static(source_type),
                ),
                code="qiec-primitive",
            )
        statement = surface.QiecCallComputation(
            callee="traverse",
            arguments=(source_syntax, authored.args[position]),
            line=authored.line,
            col=authored.col,
        )
        lowered = elaborator._lower_traverse(
            statement, self.scope, self.context, self.path, self.static_bindings
        )
        try:
            inferred = infer_computation(lowered, elaborator.registry, self.context)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            elaborator._fail_kernel(authored, error)
        if inferred.effects.entries or inferred.effects.tail is not None:
            elaborator._fail(
                authored,
                phrase(
                    f"{authored.func} applies a function that performs effects (",
                    mention_row(inferred.effects, elaborator.registry.instance_names),
                    "); bind the applications with `let ys <- traverse(xs, f)`",
                ),
                code="qiec-primitive",
            )
        applied = self._bind(authored.func, statement, inferred.result, authored)
        if authored.func == "map":
            return applied
        return surface.LetExprCall(
            func="logsumexp", args=(applied,), line=authored.line, col=authored.col
        )

    def _loop(self, authored: surface.LetExprCall) -> surface.LetExprVar:
        """Bind a ``fold`` or ``scan`` that applies functions as a loop.

        The operation becomes its computation form, ``let r <- fold(...)``,
        bound before the statement, so its step's applications run in a
        :class:`~quivers.qiec.terms.Loop` at any extent rather than one
        application per item.

        Parameters
        ----------
        authored : surface.LetExprCall
            ``fold`` or ``scan`` whose function is a function value or a
            lambda that applies one.

        Returns
        -------
        surface.LetExprVar
            A reference to the bound result.

        Raises
        ------
        QiecDiagnosticError
            If the arity is wrong or the loop does not lower.
        """
        elaborator = self.elaborator
        if len(authored.args) != 3:
            elaborator._fail(
                authored,
                f"{authored.func} takes 3 arguments, got {len(authored.args)}",
                code="qiec-primitive",
            )
        statement = surface.QiecCallComputation(
            callee=authored.func,
            arguments=(
                self.expression(authored.args[0]),
                self.expression(authored.args[1]),
                authored.args[2],
            ),
            line=authored.line,
            col=authored.col,
        )
        lowered = elaborator._lower_loop(
            statement, self.scope, self.context, self.path, self.static_bindings
        )
        try:
            inferred = infer_computation(lowered, elaborator.registry, self.context)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            elaborator._fail_kernel(authored, error)
        return self._bind(authored.func, statement, inferred.result, authored)


def _children(authored: surface.LetExprNode) -> tuple[surface.LetExprNode, ...]:
    """The subexpressions a desugaring may bind in, in evaluation order.

    Parameters
    ----------
    authored : surface.LetExprNode
        The expression.

    Returns
    -------
    tuple[surface.LetExprNode, ...]
        Its value subexpressions; none for a leaf or a function.
    """
    if isinstance(authored, surface.LetExprBinOp):
        return (authored.left, authored.right)
    if isinstance(authored, surface.LetExprUnaryOp):
        return (authored.operand,)
    if isinstance(authored, surface.LetExprIndex):
        return (authored.array, *authored.indices)
    if isinstance(authored, surface.LetExprList | surface.LetExprTuple):
        return authored.items
    if isinstance(authored, LetExprRecord):
        base = () if authored.base is None else (authored.base,)
        return (*base, *(field.value for field in authored.fields))
    if isinstance(authored, LetExprInjection):
        return () if authored.payload is None else (authored.payload,)
    if isinstance(authored, LetExprProjection):
        return (authored.record,)
    if isinstance(authored, surface.QiecConstructorValue):
        return authored.fields
    return ()


def _rebuild(
    authored: surface.LetExprNode, children: tuple[surface.LetExprNode, ...]
) -> surface.LetExprNode:
    """An expression over rewritten subexpressions, as `_children` lists them.

    Parameters
    ----------
    authored : surface.LetExprNode
        The expression.
    children : tuple[surface.LetExprNode, ...]
        Its rewritten subexpressions.

    Returns
    -------
    surface.LetExprNode
        The rebuilt expression.
    """
    if isinstance(authored, surface.LetExprBinOp):
        return authored.with_(left=children[0], right=children[1])
    if isinstance(authored, surface.LetExprUnaryOp):
        return authored.with_(operand=children[0])
    if isinstance(authored, surface.LetExprIndex):
        return authored.with_(array=children[0], indices=children[1:])
    if isinstance(authored, surface.LetExprList | surface.LetExprTuple):
        return authored.with_(items=children)
    if isinstance(authored, LetExprRecord):
        offset = 0 if authored.base is None else 1
        return authored.with_(
            base=None if authored.base is None else children[0],
            fields=tuple(
                field.with_(value=value)
                for field, value in zip(authored.fields, children[offset:], strict=True)
            ),
        )
    if isinstance(authored, LetExprInjection):
        return authored.with_(payload=children[0] if children else None)
    if isinstance(authored, LetExprProjection):
        return authored.with_(record=children[0])
    if isinstance(authored, surface.QiecConstructorValue):
        return authored.with_(fields=children)
    return authored


def _prepend(
    hoisted: list[_Hoisted], statement: surface.QiecComputation
) -> surface.QiecComputation:
    """Place bindings before a statement.

    Parameters
    ----------
    hoisted : list[_Hoisted]
        The bindings, in evaluation order.
    statement : surface.QiecComputation
        The statement that reads them.

    Returns
    -------
    surface.QiecComputation
        The statement under one ``let`` per binding.
    """
    result = statement
    for name, bound in reversed(hoisted):
        line = getattr(bound, "line", 0)
        col = getattr(bound, "col", 0)
        binder = surface.QiecLocalBinding(name=name, line=line, col=col)
        if isinstance(bound, surface.QiecComputation):
            result = surface.QiecBindComputation(
                binder=binder, first=bound, then=result, line=line, col=col
            )
        else:
            result = surface.QiecPureBinding(
                binder=binder, value=bound, then=result, line=line, col=col
            )
    return result


def _field_from_theory(label: str, row: TypeRow, theory: RowTheory) -> TypeExpr | None:
    """The type a stated containment gives a label of an open row.

    Parameters
    ----------
    label : str
        The label.
    row : TypeRow
        The row, whose tail may hold the label.
    theory : RowTheory
        The predicates in scope.

    Returns
    -------
    TypeExpr or None
        The type of the label in a stated containment ``{label : T} <= r``
        for the row's tail ``r``, or None.
    """
    if row.tail is None:
        return None
    for predicate in theory.predicates:
        if (
            isinstance(predicate, RowContainment)
            and predicate.larger == TypeRow(tail=row.tail)
            and (field := predicate.smaller.lookup(label)) is not None
        ):
            return field
    return None


def _restricted(row: TypeRow, label: str, theory: RowTheory) -> TypeRow | None:
    """The row without one label.

    Parameters
    ----------
    row : TypeRow
        The record's row.
    label : str
        The label removed.
    theory : RowTheory
        The predicates in scope, which may split the tail around the label.

    Returns
    -------
    TypeRow or None
        The row without the label when it is explicit, or the other part
        of a stated combination ``{label : T} ++ s ~ r`` of the tail; None
        when the record does not have the label.
    """
    if label in row.labels:
        return without_labels(row, (label,))
    if row.tail is None:
        return None
    for predicate in theory.predicates:
        if not isinstance(predicate, RowCombination):
            continue
        if predicate.result != TypeRow(tail=row.tail):
            continue
        for part, other in (
            (predicate.left, predicate.right),
            (predicate.right, predicate.left),
        ):
            if part.labels == (label,) and part.tail is None:
                return TypeRow(fields=(*row.fields, *other.fields), tail=other.tail)
    return None


def _remainder(whole: VariantType, part: TypeExpr) -> VariantType | None:
    """The alternatives of a variant type that another does not name.

    Parameters
    ----------
    whole : VariantType
        The variant type of the combined function.
    part : TypeExpr
        The variant type of one part.

    Returns
    -------
    VariantType or None
        The remaining alternatives, or None when the part is not a closed
        variant type within the whole.
    """
    if not isinstance(part, VariantType) or not part.row.closed:
        return None
    if any(whole.row.lookup(label) is None for label in part.row.labels):
        return None
    return VariantType(row=without_labels(whole.row, part.row.labels))


def _required_record(
    declared: TypeExpr, predicates: tuple[RowPredicate, ...], binders: frozenset[str]
) -> RecordType | None:
    """The fields an open record parameter's predicates require of it.

    A parameter ``{| r}`` with the predicate ``{f : T} <= r``, or with
    ``f : T`` optional in ``r``, takes a record that has ``f : T``, so a
    record written there elaborates ``f`` against ``T`` (a list literal
    for a tensor over finite types, for instance).

    Parameters
    ----------
    declared : TypeExpr
        The declared parameter type.
    predicates : tuple of RowPredicate
        The callee's row predicates.
    binders : frozenset[str]
        The callee's static binders.

    Returns
    -------
    RecordType or None
        The open record of the required fields whose types mention no
        binder, or None when the parameter is not an open record, or no
        predicate requires such a field of it.
    """
    if not isinstance(declared, RecordType) or declared.row.tail is None:
        return None
    fields: dict[str, TypeExpr] = {
        row_field.label: row_field.type
        for row_field in declared.row.fields
        if _solved_type(row_field.type, binders, {})
    }
    for predicate in predicates:
        if isinstance(predicate, RowContainment):
            required, larger = predicate.smaller, predicate.larger
        elif isinstance(predicate, RowOptional):
            required, larger = predicate.optional, predicate.larger
        else:
            continue
        if larger.fields or larger.tail != declared.row.tail:
            continue
        for row_field in required.fields:
            if _solved_type(row_field.type, binders, {}):
                fields.setdefault(row_field.label, row_field.type)
    if not fields:
        return None
    return RecordType(
        row=TypeRow(
            fields=tuple(
                RowField(label=label, type=type_) for label, type_ in fields.items()
            ),
            tail=declared.row.tail,
        )
    )


def _solved_type(
    type_: TypeExpr, binders: frozenset[str], solved: Mapping[str, StaticArgument]
) -> bool:
    """Whether every binder a parameter type mentions is already solved.

    Parameters
    ----------
    type_ : TypeExpr
        The declared parameter type.
    binders : frozenset[str]
        The callee's static binders.
    solved : Mapping[str, StaticArgument]
        The binders solved so far.

    Returns
    -------
    bool
        True when no unsolved binder occurs in the type.
    """
    pending: list[QiecModel | tuple[QiecModel, ...]] = [type_]
    while pending:
        current = pending.pop()
        if isinstance(current, tuple):
            pending.extend(
                item for item in current if isinstance(item, QiecModel | tuple)
            )
            continue
        if (
            isinstance(current, TypeVariable)
            and current.name in binders
            and current.name not in solved
        ):
            return False
        for name in type(current).__field_specs__:
            child = getattr(current, name)
            if isinstance(child, QiecModel | tuple):
                pending.append(child)
    return True


def _takes_rows_or_functions(signature: ComputationSignature) -> bool:
    """Whether a computation has row binders or function-typed parameters.

    Parameters
    ----------
    signature : ComputationSignature
        The signature.

    Returns
    -------
    bool
        True when calls of it need this pass's argument checking.
    """
    if any(
        isinstance(binder, TypeBinder) and binder.kind == DATA_ROW
        for binder in signature.telescope
    ):
        return True
    return any(
        isinstance(parameter, FunctionType | RecordType | VariantType)
        for parameter in signature.parameters
    )


def _solved_row(row: TypeRow, solved: Mapping[str, StaticArgument]) -> TypeRow | None:
    """A predicate operand with its tail replaced by its solution.

    Parameters
    ----------
    row : TypeRow
        The operand.
    solved : Mapping[str, StaticArgument]
        The solved binders.

    Returns
    -------
    TypeRow or None
        The instantiated row, or None when its tail is unsolved.
    """
    if row.tail is None:
        return row
    bound = solved.get(row.tail.name)
    if not isinstance(bound, TypeRow):
        return None
    return TypeRow(fields=(*row.fields, *bound.fields), tail=bound.tail)


__all__ = [
    "function_domain",
    "match_static",
]
