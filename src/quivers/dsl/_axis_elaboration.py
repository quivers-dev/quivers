"""Elaboration of tensors indexed by finite types.

A tensor type ``E[T1, ..., Tk]`` lowers to the kernel's tensor type whose
dimensions are the axes' extents, in the order written: an
[`AxisExtent`][quivers.qiec.types.AxisExtent] for an axis named by a finite
type, a plain extent for ``Fin n``. The order is the layout, so
``Real[Subject, Item]`` and ``Real[Item, Subject]`` are two types.

The forms over such tensors elaborate to the kernel's existing terms:

- ``for w : World. e`` is a [`Comprehension`][quivers.qiec.terms.Comprehension]
  over the extent of ``World`` whose index is ``w``'s position, with ``w``
  bound to the element at that position when the body reads it as a value;
  several binders nest, and the result's axes are the binders' in written
  order followed by the body's;
- ``op over w : World. e`` reduces the tabulation of ``e`` over ``w`` with
  the kernel's [`Reduction`][quivers.qiec.terms.Reduction], keeping the
  axes of ``e``;
- ``t[w]`` selects by value: each index is matched to the first unselected
  axis of its type (an ``Int`` to the next positional axis), passing only
  axes [`apart`][quivers.qiec.axes.apart] from its type, so the choice is
  the same at every application of a functor; its position is computed
  from the binder that ranges over the axis, from a closed value at
  elaboration time, or by arithmetic on a run-time value of a type whose
  elements are Booleans, units, tuples, and records of them. The selection
  is a chain of [`Gather`][quivers.qiec.terms.Gather] terms in the tensor's
  axis order under a comprehension over the axes left unselected.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextvars import ContextVar
from functools import partial
from typing import TYPE_CHECKING, cast

import didactic.api as dx

from quivers.dsl._import_scope import in_own_module
from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE
from quivers.dsl import ast_nodes as surface
from quivers.dsl.ast_nodes.rows import (
    LetExprCaseBranch,
    LetExprCaseValue,
    LetExprInjection,
)
from quivers.dsl.ast_nodes.axes import (
    LetAxisBinder,
    LetExprReduction,
    LetExprTabulation,
    QiecFinType,
    QiecTensorType,
)
from quivers.dsl._symbol_families import (
    enumerated_object,
    expected_symbol,
    symbol_family,
)
from quivers.dsl._row_elaboration import _RowElaboration
from quivers.dsl.let_expr_traversal import free_let_names, substitute_let_expr
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec._models import QiecModel
from quivers.qiec.abstract_families import enumerable
from quivers.qiec.axes import (
    ElementTree,
    FiniteAxisError,
    axis_cardinality,
    axis_extent,
    apart,
    axis_name,
    constructor_field_types,
    element_ordinal,
    family_of,
    int_apart,
    named_dimensions,
    product_components,
)
from quivers.qiec.canonical import BUILTIN_TYPE_CONSTRUCTORS, tensor_shape, tensor_type
from quivers.qiec.checking import CheckContext
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.identifiers import ConstructorId, FamilyId
from quivers.qiec.kinds import NAT, IndexBinder, Telescope, TypeBinder, UserIndexSort
from quivers.qiec.terms import (
    Comprehension,
    ConditionalValue,
    ConstructorValue,
    FieldProjection,
    Gather,
    LetBinding,
    LiteralValue,
    Local,
    Projection,
    RecordFieldValue,
    RecordValue,
    Reduction,
    ReductionOperator,
    KernelOptionValue,
    TensorKernel,
    TupleValue,
    Value,
    Var,
    VariantInjection,
)
from quivers.qiec.phrases import (
    Mention,
    mention_axis,
    mention_dimension,
    phrase,
)
from quivers.qiec.types import (
    BOOL,
    INT,
    SCALAR_TYPES,
    UNIT,
    AxisExtent,
    AbstractAxisExtent,
    AxisType,
    IndexConstructor,
    IndexLiteral,
    IndexProduct,
    IndexSum,
    IndexTerm,
    IndexVariable,
    RecordType,
    ShapeIndex,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    VariantType,
    divide_indices,
    fin_type,
    product_type,
    render_axis,
    render_static,
)
from quivers.qiec.kernel_application import checked_options, kernel_result_type
from quivers.qiec.tensor_kernels import KernelTypeError

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator


_REDUCTIONS: Mapping[str, ReductionOperator] = {
    "sum": "sum",
    "mean": "mean",
    "max": "max",
    "min": "min",
    "prod": "prod",
    "logsumexp": "logsumexp",
}
"""The reductions ``op over x : T. e`` names, each the kernel's own."""

_PRIMITIVE_TYPES = frozenset({*SCALAR_TYPES, "LogWeight"})
"""The builtin types a tensor's element may be named by."""

_INDEX_TERMS = (
    IndexVariable,
    IndexLiteral,
    IndexConstructor,
    IndexSum,
    IndexProduct,
    ShapeIndex,
)
"""The classes of static index terms."""



TabulationObserver = Callable[[int, int, int, tuple[IndexTerm, ...]], None]
"""Called with a tabulation's line and column in the elaborated program, its
number of binders, and the dimensions of its value in layout order."""

TABULATION_OBSERVER: ContextVar[TabulationObserver | None] = ContextVar(
    "TABULATION_OBSERVER", default=None
)
"""The observer of every tabulation elaborated in this context, if any.

A tool that compares the layouts of tabulations, such as a migration that
verifies it kept each tabulation's layout, sets it around a check; the
elaboration does not depend on it."""

class WrittenOption(QiecModel):
    """A static option of a kernel call, as the call writes it.

    Parameters
    ----------
    name : str
        The option's name, such as ``axis``, ``inner`` or ``outer``.
    value : KernelOptionValue
        Its value as written: a literal, or an index term for a static
        binder.
    """

    name: str
    value: KernelOptionValue = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class KernelCallObservation(QiecModel):
    """One ``flatten``, ``unflatten`` or ``concat`` call, as elaborated.

    Parameters
    ----------
    line : int
        The call's line in the elaborated program.
    col : int
        Its column.
    written : str
        The builtin as the call names it.
    kernel : str or None
        The tensor kernel the call applies, or ``None`` for a ``concat``
        of literal extents, which elaborates into selections.
    arguments : tuple[tuple[IndexTerm, ...], ...]
        The dimensions of each tensor operand, in layout order; empty for
        an operand that is no tensor.
    options : tuple[WrittenOption, ...]
        The static options the call writes, in written order; options a
        kernel derives, such as an omitted factor, are absent.
    """

    line: int
    col: int
    written: str
    kernel: str | None = None
    arguments: tuple[tuple[IndexTerm, ...], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    options: tuple[WrittenOption, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class SelectedIndex(QiecModel):
    """One index of a selection and the axis it selects.

    Parameters
    ----------
    position : int or None
        The position, among the selected value's dimensions, of the axis
        the selection rule matched the index to. In a selection refused
        for its order, the axis the index matches by type, or ``None``
        from the first index after the refused one that matches no axis.
    binder_axis : TypeExpr or None
        The declared axis ``Fin e`` of the binder the index is, when it is
        the binder of a tabulation or reduction over a positional axis;
        ``None`` for any other index.
    """

    position: int | None
    binder_axis: TypeExpr | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )


class SelectionObservation(QiecModel):
    """One selection ``m[i, ...]`` of a tensor, as elaborated.

    Parameters
    ----------
    line : int
        The selection's line in the elaborated program.
    col : int
        Its column.
    dimensions : tuple[IndexTerm, ...]
        The selected value's dimensions, in layout order.
    indices : tuple[SelectedIndex, ...]
        Each index in written order, with the axis it selects.
    """

    line: int
    col: int
    dimensions: tuple[IndexTerm, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    indices: tuple[SelectedIndex, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


type AxisObservation = KernelCallObservation | SelectionObservation
"""What the axis observer is told about: a reshaping call or a selection."""

AxisObserver = Callable[[AxisObservation], None]
"""Called with each reshaping call and each selection elaborated."""

AXIS_OBSERVER: ContextVar[AxisObserver | None] = ContextVar(
    "AXIS_OBSERVER", default=None
)
"""The observer of every reshaping call and selection elaborated in this
context, if any.

A tool that checks how a program's axes are laid out and read, such as a
migration that verifies it kept each selection on the axis it selected,
sets it around a check; the elaboration does not depend on it."""

OBSERVED_KERNELS = frozenset({"flatten", "unflatten", "concat_axis", "kron"})
"""The kernels whose calls the axis observer is told about."""


def observe_kernel_call(
    authored: surface.LetExprCall,
    kernel: str | None,
    types: tuple[TypeExpr, ...],
    written: Mapping[str, KernelOptionValue],
) -> None:
    """Tell the axis observer, if one is set, about a reshaping call.

    Parameters
    ----------
    authored : surface.LetExprCall
        The call.
    kernel : str or None
        The kernel it applies, or ``None`` when it elaborates into
        selections.
    types : tuple[TypeExpr, ...]
        The operands' types.
    written : Mapping[str, KernelOptionValue]
        The static options the call writes.
    """
    observer = AXIS_OBSERVER.get()
    if observer is None:
        return
    observer(
        KernelCallObservation(
            line=authored.line,
            col=authored.col,
            written=authored.func,
            kernel=kernel,
            arguments=tuple(_layout(type_) for type_ in types),
            options=tuple(
                WrittenOption(name=name, value=value) for name, value in written.items()
            ),
        )
    )


def observe_selection(
    authored: surface.LetExprIndex,
    dimensions: tuple[IndexTerm, ...],
    positions: tuple[int | None, ...],
    fin_binders: Mapping[str, IndexTerm],
) -> None:
    """Tell the axis observer, if one is set, about a selection.

    Parameters
    ----------
    authored : surface.LetExprIndex
        The selection.
    dimensions : tuple[IndexTerm, ...]
        The selected value's dimensions, in layout order.
    positions : tuple[int | None, ...]
        The axis each index selects, in written order. For a selection
        refused for its order, the axis each index matches by type, and
        ``None`` from the first later index that matches no axis.
    fin_binders : Mapping[str, IndexTerm]
        The extent of each binder over a positional axis in scope, by the
        name its body reads it through.
    """
    observer = AXIS_OBSERVER.get()
    if observer is None:
        return
    indices: list[SelectedIndex] = []
    for index, position in zip(authored.indices, positions, strict=True):
        extent = (
            fin_binders.get(index.name)
            if isinstance(index, surface.LetExprVar)
            else None
        )
        indices.append(
            SelectedIndex(
                position=position,
                binder_axis=None if extent is None else fin_type(extent),
            )
        )
    observer(
        SelectionObservation(
            line=authored.line,
            col=authored.col,
            dimensions=dimensions,
            indices=tuple(indices),
        )
    )


def _layout(type_: TypeExpr) -> tuple[IndexTerm, ...]:
    """A tensor type's dimensions in layout order; none for another type.

    Parameters
    ----------
    type_ : TypeExpr
        An operand's type.

    Returns
    -------
    tuple[IndexTerm, ...]
        The dimensions.
    """
    split = tensor_shape(type_)
    return () if split is None else tuple(split[1])


class _AxisBinding(QiecModel):
    """A binder ranging over a named axis.

    A tabulation or reduction binds each element of its axis in turn, and a
    collection operation reads each item along a tensor's leading axis.

    Parameters
    ----------
    dimension
        The axis it ranges over.
    ordinal
        The ``Int`` holding the binder's position on the axis: a local, a
        literal position for an item a collection operation unrolls, or
        the position within an alternative of a binder a case refines.
    """

    dimension: AxisExtent | AbstractAxisExtent = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    ordinal: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


def _contains_var(value: object, name: str) -> bool:
    """Whether a lowered term reads a local by name.

    Parameters
    ----------
    value : object
        A kernel term.
    name : str
        The local's name.

    Returns
    -------
    bool
        True when a `Var` of that local occurs in it.
    """
    stack: list[object] = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, Var) and node.local.name == name:
            return True
        if isinstance(node, tuple):
            stack.extend(node)
        elif isinstance(node, QiecModel):
            stack.extend(getattr(node, field) for field in type(node).__field_specs__)
    return False


class _DeclarationTables(QiecModel):
    """The families and constructors declared so far, by identity.

    The kernel registry holds a module's declarations once they are all
    lowered; a family constructor's field may index a tensor by a family
    lowered just before it, so an axis formed while declarations are
    lowered reads these tables.

    Parameters
    ----------
    families : dict[FamilyId, FamilyDecl]
        The declared families.
    constructors : dict[ConstructorId, ConstructorDecl]
        The lowered constructors.
    """

    families: dict[FamilyId, FamilyDecl] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    constructors: dict[ConstructorId, ConstructorDecl] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )


class _AxisElaboration:
    """Tensors indexed by finite types, mixed into the elaborator.

    Attributes
    ----------
    _axis_binders : dict[str, _AxisBinding]
        The binders of the enclosing tabulations and reductions that range
        over named axes, by the fresh name their body reads them through.
    _fin_binders : dict[str, IndexTerm]
        The extent of each binder of a tabulation or reduction over a
        positional axis, by the ``Int`` local its body reads it through.
    """

    _axis_binders: dict[str, _AxisBinding]
    _fin_binders: dict[str, IndexTerm]

    def _init_axes(self: _Elaborator) -> None:
        """Start with no axis binder in scope."""
        self._axis_binders = {}
        self._fin_binders = {}

    # -----------------------------------------------------------------
    # types
    # -----------------------------------------------------------------

    def _lower_axis_type(
        self: _Elaborator,
        authored: surface.QiecTypeExpr,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> TypeExpr | None:
        """Lower a tensor type, or refuse ``Fin n`` and ``Tensor`` as types.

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
            The tensor type, or None for a type this pass does not own.

        Raises
        ------
        QiecDiagnosticError
            For ``Fin n`` outside an axis, for the retired ``Tensor``
            spelling, or for an axis that is not a finite type.
        """
        if isinstance(authored, QiecFinType):
            self._fail(
                authored,
                "`Fin n` is the positional index set of a tensor axis, as in "
                "`Real[Fin n]`; a position is an `Int`",
                code="qiec-axis",
            )
        if isinstance(authored, QiecTensorType):
            element = self._lower_type(authored.element, scope, static_bindings)
            return self._tensor_over(element, authored.axes, scope, static_bindings)
        if not isinstance(authored, surface.QiecTypeApplication):
            return None
        name = authored.constructor
        if (
            name == "Tensor"
            and name not in self.families
            and self._record_named(name) is None
        ):
            self._fail(
                authored,
                "a tensor type is written with its axes, `A[Fin n, Fin m]` for "
                "`Tensor[A]([n, m])`, or `A[T]` for an axis indexed by the finite "
                "type `T`",
                code="qiec-kind",
            )
        if authored.indices or not self._saturated_type_name(
            name, scope, static_bindings
        ):
            return None
        element = self._lower_type(
            surface.QiecTypeName(name=name, line=authored.line, col=authored.col),
            scope,
            static_bindings,
        )
        axes: list[surface.QiecTypeExpr] = []
        for argument in authored.static_arguments:
            if isinstance(argument, surface.QiecIndexLiteral):
                self._fail(
                    argument,
                    f"a positional axis of {argument.value} positions is written "
                    f"`Fin {argument.value}`",
                    code="qiec-axis",
                )
            axes.append(argument)
        return self._tensor_over(element, tuple(axes), scope, static_bindings)

    def _saturated_type_name(
        self: _Elaborator,
        name: str,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> bool:
        """Whether a name denotes a type that takes no static arguments.

        Parameters
        ----------
        name : str
            The head of a bracketed application.
        scope : Telescope
            Static binders in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        bool
            True for a primitive type, a type binder, a family or record
            declared without binders, which makes ``name[...]`` a tensor of
            it; False for a constructor that takes arguments.
        """
        bound = (static_bindings or {}).get(name)
        if bound is not None:
            return not isinstance(bound, _INDEX_TERMS)
        if any(
            isinstance(binder, TypeBinder) and binder.name == name for binder in scope
        ):
            return True
        if name in self.families:
            family = self.families[name]
            return not (*family.parameters, *family.indices)
        record = self._record_named(name)
        if record is not None:
            return not record[0]
        builtin = BUILTIN_TYPE_CONSTRUCTORS.get(name)
        if builtin is not None:
            return not builtin.telescope
        return name in _PRIMITIVE_TYPES

    def _written_axis_names(
        self: _Elaborator,
        authored: surface.QiecTypeExpr,
        lowered: TypeExpr,
    ) -> tuple[str | None, ...] | None:
        """The names a written tensor type gives its axes, in written order.

        Parameters
        ----------
        authored : surface.QiecTypeExpr
            A type as written.
        lowered : TypeExpr
            Its lowering.

        Returns
        -------
        tuple[str | None, ...] or None
            For each dimension of the lowered tensor: a named axis's
            rendering, the extent's name for ``Fin n`` written with a name,
            and None for a positional axis written with another extent;
            None when the type is not a tensor written with its axes.
        """
        split = tensor_shape(lowered)
        if split is None:
            return None
        if isinstance(authored, QiecTensorType):
            written: tuple[surface.QiecTypeExpr, ...] = authored.axes
        elif isinstance(authored, surface.QiecTypeApplication) and all(
            not isinstance(argument, surface.QiecIndexLiteral)
            for argument in authored.static_arguments
        ):
            written = cast(tuple[surface.QiecTypeExpr, ...], authored.static_arguments)
        else:
            return None
        dimensions = tuple(split[1])
        if len(written) != len(dimensions):
            return None
        positional = iter(
            axis.extent.name
            if isinstance(axis, QiecFinType)
            and isinstance(axis.extent, surface.QiecIndexName)
            else None
            for axis in written
            if isinstance(axis, QiecFinType)
        )
        return tuple(
            axis_name(dimension)
            if isinstance(dimension, AxisExtent | AbstractAxisExtent)
            else next(positional, None)
            for dimension in dimensions
        )

    def _names_finite_type(self: _Elaborator, name: str) -> bool:
        """Whether a name declares a type or index sort an axis may range over.

        Parameters
        ----------
        name : str
            A name in an axis position of a program step.

        Returns
        -------
        bool
            True for an index sort, a family or record declared without
            binders, and ``Bool`` and ``Unit``; whether it is finite is
            checked when the axis is formed.
        """
        if name in self.index_sorts or name in {"Bool", "Unit"}:
            return True
        if enumerated_object(self, name) is not None:
            return True
        if name in self.families:
            family = self.families[name]
            return not (*family.parameters, *family.indices)
        record = self._record_named(name)
        return record is not None and not record[0]

    def _tensor_over(
        self: _Elaborator,
        element: TypeExpr,
        axes: tuple[surface.QiecTypeExpr, ...],
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> TypeExpr:
        """The tensor of an element type over written axes.

        Parameters
        ----------
        element : TypeExpr
            The element type.
        axes : tuple[surface.QiecTypeExpr, ...]
            The axes as written.
        scope : Telescope
            Static binders in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        TypeExpr
            The tensor type, its dimensions in the order written.
        """
        dimensions = tuple(
            self._axis_dimension(axis, scope, static_bindings) for axis in axes
        )
        return tensor_type(element, dimensions)

    def _axis_dimension(
        self: _Elaborator,
        authored: surface.QiecTypeExpr,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> IndexTerm:
        """The dimension one written axis denotes.

        Parameters
        ----------
        authored : surface.QiecTypeExpr
            ``Fin n``, an index sort's name, or a finite type.
        scope : Telescope
            Static binders in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        IndexTerm
            The extent ``n`` of ``Fin n``, or the named extent of a finite
            type or index sort, labeled with the name the axis is written
            with when it is written as a name.

        Raises
        ------
        QiecDiagnosticError
            If the axis is not finite, or names an extent rather than a
            type.
        """
        if isinstance(authored, QiecFinType):
            return self._lower_index(authored.extent, NAT, scope, static_bindings)
        axis: AxisType | None = None
        if isinstance(authored, surface.QiecTypeName):
            name = authored.name
            family = symbol_family(self, name)
            if family is not None and not enumerable(family):
                try:
                    abstract = axis_extent(
                        TypeApplication(constructor=family.type_constructor),
                        self._declaration_tables(),
                    )
                except FiniteAxisError as error:
                    self._fail(authored, error.message, code=error.code)
                return abstract.with_(label=name)
            # an enumerated object is the type of its symbols even where
            # its size is also an extent in scope, as in a program header
            if enumerated_object(self, name) is None and (
                any(
                    isinstance(binder, IndexBinder) and binder.name == name
                    for binder in scope
                )
                or isinstance((static_bindings or {}).get(name), _INDEX_TERMS)
            ):
                self._fail(
                    authored,
                    f"{name!r} is an extent; a positional axis of {name} positions "
                    f"is written `Fin {name}`",
                    code="qiec-axis",
                )
            sort = self.index_sorts.get(name)
            if sort is not None and not self._saturated_type_name(
                name, scope, static_bindings
            ):
                axis = sort
        if axis is None:
            axis = self._lower_type(authored, scope, static_bindings)
        try:
            self._declare_enumerated_families(axis, frozenset())
            extent = axis_extent(axis, self._declaration_tables())
        except FiniteAxisError as error:
            self._fail(authored, error.message, code=error.code)
        if isinstance(authored, surface.QiecTypeName):
            return extent.with_(label=authored.name)
        return extent

    def _declaration_tables(self: _Elaborator) -> _DeclarationTables:
        """The families and constructors declared so far, by identity.

        Returns
        -------
        _DeclarationTables
            The registry's declarations with every family and constructor
            the elaborator has lowered.
        """
        families = dict(self.registry.families)
        families.update((family.id, family) for family in self.families.values())
        constructors = dict(self.registry.constructors)
        constructors.update(
            (constructor.id, constructor) for constructor in self.constructors.values()
        )
        constructors.update(
            (constructor.id, constructor)
            for declared in self._family_constructors.values()
            for _, constructor in declared
        )
        return _DeclarationTables(families=families, constructors=constructors)

    def _declare_enumerated_families(
        self: _Elaborator, axis: AxisType, visiting: frozenset[str]
    ) -> None:
        """Lower the constructors of every family enumerating an axis reads.

        A family's constructors are lowered in source order unless an axis
        ranges over the family first; this lowers them, and those of the
        families their fields name, before the axis is enumerated.

        Parameters
        ----------
        axis : AxisType
            The type an axis ranges over.
        visiting : frozenset[str]
            The families whose fields are being walked around this one.

        Raises
        ------
        FiniteAxisError
            If a family's constructors are being lowered when an axis
            ranges over it, so a field of the family indexes a tensor by
            the family itself.
        QiecDiagnosticError
            If a constructor's declaration is refused.
        """
        if isinstance(axis, UserIndexSort):
            return
        components = product_components(axis)
        if components is not None:
            for component in components:
                self._declare_enumerated_families(component, visiting)
            return
        if isinstance(axis, (RecordType, VariantType)):
            for field in axis.row.fields:
                self._declare_enumerated_families(field.type, visiting)
            return
        if not isinstance(axis, TypeApplication):
            return
        family = family_of(axis, self._declaration_tables())
        if family is None or family.name in visiting:
            return
        if family.name in self._declaring_families:
            raise FiniteAxisError(
                f"{render_axis(axis)} cannot index a tensor axis: a field of its "
                "constructors indexes a tensor by it, so its values are not "
                "finitely many"
            )
        source = next(
            (
                item
                for item in cast(
                    tuple[surface.QiecFamilyDecl, ...],
                    self._items(surface.QiecFamilyDecl),
                )
                if item.name == family.name
            ),
            None,
        )
        if source is not None:
            self._declare_family_constructors(source)
        constructors = self._declaration_tables().constructors
        for identity in family.constructors:
            constructor = constructors[identity]
            for field in constructor_field_types(family, constructor, axis):
                self._declare_enumerated_families(field, visiting | {family.name})

    def _collection_item(
        self: _Elaborator,
        source: surface.LetExprNode,
        source_type: TypeExpr,
        index: surface.LetExprNode,
        position: Var | LiteralValue,
        context: CheckContext,
    ) -> surface.LetExprIndex:
        """Select one item along a tensor's leading axis.

        A collection operation runs along its source's leading axis in
        order. A positional axis is selected by the ``Int`` index; a named
        axis is selected by a binder ranging over it, positioned at that
        index, as a tabulation's binder is.

        Parameters
        ----------
        source : surface.LetExprNode
            The source tensor, a variable or a literal.
        source_type : TypeExpr
            Its type.
        index : surface.LetExprNode
            The ``Int`` position, as source.
        position : Var | LiteralValue
            The same position, lowered.
        context : CheckContext
            Value bindings in scope.

        Returns
        -------
        surface.LetExprIndex
            The selection, at the source's location.
        """
        split = tensor_shape(source_type)
        leading = split[1][0] if split is not None and split[1] else None
        selector = index
        if isinstance(leading, AxisExtent | AbstractAxisExtent):
            # The binder's name is unique across the module, so it stays
            # registered for every later lowering of the item.
            binder = self._shared_local("collection_item", INT, context)
            self._axis_binders[binder.name] = _AxisBinding(
                dimension=leading, ordinal=position
            )
            selector = surface.LetExprVar(
                name=binder.name,
                line=getattr(index, "line", 0),
                col=getattr(index, "col", 0),
            )
        return surface.LetExprIndex(
            array=source,
            indices=(selector,),
            line=getattr(source, "line", 0),
            col=getattr(source, "col", 0),
        )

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
        """Lower a value, owning tabulations, reductions, and axis selection.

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
            The lowered value.
        """
        if isinstance(authored, LetExprTabulation):
            return self._lower_tabulation(
                authored, scope, context, static_bindings, path
            )
        if isinstance(authored, LetExprReduction):
            return self._lower_reduction(
                authored, scope, context, static_bindings, path
            )
        if isinstance(authored, surface.LetExprBinOp) and authored.op in ("==", "!="):
            compared = self._compare_elements(
                authored, scope, context, static_bindings, path
            )
            if compared is not None:
                return compared
        if isinstance(authored, surface.LetExprIndex):
            selected = self._lower_axis_selection(
                authored, scope, context, static_bindings, path
            )
            if selected is not None:
                return selected
        if (
            isinstance(authored, surface.LetExprCall)
            and authored.func in self._case_macros
            and context.local_type(authored.func) is None
            and len(authored.args) == 1
            and not authored.arg_names
            and isinstance(authored.args[0], surface.LetExprVar)
            and authored.args[0].name in self._axis_binders
        ):
            return self._case_on_binder(
                authored,
                self._case_macros[authored.func],
                self._axis_binders[authored.args[0].name],
                scope,
                context,
                static_bindings,
                path,
            )
        if (
            isinstance(authored, surface.LetExprCall)
            and authored.func == "int"
            and authored.func not in self._lambda_macros
            and authored.func not in self.computation_signatures
            and context.local_type(authored.func) is None
            and len(authored.args) == 1
            and not authored.arg_names
        ):
            position = self._element_int(
                authored, scope, context, static_bindings, path
            )
            if position is not None:
                return position
        if (
            isinstance(authored, surface.LetExprCall)
            and authored.func == "unflatten"
            and authored.func not in self._lambda_macros
            and authored.func not in self.computation_signatures
            and context.local_type(authored.func) is None
        ):
            return self._lower_unflatten(
                authored, scope, context, static_bindings, path
            )
        return _RowElaboration._lower_value(
            self, authored, scope, context, static_bindings, path, expected
        )

    def _element_int(
        self: _Elaborator,
        authored: surface.LetExprCall,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> Value | None:
        """Lower ``int(v)`` for a value of a finite type, or of ``Int``.

        The integer of an element of a finite type is its position on the
        axis the type names, the position at which ``xs[v]`` reads a tensor
        ``xs`` over that axis: an index sort's constructors in declaration
        order, a closed family's constructors with their fields varying
        lexicographically, products and records lexicographically, and
        variants label by label. A binder over an axis, abstract alphabets
        included, has its position already. On ``Int`` the conversion is
        the identity. The numeric and truth types keep their conversions.

        Parameters
        ----------
        authored : surface.LetExprCall
            The call ``int(v)``.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the call.

        Returns
        -------
        Value or None
            The ``Int`` position, the argument itself when it is an
            ``Int``, or None when the argument's type has a conversion of
            its own or is not finite, which the builtin's overloads decide.

        Raises
        ------
        QiecDiagnosticError
            If the argument is a value of an abstract alphabet that is not
            a binder over it, whose position is not known where the
            alphabet is abstract.
        """
        argument = authored.args[0]
        if isinstance(argument, surface.LetExprVar):
            binding = self._axis_binders.get(argument.name)
            if binding is not None:
                return binding.ordinal
        value = self._lower_value(argument, scope, context, static_bindings, (*path, 0))
        type_ = self._value_type(value, context, argument)
        if type_ == INT:
            return value
        if type_ in SCALAR_TYPES.values() or tensor_shape(type_) is not None:
            return None
        try:
            dimension = axis_extent(type_, self._declaration_tables())
        except FiniteAxisError:
            return None
        if isinstance(dimension, AbstractAxisExtent):
            structured = self._structured_position(
                type_, argument, scope, context, static_bindings, path
            )
            if structured is not None:
                return structured
            self._fail(
                argument,
                phrase(
                    mention_axis(type_),
                    " is an abstract alphabet, whose symbols have no known "
                    "position where it is abstract; take `int` of a binder over it",
                ),
                code="qiec-axis",
                operand=type_,
            )
        return self._position_of(dimension, value, argument, path)

    def _lower_unflatten(
        self: _Elaborator,
        authored: surface.LetExprCall,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> Value:
        """Lower ``unflatten(x)``, splitting a product axis into two.

        A named product axis is split into its outermost factor type and the
        product of the rest, read from its type. A positional axis is split
        at the written ``inner`` extent, or ``outer``, or both; an omitted
        factor is the exact quotient of the axis by the written one. The
        two factors take the split axis's place, outer first.

        Parameters
        ----------
        authored : surface.LetExprCall
            The call.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the call.

        Returns
        -------
        Value
            The checked kernel application.

        Raises
        ------
        QiecDiagnosticError
            If the call is malformed, writes a factor of a named axis, omits
            both factors of a positional one, or names factors whose product
            is not the axis.
        """
        names = authored.arg_names or ("",) * len(authored.args)
        operand_node: surface.LetExprNode | None = None
        given: dict[str, KernelOptionValue] = {}
        for name, argument in zip(names, authored.args, strict=True):
            if name in ("", "x"):
                if operand_node is not None:
                    self._fail(
                        authored,
                        "unflatten takes one operand",
                        code="kernel:unflatten:arguments",
                    )
                operand_node = argument
                continue
            if name in given:
                self._fail(
                    authored,
                    f"unflatten's option {name!r} is given twice",
                    code="kernel:unflatten:arguments",
                )
            given[name] = self._kernel_option(
                authored, name, argument, scope, static_bindings
            )
        if operand_node is None:
            self._fail(
                authored,
                "unflatten is missing its operand 'x'",
                code="kernel:unflatten:arity",
            )
        operand = self._lower_value(
            operand_node, scope, context, static_bindings, (*path, 0)
        )
        operand_type = self._value_type(operand, context, operand_node)
        split = tensor_shape(operand_type)
        axis = given.get("axis", -1)
        if split is None or not split[1]:
            self._fail(
                authored,
                f"unflatten splits an axis of a tensor, not "
                f"{self._render(operand_type)}",
                code="kernel:unflatten:operand",
            )
        dimensions = tuple(split[1])
        if (
            not isinstance(axis, int)
            or isinstance(axis, bool)
            or not -len(dimensions) <= axis < len(dimensions)
        ):
            self._fail(
                authored,
                f"unflatten acts at axis {axis!r}, which a tensor of "
                f"{len(dimensions)} axes does not have",
                code="kernel:unflatten:axis",
            )
        dimension = dimensions[axis % len(dimensions)]
        observe_kernel_call(authored, "unflatten", (operand_type,), given)
        given.update(self._unflatten_factors(authored, dimension, given))
        try:
            options = checked_options("unflatten", (operand_type,), given)
            result = kernel_result_type("unflatten", (operand_type,), options)
        except KernelTypeError as error:
            self._fail(
                authored,
                error.message if error.phrase is None else error.phrase,
                code=error.code,
            )
        return TensorKernel(
            kernel="unflatten",
            arguments=(operand,),
            options=options,
            result_type=result,
        )

    def _unflatten_factors(
        self: _Elaborator,
        authored: surface.LetExprCall,
        dimension: IndexTerm,
        given: Mapping[str, KernelOptionValue],
    ) -> dict[str, KernelOptionValue]:
        """The ``outer`` and ``inner`` factors an ``unflatten`` splits into.

        Parameters
        ----------
        authored : surface.LetExprCall
            The call, blamed on failure.
        dimension : IndexTerm
            The axis split.
        given : Mapping[str, KernelOptionValue]
            The options the call wrote.

        Returns
        -------
        dict[str, KernelOptionValue]
            Both factors.

        Raises
        ------
        QiecDiagnosticError
            If a named axis is given a factor or is no product, or a
            positional one is given neither factor or one it is no multiple
            of.
        """
        written = {name: given[name] for name in ("outer", "inner") if name in given}
        if isinstance(dimension, AxisExtent | AbstractAxisExtent):
            if written:
                self._fail(
                    authored,
                    f"unflatten reads the factors of {render_axis(dimension.axis)} "
                    "from its type; outer and inner are written only for a "
                    "positional axis",
                    code="kernel:unflatten:option",
                )
            components = (
                product_components(dimension.axis)
                if isinstance(dimension.axis, TypeExpr.__value__)
                else None
            )
            if components is None:
                self._fail(
                    authored,
                    f"unflatten splits a product axis, and "
                    f"{render_axis(dimension.axis)} is not a product",
                    code="kernel:unflatten:extent",
                )
            rest = (
                components[1] if len(components) == 2 else product_type(*components[1:])
            )
            tables = self._declaration_tables()
            return {
                "outer": axis_extent(cast(AxisType, components[0]), tables),
                "inner": axis_extent(cast(AxisType, rest), tables),
            }
        if not written:
            self._fail(
                authored,
                f"unflatten splits the positional axis {render_static(dimension)} "
                "at a written extent: give inner, outer, or both",
                code="kernel:unflatten:option",
            )
        factors: dict[str, KernelOptionValue] = dict(written)
        for name, other in (("outer", "inner"), ("inner", "outer")):
            if name in factors:
                continue
            known = factors[other]
            quotient = (
                None
                if isinstance(known, bool | int | float | str)
                else divide_indices(dimension, known)
            )
            if quotient is None:
                self._fail(
                    authored,
                    f"unflatten splits {render_static(dimension)}, which is not "
                    f"a multiple of {render_static(cast(IndexTerm, known))}",
                    code="kernel:unflatten:extent",
                )
            factors[name] = quotient
        return factors

    def _tabulate(
        self: _Elaborator,
        binders: tuple[LetAxisBinder, ...],
        body: surface.LetExprNode,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> tuple[Value, TypeExpr]:
        """Nest one comprehension per binder around a body, in written order.

        Parameters
        ----------
        binders : tuple[LetAxisBinder, ...]
            The binders.
        body : surface.LetExprNode
            The entry.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the form.

        Returns
        -------
        tuple[Value, TypeExpr]
            The tabulation, its axes the binders' in written order followed
            by the body's, and its type.

        Raises
        ------
        QiecDiagnosticError
            If an axis is not finite, or a binder of an index sort is read
            as a value.
        """
        names = [binder.name for binder in binders]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            self._fail(
                binders[0],
                f"a tabulation binds {', '.join(repeated)} more than once",
                code="qiec-axis",
            )
        dimensions: list[IndexTerm] = []
        indices: list[Local] = []
        renames: dict[str, surface.LetExprNode] = {}
        values: list[tuple[str, AxisExtent, Local, LetAxisBinder]] = []
        inner = context
        added: list[str] = []
        for position, binder in enumerate(binders):
            dimension = self._axis_dimension(binder.axis, scope, static_bindings)
            dimensions.append(dimension)
            index = Local(
                name=self._fresh_collection_index(
                    inner, (*path, "axis", binder.name, str(position))
                ),
                type=INT,
            )
            inner = inner.extend(index)
            indices.append(index)
            if not isinstance(dimension, AxisExtent | AbstractAxisExtent):
                renames[binder.name] = surface.LetExprVar(
                    name=index.name, line=binder.line, col=binder.col
                )
                self._fin_binders[index.name] = dimension
                continue
            # A binder over an index sort or an abstract alphabet selects
            # and compares positions; only an enumerable type's binder is
            # also a value of that type.
            static = isinstance(dimension, AbstractAxisExtent) or isinstance(
                dimension.axis, UserIndexSort
            )
            fresh = self._shared_local(
                f"axis_{binder.name}",
                INT if static else cast(TypeExpr, dimension.axis),
                inner,
            )
            renames[binder.name] = surface.LetExprVar(
                name=fresh.name, line=binder.line, col=binder.col
            )
            self._axis_binders[fresh.name] = _AxisBinding(
                dimension=dimension, ordinal=Var(local=index)
            )
            added.append(fresh.name)
            if not static:
                assert isinstance(dimension, AxisExtent)
                inner = inner.extend(fresh)
                values.append((fresh.name, dimension, index, binder))
        try:
            lowered = self._lower_value(
                substitute_let_expr(body, renames),
                scope,
                inner,
                static_bindings,
                (*path, "body"),
            )
        finally:
            for name in added:
                self._axis_binders.pop(name, None)
        bindings = [
            LetBinding(
                binder=Local(name=name, type=cast(TypeExpr, dimension.axis)),
                value=self._decode_element(
                    cast(TypeExpr, dimension.axis), Var(local=index), binder, path
                ),
            )
            for name, dimension, index, binder in values
            if _contains_var(lowered, name)
        ]
        body_context = _without(inner, bindings)
        if bindings:
            lowered = self._let(bindings, lowered, body_context, body)
        body_type = self._value_type(lowered, body_context, body)
        value: Value = lowered
        value_type = body_type
        for index, dimension in reversed(tuple(zip(indices, dimensions, strict=True))):
            split = tensor_shape(value_type)
            value_type = (
                tensor_type(value_type, (dimension,))
                if split is None
                else tensor_type(split[0], (dimension, *split[1]))
            )
            value = Comprehension(
                binder=index, extent=dimension, body=value, result_type=value_type
            )
        return value, value_type

    def _lower_tabulation(
        self: _Elaborator,
        authored: LetExprTabulation,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> Value:
        """Lower ``for w : World. e``.

        Parameters
        ----------
        authored : LetExprTabulation
            The tabulation.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the form.

        Returns
        -------
        Value
            The tensor, its axes the binders' in written order followed by
            the body's.
        """
        value, value_type = self._tabulate(
            authored.binders,
            authored.body,
            scope,
            context,
            static_bindings,
            (*path, "for"),
        )
        observer = TABULATION_OBSERVER.get()
        if observer is not None:
            split = tensor_shape(value_type)
            assert split is not None, "a tabulation is a tensor"
            observer(authored.line, authored.col, len(authored.binders), split[1])
        return value

    def _lower_reduction(
        self: _Elaborator,
        authored: LetExprReduction,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> Value:
        """Lower ``op over w : World. e``.

        The body is tabulated over the binders; a scalar body reduces to
        one number, and a tensor body to a tensor over its own axes whose
        entries reduce the binders' axes.

        Parameters
        ----------
        authored : LetExprReduction
            The reduction.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the form.

        Returns
        -------
        Value
            The reduced value.

        Raises
        ------
        QiecDiagnosticError
            If the operator is not a reduction.
        """
        operator = _REDUCTIONS.get(authored.operator)
        if operator is None:
            self._fail(
                authored,
                f"{authored.operator!r} is not a reduction; reduce with "
                f"{', '.join(sorted(_REDUCTIONS))}",
                code="qiec-axis",
            )
        if len(authored.binders) > 1:
            # Each reduction is associative and commutative over equally
            # sized slices, so reducing over several binders is reducing
            # over the first one the reduction over the rest; every kernel
            # reduction then reads a vector.
            return self._lower_reduction(
                authored.with_(
                    binders=authored.binders[:1],
                    body=authored.with_(binders=authored.binders[1:]),
                ),
                scope,
                context,
                static_bindings,
                path,
            )
        reduced = 1
        value, value_type = self._tabulate(
            authored.binders,
            authored.body,
            scope,
            context,
            static_bindings,
            (*path, "over"),
        )
        split = tensor_shape(value_type)
        assert split is not None
        element, dimensions = split
        kept = tuple(dimensions[reduced:])
        if not kept:
            return Reduction(operator=operator, value=value, result_type=element)
        source = self._shared_local("reduce_source", value_type, context)
        outer = context.extend(source)
        targets: list[Local] = []
        for position in range(len(kept)):
            target = Local(
                name=self._fresh_collection_index(
                    outer, (*path, "kept", str(position))
                ),
                type=INT,
            )
            outer = outer.extend(target)
            targets.append(target)
        slices: list[Local] = []
        for position in range(reduced):
            slice_index = Local(
                name=self._fresh_collection_index(
                    outer, (*path, "reduced", str(position))
                ),
                type=INT,
            )
            outer = outer.extend(slice_index)
            slices.append(slice_index)
        entry: Value = Var(local=source)
        for position, local in enumerate((*slices, *targets)):
            rest = tuple(dimensions[position + 1 :])
            entry = Gather(
                value=entry,
                index=Var(local=local),
                result_type=element if not rest else tensor_type(element, rest),
            )
        sliced: Value = entry
        sliced_type: TypeExpr = element
        for local, dimension in reversed(
            tuple(zip(slices, dimensions[:reduced], strict=True))
        ):
            sliced_type = tensor_type(
                element,
                (dimension, *(tensor_shape(sliced_type) or (element, ()))[1]),
            )
            sliced = Comprehension(
                binder=local, extent=dimension, body=sliced, result_type=sliced_type
            )
        result: Value = Reduction(operator=operator, value=sliced, result_type=element)
        result_type: TypeExpr = element
        for local, dimension in reversed(tuple(zip(targets, kept, strict=True))):
            result_type = tensor_type(
                element, (dimension, *(tensor_shape(result_type) or (element, ()))[1])
            )
            result = Comprehension(
                binder=local, extent=dimension, body=result, result_type=result_type
            )
        return self._let(
            (LetBinding(binder=source, value=value),), result, context, authored
        )

    def _case_on_binder(
        self: _Elaborator,
        authored: surface.LetExprCall,
        case: LetExprCaseValue,
        binding: _AxisBinding,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> Value:
        """Apply a case function to a binder ranging over a variant's axis.

        The elements of ``<l1 : A1, ..., ln : An>`` are laid out alternative
        by alternative, so the binder holds the alternative ``li`` exactly
        when its position lies in the range of ``li``'s elements, and its
        payload is then the element of ``Ai`` at the position less the
        range's start. Each branch is evaluated with its payload bound as a
        binder over ``Ai`` at that position, so it selects and compares
        like any binder, and the branches are chosen by the ranges. A
        range's start is the count of the elements before it, a number in
        the program once the alphabets in the variant are known.

        Parameters
        ----------
        authored : surface.LetExprCall
            The application ``f(k)``.
        case : LetExprCaseValue
            The case function ``f`` names.
        binding : _AxisBinding
            The binder ``k``.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the application.

        Returns
        -------
        Value
            The branch at the binder's alternative.

        Raises
        ------
        QiecDiagnosticError
            If the binder does not range over a closed variant, the branches
            do not name each alternative once, or their results differ in
            type.
        """
        axis = binding.dimension.axis
        if not isinstance(axis, VariantType) or not axis.row.closed:
            self._fail(
                authored,
                f"a case function reads the alternative of a variant, and this "
                f"binder ranges over {render_axis(axis)}",
                code="qiec-axis",
            )
        labels = tuple(field.label for field in axis.row.fields)
        branches: dict[str, LetExprCaseBranch] = {}
        for branch in case.branches:
            if branch.label not in labels:
                self._fail(
                    branch,
                    f"{render_axis(axis)} has no alternative {branch.label!r}",
                    code="qiec-axis",
                )
            if branch.label in branches:
                self._fail(
                    branch,
                    f"the case function has two branches for {branch.label!r}",
                    code="qiec-axis",
                )
            branches[branch.label] = branch
        missing = [label for label in labels if label not in branches]
        if missing:
            self._fail(
                authored,
                f"the case function has no branch for {', '.join(missing)} of "
                f"{render_axis(axis)}",
                code="qiec-axis",
            )
        start: Value = self._int(0)
        arms: list[tuple[Value, Value]] = []
        result_type: TypeExpr | None = None
        for field in axis.row.fields:
            branch = branches[field.label]
            ordinal = (
                binding.ordinal
                if start == self._int(0)
                else self._primitive(
                    "sub_int", (binding.ordinal, start), authored, path
                )
            )
            body = self._payload_branch(
                branch,
                field.type,
                ordinal,
                scope,
                context,
                static_bindings,
                (*path, "case", field.label),
            )
            body_type = self._value_type(body, context, branch.body)
            if result_type is None:
                result_type = body_type
            elif body_type != result_type:
                self._fail(
                    branch,
                    f"the branch for {field.label!r} has type "
                    f"{self._render(body_type)}, and an earlier branch "
                    f"{self._render(result_type)}",
                    code="qiec-axis",
                )
            start = self._add_counts(
                start,
                self._axis_count(field.type, branch, context, path),
                authored,
                path,
            )
            arms.append((start, body))
        assert result_type is not None
        result = arms[-1][1]
        for end, body in reversed(arms[:-1]):
            result = ConditionalValue(
                condition=self._primitive(
                    "lt_int", (binding.ordinal, end), authored, path
                ),
                then=body,
                otherwise=result,
                result_type=result_type,
            )
        return result

    def _payload_branch(
        self: _Elaborator,
        branch: LetExprCaseBranch,
        payload: TypeExpr,
        ordinal: Value,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> Value:
        """One branch of a case on an axis binder, its payload a binder.

        Parameters
        ----------
        branch : LetExprCaseBranch
            The branch.
        payload : TypeExpr
            The alternative's payload type.
        ordinal : Value
            The payload's position on the axis of its type.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the branch.

        Returns
        -------
        Value
            The branch's body, its payload bound to the element at the
            position where the body reads it as a value.
        """
        if branch.binder is None:
            return self._lower_value(branch.body, scope, context, static_bindings, path)
        dimension = self._type_dimension(payload, branch)
        static = isinstance(dimension, AbstractAxisExtent) or isinstance(
            dimension.axis, UserIndexSort
        )
        fresh = self._shared_local(
            f"axis_{branch.binder}", INT if static else payload, context
        )
        inner = context if static else context.extend(fresh)
        self._axis_binders[fresh.name] = _AxisBinding(
            dimension=dimension, ordinal=ordinal
        )
        try:
            body = self._lower_value(
                substitute_let_expr(
                    branch.body,
                    {
                        branch.binder: surface.LetExprVar(
                            name=fresh.name, line=branch.line, col=branch.col
                        )
                    },
                ),
                scope,
                inner,
                static_bindings,
                path,
            )
        finally:
            self._axis_binders.pop(fresh.name, None)
        if static or not _contains_var(body, fresh.name):
            return body
        element = LetBinding(
            binder=fresh,
            value=self._decode_element(payload, ordinal, branch, path),
        )
        return self._let((element,), body, context, branch.body)

    def _type_dimension(
        self: _Elaborator, type_: TypeExpr, authored: object
    ) -> AxisExtent | AbstractAxisExtent:
        """The axis a finite type indexes.

        Parameters
        ----------
        type_ : TypeExpr
            A finite type, or one built from abstract alphabets.
        authored : object
            The form that needs it, for the diagnostic.

        Returns
        -------
        AxisExtent or AbstractAxisExtent
            Its extent.

        Raises
        ------
        QiecDiagnosticError
            If the type is not finite.
        """
        try:
            return axis_extent(type_, self._declaration_tables())
        except FiniteAxisError as error:
            self._fail(authored, error.message, code=error.code)

    def _axis_count(
        self: _Elaborator,
        type_: TypeExpr,
        authored: object,
        context: CheckContext,
        path: tuple[str | int, ...],
    ) -> Value:
        """The number of elements of a finite type, as an ``Int``.

        Parameters
        ----------
        type_ : TypeExpr
            A finite type, or one built from abstract alphabets.
        authored : object
            The form that needs it, for diagnostics.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path of the count.

        Returns
        -------
        Value
            A literal for a type whose elements are known, else the sum of
            one per element of its axis, which is the count once its
            alphabets are known.
        """
        dimension = self._type_dimension(type_, authored)
        if isinstance(dimension, AxisExtent):
            return self._int(int(dimension.value))
        index = Local(
            name=self._fresh_collection_index(context, (*path, "count")), type=INT
        )
        ones = Comprehension(
            binder=index,
            extent=dimension,
            body=self._int(1),
            result_type=tensor_type(INT, (dimension,)),
        )
        return Reduction(operator="sum", value=ones, result_type=INT)

    def _add_counts(
        self: _Elaborator,
        left: Value,
        right: Value,
        authored: object,
        path: tuple[str | int, ...],
    ) -> Value:
        """The sum of two ``Int`` counts, folded when both are literals.

        Parameters
        ----------
        left, right : Value
            The counts.
        authored : object
            The source form, for provenance.
        path : tuple[str | int, ...]
            Structural path of the sum.

        Returns
        -------
        Value
            The sum.
        """
        if isinstance(left, LiteralValue) and isinstance(right, LiteralValue):
            return self._int(cast(int, left.value) + cast(int, right.value))
        return self._primitive("add_int", (left, right), authored, path)

    def _compare_elements(
        self: _Elaborator,
        authored: surface.LetExprBinOp,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> Value | None:
        """Compare a binder ranging over a named axis with an element.

        Elements of a finite type are equal exactly when their positions
        on its axis are, so ``w == AllPassed`` compares the binder's
        position with the constant's, and two binders over one axis
        compare their positions.

        Parameters
        ----------
        authored : surface.LetExprBinOp
            An ``==`` or ``!=`` comparison.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the comparison.

        Returns
        -------
        Value or None
            The comparison of positions, or None when neither side is a
            binder over a named axis.

        Raises
        ------
        QiecDiagnosticError
            If the other side is not an element of the binder's axis.
        """
        sides = (authored.left, authored.right)
        bindings = [
            self._axis_binders.get(side.name)
            if isinstance(side, surface.LetExprVar)
            else None
            for side in sides
        ]
        if bindings[0] is None and bindings[1] is None:
            return None
        primitive = "eq_int" if authored.op == "==" else "ne_int"
        if bindings[0] is not None and bindings[1] is not None:
            if bindings[0].dimension != bindings[1].dimension:
                self._fail(
                    authored,
                    f"{render_axis(bindings[0].dimension.axis)} and "
                    f"{render_axis(bindings[1].dimension.axis)} are different axis "
                    "types, whose elements never compare",
                    code="qiec-axis",
                )
            return self._primitive(
                primitive,
                (bindings[0].ordinal, bindings[1].ordinal),
                authored,
                path,
            )
        binder = bindings[0] if bindings[0] is not None else bindings[1]
        assert binder is not None
        other = sides[1] if bindings[0] is not None else sides[0]
        position = self._element_position(
            binder.dimension, other, scope, context, static_bindings, path
        )
        return self._primitive(primitive, (binder.ordinal, position), authored, path)

    def _element_position(
        self: _Elaborator,
        dimension: AxisExtent | AbstractAxisExtent,
        authored: surface.LetExprNode,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> Value:
        """The position of an element of an axis's type on that axis.

        Parameters
        ----------
        dimension : AxisExtent or AbstractAxisExtent
            The axis.
        authored : surface.LetExprNode
            An element: an index sort's constructor, or a value of the
            axis's type.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the element.

        Returns
        -------
        Value
            Its ``Int`` position.

        Raises
        ------
        QiecDiagnosticError
            If it is not an element of the axis's type.
        """
        if isinstance(dimension, AbstractAxisExtent):
            self._fail(
                authored,
                phrase(
                    mention_axis(dimension.axis),
                    " is an abstract alphabet, whose symbols are not known where "
                    "it is abstract; compare a binder over it with another binder "
                    "over it",
                ),
                code="qiec-axis",
                operand=dimension.axis,
            )
        if isinstance(dimension.axis, UserIndexSort):
            if (
                isinstance(authored, surface.LetExprVar)
                and context.local_type(authored.name) is None
                and authored.name in dimension.axis.constructors
            ):
                return self._int(dimension.axis.constructors.index(authored.name))
            self._fail(
                authored,
                f"an element of the index sort {dimension.axis.name} is one of its "
                f"constructors {', '.join(dimension.axis.constructors)}",
                code="qiec-axis",
            )
        value = self._lower_value(
            authored,
            scope,
            context,
            static_bindings,
            path,
            expected=cast(TypeExpr, dimension.axis),
        )
        value_type = self._value_type(value, context, authored)
        if value_type != dimension.axis:
            self._fail(
                authored,
                f"a value of type {self._render(value_type)} is not an element of "
                f"{render_axis(dimension.axis)}",
                code="qiec-axis",
            )
        return self._position_of(dimension, value, authored, path)

    def _lower_axis_selection(
        self: _Elaborator,
        authored: surface.LetExprIndex,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> Value | None:
        """Lower ``t[w, s]`` on a tensor with named axes.

        Parameters
        ----------
        authored : surface.LetExprIndex
            The selection.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the form.

        Returns
        -------
        Value or None
            The selection, or None for a tensor with positional axes only
            selected by positions, which the ordinary gather lowers.

        Raises
        ------
        QiecDiagnosticError
            If an index matches no axis, or its position cannot be computed
            as a pure value.
        """
        array = authored.array
        if not isinstance(array, surface.LetExprVar):
            return None
        array_type = context.local_type(array.name)
        split = tensor_shape(array_type) if array_type is not None else None
        binder_used = any(
            isinstance(index, surface.LetExprVar) and index.name in self._axis_binders
            for index in authored.indices
        )
        if split is None or (not named_dimensions(tuple(split[1])) and not binder_used):
            return None
        assert array_type is not None
        element, dimensions = split
        dimensions = tuple(dimensions)
        if len(authored.indices) > len(dimensions):
            self._fail(
                authored,
                f"{len(authored.indices)} indices select from a tensor of "
                f"{len(dimensions)} axes",
                code="qiec-axis",
            )
        selected: dict[int, Value] = {}
        bindings: list[LetBinding] = []
        outer = context
        observed = AXIS_OBSERVER.get() is not None
        for position, index in enumerate(authored.indices):
            target, ordinal = self._select_axis(
                index,
                dimensions,
                selected,
                scope,
                outer,
                static_bindings,
                (*path, "index", position),
                refused=(
                    partial(
                        self._observe_refused_selection,
                        authored,
                        dimensions,
                        dict(selected),
                        position,
                        scope,
                        outer,
                        static_bindings,
                        path,
                    )
                    if observed
                    else None
                ),
            )
            if not isinstance(ordinal, Var | LiteralValue):
                shared = self._shared_local("axis_position", INT, outer)
                bindings.append(LetBinding(binder=shared, value=ordinal))
                outer = outer.extend(shared)
                ordinal = Var(local=shared)
            selected[target] = ordinal
        observe_selection(authored, dimensions, tuple(selected), self._fin_binders)
        remaining = tuple(
            position for position in range(len(dimensions)) if position not in selected
        )
        frees: dict[int, Local] = {}
        for position in remaining:
            free = Local(
                name=self._fresh_collection_index(
                    outer, (*path, "rest", str(position))
                ),
                type=INT,
            )
            outer = outer.extend(free)
            frees[position] = free
        entry: Value = Var(local=Local(name=array.name, type=array_type))
        for position in range(len(dimensions)):
            rest = dimensions[position + 1 :]
            entry = Gather(
                value=entry,
                index=selected[position]
                if position in selected
                else Var(local=frees[position]),
                result_type=element if not rest else tensor_type(element, rest),
            )
        result: Value = entry
        result_type: TypeExpr = element
        for position in reversed(remaining):
            split_result = tensor_shape(result_type)
            result_type = (
                tensor_type(result_type, (dimensions[position],))
                if split_result is None
                else tensor_type(
                    split_result[0], (dimensions[position], *split_result[1])
                )
            )
            result = Comprehension(
                binder=frees[position],
                extent=dimensions[position],
                body=result,
                result_type=result_type,
            )
        return self._let(bindings, result, context, authored)

    def _select_axis(
        self: _Elaborator,
        index: surface.LetExprNode,
        dimensions: tuple[IndexTerm, ...],
        selected: Mapping[int, Value],
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        refused: Callable[[int], None] | None = None,
    ) -> tuple[int, Value]:
        """Match one index to the axis it selects, passing only apart axes.

        An index selects the first unselected axis of its type. It passes
        an earlier unselected axis only when that axis is
        [`apart`][quivers.qiec.axes.apart] from the axis it selects (for an
        ``Int``, only a closed named axis): an axis that is not apart may
        be the index's type once modules are supplied for a functor's
        parameters, and the index would then select it instead.

        Parameters
        ----------
        index : surface.LetExprNode
            The index as written.
        dimensions : tuple[IndexTerm, ...]
            The tensor's axes, in the order of its type.
        selected : Mapping[int, Value]
            The axes earlier indices selected.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the index.
        refused : Callable[[int], None] or None
            Called with the axis the index matches by type before the
            selection is refused for its order, when an axis observer is
            set.

        Returns
        -------
        tuple[int, Value]
            The axis's position among the dimensions, and the ``Int``
            position the index selects on it.

        Raises
        ------
        QiecDiagnosticError
            If no unselected axis has the index's type, an earlier
            unselected axis is not apart from the one it selects, or the
            index's position is not computable as a pure value.
        """
        position, ordinal = self._match_axis(
            index, dimensions, selected, scope, context, static_bindings, path
        )
        chosen = dimensions[position]
        named = isinstance(chosen, AxisExtent | AbstractAxisExtent)
        for earlier in range(position):
            if earlier in selected:
                continue
            passed = dimensions[earlier]
            if apart(passed, chosen) if named else int_apart(passed):
                continue
            what: tuple[str | Mention, ...] = (
                ("the index selects the axis ", mention_dimension(chosen))
                if named
                else ("an Int selects a positional axis",)
            )
            axes: list[str | Mention] = []
            for item in dimensions:
                axes.extend(
                    (", ", mention_dimension(item))
                    if axes
                    else (mention_dimension(item),)
                )
            if refused is not None:
                refused(position)
            self._fail(
                index,
                phrase(
                    *what,
                    " of this tensor's axes [",
                    *axes,
                    "] after passing ",
                    mention_dimension(passed),
                    ", which may be the same "
                    f"{'type' if named else 'kind of axis'} once modules are "
                    "supplied for a functor's parameters, and would then be "
                    "selected instead; write the indices in the order of the "
                    "tensor's axes",
                ),
                code="qiec-axis",
            )
        return position, ordinal

    def _observe_refused_selection(
        self: _Elaborator,
        authored: surface.LetExprIndex,
        dimensions: tuple[IndexTerm, ...],
        selected: dict[int, Value],
        written: int,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        matched: int,
    ) -> None:
        """Tell the axis observer about a selection refused for its order.

        Each index is given the axis it matches by type alone, with no
        apartness check: the indices before the refused one keep the axes
        they selected, the refused one has the axis it matched, and each
        later one is matched among the axes still free, up to the first
        that matches no axis, which and every index after it has no axis.

        Parameters
        ----------
        authored : surface.LetExprIndex
            The selection.
        dimensions : tuple[IndexTerm, ...]
            The tensor's axes, in the order of its type.
        selected : dict[int, Value]
            The axes the indices before the refused one selected.
        written : int
            The refused index's written position.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the selection.
        matched : int
            The axis the refused index matches by type.
        """
        taken: dict[int, Value] = {**selected, matched: self._int(0)}
        positions: list[int | None] = [*selected, matched]
        for later in range(written + 1, len(authored.indices)):
            try:
                position, ordinal = self._match_axis(
                    authored.indices[later],
                    dimensions,
                    taken,
                    scope,
                    context,
                    static_bindings,
                    (*path, "index", later),
                )
            except QiecDiagnosticError:
                break
            taken[position] = ordinal
            positions.append(position)
        positions.extend([None] * (len(authored.indices) - len(positions)))
        observe_selection(authored, dimensions, tuple(positions), self._fin_binders)

    def _match_axis(
        self: _Elaborator,
        index: surface.LetExprNode,
        dimensions: tuple[IndexTerm, ...],
        selected: Mapping[int, Value],
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> tuple[int, Value]:
        """Find the first unselected axis of an index's type, and its position.

        Parameters
        ----------
        index : surface.LetExprNode
            The index as written.
        dimensions : tuple[IndexTerm, ...]
            The tensor's axes, in the order of its type.
        selected : Mapping[int, Value]
            The axes earlier indices selected.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the index.

        Returns
        -------
        tuple[int, Value]
            The axis's position among the dimensions, and the ``Int``
            position the index selects on it.

        Raises
        ------
        QiecDiagnosticError
            If no unselected axis has the index's type, or the index's
            position is not computable as a pure value.
        """
        free = [
            position for position in range(len(dimensions)) if position not in selected
        ]
        rendered = ", ".join(axis_name(item) for item in dimensions)
        if isinstance(index, surface.LetExprVar):
            binding = self._axis_binders.get(index.name)
            if binding is not None:
                for position in free:
                    if dimensions[position] == binding.dimension:
                        return position, binding.ordinal
                axes: list[str | Mention] = []
                for item in dimensions:
                    axes.extend(
                        (", ", mention_dimension(item))
                        if axes
                        else (mention_dimension(item),)
                    )
                self._fail(
                    index,
                    phrase(
                        mention_axis(binding.dimension.axis),
                        " is not a free axis of this tensor's axes [",
                        *axes,
                        "]",
                    ),
                    code="qiec-axis",
                )
            if context.local_type(index.name) is None:
                for position in free:
                    dimension = dimensions[position]
                    if (
                        isinstance(dimension, AxisExtent)
                        and isinstance(dimension.axis, UserIndexSort)
                        and index.name in dimension.axis.constructors
                    ):
                        return position, LiteralValue(
                            value=dimension.axis.constructors.index(index.name),
                            type=INT,
                        )
                symbols = [
                    position
                    for position in free
                    if isinstance(dimensions[position], AxisExtent)
                    and expected_symbol(
                        self, index.name, cast(TypeExpr, dimensions[position].axis)
                    )
                    is not None
                ]
                if len(symbols) > 1:
                    self._fail(
                        index,
                        f"{index.name!r} is a symbol of more than one of this "
                        f"tensor's axes [{rendered}]; qualify it with its object",
                        code="qiec-axis",
                    )
                if symbols:
                    dimension = cast(AxisExtent, dimensions[symbols[0]])
                    value = self._lower_value(
                        index,
                        scope,
                        context,
                        static_bindings,
                        path,
                        expected=cast(TypeExpr, dimension.axis),
                    )
                    return symbols[0], self._position_of(dimension, value, index, path)
        if isinstance(index, LetExprInjection) or any(
            name in self._axis_binders for name in free_let_names(index)
        ):
            matches = [
                (position, structured)
                for position in free
                if isinstance(dimensions[position], AxisExtent | AbstractAxisExtent)
                and (
                    structured := self._structured_position(
                        cast(TypeExpr, dimensions[position].axis),
                        index,
                        scope,
                        context,
                        static_bindings,
                        path,
                    )
                )
                is not None
            ]
            if len(matches) > 1:
                self._fail(
                    index,
                    f"the index is an element of more than one of this tensor's "
                    f"axes [{rendered}]",
                    code="qiec-axis",
                )
            if matches:
                return matches[0]
        value = self._lower_value(index, scope, context, static_bindings, path)
        value_type = self._value_type(value, context, index)
        if value_type == INT:
            for position in free:
                if not isinstance(
                    dimensions[position], AxisExtent | AbstractAxisExtent
                ):
                    return position, value
            self._fail(
                index,
                f"an Int selects a positional axis, and this tensor's axes "
                f"[{rendered}] have none left; a named axis is selected by a value "
                "of its type",
                code="qiec-axis",
            )
        for position in free:
            dimension = dimensions[position]
            if isinstance(dimension, AxisExtent) and dimension.axis == value_type:
                return position, self._position_of(dimension, value, index, path)
        self._fail(
            index,
            f"an index of type {self._render(value_type)} selects none of this "
            f"tensor's axes [{rendered}]",
            code="qiec-axis",
        )

    def _structured_position(
        self: _Elaborator,
        axis: TypeExpr,
        authored: surface.LetExprNode,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> Value | None:
        """The position of an element built around binders, from its structure.

        ``<l = c>`` with ``c`` a binder over the payload type of ``l`` is at
        the start of ``l``'s range plus ``c``'s position; a constructor
        applied to binders is at the start of its constructor's range plus
        the mixed-radix combination of its fields' positions, and so is a
        tuple of them. The positions are known without decoding any value,
        so the binders may range over abstract alphabets.

        Parameters
        ----------
        axis : TypeExpr
            The type the element is matched against.
        authored : surface.LetExprNode
            The element as written.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the element.

        Returns
        -------
        Value or None
            The ``Int`` position, or None when the form is not an element of
            the type built this way.
        """
        if isinstance(authored, surface.LetExprVar):
            binding = self._axis_binders.get(authored.name)
            if binding is not None:
                return binding.ordinal if binding.dimension.axis == axis else None
        if not any(name in self._axis_binders for name in free_let_names(authored)):
            if isinstance(authored, LetExprInjection) and not (
                isinstance(axis, VariantType) and authored.label in axis.row.labels
            ):
                return None
            dimension = self._type_dimension(axis, authored)
            if not isinstance(dimension, AxisExtent):
                return None
            value = self._lower_value(
                authored, scope, context, static_bindings, path, expected=axis
            )
            if self._value_type(value, context, authored) != axis:
                return None
            return self._position_of(dimension, value, authored, path)
        parts: tuple[surface.LetExprNode, ...]
        types: tuple[TypeExpr, ...]
        start: Value = self._int(0)
        if isinstance(authored, LetExprInjection):
            if not isinstance(axis, VariantType):
                return None
            fields = {field.label: field for field in axis.row.fields}
            if authored.label not in fields or authored.payload is None:
                return None
            for field in axis.row.fields:
                if field.label == authored.label:
                    break
                start = self._add_counts(
                    start,
                    self._axis_count(field.type, authored, context, path),
                    authored,
                    path,
                )
            parts = (authored.payload,)
            types = (fields[authored.label].type,)
        elif isinstance(authored, surface.LetExprTuple):
            components = product_components(axis)
            if components is None or len(components) != len(authored.items):
                return None
            parts, types = authored.items, components
        elif isinstance(authored, surface.LetExprCall) and isinstance(
            axis, TypeApplication
        ):
            family = family_of(axis, self._declaration_tables())
            if family is None or not family.closed:
                return None
            chosen: tuple[TypeExpr, ...] | None = None
            for identity in family.constructors:
                constructor = self._declaration_tables().constructors[identity]
                fields_of = constructor_field_types(family, constructor, axis)
                if constructor.name == authored.func:
                    chosen = fields_of
                    break
                count: Value = self._int(1)
                for field_type in fields_of:
                    count = self._multiply_counts(
                        count,
                        self._axis_count(field_type, authored, context, path),
                        authored,
                        path,
                    )
                start = self._add_counts(start, count, authored, path)
            if chosen is None or len(chosen) != len(authored.args):
                return None
            parts, types = authored.args, chosen
        else:
            return None
        rank: Value | None = None
        for position, (part, part_type) in enumerate(zip(parts, types, strict=True)):
            inner = self._structured_position(
                part_type,
                part,
                scope,
                context,
                static_bindings,
                (*path, position),
            )
            if inner is None:
                return None
            rank = (
                inner
                if rank is None
                else self._add_counts(
                    self._multiply_counts(
                        rank,
                        self._axis_count(part_type, part, context, path),
                        authored,
                        path,
                    ),
                    inner,
                    authored,
                    path,
                )
            )
        assert rank is not None
        return self._add_counts(start, rank, authored, path)

    def _multiply_counts(
        self: _Elaborator,
        left: Value,
        right: Value,
        authored: object,
        path: tuple[str | int, ...],
    ) -> Value:
        """The product of two ``Int`` counts, folded when both are literals.

        Parameters
        ----------
        left, right : Value
            The counts.
        authored : object
            The source form, for provenance.
        path : tuple[str | int, ...]
            Structural path of the product.

        Returns
        -------
        Value
            The product.
        """
        if isinstance(left, LiteralValue) and isinstance(right, LiteralValue):
            return self._int(cast(int, left.value) * cast(int, right.value))
        return self._primitive("mul_int", (left, right), authored, path)

    def _position_of(
        self: _Elaborator,
        dimension: AxisExtent,
        value: Value,
        authored: surface.LetExprNode,
        path: tuple[str | int, ...],
    ) -> Value:
        """The position of a value on the axis of its type.

        Parameters
        ----------
        dimension : AxisExtent
            The axis.
        value : Value
            A value of the axis's type.
        authored : surface.LetExprNode
            The index as written.
        path : tuple[str | int, ...]
            Structural path of the index.

        Returns
        -------
        Value
            An ``Int`` literal for a closed value, else the position
            computed from the value's parts.

        Raises
        ------
        QiecDiagnosticError
            If the value is not closed and its type has an alternative
            whose choice only a case analysis can read.
        """
        tree = self._element_tree(value)
        if tree is not None:
            try:
                return LiteralValue(
                    value=element_ordinal(dimension.axis, tree, self.registry),
                    type=INT,
                )
            except FiniteAxisError as error:
                self._fail(authored, error.message, code=error.code)
        return self._encode_element(
            cast(TypeExpr, dimension.axis), value, authored, path
        )

    def _element_tree(self: _Elaborator, value: Value) -> ElementTree | None:
        """The element a closed value denotes.

        Parameters
        ----------
        value : Value
            A lowered value.

        Returns
        -------
        ElementTree or None
            Its structure when it is built from literals, constructors,
            tuples, records, and injections alone; None otherwise.
        """
        if isinstance(value, LiteralValue):
            if value.type == BOOL and isinstance(value.value, bool):
                return ElementTree(kind="bool", head="true" if value.value else "false")
            if value.type == UNIT:
                return ElementTree(kind="unit")
            return None
        if isinstance(value, ConstructorValue):
            parts = tuple(self._element_tree(field) for field in value.fields)
            if any(part is None for part in parts):
                return None
            constructor = self.registry.constructors.get(value.constructor)
            if constructor is None:
                return None
            return ElementTree(
                kind="constructor",
                head=constructor.name,
                parts=cast(tuple[ElementTree, ...], parts),
            )
        if isinstance(value, TupleValue):
            parts = tuple(self._element_tree(item) for item in value.items)
            if any(part is None for part in parts):
                return None
            return ElementTree(kind="tuple", parts=cast(tuple[ElementTree, ...], parts))
        if isinstance(value, RecordValue):
            parts = tuple(self._element_tree(field.value) for field in value.fields)
            if any(part is None for part in parts):
                return None
            return ElementTree(
                kind="record",
                labels=tuple(field.label for field in value.fields),
                parts=cast(tuple[ElementTree, ...], parts),
            )
        if isinstance(value, VariantInjection):
            payload = self._element_tree(value.payload)
            if payload is None:
                return None
            return ElementTree(kind="variant", head=value.label, parts=(payload,))
        return None

    def _int(self: _Elaborator, number: int) -> LiteralValue:
        """An ``Int`` literal.

        Parameters
        ----------
        number : int
            The number.

        Returns
        -------
        LiteralValue
            The literal.
        """
        return LiteralValue(value=number, type=INT)

    def _encode_element(
        self: _Elaborator,
        axis: TypeExpr,
        value: Value,
        authored: surface.LetExprNode,
        path: tuple[str | int, ...],
    ) -> Value:
        """The position of a run-time value of a finite type, by arithmetic.

        Parameters
        ----------
        axis : TypeExpr
            The value's type.
        value : Value
            The value.
        authored : surface.LetExprNode
            The source form, for diagnostics and provenance.
        path : tuple[str | int, ...]
            Structural path of the position.

        Returns
        -------
        Value
            The ``Int`` position: a Boolean read as ``0`` or ``1``, and the
            mixed-radix combination of a tuple's or a record's parts.

        Raises
        ------
        QiecDiagnosticError
            If the type has a family, a variant, or an index sort in it: a
            run-time value of one is read only by a case analysis, which a
            pure value cannot perform.
        """
        if axis == BOOL:
            return self._primitive("bool_to_int", (value,), authored, path)
        if axis == UNIT:
            return self._int(0)
        parts: list[tuple[TypeExpr, Value]] = []
        if isinstance(axis, RecordType):
            parts = [
                (
                    field.type,
                    FieldProjection(
                        record=value, label=field.label, result_type=field.type
                    ),
                )
                for field in axis.row.fields
            ]
        elif (components := product_components(axis)) is not None:
            parts = [
                (
                    component,
                    Projection(value=value, position=position, result_type=component),
                )
                for position, component in enumerate(components)
            ]
        else:
            self._fail(
                authored,
                f"the position of a run-time value of {render_axis(axis)} is read "
                "by a case analysis, which a pure value cannot perform; select "
                f"with a binder ranging over {render_axis(axis)}, or with a "
                "constructed value",
                code="qiec-axis",
            )
        rank: Value = self._int(0)
        for position, (part_type, part) in enumerate(parts):
            count = axis_cardinality(part_type, self.registry)
            encoded = self._encode_element(part_type, part, authored, (*path, position))
            rank = (
                encoded
                if position == 0
                else self._primitive(
                    "add_int",
                    (
                        self._primitive(
                            "mul_int", (rank, self._int(count)), authored, path
                        ),
                        encoded,
                    ),
                    authored,
                    path,
                )
            )
        return rank

    def _decode_element(
        self: _Elaborator,
        axis: TypeExpr,
        ordinal: Value,
        authored: object,
        path: tuple[str | int, ...],
    ) -> Value:
        """The element of a finite type at a run-time position.

        Parameters
        ----------
        axis : TypeExpr
            The finite type.
        ordinal : Value
            The ``Int`` position.
        authored : object
            The source form, for provenance.
        path : tuple[str | int, ...]
            Structural path of the position.

        Returns
        -------
        Value
            The element: a Boolean comparison, a tuple or record of the
            parts' elements at the mixed-radix digits, or a choice among a
            family's constructors or a variant's labels by the position's
            range.
        """
        if axis == BOOL:
            return self._primitive("ne_int", (ordinal, self._int(0)), authored, path)
        if axis == UNIT:
            return LiteralValue(value=None, type=UNIT)
        if isinstance(axis, RecordType):
            types = tuple(field.type for field in axis.row.fields)
            digits = self._digits(types, ordinal, authored, path)
            return RecordValue(
                fields=tuple(
                    RecordFieldValue(
                        label=field.label,
                        value=self._decode_element(
                            field.type, digit, authored, (*path, field.label)
                        ),
                    )
                    for field, digit in zip(axis.row.fields, digits, strict=True)
                ),
                result_type=axis,
            )
        if isinstance(axis, VariantType):
            choices = tuple(
                (
                    axis_cardinality(field.type, self.registry),
                    lambda offset, field=field: VariantInjection(
                        label=field.label,
                        payload=self._decode_element(
                            field.type, offset, authored, (*path, field.label)
                        ),
                        result_type=axis,
                    ),
                )
                for field in axis.row.fields
            )
            return self._choose(axis, ordinal, choices, authored, path)
        components = product_components(axis)
        if components is not None:
            types = components
            digits = self._digits(types, ordinal, authored, path)
            return TupleValue(
                items=tuple(
                    self._decode_element(item, digit, authored, (*path, position))
                    for position, (item, digit) in enumerate(
                        zip(types, digits, strict=True)
                    )
                ),
                result_type=axis,
            )
        family = (
            family_of(axis, self.registry)
            if isinstance(axis, TypeApplication)
            else None
        )
        if family is None or not isinstance(axis, TypeApplication):
            raise FiniteAxisError(f"{render_axis(axis)} has no run-time elements")
        options: list[tuple[int, Callable[[Value], Value]]] = []
        for identity in family.constructors:
            constructor = self.registry.constructors[identity]
            fields = constructor_field_types(family, constructor, axis)
            count = 1
            for field in fields:
                count *= axis_cardinality(field, self.registry)
            options.append(
                (
                    count,
                    lambda offset, constructor=constructor, fields=fields: (
                        ConstructorValue(
                            constructor=constructor.id,
                            static_arguments=axis.arguments,
                            fields=self._digits_decoded(fields, offset, authored, path),
                            result_type=axis,
                        )
                    ),
                )
            )
        return self._choose(axis, ordinal, tuple(options), authored, path)

    def _digits(
        self: _Elaborator,
        types: tuple[TypeExpr, ...],
        ordinal: Value,
        authored: object,
        path: tuple[str | int, ...],
    ) -> tuple[Value, ...]:
        """The mixed-radix digits of a position over component types.

        Parameters
        ----------
        types : tuple[TypeExpr, ...]
            The components, the first the slowest.
        ordinal : Value
            The ``Int`` position.
        authored : object
            The source form, for provenance.
        path : tuple[str | int, ...]
            Structural path of the position.

        Returns
        -------
        tuple[Value, ...]
            Each component's position.
        """
        counts = [axis_cardinality(item, self.registry) for item in types]
        digits: list[Value] = []
        for position, count in enumerate(counts):
            stride = 1
            for later in counts[position + 1 :]:
                stride *= later
            digit: Value = ordinal
            if stride != 1:
                digit = self._primitive(
                    "div_int", (digit, self._int(stride)), authored, path
                )
            if position != 0:
                digit = self._primitive(
                    "mod_int", (digit, self._int(count)), authored, path
                )
            digits.append(digit)
        return tuple(digits)

    def _digits_decoded(
        self: _Elaborator,
        types: tuple[TypeExpr, ...],
        ordinal: Value,
        authored: object,
        path: tuple[str | int, ...],
    ) -> tuple[Value, ...]:
        """The elements of component types at a position's digits.

        Parameters
        ----------
        types : tuple[TypeExpr, ...]
            A constructor's field types.
        ordinal : Value
            The position among the constructor's elements.
        authored : object
            The source form, for provenance.
        path : tuple[str | int, ...]
            Structural path of the position.

        Returns
        -------
        tuple[Value, ...]
            Each field's value.
        """
        return tuple(
            self._decode_element(item, digit, authored, (*path, position))
            for position, (item, digit) in enumerate(
                zip(types, self._digits(types, ordinal, authored, path), strict=True)
            )
        )

    def _choose(
        self: _Elaborator,
        axis: TypeExpr,
        ordinal: Value,
        options: tuple[tuple[int, Callable[[Value], Value]], ...],
        authored: object,
        path: tuple[str | int, ...],
    ) -> Value:
        """Choose among alternatives by the range a position falls in.

        Parameters
        ----------
        axis : TypeExpr
            The sum type.
        ordinal : Value
            The ``Int`` position.
        options : tuple[tuple[int, Callable[[Value], Value]], ...]
            Each alternative's number of elements, the width of its range,
            and the element at an offset into that range.
        authored : object
            The source form, for provenance.
        path : tuple[str | int, ...]
            Structural path of the position.

        Returns
        -------
        Value
            A conditional selecting the alternative whose range holds the
            position, built from the last alternative outward.
        """
        starts: list[int] = []
        start = 0
        for count, _ in options:
            starts.append(start)
            start += count
        result: Value | None = None
        for (count, build), begin in reversed(tuple(zip(options, starts, strict=True))):
            offset = (
                ordinal
                if begin == 0
                else self._primitive(
                    "sub_int", (ordinal, self._int(begin)), authored, path
                )
            )
            chosen = build(offset)
            if result is None:
                result = chosen
                continue
            end = begin + count
            result = ConditionalValue(
                condition=self._primitive(
                    "lt_int", (ordinal, self._int(end)), authored, path
                ),
                then=chosen,
                otherwise=result,
                result_type=axis,
            )
        assert result is not None
        return result


def _without(context: CheckContext, bindings: list[LetBinding]) -> CheckContext:
    """A context with the locals some bindings introduce removed.

    Parameters
    ----------
    context : CheckContext
        Value bindings in scope, including the bindings' binders.
    bindings : list[LetBinding]
        The bindings a `LetValue` will introduce.

    Returns
    -------
    CheckContext
        The context the `LetValue` itself is checked in.
    """
    names = {binding.binder.name for binding in bindings}
    return context.with_(
        locals=tuple(local for local in context.locals if local.name not in names)
    )


__all__: list[str] = [
    "AXIS_OBSERVER",
    "OBSERVED_KERNELS",
    "TABULATION_OBSERVER",
    "AxisObservation",
    "AxisObserver",
    "KernelCallObservation",
    "SelectedIndex",
    "SelectionObservation",
    "TabulationObserver",
    "WrittenOption",
    "observe_kernel_call",
    "observe_selection",
]
