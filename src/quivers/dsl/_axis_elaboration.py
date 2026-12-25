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

from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from typing import TYPE_CHECKING, NoReturn, cast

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
    expected_symbol,
    index_sort_named,
    symbol_family,
)
from quivers.dsl._row_elaboration import _RowElaboration
from quivers.dsl.let_expr_traversal import free_let_names, substitute_let_expr
from quivers.qiec._models import QiecModel
from quivers.qiec.abstract_families import enumerable
from quivers.qiec.index_sort_types import finite_index_sort
from quivers.qiec.axes import (
    ElementTree,
    FiniteAxisError,
    axis_cardinality,
    axis_dimension,
    axis_extent,
    apart,
    axis_size,
    constructor_field_types,
    dimension_size,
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
from quivers.qiec.kinds import NAT, IndexBinder, Telescope, TypeBinder
from quivers.qiec.terms import (
    Comprehension,
    ConditionalValue,
    ConstructorValue,
    FieldProjection,
    Gather,
    LetBinding,
    LetValue,
    FromOrdinal,
    LiteralValue,
    Local,
    Ordinal,
    PrimitiveApplication,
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
    SumInjection,
)
from quivers.qiec.phrases import (
    Mention,
    Phrase,
    joined,
    mention_axis,
    mention_dimension,
    mention_size,
    mention_static,
    mention_type,
    phrase,
)
from quivers.qiec.types import (
    axis_name,
    BOOL,
    REAL,
    COMPLEX,
    INT,
    SCALAR_TYPES,
    STRING,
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
    fin_extent,
    fin_type,
    multiply_indices,
    product_type,
    sum_summands,
    sum_type,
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
        the selection rule matched the index to; ``None`` when the rule
        refused the selection at this index or an earlier one.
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
    binder_axes: Mapping[str, TypeExpr],
) -> None:
    """Tell the axis observer, if one is set, about a selection.

    A refused selection is observed just before its refusal, with no
    position for the index refused and the indices after it.

    Parameters
    ----------
    authored : surface.LetExprIndex
        The selection.
    dimensions : tuple[IndexTerm, ...]
        The selected value's dimensions, in layout order.
    positions : tuple[int | None, ...]
        The axis each index selects, in written order; ``None`` from the
        refused index on.
    binder_axes : Mapping[str, TypeExpr]
        The type ``Fin e`` of each binder over a positional axis in scope,
        by the name its body reads it through.
    """
    observer = AXIS_OBSERVER.get()
    if observer is None:
        return
    indices: list[SelectedIndex] = []
    for index, position in zip(authored.indices, positions, strict=True):
        indices.append(
            SelectedIndex(
                position=position,
                binder_axis=binder_axes.get(index.name)
                if isinstance(index, surface.LetExprVar)
                else None,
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
    """A binder ranging over an axis: a named one, or the axis over ``Fin e``.

    A tabulation or reduction binds each element of its axis in turn, and a
    collection operation reads each item along a tensor's leading axis.

    Parameters
    ----------
    dimension
        The axis it ranges over: a named extent, or the plain extent ``e``
        of the axis over ``Fin e``.
    ordinal
        The ``Int`` holding the binder's position on the axis: a local, a
        literal position for an item a collection operation unrolls, or
        the position within an alternative of a binder a case refines.
    written
        The binder's name as written, for a diagnostic; None for the
        binder of a collection operation, which is never written.
    """

    dimension: IndexTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    ordinal: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    written: str | None = None

    @property
    def element(self) -> TypeExpr:
        """The type of the binder's elements.

        Returns
        -------
        TypeExpr
            The named axis's type, or ``Fin e`` for the axis over it.
        """
        if isinstance(self.dimension, AxisExtent | AbstractAxisExtent):
            return cast(TypeExpr, self.dimension.axis)
        return fin_type(self.dimension)


def _free_var_names(value: object) -> set[str]:
    """The names of the locals a lowered term reads.

    Parameters
    ----------
    value : object
        A kernel term.

    Returns
    -------
    set[str]
        The name of every local a `Var` in it reads.
    """
    found: set[str] = set()
    stack: list[object] = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, Var):
            found.add(node.local.name)
        elif isinstance(node, tuple):
            stack.extend(node)
        elif isinstance(node, QiecModel):
            stack.extend(getattr(node, field) for field in type(node).__field_specs__)
    return found


def _term_type(value: Value) -> TypeExpr:
    """The type a lowered value records.

    Parameters
    ----------
    value : Value
        A kernel value.

    Returns
    -------
    TypeExpr
        A local's type, a literal's type, or the value's result type.
    """
    if isinstance(value, Var):
        return value.local.type
    if isinstance(value, LiteralValue):
        return value.type
    recorded: TypeExpr | None = getattr(value, "result_type", None)
    assert recorded is not None, "every compound value records its type"
    return recorded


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


def _mention_dimensions(dimensions: tuple[IndexTerm, ...]) -> list[str | Mention]:
    """Mentions of a tensor's dimensions, separated by commas.

    Parameters
    ----------
    dimensions : tuple[IndexTerm, ...]
        The dimensions, in layout order.

    Returns
    -------
    list[str | Mention]
        The pieces of a phrase listing them.
    """
    pieces: list[str | Mention] = []
    for item in dimensions:
        pieces.extend(
            (", ", mention_dimension(item)) if pieces else (mention_dimension(item),)
        )
    return pieces


def _named_axis_remedy(
    dimensions: tuple[IndexTerm, ...], free: Sequence[int]
) -> tuple[str | Mention, ...]:
    """How the next free named axis is read where an ``Int`` was written.

    The axis is read at an element of its type, which ``from_int`` gives
    for a position, or is made the positional axis of its size by
    ``reindex_axis``, whose ``Int`` positions are the element's positions.

    Parameters
    ----------
    dimensions : tuple[IndexTerm, ...]
        The tensor's axes, in the order of its type.
    free : Sequence[int]
        The places of the unselected axes, in order; every one named.

    Returns
    -------
    tuple[str | Mention, ...]
        The remedy, as phrase pieces; none when no axis is left.
    """
    if not free:
        return ()
    place = free[0]
    dimension = cast(AxisExtent | AbstractAxisExtent, dimensions[place])
    pieces: list[str | Mention] = [
        ": the next, ",
        mention_dimension(dimension),
        ", is read at an element of its type, such as `from_int[",
        mention_axis(dimension.axis),
        "](k)` at the position k",
    ]
    if product_components(dimension.axis) is not None:
        pieces.append(" or a tuple of elements of its factors")
    pieces.extend(
        (
            ", or at the Int position k once it is made positional by `reindex_axis[Fin ",
            mention_size(dimension_size(dimension)),
            f"](..., axis={place})`",
        )
    )
    return tuple(pieces)


type _SelectionFrame = tuple[
    surface.LetExprIndex, tuple[IndexTerm, ...], dict[int, int]
]
"""A selection being matched: the form, the selected value's dimensions,
and the axis each index matched so far selects, by written position."""


class _AxisElaboration:
    """Tensors indexed by finite types, mixed into the elaborator.

    Attributes
    ----------
    _axis_binders : dict[str, _AxisBinding]
        The binders of the enclosing tabulations and reductions, by the
        fresh name their body reads them through.
    _selections : list[_SelectionFrame]
        The selections being matched, innermost last: each with the axis
        every index matched so far selects, by written position.
    """

    _axis_binders: dict[str, _AxisBinding]
    _selections: list[_SelectionFrame]
    _inspection_sites: dict[int, object]

    def _init_axes(self: _Elaborator) -> None:
        """Start with no axis binder in scope and no selection open."""
        self._axis_binders = {}
        self._selections = []
        self._inspection_sites = {}

    def _positional_inspections(
        self: _Elaborator,
        body: Value,
        positions: Mapping[str, str],
        decoded: Mapping[str, tuple[str, Value]],
        context: CheckContext,
        path: tuple[str | int, ...],
    ) -> Value:
        """Read the structure of a value that varies with a binder by its position.

        The element of a finite type at a position is a choice among the
        type's elements by the position, and where the type's elements
        differ in structure (a family, a variant, a sum, an abstract
        alphabet, or a record or product holding one) it is a choice among
        structures. A tabulation or a case evaluates its body at every
        position at once, where such a choice has no tensor form. Every
        inspection of such a value thus reads its position instead, which
        does: an element of a finite type is determined by its position, so
        its position (an ``Ordinal``) is the position itself, computed from
        the value's parts in the mixed-radix order of its type, and its
        structural comparison is the comparison of positions. A comparison
        at a family with no positional form compares constructor by
        constructor and field by field. A value varies so when it reads a
        binder decoded into such an element, or holds a choice among such
        elements by a condition that reads a binder's position, directly or
        through a binding of the body that does; a binding left unread by
        the positions is dropped.

        Parameters
        ----------
        body : Value
            The lowered body of the tabulation or the case branch.
        positions : Mapping[str, str]
            Each local holding a binder's position, to the binder's name as
            written.
        decoded : Mapping[str, tuple[str, Value]]
            Each binder decoded into an element whose structure varies with
            its position, by the local the body reads it through, to its
            name as written and its ``Int`` position.
        context : CheckContext
            Value bindings in scope around the body.
        path : tuple[str | int, ...]
            Structural path of the body.

        Returns
        -------
        Value
            The body, every such inspection read by positions.

        Raises
        ------
        QiecDiagnosticError
            With code ``qiec-axis``, at the position taken or the
            comparison, naming the binder as written, when the inspected
            value is built by a form whose position is not computed from its
            parts, such as a selection by the element itself.
        """
        positional: dict[str, str] = dict(positions)
        varying: dict[str, str] = {
            name: written for name, (written, _) in decoded.items()
        }
        held: dict[str, Value] = {
            name: position for name, (_, position) in decoded.items()
        }
        bound: dict[str, Value] = {}

        def reads(value: object, names: Mapping[str, str]) -> str | None:
            """The binder a term reads through one of the given locals.

            Parameters
            ----------
            value : object
                A term of the body.
            names : Mapping[str, str]
                Locals, to the binder's name as written.

            Returns
            -------
            str or None
                The binder's name as written, or None when it reads none.
            """
            for name, written in names.items():
                if _contains_var(value, name):
                    return written
            return None

        def varies(value: object) -> str | None:
            """The binder with whose position a term's structure varies.

            Parameters
            ----------
            value : object
                A term of the body.

            Returns
            -------
            str or None
                The binder's name as written, or None when the term's
                structure is the same at every position.
            """
            written = reads(value, varying)
            if written is not None:
                return written
            stack: list[object] = [value]
            while stack:
                node = stack.pop()
                if isinstance(node, ConditionalValue) and not self._uniform_element(
                    node.result_type
                ):
                    written = reads(node.condition, positional)
                    if written is not None:
                        return written
                if isinstance(node, FromOrdinal) and not self._uniform_element(
                    node.result_type
                ):
                    written = reads(node.value, positional)
                    if written is not None:
                        return written
                if isinstance(node, tuple):
                    stack.extend(node)
                elif isinstance(node, QiecModel):
                    stack.extend(
                        getattr(node, field) for field in type(node).__field_specs__
                    )
            return None

        def moving(value: object) -> str | None:
            """The binder with whose position a term varies, in structure or number.

            Parameters
            ----------
            value : object
                A term of the body.

            Returns
            -------
            str or None
                The binder's name as written, or None when the term is the
                same at every position.
            """
            written = varies(value)
            return written if written is not None else reads(value, positional)

        def refuse(node: Value, written: str, inspection: str) -> NoReturn:
            """Refuse an inspection of a varying value that has no position.

            Parameters
            ----------
            node : Value
                The inspection.
            written : str
                The binder's name as written.
            inspection : str
                What the inspection does, as the refusal names it.

            Raises
            ------
            QiecDiagnosticError
                Always.
            """
            site = self._inspection_sites.get(id(node))
            assert site is not None, "an inspection of a named type is lowered"
            self._fail(
                site,
                f"this {inspection} reads the structure of a value built from "
                f"{written}, which varies with {written} across the positions "
                f"{written} ranges over, and the value is built by a form "
                f"whose position is not computed from its parts, so a "
                f"tabulation or a case does not hold it at every position at "
                f"once; read {written} itself: its position is int({written}), "
                f"and it compares with == directly",
                code="qiec-axis",
            )

        def kept(
            bindings: Sequence[LetBinding], result: Value
        ) -> tuple[LetBinding, ...]:
            """The bindings still read, dropping varying ones nothing reads.

            Parameters
            ----------
            bindings : Sequence[LetBinding]
                The bindings, outermost first.
            result : Value
                The value they scope over.

            Returns
            -------
            tuple[LetBinding, ...]
                The bindings to keep, in order.
            """
            live: list[LetBinding] = []
            readers: list[object] = [result]
            for binding in reversed(bindings):
                name = binding.binder.name
                if name in varying and not any(
                    _contains_var(reader, name) for reader in readers
                ):
                    continue
                live.append(binding)
                readers.append(binding.value)
            return tuple(reversed(live))

        def projected(term: object) -> tuple[Value, str | int, TypeExpr] | None:
            """The source, label or place, and type of a field or component read.

            Parameters
            ----------
            term : object
                A term of the body.

            Returns
            -------
            tuple[Value, str | int, TypeExpr] or None
                The record or tuple read, the label or place, and the part's
                type, or None for a term that reads neither.
            """
            if isinstance(term, FieldProjection):
                return term.record, term.label, term.result_type
            if isinstance(term, Projection):
                return term.value, term.position, term.result_type
            return None

        def resolved(term: Value) -> Value:
            """A term with a varying local replaced by the value it is bound to.

            Parameters
            ----------
            term : Value
                The term.

            Returns
            -------
            Value
                The bound value for a varying local of the body, else the term.
            """
            while (
                isinstance(term, Var)
                and term.local.name in bound
                and term.local.name in varying
            ):
                term = bound[term.local.name]
            return term

        def visit(node: object) -> object:
            """Rewrite a part of the body.

            Parameters
            ----------
            node : object
                The part.

            Returns
            -------
            object
                The part, every varying inspection in it read by positions.
            """
            if isinstance(node, tuple):
                parts = tuple(visit(part) for part in node)
                if all(new is old for new, old in zip(parts, node, strict=True)):
                    return node
                return parts
            if not isinstance(node, QiecModel):
                return node
            if isinstance(node, LetValue):
                bindings: list[LetBinding] = []
                for binding in node.bindings:
                    value = cast(Value, visit(binding.value))
                    name = binding.binder.name
                    written = reads(value, positional)
                    if written is not None:
                        positional[name] = written
                    written = varies(value)
                    if written is not None:
                        varying[name] = written
                    bound[name] = value
                    bindings.append(
                        binding
                        if value is binding.value
                        else binding.with_(value=value)
                    )
                rest = cast(Value, visit(node.body))
                live = kept(bindings, rest)
                if not live:
                    return rest
                if rest is node.body and live == node.bindings:
                    return node
                return node.with_(bindings=live, body=rest)
            changed: dict[str, object] = {}
            for field in type(node).__field_specs__:
                child = getattr(node, field)
                if isinstance(child, QiecModel | tuple):
                    rewritten = visit(child)
                    if rewritten is not child:
                        changed[field] = rewritten
            rebuilt = node.with_(**changed) if changed else node
            selection = projected(rebuilt)
            if selection is not None:
                source, key, part_type = selection
                if varies(source) is not None and isinstance(
                    resolved(source), RecordValue | TupleValue
                ):
                    return part(source, key, part_type)
            site = self._inspection_sites.get(id(node))
            if isinstance(rebuilt, Ordinal) and not self._uniform_element(rebuilt.axis):
                written = moving(rebuilt.value)
                if written is not None:
                    found = tabulated(
                        rebuilt.value, rebuilt.axis, rebuilt.result_type, site
                    )
                    if found is None:
                        refuse(cast(Value, node), written, "position")
                    return found
            if (
                isinstance(rebuilt, PrimitiveApplication)
                and rebuilt.name == "structural_equal"
            ):
                written = moving(rebuilt.arguments)
                if written is not None:
                    left, right = rebuilt.arguments
                    compared = equal(left, right, _term_type(left), site)
                    if compared is None:
                        refuse(cast(Value, node), written, "comparison")
                    return compared
            return rebuilt

        def arithmetic(name: str, left: Value, right: Value, site: object) -> Value:
            """An ``Int`` operation, folded where an operand settles it.

            Parameters
            ----------
            name : str
                ``add_int``, ``mul_int``, ``div_int`` or ``mod_int``.
            left, right : Value
                The operands.
            site : object
                The source form, for provenance.

            Returns
            -------
            Value
                The operation's value.
            """
            if isinstance(left, LiteralValue) and isinstance(right, LiteralValue):
                a, b = cast(int, left.value), cast(int, right.value)
                folded = {
                    "add_int": lambda: a + b,
                    "mul_int": lambda: a * b,
                    "div_int": lambda: a // b,
                    "mod_int": lambda: a % b,
                }[name]()
                return self._int(folded)
            if isinstance(right, LiteralValue):
                if right.value == 0 and name == "add_int":
                    return left
                if right.value == 1 and name in ("mul_int", "div_int"):
                    return left
            if isinstance(left, LiteralValue):
                if left.value == 0 and name == "add_int":
                    return right
                if left.value == 1 and name == "mul_int":
                    return right
            return self._primitive(name, (left, right), site, path)

        def count(type_: TypeExpr, site: object) -> Value:
            """The number of elements of a finite type, as an ``Int``.

            Parameters
            ----------
            type_ : TypeExpr
                The type.
            site : object
                The source form.

            Returns
            -------
            Value
                The count.
            """
            return self._axis_count(type_, site, context, (*path, "count"))

        def radix(
            parts: Sequence[tuple[Value, TypeExpr]], site: object
        ) -> Value | None:
            """The mixed-radix position of parts, the first the slowest.

            Parameters
            ----------
            parts : Sequence[tuple[Value, TypeExpr]]
                Each part and its type.
            site : object
                The source form.

            Returns
            -------
            Value or None
                The position, or None when a part has none.
            """
            rank: Value = self._int(0)
            for part, part_type in parts:
                found = position(part, part_type, site)
                if found is None:
                    return None
                rank = arithmetic(
                    "add_int",
                    arithmetic("mul_int", rank, count(part_type, site), site),
                    found,
                    site,
                )
            return rank

        def digit(
            whole: Value,
            types: Sequence[TypeExpr],
            place: int,
            site: object,
        ) -> Value:
            """One part's position, a digit of the whole's mixed-radix position.

            Parameters
            ----------
            whole : Value
                The whole's position.
            types : Sequence[TypeExpr]
                The parts' types, the first the slowest.
            place : int
                Which part.
            site : object
                The source form.

            Returns
            -------
            Value
                The part's position.
            """
            stride: Value = self._int(1)
            for later in types[place + 1 :]:
                stride = arithmetic("mul_int", stride, count(later, site), site)
            shifted = arithmetic("div_int", whole, stride, site)
            if place == 0:
                return shifted
            return arithmetic("mod_int", shifted, count(types[place], site), site)

        def offset(
            sizes: Sequence[TypeExpr | Sequence[TypeExpr]], place: int, site: object
        ) -> Value:
            """The number of elements before one alternative.

            Parameters
            ----------
            sizes : Sequence[TypeExpr or Sequence[TypeExpr]]
                Each alternative: its payload type, or its field types,
                whose product it holds.
            place : int
                Which alternative.
            site : object
                The source form.

            Returns
            -------
            Value
                The sum of the earlier alternatives' counts.
            """
            total: Value = self._int(0)
            for earlier in sizes[:place]:
                if isinstance(earlier, tuple | list):
                    product: Value = self._int(1)
                    for item in earlier:
                        product = arithmetic(
                            "mul_int", product, count(item, site), site
                        )
                    total = arithmetic("add_int", total, product, site)
                else:
                    total = arithmetic(
                        "add_int", total, count(cast(TypeExpr, earlier), site), site
                    )
            return total

        def parts_of(type_: TypeExpr) -> tuple[tuple[str | int, TypeExpr], ...] | None:
            """The parts of a record or product type, by label or place.

            Parameters
            ----------
            type_ : TypeExpr
                The type.

            Returns
            -------
            tuple or None
                Each part's label or place and type, or None for a type
                that is neither.
            """
            if isinstance(type_, RecordType):
                return tuple((field.label, field.type) for field in type_.row.fields)
            components = product_components(type_)
            if components is not None:
                return tuple(enumerate(components))
            return None

        def part(term: Value, key: str | int, type_: TypeExpr) -> Value:
            """One part of a record or tuple, read off its literal where it is one.

            Parameters
            ----------
            term : Value
                The record or tuple.
            key : str or int
                The label or place.
            type_ : TypeExpr
                The part's type.

            Returns
            -------
            Value
                The part.
            """
            source = resolved(term)
            if isinstance(key, str):
                fields: tuple[RecordFieldValue, ...] = (
                    source.fields if isinstance(source, RecordValue) else ()
                )
                for entry in fields:
                    if entry.label == key:
                        return entry.value
                return FieldProjection(record=term, label=key, result_type=type_)
            if isinstance(source, TupleValue):
                return source.items[key]
            return Projection(value=term, position=key, result_type=type_)

        def position(term: Value, type_: TypeExpr, site: object) -> Value | None:
            """The ``Int`` position of an element of a finite type, from its parts.

            Parameters
            ----------
            term : Value
                The element.
            type_ : TypeExpr
                Its type.
            site : object
                The source form, for provenance.

            Returns
            -------
            Value or None
                The position, or None when the element is built by a form
                with none.
            """
            if isinstance(term, Var) and term.local.name in held:
                return held[term.local.name]
            term = resolved(term)
            if isinstance(term, Var) and term.local.name in held:
                return held[term.local.name]
            if isinstance(term, LetValue):
                for binding in term.bindings:
                    bound[binding.binder.name] = binding.value
                    written = varies(binding.value)
                    if written is not None:
                        varying[binding.binder.name] = written
                inner = position(term.body, type_, site)
                if inner is None:
                    return None
                live = kept(term.bindings, inner)
                return (
                    LetValue(bindings=live, body=inner, result_type=INT)
                    if live
                    else inner
                )
            if isinstance(term, ConditionalValue):
                then = position(term.then, type_, site)
                otherwise = position(term.otherwise, type_, site)
                if then is None or otherwise is None:
                    return None
                return ConditionalValue(
                    condition=term.condition,
                    then=then,
                    otherwise=otherwise,
                    result_type=INT,
                )
            if isinstance(term, FromOrdinal):
                # the element at a position has that position, once it is
                # checked against the type's size
                positions = fin_type(
                    dimension_size(axis_extent(type_, self._declaration_tables()))
                )
                return Ordinal(
                    value=FromOrdinal(value=term.value, result_type=positions),
                    axis=positions,
                    result_type=INT,
                )
            if type_ == BOOL:
                return self._primitive("bool_to_int", (term,), site, path)
            if type_ == UNIT:
                return self._int(0)
            if moving(term) is None:
                tree = self._element_tree(term)
                if tree is not None and isinstance(
                    axis_extent(type_, self._declaration_tables()), AxisExtent
                ):
                    return self._int(
                        element_ordinal(cast(AxisType, type_), tree, self.registry)
                    )
                return Ordinal(value=term, axis=type_, result_type=INT)
            if fin_extent(type_) is not None:
                return Ordinal(value=term, axis=type_, result_type=INT)
            selection = projected(term)
            if selection is not None:
                source, key, _ = selection
                if (
                    not isinstance(resolved(source), RecordValue | TupleValue)
                    and varies(source) is None
                ):
                    return Ordinal(value=term, axis=type_, result_type=INT)
                source_type = _term_type(source)
                layout = parts_of(source_type)
                if layout is None:
                    return None
                if isinstance(resolved(source), RecordValue | TupleValue):
                    return position(part(source, key, type_), type_, site)
                keys = [item for item, _ in layout]
                whole = position(source, source_type, site)
                if whole is None:
                    return None
                return digit(whole, [item for _, item in layout], keys.index(key), site)
            layout = parts_of(type_)
            if layout is not None:
                return radix(
                    [(part(term, key, item), item) for key, item in layout], site
                )
            if isinstance(term, VariantInjection) and isinstance(type_, VariantType):
                labels = [field.label for field in type_.row.fields]
                place = labels.index(term.label)
                payload_type = type_.row.fields[place].type
                inner = position(term.payload, payload_type, site)
                if inner is None:
                    return None
                return arithmetic(
                    "add_int",
                    offset([field.type for field in type_.row.fields], place, site),
                    inner,
                    site,
                )
            summands = sum_summands(type_)
            if isinstance(term, SumInjection) and summands is not None:
                summand_types = [cast(TypeExpr, item) for item in summands]
                inner = position(term.payload, summand_types[term.position], site)
                if inner is None:
                    return None
                return arithmetic(
                    "add_int", offset(summand_types, term.position, site), inner, site
                )
            if isinstance(term, ConstructorValue) and isinstance(
                type_, TypeApplication
            ):
                family = family_of(type_, self.registry)
                if family is None:
                    return None
                alternatives: list[tuple[TypeExpr, ...]] = []
                place = 0
                for index, identity in enumerate(family.constructors):
                    constructor = self.registry.constructors[identity]
                    alternatives.append(
                        tuple(constructor_field_types(family, constructor, type_))
                    )
                    if identity == term.constructor:
                        place = index
                fields = alternatives[place]
                inner = radix(list(zip(term.fields, fields, strict=True)), site)
                if inner is None:
                    return None
                return arithmetic(
                    "add_int", offset(alternatives, place, site), inner, site
                )
            if varies(term) is None:
                return Ordinal(value=term, axis=type_, result_type=INT)
            return None

        def tabulated(
            term: Value, axis: TypeExpr, result_type: TypeExpr, site: object
        ) -> Value | None:
            """The positions of an element or of a table of elements.

            Parameters
            ----------
            term : Value
                The element, or a tensor of elements.
            axis : TypeExpr
                The element type.
            result_type : TypeExpr
                ``Int``, or the tensor of ``Int`` of the term's shape.
            site : object
                The source form, for provenance.

            Returns
            -------
            Value or None
                The position, or the table of positions built entry by
                entry; None when an entry has none or the table is not
                built by a tabulation.
            """
            split = tensor_shape(result_type)
            if split is None:
                return position(term, axis, site)
            term = resolved(term)
            if not isinstance(term, Comprehension):
                return None
            dimensions = tuple(split[1])
            inner_type = (
                INT if len(dimensions) == 1 else tensor_type(INT, dimensions[1:])
            )
            body = tabulated(term.body, axis, inner_type, site)
            if body is None:
                return None
            return Comprehension(
                binder=term.binder,
                extent=term.extent,
                body=body,
                result_type=result_type,
            )

        def equal(
            left: Value, right: Value, type_: TypeExpr, site: object
        ) -> Value | None:
            """The structural equality of two values, read by positions.

            Parameters
            ----------
            left, right : Value
                The values.
            type_ : TypeExpr
                Their type.
            site : object
                The source form, for provenance.

            Returns
            -------
            Value or None
                The ``Bool`` comparison, or None when a side is built by a
                form with no position and no constructor to compare by.
            """
            if self._finite_type(type_):
                left_position = position(left, type_, site)
                right_position = position(right, type_, site)
                if left_position is None or right_position is None:
                    return None
                return self._primitive(
                    "eq_int", (left_position, right_position), site, path
                )
            primitive = {INT: "eq_int", BOOL: "eq_bool", STRING: "eq_string"}.get(type_)
            if primitive is not None:
                return self._primitive(primitive, (left, right), site, path)
            left, right = resolved(left), resolved(right)
            for side, other, first in ((left, right, True), (right, left, False)):
                if isinstance(side, ConditionalValue):
                    then = equal(
                        side.then if first else other,
                        other if first else side.then,
                        type_,
                        site,
                    )
                    otherwise = equal(
                        side.otherwise if first else other,
                        other if first else side.otherwise,
                        type_,
                        site,
                    )
                    if then is None or otherwise is None:
                        return None
                    return ConditionalValue(
                        condition=side.condition,
                        then=then,
                        otherwise=otherwise,
                        result_type=BOOL,
                    )
            if moving((left, right)) is None:
                return self._primitive("structural_equal", (left, right), site, path)
            if (
                isinstance(left, ConstructorValue)
                and isinstance(right, ConstructorValue)
                and isinstance(type_, TypeApplication)
            ):
                if left.constructor != right.constructor:
                    return LiteralValue(value=False, type=BOOL)
                family = family_of(type_, self.registry)
                if family is None:
                    return None
                constructor = self.registry.constructors[left.constructor]
                comparison: Value = LiteralValue(value=True, type=BOOL)
                for field_type, mine, theirs in zip(
                    constructor_field_types(family, constructor, type_),
                    left.fields,
                    right.fields,
                    strict=True,
                ):
                    compared = equal(mine, theirs, field_type, site)
                    if compared is None:
                        return None
                    comparison = (
                        compared
                        if isinstance(comparison, LiteralValue)
                        else self._primitive("and", (comparison, compared), site, path)
                    )
                return comparison
            if varies((left, right)) is None:
                return self._primitive("structural_equal", (left, right), site, path)
            return None

        return cast(Value, visit(body))

    def _uniform_element(self: _Elaborator, type_: TypeExpr) -> bool:
        """Whether every value of a type has one structure.

        Parameters
        ----------
        type_ : TypeExpr
            The type, or a tensor of it.

        Returns
        -------
        bool
            True for ``Fin e``, ``Bool``, ``Unit``, the number types, and
            records and products of such types, whose values differ only in
            numbers; False for a family, a variant, a sum, an abstract
            alphabet, a string, and any type holding one, whose values
            differ in structure.
        """
        split = tensor_shape(type_)
        element = type_ if split is None else split[0]
        if fin_extent(element) is not None or element in (
            BOOL,
            UNIT,
            INT,
            REAL,
            COMPLEX,
        ):
            return True
        if isinstance(element, RecordType):
            return all(
                self._uniform_element(field.type) for field in element.row.fields
            )
        components = product_components(element)
        if components is not None:
            return all(self._uniform_element(component) for component in components)
        return False

    def _finite_type(self: _Elaborator, type_: TypeExpr) -> bool:
        """Whether a type is finite, so that its elements have positions.

        Parameters
        ----------
        type_ : TypeExpr
            The type.

        Returns
        -------
        bool
            True when the type has an axis (`axis_extent`): ``Fin e``, a
            closed family, variant, sum, record or product of finite types,
            or an abstract alphabet.
        """
        try:
            axis_extent(type_, self._declaration_tables())
        except FiniteAxisError:
            return False
        return True

    def _fin_binder_axes(self: _Elaborator) -> dict[str, TypeExpr]:
        """The type of each binder over a positional axis in scope.

        Returns
        -------
        dict[str, TypeExpr]
            ``Fin e`` by the name the binder's body reads it through.
        """
        return {
            name: binding.element
            for name, binding in self._axis_binders.items()
            if not isinstance(binding.dimension, AxisExtent | AbstractAxisExtent)
        }

    def _refuse_selection(
        self: _Elaborator,
        index: object,
        message: str | Phrase,
        *,
        operand: TypeExpr | None = None,
    ) -> NoReturn:
        """Refuse the innermost open selection, observing it first.

        Parameters
        ----------
        index : object
            The index refused, the diagnostic's location.
        message : str or Phrase
            The refusal.
        operand : TypeExpr or None
            The type the refusal is about, when there is one.

        Raises
        ------
        QiecDiagnosticError
            Always.
        """
        authored, dimensions, matched = self._selections[-1]
        observe_selection(
            authored,
            dimensions,
            tuple(matched.get(k) for k in range(len(authored.indices))),
            self._fin_binder_axes(),
        )
        self._fail(index, message, code="qiec-axis", operand=operand)

    # -----------------------------------------------------------------
    # types
    # -----------------------------------------------------------------

    def _lower_axis_type(
        self: _Elaborator,
        authored: surface.QiecTypeExpr,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> TypeExpr | None:
        """Lower a tensor type or ``Fin n``, or refuse the ``Tensor`` spelling.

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
            The tensor type, the finite type ``Fin n`` of the naturals
            below ``n``, or None for a type this pass does not own.

        Raises
        ------
        QiecDiagnosticError
            For the retired ``Tensor`` spelling, or for an axis that is
            not a finite type.
        """
        if isinstance(authored, QiecFinType):
            return fin_type(
                self._lower_index(authored.extent, NAT, scope, static_bindings)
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
            declared without binders, an enumerated object, or a finite
            index sort, which makes
            ``name[...]`` a tensor of it; False for a constructor that takes
            arguments.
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
        if self._types_its_elements(name):
            return True
        sort = index_sort_named(self, name)
        if sort is not None:
            return finite_index_sort(sort)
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
        if name in {"Bool", "Unit"} or index_sort_named(self, name) is not None:
            return True
        if self._types_its_elements(name):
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
                    self._fail(
                        authored,
                        error.message if error.phrase is None else error.phrase,
                        code=error.code,
                    )
                return abstract.with_(label=name)
            # an enumerated object is the type of its symbols, and a product
            # of such objects the type of their tuples, even where its size
            # is also an extent in scope, as in a program header
            if not self._types_its_elements(name) and (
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
        if isinstance(authored, surface.QiecSumType | surface.QiecProductType):
            axis = self._compound_axis_type(authored, scope, static_bindings)
        if axis is None:
            axis = self._lower_type(authored, scope, static_bindings)
        try:
            self._declare_enumerated_families(axis, frozenset())
            extent = axis_extent(axis, self._declaration_tables())
        except FiniteAxisError as error:
            self._fail(
                authored,
                error.message if error.phrase is None else error.phrase,
                code=error.code,
            )
        if isinstance(authored, surface.QiecTypeName):
            return extent.with_(label=authored.name)
        return extent

    def _compound_axis_type(
        self: _Elaborator,
        authored: surface.QiecStaticArgument,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> TypeExpr:
        """The finite type a sum or product written as an axis ranges over.

        A part of a compound axis is a finite type, as an axis is: ``Fin e``
        is the type of the naturals below ``e``, a nested sum or product is
        its own compound type, and any other part is lowered as a type. The
        chain is read as written: ``A + B + C`` is one sum of three
        summands and ``(A + B) + C`` a sum of two whose first is a sum, two
        isomorphic and distinct types, the first the type ``concat`` of
        three parts gives.

        Parameters
        ----------
        authored : surface.QiecStaticArgument
            The axis or one of its parts.
        scope : Telescope
            Static binders in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        TypeExpr
            The type.

        Raises
        ------
        QiecDiagnosticError
            If a part is a size or an extent, neither of which is a
            type.
        """
        if isinstance(authored, surface.QiecSumType):
            return sum_type(
                *(
                    self._compound_axis_type(item, scope, static_bindings)
                    for item in authored.summands
                )
            )
        if isinstance(authored, surface.QiecProductType):
            return product_type(
                *(
                    self._compound_axis_type(item, scope, static_bindings)
                    for item in authored.components
                )
            )
        if isinstance(authored, QiecFinType):
            return fin_type(
                self._lower_index(authored.extent, NAT, scope, static_bindings)
            )
        if isinstance(authored, surface.QiecIndexLiteral):
            self._fail(
                authored,
                f"the size {authored.value} is not a type; a part of an axis "
                f"of {authored.value} positions is written `Fin {authored.value}`",
                code="qiec-axis",
            )
        if isinstance(authored, surface.QiecTypeName):
            name = authored.name
            if not self._types_its_elements(name) and (
                any(
                    isinstance(binder, IndexBinder) and binder.name == name
                    for binder in scope
                )
                or isinstance((static_bindings or {}).get(name), _INDEX_TERMS)
            ):
                self._fail(
                    authored,
                    f"{name!r} is an extent; a part of {name} positions is "
                    f"written `Fin {name}`",
                    code="qiec-axis",
                )
        return self._lower_type(authored, scope, static_bindings)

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
                phrase(
                    mention_axis(axis),
                    " cannot index a tensor axis: a field of its "
                    "constructors indexes a tensor by it, so its values are not "
                    "finitely many",
                )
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
        if (
            isinstance(authored, surface.LetExprLiteral)
            and authored.integral
            and expected is not None
            and fin_extent(expected) is not None
        ):
            return LiteralValue(value=int(authored.value), type=expected)
        if (
            isinstance(authored, surface.QiecConstructorValue)
            and authored.constructor == "from_int"
            and not self._constructor_candidates(authored.constructor)
            and authored.constructor not in self.computation_signatures
            and context.local_type(authored.constructor) is None
        ):
            return self._from_int(authored, scope, context, static_bindings, path)
        if (
            isinstance(authored, surface.QiecConstructorValue)
            and authored.constructor == "inj"
            and not self._constructor_candidates(authored.constructor)
            and authored.constructor not in self.computation_signatures
            and context.local_type(authored.constructor) is None
        ):
            return self._injection(
                authored, scope, context, static_bindings, path, expected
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
            and isinstance(
                self._axis_binders[authored.args[0].name].dimension,
                AxisExtent | AbstractAxisExtent,
            )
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

    def _from_int(
        self: _Elaborator,
        authored: surface.QiecConstructorValue,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> Value:
        """Lower ``from_int[T](k)``, the element of ``T`` at position ``k``.

        The projection inverts the position map ``int`` of a finite type
        and is checked: a position outside ``0`` to ``|T| - 1`` fails the
        evaluation. For ``Fin e`` the element is the position itself; for
        an abstract type it is fixed by the module that realizes the type,
        so the term is typed and never run; for every other finite type it
        is decoded from the checked position by the type's structure. A
        tensor of positions gives the tensor of their elements.

        Parameters
        ----------
        authored : surface.QiecConstructorValue
            The application.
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
            The element, or the tensor of elements.

        Raises
        ------
        QiecDiagnosticError
            If the application does not take one type and one ``Int``
            position or tensor of them, or the type is not finite.
        """
        if (
            len(authored.static_arguments) != 1
            or len(authored.fields) != 1
            or authored.field_names
        ):
            self._fail(
                authored,
                "from_int takes one finite type in brackets and one Int position, "
                "as in `from_int[Fin 3](k)`",
                code="qiec-axis",
            )
        (written,) = authored.static_arguments
        if isinstance(written, surface.QiecIndexLiteral):
            self._fail(
                written,
                f"from_int projects onto a finite type, and {written.value} is a "
                f"number; write `Fin {written.value}`",
                code="qiec-axis",
            )
        target = self._lower_type(written, scope, static_bindings)
        position = self._lower_value(
            authored.fields[0], scope, context, static_bindings, (*path, 0), INT
        )
        position_type = self._value_type(position, context, authored.fields[0])
        split = tensor_shape(position_type)
        if (position_type if split is None else split[0]) != INT:
            self._fail(
                authored.fields[0],
                phrase(
                    "from_int takes an Int position or a tensor of them, not ",
                    mention_type(position_type),
                ),
                code="qiec-axis",
                operand=position_type,
            )
        if fin_extent(target) is None:
            try:
                axis_extent(target, self._declaration_tables())
            except FiniteAxisError as error:
                self._fail(written, error.message, code=error.code)
        return FromOrdinal(
            value=position,
            result_type=target if split is None else tensor_type(target, split[1]),
        )

    def _injection(
        self: _Elaborator,
        authored: surface.QiecConstructorValue,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        expected: TypeExpr | None,
    ) -> Value:
        """Lower ``inj[k](x)``, the element ``x`` of summand ``k`` of a sum.

        The summand is selected by its position in the sum's written
        order, so the sum is read off the position the injection stands
        in: the same element of ``A`` is a different element of ``A + B``
        and of ``A + C``, and the injection alone fixes neither.

        Parameters
        ----------
        authored : surface.QiecConstructorValue
            The application.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the application.
        expected : TypeExpr or None
            The type the position calls for.

        Returns
        -------
        Value
            The element of the sum.

        Raises
        ------
        QiecDiagnosticError
            If the application does not take one position and one value,
            the position is not a number, the position calls for no sum,
            the sum has no summand at the position, or the value is not an
            element of that summand.
        """
        if (
            len(authored.static_arguments) != 1
            or len(authored.fields) != 1
            or authored.field_names
        ):
            self._fail(
                authored,
                "inj takes one summand position in brackets and one value, as in "
                "`inj[1](x)`",
                code="qiec-call-arity",
            )
        (written,) = authored.static_arguments
        if not isinstance(written, surface.QiecIndexLiteral):
            self._fail(
                written,
                "inj selects a summand by its position, a number counted from 0 in "
                "the sum's written order, as in `inj[0](x)`",
                code="qiec-kind",
            )
        summands = None if expected is None else sum_summands(expected)
        if expected is None or summands is None:
            self._fail(
                authored,
                phrase(
                    "inj[",
                    str(written.value),
                    "](...) is an element of a sum `A + B`, which this position "
                    "does not fix",
                    *(
                        ()
                        if expected is None
                        else (" (it calls for ", mention_type(expected), ")")
                    ),
                    "; state the sum, as in `let c : A + B = inj[1](x)`",
                ),
                code="qiec-type",
            )
        position = int(written.value)
        if not 0 <= position < len(summands):
            self._fail(
                written,
                phrase(
                    mention_type(expected),
                    f" has summands at positions 0 to {len(summands) - 1}, "
                    f"not {position}",
                ),
                code="qiec-type",
            )
        summand = cast(TypeExpr, summands[position])
        payload = self._lower_value(
            authored.fields[0], scope, context, static_bindings, (*path, 0), summand
        )
        payload_type = self._value_type(payload, context, authored.fields[0])
        if not context.converts(payload_type, summand):
            self._fail(
                authored.fields[0],
                phrase(
                    f"summand {position} of ",
                    mention_type(expected),
                    " is ",
                    mention_type(summand),
                    ", not ",
                    mention_type(payload_type),
                ),
                code="qiec-type",
                operand=payload_type,
            )
        return SumInjection(position=position, payload=payload, result_type=expected)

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
        variants label by label. An element of ``Fin e`` is its own
        position, and a tensor of them gives the tensor of positions. A
        binder over an axis, abstract alphabets included, has its position
        already. On ``Int`` the conversion is the identity. The numeric
        and truth types keep their conversions.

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
        split = tensor_shape(type_)
        element = type_ if split is None else split[0]
        if element != UNIT and element in SCALAR_TYPES.values():
            return None
        if fin_extent(element) is not None:
            return self._ordinal(value, element, type_, context, argument)
        try:
            dimension = axis_extent(element, self._declaration_tables())
        except FiniteAxisError:
            return None
        if split is not None:
            return self._ordinal(value, element, type_, context, argument)
        if isinstance(dimension, AbstractAxisExtent):
            structured = self._structured_position(
                type_, argument, scope, context, static_bindings, path
            )
            if structured is not None:
                return structured
            return self._ordinal(value, type_, type_, context, argument)
        return self._position_of(
            cast(TypeExpr, dimension.axis), value, argument, path, context
        )

    def _ordinal(
        self: _Elaborator,
        value: Value,
        axis: TypeExpr,
        type_: TypeExpr,
        context: CheckContext,
        authored: object,
    ) -> Value:
        """The position of an element of a finite type, entrywise on a tensor.

        The position of an element decoded from a position in range by its
        type, an element of ``Fin s`` for ``s`` the size of ``axis``, is
        that position: the two maps are inverse on it. A shared binding
        around the element is kept around its position.

        Parameters
        ----------
        value : Value
            The element, or a tensor of elements.
        axis : TypeExpr
            The element type.
        type_ : TypeExpr
            The value's type.
        context : CheckContext
            Value bindings in scope.
        authored : object
            The source form, for diagnostics.

        Returns
        -------
        Value
            The ``Int`` position, or the tensor of positions.
        """
        split = tensor_shape(type_)
        result_type = INT if split is None else tensor_type(INT, tuple(split[1]))
        if isinstance(value, LetValue):
            inner = context
            for binding in value.bindings:
                inner = inner.extend(binding.binder)
            body = self._ordinal(value.body, axis, type_, inner, authored)
            return LetValue(bindings=value.bindings, body=body, result_type=result_type)
        selected = self._decoded_positions(value, axis, context, authored)
        if selected is not None:
            positions, held = selected
            node = Ordinal(value=positions, axis=held, result_type=result_type)
        else:
            node = Ordinal(value=value, axis=axis, result_type=result_type)
        self._inspection_sites[id(node)] = authored
        return node

    def _decoded_positions(
        self: _Elaborator,
        value: Value,
        axis: TypeExpr,
        context: CheckContext,
        authored: object,
    ) -> tuple[Value, TypeExpr] | None:
        """The positions an element was decoded from, when they are in range.

        An element decoded from an element of ``Fin s``, for ``s`` the size
        of its type, is that position; a selection from a tensor of decoded
        elements is the same selection from their positions.

        Parameters
        ----------
        value : Value
            The element, or a tensor of elements.
        axis : TypeExpr
            The element type.
        context : CheckContext
            Value bindings in scope.
        authored : object
            The source form, for diagnostics.

        Returns
        -------
        tuple[Value, TypeExpr] or None
            The positions and their ``Fin s`` element type, or ``None`` when
            the value is not decoded from positions in range by their type.
        """
        if isinstance(value, FromOrdinal):
            held = self._value_type(value.value, context, authored)
            held_split = tensor_shape(held)
            positions = held if held_split is None else held_split[0]
            extent = fin_extent(positions)
            if extent is not None and multiply_indices(extent) == multiply_indices(
                axis_size(axis, self._declaration_tables())
            ):
                return value.value, positions
            return None
        if isinstance(value, Gather):
            inner = self._decoded_positions(value.value, axis, context, authored)
            if inner is None:
                return None
            positions, held = inner
            selected = tensor_shape(value.result_type)
            return (
                Gather(
                    value=positions,
                    index=value.index,
                    result_type=(
                        held
                        if selected is None
                        else tensor_type(held, tuple(selected[1]))
                    ),
                ),
                held,
            )
        return None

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
                phrase(
                    "unflatten splits an axis of a tensor, not ",
                    mention_type(operand_type),
                ),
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
            self._fail_kernel(authored, error)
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
                    phrase(
                        "unflatten reads the factors of ",
                        mention_axis(dimension.axis),
                        " "
                        "from its type; outer and inner are written only for a "
                        "positional axis",
                    ),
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
                    phrase(
                        "unflatten splits a product axis, and ",
                        mention_axis(dimension.axis),
                        " is not a product",
                    ),
                    code="kernel:unflatten:extent",
                )
            rest = (
                components[1] if len(components) == 2 else product_type(*components[1:])
            )
            tables = self._declaration_tables()
            return {
                "outer": axis_dimension(cast(AxisType, components[0]), tables),
                "inner": axis_dimension(cast(AxisType, rest), tables),
            }
        if not written:
            self._fail(
                authored,
                phrase(
                    "unflatten splits the positional axis ",
                    mention_static(dimension),
                    " at a written extent: give inner, outer, or both",
                ),
                code="kernel:unflatten:option",
            )
        factors: dict[str, IndexTerm] = {}
        for name, factor in written.items():
            if isinstance(factor, int) and not isinstance(factor, bool) and factor >= 0:
                factors[name] = IndexLiteral(value=factor, sort=NAT)
            elif isinstance(factor, bool | int | float | str):
                self._fail(
                    authored,
                    f"unflatten's {name} is an extent, a natural number or a size "
                    f"term, not {factor!r}",
                    code="kernel:unflatten:option",
                )
            else:
                factors[name] = factor
        for name, other in (("outer", "inner"), ("inner", "outer")):
            if name in factors:
                continue
            quotient = divide_indices(dimension, factors[other])
            if quotient is None:
                self._fail(
                    authored,
                    phrase(
                        "unflatten splits ",
                        mention_static(dimension),
                        ", which is not a multiple of ",
                        mention_static(factors[other]),
                    ),
                    code="kernel:unflatten:extent",
                )
            factors[name] = quotient
        return dict(factors)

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
            If an axis is not finite.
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
        values: list[tuple[str, TypeExpr, Local, LetAxisBinder, bool]] = []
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
            binding = _AxisBinding(
                dimension=dimension, ordinal=Var(local=index), written=binder.name
            )
            renamed = f"axis_{binder.name}"
            # Every binder is also a value of its axis's type.
            fresh = self._shared_local(renamed, binding.element, inner)
            inner = inner.extend(fresh)
            values.append(
                (
                    fresh.name,
                    binding.element,
                    index,
                    binder,
                    isinstance(dimension, AbstractAxisExtent),
                )
            )
            renames[binder.name] = surface.LetExprVar(
                name=fresh.name, line=binder.line, col=binder.col
            )
            self._axis_binders[fresh.name] = binding
            added.append(fresh.name)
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
        lowered = self._positional_inspections(
            lowered,
            {
                index.name: binder.name
                for index, binder in zip(indices, binders, strict=True)
            },
            {
                name: (binder.name, Var(local=index))
                for name, element, index, binder, _ in values
                if not self._uniform_element(element)
            },
            inner,
            (*path, "body"),
        )
        bindings = [
            LetBinding(
                binder=Local(name=name, type=element),
                value=(
                    # An abstract alphabet's symbols are known only where
                    # it is realized, so its element at a position is the
                    # checked projection, which each instance decodes.
                    FromOrdinal(value=Var(local=index), result_type=element)
                    if abstract
                    else self._decode_element(element, Var(local=index), binder, path)
                ),
            )
            for name, element, index, binder, abstract in values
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
        dimension = binding.dimension
        assert isinstance(dimension, AxisExtent | AbstractAxisExtent)
        axis = dimension.axis
        if not isinstance(axis, VariantType) or not axis.row.closed:
            self._fail(
                authored,
                phrase(
                    "a case function reads the alternative of a variant, and this "
                    "binder ranges over ",
                    mention_axis(axis),
                ),
                code="qiec-axis",
            )
        labels = tuple(field.label for field in axis.row.fields)
        branches: dict[str, LetExprCaseBranch] = {}
        for branch in case.branches:
            if branch.label not in labels:
                self._fail(
                    branch,
                    phrase(mention_axis(axis), f" has no alternative {branch.label!r}"),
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
                phrase(
                    f"the case function has no branch for {', '.join(missing)} of ",
                    mention_axis(axis),
                ),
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
                    phrase(
                        f"the branch for {field.label!r} has type ",
                        mention_type(body_type),
                        ", and an earlier branch ",
                        mention_type(result_type),
                    ),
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
        fresh = self._shared_local(f"axis_{branch.binder}", payload, context)
        inner = context.extend(fresh)
        self._axis_binders[fresh.name] = _AxisBinding(
            dimension=dimension, ordinal=ordinal, written=branch.binder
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
        positional = {name: branch.binder for name in sorted(_free_var_names(ordinal))}
        body = self._positional_inspections(
            body,
            positional,
            {}
            if self._uniform_element(payload)
            else {fresh.name: (branch.binder, ordinal)},
            inner,
            path,
        )
        if not _contains_var(body, fresh.name):
            return body
        element = LetBinding(
            binder=fresh,
            value=(
                FromOrdinal(value=ordinal, result_type=payload)
                if isinstance(dimension, AbstractAxisExtent)
                else self._decode_element(payload, ordinal, branch, path)
            ),
        )
        return self._let((element,), body, context, branch.body)

    def _type_dimension(
        self: _Elaborator, type_: TypeExpr, authored: object
    ) -> IndexTerm:
        """The axis a finite type indexes (`axis_dimension`).

        Parameters
        ----------
        type_ : TypeExpr
            A finite type, or one built from abstract alphabets.
        authored : object
            The form that needs it, for the diagnostic.

        Returns
        -------
        IndexTerm
            Its dimension: the extent of the positional axis of ``Fin e``,
            the named extent of any other finite type.

        Raises
        ------
        QiecDiagnosticError
            If the type is not finite.
        """
        try:
            return axis_dimension(type_, self._declaration_tables())
        except FiniteAxisError as error:
            self._fail(
                authored,
                error.message if error.phrase is None else error.phrase,
                code=error.code,
            )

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
        # A binder over Fin e is a value of Fin e, compared as one.
        bindings = [
            binding
            if binding is not None
            and isinstance(binding.dimension, AxisExtent | AbstractAxisExtent)
            else None
            for binding in bindings
        ]
        if bindings[0] is None and bindings[1] is None:
            return None
        primitive = "eq_int" if authored.op == "==" else "ne_int"
        if bindings[0] is not None and bindings[1] is not None:
            if bindings[0].dimension != bindings[1].dimension:
                self._fail(
                    authored,
                    phrase(
                        mention_type(bindings[0].element),
                        " and ",
                        mention_type(bindings[1].element),
                        " are different axis types, whose elements never compare",
                    ),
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
        dimension = binder.dimension
        assert isinstance(dimension, AxisExtent | AbstractAxisExtent)
        position = self._element_position(
            dimension, other, scope, context, static_bindings, path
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
            A value of the axis's type.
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
                phrase(
                    "a value of type ",
                    mention_type(value_type),
                    " is not an element of ",
                    mention_axis(dimension.axis),
                ),
                code="qiec-axis",
            )
        return self._position_of(
            cast(TypeExpr, dimension.axis), value, authored, path, context
        )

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
            isinstance(index, surface.LetExprVar)
            and index.name in self._axis_binders
            and isinstance(
                self._axis_binders[index.name].dimension,
                AxisExtent | AbstractAxisExtent,
            )
            for index in authored.indices
        )
        if split is None or (not named_dimensions(tuple(split[1])) and not binder_used):
            return None
        assert array_type is not None
        dimensions = tuple(split[1])
        matched: dict[int, int] = {}
        self._selections.append((authored, dimensions, matched))
        try:
            if len(authored.indices) > len(dimensions):
                self._refuse_selection(
                    authored,
                    f"{len(authored.indices)} indices select from a tensor of "
                    f"{len(dimensions)} axes",
                )
            selected: dict[int, Value] = {}
            bindings: list[LetBinding] = []
            outer = context
            tensors: list[tuple[surface.LetExprNode, TypeExpr]] = []
            for position, index in enumerate(authored.indices):
                target, ordinal = self._select_axis(
                    index,
                    dimensions,
                    selected,
                    scope,
                    outer,
                    static_bindings,
                    (*path, "index", position),
                )
                ordinal_type = self._value_type(ordinal, outer, index)
                if ordinal_type != INT:
                    tensors.append((index, ordinal_type))
                if not isinstance(ordinal, Var | LiteralValue):
                    shared = self._shared_local("axis_position", ordinal_type, outer)
                    bindings.append(LetBinding(binder=shared, value=ordinal))
                    outer = outer.extend(shared)
                    ordinal = Var(local=shared)
                selected[target] = ordinal
                matched[position] = target
            in_order = all(written == axis for written, axis in matched.items())
            if tensors and not in_order:
                self._refuse_entrywise_order(*tensors[0], dimensions)
        finally:
            self._selections.pop()
        observe_selection(
            authored, dimensions, tuple(selected), self._fin_binder_axes()
        )
        if not in_order:
            self._mark_checked_program()
        entry: Value = Var(local=Local(name=array.name, type=array_type))
        if tensors:
            gathered = self._gather_positions(
                entry,
                array_type,
                tuple(selected[place] for place in range(len(selected))),
                authored,
                outer,
                path,
            )
            return self._let(bindings, gathered, context, authored)
        return self._assemble_selection(
            authored, entry, array_type, selected, bindings, outer, context, path
        )

    def _refuse_entrywise_order(
        self: _Elaborator,
        index: surface.LetExprNode,
        index_type: TypeExpr,
        dimensions: tuple[IndexTerm, ...],
    ) -> NoReturn:
        """Refuse a tensor of positions in a selection out of the axes' order.

        Parameters
        ----------
        index : surface.LetExprNode
            The tensor of positions, the refusal's location.
        index_type : TypeExpr
            Its type.
        dimensions : tuple[IndexTerm, ...]
            The selected tensor's axes, in the order of its type.

        Raises
        ------
        QiecDiagnosticError
            Always.
        """
        self._refuse_selection(
            index,
            phrase(
                "a tensor of positions gathers entrywise along the axes in "
                "their order, and an index of this selection selects another "
                "axis than its place; write the indices in the order of the "
                "tensor's axes [",
                *_mention_dimensions(dimensions),
                "]",
            ),
            operand=index_type,
        )

    def _mark_checked_program(self: _Elaborator) -> None:
        """Record that the program being elaborated needs a checked runtime."""
        if self._program_state is not None:
            self.local_arrow_programs.add(self._program_state.declaration.name)

    def _assemble_selection(
        self: _Elaborator,
        authored: surface.LetExprIndex,
        entry: Value,
        source_type: TypeExpr,
        selected: Mapping[int, Value],
        bindings: list[LetBinding],
        outer: CheckContext,
        context: CheckContext,
        path: tuple[str | int, ...],
    ) -> Value:
        """Build a selection from the position each selected axis is read at.

        The tensor is read at every selected axis's position and at a
        fresh position of every other axis, and the unselected axes are
        tabulated back in their order.

        Parameters
        ----------
        authored : surface.LetExprIndex
            The selection, the diagnostics' location.
        entry : Value
            The tensor, a variable or a value safe to read repeatedly.
        source_type : TypeExpr
            Its type.
        selected : Mapping[int, Value]
            The ``Int`` position read on each selected axis, by the axis's
            place among the dimensions.
        bindings : list[LetBinding]
            The bindings the positions read, in order.
        outer : CheckContext
            The values in scope with those bindings.
        context : CheckContext
            The values in scope around the selection.
        path : tuple[str | int, ...]
            Structural path of the form.

        Returns
        -------
        Value
            The selection.
        """
        split = tensor_shape(source_type)
        assert split is not None, "a selection reads a tensor"
        element = split[0]
        dimensions = tuple(split[1])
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

    def _select_by_position_type(
        self: _Elaborator,
        authored: surface.LetExprIndex,
        source: Value,
        source_type: TypeExpr,
        indices: tuple[Value, ...],
        index_types: tuple[TypeExpr, ...],
        context: CheckContext,
        path: tuple[str | int, ...],
    ) -> tuple[tuple[Value, ...], Value | None]:
        """Place the indices of a selection with an element of ``Fin e`` among them.

        A tensor with positional axes only is selected by ``Int`` positions
        in order; an element of ``Fin e`` instead selects the first free
        axis of dimension ``e``, passing only axes apart from it. When every
        index lands on the axis of its written place the selection is the
        ordinary gather at the positions; otherwise it is assembled axis by
        axis.

        Parameters
        ----------
        authored : surface.LetExprIndex
            The selection.
        source : Value
            The tensor.
        source_type : TypeExpr
            Its type.
        indices : tuple[Value, ...]
            The lowered indices, in written order.
        index_types : tuple[TypeExpr, ...]
            Their types.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path of the form.

        Returns
        -------
        tuple[tuple[Value, ...], Value | None]
            The ``Int`` positions in written order, and the assembled
            selection, or ``None`` when the gather at the positions is it.

        Raises
        ------
        QiecDiagnosticError
            If an index selects no free axis, passes an axis it may select
            instead, or a tensor of positions is among indices the order of
            the axes does not keep.
        """
        split = tensor_shape(source_type)
        assert split is not None, "a selection reads a tensor"
        dimensions = tuple(split[1])
        matched: dict[int, int] = {}
        positions: list[Value] = []
        self._selections.append((authored, dimensions, matched))
        try:
            if len(indices) > len(dimensions):
                self._refuse_selection(
                    authored,
                    f"{len(indices)} indices select from a tensor of "
                    f"{len(dimensions)} axes",
                )
            for written, (index, value, value_type) in enumerate(
                zip(authored.indices, indices, index_types, strict=True)
            ):
                free = [k for k in range(len(dimensions)) if k not in matched.values()]
                index_split = tensor_shape(value_type)
                probe = value_type if index_split is None else index_split[0]
                by_type = fin_extent(probe) is not None
                position = self._position_by_type(index, probe, dimensions, free)
                self._check_passed(
                    index,
                    dimensions,
                    {k: None for k in matched.values()},
                    position,
                    by_type,
                )
                matched[written] = position
                binding = (
                    self._axis_binders.get(index.name)
                    if isinstance(index, surface.LetExprVar)
                    else None
                )
                if binding is not None:
                    positions.append(binding.ordinal)
                elif by_type:
                    positions.append(
                        self._ordinal(value, probe, value_type, context, index)
                    )
                else:
                    positions.append(value)
            in_order = all(matched[k] == k for k in matched)
            if not in_order:
                for index, value_type in zip(
                    authored.indices, index_types, strict=True
                ):
                    if tensor_shape(value_type) is not None:
                        self._refuse_entrywise_order(index, value_type, dimensions)
        finally:
            self._selections.pop()
        observe_selection(
            authored,
            dimensions,
            tuple(matched[k] for k in range(len(indices))),
            self._fin_binder_axes(),
        )
        if in_order:
            return tuple(positions), None
        self._mark_checked_program()
        bindings: list[LetBinding] = []
        outer = context
        entry = source
        if not isinstance(source, Var):
            shared = self._shared_local("selected", source_type, outer)
            bindings.append(LetBinding(binder=shared, value=source))
            outer = outer.extend(shared)
            entry = Var(local=shared)
        selected: dict[int, Value] = {}
        for written, ordinal in enumerate(positions):
            if not isinstance(ordinal, Var | LiteralValue):
                shared = self._shared_local("axis_position", INT, outer)
                bindings.append(LetBinding(binder=shared, value=ordinal))
                outer = outer.extend(shared)
                ordinal = Var(local=shared)
            selected[matched[written]] = ordinal
        return tuple(positions), self._assemble_selection(
            authored, entry, source_type, selected, bindings, outer, context, path
        )

    def _select_axis(
        self: _Elaborator,
        index: surface.LetExprNode,
        dimensions: tuple[IndexTerm, ...],
        selected: Mapping[int, Value],
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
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
        position, ordinal, by_type = self._match_axis(
            index, dimensions, selected, scope, context, static_bindings, path
        )
        self._check_passed(index, dimensions, selected, position, by_type)
        return position, ordinal

    def _check_passed(
        self: _Elaborator,
        index: object,
        dimensions: tuple[IndexTerm, ...],
        selected: Mapping[int, object],
        position: int,
        by_type: bool,
    ) -> None:
        """Refuse a selection that passes an axis it may select instead.

        An index chosen by its type passes only the unselected axes apart
        from the one it selects, and an ``Int`` passes only the closed
        named axes, so the choice is the same under every realization.

        Parameters
        ----------
        index : object
            The index, the refusal's location.
        dimensions : tuple[IndexTerm, ...]
            The tensor's axes, in the order of its type.
        selected : Mapping[int, object]
            The axes earlier indices selected, by place.
        position : int
            The axis the index selects.
        by_type : bool
            Whether the index chose the axis by its type rather than as an
            ``Int``.

        Raises
        ------
        QiecDiagnosticError
            If an earlier unselected axis is not apart from the selected one.
        """
        chosen = dimensions[position]
        named = by_type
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
            self._refuse_selection(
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
            )

    def _match_axis(
        self: _Elaborator,
        index: surface.LetExprNode,
        dimensions: tuple[IndexTerm, ...],
        selected: Mapping[int, Value],
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> tuple[int, Value, bool]:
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
        tuple[int, Value, bool]
            The axis's position among the dimensions, the ``Int`` position
            the index selects on it, a tensor of them for a tensor of
            elements, and whether the index chose the axis
            by its type rather than as an ``Int``.

        Raises
        ------
        QiecDiagnosticError
            If no unselected axis has the index's type, or the index's
            position is not computable as a pure value.
        """
        free = [
            position for position in range(len(dimensions)) if position not in selected
        ]
        rendered_pieces = joined([mention_dimension(item) for item in dimensions], ", ")
        if isinstance(index, surface.LetExprVar):
            binding = self._axis_binders.get(index.name)
            if binding is not None:
                for position in free:
                    if dimensions[position] == binding.dimension:
                        return position, binding.ordinal, True
                self._refuse_selection(
                    index,
                    phrase(
                        mention_type(binding.element),
                        " is not a free axis of this tensor's axes [",
                        *_mention_dimensions(dimensions),
                        "]",
                    ),
                )
            if context.local_type(index.name) is None:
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
                    self._refuse_selection(
                        index,
                        phrase(
                            f"{index.name!r} is a symbol of more than one of this "
                            "tensor's axes [",
                            *rendered_pieces,
                            "]; qualify it with its object",
                        ),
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
                    return (
                        symbols[0],
                        self._position_of(
                            cast(TypeExpr, dimension.axis), value, index, path, context
                        ),
                        True,
                    )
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
            chosen = self._axis_of_index(
                index, [position for position, _ in matches], dimensions
            )
            if chosen is not None:
                return chosen, dict(matches)[chosen], True
        value = self._lower_value(index, scope, context, static_bindings, path)
        value_type = self._value_type(value, context, index)
        split = tensor_shape(value_type)
        entry_type = value_type if split is None else split[0]
        position = self._position_by_type(index, entry_type, dimensions, free)
        if entry_type == INT:
            return position, value, False
        if split is not None:
            return (
                position,
                self._ordinal(value, entry_type, value_type, context, index),
                True,
            )
        dimension = dimensions[position]
        if isinstance(dimension, AxisExtent):
            return (
                position,
                self._position_of(
                    cast(TypeExpr, dimension.axis), value, index, path, context
                ),
                True,
            )
        return (
            position,
            self._ordinal(value, value_type, value_type, context, index),
            True,
        )

    def _axis_of_index(
        self: _Elaborator,
        index: object,
        candidates: Sequence[int],
        dimensions: tuple[IndexTerm, ...],
    ) -> int | None:
        """The axis an index selects among the free axes it is an element of.

        One rule serves every index that is not an ``Int``, closed or built
        around binders: the axes of one type are read in the order of the
        tensor's type, so the index selects the first free axis of its
        type. An index that is an element of axes of distinct types, as a
        structured index may be, names no axis and is refused.

        Parameters
        ----------
        index : object
            The index, the refusal's location.
        candidates : Sequence[int]
            The places of the free axes the index is an element of, in
            order.
        dimensions : tuple[IndexTerm, ...]
            The tensor's axes, in the order of its type.

        Returns
        -------
        int or None
            The place of the axis selected; ``None`` when there is no
            candidate.

        Raises
        ------
        QiecDiagnosticError
            If the candidates are axes of more than one type.
        """
        if len({dimensions[place] for place in candidates}) > 1:
            self._refuse_selection(
                index,
                phrase(
                    "the index is an element of more than one of this tensor's axes [",
                    *_mention_dimensions(tuple(dimensions[p] for p in candidates)),
                    "], of distinct types; annotate it with the type of the axis it "
                    "selects, as `(i : T)`",
                ),
            )
        return candidates[0] if candidates else None

    def _position_by_type(
        self: _Elaborator,
        index: object,
        value_type: TypeExpr,
        dimensions: tuple[IndexTerm, ...],
        free: Sequence[int],
    ) -> int:
        """The first free axis a value of a type selects.

        An ``Int`` selects the first free positional axis; an element of
        ``Fin e`` the first free axis whose dimension is ``e``; an element
        of a named type, closed or abstract, the first free axis over that
        type. A tensor of indices selects the axis its entries select.

        Parameters
        ----------
        index : object
            The index, the refusal's location.
        value_type : TypeExpr
            The index's type.
        dimensions : tuple[IndexTerm, ...]
            The tensor's axes, in the order of its type.
        free : Sequence[int]
            The places of the unselected axes, in order.

        Returns
        -------
        int
            The place of the axis selected.

        Raises
        ------
        QiecDiagnosticError
            If no free axis is selected by a value of the type.
        """
        named = (AxisExtent, AbstractAxisExtent)
        extent = fin_extent(value_type)
        if value_type == INT:
            for position in free:
                if not isinstance(dimensions[position], named):
                    return position
            self._refuse_selection(
                index,
                phrase(
                    "an Int selects a positional axis, and this tensor's axes [",
                    *_mention_dimensions(dimensions),
                    "] have none left; a named axis is selected by a value of its type",
                    *_named_axis_remedy(dimensions, free),
                ),
            )
        candidates: list[int] = []
        for position in free:
            dimension = dimensions[position]
            if extent is not None:
                if not isinstance(dimension, named) and dimension == extent:
                    candidates.append(position)
            elif isinstance(dimension, named) and dimension.axis == value_type:
                candidates.append(position)
        chosen = self._axis_of_index(index, candidates, dimensions)
        if chosen is not None:
            return chosen
        hint: tuple[str | Mention, ...] = ()
        if self._element_count(value_type) is not None and any(
            not isinstance(dimensions[place], named) for place in free
        ):
            hint = ("; an Int position on a positional axis is written `int(i)`",)
        self._refuse_selection(
            index,
            phrase(
                "an index of type ",
                mention_type(value_type),
                " selects none of this tensor's axes [",
                *_mention_dimensions(dimensions),
                "]",
                *hint,
            ),
            operand=value_type,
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
                return binding.ordinal if binding.element == axis else None
        if not any(name in self._axis_binders for name in free_let_names(authored)):
            if isinstance(authored, LetExprInjection) and not (
                isinstance(axis, VariantType) and authored.label in axis.row.labels
            ):
                return None
            if not isinstance(self._type_dimension(axis, authored), AxisExtent):
                return None
            value = self._lower_value(
                authored, scope, context, static_bindings, path, expected=axis
            )
            if self._value_type(value, context, authored) != axis:
                return None
            return self._position_of(axis, value, authored, path, context)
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
        axis: TypeExpr,
        value: Value,
        authored: surface.LetExprNode,
        path: tuple[str | int, ...],
        context: CheckContext,
    ) -> Value:
        """The position of a value on the axis of its type.

        Parameters
        ----------
        axis : TypeExpr
            The finite type of the axis, of a known size.
        value : Value
            A value of the type.
        authored : surface.LetExprNode
            The index as written.
        path : tuple[str | int, ...]
            Structural path of the index.
        context : CheckContext
            Value bindings in scope.

        Returns
        -------
        Value
            An ``Int`` literal for a closed value, else the position
            computed from the value's parts.

        Raises
        ------
        QiecDiagnosticError
            If a closed value is not an element of the axis's type.
        """
        tree = self._element_tree(value)
        if tree is not None:
            try:
                return LiteralValue(
                    value=element_ordinal(cast(AxisType, axis), tree, self.registry),
                    type=INT,
                )
            except FiniteAxisError as error:
                self._fail(
                    authored,
                    error.message if error.phrase is None else error.phrase,
                    code=error.code,
                )
        return self._encode_element(axis, value, authored, path, context)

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
        context: CheckContext,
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
        context : CheckContext
            Value bindings in scope.

        Returns
        -------
        Value
            The ``Int`` position: the position a value decoded from a
            position was decoded from, a Boolean read as ``0`` or ``1``,
            the mixed-radix combination of a tuple's or a record's parts,
            and the [`Ordinal`][quivers.qiec.terms.Ordinal] of a value of a
            type with a family, a variant, or an index sort in it.
        """
        if isinstance(value, FromOrdinal | LetValue):
            return self._ordinal(value, axis, axis, context, authored)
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
            return self._ordinal(value, axis, axis, context, authored)
        rank: Value = self._int(0)
        for position, (part_type, part) in enumerate(parts):
            count = axis_cardinality(part_type, self.registry)
            encoded = self._encode_element(
                part_type, part, authored, (*path, position), context
            )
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
            range, or among a sum's summands by the same; for ``Fin e``, the
            checked projection of the position.
        """
        if fin_extent(axis) is not None:
            return FromOrdinal(value=ordinal, result_type=axis)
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
        summands = sum_summands(axis)
        if summands is not None:
            choices = tuple(
                (
                    axis_cardinality(cast(TypeExpr, summand), self.registry),
                    lambda offset, position=position, summand=summand: SumInjection(
                        position=position,
                        payload=self._decode_element(
                            cast(TypeExpr, summand), offset, authored, (*path, position)
                        ),
                        result_type=axis,
                    ),
                )
                for position, summand in enumerate(summands)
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
            raise FiniteAxisError(
                phrase(mention_axis(axis), " has no run-time elements")
            )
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
