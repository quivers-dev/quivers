"""The erasure of axis names and finite elements at the first-order boundary.

Compiled and exported readers hold arrays by position and have no values of
named finite types. This module gives a checked module the form they read.

**Axes.** A named extent becomes its plain extent, in the canonical order of
its type.

**Elements.** An element of a finite type is held as its ordinal, the
position the canonical order gives it
([`axis_elements`][quivers.qiec.axes.axis_elements]):

| Type | Held as |
| --- | --- |
| ``Fin n`` | the ``Int`` it is |
| a finite closed family, a sum of finite types | its ordinal, an ``Int`` |
| ``Bool``, ``Unit`` | itself |
| a product | the tuple of its components, each held by this table |
| any other type | itself, over the erasure of its parts |

Where elements are erased, how one is held is a function of its type alone,
given by this table.
`Erasure.encode` and `Erasure.decode` are the only conversions between an
element so held and its position, and each is the inverse of the other on every
element of a finite type.

A term that builds an element computes its ordinal by mixed radix, a case on
one compares the ordinal and takes the fields as its digits, and the two
terms that pass between an element and its position,
[`Ordinal`][quivers.qiec.terms.Ordinal] and
[`FromOrdinal`][quivers.qiec.terms.FromOrdinal], are the coercions between a
type's row in the table and ``Int``: the identity for a type held as its
ordinal, and the mixed-radix encoding of a product. The element an open static
term denotes ([`StaticElement`][quivers.qiec.terms.StaticElement]) keeps its
type under an ``Ordinal``, whose number is known once the term is closed.

**Two regimes.** Whether elements are ordinals is a property of a module. The
erasure records it on the module it returns
([`ErasedForm`][quivers.qiec.erasure.ErasedForm]), and a module's registry
checks the record and types the module's terms by it.

- A module erased with ``elements=True`` holds elements by the table above. The
  exported readers take it.
- A module erased with ``elements=False`` has lost its axis names and holds an
  element of a family or sum as itself. A host runs its entries, and the host
  holds a constructor, or a law over constructors, as the entry's checked type
  says.

Within one module how an element is held is a function of its type alone. A
value passes between a module that keeps elements and one that erases them only
through a conversion between an element and its position: `Erasure.encode` and
`Erasure.decode` on terms, and [`element_ordinal`][quivers.qiec.axes.element_ordinal]
and [`element_at`][quivers.qiec.axes.element_at] on values, which count by the
same canonical order.

**Instantiation.** A declaration that mentions ``Option[A]`` holds it as a
family, since ``Option[A]`` is not finite for every ``A``. Its uses at
``A = Bool`` must hold the same type the same way, so an instance of a
declared type is *pinned*, and held as itself, wherever a declaration the
module keeps open instantiates to it. Elimination copies each computation
whose static binder decides whether a type is finite, so a pin remains only
where a family's field or an operation's type applies another family.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, cast

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.abstract_families import enumerable
from quivers.qiec.axes import (
    Declarations,
    constructor_field_types,
    enumerated_types,
    family_of,
    product_components,
)
from quivers.qiec.canonical import tensor_shape, tensor_type
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.identifiers import (
    ComputationId,
    ConstructorId,
    FamilyId,
    OperationId,
    SourceOrigin,
)
from quivers.qiec.index_sort_types import index_sort_families
from quivers.qiec.kinds import NAT, IndexBinder, Telescope, TypeBinder
from quivers.qiec.primitives import primitive
from quivers.qiec.substitution import StaticSubstitution, substitute_type
from quivers.qiec.terms import (
    Bind,
    Call,
    Case,
    Comprehension,
    Computation,
    ConstructorValue,
    FromOrdinal,
    Gather,
    If,
    IndexFold,
    IndexScan,
    LetBinding,
    LetValue,
    LiteralValue,
    Local,
    Loop,
    Ordinal,
    Perform,
    PrimitiveApplication,
    Projection,
    Return,
    StaticElement,
    SumCase,
    SumInjection,
    TransportValue,
    Traverse,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.types import (
    BOOL,
    INT,
    UNIT,
    AbstractAxisExtent,
    AxisExtent,
    IndexLiteral,
    IndexTerm,
    IndexVariable,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    TypeVariable,
    fin_extent,
    is_type,
    render_static,
    size_atoms,
    sum_summands,
)

if TYPE_CHECKING:
    from quivers.qiec.module import QiecModule

ERASURE_ORIGIN = SourceOrigin(
    module="quivers",
    structural_path=("element-erasure",),
    role="primitive",
    source_protocol="qiec",
)
"""The origin of the arithmetic erasure writes, which no source line spells."""


BOOL_POSITION = "bool_to_int"
"""The primitive giving a ``Bool``'s position, which `Erasure.encode` applies."""


class ElementAlternative(QiecModel):
    """One way to build an element of a type held as its ordinal.

    Parameters
    ----------
    key
        The family constructor's identity, or the summand's position.
    offset
        The ordinal of the alternative's first element.
    size
        How many elements the alternative has.
    fields
        The types of the constructor's fields, or the summand alone.
    """

    key: ConstructorId | int = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    offset: int
    size: int
    fields: tuple[TypeExpr, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class ErasedForm(QiecModel):
    """What a module records of its erasure.

    Parameters
    ----------
    elements : bool
        Whether elements of finite families and sums are ordinals. When
        False they are held as themselves and the axes alone are erased.
    pinned : tuple[TypeExpr, ...]
        The finite instances held as themselves although elements are
        ordinals.
    """

    elements: bool
    pinned: tuple[TypeExpr, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class ModuleFamilies:
    """The families a module declares, with those of its finite index sorts.

    Parameters
    ----------
    module : QiecModule
        The module.
    """

    def __init__(self, module: QiecModule) -> None:
        self._families = {family.id: family for family in module.families}
        self._constructors = {item.id: item for item in module.constructors}
        for item in index_sort_families(module.index_sorts):
            self._families.setdefault(item.family.id, item.family)
            for constructor in item.constructors:
                self._constructors.setdefault(constructor.id, constructor)

    @property
    def families(self) -> Mapping[FamilyId, FamilyDecl]:
        """The families, by identity.

        Returns
        -------
        Mapping[FamilyId, FamilyDecl]
            The families.
        """
        return self._families

    @property
    def constructors(self) -> Mapping[ConstructorId, ConstructorDecl]:
        """The constructors, by identity.

        Returns
        -------
        Mapping[ConstructorId, ConstructorDecl]
            The constructors.
        """
        return self._constructors


class FiniteLayout:
    """Which types are held as their ordinals, and how ordinals decompose.

    Parameters
    ----------
    declarations : Declarations
        The families and constructors in scope.
    pinned : frozenset[TypeExpr]
        The instances held as themselves (see the module's docstring).
    elements : bool
        Whether a finite family or sum is held as its ordinal; when False
        each is held as itself, and only ``Fin n`` is a number.
    """

    def __init__(
        self,
        declarations: Declarations,
        pinned: frozenset[TypeExpr] = frozenset(),
        *,
        elements: bool = True,
    ) -> None:
        self.elements = elements
        self.declarations = declarations
        self.pinned = pinned
        self._alternatives: dict[TypeExpr, tuple[ElementAlternative, ...] | None] = {}
        self._held = enumerated_types(declarations)

    def over(self, declarations: Declarations) -> FiniteLayout:
        """This layout, reading its families from other declarations.

        Parameters
        ----------
        declarations : Declarations
            The families and constructors to read.

        Returns
        -------
        FiniteLayout
            The layout with the same pinned instances and treatment of elements.
        """
        return FiniteLayout(declarations, self.pinned, elements=self.elements)

    def alternatives(self, type_: TypeExpr) -> tuple[ElementAlternative, ...] | None:
        """The alternatives of a named type held as its ordinal.

        Parameters
        ----------
        type_ : TypeExpr
            A type.

        Returns
        -------
        tuple[ElementAlternative, ...] or None
            One alternative per constructor or summand, in order, or
            ``None`` for a type not held so: one that is no family or sum,
            is not finite, has no elements, or is pinned, and for every type
            when the layout holds elements as themselves. ``Fin n`` is held
            as its ordinal and has no alternatives.
        """
        if not self.elements:
            return None
        if not isinstance(type_, TypeApplication) or type_ in self.pinned:
            return None
        if type_ in self._alternatives:
            return self._alternatives[type_]
        found = self._read(type_)
        self._alternatives[type_] = found
        return found

    def _read(self, type_: TypeApplication) -> tuple[ElementAlternative, ...] | None:
        """Read the alternatives of a family or sum.

        Parameters
        ----------
        type_ : TypeApplication
            The type.

        Returns
        -------
        tuple[ElementAlternative, ...] or None
            As `alternatives` returns.
        """
        parts: list[tuple[ConstructorId | int, tuple[TypeExpr, ...]]] = []
        summands = sum_summands(type_)
        if summands is not None:
            parts.extend(
                (position, (summand,))
                for position, summand in enumerate(summands)
                if is_type(summand)
            )
        else:
            family = family_of(type_, self.declarations)
            if family is None or family.indices or not enumerable(family):
                return None
            if self._held.is_recursive(type_):
                return None
            for identity in family.constructors:
                constructor = self.declarations.constructors[identity]
                if constructor.telescope:
                    return None
                parts.append(
                    (identity, constructor_field_types(family, constructor, type_))
                )
        result: list[ElementAlternative] = []
        offset = 0
        for key, fields in parts:
            size = self.product_size(fields)
            if size is None:
                return None
            result.append(
                ElementAlternative(key=key, offset=offset, size=size, fields=fields)
            )
            offset += size
        return tuple(result) if offset else None

    def size(self, type_: TypeExpr) -> int | None:
        """How many elements a type has, when each has a computed ordinal.

        Parameters
        ----------
        type_ : TypeExpr
            A type.

        Returns
        -------
        int or None
            The count, or ``None`` for a type that is not finite, whose
            size is not yet known, or that is pinned.
        """
        if type_ == BOOL:
            return 2
        if type_ == UNIT:
            return 1
        extent = fin_extent(type_)
        if extent is not None:
            known = isinstance(extent, IndexLiteral) and isinstance(extent.value, int)
            return cast(int, extent.value) if known else None
        components = product_components(type_)
        if components is not None:
            return self.product_size(components)
        alternatives = self.alternatives(type_)
        if alternatives is None:
            return None
        return alternatives[-1].offset + alternatives[-1].size

    def product_size(self, types: tuple[TypeExpr, ...]) -> int | None:
        """How many tuples of elements of several types there are.

        Parameters
        ----------
        types : tuple[TypeExpr, ...]
            The types.

        Returns
        -------
        int or None
            The product of their sizes, or ``None`` when one has none.
        """
        total = 1
        for type_ in types:
            size = self.size(type_)
            if size is None:
                return None
            total *= size
        return total

    def held_as_ordinal(self, type_: TypeExpr) -> bool:
        """Whether an element of a type is held as its ordinal.

        Parameters
        ----------
        type_ : TypeExpr
            A type.

        Returns
        -------
        bool
            True for ``Fin e`` and for a type with `alternatives`.
        """
        return fin_extent(type_) is not None or self.alternatives(type_) is not None


def _children(node: object) -> tuple[object, ...]:
    """The parts of a kernel record or tuple.

    Parameters
    ----------
    node : object
        A node.

    Returns
    -------
    tuple[object, ...]
        Its items or field values; nothing for a leaf.
    """
    if isinstance(node, tuple):
        return node
    if isinstance(node, QiecModel):
        return tuple(getattr(node, name) for name in type(node).__field_specs__)
    return ()


def _models(root: object) -> Iterator[QiecModel]:
    """Every kernel record under a root, each once.

    Parameters
    ----------
    root : object
        The root.

    Yields
    ------
    QiecModel
        Each record.
    """
    seen: set[int] = set()
    stack: list[object] = [root]
    while stack:
        node = stack.pop()
        if id(node) in seen or not isinstance(node, tuple | QiecModel):
            continue
        seen.add(id(node))
        if isinstance(node, QiecModel):
            yield node
        stack.extend(_children(node))


def open_applications(root: object) -> tuple[TypeApplication, ...]:
    """The applied families and sums under a type that mention a variable.

    Parameters
    ----------
    root : object
        A type, or a tuple of them.

    Returns
    -------
    tuple[TypeApplication, ...]
        Each family or sum applied to an argument that mentions a type or
        index variable. ``Fin e``, a product and a tensor are held the
        same way at every instance, so they are not among them.
    """
    return tuple(
        node
        for node in _models(root)
        if isinstance(node, TypeApplication)
        and node.arguments
        and fin_extent(node) is None
        and tensor_shape(node) is None
        and product_components(node) is None
        and any(
            isinstance(item, TypeVariable | IndexVariable)
            for item in _models(node.arguments)
        )
    )


def _instantiation(
    telescope: Telescope, arguments: tuple[StaticArgument, ...]
) -> StaticSubstitution:
    """The substitution a telescope's instantiation is.

    Parameters
    ----------
    telescope : Telescope
        The binders.
    arguments : tuple[StaticArgument, ...]
        One argument per binder.

    Returns
    -------
    StaticSubstitution
        The type and index arguments by binder name.
    """
    pairs = tuple(zip(telescope, arguments, strict=False))
    return StaticSubstitution(
        types=tuple(
            (binder.name, cast(TypeExpr, argument))
            for binder, argument in pairs
            if isinstance(binder, TypeBinder)
        ),
        indices=tuple(
            (binder.name, cast(IndexTerm, argument))
            for binder, argument in pairs
            if isinstance(binder, IndexBinder)
        ),
    )


def _instances(
    module: QiecModule, declarations: Declarations
) -> Iterator[tuple[tuple[TypeExpr, ...], Telescope, tuple[StaticArgument, ...]]]:
    """Every declared signature a module instantiates, with its arguments.

    A module states the same instance of a declaration at many places. The
    types of a declaration are read once, and each of its distinct instances
    is given once.

    Parameters
    ----------
    module : QiecModule
        The module.
    declarations : Declarations
        Its families and constructors.

    Yields
    ------
    tuple[tuple[TypeExpr, ...], Telescope, tuple[StaticArgument, ...]]
        The types a computation's signature, a family's constructors or an
        operation states, its binders, and one instance of them.
    """
    computations = {item.id: item for item in module.computations}
    operations = {
        operation.id: (effect, operation)
        for effect in module.effects
        for operation in effect.operations
    }
    given: dict[
        ComputationId | OperationId | FamilyId, dict[tuple[StaticArgument, ...], None]
    ] = {}
    for node in _models((module.computations, module.handlers, module.constructors)):
        if isinstance(node, Call) and node.static_arguments:
            if node.callee in computations:
                given.setdefault(node.callee, {})[node.static_arguments] = None
        elif isinstance(node, Perform):
            request = node.request
            if request.operation in operations:
                given.setdefault(request.operation, {})[
                    (*request.effect.arguments, *request.static_arguments)
                ] = None
        elif isinstance(node, TypeApplication) and node.arguments:
            family = family_of(node, declarations)
            if family is not None:
                given.setdefault(family.id, {})[node.arguments] = None
    for identity, instances in given.items():
        if isinstance(identity, ComputationId):
            callee = computations[identity]
            types = (
                *(parameter.type for parameter in callee.parameters),
                callee.type.result,
            )
            telescope = callee.telescope
        elif isinstance(identity, OperationId):
            effect, operation = operations[identity]
            types = (
                *(argument.type for argument in operation.arguments),
                operation.result_type,
            )
            telescope = (*effect.telescope, *operation.telescope)
        else:
            family = declarations.families[identity]
            types = tuple(
                field.type
                for constructor in family.constructors
                if constructor in declarations.constructors
                for field in declarations.constructors[constructor].fields
            )
            telescope = family.parameters
        for arguments in instances:
            yield types, telescope, arguments


def module_layout(module: QiecModule) -> FiniteLayout:
    """The layout a module's finite types are erased by.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    FiniteLayout
        The layout, with every instance pinned that a declaration of the
        module holds as a family.
    """
    declarations = ModuleFamilies(module)
    candidates: set[TypeExpr] = set()
    opened: dict[tuple[TypeExpr, ...], tuple[TypeApplication, ...]] = {}
    for types, telescope, arguments in _instances(module, declarations):
        if types not in opened:
            opened[types] = tuple(dict.fromkeys(open_applications(types)))
        if not opened[types]:
            continue
        substitution = _instantiation(telescope, arguments)
        for application in opened[types]:
            candidates.add(substitute_type(application, substitution))
    layout = FiniteLayout(declarations)
    pinned = frozenset(
        candidate
        for candidate in candidates
        if layout.alternatives(candidate) is not None
    ).union(() if module.erasure is None else module.erasure.pinned)
    return FiniteLayout(declarations, pinned)


def _number(value: int) -> LiteralValue:
    """An ``Int`` literal.

    Parameters
    ----------
    value : int
        The number.

    Returns
    -------
    LiteralValue
        The literal.
    """
    return LiteralValue(value=value, type=INT)


def _known(value: Value) -> int | None:
    """The integer a value is, when it is a literal.

    Parameters
    ----------
    value : Value
        A value.

    Returns
    -------
    int or None
        The integer, or ``None`` for any other value.
    """
    if isinstance(value, LiteralValue) and value.type == INT:
        return cast(int, value.value)
    return None


def _arithmetic(name: str, left: Value, right: Value) -> Value:
    """An integer primitive applied to two values.

    Parameters
    ----------
    name : str
        The primitive.
    left : Value
        Its first argument.
    right : Value
        Its second argument.

    Returns
    -------
    Value
        The application.
    """
    signature = primitive(name)
    return PrimitiveApplication(
        primitive=signature.id,
        name=signature.name,
        arguments=(left, right),
        result_type=signature.result,
        origin=ERASURE_ORIGIN,
    )


def _sum(left: Value, right: Value) -> Value:
    """The sum of two ordinals, computed when both are known.

    Parameters
    ----------
    left : Value
        An ``Int``.
    right : Value
        An ``Int``.

    Returns
    -------
    Value
        Their sum, without a zero term.
    """
    first, second = _known(left), _known(right)
    if first is not None and second is not None:
        return _number(first + second)
    if first == 0:
        return right
    if second == 0:
        return left
    return _arithmetic("add_int", left, right)


def _scaled(value: Value, factor: int) -> Value:
    """A multiple of an ordinal, computed when the ordinal is known.

    Parameters
    ----------
    value : Value
        An ``Int``.
    factor : int
        The multiplier.

    Returns
    -------
    Value
        The product.
    """
    known = _known(value)
    if known is not None:
        return _number(known * factor)
    return value if factor == 1 else _arithmetic("mul_int", value, _number(factor))


def _digit(value: Value, stride: int, size: int, *, leading: bool) -> Value:
    """One mixed-radix digit of a nonnegative ordinal in range.

    Parameters
    ----------
    value : Value
        The ordinal.
    stride : int
        The product of the sizes of the later digits.
    size : int
        The digit's size.
    leading : bool
        Whether the digit is the first, which no remainder bounds.

    Returns
    -------
    Value
        The digit.
    """
    known = _known(value)
    if known is not None:
        return _number(known // stride % size)
    if size == 1:
        return _number(0)
    quotient = value if stride == 1 else _arithmetic("div_int", value, _number(stride))
    return quotient if leading else _arithmetic("mod_int", quotient, _number(size))


_READ_WHOLE = (
    AxisExtent,
    AbstractAxisExtent,
    IndexVariable,
    StaticElement,
    TypeApplication,
)
"""The nodes a rule of the erasure reads as one: extents, types and static terms.

A type held as its ordinal is replaced whatever its arguments are, and an open
static term is left as it stands, so their parts are entered only by the rule
that needs them.
"""


def _is_open_ordinal(node: object) -> bool:
    """Whether a node is the number of the element an open static term denotes.

    Parameters
    ----------
    node : object
        A kernel node.

    Returns
    -------
    bool
        True for an ``Ordinal`` over a ``StaticElement``.
    """
    return isinstance(node, Ordinal) and isinstance(node.value, StaticElement)


def _read_whole(node: object) -> bool:
    """Whether erasure reads a node without erasing its parts first.

    An open ordinal is its own erasure, though the static element in it, met
    anywhere else, erases to that ordinal.

    Parameters
    ----------
    node : object
        A kernel node.

    Returns
    -------
    bool
        True when the node's erasure is a function of the node itself.
    """
    return isinstance(node, _READ_WHOLE) or _is_open_ordinal(node)


class Erasure:
    """Erase the axis names and finite elements of one kernel graph.

    Parameters
    ----------
    layout : FiniteLayout
        How each finite type is held.
    """

    def __init__(self, layout: FiniteLayout) -> None:
        self.layout = layout
        self._memo: dict[int, object] = {}
        self._kept: list[object] = []
        self._ranges: dict[Local, int] = {}
        self._serial = 0

    def erase[T](self, node: T) -> T:
        """The erasure of a node and everything under it.

        Parameters
        ----------
        node : T
            A kernel record, a tuple, or a leaf.

        Returns
        -------
        T
            The erased node; the node itself when nothing under it changes.

        Raises
        ------
        TypeError
            If the node holds the size of an abstract family outside the
            axis it sizes, which only a checking program's types reach.
        """
        if id(node) not in self._memo:
            self._settle(node)
        return cast(T, self._memo[id(node)])

    def _settle(self, root: object) -> None:
        """Erase a node after every node under it.

        The pending nodes are a list, so neither a program's length nor an
        expression's nesting is bounded by the interpreter's stack: when a
        node is erased, its parts are in the memo.

        Parameters
        ----------
        root : object
            A node not met before.

        Raises
        ------
        TypeError
            As `erase` does.
        """
        pending: list[tuple[object, bool]] = [(root, False)]
        while pending:
            node, parts_done = pending.pop()
            if id(node) in self._memo:
                continue
            if not parts_done and not _read_whole(node):
                self._note_ranges(node)
                pending.append((node, True))
                pending.extend(
                    (part, False)
                    for part in reversed(_children(node))
                    if isinstance(part, tuple | QiecModel)
                )
                continue
            self._memo[id(node)] = self._erased(node)
            # The memo is keyed by identity, so what it names stays alive.
            self._kept.append(node)

    def _erased(self, node: object) -> object:
        """Erase one node not met before.

        Parameters
        ----------
        node : object
            The node.

        Returns
        -------
        object
            Its erasure.

        Raises
        ------
        TypeError
            As `erase` does.
        """
        if isinstance(node, AxisExtent):
            return IndexLiteral(value=node.value, sort=NAT)
        if isinstance(node, AbstractAxisExtent):
            if not size_atoms(node.size):
                return self.erase(node.size)
            axis = self.erase(node.axis)
            return node if axis is node.axis else node.with_(axis=axis)
        if isinstance(node, IndexVariable) and node.size_of is not None:
            raise TypeError(
                f"the size {render_static(node)} of an abstract family reaches the "
                "first-order boundary, which only a checking program's abstract "
                "type would"
            )
        if isinstance(node, TypeApplication) and self.layout.held_as_ordinal(node):
            return INT
        if isinstance(node, StaticElement):
            if not self.layout.held_as_ordinal(node.result_type):
                return node
            return Ordinal(value=node, axis=node.result_type, result_type=INT)
        if _is_open_ordinal(node):
            # The number of an open static term is fixed when the term is
            # closed, so the coercion stays until then.
            return node
        if isinstance(node, Ordinal):
            encoded = self._mapped(node.value, node.axis, self.encode)
            if encoded is not None:
                return encoded
        if isinstance(node, FromOrdinal):
            shape = tensor_shape(node.result_type)
            element = node.result_type if shape is None else shape[0]
            decoded = self._projected(node, element, shape)
            if decoded is not None:
                return decoded
        if isinstance(node, ConstructorValue):
            built = self._built(node.result_type, node.constructor, node.fields)
            if built is not None:
                return built
        if isinstance(node, SumInjection):
            built = self._built(node.result_type, node.position, (node.payload,))
            if built is not None:
                return built
        if isinstance(node, Case):
            chosen = self._analyzed(
                node.scrutinee,
                {
                    branch.constructor: (branch.fields, branch.body)
                    for branch in node.branches
                },
                node.otherwise,
            )
            if chosen is not None:
                return chosen
        if isinstance(node, SumCase):
            chosen = self._analyzed(
                node.scrutinee,
                {
                    position: ((branch.binder,), branch.body)
                    for position, branch in enumerate(node.branches)
                },
            )
            if chosen is not None:
                return chosen
        if isinstance(node, PrimitiveApplication) and node.name == "structural_equal":
            left, right = node.arguments
            if self.layout.held_as_ordinal(_stated_type(left)):
                return _arithmetic("eq_int", self.erase(left), self.erase(right))
        return self._rebuilt(node)

    def _note_ranges(self, node: object) -> None:
        """Record the positions a loop's index local ranges over in its body.

        Parameters
        ----------
        node : object
            A node about to be entered.
        """
        if isinstance(node, Comprehension | Traverse):
            self._note_range(node.binder, node.extent)
        if isinstance(node, IndexFold | IndexScan | Loop) and node.extent is not None:
            self._note_range(node.binders[-1], node.extent)

    def _rebuilt(self, node: object) -> object:
        """A node over the erasure of its parts.

        Parameters
        ----------
        node : object
            The node.

        Returns
        -------
        object
            The node itself when no part changes.
        """
        if isinstance(node, tuple):
            items = tuple(self.erase(item) for item in node)
            changed = any(new is not old for new, old in zip(items, node, strict=True))
            return items if changed else node
        if isinstance(node, QiecModel):
            changes = {
                name: erased
                for name in type(node).__field_specs__
                if (erased := self.erase(getattr(node, name)))
                is not getattr(node, name)
            }
            return node.with_(**changes) if changes else node
        return node

    def _note_range(self, binder: Local, extent: IndexTerm) -> None:
        """Record the positions a loop's index local ranges over.

        Parameters
        ----------
        binder : Local
            The index local.
        extent : IndexTerm
            The loop's extent.
        """
        value = extent.value if isinstance(extent, AxisExtent | IndexLiteral) else None
        if isinstance(value, int):
            # Two loops may share a local; the longer decides what it ranges over.
            self._ranges[binder] = max(value, self._ranges.get(binder, 0))

    def _fresh(self, stem: str, type_: TypeExpr) -> Local:
        """A local no source binder names.

        Parameters
        ----------
        stem : str
            What the local holds.
        type_ : TypeExpr
            Its erased type.

        Returns
        -------
        Local
            The local.
        """
        self._serial += 1
        return Local(name=f"__{stem}_{self._serial}", type=type_)

    # -- the coercions between an element and its position ------------------

    def encode(self, type_: TypeExpr, value: Value) -> Value | None:
        """The ordinal of an erased element.

        Parameters
        ----------
        type_ : TypeExpr
            The element's source type.
        value : Value
            The erased element.

        Returns
        -------
        Value or None
            An ``Int``, or ``None`` for a type whose ordinals are not
            computed here.
        """
        if self.layout.held_as_ordinal(type_):
            return value
        if type_ == BOOL:
            if isinstance(value, LiteralValue):
                return _number(1 if value.value else 0)
            signature = primitive(BOOL_POSITION)
            return PrimitiveApplication(
                primitive=signature.id,
                name=signature.name,
                arguments=(value,),
                result_type=INT,
                origin=ERASURE_ORIGIN,
            )
        if type_ == UNIT:
            return _number(0)
        components = product_components(type_)
        if components is None or self.layout.product_size(components) is None:
            return None
        if isinstance(value, TupleValue):
            return self._mixed(components, value.items)
        if isinstance(value, Var):
            return self._mixed(
                components,
                tuple(
                    Projection(
                        value=value,
                        position=position,
                        result_type=self.erase(component),
                    )
                    for position, component in enumerate(components)
                ),
            )
        shared = self._fresh("element", self.erase(type_))
        body = self.encode(type_, Var(local=shared))
        assert body is not None, "a product with a size has an ordinal"
        return LetValue(
            bindings=(LetBinding(binder=shared, value=value),),
            body=body,
            result_type=INT,
        )

    def _mixed(
        self, types: tuple[TypeExpr, ...], values: tuple[Value, ...]
    ) -> Value | None:
        """The mixed-radix ordinal of several erased elements.

        Parameters
        ----------
        types : tuple[TypeExpr, ...]
            Their source types, the first varying slowest.
        values : tuple[Value, ...]
            The elements.

        Returns
        -------
        Value or None
            The ordinal, or ``None`` when one has none.
        """
        total: Value = _number(0)
        for type_, value in zip(types, values, strict=True):
            size = self.layout.size(type_)
            digit = self.encode(type_, value)
            if size is None or digit is None:
                return None
            total = _sum(_scaled(total, size), digit)
        return total

    def decode(self, type_: TypeExpr, position: Value) -> Value | None:
        """The erased element at a position known to be in range.

        Parameters
        ----------
        type_ : TypeExpr
            The element's source type.
        position : Value
            Its position, an ``Int``.

        Returns
        -------
        Value or None
            The erased element, or ``None`` for a type whose elements are
            not computed here.
        """
        if self.layout.held_as_ordinal(type_):
            return position
        if type_ == BOOL:
            known = _known(position)
            if known is not None:
                return LiteralValue(value=known != 0, type=BOOL)
            return _arithmetic("eq_int", position, _number(1))
        if type_ == UNIT:
            return LiteralValue(value=None, type=UNIT)
        components = product_components(type_)
        if components is None or self.layout.product_size(components) is None:
            return None
        if isinstance(position, Var | LiteralValue):
            items = self._digits(components, position)
            if items is None:
                return None
            return TupleValue(items=items, result_type=self.erase(type_))
        shared = self._fresh("position", INT)
        body = self.decode(type_, Var(local=shared))
        assert body is not None, "a product with a size has an element per position"
        return LetValue(
            bindings=(LetBinding(binder=shared, value=position),),
            body=body,
            result_type=self.erase(type_),
        )

    def _digits(
        self, types: tuple[TypeExpr, ...], position: Value
    ) -> tuple[Value, ...] | None:
        """The erased elements whose mixed-radix ordinal is a position.

        Parameters
        ----------
        types : tuple[TypeExpr, ...]
            The elements' source types.
        position : Value
            The ordinal.

        Returns
        -------
        tuple[Value, ...] or None
            One element per type, or ``None`` when one has no size.
        """
        items: list[Value] = []
        stride = self.layout.product_size(types)
        if stride is None:
            return None
        for index, type_ in enumerate(types):
            size = self.layout.size(type_)
            assert size, "a type with an element at a position is not empty"
            stride //= size
            element = self.decode(
                type_, _digit(position, stride, size, leading=index == 0)
            )
            if element is None:
                return None
            items.append(element)
        return tuple(items)

    def _mapped(
        self,
        value: Value,
        type_: TypeExpr,
        coerce: Callable[[TypeExpr, Value], Value | None],
    ) -> Value | None:
        """A coercion of an element, or of every entry of a tensor of them.

        Parameters
        ----------
        value : Value
            The source element, or tensor of elements.
        type_ : TypeExpr
            The element type.
        coerce : Callable[[TypeExpr, Value], Value | None]
            `encode`.

        Returns
        -------
        Value or None
            The coerced value, or ``None`` when the type has no coercion.
        """
        erased = self.erase(value)
        shape = tensor_shape(_stated_type(value))
        if shape is None or self.layout.held_as_ordinal(type_):
            return coerce(type_, erased)
        return self._entrywise(
            erased,
            self.erase(shape[1]),
            self.erase(type_),
            INT,
            lambda entry: coerce(type_, entry),
        )

    def _entrywise(
        self,
        value: Value,
        dimensions: tuple[IndexTerm, ...],
        source: TypeExpr,
        target: TypeExpr,
        coerce: Callable[[Value], Value | None],
    ) -> Value | None:
        """A tensor whose entries are coercions of another's.

        Parameters
        ----------
        value : Value
            The erased tensor.
        dimensions : tuple[IndexTerm, ...]
            Its erased dimensions.
        source : TypeExpr
            Its erased element type.
        target : TypeExpr
            The coerced element type.
        coerce : Callable[[Value], Value | None]
            The coercion of an entry.

        Returns
        -------
        Value or None
            The tensor tabulated, or ``None`` when the entry has no
            coercion.
        """
        binders = tuple(self._fresh("entry", INT) for _ in dimensions)
        entry = value
        for depth, binder in enumerate(binders):
            entry = Gather(
                value=entry,
                index=Var(local=binder),
                result_type=tensor_type(source, dimensions[depth + 1 :]),
            )
        body = coerce(entry)
        if body is None:
            return None
        for depth in reversed(range(len(dimensions))):
            body = Comprehension(
                binder=binders[depth],
                extent=dimensions[depth],
                body=body,
                result_type=tensor_type(target, dimensions[depth:]),
            )
        return body

    def _projected(
        self,
        node: FromOrdinal,
        element: TypeExpr,
        shape: tuple[TypeExpr, tuple[IndexTerm, ...]] | None,
    ) -> Value | None:
        """The erasure of a checked projection onto a finite type.

        Parameters
        ----------
        node : FromOrdinal
            The projection.
        element : TypeExpr
            The type of the elements it gives.
        shape : tuple[TypeExpr, tuple[IndexTerm, ...]] or None
            Their tensor's shape, when positions are projected entrywise.

        Returns
        -------
        Value or None
            The elements at the positions, which are selected from the
            type's positions unless they are in range by construction, so
            one outside them fails as every out-of-range selection does;
            ``None`` when the type's elements are not computed here.
        """
        extent = fin_extent(element)
        if extent is None:
            size = self.layout.size(element)
            if size is None:
                return None
            extent = IndexLiteral(value=size, sort=NAT)
        dimensions = () if shape is None else self.erase(shape[1])
        positions = self._in_range(node.value, self.erase(extent), dimensions)
        if shape is None or self.layout.held_as_ordinal(element):
            return self.decode(element, positions)
        return self._entrywise(
            positions,
            dimensions,
            INT,
            self.erase(element),
            lambda entry: self.decode(element, entry),
        )

    def _in_range(
        self, value: Value, extent: IndexTerm, dimensions: tuple[IndexTerm, ...]
    ) -> Value:
        """Positions checked against an extent.

        Parameters
        ----------
        value : Value
            The source position, or tensor of positions.
        extent : IndexTerm
            How many positions there are.
        dimensions : tuple[IndexTerm, ...]
            The tensor's erased dimensions; empty for one position.

        Returns
        -------
        Value
            The erased positions, alone when each is in range already: a
            literal, a loop's index over no more positions, or an element
            of a ``Fin`` no longer than the extent. Otherwise their
            selection from the positions tabulated.
        """
        erased = self.erase(value)
        limit = extent.value if isinstance(extent, IndexLiteral) else None
        if isinstance(limit, int):
            known = _known(erased)
            if known is not None and 0 <= known < limit:
                return erased
            if (
                isinstance(value, Var)
                and self._ranges.get(value.local, limit + 1) <= limit
            ):
                return erased
            stated = _stated_type(value)
            shape = tensor_shape(stated)
            held = fin_extent(stated if shape is None else shape[0])
            if (
                isinstance(held, IndexLiteral)
                and isinstance(held.value, int)
                and held.value <= limit
            ):
                return erased
        binder = Local(name="position", type=INT)
        return Gather(
            value=Comprehension(
                binder=binder,
                extent=extent,
                body=Var(local=binder),
                result_type=tensor_type(INT, (extent,)),
            ),
            index=erased,
            result_type=tensor_type(INT, dimensions) if dimensions else INT,
        )

    # -- elements built and taken apart -------------------------------------

    def _built(
        self,
        type_: TypeExpr,
        key: ConstructorId | int,
        fields: tuple[Value, ...],
    ) -> Value | None:
        """The ordinal of an element built by a constructor or an injection.

        Parameters
        ----------
        type_ : TypeExpr
            The element's source type.
        key : ConstructorId or int
            The constructor, or the summand's position.
        fields : tuple[Value, ...]
            The source fields.

        Returns
        -------
        Value or None
            The ordinal, or ``None`` when the type is held as itself.
        """
        alternatives = self.layout.alternatives(type_)
        if alternatives is None:
            return None
        chosen = next(item for item in alternatives if item.key == key)
        inner = self._mixed(chosen.fields, tuple(self.erase(item) for item in fields))
        assert inner is not None, "a field of a type held as its ordinal has one"
        return _sum(_number(chosen.offset), inner)

    def _analyzed(
        self,
        scrutinee: Value,
        branches: Mapping[ConstructorId | int, tuple[tuple[Local, ...], Computation]],
        otherwise: Computation | None = None,
    ) -> Computation | None:
        """The erasure of a case on an element held as its ordinal.

        Parameters
        ----------
        scrutinee : Value
            The source element.
        branches : Mapping
            The locals and body of each alternative considered.
        otherwise : Computation or None
            The body of every alternative without a branch.

        Returns
        -------
        Computation or None
            The branch a known ordinal chooses; otherwise a chain of
            comparisons in the order of the ordinals, each branch reading
            its fields as digits. ``None`` when the type is held as itself.
        """
        alternatives = self.layout.alternatives(_stated_type(scrutinee))
        if alternatives is None:
            return None
        inhabited = [item for item in alternatives if item.size]
        considered = [item for item in inhabited if item.key in branches]
        default = None if len(considered) == len(inhabited) else otherwise
        if default is not None and not considered:
            return self.erase(default)
        if not considered:
            return None
        ordinal = self.erase(scrutinee)
        known = _known(ordinal)
        if known is not None:
            for item in considered:
                if item.offset <= known < item.offset + item.size:
                    return self._branch(item, branches[item.key], ordinal)
            return None if default is None else self.erase(default)
        if not isinstance(ordinal, Var):
            shared = self._fresh("scrutinee", INT)
            return Bind(
                binder=shared,
                first=Return(value=ordinal),
                then=self._chain(considered, branches, default, Var(local=shared)),
            )
        return self._chain(considered, branches, default, ordinal)

    def _chain(
        self,
        considered: list[ElementAlternative],
        branches: Mapping[ConstructorId | int, tuple[tuple[Local, ...], Computation]],
        default: Computation | None,
        ordinal: Var,
    ) -> Computation:
        """The comparisons selecting a branch by its ordinals.

        Parameters
        ----------
        considered : list[ElementAlternative]
            The alternatives with a branch, in order.
        branches : Mapping
            Their locals and bodies.
        default : Computation or None
            The body of the alternatives without a branch.
        ordinal : Var
            The scrutinee's ordinal.

        Returns
        -------
        Computation
            The chain, whose last body needs no comparison: the default, or
            the last branch when there is none. Without a default an earlier
            comparison settles every smaller ordinal, so an alternative needs
            only its upper bound; with one, it needs both.
        """
        if default is None:
            *compared, last = considered
            result = self._branch(last, branches[last.key], ordinal)
        else:
            compared, result = considered, self.erase(default)
        for item in reversed(compared):
            condition = (
                _arithmetic("eq_int", ordinal, _number(item.offset))
                if item.size == 1
                else _arithmetic("lt_int", ordinal, _number(item.offset + item.size))
            )
            if default is not None and item.size > 1:
                condition = _arithmetic(
                    "and",
                    _arithmetic("ge_int", ordinal, _number(item.offset)),
                    condition,
                )
            result = If(
                condition=condition,
                then=self._branch(item, branches[item.key], ordinal),
                otherwise=result,
            )
        return result

    def _branch(
        self,
        item: ElementAlternative,
        branch: tuple[tuple[Local, ...], Computation],
        ordinal: Value,
    ) -> Computation:
        """One branch, with its fields read off the ordinal.

        Parameters
        ----------
        item : ElementAlternative
            The alternative.
        branch : tuple[tuple[Local, ...], Computation]
            Its field locals and body.
        ordinal : Value
            The scrutinee's ordinal, a variable or a literal.

        Returns
        -------
        Computation
            The body under one binding per field.
        """
        locals_, body = branch
        result = self.erase(body)
        if not locals_:
            return result
        within = _sum(ordinal, _number(-item.offset))
        fields = self._digits(item.fields, within)
        assert fields is not None, "a field of a type held as its ordinal has a size"
        for local, field in reversed(tuple(zip(locals_, fields, strict=True))):
            result = Bind(
                binder=self.erase(local), first=Return(value=field), then=result
            )
        return result


class _Unerased(Exception):
    """A node the erasure changes."""


class _FixedPoint(Erasure):
    """The erasure stopped at the first node it changes.

    It asks whether a graph is its own erasure by the erasure's own rules and
    rebuilds nothing. A record that holds declarations and terms over them,
    such as a deduction's guard, is checked when it is built, and a partly
    erased one would be refused.
    """

    def _erased(self, node: object) -> object:
        """The node, when erasure leaves it unchanged.

        Parameters
        ----------
        node : object
            The node.

        Returns
        -------
        object
            The node itself.

        Raises
        ------
        _Unerased
            If erasure changes the node.
        TypeError
            As `Erasure.erase` does.
        """
        if super()._erased(node) is not node:
            raise _Unerased
        return node


def _stated_type(value: Value) -> TypeExpr:
    """The type a value of a checked term states.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    TypeExpr
        A variable's or literal's type, a transport's target, or the
        term's result type.
    """
    if isinstance(value, Var):
        return value.local.type
    if isinstance(value, LiteralValue):
        return value.type
    if isinstance(value, TransportValue):
        return value.target_type
    return cast(TypeExpr, getattr(value, "result_type"))


def erase_axes[T](
    root: T, declarations: Declarations | None = None, *, elements: bool = True
) -> T:
    """Erase the axis names and finite elements of a kernel graph.

    Parameters
    ----------
    root : T
        A module, or any kernel node.
    declarations : Declarations or None
        The families in scope of a node, against which its named types are
        read; without them a node's families are held as themselves. A
        module declares its own.
    elements : bool
        Whether an element of a finite family or sum becomes its ordinal.
        When False it keeps its constructors, for a reader that holds
        decoded elements; axis names are erased either way.

    Returns
    -------
    T
        The graph compiled and exported readers take: every named extent
        plain, and every finite element held as the module's docstring
        states. The root itself when nothing in it changes.

    Raises
    ------
    TypeError
        If the graph holds the size of an abstract family outside the
        abstract axis it sizes: a checking program's types, which no
        backend runs.
    """
    if isinstance(root, QiecModel) and _is_module(root):
        return cast(T, _erased_module(cast("QiecModule", root), elements))
    scope = _NoFamilies() if declarations is None else declarations
    return Erasure(FiniteLayout(scope, elements=elements)).erase(root)


def _is_module(root: QiecModel) -> bool:
    """Whether a kernel record is a module, which declares its families.

    Parameters
    ----------
    root : QiecModel
        The record.

    Returns
    -------
    bool
        True for a record with computations, families and constructors.
    """
    return {"computations", "families", "constructors"} <= set(
        type(root).__field_specs__
    )


class _NoFamilies:
    """The declarations of a node read outside any module: none."""

    @property
    def families(self) -> Mapping[FamilyId, FamilyDecl]:
        """No families.

        Returns
        -------
        Mapping[FamilyId, FamilyDecl]
            An empty mapping.
        """
        return {}

    @property
    def constructors(self) -> Mapping[ConstructorId, ConstructorDecl]:
        """No constructors.

        Returns
        -------
        Mapping[ConstructorId, ConstructorDecl]
            An empty mapping.
        """
        return {}


def _erased_module(module: QiecModule, elements: bool = True) -> QiecModule:
    """The erasure of a module, remembered for the module's life.

    Parameters
    ----------
    module : QiecModule
        The module.
    elements : bool
        Whether an element of a finite family or sum becomes its ordinal.

    Returns
    -------
    QiecModule
        Its erasure, or the module itself when erasure leaves it unchanged.
    """
    key = (id(module), elements)
    entry = _ERASED.get(key)
    if entry is not None and entry[0]() is module:
        return module if entry[1] is None else entry[1]
    layout = (
        module_layout(module)
        if elements
        else FiniteLayout(ModuleFamilies(module), elements=False)
    )
    eraser = Erasure(layout)
    erased = eraser.erase(module)
    form = module.erasure
    # Erasing the elements of a module that holds none changes no term, but
    # it changes what the module records of the elements it may be given.
    if erased is not module or (form is not None and elements and not form.elements):
        plain = FiniteLayout(layout.declarations, elements=elements)
        # A pinned type's parts are erased, which may leave it not finite.
        held = {eraser.erase(type_) for type_ in layout.pinned}
        erased = erased.with_(
            erasure=ErasedForm(
                elements=elements,
                pinned=tuple(
                    sorted(
                        (type_ for type_ in held if plain.alternatives(type_)),
                        key=render_static,
                    )
                ),
            )
        )
    # An unchanged module is remembered as None, so the entry holds no
    # strong reference to the module it is keyed by.
    _ERASED[key] = (
        weakref.ref(module, _forgetter(_ERASED, key)),
        None if erased is module else erased,
    )
    return erased


def is_own_erasure(node: QiecModel, layout: FiniteLayout) -> bool:
    """Whether erasing a node by a layout leaves it unchanged.

    Parameters
    ----------
    node : QiecModel
        A module, or any kernel node.
    layout : FiniteLayout
        How finite types are held.

    Returns
    -------
    bool
        True when the node is already in the form the layout describes.
        Nothing is rebuilt to decide it.
    """
    try:
        _FixedPoint(layout).erase(node)
    except _Unerased:
        return False
    return True


def erased_layout(module: QiecModule) -> FiniteLayout | None:
    """The layout a module records it was erased by.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    FiniteLayout or None
        The layout, or ``None`` for a module that records no erasure.

    Raises
    ------
    ValueError
        If the module is not its own erasure by the layout it records, so
        its terms would be checked in a type system they are not in.
    """
    form = module.erasure
    if form is None:
        return None
    layout = FiniteLayout(
        ModuleFamilies(module), frozenset(form.pinned), elements=form.elements
    )
    known = _VERIFIED.get(id(module))
    if known is not None and known[0]() is module:
        return layout
    # A checking program's types may state the size of an abstract family,
    # which no erased type does, so such a program is never erased.
    if module.checking or not is_own_erasure(module, layout):
        raise ValueError(
            f"module {module.module!r} records an erasure it does not have: a type "
            "in it is not held as the record says"
        )
    _VERIFIED[id(module)] = (
        weakref.ref(module, _forgetter(_VERIFIED, id(module))),
        form,
    )
    return layout


def is_axis_erased(module: QiecModule) -> bool:
    """Whether a module records that its axis names are erased.

    Such a module is in the type system compiled runtimes and transpile
    targets read. `erased_layout` checks the record against the module.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    bool
        True for a module `erase_axes` changed, whether or not it holds
        elements as ordinals.
    """
    return module.erasure is not None


def _forgetter[K, V](
    cache: dict[K, tuple[weakref.ref[QiecModule], V]], key: K
) -> Callable[[weakref.ref[QiecModule]], None]:
    """The callback that drops a collected module's entry from a cache.

    Parameters
    ----------
    cache : dict[K, tuple[weakref.ref[QiecModule], V]]
        The cache, bound when the entry is made, since module globals may
        already be gone at interpreter shutdown.
    key : K
        The key the entry is stored under.

    Returns
    -------
    Callable[[weakref.ref[QiecModule]], None]
        Drops the entry for the dead reference, unless it was replaced.
    """

    def forget(reference: weakref.ref[QiecModule]) -> None:
        """Drop the entry of a collected module, unless already replaced.

        Parameters
        ----------
        reference : weakref.ref[QiecModule]
            The dead reference.
        """
        current = cache.get(key)
        if current is not None and current[0] is reference:
            del cache[key]

    return forget


_ERASED: dict[tuple[int, bool], tuple[weakref.ref[QiecModule], QiecModule | None]] = {}
"""The erasure of each live module already erased, keyed by its identity.

Two equal modules are distinct objects whose readers may compare what they
are given by identity, so an erasure is never shared between them. ``None``
records a module erasure leaves unchanged.
"""

_VERIFIED: dict[int, tuple[weakref.ref[QiecModule], ErasedForm]] = {}
"""Each live module whose recorded erasure was checked, keyed as `_ERASED` is."""


__all__ = ["erase_axes"]
