"""Canonical type constructors and prelude interfaces of the kernel and compiler.

These constructors live in the ``builtin`` namespace, so ``Site``,
``Sampleable``, ``Tensor``, and ``LogWeight`` mean the same type in every
module without any module declaring them. The prelude's handlers are typed
against them, the checker types distribution construction and log-density
evaluation with them, and the compiler elaborates a program's steps into
them. The prelude's effect interfaces and their operations are named
here too, so a module that checks a handler against one need not load the
handlers themselves.
"""

from __future__ import annotations

from quivers.qiec.identifiers import EffectId, OperationId, TypeId
from quivers.qiec.kinds import IndexBinder, ShapeSort, TypeBinder
from quivers.qiec.types import (
    EffectRef,
    IndexTerm,
    RecordType,
    ShapeIndex,
    TypeApplication,
    TypeConstructorRef,
    TypeExpr,
    TypeVariable,
    VariantType,
)


def builtin_constructor(
    name: str, *binders: TypeBinder | IndexBinder
) -> TypeConstructorRef:
    """A type constructor in the ``builtin`` namespace.

    Parameters
    ----------
    name : str
        The constructor's name.
    *binders : TypeBinder | IndexBinder
        Its kinding telescope.

    Returns
    -------
    TypeConstructorRef
        The constructor. Its identity derives from the namespace and the
        name alone, so it is the same constructor in every module.
    """
    return TypeConstructorRef(
        id=TypeId.derive("builtin", name),
        name=name,
        telescope=tuple(binders),
    )


ELEMENT_BINDER = TypeBinder(name="a")
"""The element-type binder ``a`` of the canonical constructors' telescopes."""

SHAPE_BINDER = IndexBinder(name="shape", sort=ShapeSort())
"""The shape-index binder of :data:`TENSOR_CONSTRUCTOR`'s telescope."""

ELEMENT = TypeVariable(name="a")
"""The type variable :data:`ELEMENT_BINDER` binds."""

SITE_CONSTRUCTOR = builtin_constructor("Site", ELEMENT_BINDER)
"""``Site[A]``: a named sample site whose value has type ``A``."""

SAMPLEABLE_CONSTRUCTOR = builtin_constructor("Sampleable", ELEMENT_BINDER)
"""``Sampleable[A]``: a distribution over values of type ``A``."""

TENSOR_CONSTRUCTOR = builtin_constructor("Tensor", ELEMENT_BINDER, SHAPE_BINDER)
"""``Tensor[A](shape)``: an array of ``A`` with a static shape index."""

BIJECTION_CONSTRUCTOR = builtin_constructor(
    "Bijection",
    ELEMENT_BINDER,
    IndexBinder(name="domain", sort=ShapeSort()),
    IndexBinder(name="codomain", sort=ShapeSort()),
)
"""``Bijection[A](domain, codomain)``: a bijection from values of ``A`` of
the domain shape onto values of ``A`` of the codomain shape."""

LOG_WEIGHT = TypeApplication(constructor=builtin_constructor("LogWeight"))
"""``LogWeight``: a log-density contribution."""

BUILTIN_TYPE_CONSTRUCTORS: dict[str, TypeConstructorRef] = {
    "Site": SITE_CONSTRUCTOR,
    "Sampleable": SAMPLEABLE_CONSTRUCTOR,
    "Tensor": TENSOR_CONSTRUCTOR,
    "LogWeight": LOG_WEIGHT.constructor,
    "Bijection": BIJECTION_CONSTRUCTOR,
}
"""The canonical names a source type may refer to without declaring them."""


def site_type(element: TypeExpr) -> TypeApplication:
    """The type of a sample site producing ``element``.

    Parameters
    ----------
    element : TypeExpr
        The sampled value's type.

    Returns
    -------
    TypeApplication
        ``Site[element]``.
    """
    return TypeApplication(constructor=SITE_CONSTRUCTOR, arguments=(element,))


def sampleable_type(element: TypeExpr) -> TypeApplication:
    """The type of a distribution over ``element``.

    Parameters
    ----------
    element : TypeExpr
        The sampled value's type.

    Returns
    -------
    TypeApplication
        ``Sampleable[element]``.
    """
    return TypeApplication(constructor=SAMPLEABLE_CONSTRUCTOR, arguments=(element,))


def tensor_type(
    element: TypeExpr, dimensions: tuple[IndexTerm, ...]
) -> TypeApplication:
    """The type of an array of ``element`` with the given static shape.

    Parameters
    ----------
    element : TypeExpr
        The element type.
    dimensions : tuple[IndexTerm, ...]
        One index term per dimension, outermost first.

    Returns
    -------
    TypeApplication
        ``Tensor[element](shape)``.
    """
    return TypeApplication(
        constructor=TENSOR_CONSTRUCTOR,
        arguments=(element, ShapeIndex(dimensions=dimensions)),
    )


def sampled_element(type_: TypeExpr) -> TypeExpr | None:
    """The value type a ``Sampleable`` produces.

    Parameters
    ----------
    type_ : TypeExpr
        A type that may be a sampleable application.

    Returns
    -------
    TypeExpr | None
        The element type, or ``None`` when ``type_`` is not
        ``Sampleable[A]``.
    """
    if (
        isinstance(type_, TypeApplication)
        and type_.constructor == SAMPLEABLE_CONSTRUCTOR
        and len(type_.arguments) == 1
    ):
        argument = type_.arguments[0]
        if isinstance(argument, TypeApplication | TypeVariable):
            return argument
    return None


def tensor_shape(type_: TypeExpr) -> tuple[TypeExpr, tuple[IndexTerm, ...]] | None:
    """Split a tensor type into its element type and dimensions.

    Parameters
    ----------
    type_ : TypeExpr
        A type that may be a tensor application.

    Returns
    -------
    tuple[TypeExpr, tuple[IndexTerm, ...]] | None
        The element type and dimensions, or ``None`` when ``type_`` is
        not ``Tensor[A](shape)`` with a literal shape. The element is a
        type application (numbers, strings, families, products), a type
        variable, a record, or a variant.
    """
    if (
        isinstance(type_, TypeApplication)
        and type_.constructor == TENSOR_CONSTRUCTOR
        and len(type_.arguments) == 2
    ):
        element, shape = type_.arguments
        if isinstance(
            element, TypeApplication | TypeVariable | RecordType | VariantType
        ) and isinstance(shape, ShapeIndex):
            return element, shape.dimensions
    return None


def _effect_ref(name: str) -> EffectRef:
    """An unsaturated reference to a prelude effect interface.

    Parameters
    ----------
    name : str
        The interface's name.

    Returns
    -------
    EffectRef
        The declaration reference, in the ``prelude`` namespace so it
        names the same interface in every module.
    """
    return EffectRef(id=EffectId.derive("prelude", name), name=name)


def _operation_id(effect: EffectRef, name: str) -> OperationId:
    """The identity of one operation on a prelude interface.

    Parameters
    ----------
    effect : EffectRef
        The interface that declares it.
    name : str
        The operation's name.

    Returns
    -------
    OperationId
        The identity, derived from the interface and the name, so two
        interfaces may each declare `get` without collision.
    """
    return OperationId.derive(str(effect.id), name)


RANDOM = _effect_ref("Random")
"""``Random``: the prelude interface for drawing a value at a sample site."""

RANDOM_SAMPLE = _operation_id(RANDOM, "sample")
"""``Random.sample``: draw a value of type ``A`` at a site from a ``Sampleable[A]``."""

SCORE = _effect_ref("Score")
"""``Score``: the prelude interface for adding a log-density contribution."""

SCORE_ADD = _operation_id(SCORE, "add")
"""``Score.add``: add one ``LogWeight`` to the running score."""

STATE_EFFECT_REF = _effect_ref("State")
"""``State[S]``: the prelude interface for one mutable cell of type ``S``."""

STATE_GET = _operation_id(STATE_EFFECT_REF, "get")
"""``State.get``: read the cell."""

STATE_PUT = _operation_id(STATE_EFFECT_REF, "put")
"""``State.put``: overwrite the cell."""

ABORT = _effect_ref("Abort")
"""``Abort[P]``: the prelude interface for stopping with a payload of type ``P``."""

ABORT_ABORT = _operation_id(ABORT, "abort")
"""``Abort.abort``: stop the computation with an error payload."""

CHOOSE = _effect_ref("Choose")
"""``Choose``: the prelude interface for nondeterministic choice."""

CHOOSE_CHOOSE = _operation_id(CHOOSE, "choose")
"""``Choose.choose``: pick one of a collection of alternatives."""

WEIGHT = _effect_ref("Weight")
"""``Weight[K]``: the prelude interface for accumulating a semiring weight of type ``K``."""

WEIGHT_ADD = _operation_id(WEIGHT, "add")
"""``Weight.add``: fold one weight into the running total in the handler's semiring."""

COMPUTE = _effect_ref("Compute")
"""``Compute[X, A]``: the prelude interface for a host computation; see :data:`COMPUTE_EFFECT`."""

COMPUTE_APPLY = _operation_id(COMPUTE, "apply")
"""``Compute.apply``: run the host computation on an argument of type ``X``."""

PARAM = _effect_ref("Param")
"""``Param``: the prelude interface for learned parameter lookup; see :data:`PARAM_EFFECT`."""

PARAM_GET = _operation_id(PARAM, "get")
"""``Param.get``: read a learned parameter by name."""


__all__ = [
    "RANDOM",
    "RANDOM_SAMPLE",
    "SCORE",
    "SCORE_ADD",
    "STATE_EFFECT_REF",
    "STATE_GET",
    "STATE_PUT",
    "ABORT",
    "ABORT_ABORT",
    "CHOOSE",
    "CHOOSE_CHOOSE",
    "WEIGHT",
    "WEIGHT_ADD",
    "COMPUTE",
    "COMPUTE_APPLY",
    "PARAM",
    "PARAM_GET",
    "BIJECTION_CONSTRUCTOR",
    "BUILTIN_TYPE_CONSTRUCTORS",
    "ELEMENT",
    "ELEMENT_BINDER",
    "LOG_WEIGHT",
    "SAMPLEABLE_CONSTRUCTOR",
    "SHAPE_BINDER",
    "SITE_CONSTRUCTOR",
    "TENSOR_CONSTRUCTOR",
    "builtin_constructor",
    "sampleable_type",
    "sampled_element",
    "site_type",
    "tensor_shape",
    "tensor_type",
]
