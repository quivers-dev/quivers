"""Pushforwards of laws through bijections, as target statements.

A family whose parameters are a law and a chain of bijections, the
contract [`pushforward_parts`][quivers.transpile._pushforwards.pushforward_parts]
reads, is the law of ``f(x)`` for ``x`` drawn from the base law. The plan
states a draw from it through the statements every target already has:

* a latent draw is a draw of ``x`` from the base law under a site of its
  own, and the binding ``f(x)``;
* an observation of ``y`` is the binding ``f^{-1}(y)``, an observation of
  it under the base law, and a score of the log absolute Jacobian
  determinant of ``f^{-1}`` at ``y``.

A bijection's maps are expressions over its argument and its parameters:
a registered bijector's through
[`REGISTERED_BIJECTOR_MAPS`][quivers.transpile._pushforwards.REGISTERED_BIJECTOR_MAPS],
a declared bijector's through its member computations, inlined at the
point. A bijection over whole vectors moves a value's coordinates
together, which a pointwise expression cannot state, so a chain with one
refuses.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.qiec.bijectors import registered_bijectors
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.declared_families import DeclaredBijector
from quivers.qiec.elimination import nodes
from quivers.qiec.families import DistributionFamily
from quivers.qiec.identifiers import SourceOrigin
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.primitives import primitive
from quivers.qiec.terms import (
    BijectorValue,
    DistributionValue,
    LiteralValue,
    Local,
    PrimitiveApplication,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.types import REAL, IndexLiteral, IndexTerm, IndexVariable, TypeExpr
from quivers.transpile._api import UnsupportedConstruct
from quivers.transpile._pure_calls import (
    Callees,
    _LetFloater,
    pure_call_bindings,
    replace_locals,
)

type PointMap = Callable[[Value, Mapping[str, Value]], Value]
"""A map of a bijection at a point, given the bijection's arguments by name."""


class BijectorMaps(ValueModel):
    """A scalar bijection's maps, as expressions over a point.

    Parameters
    ----------
    forward : PointMap
        ``f(x)``.
    inverse : PointMap
        ``f^{-1}(y)``.
    forward_log_det : PointMap
        ``log |f'(x)|``.
    inverse_log_det : PointMap
        ``log |(f^{-1})'(y)|``.
    """

    forward: PointMap = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    inverse: PointMap = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    forward_log_det: PointMap = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    inverse_log_det: PointMap = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


_ORIGIN = SourceOrigin(
    module="quivers.transpile",
    structural_path=("pushforward",),
    role="primitive",
    source_protocol="qvr-transpile",
)


def _rank(type_: TypeExpr) -> int:
    """The number of axes of a value's type.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    int
        The tensor rank; zero for a scalar.
    """
    split = tensor_shape(type_)
    return len(split[1]) if split is not None else 0


def _type(value: Value) -> TypeExpr:
    """The type of a value an expression form reads.

    Parameters
    ----------
    value : Value
        A variable, a literal, or an application.

    Returns
    -------
    TypeExpr
        Its type.
    """
    if isinstance(value, Var):
        return value.local.type
    if isinstance(value, LiteralValue):
        return value.type
    if isinstance(value, PrimitiveApplication):
        return value.result_type
    return REAL


def apply(name: str, *arguments: Value) -> PrimitiveApplication:
    """A primitive applied pointwise, typed as its widest argument.

    Parameters
    ----------
    name : str
        The primitive.
    *arguments : Value
        Its arguments.

    Returns
    -------
    PrimitiveApplication
        The application.
    """
    widest = max((_type(argument) for argument in arguments), key=_rank)
    return PrimitiveApplication(
        primitive=primitive(name).id,
        name=name,
        arguments=arguments,
        result_type=widest,
        origin=_ORIGIN,
    )


def _real(number: float) -> LiteralValue:
    """A real literal.

    Parameters
    ----------
    number : float
        The number.

    Returns
    -------
    LiteralValue
        The literal.
    """
    return LiteralValue(value=number, type=REAL)


def _logit(y: Value) -> Value:
    """``log(y) - log1p(-y)``.

    Parameters
    ----------
    y : Value
        A point of the unit interval.

    Returns
    -------
    Value
        Its logit.
    """
    return apply("sub_real", apply("log", y), apply("log1p", apply("neg_real", y)))


def _log_logistic(x: Value) -> Value:
    """``-softplus(x) - softplus(-x)``, the log derivative of the sigmoid.

    Parameters
    ----------
    x : Value
        A real point.

    Returns
    -------
    Value
        The log derivative.
    """
    return apply(
        "sub_real",
        apply("neg_real", apply("softplus", x)),
        apply("softplus", apply("neg_real", x)),
    )


def _log_unit_derivative(y: Value) -> Value:
    """``-log(y) - log1p(-y)``, the log derivative of the logit.

    Parameters
    ----------
    y : Value
        A point of the unit interval.

    Returns
    -------
    Value
        The log derivative.
    """
    return apply(
        "sub_real",
        apply("neg_real", apply("log", y)),
        apply("log1p", apply("neg_real", y)),
    )


def _softplus_inverse_log_det(y: Value) -> Value:
    """``-log(-expm1(-y))``, the log derivative of the softplus inverse.

    Parameters
    ----------
    y : Value
        A positive point.

    Returns
    -------
    Value
        The log derivative.
    """
    return apply(
        "neg_real",
        apply("log", apply("neg_real", apply("expm1", apply("neg_real", y)))),
    )


REGISTERED_BIJECTOR_MAPS: Mapping[str, BijectorMaps] = {
    "Identity": BijectorMaps(
        forward=lambda x, a: x,
        inverse=lambda y, a: y,
        forward_log_det=lambda x, a: _real(0.0),
        inverse_log_det=lambda y, a: _real(0.0),
    ),
    "Exp": BijectorMaps(
        forward=lambda x, a: apply("exp", x),
        inverse=lambda y, a: apply("log", y),
        forward_log_det=lambda x, a: x,
        inverse_log_det=lambda y, a: apply("neg_real", apply("log", y)),
    ),
    "Log": BijectorMaps(
        forward=lambda x, a: apply("log", x),
        inverse=lambda y, a: apply("exp", y),
        forward_log_det=lambda x, a: apply("neg_real", apply("log", x)),
        inverse_log_det=lambda y, a: y,
    ),
    "Sigmoid": BijectorMaps(
        forward=lambda x, a: apply("sigmoid", x),
        inverse=lambda y, a: _logit(y),
        forward_log_det=lambda x, a: _log_logistic(x),
        inverse_log_det=lambda y, a: _log_unit_derivative(y),
    ),
    "Logit": BijectorMaps(
        forward=lambda x, a: _logit(x),
        inverse=lambda y, a: apply("sigmoid", y),
        forward_log_det=lambda x, a: _log_unit_derivative(x),
        inverse_log_det=lambda y, a: _log_logistic(y),
    ),
    "Softplus": BijectorMaps(
        forward=lambda x, a: apply("softplus", x),
        inverse=lambda y, a: apply(
            "add_real",
            y,
            apply("log", apply("neg_real", apply("expm1", apply("neg_real", y)))),
        ),
        forward_log_det=lambda x, a: apply(
            "neg_real", apply("softplus", apply("neg_real", x))
        ),
        inverse_log_det=lambda y, a: _softplus_inverse_log_det(y),
    ),
    "Affine": BijectorMaps(
        forward=lambda x, a: apply(
            "add_real", a["loc"], apply("mul_real", a["scale"], x)
        ),
        inverse=lambda y, a: apply(
            "div_real", apply("sub_real", y, a["loc"]), a["scale"]
        ),
        forward_log_det=lambda x, a: apply("log", a["scale"]),
        inverse_log_det=lambda y, a: apply("neg_real", apply("log", a["scale"])),
    ),
}
"""The maps of each registered bijector of scalars, by its registered name.

Every registered bijector of event rank zero has an entry; the transpile
tests check each map against the bijector's implementation."""


def pushforward_parts(
    distribution: DistributionValue,
    families: Mapping[str, DistributionFamily],
) -> tuple[DistributionValue, tuple[BijectorValue, ...]] | None:
    """The base law and bijection chain of a pushforward.

    A pushforward is a construction of a family whose parameters are one
    law and one bijection chain, in that order.

    Parameters
    ----------
    distribution : DistributionValue
        A construction.
    families : Mapping[str, DistributionFamily]
        The registered and declared families, by name.

    Returns
    -------
    tuple[DistributionValue, tuple[BijectorValue, ...]] | None
        The base law and the bijections in the order they apply; ``None``
        when the construction is not a pushforward.
    """
    family = families.get(distribution.name)
    if family is None or tuple(
        parameter.constraint for parameter in family.parameters
    ) != ("sampleable", "bijection"):
        return None
    arguments = dict(distribution.arguments)
    base = arguments[family.parameters[0].name]
    chain = arguments[family.parameters[1].name]
    links = chain.items if isinstance(chain, TupleValue) else (chain,)
    if not isinstance(base, DistributionValue) or not all(
        isinstance(link, BijectorValue) for link in links
    ):
        return None
    return base, tuple(link for link in links if isinstance(link, BijectorValue))


class LinkMaps(ValueModel):
    """One bijection of a chain, its arguments bound.

    Parameters
    ----------
    forward : Callable[[Value], Value]
        ``f(x)``.
    inverse : Callable[[Value], Value]
        ``f^{-1}(y)``.
    inverse_log_det : Callable[[Value], Value]
        ``log |(f^{-1})'(y)|``.
    """

    forward: Callable[[Value], Value] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    inverse: Callable[[Value], Value] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    inverse_log_det: Callable[[Value], Value] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )


def _declared_member(
    module: QiecModule, declared: DeclaredBijector, role: str
) -> NamedComputation:
    """The computation of one member of a declared bijector.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    declared : DeclaredBijector
        The declaration.
    role : str
        The member's role.

    Returns
    -------
    NamedComputation
        The member's computation.
    """
    identity = declared.member(role)
    return next(item for item in module.computations if item.id == identity)


def _inlined(
    member: NamedComputation,
    arguments: tuple[Value, ...],
    floater: _LetFloater,
    callees: Callees,
    target: str,
    bijector: str,
    role: str,
) -> Value:
    """A pure member's body at arguments, its bindings substituted in.

    Parameters
    ----------
    member : NamedComputation
        The member.
    arguments : tuple[Value, ...]
        Its arguments.
    floater : _LetFloater
        The plan's floater.
    callees : Callees
        The module's computations.
    target : str
        The target, for diagnostics.
    bijector : str
        The bijector whose member is being inlined.
    role : str
        The member's role in the bijector contract.

    Returns
    -------
    Value
        The body's result.

    Raises
    ------
    UnsupportedConstruct
        If the body is not a chain of pure bindings.
    """
    found = pure_call_bindings(member, arguments, REAL, floater, callees)
    if found is None:
        raise UnsupportedConstruct(
            f"qvr-{target}", [f"pushforward:bijector-member:{bijector}:{role}"]
        )
    hoisted, result = found
    replacements: dict[Local, Value] = {}
    for binding in hoisted:
        replacements[binding.binder] = replace_locals(binding.value, replacements)
    return replace_locals(result, replacements)


def link_maps(
    module: QiecModule,
    link: BijectorValue,
    floater: _LetFloater,
    callees: Callees,
    target: str,
) -> LinkMaps:
    """The maps of one bijection of a chain.

    Parameters
    ----------
    module : QiecModule
        The checked module, whose declared bijectors shadow registered
        ones of the same name.
    link : BijectorValue
        The bijection.
    floater : _LetFloater
        The plan's floater.
    callees : Callees
        The module's computations.
    target : str
        The target, for diagnostics.

    Returns
    -------
    LinkMaps
        Its maps, inverted when the link is.

    Raises
    ------
    UnsupportedConstruct
        If the bijection moves whole vectors, binds static extents, or a
        declared member is not a chain of pure bindings.
    """
    arguments = dict(link.arguments)
    declared = next(
        (item for item in module.declared_bijectors if item.name == link.bijector),
        None,
    )
    if declared is not None:
        if declared.contract.event_rank or declared.telescope:
            raise UnsupportedConstruct(
                f"qvr-{target}", [f"pushforward:event-bijector:{link.bijector}"]
            )
        parameters = tuple(
            arguments[parameter.name] for parameter in declared.contract.parameters
        )

        def member(role: str) -> Callable[[Value], Value]:
            computation = _declared_member(module, declared, role)
            return lambda point: _inlined(
                computation,
                (*parameters, point),
                floater,
                callees,
                target,
                link.bijector,
                role,
            )

        forward, inverse = member("forward"), member("inverse")
        log_det = member("log_abs_det_jacobian")
        maps = LinkMaps(
            forward=forward,
            inverse=inverse,
            inverse_log_det=lambda y: apply("neg_real", log_det(inverse(y))),
        )
        inverted = LinkMaps(
            forward=inverse,
            inverse=forward,
            inverse_log_det=log_det,
        )
        return inverted if link.inverted else maps
    entry = registered_bijectors()[link.bijector]
    if entry.contract.event_rank:
        raise UnsupportedConstruct(
            f"qvr-{target}", [f"pushforward:event-bijector:{link.bijector}"]
        )
    forms = REGISTERED_BIJECTOR_MAPS[link.bijector]
    if link.inverted:
        return LinkMaps(
            forward=lambda x: forms.inverse(x, arguments),
            inverse=lambda y: forms.forward(y, arguments),
            inverse_log_det=lambda y: forms.forward_log_det(y, arguments),
        )
    return LinkMaps(
        forward=lambda x: forms.forward(x, arguments),
        inverse=lambda y: forms.inverse(y, arguments),
        inverse_log_det=lambda y: forms.inverse_log_det(y, arguments),
    )


def chain_forward(chain: tuple[LinkMaps, ...], point: Value) -> Value:
    """A chain applied to a point, its first link first.

    Parameters
    ----------
    chain : tuple[LinkMaps, ...]
        The links in the order they apply.
    point : Value
        The point.

    Returns
    -------
    Value
        The image.
    """
    for link in chain:
        point = link.forward(point)
    return point


def chain_inverse(chain: tuple[LinkMaps, ...], point: Value) -> tuple[Value, Value]:
    """A chain's inverse at a point, and its log absolute Jacobian determinant.

    Parameters
    ----------
    chain : tuple[LinkMaps, ...]
        The links in the order they apply.
    point : Value
        A point of the chain's image.

    Returns
    -------
    tuple[Value, Value]
        The preimage, and ``log |(f^{-1})'|`` at the point: the sum over
        the links, last first, of each inverse's log derivative at the
        point the links after it pull back.
    """
    total: Value | None = None
    for link in reversed(chain):
        term = link.inverse_log_det(point)
        total = term if total is None else apply("add_real", total, term)
        point = link.inverse(point)
    assert total is not None
    return point, total


def reads_axes(value: Value) -> bool:
    """Whether a value reads a variable with axes, so it carries them.

    A pointwise expression over a point with axes has the point's axes; one
    reading only scalars is the same at every position.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    bool
        Whether a variable it reads has a tensor type.
    """
    return any(
        isinstance(node, Var) and _rank(node.local.type) > 0 for node in nodes(value)
    )


def positions(type_: TypeExpr, cards: Mapping[str, int], target: str) -> int:
    """The number of positions of a value of a type.

    Parameters
    ----------
    type_ : TypeExpr
        The type.
    cards : Mapping[str, int]
        The extents of the program's named index variables.
    target : str
        The target, for diagnostics.

    Returns
    -------
    int
        The product of its extents; one for a scalar.

    Raises
    ------
    UnsupportedConstruct
        If an extent is not fixed by the program.
    """
    split = tensor_shape(type_)
    count = 1
    for size in split[1] if split is not None else ():
        count *= _extent(size, cards, target)
    return count


def _extent(size: IndexTerm, cards: Mapping[str, int], target: str) -> int:
    """One extent of a type.

    Parameters
    ----------
    size : IndexTerm
        The extent.
    cards : Mapping[str, int]
        The extents of the program's named index variables.
    target : str
        The target, for diagnostics.

    Returns
    -------
    int
        The extent.

    Raises
    ------
    UnsupportedConstruct
        If the extent is not fixed by the program.
    """
    if isinstance(size, IndexLiteral) and isinstance(size.value, int):
        return size.value
    if isinstance(size, IndexVariable) and size.name in cards:
        return cards[size.name]
    raise UnsupportedConstruct(f"qvr-{target}", [f"pushforward:extent:{size}"])


__all__ = [
    "REGISTERED_BIJECTOR_MAPS",
    "BijectorMaps",
    "LinkMaps",
    "apply",
    "chain_forward",
    "chain_inverse",
    "link_maps",
    "positions",
    "pushforward_parts",
    "reads_axes",
]
