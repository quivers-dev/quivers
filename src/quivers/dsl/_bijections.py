"""Lower the bijections a pushforward applies, from either source surface.

A pushforward ``Transformed(base=L, transforms=B)`` names one bijection
or a list of them applied in order. Each is a registered bijector, by its
contract's name, applied to its parameters (``Affine(loc=m, scale=s)``)
or named alone when it takes none (``Exp``). Program steps and pure
definitions spell the arguments in different surface nodes; both reduce
them to [`BijectorLink`][quivers.dsl._bijections.BijectorLink]s and lower
the chain here, so the two agree on what a chain means: each link takes
the shape the one before it returns, starting from the shape the base
law samples.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.dsl.ast_nodes import DrawArg, LetExprNode
from quivers.qiec.bijectors import BijectorEntry, bijection_type, bijector_entry
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.families import FamilyParameter
from quivers.qiec.terms import BijectorValue, LiteralValue, TupleValue, Value
from quivers.qiec.types import INT, REAL, IndexTerm, TypeExpr, product_type

type RawArgument = DrawArg | LetExprNode | str | float
"""An argument as one source surface writes it: a program step's draw
argument or a pure definition's expression. Only its lowering reads it."""


class BijectorLink(ValueModel):
    """One bijector applied in a chain, as the source writes it.

    Parameters
    ----------
    name
        The bijector's registered name.
    arguments
        Each argument with its keyword, or ``None`` when given by
        position, in source order.
    """

    name: str
    arguments: tuple[tuple[str | None, RawArgument], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_IDENTITY
    )


class BijectionError(ValueError):
    """A chain names an unknown bijector, misapplies one, or breaks a shape."""


class ChainLowering(ValueModel):
    """How one surface lowers and types the arguments of a chain.

    Parameters
    ----------
    lower
        Lowers one argument against the parameter it fills.
    value_type
        The type of a lowered value.
    bijectors
        The bijectors the module declares, by name, which a link's name
        resolves to before the registered bijectors.
    """

    lower: Callable[[RawArgument, FamilyParameter], Value] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    value_type: Callable[[Value], TypeExpr] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    bijectors: Mapping[str, BijectorEntry] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )


def _bound(
    link: BijectorLink, parameters: tuple[FamilyParameter, ...]
) -> list[tuple[FamilyParameter, RawArgument]]:
    """Each parameter of a bijector with the argument the link gives it.

    Parameters
    ----------
    link : BijectorLink
        The link.
    parameters : tuple[FamilyParameter, ...]
        The bijector's parameters, in positional order.

    Returns
    -------
    list[tuple[FamilyParameter, RawArgument]]
        The parameters in the contract's order with their arguments.

    Raises
    ------
    BijectionError
        If a keyword names no parameter, a parameter is given twice or
        not at all, or more positional arguments are given than the
        bijector takes.
    """
    by_name = {parameter.name: parameter for parameter in parameters}
    given: dict[str, RawArgument] = {}
    position = 0
    for keyword, argument in link.arguments:
        if keyword is None:
            if position >= len(parameters):
                raise BijectionError(
                    f"bijector {link.name!r} takes {len(parameters)} argument(s)"
                )
            keyword = parameters[position].name
            position += 1
        if keyword not in by_name:
            raise BijectionError(
                f"bijector {link.name!r} has no parameter {keyword!r}; it takes "
                f"({', '.join(by_name)})"
            )
        if keyword in given:
            raise BijectionError(f"bijector {link.name!r} is given {keyword!r} twice")
        given[keyword] = argument
    missing = [name for name in by_name if name not in given]
    if missing:
        raise BijectionError(
            f"bijector {link.name!r} is not given {', '.join(map(repr, missing))}"
        )
    return [(parameter, given[parameter.name]) for parameter in parameters]


def lower_bijection_chain(
    links: Sequence[BijectorLink],
    element: TypeExpr,
    domain: tuple[IndexTerm, ...],
    lowering: ChainLowering,
) -> Value:
    """Lower a chain of bijections starting from the values a law samples.

    Parameters
    ----------
    links : Sequence[BijectorLink]
        The bijectors in the order they apply; at least one.
    element : TypeExpr
        The element type of the values pushed; ``Real``.
    domain : tuple[IndexTerm, ...]
        The shape of one value the law samples.
    lowering : ChainLowering
        How the surface lowers and types each argument.

    Returns
    -------
    Value
        A [`BijectorValue`][quivers.qiec.terms.BijectorValue] for one
        link, else a tuple of them.

    Raises
    ------
    BijectionError
        If the chain is empty, the values are not reals, a link names no
        registered bijector or misapplies one, an argument does not fit
        its parameter, or a link does not take the shape the one before
        it returns.
    """
    if not links:
        raise BijectionError("a pushforward applies at least one bijection")
    if element != REAL:
        raise BijectionError("a bijection pushes a law over the reals")
    items: list[BijectorValue] = []
    current = domain
    for link in links:
        entry = lowering.bijectors.get(link.name)
        if entry is None:
            try:
                entry = bijector_entry(link.name)
            except KeyError as error:
                raise BijectionError(str(error.args[0])) from error
        arguments: list[tuple[str, Value]] = []
        shapes: dict[str, tuple[IndexTerm, ...]] = {}
        static: dict[str, int] = {}
        for parameter, raw in _bound(link, entry.contract.parameters):
            value = lowering.lower(raw, parameter)
            split = tensor_shape(lowering.value_type(value))
            dimensions = tuple(split[1]) if split is not None else ()
            if len(dimensions) < parameter.rank:
                raise BijectionError(
                    f"parameter {parameter.name!r} of bijector {link.name!r} "
                    f"takes a tensor of rank {parameter.rank}"
                )
            shapes[parameter.name] = dimensions[len(dimensions) - parameter.rank :]
            if (
                "integer" in parameter.constraint
                and isinstance(value, LiteralValue)
                and isinstance(value.value, int)
                and value.type == INT
            ):
                static[parameter.name] = value.value
            arguments.append((parameter.name, value))
        try:
            image = tuple(entry.shape(current, shapes, static))
        except (ValueError, KeyError) as error:
            raise BijectionError(
                f"bijector {link.name!r} does not map these values: {error}"
            ) from error
        items.append(
            BijectorValue(
                bijector=link.name,
                arguments=tuple(arguments),
                result_type=bijection_type(element, current, image),
            )
        )
        current = image
    if len(items) == 1:
        return items[0]
    return TupleValue(
        items=tuple(items),
        result_type=product_type(*(item.result_type for item in items)),
    )


__all__ = [
    "BijectionError",
    "BijectorLink",
    "ChainLowering",
    "lower_bijection_chain",
]
