"""Bijector contracts: what the checker and the machines know of a bijection.

A [pushforward](https://en.wikipedia.org/wiki/Pushforward_measure) of a
law along a bijection $f$ has the density

$$p_{f_*\\mu}(y) = p_\\mu\\bigl(f^{-1}(y)\\bigr)\\,
\\bigl|\\det J_{f^{-1}}(y)\\bigr|.$$

A program names a bijection by its contract: the parameters it takes, with
their constraints and ranks, the supports of its domain and codomain, and
the rank of the event it acts on jointly. The implementation is a class
whose four primitives (``forward``, ``inverse`` and the log absolute
Jacobian determinants of both) compute the map. A Python
[`Bijector`][quivers.continuous.bijectors.Bijector] subclass declares its
contract as a class attribute and is registered here when its class is
defined, so every bijector implementing the interface is admitted, with no
list to extend.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol, cast

import didactic.api as dx
from torch import Tensor

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.qiec._models import validate_shape
from quivers.qiec.canonical import BIJECTION_CONSTRUCTOR
from quivers.qiec.families import FamilyParameter, SupportKind
from quivers.qiec.types import (
    IndexTerm,
    ShapeIndex,
    TypeApplication,
    TypeExpr,
    product_type,
)


def bijection_type(
    element: TypeExpr,
    domain: tuple[IndexTerm, ...],
    codomain: tuple[IndexTerm, ...],
) -> TypeApplication:
    """The type of a bijection between two shapes of one element type.

    Parameters
    ----------
    element : TypeExpr
        The element type of the values mapped.
    domain : tuple[IndexTerm, ...]
        The shape of a value the bijection takes.
    codomain : tuple[IndexTerm, ...]
        The shape of a value it returns.

    Returns
    -------
    TypeApplication
        ``Bijection[element](domain, codomain)``.
    """
    return TypeApplication(
        constructor=BIJECTION_CONSTRUCTOR,
        arguments=(
            element,
            ShapeIndex(dimensions=domain),
            ShapeIndex(dimensions=codomain),
        ),
    )


def bijection_shapes(
    type_: TypeExpr,
) -> tuple[TypeExpr, tuple[IndexTerm, ...], tuple[IndexTerm, ...]] | None:
    """Split a bijection type into its element and its two shapes.

    Parameters
    ----------
    type_ : TypeExpr
        A type.

    Returns
    -------
    tuple[TypeExpr, tuple[IndexTerm, ...], tuple[IndexTerm, ...]] | None
        The element, domain shape, and codomain shape of a
        ``Bijection``; ``None`` for any other type.
    """
    if (
        not isinstance(type_, TypeApplication)
        or type_.constructor != BIJECTION_CONSTRUCTOR
        or len(type_.arguments) != 3
    ):
        return None
    element, domain, codomain = type_.arguments
    if not isinstance(domain, ShapeIndex) or not isinstance(codomain, ShapeIndex):
        return None
    return (
        cast(TypeExpr, element),
        tuple(domain.dimensions),
        tuple(codomain.dimensions),
    )


def bijection_chain(
    type_: TypeExpr,
) -> tuple[TypeExpr, tuple[IndexTerm, ...], tuple[IndexTerm, ...]] | None:
    """The element and end shapes of a bijection or of a chain of them.

    A chain is a tuple of bijections applied in order, each taking the
    shape the one before it returns.

    Parameters
    ----------
    type_ : TypeExpr
        A ``Bijection``, or a product of them.

    Returns
    -------
    tuple[TypeExpr, tuple[IndexTerm, ...], tuple[IndexTerm, ...]] | None
        The element, the first bijection's domain shape, and the last
        one's codomain shape; ``None`` when the type is neither, or a link
        of the chain takes another shape or element than the one before
        it returns.
    """
    single = bijection_shapes(type_)
    if single is not None:
        return single
    if (
        not isinstance(type_, TypeApplication)
        or not type_.arguments
        or type_ != product_type(*cast(tuple[TypeExpr, ...], type_.arguments))
    ):
        return None
    links = [bijection_shapes(cast(TypeExpr, item)) for item in type_.arguments]
    if any(link is None for link in links):
        return None
    chain = cast(
        list[tuple[TypeExpr, tuple[IndexTerm, ...], tuple[IndexTerm, ...]]], links
    )
    for before, after in zip(chain, chain[1:], strict=False):
        if before[0] != after[0] or before[2] != after[1]:
            return None
    return chain[0][0], chain[0][1], chain[-1][2]


class BijectorContract(ValueModel):
    """What a program knows of a bijector it names.

    Parameters
    ----------
    name
        The name a program spells the bijector with, such as ``"Affine"``.
    parameters
        The parameters, in the order a positional application supplies
        them, with their constraints and ranks. A parameter of rank zero
        whose constraint holds entrywise may carry leading axes, which
        broadcast against the values mapped.
    domain
        The support of the values the bijection takes, in the vocabulary
        of family supports (``"real"``, ``"positive"``, ...).
    codomain
        The support of the values it returns.
    event_rank
        How many trailing axes of a value the bijection maps jointly: 0
        for a bijection acting entrywise, 1 for one acting on vectors, 2
        for one acting on matrices. Its Jacobian determinant is over
        those axes.
    """

    name: str
    parameters: tuple[FamilyParameter, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    domain: SupportKind = "real"
    codomain: SupportKind = "real"
    event_rank: int = 0

    @dx.model_validator()
    def _validate_contract(self) -> None:
        """Check parameter names and the event rank.

        Raises
        ------
        ValueError
            If two parameters share a name or the event rank is negative.
        """
        validate_shape(self.parameters, tuple[FamilyParameter, ...], path="parameters")
        names = [parameter.name for parameter in self.parameters]
        if len(names) != len(set(names)):
            raise ValueError(f"bijector {self.name!r} repeats a parameter name")
        if type(self.event_rank) is not int or self.event_rank < 0:
            raise ValueError("a bijector's event rank is a nonnegative integer")

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """The parameters' names, in positional order.

        Returns
        -------
        tuple[str, ...]
            The names.
        """
        return tuple(parameter.name for parameter in self.parameters)

    def parameter(self, name: str) -> FamilyParameter:
        """One parameter by name.

        Parameters
        ----------
        name : str
            The parameter's name.

        Returns
        -------
        FamilyParameter
            The parameter.

        Raises
        ------
        KeyError
            If the bijector has no such parameter.
        """
        for parameter in self.parameters:
            if parameter.name == name:
                return parameter
        raise KeyError(name)


class BijectorImplementation(Protocol):
    """The four primitives and the shape rule a bijector computes with."""

    def forward(self, x: Tensor) -> Tensor:
        """The map at a point of the domain.

        Parameters
        ----------
        x : Tensor
            A point in the domain.
        """
        ...

    def inverse(self, y: Tensor) -> Tensor:
        """The inverse map at a point of the codomain.

        Parameters
        ----------
        y : Tensor
            A point in the codomain.
        """
        ...

    def forward_log_det_jacobian(self, x: Tensor) -> Tensor:
        """The log absolute Jacobian determinant of the map at ``x``.

        Parameters
        ----------
        x : Tensor
            A point in the domain.
        """
        ...

    def inverse_log_det_jacobian(self, y: Tensor) -> Tensor:
        """The log absolute Jacobian determinant of the inverse at ``y``.

        Parameters
        ----------
        y : Tensor
            A point in the codomain.
        """
        ...

    def interval_image(self, low: Tensor, high: Tensor) -> tuple[Tensor, Tensor]:
        """The interval an increasing scalar map sends ``[low, high]`` onto;
        raises ``NotImplementedError`` for a map that is not one.

        Parameters
        ----------
        low : Tensor
            The lower interval endpoint.
        high : Tensor
            The upper interval endpoint.
        """
        ...

    def interval_preimage(self, low: Tensor, high: Tensor) -> tuple[Tensor, Tensor]:
        """The interval of the domain an increasing scalar map sends onto
        ``[low, high]``; raises ``NotImplementedError`` for a map that is
        not one.

        Parameters
        ----------
        low : Tensor
            The lower interval endpoint.
        high : Tensor
            The upper interval endpoint.
        """
        ...


type ShapeRule = Callable[
    [tuple[IndexTerm, ...], Mapping[str, tuple[IndexTerm, ...]], Mapping[str, int]],
    tuple[IndexTerm, ...],
]
"""The codomain shape a bijector gives a domain shape: from the domain
shape, the intrinsic shapes of the tensor parameters, and the values of
the integer parameters fixed at construction. Raises ``ValueError`` for a
domain shape the bijector does not take."""

type BijectorFactory = Callable[..., BijectorImplementation]
"""Builds a bijector from its parameters, as tensors or integers, by name."""


class BijectorEntry(ValueModel):
    """A registered bijector: its contract, its constructor, its shape rule.

    Parameters
    ----------
    contract
        The contract.
    factory
        Builds the bijector from its parameters by name.
    shape
        The rule giving the codomain shape of a domain shape.
    """

    contract: BijectorContract = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    factory: BijectorFactory = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    shape: ShapeRule = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


_REGISTRY: dict[str, BijectorEntry] = {}


def register_bijector(
    contract: BijectorContract, factory: BijectorFactory, shape: ShapeRule
) -> None:
    """Admit a bijector under its contract's name.

    Parameters
    ----------
    contract : BijectorContract
        The contract.
    factory : BijectorFactory
        Builds the bijector from its parameters by name.
    shape : ShapeRule
        The rule giving the codomain shape of a domain shape.

    Raises
    ------
    ValueError
        If another bijector is registered under the same name.
    """
    existing = _REGISTRY.get(contract.name)
    if existing is not None and existing.factory is not factory:
        raise ValueError(
            f"two bijectors claim the name {contract.name!r}; a bijector's "
            "contract names it uniquely"
        )
    _REGISTRY[contract.name] = BijectorEntry(
        contract=contract, factory=factory, shape=shape
    )


def bijector_entry(name: str) -> BijectorEntry:
    """The registered bijector of a name.

    Parameters
    ----------
    name : str
        The name.

    Returns
    -------
    BijectorEntry
        The bijector.

    Raises
    ------
    KeyError
        If no bijector of that name is registered; the message lists the
        registered names.
    """
    entry = _REGISTRY.get(name)
    if entry is None:
        known = ", ".join(sorted(_REGISTRY))
        raise KeyError(
            f"{name!r} is not a registered bijector; the bijectors are {known}"
        )
    return entry


def find_bijector(name: str) -> BijectorEntry | None:
    """The registered bijector of a name, if there is one.

    Parameters
    ----------
    name : str
        The name.

    Returns
    -------
    BijectorEntry | None
        The bijector, or ``None`` when no bijector has the name.
    """
    return _REGISTRY.get(name)


def registered_bijectors() -> Mapping[str, BijectorEntry]:
    """Every registered bijector by name.

    Returns
    -------
    Mapping[str, BijectorEntry]
        A snapshot of the registry.
    """
    return dict(_REGISTRY)


__all__ = [
    "BIJECTION_CONSTRUCTOR",
    "BijectorContract",
    "BijectorEntry",
    "BijectorFactory",
    "BijectorImplementation",
    "ShapeRule",
    "bijection_chain",
    "bijection_shapes",
    "bijection_type",
    "bijector_entry",
    "find_bijector",
    "register_bijector",
    "registered_bijectors",
]
