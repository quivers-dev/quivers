"""What every deduction provides to the programs that query it.

A deduction generates, besides its item family and constructors, a fixed
surface of members typed over two things that vary from deduction to
deduction: its item family and the semiring its weights live in. This
module states that surface once, as `DEDUCTION_INTERFACE`, and three
readers share it:

* the bound ``Deduction extends S`` (and ``Deduction[W = I] extends S``)
  of `quivers.dsl.modules.elaborate`, whose items, and the abstract
  declarations generic code is checked against, are these members over an
  abstract item family, an abstract or fixed weight sort ``W``, and an
  abstract certificate family;
* the deduction elaborator, whose generated members carry the names
  stated here (`WEIGHTED_ITEMS`, `FACT_QUERIES`, the weight operations
  `WEIGHT_OPERATIONS`, and the witness families and queries of
  `quivers.qiec._deduction_witness`);
* the tests, which check each generated member's signature against its
  statement here.

The weights of a deduction form a model of `std.semiring`'s theory
``Semiring``: the bound names their carrier by that theory's sort, ``W``,
and their operations by its operations, ``W.zero``, ``W.one``,
``W.plus`` and ``W.times``. The members come in three parts: the weight
sort and its operations, which every deduction that runs in a semiring
instance has; the weighted fact list and the queries over it; and the
finite witnesses, which only a deduction whose algebra is Boolean has
(`admits_witnesses`).
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal

import didactic.api as dx

from quivers.core.algebras import BOOLEAN
from quivers.qiec._deduction_witness import (
    CERTIFICATE,
    CERTIFICATE_PATH,
    CHILD,
    INCOMPLETE,
    INVALID_CERTIFICATE,
    INVALID_QUERY,
    PROVED,
    QUERY_MEMBERS,
    REFUTED,
    ROOT,
    VALID,
    WITNESS_RESULT,
)
from quivers.qiec.foreign import KernelSemiring
from quivers.qiec.names import member_name

WEIGHT_SORT = "W"
"""The member naming a deduction's weights: the sort of `std.semiring`'s
theory ``Carrier``, which every semiring theory includes."""

type WeightMonoid = Literal["sum", "product"]
"""The monoid of a semiring an operation folds its operands in."""

WEIGHT_OPERATIONS: Mapping[str, tuple[WeightMonoid, int]] = MappingProxyType(
    {
        "zero": ("sum", 0),
        "one": ("product", 0),
        "plus": ("sum", 2),
        "times": ("product", 2),
    }
)
"""The operations of `std.semiring`'s ``Semiring`` on the weight sort, each
a member ``W.<operation>`` of a deduction: the sum or the product of its
operands, by its arity, so ``zero`` is the empty sum and ``one`` the empty
product."""

WEIGHTED_ITEMS = ("WeightedItems", "weighted_nil", "weighted_cons")
"""The members of a deduction's list of weighted facts: the family, its
empty list, and its cell."""

FACT_QUERIES: Mapping[str, str] = MappingProxyType(
    {"goals": "goals", "closure": "items"}
)
"""The public queries that settle a chart over weighted facts, each with the
listing of the settled chart it returns."""

INTERFACE_TYPES: frozenset[str] = frozenset(
    {
        "Item",
        WEIGHT_SORT,
        "Int",
        "String",
        WEIGHTED_ITEMS[0],
        CERTIFICATE,
        CERTIFICATE_PATH,
        WITNESS_RESULT,
    }
)
"""The types a member of the interface mentions: a family of the interface
(the item family, the weight sort, the fact list, the certificate, path
and verdict families) or a kernel type."""

type InterfacePart = Literal["weights", "facts", "witness"]
"""The part of the interface a member belongs to."""

type MemberKind = Literal["family", "constructor", "computation"]
"""What a member declares."""


class InterfaceMember(dx.Model):
    """One member every deduction of a part of the interface provides.

    Attributes
    ----------
    name : str
        Its path below the deduction (``W.plus``, ``Certificate.search``).
    kind : MemberKind
        A family, a constructor of one, or a pure computation.
    part : InterfacePart
        The part of the interface it belongs to.
    parameters : tuple[str, ...]
        The types (`INTERFACE_TYPES`) of a constructor's fields or a computation's parameters.
    result : str
        The family a constructor builds or a computation returns; a
        family's own name for a family.
    abstract : bool
        For a family, whether generic code holds its values abstractly:
        the weight sort, whose carrier each instance fixes, and the
        certificate family, whose constructors are each deduction's rules.
    """

    name: str
    kind: MemberKind
    part: InterfacePart
    parameters: tuple[str, ...] = ()
    result: str
    abstract: bool = False

    @property
    def queries_facts(self) -> bool:
        """Whether it is a query over a fact list.

        A deduction with a lexicon reads its facts with a sentence, so
        each such query of it takes the tokens first; the interface
        states the queries of a deduction that reads its facts alone.

        Returns
        -------
        bool
            Whether it is a computation taking a weighted fact list.
        """
        return self.kind == "computation" and WEIGHTED_ITEMS[0] in self.parameters


def _family(
    name: str, part: InterfacePart, *, abstract: bool = False
) -> InterfaceMember:
    """A family of the interface, named by its type."""
    return InterfaceMember(
        name=name, kind="family", part=part, result=name, abstract=abstract
    )


def _constructor(
    name: str,
    part: InterfacePart,
    result: str,
    *fields: str,
) -> InterfaceMember:
    """A constructor of a family of the interface."""
    return InterfaceMember(
        name=name, kind="constructor", part=part, parameters=fields, result=result
    )


def _computation(
    name: str,
    part: InterfacePart,
    result: str,
    *parameters: str,
) -> InterfaceMember:
    """A pure computation of the interface."""
    return InterfaceMember(
        name=name,
        kind="computation",
        part=part,
        parameters=parameters,
        result=result,
    )


_FACTS, _NIL, _CONS = WEIGHTED_ITEMS

DEDUCTION_INTERFACE: tuple[InterfaceMember, ...] = (
    _family(WEIGHT_SORT, "weights", abstract=True),
    *(
        _computation(
            member_name(WEIGHT_SORT, operation),
            "weights",
            WEIGHT_SORT,
            *(WEIGHT_SORT,) * arity,
        )
        for operation, (_, arity) in WEIGHT_OPERATIONS.items()
    ),
    _family(_FACTS, "facts"),
    _constructor(_NIL, "facts", "WeightedItems"),
    _constructor(_CONS, "facts", "WeightedItems", "Item", "W", "WeightedItems"),
    *(
        _computation(query, "facts", "WeightedItems", "WeightedItems")
        for query in FACT_QUERIES
    ),
    _family(CERTIFICATE, "witness", abstract=True),
    _family(CERTIFICATE_PATH, "witness"),
    _constructor(ROOT, "witness", "CertificatePath"),
    _constructor(CHILD, "witness", "CertificatePath", "Int", "CertificatePath"),
    _family(WITNESS_RESULT, "witness"),
    _constructor(PROVED, "witness", "WitnessResult", "Certificate"),
    _constructor(REFUTED, "witness", "WitnessResult"),
    _constructor(INCOMPLETE, "witness", "WitnessResult", "String"),
    _constructor(INVALID_QUERY, "witness", "WitnessResult", "String"),
    _constructor(VALID, "witness", "WitnessResult"),
    _constructor(
        INVALID_CERTIFICATE, "witness", "WitnessResult", "CertificatePath", "String"
    ),
    _computation(
        member_name(CERTIFICATE, QUERY_MEMBERS["witness"]),
        "witness",
        "WitnessResult",
        "WeightedItems",
        "Item",
        "Int",
        "Int",
    ),
    _computation(
        member_name(CERTIFICATE, QUERY_MEMBERS["check_certificate"]),
        "witness",
        "WitnessResult",
        "WeightedItems",
        "Item",
        "Certificate",
    ),
)
"""Every member a deduction queried over facts provides, in declaration
order: a family before its constructors, and every family before a member
that mentions it."""


def admits_witnesses(semiring: KernelSemiring) -> bool:
    """Whether a deduction in a semiring has the finite witness part.

    A finite certificate records, for each item, one derivation that
    supports it, which is the whole of its weight only when the weights
    are truth values combined by disjunction and conjunction: the Boolean
    algebra, on whatever carrier holds its two elements.

    Parameters
    ----------
    semiring : KernelSemiring
        The semiring the deduction runs in.

    Returns
    -------
    bool
        Whether its algebra is the Boolean semiring.
    """
    return semiring.algebra == BOOLEAN.subject


def interface_members(*, witnesses: bool) -> tuple[InterfaceMember, ...]:
    """The members a deduction provides.

    Parameters
    ----------
    witnesses : bool
        Whether the deduction admits finite witnesses (`admits_witnesses`).

    Returns
    -------
    tuple[InterfaceMember, ...]
        The weight and fact parts, and the witness part when it is
        admitted, in declaration order.
    """
    return tuple(
        member
        for member in DEDUCTION_INTERFACE
        if witnesses or member.part != "witness"
    )


__all__ = [
    "DEDUCTION_INTERFACE",
    "FACT_QUERIES",
    "INTERFACE_TYPES",
    "InterfaceMember",
    "InterfacePart",
    "MemberKind",
    "WEIGHTED_ITEMS",
    "WEIGHT_OPERATIONS",
    "WEIGHT_SORT",
    "WeightMonoid",
    "admits_witnesses",
    "interface_members",
]
