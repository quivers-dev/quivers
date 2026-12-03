"""Semiring instances and the semiring a deduction runs in.

A ``semiring I : T = algebra A on C`` declaration names an instance of
the semiring theory ``T``: the shipped algebra ``A`` of
`quivers.core.algebras` (named by its law claims, as `KERNEL_ALGEBRAS`
holds it) acting on the kernel carrier ``C``. Its kernel record is the
`KernelSemiring` every handler of a deduction's search, collection, and
settlement carries, so a deduction run in ``I`` computes in exactly that
algebra.

A deduction header's ``[S = I]`` names the instance it runs in; a header
without a parameter runs in the log semiring; ``[S : T]`` makes the
deduction generic over the instances of ``T``. This module reads both
from the flat program's statements and refuses an unknown name with the
names that are declared. Whether an instance satisfies its theory is
checked against the theory layer (`quivers.dsl.semirings.laws`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel

from quivers.core.algebras import LOG_PROB, Semiring
from quivers.dsl.ast_nodes import DeductionDecl, OptionEntry, OptionName, SemiringDecl
from quivers.qiec.canonical import LOG_WEIGHT
from quivers.qiec.foreign import KERNEL_ALGEBRAS, KERNEL_CARRIERS, KernelSemiring
from quivers.qiec.types import TypeExpr, render_static


class SemiringError(ValueError):
    """A semiring instance or parameter the checker refuses.

    Parameters
    ----------
    message : str
        What is wrong, naming the instance, theory, or law.
    line, col : int
        The source position of the offending declaration or parameter.
    """

    def __init__(self, message: str, line: int, col: int) -> None:
        super().__init__(message)
        self.message = message
        self.line = line
        self.col = col


ALGEBRAS: Mapping[str, Semiring] = MappingProxyType(
    {member.name: member for member in KERNEL_ALGEBRAS.values()}
)
"""The shipped algebras an instance may be realized by, by their names."""

CARRIERS: Mapping[str, TypeExpr] = MappingProxyType(
    {render_static(carrier): carrier for carrier in KERNEL_CARRIERS}
)
"""The kernel types an instance's elements may live in, by their names."""

LOG_SEMIRING = KernelSemiring.of(LOG_PROB, LOG_WEIGHT)
"""The semiring a deduction without a semiring parameter runs in."""

CUT_OPTION = "semiring"
"""The option key a deduction's semiring is no longer given by."""


def kernel_of(decl: SemiringDecl) -> KernelSemiring:
    """The kernel record of an instance's algebra on its carrier.

    Parameters
    ----------
    decl : SemiringDecl
        The instance.

    Returns
    -------
    KernelSemiring
        The record its deductions' handlers carry.

    Raises
    ------
    SemiringError
        If the algebra or the carrier is not a shipped one, or the
        algebra's zero and unit have no element of the carrier.
    """
    member = ALGEBRAS.get(decl.algebra)
    if member is None:
        raise SemiringError(
            f"semiring {decl.name!r} is realized by the algebra {decl.algebra!r}, "
            f"which is not a shipped semiring with a scalar carrier; the algebras "
            f"are {', '.join(sorted(ALGEBRAS))}",
            decl.line,
            decl.col,
        )
    carrier = CARRIERS.get(decl.carrier)
    if carrier is None:
        raise SemiringError(
            f"semiring {decl.name!r} holds its elements in {decl.carrier!r}, which "
            f"is not a kernel carrier; the carriers are {', '.join(CARRIERS)}",
            decl.line,
            decl.col,
        )
    try:
        return KernelSemiring.of(member, carrier)
    except (ValueError, dx.ValidationError) as error:
        raise SemiringError(
            f"semiring {decl.name!r}: {error}", decl.line, decl.col
        ) from error


def declared_instances(statements: Sequence[object]) -> dict[str, SemiringDecl]:
    """Every semiring instance a flat program declares, by its flat name.

    Parameters
    ----------
    statements : Sequence of object
        The program's statements.

    Returns
    -------
    dict of str to SemiringDecl
        The instances.
    """
    return {
        statement.name: statement
        for statement in statements
        if isinstance(statement, SemiringDecl)
    }


class DeductionSemiringChoice(ValueModel):
    """What a deduction's semiring parameter resolves to.

    Parameters
    ----------
    instance : str or None
        The flat name of the instance the deduction runs in, ``None`` for
        the log semiring of a header without a parameter or for a generic
        deduction.
    kernel : KernelSemiring or None
        The kernel record of that instance, or of the log semiring;
        ``None`` for a generic deduction.
    theory : str or None
        For a generic deduction, the flat name of the theory its
        instances range over.
    """

    instance: str | None = None
    kernel: KernelSemiring | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    theory: str | None = None

    @property
    def generic(self) -> bool:
        """Whether the deduction ranges over the instances of a theory.

        Returns
        -------
        bool
            True for ``[S : T]``.
        """
        return self.theory is not None


def refuse_option(decl: DeductionDecl) -> None:
    """Refuse the ``semiring`` option, which no longer chooses a semiring.

    Parameters
    ----------
    decl : DeductionDecl
        The deduction.

    Raises
    ------
    SemiringError
        If the option block holds a ``semiring`` entry; the message gives
        the header parameter to write instead.
    """
    entry: OptionEntry | None = next(
        (item for item in decl.options if item.key == CUT_OPTION), None
    )
    if entry is None:
        return
    value = entry.value.value if isinstance(entry.value, OptionName) else "X"
    raise SemiringError(
        f"deduction {decl.name!r}: a deduction's semiring is a header parameter, "
        f"not an option; write `deduction {decl.name}[S = std.semiring.{value}]` "
        "after `import std.semiring`",
        entry.line or decl.line,
        entry.col or decl.col,
    )


def deduction_semiring(
    decl: DeductionDecl, instances: Mapping[str, SemiringDecl]
) -> DeductionSemiringChoice:
    """Resolve a deduction's semiring parameter.

    Parameters
    ----------
    decl : DeductionDecl
        The deduction, from the flat program.
    instances : Mapping of str to SemiringDecl
        The flat program's instances, by flat name.

    Returns
    -------
    DeductionSemiringChoice
        The instance and its kernel record, the theory of a generic
        deduction, or the log semiring without a parameter.

    Raises
    ------
    SemiringError
        If the deduction still gives its semiring as an option, or its
        parameter names no declared instance; the message lists the
        instances in scope.
    """
    refuse_option(decl)
    parameter = decl.semiring
    if parameter is None:
        return DeductionSemiringChoice(kernel=LOG_SEMIRING)
    if parameter.theory is not None:
        return DeductionSemiringChoice(theory=parameter.theory)
    assert parameter.instance is not None
    found = instances.get(parameter.instance)
    if found is None:
        known = ", ".join(sorted(instances)) or "none (import std.semiring)"
        raise SemiringError(
            f"deduction {decl.name!r} runs in {parameter.instance!r}, which is not "
            f"a semiring instance in scope; the instances are {known}",
            parameter.line,
            parameter.col,
        )
    return DeductionSemiringChoice(instance=found.name, kernel=kernel_of(found))


__all__ = [
    "ALGEBRAS",
    "CARRIERS",
    "CUT_OPTION",
    "DeductionSemiringChoice",
    "LOG_SEMIRING",
    "SemiringError",
    "declared_instances",
    "deduction_semiring",
    "kernel_of",
    "refuse_option",
]
