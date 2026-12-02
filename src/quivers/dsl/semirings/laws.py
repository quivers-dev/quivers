"""Checking a semiring instance against the laws of its theory.

An instance ``semiring I : T = algebra A on C`` owes every law of ``T``.
Each law is evaluated on the algebra at every assignment of a finite set
of elements of the carrier: all of them when the carrier is finite, which
decides the law, and otherwise the algebra's units together with a fixed
spread of elements. A law that fails at an assignment is refuted, and the
instance is refused with the assignment and the values of both sides,
whatever else is declared. A law that holds at every sample is
*established* when the carrier is finite, or when it is a law of
``std.semiring`` whose counterpart in the law catalogue of
`quivers.core.laws` the algebra claims with a proof; otherwise it is
*assumed* when the declaration says ``assume`` and refused when it does
not. Laws are never recorded as established on samples alone.

A theory may only include ``std.semiring``'s ``Semiring`` and add laws
over its operations and ``star``: an algebra interprets ``zero``, ``one``,
``plus``, ``times``, and, when it has a closure, ``star``.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Callable, Mapping

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_VALUE, ValueModel

from quivers.core.algebras import (
    DivergentClosureError,
    Semiring,
    Star,
    UndecidedClosureError,
)
from quivers.core.laws import (
    DISTRIBUTIVE,
    PLUS_ASSOCIATIVE,
    PLUS_COMMUTATIVE,
    PLUS_UNIT,
    STAR_LEAST_SOLUTION,
    TIMES_ASSOCIATIVE,
    TIMES_COMMUTATIVE,
    TIMES_UNIT,
    ZERO_ANNIHILATES,
    Law,
)
from quivers.dsl.ast_nodes import SemiringDecl
from quivers.dsl.modules.identity import SourceModule, flat_name
from quivers.dsl.semirings.instances import SemiringError, kernel_of
from quivers.dsl.theories import TheoryValue, law_terms
from quivers.qiec.foreign import KernelSemiring
from quivers.qiec.types import BOOL, INT

type Json = str | int | float | bool | None | list["Json"] | dict[str, "Json"]
"""A term in panproto's serialized shape."""

STANDARD_MODULE = SourceModule(path=("std", "semiring"))
"""The module that declares the semiring theories."""

SEMIRING_THEORY = flat_name(STANDARD_MODULE, "Semiring")
"""The theory every semiring instance's theory includes."""

CLOSED_THEORY = flat_name(STANDARD_MODULE, "ClosedSemiring")
"""The theory whose instances have a closure."""

OMEGA_CONTINUOUS_THEORY = flat_name(STANDARD_MODULE, "OmegaContinuousSemiring")
"""The theory whose instances are ω-continuous."""

CONVERGENT_THEORIES: frozenset[str] = frozenset(
    {CLOSED_THEORY, OMEGA_CONTINUOUS_THEORY}
)
"""The theories whose instances guarantee the fixpoint of a cyclic deduction."""

CATALOGUE: Mapping[tuple[str, str], Law] = {
    (SEMIRING_THEORY, "plus_assoc"): PLUS_ASSOCIATIVE,
    (SEMIRING_THEORY, "plus_comm"): PLUS_COMMUTATIVE,
    (SEMIRING_THEORY, "plus_unit"): PLUS_UNIT,
    (SEMIRING_THEORY, "times_assoc"): TIMES_ASSOCIATIVE,
    (SEMIRING_THEORY, "times_comm"): TIMES_COMMUTATIVE,
    (SEMIRING_THEORY, "times_unit"): TIMES_UNIT,
    (SEMIRING_THEORY, "distrib"): DISTRIBUTIVE,
    (SEMIRING_THEORY, "annihilate"): ZERO_ANNIHILATES,
    (CLOSED_THEORY, "star_unfold"): STAR_LEAST_SOLUTION,
}
"""Each law of ``std.semiring`` by its origin and name, and its counterpart
in the law catalogue whose claim by an algebra establishes it."""

SPREAD: tuple[float, ...] = (
    -math.inf,
    -2.0,
    -0.5,
    0.0,
    0.25,
    0.5,
    1.0,
    2.0,
    3.0,
    math.inf,
)
"""The elements, besides the units, a law is evaluated at on an infinite
carrier, each kept only when the algebra and the carrier hold it."""

MAX_ASSIGNMENTS = 4096
"""The most assignments a law is evaluated at."""

RELATIVE = 1e-9
"""The relative tolerance two sides of a law agree within in rounded
arithmetic."""


class LawRecord(dx.Model):
    """What is known of one law of an instance's theory.

    Parameters
    ----------
    law : str
        The law's flat name, ``Origin.name``.
    status : str
        ``"established"`` or ``"assumed"``.
    evidence : str
        Why: decided on the finite carrier, proved by the algebra's
        claim, or assumed by the declaration after the samples it held at.
    """

    law: str
    status: str
    evidence: str


class CheckedSemiring(ValueModel):
    """A semiring instance and what is known of its theory's laws.

    Parameters
    ----------
    name : str
        The instance's flat name.
    theory : str
        The flat name of its theory.
    closure : tuple of str
        Every theory its theory includes, and the theory itself.
    kernel : KernelSemiring
        Its algebra on its carrier.
    laws : tuple of LawRecord
        One record per law of the theory.
    """

    name: str
    theory: str
    closure: tuple[str, ...]
    kernel: KernelSemiring = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    laws: tuple[LawRecord, ...] = ()

    @property
    def convergent(self) -> bool:
        """Whether the theory guarantees the fixpoint of a cyclic deduction.

        Returns
        -------
        bool
            True when it includes ``ClosedSemiring`` or
            ``OmegaContinuousSemiring``.
        """
        return bool(CONVERGENT_THEORIES & set(self.closure))


def convergent(value: TheoryValue) -> bool:
    """Whether a theory guarantees the fixpoint of a cyclic deduction.

    Parameters
    ----------
    value : TheoryValue
        The theory.

    Returns
    -------
    bool
        True when it is or includes ``ClosedSemiring`` or
        ``OmegaContinuousSemiring``, by origin.
    """
    return bool(CONVERGENT_THEORIES & {value.name, *value.closure})


def _elements(kernel: KernelSemiring) -> tuple[torch.Tensor, ...]:
    """The elements a law is evaluated at.

    Parameters
    ----------
    kernel : KernelSemiring
        The algebra on its carrier.

    Returns
    -------
    tuple of torch.Tensor
        Every element of a finite carrier, or the units and the members of
        `SPREAD` the algebra and the carrier hold, without repetition.
    """
    member = kernel.member
    candidates = (member.zero, member.unit, *SPREAD)
    found: list[torch.Tensor] = []
    for candidate in candidates:
        if kernel.carrier == BOOL and candidate not in (0.0, 1.0):
            continue
        if kernel.carrier == INT and not (
            math.isfinite(candidate) and candidate >= 0 and candidate.is_integer()
        ):
            continue
        value = torch.tensor(candidate, dtype=torch.float64)
        if not bool(member.contains(value)):
            continue
        if any(bool(torch.equal(value, seen)) for seen in found):
            continue
        found.append(value)
    return tuple(found)


def _finite(kernel: KernelSemiring) -> bool:
    """Whether the samples are the whole carrier.

    Parameters
    ----------
    kernel : KernelSemiring
        The algebra on its carrier.

    Returns
    -------
    bool
        True for truth values.
    """
    return kernel.carrier == BOOL


class _Divergent(Exception):
    """The closure has no value at one entry of a vectorized evaluation.

    Parameters
    ----------
    position : int
        The entry.
    reason : str
        Why.
    """

    def __init__(self, position: int, reason: str) -> None:
        super().__init__(reason)
        self.position = position
        self.reason = reason


def _operations(member: Semiring) -> dict[str, Callable[..., torch.Tensor]]:
    """The algebra's interpretation of each operation a semiring theory has.

    Parameters
    ----------
    member : Semiring
        The algebra.

    Returns
    -------
    dict of str to callable
        ``zero``, ``one``, ``plus``, ``times``, and, for an algebra with a
        closure, ``star``.
    """

    def zero() -> torch.Tensor:
        return torch.tensor(member.zero, dtype=torch.float64)

    def one() -> torch.Tensor:
        return torch.tensor(member.unit, dtype=torch.float64)

    def plus(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return member.join(torch.stack(torch.broadcast_tensors(left, right)), 0)

    def times(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return member.tensor_op(*torch.broadcast_tensors(left, right))

    found: dict[str, Callable[..., torch.Tensor]] = {
        "zero": zero,
        "one": one,
        "plus": plus,
        "times": times,
    }
    if isinstance(member, Star):
        closure = member

        def star(value: torch.Tensor) -> torch.Tensor:
            flat = value.reshape(-1)
            entries: list[torch.Tensor] = []
            for position, entry in enumerate(flat):
                try:
                    entries.append(closure.star(entry.reshape(1, 1))[0, 0])
                except (DivergentClosureError, UndecidedClosureError) as error:
                    raise _Divergent(position, str(error)) from error
            return torch.stack(entries).reshape(value.shape)

        found["star"] = star
    return found


def _evaluate(
    term: Json,
    operations: Mapping[str, Callable[..., torch.Tensor]],
    assignment: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """The value of a serialized term at an assignment.

    Parameters
    ----------
    term : Json
        The term.
    operations : Mapping of str to callable
        The interpretation of each operation.
    assignment : Mapping of str to torch.Tensor
        The value of each variable.

    Returns
    -------
    torch.Tensor
        Its value.
    """
    assert isinstance(term, dict)
    variable = term.get("Var")
    if isinstance(variable, str):
        return assignment[variable]
    application = term["App"]
    assert isinstance(application, dict)
    op = application["op"]
    arguments = application.get("args") or []
    assert isinstance(op, str) and isinstance(arguments, list)
    return operations[op](
        *(_evaluate(argument, operations, assignment) for argument in arguments)
    )


def _variables(term: Json, found: list[str]) -> list[str]:
    """The variables of a serialized term, in order of first occurrence.

    Parameters
    ----------
    term : Json
        The term.
    found : list of str
        The variables found so far, extended in place.

    Returns
    -------
    list of str
        ``found``.
    """
    if isinstance(term, dict):
        variable = term.get("Var")
        if isinstance(variable, str):
            if variable not in found:
                found.append(variable)
            return found
        for value in term.values():
            _variables(value, found)
    elif isinstance(term, list):
        for value in term:
            _variables(value, found)
    return found


def _agree(left: torch.Tensor, right: torch.Tensor, exact: bool) -> bool:
    """Whether two values of a law's sides agree.

    Parameters
    ----------
    left, right : torch.Tensor
        The values.
    exact : bool
        Whether the carrier's arithmetic is exact.

    Returns
    -------
    bool
        Equality, up to `RELATIVE` in rounded arithmetic.
    """
    if exact:
        return bool(torch.equal(left, right))
    return bool(torch.isclose(left, right, rtol=RELATIVE, atol=0.0, equal_nan=False))


def _render(value: torch.Tensor) -> str:
    """An element as a diagnostic shows it.

    Parameters
    ----------
    value : torch.Tensor
        The element.

    Returns
    -------
    str
        Its number.
    """
    number = float(value)
    return repr(int(number)) if number.is_integer() else repr(number)


def check_instance(decl: SemiringDecl, theory: TheoryValue) -> CheckedSemiring:
    """Check a semiring instance against every law of its theory.

    Parameters
    ----------
    decl : SemiringDecl
        The instance, from the flat program.
    theory : TheoryValue
        Its theory, from the theory layer.

    Returns
    -------
    CheckedSemiring
        The instance with a record per law.

    Raises
    ------
    SemiringError
        If the theory does not include ``std.semiring``'s ``Semiring``, has
        an operation the algebra does not interpret, or a law is refuted at
        a sample, neither established nor assumed, or assumed although
        established; or the closure has no value at a sample.
    """
    key = (
        decl.model_dump_json(),
        theory.name,
        tuple(theory.closure),
        tuple(
            (member.kind, member.name, json.dumps(law_terms(theory, member.name)))
            if member.kind in ("eq", "rule")
            else (member.kind, member.name, "")
            for member in theory.members
        ),
    )
    found = _CHECKED.get(key)
    if found is None:
        found = _check_instance(decl, theory)
        _CHECKED[key] = found
    return found


_CHECKED: dict[
    tuple[str, str, tuple[str, ...], tuple[tuple[str, str, str], ...]], CheckedSemiring
] = {}
"""Instances already checked, by the declaration and its theory's content.
An instance's laws depend on nothing else, so the shipped instances are
checked once per process."""


def _check_instance(decl: SemiringDecl, theory: TheoryValue) -> CheckedSemiring:
    """Check an instance against its theory, without the cache.

    Parameters
    ----------
    decl : SemiringDecl
        The instance.
    theory : TheoryValue
        Its theory.

    Returns
    -------
    CheckedSemiring
        The instance with a record per law.

    Raises
    ------
    SemiringError
        As `check_instance` raises.
    """
    kernel = kernel_of(decl)
    closure = (*theory.closure, theory.name)
    if SEMIRING_THEORY not in closure:
        raise SemiringError(
            f"semiring {decl.name!r} instantiates {theory.name!r}, which does not "
            f"include {SEMIRING_THEORY}",
            decl.line,
            decl.col,
        )
    operations = _operations(kernel.member)
    for member in theory.members:
        if member.kind == "op" and member.name not in operations:
            raise SemiringError(
                f"semiring {decl.name!r}: the algebra {decl.algebra} interprets "
                f"{', '.join(operations)}, and {theory.name!r} has the operation "
                f"{member.name!r}",
                decl.line,
                decl.col,
            )
    assumed = {item.equation: item for item in decl.assumptions}
    laws = [member for member in theory.members if member.kind in ("eq", "rule")]
    known = {member.local for member in laws}
    for name, item in assumed.items():
        if name not in known:
            raise SemiringError(
                f"semiring {decl.name!r} assumes {name!r}, which is not a law of "
                f"{theory.name!r}",
                item.line,
                item.col,
            )
    elements = _elements(kernel)
    finite = _finite(kernel)
    records: list[LawRecord] = []
    for member in laws:
        lhs, rhs = law_terms(theory, member.name)
        variables = _variables(rhs, _variables(lhs, []))
        assignments = list(
            itertools.islice(
                itertools.product(elements, repeat=len(variables)), MAX_ASSIGNMENTS
            )
        )
        columns = [
            torch.stack([values[index] for values in assignments])
            for index in range(len(variables))
        ]
        assignment = dict(zip(variables, columns, strict=True))

        def shown(position: int) -> str:
            return ", ".join(
                f"{variable} = {_render(assignments[position][index])}"
                for index, variable in enumerate(variables)
            )

        try:
            left = _evaluate(lhs, operations, assignment)
            right = _evaluate(rhs, operations, assignment)
        except _Divergent as divergent:
            raise SemiringError(
                f"semiring {decl.name!r} violates the law {member.name!r} of "
                f"{theory.name!r} at {shown(divergent.position)}: the closure of "
                f"{decl.algebra} has no value there ({divergent.reason})",
                decl.line,
                decl.col,
            ) from divergent
        left, right = torch.broadcast_tensors(
            left.expand(len(assignments)) if left.dim() == 0 else left,
            right.expand(len(assignments)) if right.dim() == 0 else right,
        )
        for position in range(len(assignments)):
            if not _agree(left[position], right[position], kernel.exact):
                raise SemiringError(
                    f"semiring {decl.name!r} violates the law {member.name!r} of "
                    f"{theory.name!r} at {shown(position)}: the left side is "
                    f"{_render(left[position])} and the right side is "
                    f"{_render(right[position])}",
                    decl.line,
                    decl.col,
                )
        counterpart = CATALOGUE.get((member.origin, member.local))
        proved = counterpart is not None and kernel.member.establishes(counterpart)
        if finite or proved:
            if member.local in assumed:
                item = assumed[member.local]
                raise SemiringError(
                    f"semiring {decl.name!r} assumes {member.local!r}, which the "
                    "checker establishes",
                    item.line,
                    item.col,
                )
            evidence = (
                f"decided at all {len(assignments)} assignments of the finite carrier"
                if finite
                else f"proved by the claim of {kernel.member.name} "
                f"({counterpart.name if counterpart is not None else ''})"
            )
            records.append(
                LawRecord(law=member.name, status="established", evidence=evidence)
            )
        elif member.local in assumed:
            records.append(
                LawRecord(
                    law=member.name,
                    status="assumed",
                    evidence=f"assumed; it holds at {len(assignments)} sampled "
                    "assignments",
                )
            )
        else:
            status = (
                kernel.member.claim(counterpart).status.value
                if counterpart is not None and counterpart in kernel.member.laws()
                else "not claimed"
            )
            raise SemiringError(
                f"semiring {decl.name!r}: the law {member.name!r} of {theory.name!r} "
                f"holds at {len(assignments)} sampled assignments but is not "
                f"established for {decl.algebra} ({status}); declare "
                f"`assume {member.local}`",
                decl.line,
                decl.col,
            )
    return CheckedSemiring(
        name=decl.name,
        theory=theory.name,
        closure=closure,
        kernel=kernel,
        laws=tuple(records),
    )


__all__ = [
    "CATALOGUE",
    "CLOSED_THEORY",
    "CONVERGENT_THEORIES",
    "CheckedSemiring",
    "LawRecord",
    "MAX_ASSIGNMENTS",
    "OMEGA_CONTINUOUS_THEORY",
    "SEMIRING_THEORY",
    "SPREAD",
    "STANDARD_MODULE",
    "check_instance",
    "convergent",
]
