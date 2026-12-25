"""Whether an extending sort keeps the equality of the sort it extends.

The embedding of an inherited sort ``F`` into a sort ``G`` that extends it
is injective on terms. It *reflects equality* when two terms of ``F`` whose
images are equal under the equations of the extension are already equal
under the inherited ones. An added equation may identify inherited terms on
purpose, so reflection is a property some extensions have and not a
requirement on all of them.

`reflects_equality` establishes the property under one of three sufficient
conditions, whose proofs are in ``docs/semantics/equations.md``:

- *headed*: every added equation has an added constructor at the head of
  both sides, and every extended sort that gains constructors has a closed
  term, so each added constructor can be read as one fixed term;
- *kept*: every added equation has an added constructor on both sides, and
  every inherited equation keeps its metavariables, so no step from an
  embedded term leaves the embedded terms;
- *rewritten*: every equation is a rule, every added rule has an added
  constructor on its left, and the rules terminate and are confluent.

An occurrence counts in these conditions only outside the arguments of a
metavariable, since a metavariable that ignores its argument drops it. The
checks err toward establishing nothing: a theory with type-directed laws
and a sort whose inhabitation is not evident get no claim.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import didactic.api as dx

from quivers.core.laws import Assumed, ClaimSubject, Law, LawClaim, Proved
from quivers.structural.patterns import (
    Metavariable,
    PatternApplication,
    PatternArgument,
)
from quivers.structural.rewriting import TERMINATION, Equation, TheoryReport
from quivers.structural.signature import Signature

REFLECTION = Law(
    name="embedding-reflects-equality",
    statement=(
        "two terms of an extended sort whose embeddings are equal by the "
        "extension's equations are equal by the inherited equations"
    ),
)
"""The law that an extension identifies no inherited terms."""

_ARGUMENT = "docs/semantics/equations.md#extensions"


class Reflection(dx.Model):
    """What `reflects_equality` found of an extension.

    Parameters
    ----------
    claim : LawClaim or None
        The claim, or ``None`` when no condition holds.
    obstacle : str
        Why no condition holds, empty with a claim.
    equation : str or None
        The first equation that stands in the way, when one does.
    """

    claim: LawClaim | None = None
    obstacle: str = ""
    equation: str | None = None


def _kept(pattern: PatternArgument) -> Iterator[PatternArgument]:
    """The nodes of a pattern that are part of each of its instances.

    Parameters
    ----------
    pattern : PatternArgument
        The pattern.

    Yields
    ------
    PatternArgument
        Every node outside the arguments of a metavariable.
    """
    stack: list[PatternArgument] = [pattern]
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, PatternApplication):
            stack.extend(reversed(node.args))


def _constructors(pattern: PatternArgument) -> set[str]:
    """The constructors each instance of a pattern has.

    Parameters
    ----------
    pattern : PatternArgument
        The pattern.

    Returns
    -------
    set of str
        Their names.
    """
    return {node.op for node in _kept(pattern) if isinstance(node, PatternApplication)}


def _metavariables(pattern: PatternArgument) -> set[str]:
    """The metavariables whose values each instance of a pattern has.

    Parameters
    ----------
    pattern : PatternArgument
        The pattern.

    Returns
    -------
    set of str
        Their names.
    """
    return {node.name for node in _kept(pattern) if isinstance(node, Metavariable)}


def added_constructors(signature: Signature) -> frozenset[str]:
    """The constructors an extension adds to those it inherits.

    Parameters
    ----------
    signature : Signature
        The extension.

    Returns
    -------
    frozenset of str
        The constructors into its own sorts that copy none.
    """
    inherited = {item.sort for item in signature.inherited}
    return frozenset(
        constructor.name
        for constructor in signature.constructors_t
        if constructor.codomain not in inherited and not constructor.copies
    )


def _inhabited(signature: Signature) -> frozenset[str]:
    """The object sorts shown to have a closed term.

    Parameters
    ----------
    signature : Signature
        The signature.

    Returns
    -------
    frozenset of str
        The sorts. A constant sort and an index sort count as having no
        value, so a sort whose every term needs one is left out.
    """
    found: set[str] = set()
    grown = True
    while grown:
        grown = False
        for constructor in signature.constructors_t:
            if constructor.codomain in found:
                continue
            if all(
                sort in found
                or any(bound.sort == sort for bound in constructor.bound_at(position))
                or (
                    signature.sorts[sort].kind == "data"
                    and signature.sorts[sort].constant is None
                )
                for position, sort in enumerate(constructor.domain)
            ):
                found.add(constructor.codomain)
                grown = True
    return frozenset(found)


def reflects_equality(
    signature: Signature,
    equations: Sequence[Equation],
    report: TheoryReport,
    *,
    typed: bool,
) -> Reflection:
    """Establish that an extension's embeddings reflect equality, if it can.

    Parameters
    ----------
    signature : Signature
        The extension's signature.
    equations : Sequence of Equation
        All its equations, the inherited ones and their images marked
        `Equation.inherited`.
    report : TheoryReport
        What the check of its rules established.
    typed : bool
        Whether some of its laws are type directed.

    Returns
    -------
    Reflection
        The claim with its evidence, or what stands in the way.
    """
    if typed:
        return Reflection(
            obstacle="some of its laws are type directed, and equality at a type is "
            "not compared with the inherited one"
        )
    added = added_constructors(signature)
    own = [equation for equation in equations if not equation.inherited]
    proved = Proved(argument=_ARGUMENT)

    def claim(evidence: Proved | Assumed) -> Reflection:
        """The claim of the extension with its evidence."""
        subject = ClaimSubject(kind="presentation", name=signature.name)
        return Reflection(
            claim=LawClaim(law=REFLECTION, subject=subject, evidence=evidence)
        )

    sides = [
        (equation, side) for equation in own for side in (equation.left, equation.right)
    ]
    unheaded = [
        equation
        for equation, side in sides
        if not (isinstance(side, PatternApplication) and side.op in added)
    ]
    inhabited = _inhabited(signature)
    empty = [
        sort.extends
        for sort in signature.sorts_t
        if sort.extends is not None
        and sort.extends not in inhabited
        and any(
            constructor.name in added and constructor.codomain == sort.name
            for constructor in signature.constructors_t
        )
    ]
    if not unheaded and not empty:
        return claim(proved)
    without = [equation for equation, side in sides if not _constructors(side) & added]
    dropping = [
        equation
        for equation in equations
        if equation.inherited
        and not (
            set(equation.metas)
            == _metavariables(equation.left)
            == _metavariables(equation.right)
        )
    ]
    if not without and not dropping:
        return claim(proved)
    unoriented = [equation for equation in equations if not equation.oriented]
    leftless = [
        equation for equation in own if not _constructors(equation.left) & added
    ]
    if not unoriented and not leftless:
        assumption = next(
            (
                item.evidence
                for item in report.claims
                if item.law == TERMINATION and isinstance(item.evidence, Assumed)
            ),
            None,
        )
        return claim(proved if assumption is None else assumption)
    if leftless:
        return Reflection(
            obstacle=f"equation {leftless[0].name!r} has no added constructor on its "
            "left side, so it may equate inherited terms",
            equation=leftless[0].name,
        )
    law = unoriented[0]
    if without:
        return Reflection(
            obstacle=f"equation {without[0].name!r} has no added constructor on one "
            f"side, and {law.name!r} is a law, so the equations are not all rules "
            "whose confluence would settle it",
            equation=without[0].name,
        )
    if dropping:
        return Reflection(
            obstacle=f"the inherited equation {dropping[0].name!r} drops a "
            f"metavariable, and {law.name!r} is a law, so the equations are not all "
            "rules whose confluence would settle it",
            equation=(unheaded or [law])[0].name,
        )
    raise AssertionError("the second condition holds when nothing is in its way")


__all__ = ["REFLECTION", "Reflection", "added_constructors", "reflects_equality"]
