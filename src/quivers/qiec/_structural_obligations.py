"""The obligations structural laws place on an interpretation of proofs.

Taking a deduction modulo structural laws identifies the items each law
relates, so its derivations conclude classes, and a premise is matched
against any member of its class. The quotient discharges the obligations
of the view that states the laws: matching and canonical members are
defined on classes. It does not discharge an interpretation's. An
interpretation is a function of the derivation, so it respects a law when
nothing it computes can tell two members of a class apart: no operation
reads a term of a sort the law rewrites, and no result type depends on
one. An index map respects a law when it sends the law's two sides to the
same target term.

Both checks are sound and incomplete: an interpretation that reads a term
and happens to agree on every member of each class is still refused. The
refusal names each unmet law by its name and the theory it comes from.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from quivers.qiec.checking import ComputationSignature, KernelError
from quivers.qiec.identifiers import ConstructorId, FamilyId
from quivers.qiec.index_maps import IndexMap
from quivers.qiec.kinds import IndexBinder, Telescope, UserIndexSort
from quivers.qiec.rules import AxiomSlot, JudgmentDecl, Rule, RulePresentation
from quivers.qiec.structural_laws import StructuralLaw
from quivers.qiec.substitution import instantiate_telescope, substitute_type
from quivers.qiec.types import (
    IndexConstructor,
    IndexLiteral,
    IndexTerm,
    IndexVariable,
    TypeExpr,
)

__all__ = ["check_index_map_laws", "check_interpretation_laws"]


def _heads(term: IndexTerm) -> set[str]:
    """The constructor names a term applies.

    Parameters
    ----------
    term : IndexTerm
        The term.

    Returns
    -------
    set of str
        Every constructor name in it.
    """
    if not isinstance(term, IndexConstructor):
        return set()
    names = {term.name}
    for argument in term.arguments:
        names |= _heads(argument)
    return names


def _term_variables(term: IndexTerm) -> set[IndexVariable]:
    """The variables of a term, at any depth.

    Parameters
    ----------
    term : IndexTerm
        The term.

    Returns
    -------
    set of IndexVariable
        Every variable occurring in it.
    """
    if isinstance(term, IndexVariable):
        return {term}
    if isinstance(term, IndexConstructor):
        found: set[IndexVariable] = set()
        for argument in term.arguments:
            found |= _term_variables(argument)
        return found
    return set()


def render_index(term: IndexTerm) -> str:
    """Spell an index term as source writes it.

    Parameters
    ----------
    term : IndexTerm
        The term.

    Returns
    -------
    str
        A variable or literal by its name or value, an application as
        ``name(argument, ...)``; any other form by its model text.
    """
    if isinstance(term, IndexVariable):
        return term.name
    if isinstance(term, IndexLiteral):
        return str(term.value)
    if isinstance(term, IndexConstructor):
        if not term.arguments:
            return term.name
        return f"{term.name}({', '.join(map(render_index, term.arguments))})"
    return repr(term)


def law_sorts(presentation: RulePresentation, law: StructuralLaw) -> frozenset[str]:
    """The index sorts whose terms a law rewrites.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation the law belongs to.
    law : StructuralLaw
        The law.

    Returns
    -------
    frozenset of str
        The names of the sorts that declare a constructor of the law's
        sides, which are spelled as the operations' template images.
    """
    heads = _heads(law.lhs) | _heads(law.rhs)
    return frozenset(
        sort.name for sort in presentation.index_sorts if heads & set(sort.constructors)
    )


def _sort_name(binder: IndexBinder) -> str | None:
    """The user sort a binder ranges over.

    Parameters
    ----------
    binder : IndexBinder
        The binder.

    Returns
    -------
    str or None
        Its sort's name, or ``None`` for a built-in sort.
    """
    return binder.sort.name if isinstance(binder.sort, UserIndexSort) else None


def _depends(carrier: TypeExpr, indices: Telescope, binder: IndexBinder) -> bool:
    """Whether a result type mentions one of its judgment's indices.

    Parameters
    ----------
    carrier : TypeExpr
        The result type, abstracted over the indices.
    indices : Telescope
        The judgment's index binders.
    binder : IndexBinder
        One of them.

    Returns
    -------
    bool
        Whether replacing the binder by a fresh variable changes the type.
    """
    names = {item.name for item in indices if isinstance(item, IndexBinder)}
    fresh = binder.name
    while fresh in names:
        fresh += "'"
    arguments = tuple(
        IndexVariable(
            name=fresh if item.name == binder.name else item.name, sort=item.sort
        )
        for item in indices
        if isinstance(item, IndexBinder)
    )
    return (
        substitute_type(carrier, instantiate_telescope(indices, arguments)) != carrier
    )


def _report(
    subject: str,
    presentation: RulePresentation,
    unmet: Sequence[tuple[StructuralLaw, str]],
    remedy: str,
) -> KernelError:
    """The refusal that names each unmet law.

    Parameters
    ----------
    subject : str
        What is refused, as the message should name it.
    presentation : RulePresentation
        The presentation the laws belong to.
    unmet : Sequence of tuple of StructuralLaw and str
        Each unmet law with the reason it is unmet.
    remedy : str
        What the author can do.

    Returns
    -------
    KernelError
        The refusal.
    """
    laws = "; ".join(
        f"law {law.name!r} of {law.origin!r}: {reason}" for law, reason in unmet
    )
    return KernelError(
        f"{subject} does not establish the structural laws of "
        f"{presentation.name!r} ({laws}); {remedy}",
        "qiec-structural-law",
    )


def check_interpretation_laws(
    subject: str,
    presentation: RulePresentation,
    operations: Mapping[ConstructorId, ComputationSignature],
    sources: Mapping[ConstructorId, Rule | AxiomSlot],
    judgments: Mapping[FamilyId, JudgmentDecl],
    carriers: Mapping[FamilyId, TypeExpr],
) -> None:
    """Require an interpretation of proofs to respect each structural law.

    A law is established when no operation binds a term of a sort the law
    rewrites and no result type depends on one: the interpretation then
    reads each premise only through its value, which is a function of the
    derivation. Without laws there is nothing to establish.

    Parameters
    ----------
    subject : str
        The interpretation, as the refusal should name it.
    presentation : RulePresentation
        The interpreted presentation.
    operations : Mapping[ConstructorId, ComputationSignature]
        The operation selected for each rule and slot.
    sources : Mapping[ConstructorId, Rule or AxiomSlot]
        The rule or slot of each constructor.
    judgments : Mapping[FamilyId, JudgmentDecl]
        The judgment of each family.
    carriers : Mapping[FamilyId, TypeExpr]
        The result type of each family, over its indices.

    Raises
    ------
    KernelError
        If a law is unmet, naming it, its origin and what reads its terms.
    """
    if not presentation.laws:
        return
    unmet: list[tuple[StructuralLaw, str]] = []
    for law in presentation.laws.laws:
        sorts = law_sorts(presentation, law)
        reasons: list[str] = []
        for family, carrier in carriers.items():
            judgment = judgments[family]
            reasons.extend(
                f"the result type of {judgment.name!r} depends on its index "
                f"{binder.name!r}"
                for binder in judgment.indices
                if isinstance(binder, IndexBinder)
                and _sort_name(binder) in sorts
                and _depends(carrier, judgment.indices, binder)
            )
        for identity, signature in operations.items():
            if not signature.telescope:
                continue
            source = sources[identity]
            reasons.extend(
                f"the operation {signature.name!r} for {source.name!r} reads the "
                f"term {binder.name!r}"
                for binder in source.telescope
                if isinstance(binder, IndexBinder) and _sort_name(binder) in sorts
            )
        if reasons:
            unmet.append((law, ", ".join(reasons)))
    if unmet:
        raise _report(
            subject,
            presentation,
            unmet,
            "an interpretation of a deduction taken modulo structural laws may "
            "read a premise only through its value, since each term stands for "
            "every member of its class",
        )


def check_index_map_laws(
    subject: str, presentation: RulePresentation, mapping: IndexMap
) -> None:
    """Require an index map to send the two sides of each law to one term.

    Parameters
    ----------
    subject : str
        The map, as the refusal should name it.
    presentation : RulePresentation
        The presentation whose items the map reindexes.
    mapping : IndexMap
        The map.

    Raises
    ------
    KernelError
        If a law's sides have different images, naming the law, its origin
        and the two images.
    """
    if not presentation.laws:
        return
    unmet: list[tuple[StructuralLaw, str]] = []
    for law in presentation.laws.laws:
        if mapping.source.name not in law_sorts(presentation, law):
            continue
        variables = {
            variable: IndexVariable(name=variable.name, sort=mapping.target)
            for side in (law.lhs, law.rhs)
            for variable in _term_variables(side)
            if variable.sort == mapping.source
        }
        try:
            images = tuple(
                mapping.image(side, variables) for side in (law.lhs, law.rhs)
            )
        except ValueError as error:
            unmet.append((law, f"its sides have no image ({error})"))
            continue
        if images[0] != images[1]:
            unmet.append(
                (
                    law,
                    f"its sides map to {render_index(images[0])} and "
                    f"{render_index(images[1])}",
                )
            )
    if unmet:
        raise _report(
            subject,
            presentation,
            unmet,
            "an index map over a deduction taken modulo structural laws must send "
            "the two sides of each law to the same term",
        )
