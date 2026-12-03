"""Specialize proof axiom slots without changing the chart that finds proofs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from quivers.qiec.contracts import OccurrenceId
from quivers.qiec.identifiers import ConstructorId
from quivers.qiec.kinds import IndexBinder
from quivers.qiec.rules import (
    AxiomSlot,
    Derivation,
    Ground,
    Hole,
    RuleError,
    RulePresentation,
    _static,
)
from quivers.qiec.substitution import (
    StaticSubstitution,
    substitute_index,
    substitute_type,
)


@dataclass(frozen=True, slots=True)
class AxiomSpecialization:
    """A named instance of an axiom slot at fixed static arguments.

    Parameters
    ----------
    name
        The name distinguishing this input alternative.
    slot
        The original axiom constructor.
    arguments
        Ground values for the static binders this alternative fixes.
    """

    name: str
    slot: ConstructorId
    arguments: tuple[tuple[str, Ground], ...]


@dataclass(frozen=True, slots=True)
class SpecializedAxioms:
    """A proof presentation with distinct constructors for input alternatives.

    Parameters
    ----------
    presentation
        The presentation whose selected axiom slots have been specialized.
    specializations
        Specialization declarations and their new constructors, keyed by name.
    replaced
        The original slots that require a specialization at each occurrence.
    """

    presentation: RulePresentation
    specializations: Mapping[str, tuple[AxiomSpecialization, ConstructorId]]
    replaced: frozenset[ConstructorId]

    def project(
        self,
        derivation: Derivation,
        occurrences: Mapping[OccurrenceId, str],
    ) -> Derivation:
        """Choose each specialized constructor by its original occurrence ID.

        Parameters
        ----------
        derivation
            A closed proof in the original presentation.
        occurrences
            Specialization name for each occurrence of a replaced slot.

        Returns
        -------
        Derivation
            The corresponding proof in the specialized presentation.

        Raises
        ------
        RuleError
            If the proof is open or an occurrence lacks a compatible specialization.
        """
        completed: dict[int, Derivation] = {}
        pending = [(derivation, False)]
        while pending:
            node, ready = pending.pop()
            identity = id(node)
            if identity in completed:
                continue
            if not ready:
                pending.append((node, True))
                for child in node.premises:
                    if isinstance(child, Hole):
                        raise RuleError(
                            "axiom specialization requires a closed derivation"
                        )
                    pending.append((child, False))
                continue
            premises = tuple(completed[id(child)] for child in node.premises)
            if node.constructor not in self.replaced:
                completed[identity] = node.with_(premises=premises)
                continue
            name = (
                occurrences.get(node.occurrence)
                if node.occurrence is not None
                else None
            )
            if name is None or name not in self.specializations:
                raise RuleError("no specialization selected for the axiom occurrence")
            specialization, constructor = self.specializations[name]
            if node.constructor != specialization.slot:
                raise RuleError(
                    f"specialization {name!r} belongs to a different axiom slot"
                )
            fixed = dict(specialization.arguments)
            actual = dict(node.binding)
            if any(
                key not in actual or actual[key] != value
                for key, value in fixed.items()
            ):
                raise RuleError(
                    f"axiom occurrence does not have the indices of {name!r}"
                )
            completed[identity] = node.with_(
                constructor=constructor,
                binding=tuple(
                    (key, value) for key, value in node.binding if key not in fixed
                ),
                premises=premises,
            )
        return completed[id(derivation)]


def specialize_axioms(
    presentation: RulePresentation,
    specializations: tuple[AxiomSpecialization, ...],
) -> SpecializedAxioms:
    """Replace selected axiom slots with statically specialized alternatives.

    Parameters
    ----------
    presentation
        The source presentation, which remains valid for proof search.
    specializations
        The alternatives to make for the selected axiom slots.

    Returns
    -------
    SpecializedAxioms
        The companion presentation and the information needed to project a proof.

    Raises
    ------
    RuleError
        If the presentation uses conditions or equations or an alternative
        has a duplicate name, unknown slot, or invalid binder selection.
    """
    if presentation.conditions or presentation.equations:
        raise RuleError(
            "axiom specialization requires unconditional rules without equations"
        )
    definitions: dict[str, tuple[AxiomSpecialization, ConstructorId]] = {}
    replacements: dict[ConstructorId, list[AxiomSlot]] = {}
    for specialization in specializations:
        if specialization.name in definitions:
            raise RuleError(f"duplicate axiom specialization {specialization.name!r}")
        slot = presentation.constructors_by_id.get(specialization.slot)
        if not isinstance(slot, AxiomSlot):
            raise RuleError(f"unknown axiom slot for {specialization.name!r}")
        fixed = dict(specialization.arguments)
        if len(fixed) != len(specialization.arguments):
            raise RuleError(f"duplicate fixed index for {specialization.name!r}")
        remaining = tuple(
            binder for binder in slot.telescope if binder.name not in fixed
        )
        bound = tuple(
            (binder.name, _static(fixed[binder.name], binder.sort))
            for binder in slot.telescope
            if isinstance(binder, IndexBinder) and binder.name in fixed
        )
        if len(bound) != len(fixed):
            raise RuleError(f"unknown fixed index for {specialization.name!r}")
        substitution = StaticSubstitution(indices=bound)
        identity = ConstructorId.derive(
            presentation.id, "axiom-specialization", slot.id, specialization.name
        )
        entry = slot.with_(
            id=identity,
            name=specialization.name,
            telescope=remaining,
            judgment=slot.judgment.with_(
                arguments=tuple(
                    substitute_index(term, substitution)
                    for term in slot.judgment.arguments
                )
            ),
            values=tuple(
                field.with_(type=substitute_type(field.type, substitution))
                for field in slot.values
            ),
        )
        replacements.setdefault(slot.id, []).append(entry)
        definitions[specialization.name] = (specialization, identity)
    axioms = tuple(
        entry
        for slot in presentation.axioms
        for entry in replacements.get(slot.id, (slot,))
    )
    return SpecializedAxioms(
        presentation.with_(axioms=axioms),
        MappingProxyType(definitions),
        frozenset(replacements),
    )


__all__ = []
