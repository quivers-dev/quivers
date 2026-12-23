"""Reindex selected judgment arguments while preserving the source proof."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from quivers.qiec.contracts import PresentationId
from quivers.qiec.identifiers import ConstructorId, FamilyId
from quivers.qiec.index_maps import IndexMap
from quivers.qiec.kinds import IndexBinder
from quivers.qiec.names import MEMBER_SEPARATOR, member_name, split_module
from quivers.qiec.rules import (
    Derivation,
    Item,
    Judgment,
    Rule,
    RuleError,
    RulePresentation,
    _proof_arguments,
    _variables,
    evaluate_index,
    schematic_variables,
)
from quivers.qiec.types import IndexVariable


@dataclass(frozen=True)
class ReindexedPresentation:
    """A companion proof presentation with its source-to-companion maps.

    Parameters
    ----------
    presentation : RulePresentation
        The companion presentation.
    constructors : Mapping[ConstructorId, ConstructorId]
        The companion constructor for each source constructor.
    families : Mapping[FamilyId, FamilyId]
        The companion family for each source judgment family.
    _source : RulePresentation
        The presentation that checked the original proofs.
    _mapping : IndexMap
        The map used to compute the selected index images.
    _images : Mapping[ConstructorId, Mapping[IndexVariable, IndexVariable]]
        The image binders used by each source constructor.
    """

    presentation: RulePresentation
    constructors: Mapping[ConstructorId, ConstructorId]
    families: Mapping[FamilyId, FamilyId]
    _source: RulePresentation
    _mapping: IndexMap
    _images: Mapping[ConstructorId, Mapping[IndexVariable, IndexVariable]]

    def project(self, derivation: Derivation) -> Derivation:
        """Rebuild a closed source proof in the companion presentation.

        The source tree has already been selected by the deduction. Rebuilding
        it preserves the child order, data fields and lexical occurrences.

        Parameters
        ----------
        derivation : Derivation
            A closed proof in the source presentation.

        Returns
        -------
        Derivation
            The proof in the companion presentation.

        Raises
        ------
        RuleError
            If the source proof is open or fails its rule checks.
        """
        stack: list[tuple[Derivation, list[Derivation]]] = [(derivation, [])]
        while stack:
            node, premises = stack[-1]
            if len(premises) < len(node.premises):
                child = node.premises[len(premises)]
                if not isinstance(child, Derivation):
                    raise RuleError("reindexed proofs require a closed derivation")
                stack.append((child, []))
                continue
            projected = self._project_node(node, tuple(premises))
            stack.pop()
            if not stack:
                return projected
            stack[-1][1].append(projected)
        raise AssertionError("a closed derivation has a root")

    def _project_node(
        self, node: Derivation, premises: tuple[Derivation, ...]
    ) -> Derivation:
        """Instantiate the companion constructor at one source occurrence.

        Parameters
        ----------
        node : Derivation
            The source proof at this occurrence.
        premises : tuple[Derivation, ...]
            The converted proofs of its premises, in source order.

        Returns
        -------
        Derivation
            The corresponding proof in the companion presentation.

        Raises
        ------
        RuleError
            If the source proof does not check against its constructor,
            conclusion, or premise indices.
        """
        source, binding, terms = _proof_arguments(self._source, node)
        constructor = self.presentation.constructors_by_id[
            self.constructors[node.constructor]
        ]
        conclusion = (
            constructor.conclusion
            if isinstance(constructor, Rule)
            else constructor.judgment
        )
        source_conclusion = (
            source.conclusion if isinstance(source, Rule) else source.judgment
        )
        static = {
            binder.name: term
            for binder, term in zip(source.telescope, terms, strict=True)
        }
        for variable, image in self._images[node.constructor].items():
            binding[image.name] = evaluate_index(
                self._mapping.image(static[variable.name]), {}
            )
        arguments = tuple(
            evaluate_index(term, binding) for term in conclusion.arguments
        )
        if (
            node.item.family != source_conclusion.family
            or node.item.arguments != arguments[: len(source_conclusion.arguments)]
        ):
            raise RuleError(f"{source.name!r} does not prove its claimed source item")
        requirements = source.premises if isinstance(source, Rule) else ()
        if len(requirements) != len(node.premises) or any(
            premise.item.family != required.judgment.family
            or premise.item.arguments
            != tuple(
                evaluate_index(term, binding) for term in required.judgment.arguments
            )
            for premise, required in zip(node.premises, requirements, strict=True)
        ):
            raise RuleError(f"{source.name!r} has a premise at the wrong indices")
        return node.with_(
            constructor=constructor.id,
            item=Item(family=conclusion.family, arguments=arguments),
            binding=tuple(binding.items()),
            premises=premises,
        )


def _image_name(name: str, occupied: set[str]) -> str:
    """Reserve a binder for the image of a source index.

    Parameters
    ----------
    name : str
        The source index binder's name.
    occupied : set[str]
        The names already in use. The reserved name is added to this set.

    Returns
    -------
    str
        The fresh image binder name.
    """
    image = f"{name}_image"
    while image in occupied:
        image = f"_{image}"
    occupied.add(image)
    return image


def _member_name(name: str, source: str) -> str:
    """Place a declaration's local member path below the companion name.

    Parameters
    ----------
    name : str
        The qualified name of the companion presentation.
    source : str
        The qualified name of the source declaration.

    Returns
    -------
    str
        The qualified name of the companion declaration.
    """
    return member_name(name, *split_module(source)[1].split(MEMBER_SEPARATOR))


def reindex_rule_presentation(
    source: RulePresentation,
    mapping: IndexMap,
    positions: Mapping[FamilyId, tuple[int, ...]],
    *,
    name: str,
) -> ReindexedPresentation:
    """Append mapped indices to the selected judgments of a proof presentation.

    Each rule keeps its original premises and conclusion indices, and each
    source variable has at most one corresponding image binder in the rule.
    Mapped axiom indices must already be ground. The resulting presentation
    is checked by the ordinary proof and type checkers.

    Parameters
    ----------
    source : RulePresentation
        The unconditional presentation with no proof equations.
    mapping : IndexMap
        The index map applied at each selected position.
    positions : Mapping[FamilyId, tuple[int, ...]]
        The zero-based positions selected in each source judgment family,
        in the order their images are appended.
    name : str
        The qualified name for the companion presentation.

    Returns
    -------
    ReindexedPresentation
        The checked companion presentation and the maps used to project proofs.

    Raises
    ------
    RuleError
        If the source presentation, selected positions, or companion
        rules and axioms fail the reindexing checks.
    """
    if (
        source.conditions
        or source.equations
        or any(rule.side_condition is not None for rule in source.rules)
        or any(premise.hypotheses for rule in source.rules for premise in rule.premises)
    ):
        raise RuleError("reindexed proofs require an unconditional closed presentation")
    if not any(positions.values()):
        raise RuleError("reindexing needs at least one selected judgment argument")

    for family, selected in positions.items():
        form = source.judgments_by_id.get(family)
        if form is None:
            raise RuleError("reindexing selects an unknown judgment form")
        if len(set(selected)) != len(selected) or any(
            not 0 <= position < len(form.indices) for position in selected
        ):
            raise RuleError(f"invalid reindexing positions on judgment {form.name!r}")
        if any(
            not isinstance(binder, IndexBinder) or binder.sort != mapping.source
            for binder in (form.indices[position] for position in selected)
        ):
            raise RuleError(f"reindexing selects the wrong index sort on {form.name!r}")

    identity = PresentationId.derive(source.id, "reindex", name)
    families = {
        judgment.id: FamilyId.derive(identity, judgment.id)
        for judgment in source.judgments
    }
    arities = {families[form.id]: len(form.indices) for form in source.judgments}
    constructors = {
        constructor.id: ConstructorId.derive(identity, constructor.id)
        for constructor in (*source.rules, *source.axioms)
    }

    judgments = []
    for judgment in source.judgments:
        occupied = {binder.name for binder in judgment.indices}
        indices = tuple(
            IndexBinder(
                name=_image_name(judgment.indices[position].name, occupied),
                sort=mapping.target,
                refinable=True,
            )
            for position in positions.get(judgment.id, ())
        )
        judgments.append(
            judgment.with_(
                id=families[judgment.id],
                name=_member_name(name, judgment.name),
                indices=(*judgment.indices, *indices),
            )
        )

    def judgment_image(
        judgment: Judgment, images: Mapping[IndexVariable, IndexVariable]
    ) -> Judgment:
        """Append the images of the judgment's selected arguments.

        Parameters
        ----------
        judgment : Judgment
            The judgment in the source presentation.
        images : Mapping[IndexVariable, IndexVariable]
            The target binders for the source variables in its indices.

        Returns
        -------
        Judgment
            The companion judgment with its original arguments and their
            selected images.
        """
        return Judgment(
            family=families[judgment.family],
            arguments=(
                *judgment.arguments,
                *(
                    mapping.image(judgment.arguments[position], images)
                    for position in positions.get(judgment.family, ())
                ),
            ),
        )

    axioms = []
    for slot in source.axioms:
        for position in positions.get(slot.judgment.family, ()):
            if any(_variables(slot.judgment.arguments[position])):
                raise RuleError(
                    f"reindexing requires a fixed source index in axiom {slot.name!r}"
                )
        axioms.append(
            slot.with_(
                id=constructors[slot.id],
                name=_member_name(name, slot.name),
                judgment=judgment_image(slot.judgment, {}),
            )
        )

    rule_images: dict[ConstructorId, Mapping[IndexVariable, IndexVariable]] = {
        slot.id: MappingProxyType({}) for slot in source.axioms
    }
    rules = []
    for rule in source.rules:
        occupied = {binder.name for binder in rule.telescope}
        images = {
            IndexVariable(name=binder.name, sort=mapping.source): IndexVariable(
                name=_image_name(binder.name, occupied), sort=mapping.target
            )
            for binder in rule.telescope
            if isinstance(binder, IndexBinder) and binder.sort == mapping.source
        }
        premises = tuple(
            premise.with_(judgment=judgment_image(premise.judgment, images))
            for premise in rule.premises
        )
        conclusion = judgment_image(rule.conclusion, images)
        used = {
            variable
            for judgment in (*(premise.judgment for premise in premises), conclusion)
            for argument in judgment.arguments[arities[judgment.family] :]
            for variable in _variables(argument)
        }
        rule_images[rule.id] = MappingProxyType(
            {variable: image for variable, image in images.items() if image in used}
        )
        rules.append(
            rule.with_(
                id=constructors[rule.id],
                name=_member_name(name, rule.name),
                telescope=(
                    *rule.telescope,
                    *(
                        IndexBinder(name=image.name, sort=image.sort)
                        for image in rule_images[rule.id].values()
                    ),
                ),
                premises=premises,
                conclusion=conclusion,
            )
        )
        unbound = schematic_variables(rules[-1])
        if unbound:
            raise RuleError(
                f"the conclusion of {rules[-1].name!r} uses {list(unbound)}, which "
                "no premise binds; a reindexed proof recovers every conclusion "
                "image from its premises"
            )

    presentation = RulePresentation(
        id=identity,
        name=name,
        index_sorts=tuple(dict.fromkeys((*source.index_sorts, mapping.target))),
        judgments=tuple(judgments),
        rules=tuple(rules),
        axioms=tuple(axioms),
        structure=source.structure,
    )
    return ReindexedPresentation(
        presentation=presentation,
        constructors=MappingProxyType(constructors),
        families=MappingProxyType(families),
        _source=source,
        _mapping=mapping,
        _images=MappingProxyType(rule_images),
    )


__all__ = []
