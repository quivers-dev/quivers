"""Checked descriptors for proof queries returning reindexed derivations."""

from __future__ import annotations

from functools import cached_property

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._lexical_proof_types import export_lexical_proofs
from quivers.qiec.foreign import DeductionOutcomes, DeductionProofs
from quivers.qiec.index_maps import IndexMap
from quivers.qiec.kinds import IndexBinder
from quivers.qiec.names import member_name
from quivers.qiec.reindexed_proofs import (
    ReindexedPresentation,
    reindex_rule_presentation,
)
from quivers.qiec.rules import Ground, RuleError, RulePresentation, _variables
from quivers.qiec.specialized_axioms import (
    AxiomSpecialization,
    SpecializedAxioms,
    specialize_axioms,
)
from quivers.qiec.types import IndexVariable


class ReindexedDeductionProofs(DeductionProofs):
    """Return proofs in the companion of a lexical chart.

    The chart retains the original search presentation and carries the
    companion's row constructors. Entry names and categories identify
    lexical alternatives in chart order. The mapping checks the category
    images, and the namespace qualifies the companion's declarations.
    The optional node limit counts occurrences in the structural proofs.
    """

    chart: DeductionOutcomes = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    mapping: IndexMap = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    entry_names: tuple[str, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    entry_categories: tuple[Ground, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    namespace: str
    node_limit: int | None = None

    @staticmethod
    def prepare(
        presentation: RulePresentation,
        mapping: IndexMap,
        entry_names: tuple[str, ...],
        entry_categories: tuple[Ground, ...],
        namespace: str,
    ) -> tuple[SpecializedAxioms, ReindexedPresentation]:
        """Check and construct the companion before allocating its row constructors.

        Parameters
        ----------
        presentation
            The original lexical span presentation.
        mapping
            The structural map on the exported category sort.
        entry_names, entry_categories
            The names and ground categories of the lexical alternatives.
        namespace
            The name qualifying the companion's declarations.

        Returns
        -------
        tuple
            The lexical specialization and reindexing, in projection order.

        Raises
        ------
        ValueError
            If the map, entries or source rules cannot form a checked companion.
        """
        if not isinstance(mapping, IndexMap):
            raise ValueError("a reindexed proof query requires a checked index map")
        if not entry_names or len(entry_names) != len(entry_categories):
            raise ValueError(
                "a reindexed proof query needs one name and category per entry"
            )
        _ = member_name(namespace, *entry_names)
        source = export_lexical_proofs(presentation, presentation.name)
        (span,) = source.judgments
        if len(source.axioms) != 1 or len(span.indices) not in (3, 4):
            raise ValueError("a reindexed proof query needs one lexical span axiom")
        (slot,) = source.axioms
        binder = span.indices[2]
        category = slot.judgment.arguments[2]
        if (
            not isinstance(binder, IndexBinder)
            or binder.sort != mapping.source
            or not isinstance(category, IndexVariable)
        ):
            raise ValueError("a reindexed proof query must map the chart category sort")
        if not mapping.total:
            _check_category_closure(source)
        specialized = specialize_axioms(
            source,
            tuple(
                AxiomSpecialization(name, slot.id, ((category.name, ground),))
                for name, ground in zip(entry_names, entry_categories, strict=True)
            ),
        )
        return specialized, reindex_rule_presentation(
            specialized.presentation, mapping, {span.id: (2,)}, name=namespace
        )

    @dx.model_validator()
    def _validate_projection(self) -> None:
        """Verify that every lexical entry has a checked projection.

        Raises
        ------
        ValueError
            If the lexical entries, node limit or companion fail validation.
        """
        if len(self.entry_names) != len(self.chart.words):
            raise ValueError("a reindexed proof query needs one name per lexical entry")
        if self.node_limit is not None and self.node_limit < 1:
            raise ValueError("deduction proof node budgets must be positive")
        _ = self.projection

    @cached_property
    def projection(self) -> tuple[SpecializedAxioms, ReindexedPresentation]:
        """Reuse the checked specialization and reindexing of the chart.

        Returns
        -------
        tuple
            The two projections to apply to each original derivation.
        """
        source = self.chart.presentation
        assert isinstance(source, RulePresentation)
        return self.prepare(
            source,
            self.mapping,
            self.entry_names,
            self.entry_categories,
            self.namespace,
        )

    @cached_property
    def proof_presentation(self) -> RulePresentation:
        """Expose the proof declarations belonging to this interpretation.

        Returns
        -------
        RulePresentation
            The companion with the original and mapped proof indices.
        """
        return self.projection[1].presentation


def _check_category_closure(presentation: RulePresentation) -> None:
    """Keep variables in conclusions within the domain of a partial category map.

    Reindexing checks all explicit category constructors, including lexical
    categories and any subterms whose images a clause erases. Matching an
    already covered premise category can only bind variables to covered
    subterms. Conclusions may use only those variables to preserve coverage
    through every derivation.

    Parameters
    ----------
    presentation
        The lexical span presentation with category in its third index.

    Raises
    ------
    RuleError
        If a rule can populate a conclusion category using a variable whose
        value comes from outside its premise categories.
    """
    for rule in presentation.rules:
        premise_variables = {
            variable
            for premise in rule.premises
            for variable in _variables(premise.judgment.arguments[2])
        }
        leaked = set(_variables(rule.conclusion.arguments[2])) - premise_variables
        if leaked:
            names = ", ".join(map(repr, sorted({variable.name for variable in leaked})))
            raise RuleError(
                f"rule {rule.name!r} draws conclusion category variables {names} "
                "from outside its premise categories"
            )


__all__ = []
