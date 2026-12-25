"""Standalone contracts for closed lexical proof interpretations."""

from __future__ import annotations

from collections.abc import Mapping

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._lexical_proof_types import export_lexical_proofs
from quivers.qiec._models import QiecModel
from quivers.qiec._proof_interpretation import (
    PrefixScopeInterpretationDecl,
    PrefoldInterpretationDecl,
    _modal_map_rules,
    _prefold_arity,
    prepare_closed_interpretation,
)
from quivers.qiec.checking import KernelError, KernelRegistry
from quivers.qiec.contracts import InterpretationId, ParameterId, PresentationId
from quivers.qiec.effects import EMPTY_ROW, EffectRow, ResumptionGrade
from quivers.qiec.foreign import DeductionOutcomes, DeductionProofs
from quivers.qiec.identifiers import ComputationId, EffectInstanceId, HandlerId
from quivers.qiec.module import (
    NamedComputation,
    NamedEffectInstance,
    QiecModule,
    validate_module,
)
from quivers.qiec.rules import ORDERED, InterpretationDecl, RuleError, RulePresentation
from quivers.qiec.terms import Call, Handle, LiteralValue, Resume, Return, Var
from quivers.qiec.types import TypeApplication, TypeExpr
from quivers.qiec.names import declaration_of


def _matches_lexical_chart(
    presentation: RulePresentation, chart: DeductionOutcomes
) -> bool:
    """Match proof structure and the lexical chart's owned weight addresses.

    Parameters
    ----------
    presentation
        The qualified proof presentation kept by the interpretation.
    chart
        The checked lexical query, with its ordered input weight addresses.

    Returns
    -------
    bool
        True for the original presentation or its canonical production
        addressing. The fixed-production lexical fragment has one rule
        instance per source rule, so its ordinal is its production index.
    """
    source = chart.presentation
    assert isinstance(source, RulePresentation)
    qualified = export_lexical_proofs(source, presentation.name)
    if qualified == presentation:
        return True
    if source.id != presentation.id or len(source.rules) != len(presentation.rules):
        return False
    productions = tuple(
        ParameterId.derive(source.id, "production", index)
        for index in range(len(source.rules))
    )
    if (
        chart.parameters != productions
        or tuple(rule.weight for rule in source.rules) != productions
    ):
        return False
    if any(
        proof.weight is not None
        and proof.weight != ParameterId.derive(source.name, "rule", rule.name)
        for proof, rule in zip(presentation.rules, source.rules, strict=True)
    ):
        return False
    return (
        qualified.with_(
            rules=tuple(
                chart_rule.with_(weight=proof_rule.weight)
                for chart_rule, proof_rule in zip(
                    qualified.rules, presentation.rules, strict=True
                )
            )
        )
        == presentation
    )


class ClosedInterpretationBinding(QiecModel):
    """A checked source association for one lexical proof interpretation.

    Each association serializes as a companion to the executable module.
    Its presentation describes the proof constructors. When a packed
    query is available, validation also compares the query's presentation.

    Parameters
    ----------
    presentation, interpretation
        The indexed proof presentation and the assignments of its
        constructors to nominal rule operations.
    computation
        The exported computation over the presentation's proof family.
    carrier
        The result type over the judgment's original index binders.
    effects, instances
        The closed row and its named lexical effect requirements.
    """

    presentation: RulePresentation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    interpretation: InterpretationDecl = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    computation: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    carrier: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    effects: EffectRow = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    instances: tuple[NamedEffectInstance, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    def validate(self, module: QiecModule) -> None:
        """Reconstruct the fold and compare its exact checked declaration.

        Parameters
        ----------
        module
            The checked executable this companion describes.

        Raises
        ------
        RuleError
            If a presentation, root, rule assignment or requirement is
            stale or mismatches its executable counterpart.
        KernelError
            If the executable module itself is ill typed.
        """
        registry = validate_module(module)
        root = next(
            (item for item in module.computations if item.id == self.computation), None
        )
        self._validate_root(
            module.module,
            registry,
            root,
            {item.entry.instance: item for item in module.instances},
        )
        self._validate_prefold(
            registry, {item.id: item for item in module.computations}
        )
        presentation = self.presentation
        for handler in module.handlers:
            query = handler.foreign
            if isinstance(query, DeductionProofs):
                query = query.chart
            if (
                isinstance(query, DeductionOutcomes)
                and isinstance(query.presentation, RulePresentation)
                and query.presentation.id == presentation.id
                and not _matches_lexical_chart(presentation, query)
            ):
                raise RuleError("closed interpretation differs from its packed query")

    def _validate_root(
        self,
        module_name: str,
        registry: KernelRegistry,
        root: NamedComputation | None,
        known: Mapping[EffectInstanceId, NamedEffectInstance],
    ) -> None:
        """Check one ordinary interpretation against shared module indexes.

        Parameters
        ----------
        module_name
            The source module that owns the nominal interpretation.
        registry
            The resolved signature and type registry.
        root
            The independently supplied ordinary fold computation.
        known
            The module's lexical effect instances by identity.

        Raises
        ------
        RuleError
            If the nominal, type, effect, or executable binding is stale.
        """
        presentation = self.presentation
        interpretation = self.interpretation
        if (
            presentation.id != PresentationId.derive(presentation.name)
            or presentation.id != interpretation.presentation
            or presentation.structure != ORDERED
            or len(presentation.judgments) != 1
        ):
            raise RuleError("nominal closed interpretation presentation is stale")
        (judgment,) = presentation.judgments
        if root is None or root.id != self.computation:
            raise RuleError("unknown closed interpretation root")
        origin = root.origin.with_(structural_path=("proof_interpretations",))
        if interpretation.id != InterpretationId.owned(
            module_name,
            declaration_of(origin.structural_path),
            *origin.structural_path,
            root.name,
        ):
            raise RuleError("nominal closed interpretation identity is stale")
        if root.type.effects != self.effects:
            raise RuleError("closed interpretation effect row does not match its root")
        required = {entry.instance: entry for entry in self.effects.entries}
        supplied = {item.entry.instance: item for item in self.instances}
        if (
            len(supplied) != len(self.instances)
            or supplied.keys() != required.keys()
            or any(
                known.get(identity) != item or required[identity] != item.entry
                for identity, item in supplied.items()
            )
        ):
            raise RuleError(
                "closed interpretation lexical effect requirements are stale"
            )

        try:
            (expected,) = prepare_closed_interpretation(
                registry,
                presentation,
                interpretation,
                names={judgment.id: root.name},
                carriers={judgment.id: self.carrier},
                origin=origin,
            )
        except KernelError as error:
            raise RuleError(
                f"invalid closed interpretation: {error}", error.code
            ) from error
        if expected != root:
            raise RuleError("closed interpretation differs from its checked fold")

    def _validate_prefold(
        self,
        registry: KernelRegistry,
        computations: Mapping[ComputationId, NamedComputation],
    ) -> None:
        """Check the late-bound authored handler and unique raw child call.

        Parameters
        ----------
        registry : KernelRegistry
            The checked declarations, including installed handlers.
        computations : Mapping
            The executable computations indexed by their original identities.

        Raises
        ------
        RuleError
            If the selected rule, handler or re-entry differs from the
            scoped interpretation contract.
        """
        policy = self.interpretation
        if isinstance(policy, PrefixScopeInterpretationDecl):
            from quivers.qiec.finite_elimination import _require_pure_factors
            from quivers.qiec.laws import FiniteLawUnsupported

            _check_prefix_handler(registry, policy.handler)
            selected = dict(policy.operations)
            actions = []
            for constructor in (
                policy.application,
                *_modal_map_rules(self.presentation, policy.prefix),
            ):
                identity = selected.get(constructor)
                action = computations.get(identity) if identity is not None else None
                if action is None:
                    raise RuleError(
                        "prefix scope needs its checked application and map actions"
                    )
                actions.append(action)
            try:
                _require_pure_factors(
                    tuple(actions), computations, require_acyclic=True
                )
            except FiniteLawUnsupported as error:
                raise RuleError(
                    f"prefix scope application or map is outside pure finite actions: {error}"
                ) from error
            return
        if not isinstance(policy, PrefoldInterpretationDecl):
            return
        source = next(
            (rule for rule in self.presentation.rules if rule.id == policy.rule),
            None,
        )
        arity = _prefold_arity(source, policy.prefix) if source is not None else None
        if arity is None:
            raise RuleError("pre_fold has no matching lexical prefix rule")
        identity = dict(policy.operations).get(policy.rule)
        operation = computations.get(identity) if identity is not None else None
        root = computations.get(self.computation)
        body = operation.body if operation is not None else None
        if (
            operation is None
            or root is None
            or len(operation.parameters) != arity + 1
            or not isinstance(body, Handle)
            or body.handler != policy.handler
            or body.instance != policy.instance
            or body.static_arguments
            or (
                not arity
                and any(
                    not isinstance(argument, LiteralValue)
                    for argument in body.arguments
                )
            )
        ):
            detail = "" if arity else " with literal arguments"
            raise RuleError(
                f"pre_fold must install its named handler and instance{detail}"
            )
        if arity and body.arguments != (Var(local=operation.parameters[0]),):
            raise RuleError(
                "binary pre_fold must initialize its handler with the folded left premise"
            )
        child = operation.parameters[-1]
        call = body.computation
        if (
            not isinstance(child.type, TypeApplication)
            or not isinstance(call, Call)
            or call.callee != root.id
            or call.static_arguments != child.type.arguments
            or call.arguments != (Var(local=child),)
        ):
            raise RuleError("pre_fold must interpret the unchanged child once")
        _check_prefix_handler(registry, policy.handler)


def _check_prefix_handler(registry: KernelRegistry, identity: HandlerId) -> None:
    """Require an authored single-resumption state scope.

    Parameters
    ----------
    registry
        The checked registry with the actual installed declaration.
    identity
        The nominal handler selected by the interpretation.

    Raises
    ------
    RuleError
        If the handler can abort, copy, introduce effects, or change the return.
    """
    handler = registry.handler(identity)
    returned = handler.return_clause
    if (
        handler.implementation != "authored"
        or not handler.total
        or handler.forwards_unknown
        or handler.telescope
        or handler.introduced != EMPTY_ROW
        or any(
            clause.grade is not ResumptionGrade.LINEAR
            or not isinstance(clause.body, Resume)
            for clause in handler.clauses
        )
        or (
            returned is not None
            and returned.body != Return(value=Var(local=returned.binder))
        )
    ):
        raise RuleError(
            "pre_fold requires a total authored one-resumption handler with an identity return"
        )
