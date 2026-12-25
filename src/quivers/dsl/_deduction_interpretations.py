"""Source declarations of closed checked folds over deduction proofs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    OptionCall,
    OptionEntry,
    OptionName,
    QiecHandlerDecl,
    QiecInterpretationDecl,
)
from quivers.dsl._bound_certificates import bound_slots
from quivers.dsl._certificate_interpretations import (
    check_bound_interpretation,
    lower_certificate_interpretation,
)
from quivers.dsl._schema_prefix import _schema_prefix_option
from quivers.dsl._reindexed_interpretations import lower_reindexed_interpretation
from quivers.dsl._scoped_interpretations import (
    ScopedSource,
    lower_scoped_interpretation,
)
from quivers.qiec._closed_interpretation_binding import ClosedInterpretationBinding
from quivers.qiec._proof_interpretation import (
    PrefixScopeInterpretationDecl,
    PrefoldInterpretationDecl,
    prepare_closed_interpretation,
)
from quivers.qiec.checking import ComputationSignature, KernelError, KernelRegistry
from quivers.qiec.contracts import InterpretationId
from quivers.qiec.identifiers import (
    ComputationId,
    ConstructorId,
    EffectInstanceId,
    HandlerId,
)
from quivers.qiec.module import NamedComputation, NamedEffectInstance, QiecModule
from quivers.qiec.rules import InterpretationDecl, RuleError
from quivers.qiec.names import declaration_of

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator


def check_prefold_interpretations(
    elaborator: _Elaborator, module: QiecModule, registry: KernelRegistry
) -> None:
    """Check authored prefix actions once their executable bodies exist."""
    prefold = tuple(
        binding
        for binding in elaborator.closed_interpretations
        if isinstance(
            binding.interpretation,
            (PrefoldInterpretationDecl, PrefixScopeInterpretationDecl),
        )
    )
    if not prefold:
        return
    computations = {item.id: item for item in module.computations}
    declarations = {
        item.name: item
        for item in elaborator.source.syntax.statements
        if isinstance(item, QiecInterpretationDecl)
    }
    for binding in prefold:
        try:
            binding._validate_prefold(registry, computations)
        except (KernelError, RuleError) as error:
            name = computations[binding.computation].name
            elaborator._fail_kernel(
                declarations[name], error, fallback="qiec-interpretation"
            )


def declare_interpretations(
    elaborator: _Elaborator, scoped: Mapping[str, ScopedSource]
) -> tuple[NamedComputation, ...]:
    """Register ordinary fold signatures before lowering their callers."""
    generated: list[NamedComputation] = []
    seen: set[str] = set()
    instances = {
        instance.entry.instance: instance for instance in elaborator.instances.values()
    }
    bounds = {bound.name: bound for bound in elaborator.source.syntax.bounds}
    for declaration in elaborator.source.syntax.statements:
        if not isinstance(declaration, QiecInterpretationDecl):
            continue
        if (
            declaration.name in seen
            or declaration.name in elaborator.computation_signatures
        ):
            elaborator._fail(
                declaration,
                f"duplicate computation {declaration.name!r}",
                code="qiec-interpretation",
            )
        source = scoped.get(declaration.deduction)
        reindexed = elaborator._reindexed_sources.get(declaration.name)
        if (bound := bounds.get(declaration.deduction)) is not None:
            slots, certificate = bound_slots(elaborator, bound)
            definitions = check_bound_interpretation(
                elaborator, declaration, slots, certificate
            )
        elif declaration.name in elaborator._certificate_folds:
            definitions = lower_certificate_interpretation(elaborator, declaration)
        elif reindexed is not None:
            definitions = lower_reindexed_interpretation(
                elaborator, declaration, reindexed
            )
        elif source is None:
            fold, binding = _interpretation(elaborator, declaration, instances)
            elaborator.closed_interpretations.append(binding)
            definitions = (fold,)
        else:
            definitions = lower_scoped_interpretation(elaborator, declaration, source)
        for computation in definitions:
            if (
                computation.name in seen
                or computation.name in elaborator.computation_signatures
            ):
                elaborator._fail(
                    declaration,
                    f"duplicate computation {computation.name!r}",
                    code="qiec-interpretation",
                )
            seen.add(computation.name)
            generated.append(computation)

    for fold in generated:
        signature = ComputationSignature(
            id=fold.id,
            name=fold.name,
            telescope=fold.telescope,
            parameters=tuple(parameter.type for parameter in fold.parameters),
            result=fold.type.result,
            effects=fold.type.effects,
        )
        # A fold that calls itself, as a certificate fold does, registered
        # its signature before its body was checked.
        if fold.id not in elaborator.registry.computations:
            elaborator.registry.register_computation(signature)
        elaborator.computation_signatures[signature.name] = signature
    return tuple(generated)


def _prefold_installation(
    elaborator: _Elaborator,
    option: OptionEntry,
    instance_name: str,
    handler_name: str,
    module: str,
) -> tuple[EffectInstanceId, HandlerId]:
    """Resolve the actual lexical installation shared by both pre-fold forms.

    Parameters
    ----------
    elaborator
        The checked local declarations of instances and handlers.
    option
        The source option carrying the referenced names.
    instance_name, handler_name
        Names of one lexical instance and its authored handler.
    module
        The nominal source namespace.

    Returns
    -------
    tuple
        The existing effect instance and the authored handler identity.
    """
    instance = elaborator.instances.get(instance_name)
    if instance is None or not any(
        isinstance(item, QiecHandlerDecl) and item.name == handler_name
        for item in elaborator.source.syntax.statements
    ):
        elaborator._fail(
            option,
            "pre_fold needs a named lexical instance and authored handler",
            code="qiec-interpretation",
        )
    return instance.entry.instance, HandlerId.owned(
        module, handler_name, "handler", handler_name
    )


def _interpretation(
    elaborator: _Elaborator,
    declaration: QiecInterpretationDecl,
    instances: Mapping[EffectInstanceId, NamedEffectInstance],
) -> tuple[NamedComputation, ClosedInterpretationBinding]:
    """Resolve source clauses to checked constructor and computation identities."""
    presentation = elaborator._lexical_proofs.get(declaration.deduction)
    if presentation is None:
        elaborator._fail(
            declaration,
            f"unknown deduction {declaration.deduction!r}",
            code="qiec-interpretation",
        )
    system = elaborator._deductions[declaration.deduction]
    presented = system.presentation_cell[0]
    assert presented is not None
    source = presented.presentation
    judgment_names = {judgment.id: judgment.name for judgment in source.judgments}
    slots: dict[tuple[str, str], list[ConstructorId]] = {}
    for rule in presented.rules:
        slots.setdefault(("rule", rule.source.name), []).append(rule.rule.id)
    for axiom in source.axioms:
        name = judgment_names[axiom.judgment.family]
        slots.setdefault(("axiom", name), []).append(axiom.id)

    prefix = elaborator._schema_prefixes.get(declaration.deduction)
    opted_in = any(_schema_prefix_option(option) for option in declaration.options)
    if opted_in and (prefix is None or len(declaration.options) != 1):
        elaborator._fail(
            declaration,
            "the grounded pre_fold needs one actual modal schema parser",
            code="qiec-interpretation",
        )
    removal = ("rule", prefix.elimination) if opted_in and prefix is not None else None
    selected: list[tuple[ConstructorId, ComputationId]] = []
    used: set[tuple[str, str]] = set()
    for clause in declaration.clauses:
        slot = clause.constructor_kind, clause.constructor
        if slot not in slots:
            elaborator._fail(
                clause,
                f"unknown {slot[0]} {slot[1]!r} in {declaration.deduction!r}",
                code="qiec-interpretation",
            )
        if slot == removal:
            elaborator._fail(
                clause,
                "prefix elimination is interpreted by its checked scope",
                code="qiec-interpretation",
            )
        if slot in used:
            elaborator._fail(
                clause,
                f"duplicate interpretation for {slot[0]} {slot[1]!r}",
                code="qiec-interpretation",
            )
        used.add(slot)
        operation = elaborator.computation_signatures.get(clause.operation)
        if operation is None:
            elaborator._fail(
                clause,
                f"unknown interpretation operation {clause.operation!r}",
                code="qiec-interpretation",
            )
        selected.extend((id_, operation.id) for id_ in slots[slot])
    missing = tuple(
        f"{kind} {name!r}"
        for kind, name in slots
        if (kind, name) not in used and (kind, name) != removal
    )
    if missing:
        elaborator._fail(
            declaration,
            f"missing interpretation for {', '.join(missing)}",
            code="qiec-interpretation",
        )

    (judgment,) = presentation.judgments
    origin = elaborator._origin(declaration, ("proof_interpretations",), "computation")
    identity = InterpretationId.owned(
        origin.module,
        declaration_of(origin.structural_path),
        *origin.structural_path,
        declaration.name,
    )
    if opted_in and prefix is not None:
        application = slots.get(("rule", prefix.application), ())
        elimination = slots.get(("rule", prefix.elimination), ())
        if len(application) != 1 or len(elimination) != 1:
            elaborator._fail(
                declaration,
                "grounded pre_fold needs the exact ground rules",
                code="qiec-interpretation",
            )
        instance, handler = _prefold_installation(
            elaborator,
            declaration.options[0],
            prefix.instance,
            prefix.handler,
            origin.module,
        )
        interpretation = PrefixScopeInterpretationDecl(
            id=identity,
            presentation=presentation.id,
            operations=tuple(selected),
            application=application[0],
            elimination=elimination[0],
            prefix=prefix.prefix,
            instance=instance,
            handler=handler,
            initial=prefix.initial,
        )
    elif not declaration.options:
        interpretation = InterpretationDecl(
            id=identity, presentation=presentation.id, operations=tuple(selected)
        )
    else:
        if len(declaration.options) != 1:
            elaborator._fail(
                declaration,
                "a lexical interpretation admits at most one pre_fold rule",
                code="qiec-interpretation",
            )
        (option,) = declaration.options
        shape = option.value
        if (
            option.key != "pre_fold"
            or not isinstance(shape, OptionCall)
            or len(shape.args) != 3
            or not all(isinstance(argument, OptionName) for argument in shape.args)
        ):
            elaborator._fail(
                option,
                "expected pre_fold=rule(prefix, instance, handler)",
                code="qiec-interpretation",
            )
        prefix, instance_name, handler = (
            argument.value
            for argument in shape.args
            if isinstance(argument, OptionName)
        )
        choices = slots.get(("rule", shape.func), [])
        if len(choices) != 1:
            elaborator._fail(
                option,
                "pre_fold must name one lexical rule",
                code="qiec-interpretation",
            )
        instance, handler_id = _prefold_installation(
            elaborator, option, instance_name, handler, origin.module
        )
        interpretation = PrefoldInterpretationDecl(
            id=identity,
            presentation=presentation.id,
            operations=tuple(selected),
            rule=choices[0],
            prefix=prefix,
            instance=instance,
            handler=handler_id,
        )
    try:
        carrier = elaborator._lower_type(declaration.carrier, judgment.indices)
        (fold,) = prepare_closed_interpretation(
            elaborator.registry,
            presentation,
            interpretation,
            names={judgment.id: declaration.name},
            carriers={judgment.id: carrier},
            origin=origin,
        )
    except (KernelError, ValueError, dx.ValidationError) as error:
        elaborator._fail_kernel(declaration, error, fallback="qiec-interpretation")
    return fold, ClosedInterpretationBinding(
        presentation=presentation,
        interpretation=interpretation,
        computation=fold.id,
        carrier=carrier,
        effects=fold.type.effects,
        instances=tuple(
            instances[entry.instance] for entry in fold.type.effects.entries
        ),
    )
