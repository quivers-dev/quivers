"""Lower typed closed rule interpretations to ordinary QIEC proof folds."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec.checking import (
    ComputationSignature,
    KernelError,
    KernelRegistry,
    StaticScope,
)
from quivers.qiec.coverage import constructor_skolems
from quivers.qiec._structural_obligations import check_interpretation_laws
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.effects import EMPTY_ROW, ComputationType, EffectRow
from quivers.qiec.identifiers import (
    ComputationId,
    ConstructorId,
    EffectInstanceId,
    FamilyId,
    HandlerId,
    SourceOrigin,
    StaticScopeId,
)
from quivers.qiec.kinds import IndexBinder, Telescope
from quivers.qiec.module import NamedComputation, QiecModule, validate_module
from quivers.qiec.rules import (
    AxiomSlot,
    InterpretationDecl,
    JudgmentDecl,
    Rule,
    RulePresentation,
)
from quivers.qiec.substitution import instantiate_telescope, substitute_type
from quivers.qiec.terms import (
    Bind,
    Call,
    Case,
    CaseBranch,
    CaseMotive,
    Handle,
    Computation,
    LiteralValue,
    Local,
    Var,
)
from quivers.qiec.types import (
    BOOL,
    IndexConstructor,
    IndexLiteral,
    IndexTerm,
    IndexVariable,
    StaticArgument,
    TypeApplication,
    TypeExpr,
)
from quivers.qiec.names import (
    MEMBER_SEPARATOR,
    member_name,
    split_module,
    declaration_of,
)


class PrefoldInterpretationDecl(InterpretationDecl):
    """An interpretation with one explicitly scoped final lexical premise.

    The rule removes the named unary category prefix. The effect instance
    and handler identify the exact installation enclosing its child call.
    """

    rule: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    prefix: str
    instance: EffectInstanceId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    handler: HandlerId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class PrefixScopeInterpretationDecl(InterpretationDecl):
    """Bind one actual prefix producer and removal to typed scope.

    The application operation interprets its two premises in written order.
    The elimination branch folds its original proof under the named handler.

    Attributes
    ----------
    application, elimination
        The nominal producer and removal rules of this presentation.
    prefix
        The checked index constructor denoting the modal prefix.
    instance, handler
        The nominal installation enclosing exactly one child fold.
    initial : bool
        The fixed initializer of the existing Boolean handler parameter.
    """

    application: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    elimination: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    prefix: str
    instance: EffectInstanceId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    handler: HandlerId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    initial: bool


@dataclass(frozen=True)
class _RuleOperation:
    """A checked rule operation with its ordered premise and conclusion families.

    Parameters
    ----------
    premises
        The judgment family of each proof field, in constructor order.
    conclusion
        The judgment family the constructor proves.
    computation
        The checked computation acting on folded premises and value fields.
    folded_premises
        The number of leading premises folded before this operation.
        The remaining premise, if any, is passed as its original proof.
    """

    premises: tuple[FamilyId, ...]
    conclusion: FamilyId
    computation: ComputationSignature
    folded_premises: int


def bind_operands(
    operands: Sequence[tuple[Local, Computation]], body: Computation
) -> Computation:
    """Evaluate ordered operands once each before a typed operation.

    Parameters
    ----------
    operands
        Fresh result locals paired with their computations, in source order.
    body
        The operation using those results. Its locals are bound by the operands.

    Returns
    -------
    Computation
        The existing QIEC binds that sequence the operand effects.
    """
    for local, computation in reversed(operands):
        body = Bind(binder=local, first=computation, then=body)
    return body


def lower_closed_interpretation(
    module: QiecModule,
    presentation: RulePresentation,
    interpretation: InterpretationDecl,
    *,
    name: str,
    carriers: Mapping[FamilyId, TypeExpr],
) -> QiecModule:
    """Add a typed fold for each judgment family of a rule presentation.

    Each fold receives a checked proof and calls the corresponding rule
    operation after folding its premises in their declared order. No proof
    occurrence is reused across calls. Within a branch, the rule's rigid
    constructor indices specialize the recursive calls and their result
    carriers. Only the declared judgment indices can appear in the
    carrier of the resulting proof fold.

    Parameters
    ----------
    module
        The checked module containing the interpretation's operations and
        the presentation's proof-family declarations.
    presentation
        The unconditional rule presentation of the input proofs.
    interpretation
        One checked computation identity per rule or axiom slot.
    name
        The generated fold name prefix, followed by `__` and the family name.
    carriers
        One result type per judgment family, over that family's indices.

    Returns
    -------
    QiecModule
        The original module extended by checked, serializable computations.

    Raises
    ------
    KernelError
        If the signature, equation, context, or effect row falls outside this
        fold's contract, or the proof declarations and checked module disagree.
    """
    if isinstance(
        interpretation, (PrefoldInterpretationDecl, PrefixScopeInterpretationDecl)
    ):
        raise KernelError(
            "pre_fold requires an authored lexical interpretation",
            "qiec-interpretation",
        )
    registry = validate_module(module)
    generated = prepare_closed_interpretation(
        registry,
        presentation,
        interpretation,
        names={
            judgment.id: member_name(
                name, *split_module(judgment.name)[1].split(MEMBER_SEPARATOR)
            )
            for judgment in presentation.judgments
        },
        carriers=carriers,
        origin=SourceOrigin(
            module=module.module,
            structural_path=("proof_interpretations",),
            role="computation",
            source_protocol=module.source_protocol,
        ),
    )
    lowered = module.with_(computations=(*module.computations, *generated))
    validate_module(lowered)
    return lowered


def prepare_closed_interpretation(
    registry: KernelRegistry,
    presentation: RulePresentation,
    interpretation: InterpretationDecl,
    *,
    names: Mapping[FamilyId, str],
    carriers: Mapping[FamilyId, TypeExpr],
    origin: SourceOrigin,
) -> tuple[NamedComputation, ...]:
    """Lower a checked fold against signatures before surrounding bodies exist.

    Parameters
    ----------
    registry
        The kernel registry containing the proof constructors and operations.
    presentation
        The unconditional rule presentation of the input proofs.
    interpretation
        One checked computation identity per rule or axiom slot.
    names
        The computation name for each judgment family.
    carriers
        The result type for each judgment family, over its declared indices.
    origin
        The source declaration to which the generated computations belong.

    Returns
    -------
    tuple of NamedComputation
        The generated cases and ordered calls, awaiting module validation.

    Raises
    ------
    KernelError
        If the interpretation, declaration signatures, or effects do not
        support the closed fold.
    """
    families, constructors = presentation.declarations()
    sources = presentation.constructors_by_id
    if interpretation.presentation != presentation.id:
        raise KernelError(
            "a proof fold must interpret its own presentation", "qiec-interpretation"
        )
    if presentation.conditions or presentation.equations or interpretation.preserves:
        raise KernelError(
            "closed proof folds require an unconditional presentation without equations",
            "qiec-interpretation",
        )
    if any(
        premise.hypotheses for rule in presentation.rules for premise in rule.premises
    ):
        raise KernelError(
            "closed proof folds cannot interpret a premise under hypotheses",
            "qiec-interpretation",
        )
    if any(registry.families.get(family.id) != family for family in families) or any(
        registry.constructors.get(constructor.id) != constructor
        for constructor in constructors
    ):
        raise KernelError(
            "a proof fold needs the presentation's checked proof declarations",
            "qiec-interpretation",
        )
    declared = {family.id for family in families}
    if set(names) != declared or len(set(names.values())) != len(declared):
        raise KernelError(
            "a proof fold needs a distinct name for every judgment family",
            "qiec-interpretation",
        )
    if set(carriers) != declared:
        raise KernelError(
            "a proof fold needs one result type per judgment family",
            "qiec-interpretation",
        )
    judgments = presentation.judgments_by_id
    for family in families:
        scope = StaticScope().extend(
            judgments[family.id].indices, subject="proof interpretation carrier"
        )
        registry.validate_type(carriers[family.id], scope)
    prefix = (
        interpretation
        if isinstance(interpretation, PrefixScopeInterpretationDecl)
        else None
    )
    selected = dict(interpretation.operations)
    ordinary = set(sources) - ({prefix.elimination} if prefix is not None else set())
    if set(selected) != ordinary or len(selected) != len(interpretation.operations):
        raise KernelError(
            "a proof fold needs exactly one declared operation per constructor",
            "qiec-interpretation",
        )
    scoped_rule = None
    scoped_arity = None
    if isinstance(interpretation, PrefoldInterpretationDecl):
        source = sources.get(interpretation.rule)
        if isinstance(source, Rule):
            scoped_arity = _prefold_arity(source, interpretation.prefix)
        if (
            len(families) != 1
            or families[0].name != member_name(presentation.name, "SpanProof")
            or scoped_arity is None
        ):
            raise KernelError(
                "pre_fold requires a unary lexical rule or a contiguous binary lexical "
                "rule removing the named category prefix from its final premise",
                "qiec-interpretation",
            )
        scoped_rule = interpretation.rule

    operations = {
        identity: _check_operation(
            source,
            registry.computation(selected[identity]),
            judgments,
            carriers,
            registry,
            folded_premises=scoped_arity if identity == scoped_rule else None,
        )
        for identity, source in sources.items()
        if identity in ordinary
    }
    check_interpretation_laws(
        f"the interpretation {', '.join(map(repr, names.values()))}",
        presentation,
        {identity: registry.computation(selected[identity]) for identity in operations},
        sources,
        judgments,
        carriers,
    )
    rows = _fold_rows(carriers, operations)
    if prefix is not None:
        _check_prefix_scope(prefix, presentation, carriers, rows, operations)
    signatures = {
        family.id: _fold_signature(
            origin.module,
            names[family.id],
            family,
            judgments[family.id].indices,
            carriers[family.id],
            rows[family.id],
        )
        for family in families
    }
    return tuple(
        _fold(
            origin,
            family,
            signatures,
            operations,
            registry.constructors,
            CaseMotive(
                indices=judgments[family.id].indices, result_type=carriers[family.id]
            ),
            prefix,
        )
        for family in families
    )


def _plain_category_index(term: IndexTerm) -> bool:
    """Check the closed index forms of a plain grounded category.

    Parameters
    ----------
    term : IndexTerm
        The index beneath a modal category constructor.

    Returns
    -------
    bool
        Whether it uses only closed atoms and ordinary category constructors.
    """
    if isinstance(term, IndexLiteral):
        return True
    if not isinstance(term, IndexConstructor):
        return False
    return not term.arguments or (
        term.name in {"fwd_slash", "bwd_slash", "product"}
        and all(_plain_category_index(argument) for argument in term.arguments)
    )


def _modal_map_rules(
    presentation: RulePresentation, prefix: str
) -> tuple[ConstructorId, ...]:
    """Find ground equal-span rules mapping payloads beneath the same prefix.

    Parameters
    ----------
    presentation : RulePresentation
        The nominal checked rule family.
    prefix : str
        Its selected modal category constructor.

    Returns
    -------
    tuple of ConstructorId
        The existing unary proof constructors interpreting pure maps.
    """
    maps = []
    for rule in presentation.rules:
        if len(rule.premises) != 1:
            continue
        before, after = rule.premises[0].judgment, rule.conclusion
        if (
            before.family != after.family
            or len(before.arguments) != 3
            or len(after.arguments) != 3
            or before.arguments[:2] != after.arguments[:2]
        ):
            continue
        if all(
            isinstance(category, IndexConstructor)
            and category.name == prefix
            and len(category.arguments) == 1
            and _plain_category_index(category.arguments[0])
            for category in (before.arguments[2], after.arguments[2])
        ):
            maps.append(rule.id)
    return tuple(maps)


def _check_prefix_scope(
    scope: PrefixScopeInterpretationDecl,
    presentation: RulePresentation,
    carriers: Mapping[FamilyId, TypeExpr],
    rows: Mapping[FamilyId, EffectRow],
    operations: Mapping[ConstructorId, _RuleOperation],
) -> None:
    """Verify a finite forward application and its exact unary removal.

    Parameters
    ----------
    scope
        The two ground constructors and the named handler installation.
    presentation
        The ordinary indexed proof presentation.
    carriers, rows
        The exact checked result carriers and recursive effect rows.
    operations
        The actual named operations assigned to ordinary rules.

    Raises
    ------
    KernelError
        If the two rules, action, or effect row differ from the admitted scope.
    """
    sources = presentation.constructors_by_id
    application = sources.get(scope.application)
    elimination = sources.get(scope.elimination)
    if (
        len(presentation.judgments) != 1
        or not isinstance(application, Rule)
        or not isinstance(elimination, Rule)
        or _prefold_arity(elimination, scope.prefix) != 0
        or len(application.premises) != 2
        or application.values
    ):
        raise KernelError(
            "prefix scope needs one forward application and unary removal",
            "qiec-interpretation",
        )
    family = presentation.judgments[0].id
    left, right = (premise.judgment for premise in application.premises)
    parent = application.conclusion
    inner = elimination.premises[0].judgment
    if any(
        len(item.arguments) != 3 or item.family != family
        for item in (left, right, parent, inner)
    ):
        raise KernelError(
            "prefix scope needs one indexed span family", "qiec-interpretation"
        )
    first, second, result = (item.arguments[2] for item in (left, right, parent))
    if (
        result != inner.arguments[2]
        or left.arguments[0] != parent.arguments[0]
        or left.arguments[1] != right.arguments[0]
        or right.arguments[1] != parent.arguments[1]
        or not isinstance(first, IndexConstructor)
        or not isinstance(second, IndexConstructor)
        or not isinstance(result, IndexConstructor)
        or any(
            item.name != scope.prefix or len(item.arguments) != 1
            for item in (first, second, result)
        )
    ):
        raise KernelError(
            "prefix scope must consume the same ordered lexical categories",
            "qiec-interpretation",
        )
    (function,) = first.arguments
    if (
        not isinstance(function, IndexConstructor)
        or function.name != "fwd_slash"
        or function.arguments != (result.arguments[0], second.arguments[0])
    ):
        raise KernelError(
            "prefix scope needs the exact forward application", "qiec-interpretation"
        )
    operation = operations[scope.application].computation
    if any(
        operations[router].computation.telescope
        or operations[router].computation.effects != EMPTY_ROW
        for router in _modal_map_rules(presentation, scope.prefix)
    ):
        raise KernelError(
            "a grounded modal map needs a monomorphic pure action",
            "qiec-interpretation",
        )
    if (
        carriers[family] != BOOL
        or operation.telescope
        or operation.effects.entries
        or not rows[family].contains(scope.instance)
    ):
        raise KernelError(
            "prefix scope needs a pure Boolean application and an active named effect",
            "qiec-interpretation",
        )


def _prefold_arity(rule: Rule, prefix: str) -> int | None:
    """Recognize a lexical prefix removal after zero or one ordinary premises.

    Parameters
    ----------
    rule : Rule
        The checked lexical rule.
    prefix : str
        The category constructor the rule removes from its last premise.

    Returns
    -------
    int or None
        The number of leading premises to fold, or None for a different
        rule shape.
    """
    if len(rule.premises) not in (1, 2) or rule.values:
        return None
    parent = rule.conclusion
    child = rule.premises[-1].judgment
    if (
        child.family != parent.family
        or len(child.arguments) != len(parent.arguments)
        or len(child.arguments) not in (3, 4)
    ):
        return None
    category = child.arguments[2]
    if (
        not isinstance(category, IndexConstructor)
        or category.name != prefix
        or category.arguments != (parent.arguments[2],)
        or child.arguments[3:] != parent.arguments[3:]
    ):
        return None
    if len(rule.premises) == 1:
        return 0 if child.arguments[:2] == parent.arguments[:2] else None
    left = rule.premises[0].judgment
    if (
        left.family != parent.family
        or len(left.arguments) != len(parent.arguments)
        or left.arguments[:2] != (parent.arguments[0], child.arguments[0])
        or child.arguments[1] != parent.arguments[1]
    ):
        return None
    return 1


def _carrier_at(
    carrier: TypeExpr, indices: Telescope, arguments: tuple[StaticArgument, ...]
) -> TypeExpr:
    """Instantiate a result carrier at one judgment's indices.

    Parameters
    ----------
    carrier, indices
        The carrier type and the binders it abstracts.
    arguments
        The checked static arguments supplied to those binders.

    Returns
    -------
    TypeExpr
        The result type at this instance of the judgment.
    """
    return substitute_type(carrier, instantiate_telescope(indices, arguments))


def constructor_arguments(
    telescope: Telescope, constructor: Rule | AxiomSlot
) -> tuple[IndexVariable, ...]:
    """Bind an operation's static parameters to a constructor's telescope.

    An operation that reads the indices of a constructor takes its whole
    telescope, in the declared order and at the declared sorts. Its own
    names for the binders carry no meaning.

    Parameters
    ----------
    telescope
        The operation's binders that stand for the constructor's.
    constructor
        The rule or axiom slot being interpreted.

    Returns
    -------
    tuple[IndexVariable, ...]
        The constructor's binders as the arguments of those binders.

    Raises
    ------
    TypeError, ValueError
        If the constructor binds something other than indices, or the two
        telescopes differ in length or in a sort.
    """
    arguments = tuple(
        IndexVariable(name=binder.name, sort=binder.sort)
        for binder in constructor.telescope
        if isinstance(binder, IndexBinder)
    )
    if len(arguments) != len(constructor.telescope):
        raise TypeError("an operation reads the index binders of a constructor only")
    instantiate_telescope(telescope, arguments)
    return arguments


def _check_operation(
    source: Rule | AxiomSlot,
    signature: ComputationSignature,
    judgments: Mapping[FamilyId, JudgmentDecl],
    carriers: Mapping[FamilyId, TypeExpr],
    registry: KernelRegistry,
    *,
    folded_premises: int | None = None,
) -> _RuleOperation:
    """Check ordinary parameters, result and effect row against a rule.

    Parameters
    ----------
    source
        The rule or axiom slot being interpreted.
    signature
        The checked operation selected for this constructor.
    judgments
        The declaration of each judgment family, including its index binders.
    carriers
        The carrier types abstracted over those binders.
    registry
        The kernel declarations needed to validate instance references.
    folded_premises
        The number of interpreted leading premises, or None for all of them.

    Returns
    -------
    _RuleOperation
        The typed operation and its premise and conclusion families.

    Raises
    ------
    KernelError
        If the operation has the wrong parameters, result, or effect row.
    """
    premises = (
        tuple(premise.judgment for premise in source.premises)
        if isinstance(source, Rule)
        else ()
    )
    conclusion = source.conclusion if isinstance(source, Rule) else source.judgment
    error = f"operation {signature.name!r} does not match the closed interpretation of {source.name!r}"
    try:
        arguments = (
            constructor_arguments(signature.telescope, source)
            if signature.telescope
            else ()
        )
        substitution = instantiate_telescope(signature.telescope, arguments)
    except (KernelError, TypeError, ValueError) as exc:
        raise KernelError(error, "qiec-call") from exc
    arity = len(premises) if folded_premises is None else folded_premises
    fields = (
        source.values
        if folded_premises is None
        else registry.constructors[source.id].fields[arity:]
    )
    expected = (
        *(
            _carrier_at(carriers[p.family], judgments[p.family].indices, p.arguments)
            for p in premises[:arity]
        ),
        *(value.type for value in fields),
    )
    if (
        signature.effects.tail is not None
        or tuple(substitute_type(type_, substitution) for type_ in signature.parameters)
        != expected
        or substitute_type(signature.result, substitution)
        != _carrier_at(
            carriers[conclusion.family],
            judgments[conclusion.family].indices,
            conclusion.arguments,
        )
    ):
        raise KernelError(error, "qiec-call")
    for entry in signature.effects.entries:
        registry.validate_static(entry.effect, StaticScope())
    return _RuleOperation(
        tuple(p.family for p in premises), conclusion.family, signature, arity
    )


def _fold_rows(
    carriers: Mapping[FamilyId, TypeExpr],
    operations: Mapping[ConstructorId, _RuleOperation],
) -> dict[FamilyId, EffectRow]:
    """Compute the least closed effect rows for mutually recursive folds.

    Parameters
    ----------
    carriers
        The judgment families and their result types.
    operations
        The typed operations by proof constructor.

    Returns
    -------
    dict of FamilyId to EffectRow
        The union of the rule rows each fold can reach.
    """
    direct = {family: EffectRow() for family in carriers}
    children: dict[FamilyId, set[FamilyId]] = {family: set() for family in carriers}
    for operation in operations.values():
        family = operation.conclusion
        direct[family] = direct[family].union(operation.computation.effects)
        children[family].update(operation.premises[: operation.folded_premises])
    rows = {}
    for family in carriers:
        seen: set[FamilyId] = set()
        pending = [family]
        row = EffectRow()
        while pending:
            current = pending.pop()
            if current not in seen:
                seen.add(current)
                row = row.union(direct[current])
                pending.extend(children[current])
        rows[family] = row
    return rows


def _fold_signature(
    module: str,
    name: str,
    family: FamilyDecl,
    indices: Telescope,
    output: TypeExpr,
    effects: EffectRow,
) -> ComputationSignature:
    """Give the fold an ordinary function signature over all proof indices.

    Parameters
    ----------
    module, name
        The module and the generated fold's name.
    family
        The indexed family of proofs.
    indices
        The original judgment index names as used in the result carrier.
    output, effects
        The result type over the proof indices and the reachable effect row.

    Returns
    -------
    ComputationSignature
        The signature of a fold over a single proof.
    """
    assert all(isinstance(index, IndexBinder) for index in family.indices)
    occupied = {index.name for index in indices}
    telescope = []
    for position, index in enumerate(family.indices):
        binder_name = f"i{position}"
        while binder_name in occupied:
            binder_name = f"_{binder_name}"
        occupied.add(binder_name)
        telescope.append(index.with_(name=binder_name, refinable=False))
    proof = TypeApplication(
        constructor=family.type_constructor,
        arguments=tuple(
            IndexVariable(name=index.name, sort=index.sort) for index in telescope
        ),
    )
    return ComputationSignature(
        id=ComputationId.owned(module, name, "computation", name),
        name=name,
        telescope=tuple(telescope),
        parameters=(proof,),
        result=_carrier_at(output, indices, proof.arguments),
        effects=effects,
    )


def _fold(
    declaration: SourceOrigin,
    family: FamilyDecl,
    signatures: Mapping[FamilyId, ComputationSignature],
    operations: Mapping[ConstructorId, _RuleOperation],
    constructors: Mapping[ConstructorId, ConstructorDecl],
    motive: CaseMotive,
    prefix: PrefixScopeInterpretationDecl | None,
) -> NamedComputation:
    """Build the indexed case analysis of a checked proof.

    Parameters
    ----------
    declaration, family
        The declaration of the interpretation and the proof family consumed.
    signatures, operations, constructors
        The folds, checked interpretations, and proof constructors in scope.
    motive
        The result carrier over the original judgment's abstract indices.
    prefix
        The checked unary reflection, if this interpretation has one.

    Returns
    -------
    NamedComputation
        The ordinary kernel case analysis for one family.
    """
    signature = signatures[family.id]
    proof = Local(name="proof", type=signature.parameters[0])
    origin = declaration.with_(
        structural_path=(*declaration.structural_path, signature.name)
    )
    return NamedComputation(
        id=signature.id,
        name=signature.name,
        telescope=signature.telescope,
        parameters=(proof,),
        type=ComputationType(effects=signature.effects, result=signature.result),
        body=Case(
            scrutinee=Var(local=proof),
            motive=motive,
            branches=tuple(
                _fold_branch(
                    constructors[id],
                    operations.get(id),
                    signatures,
                    origin,
                    prefix if prefix is not None and prefix.elimination == id else None,
                )
                for id in family.constructors
            ),
        ),
        origin=origin,
    )


def _fold_branch(
    constructor: ConstructorDecl,
    operation: _RuleOperation | None,
    signatures: Mapping[FamilyId, ComputationSignature],
    origin: SourceOrigin,
    prefix: PrefixScopeInterpretationDecl | None,
) -> CaseBranch:
    """Bind each folded premise before calling the constructor's operation.

    Parameters
    ----------
    constructor, operation
        The proof constructor and its checked interpretation.
    signatures
        One fold signature per premise family.
    origin
        The containing computation's source identity.
    prefix
        A checked scope for this branch, when there is no ordinary operation.

    Returns
    -------
    CaseBranch
        The branch with canonical rigid constructor indices and ordered calls.
    """
    path = (*origin.structural_path, "branch", constructor.name)
    scope = StaticScopeId.owned(origin.module, declaration_of(path), path)
    skolems = constructor_skolems(constructor, scope)
    substitution = instantiate_telescope(constructor.telescope, skolems)
    fields = tuple(
        Local(name=field.name, type=substitute_type(field.type, substitution))
        for field in constructor.fields
    )
    if prefix is not None:
        (child,) = fields
        assert isinstance(child.type, TypeApplication)
        signature = signatures[constructor.family]
        body = Handle(
            instance=prefix.instance,
            handler=prefix.handler,
            arguments=(LiteralValue(type=BOOL, value=prefix.initial),),
            computation=Call(
                callee=signature.id,
                name=signature.name,
                static_arguments=child.type.arguments,
                arguments=(Var(local=child),),
                result_type=BOOL,
                effects=signature.effects,
                origin=origin.with_(structural_path=(*path, "premise", 0), role="call"),
            ),
        )
        return CaseBranch(
            constructor=constructor.id,
            static_arguments=skolems,
            fields=fields,
            body=body,
            scope=scope,
        )
    assert operation is not None
    arity = operation.folded_premises
    children = []
    for index, (family, child) in enumerate(
        zip(operation.premises[:arity], fields[:arity], strict=True)
    ):
        signature = signatures[family]
        assert isinstance(child.type, TypeApplication)
        result = _carrier_at(
            signature.result, signature.telescope, child.type.arguments
        )
        folded = Local(name=f"folded_premise{index}", type=result)
        children.append(
            (
                folded,
                Call(
                    callee=signature.id,
                    name=signature.name,
                    static_arguments=child.type.arguments,
                    arguments=(Var(local=child),),
                    result_type=result,
                    effects=signature.effects,
                    origin=origin.with_(
                        structural_path=(*path, "premise", index), role="call"
                    ),
                ),
            )
        )
    signature = operation.computation
    static = skolems if signature.telescope else ()
    body: Computation = Call(
        callee=signature.id,
        name=signature.name,
        static_arguments=static,
        arguments=tuple(
            Var(local=value)
            for value in (*(local for local, _ in children), *fields[arity:])
        ),
        result_type=_carrier_at(signature.result, signature.telescope, static),
        effects=signature.effects,
        origin=origin.with_(structural_path=(*path, "operation"), role="call"),
    )
    return CaseBranch(
        constructor=constructor.id,
        static_arguments=skolems,
        fields=fields,
        body=bind_operands(children, body),
        scope=scope,
    )
