"""Elaborate checked index maps and typed lexical proof interpretations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    LetExprCall,
    LetExprVar,
    OptionName,
    QiecIndexMapDecl,
    QiecInterpretationDecl,
)
from quivers.dsl._row_elaboration import match_static
from quivers.qiec._proof_interpretation import (
    _carrier_at,
    constructor_arguments,
    prepare_closed_interpretation,
)
from quivers.qiec.checking import ComputationSignature, KernelError
from quivers.qiec.contracts import InterpretationId
from quivers.qiec.effects import ComputationType
from quivers.qiec._reindexed_deduction_proofs import ReindexedDeductionProofs
from quivers.qiec._structural_obligations import check_index_map_laws
from quivers.qiec.identifiers import ComputationId, ConstructorId
from quivers.qiec.index_maps import IndexMap, IndexMapClause
from quivers.qiec.kinds import IndexBinder, UserIndexSort
from quivers.qiec.module import NamedComputation
from quivers.qiec.names import member_name, declaration_of
from quivers.qiec.phrases import mention_name, mention_static, mention_telescope, phrase
from quivers.qiec.rules import (
    AxiomSlot,
    Ground,
    InterpretationDecl,
    Rule,
    RuleError,
    RulePresentation,
)
from quivers.qiec.substitution import (
    instantiate_telescope,
    substitute_row,
    substitute_type,
)
from quivers.qiec.terms import Call, Local, Var
from quivers.qiec.types import (
    IndexConstructor,
    IndexLiteral,
    IndexProduct,
    IndexSum,
    IndexVariable,
    FunctionType,
    RecordType,
    ShapeIndex,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    TypeRow,
    TypeVariable,
    VariantType,
    index_sort,
)

if TYPE_CHECKING:
    from quivers.dsl.deduction_elaboration import _System
    from quivers.dsl.qiec_lowering import _Elaborator


REINDEX_CODE = "qiec-reindexed-proof"
_PROOFS = frozenset({"parse_proofs", "parse_normalized_proofs"})


@dataclass(frozen=True)
class ReindexedSource:
    """The checked declarations used by one reindexed interpretation."""

    mapping: IndexMap
    presentation: RulePresentation
    entry_names: tuple[str, ...]
    entry_categories: tuple[Ground, ...]
    slots: dict[tuple[str, str], tuple[ConstructorId, ...]]
    schemas: dict[str, tuple[ConstructorId, ...]]
    mapped_name: str | None


def proof_selector(call: LetExprCall) -> LetExprVar | None:
    """Read the optional interpretation in a weighted proof query."""
    if call.func in _PROOFS and len(call.args) > 3:
        selector = call.args[3]
        if isinstance(selector, LetExprVar):
            return selector
    return None


def declares_reindexing(declaration: QiecInterpretationDecl) -> bool:
    """Determine whether the interpretation uses the reindexing options."""
    return any(option.key in {"reindex", "mapped"} for option in declaration.options)


def declare_index_maps(elaborator: _Elaborator) -> dict[str, IndexMap]:
    """Check every map after the generated proof sorts are in scope."""
    maps: dict[str, IndexMap] = {}
    lexical_sorts = {
        sort
        for presentation in elaborator._lexical_proofs.values()
        for sort in presentation.index_sorts
    }
    for declaration in elaborator.source.syntax.statements:
        if not isinstance(declaration, QiecIndexMapDecl):
            continue
        if declaration.name in maps:
            elaborator._fail(
                declaration,
                f"duplicate index map {declaration.name!r}",
                code=REINDEX_CODE,
            )
        source = elaborator._lower_sort(declaration.source)
        target = elaborator._lower_sort(declaration.target)
        if not isinstance(source, UserIndexSort) or not isinstance(
            target, UserIndexSort
        ):
            elaborator._fail(
                declaration,
                "index maps require two closed constructor sorts",
                code=REINDEX_CODE,
            )
        clauses = []
        for clause in declaration.clauses:
            try:
                arity = source.constructor_arity(clause.constructor)
            except ValueError as error:
                elaborator._fail_kernel(clause, error, fallback=REINDEX_CODE)
            if (
                len(set(clause.parameters)) != len(clause.parameters)
                or len(clause.parameters) != arity
            ):
                elaborator._fail(
                    clause,
                    f"{clause.constructor!r} needs {arity} distinct image binders",
                    code=REINDEX_CODE,
                )
            scope = tuple(
                IndexBinder(name=name, sort=target if field == source else field)
                for name, field in zip(
                    clause.parameters,
                    source.argument_sorts(clause.constructor, arity),
                    strict=True,
                )
            )
            clauses.append(
                IndexMapClause(
                    constructor=clause.constructor,
                    parameters=clause.parameters,
                    body=elaborator._lower_index(clause.body, target, scope),
                )
            )
        try:
            maps[declaration.name] = IndexMap(
                source=source,
                target=target,
                clauses=tuple(clauses),
                total=source not in lexical_sorts,
            )
        except (ValueError, dx.ValidationError) as error:
            elaborator._fail_kernel(declaration, error, fallback=REINDEX_CODE)
    return maps


def declare_reindexed_source(
    elaborator: _Elaborator,
    system: _System,
    declaration: QiecInterpretationDecl,
    maps: dict[str, IndexMap],
) -> ReindexedSource:
    """Register the companion proof family before checking computation signatures."""
    options: dict[str, str] = {}
    for option in declaration.options:
        if (
            option.key not in {"reindex", "mapped"}
            or option.key in options
            or not isinstance(option.value, OptionName)
        ):
            elaborator._fail(
                option,
                "expected reindex=MAP and, optionally, mapped=NAME",
                code=REINDEX_CODE,
            )
        options[option.key] = option.value.value
    map_name = options.get("reindex")
    if map_name is None:
        elaborator._fail(
            declaration,
            "mapped=NAME requires reindex=MAP",
            code=REINDEX_CODE,
        )
    mapping = maps.get(map_name)
    if mapping is None:
        elaborator._fail(
            declaration, f"unknown index map {map_name!r}", code=REINDEX_CODE
        )
    aliases = tuple(entry.entry_name for entry in system.entries)
    entries = tuple(
        entry.category_ground
        for entry in system.entries
        if entry.category_ground is not None
    )
    if not aliases or not all(aliases) or len(entries) != len(aliases):
        elaborator._fail(
            declaration,
            "a reindexed interpretation requires fixed lexical entries named with #[entry=NAME]",
            code=REINDEX_CODE,
        )
    names = tuple(f"entry_{index}" for index in range(len(aliases)))
    presented = system.presentation_cell[0]
    assert presented is not None
    try:
        check_index_map_laws(
            f"the index map {map_name!r}", presented.presentation, mapping
        )
        specialized, reindexed = ReindexedDeductionProofs.prepare(
            presented.presentation, mapping, names, entries, declaration.name
        )
        presentation = reindexed.presentation
        families, constructors = presentation.declarations()
        for family in families:
            if family.name in elaborator.families:
                raise RuleError(
                    f"generated proof family {family.name!r} already exists"
                )
            elaborator.registry.register_family(family)
            elaborator.families[family.name] = family
        for constructor in constructors:
            if constructor.name in elaborator.constructors:
                raise RuleError(
                    f"generated proof constructor {constructor.name!r} already exists"
                )
            elaborator.registry.register_constructor(constructor)
            elaborator.constructors[constructor.name] = constructor
    except (KernelError, ValueError, dx.ValidationError) as error:
        elaborator._fail_kernel(declaration, error, fallback=REINDEX_CODE)
    slots: dict[tuple[str, str], list[ConstructorId]] = {}
    schemas: dict[str, list[ConstructorId]] = {}
    for rule in presented.rules:
        identity = reindexed.constructors[rule.rule.id]
        slots.setdefault(("rule", rule.source.name), []).append(identity)
        if rule.source.schema is not None:
            schemas.setdefault(rule.source.schema, []).append(identity)
    for alias, name in zip(aliases, names, strict=True):
        identity = specialized.specializations[name][1]
        alias = alias.partition("$")[0]
        slots.setdefault(("axiom", alias), []).append(reindexed.constructors[identity])
    return ReindexedSource(
        mapping,
        presentation,
        names,
        entries,
        {key: tuple(ids) for key, ids in slots.items()},
        {key: tuple(ids) for key, ids in schemas.items()},
        options.get("mapped"),
    )


def _match(
    pattern: StaticArgument,
    actual: StaticArgument,
    binders: frozenset[str],
    solved: dict[str, StaticArgument],
) -> bool:
    """Infer operation parameters from the expected indexed proof carriers."""
    if (
        isinstance(pattern, IndexVariable)
        and pattern.identity is None
        and pattern.name in binders
    ):
        if not isinstance(
            actual,
            (
                IndexVariable,
                IndexConstructor,
                IndexLiteral,
                IndexSum,
                IndexProduct,
                ShapeIndex,
            ),
        ):
            return False
        return (
            index_sort(actual) == pattern.sort
            and solved.setdefault(pattern.name, actual) == actual
        )
    if isinstance(pattern, IndexConstructor):
        return (
            isinstance(actual, IndexConstructor)
            and pattern.sort == actual.sort
            and pattern.name == actual.name
            and all(
                _match(left, right, binders, solved)
                for left, right in zip(pattern.arguments, actual.arguments, strict=True)
            )
        )
    if isinstance(pattern, TypeApplication):
        return (
            isinstance(actual, TypeApplication)
            and pattern.constructor == actual.constructor
            and all(
                _match(left, right, binders, solved)
                for left, right in zip(pattern.arguments, actual.arguments, strict=True)
            )
        )
    structural = (
        FunctionType,
        RecordType,
        VariantType,
        TypeRow,
        TypeVariable,
        TypeApplication,
    )
    if isinstance(pattern, structural) and isinstance(actual, structural):
        return match_static(pattern, actual, binders, solved)
    return pattern == actual


def _static_arguments(
    operation: ComputationSignature,
    constructor: Rule | AxiomSlot,
    solved: dict[str, StaticArgument],
) -> tuple[StaticArgument, ...]:
    """Complete the static arguments that an operation's types determine.

    An operation with a binder that its types leave open reads the
    constructor's indices, so its telescope begins with the constructor's
    whole telescope, as in an interpretation without reindexing
    (`constructor_arguments`). The types determine every binder after it.

    Parameters
    ----------
    operation : ComputationSignature
        The operation assigned to the constructor.
    constructor : Rule | AxiomSlot
        The rule or lexical entry of the companion presentation.
    solved : dict[str, StaticArgument]
        The arguments the parameter and result types determine, by binder.

    Returns
    -------
    tuple[StaticArgument, ...]
        One argument per binder of the operation, in order.

    Raises
    ------
    KernelError
        If the operation leaves a binder open and its telescope does not
        begin with the constructor's, the types give one of those binders
        another index than the constructor does, or a later binder is open.
    """
    telescope = operation.telescope
    unsolved = [binder.name for binder in telescope if binder.name not in solved]
    if not unsolved:
        return tuple(solved[binder.name] for binder in telescope)
    size = len(constructor.telescope)
    refused = (
        "operation ",
        mention_name(operation.name, quoted=True),
        " does not match the indexed interpretation of ",
        mention_name(constructor.name, quoted=True),
        ": ",
    )
    telescopes = (
        "its telescope ",
        mention_telescope(telescope),
        " and the constructor's telescope ",
        mention_telescope(constructor.telescope),
    )
    opened = ", ".join(repr(name) for name in unsolved)
    try:
        read = constructor_arguments(telescope[:size], constructor)
    except (TypeError, ValueError) as error:
        raise KernelError(
            phrase(
                *refused,
                f"its types do not determine {opened}, and an operation that reads "
                "the constructor's indices begins with all of its binders, in order "
                "and at their sorts; ",
                *telescopes,
                " differ",
            ),
            "qiec-interpretation",
        ) from error
    for binder, argument in zip(telescope, read, strict=False):
        determined = solved.get(binder.name, argument)
        if determined != argument:
            raise KernelError(
                phrase(
                    *refused,
                    f"its types make {binder.name!r} the index ",
                    mention_static(determined),
                    ", and the constructor's binder at that position is ",
                    mention_static(argument),
                    "; ",
                    *telescopes,
                    " differ in order",
                ),
                "qiec-interpretation",
            )
    for binder in telescope[size:]:
        if binder.name not in solved:
            raise KernelError(
                phrase(
                    *refused,
                    f"neither its types nor the constructor's indices determine "
                    f"{binder.name!r}; ",
                    *telescopes,
                    " leave it open",
                ),
                "qiec-interpretation",
            )
    return *read, *(solved[binder.name] for binder in telescope[size:])


def _adapter(
    elaborator: _Elaborator,
    declaration: QiecInterpretationDecl,
    presentation: RulePresentation,
    constructor: Rule | AxiomSlot,
    operation: ComputationSignature,
    carrier: TypeExpr,
) -> NamedComputation:
    """Generate a checked call at the indices supplied by this proof constructor."""
    (judgment,) = presentation.judgments
    premises = (
        tuple(premise.judgment for premise in constructor.premises)
        if isinstance(constructor, Rule)
        else ()
    )
    conclusion = (
        constructor.conclusion
        if isinstance(constructor, Rule)
        else constructor.judgment
    )
    parameters = (
        *(
            _carrier_at(carrier, judgment.indices, premise.arguments)
            for premise in premises
        ),
        *(field.type for field in constructor.values),
    )
    result = _carrier_at(carrier, judgment.indices, conclusion.arguments)
    expected = (
        ()
        if isinstance(constructor, AxiomSlot) and not operation.parameters
        else parameters
    )
    names = frozenset(binder.name for binder in operation.telescope)
    solved: dict[str, StaticArgument] = {}
    if (
        len(operation.parameters) != len(expected)
        or not all(
            _match(formal, actual, names, solved)
            for formal, actual in zip(operation.parameters, expected, strict=True)
        )
        or not _match(operation.result, result, names, solved)
    ):
        raise KernelError(
            f"operation {operation.name!r} does not match the indexed interpretation of {constructor.name!r}",
            "qiec-interpretation",
        )
    arguments = _static_arguments(operation, constructor, solved)
    substitution = instantiate_telescope(operation.telescope, arguments)
    effects = substitute_row(operation.effects, substitution)
    origin = elaborator._origin(
        declaration,
        ("proof_interpretations", "reindexed", constructor.name),
        "computation",
    )
    adapter_name = member_name(declaration.name, f"operation_{constructor.id.digest}")
    telescope = constructor.telescope
    taken = {binder.name for binder in telescope}
    locals_ = []
    for index, type_ in enumerate(parameters):
        name = f"argument_{index}"
        while name in taken:
            name = f"_{name}"
        taken.add(name)
        locals_.append(Local(name=name, type=type_))
    adapter = NamedComputation(
        id=ComputationId.owned(
            origin.module,
            declaration.name,
            "reindexed",
            declaration.name,
            constructor.id,
        ),
        name=adapter_name,
        telescope=telescope,
        parameters=tuple(locals_),
        type=ComputationType(result=result, effects=effects),
        origin=origin,
        body=Call(
            callee=operation.id,
            name=operation.name,
            static_arguments=arguments,
            arguments=tuple(Var(local=local) for local in locals_[: len(expected)]),
            result_type=substitute_type(operation.result, substitution),
            effects=effects,
            origin=origin,
        ),
    )
    elaborator.registry.register_computation(
        ComputationSignature(
            id=adapter.id,
            name=adapter.name,
            telescope=telescope,
            parameters=parameters,
            result=result,
            effects=effects,
        )
    )
    return adapter


def lower_reindexed_interpretation(
    elaborator: _Elaborator,
    declaration: QiecInterpretationDecl,
    source: ReindexedSource,
) -> tuple[NamedComputation, ...]:
    """Type-check all of the operations and build the existing QIEC fold."""
    presentation = source.presentation
    (judgment,) = presentation.judgments
    origin = elaborator._origin(declaration, ("proof_interpretations",), "computation")
    aliases = {
        f"x{position}": IndexVariable(name=binder.name, sort=binder.sort)
        for position, binder in enumerate(judgment.indices)
        if isinstance(binder, IndexBinder)
    }
    if source.mapped_name is not None:
        binder = judgment.indices[-1]
        assert isinstance(binder, IndexBinder)
        image = IndexVariable(name=binder.name, sort=binder.sort)
        if aliases.get(source.mapped_name, image) != image or any(
            index.name == source.mapped_name for index in judgment.indices[:-1]
        ):
            elaborator._fail(
                declaration,
                f"mapped name {source.mapped_name!r} already names a source proof index",
                code=REINDEX_CODE,
            )
        aliases[source.mapped_name] = image
    carrier = elaborator._lower_type(
        declaration.carrier, judgment.indices, static_bindings=aliases
    )
    seen: set[tuple[str, str]] = set()
    assigned: set[ConstructorId] = set()
    overrides = {
        identity
        for clause in declaration.clauses
        for identity in source.slots.get(
            (clause.constructor_kind, clause.constructor), ()
        )
    }
    operations: list[tuple[ConstructorId, ComputationId]] = []
    adapters = []
    for clause in declaration.clauses:
        slot = clause.constructor_kind, clause.constructor
        identities = source.slots.get(slot)
        schema = (
            source.schemas.get(clause.constructor)
            if clause.constructor_kind == "rule"
            else None
        )
        if slot in seen or (identities is None and schema is None):
            reason = "duplicate" if slot in seen else "unknown"
            elaborator._fail(
                clause, f"{reason} reindexed {slot[0]} {slot[1]!r}", code=REINDEX_CODE
            )
        if identities is None:
            assert schema is not None
            identities = tuple(
                identity for identity in schema if identity not in overrides
            )
        operation = elaborator.computation_signatures.get(clause.operation)
        if operation is None:
            elaborator._fail(
                clause,
                f"unknown interpretation operation {clause.operation!r}",
                code=REINDEX_CODE,
            )
        try:
            for identity in identities:
                adapter = _adapter(
                    elaborator,
                    declaration,
                    presentation,
                    presentation.constructors_by_id[identity],
                    operation,
                    carrier,
                )
                adapters.append(adapter)
                operations.append((identity, adapter.id))
                assigned.add(identity)
        except (KernelError, ValueError, dx.ValidationError) as error:
            elaborator._fail_kernel(clause, error, fallback=REINDEX_CODE)
        seen.add(slot)
    missing = [
        f"{kind} {name!r}"
        for (kind, name), identities in source.slots.items()
        if any(identity not in assigned for identity in identities)
    ]
    if missing:
        elaborator._fail(
            declaration,
            f"missing reindexed interpretation for {', '.join(missing)}",
            code=REINDEX_CODE,
        )
    interpretation = InterpretationDecl(
        id=InterpretationId.owned(
            origin.module,
            declaration_of(origin.structural_path),
            *origin.structural_path,
            declaration.name,
        ),
        presentation=presentation.id,
        operations=tuple(operations),
    )
    try:
        (fold,) = prepare_closed_interpretation(
            elaborator.registry,
            presentation,
            interpretation,
            names={judgment.id: declaration.name},
            carriers={judgment.id: carrier},
            origin=origin,
        )
    except (KernelError, ValueError, dx.ValidationError) as error:
        elaborator._fail_kernel(declaration, error, fallback=REINDEX_CODE)
    return fold, *adapters


__all__ = []
