"""Generate nominal words and sparse reference operations for text relations."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quivers.dsl._relation_specs import authored_relation_specs, character_alphabets
from quivers.qiec._text_relation import query_types
from quivers.qiec.builtins import COMPUTE_APPLY, COMPUTE_EFFECT
from quivers.qiec.checking import ComputationSignature
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.effects import (
    EMPTY_ROW,
    EffectRequest,
    HandlerClauseDef,
    HandlerDef,
    ResumptionGrade,
    SiteProvenance,
    instantiate_effect,
)
from quivers.qiec.foreign import TextRelationQuery
from quivers.qiec.identifiers import ComputationId, ConstructorId, FamilyId, HandlerId
from quivers.qiec.module import NamedComputation, NamedEffectInstance
from quivers.qiec.names import member_name
from quivers.qiec.relations import RationalRelationSpec
from quivers.qiec.terms import Handle, Local, Perform, TupleValue, Var
from quivers.qiec.types import STRING, TypeApplication, product_type

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator


def declare_text_relation_words(elaborator: _Elaborator) -> None:
    """Add a String-backed nominal type and constructor for every text tape."""
    for name, (declaration, alphabets) in character_alphabets(
        elaborator.source.syntax
    ).items():
        for index in range(len(alphabets)):
            family_name = member_name(name, f"Tape{index}")
            constructor_name = member_name(name, f"tape{index}")
            if (
                family_name in elaborator.families
                or constructor_name in elaborator.constructors
            ):
                elaborator._fail(
                    declaration,
                    f"relation tape {index} conflicts with a declaration",
                    code="qiec-relation-declaration",
                )
            family_id = FamilyId.derive(
                elaborator.source.module_name, "family", family_name
            )
            constructor_id = ConstructorId.derive(family_id, "text")
            family = FamilyDecl(
                id=family_id,
                name=family_name,
                parameters=(),
                indices=(),
                constructors=(constructor_id,),
            )
            constructor = ConstructorDecl(
                id=constructor_id,
                family=family_id,
                name=constructor_name,
                telescope=(),
                fields=(FieldDef(name="text", type=STRING),),
                result_indices=(),
            )
            elaborator.families[family_name] = family
            elaborator.constructors[constructor_name] = constructor
            elaborator.registry.register_family(family)
            elaborator.registry.register_constructor(constructor)


def declare_text_relation_queries(
    elaborator: _Elaborator,
) -> tuple[NamedComputation, ...]:
    """Declare and check computations whose handlers execute authored text queries."""
    source = elaborator.source
    character_sets = character_alphabets(source.syntax)
    if not character_sets:
        return ()
    specs = authored_relation_specs(source.syntax, source.module_name, source.file_path)
    bodies: list[NamedComputation] = []
    for parent, (declaration, alphabets) in character_sets.items():
        relation = specs[parent]
        assert isinstance(relation, RationalRelationSpec)
        constructor_ids = tuple(
            elaborator.constructors[member_name(parent, f"tape{i}")].id
            for i in range(len(alphabets))
        )
        words = tuple(
            TypeApplication(
                constructor=elaborator.families[
                    member_name(parent, f"Tape{i}")
                ].type_constructor
            )
            for i in range(len(alphabets))
        )
        if elaborator.effects.setdefault("Compute", COMPUTE_EFFECT) != COMPUTE_EFFECT:
            elaborator._fail(
                declaration,
                "text relation queries require the prelude Compute interface",
                code="qiec-relation-declaration",
            )
        if COMPUTE_EFFECT.ref.id not in elaborator.registry.effects:
            elaborator.registry.register_effect(COMPUTE_EFFECT)
        for operation in ("pair_weight", "expected_edit_count", "conditional_log_prob"):
            if operation == "conditional_log_prob" and not (
                0 < relation.input_tapes < len(relation.tapes)
            ):
                continue
            name = member_name(parent, operation)
            if name in elaborator.computation_signatures:
                elaborator._fail(
                    declaration,
                    f"duplicate computation {name!r}",
                    code="qiec-relation-declaration",
                )
            adapter = TextRelationQuery(
                relation=relation,
                alphabets=alphabets,
                words=constructor_ids,
                operation=operation,
            )
            inputs, result = query_types(adapter, words)
            parameter_names = (
                *(f"word{i}" for i in range(len(words))),
                "weights",
                "max_states",
                "max_work",
                *(("edits",) if operation == "expected_edit_count" else ()),
            )
            parameters = tuple(
                Local(name=parameter, type=type_)
                for parameter, type_ in zip(parameter_names, inputs, strict=True)
            )
            argument = product_type(*inputs)
            effect = COMPUTE_EFFECT.apply((argument, result))
            path = ("text_relation_queries", parent, operation)
            instance = NamedEffectInstance(
                name=member_name(name, "compute"),
                entry=instantiate_effect(
                    effect, module=source.module_name, lexical_path=(*path, "instance")
                ),
                origin=elaborator._origin(
                    declaration, (*path, "instance"), "effect-instance"
                ),
            )
            handler = HandlerDef(
                name=member_name(name, "handler"),
                id=HandlerId.derive(source.module_name, *path, "handler"),
                effect=effect,
                clauses=(
                    HandlerClauseDef(
                        operation=COMPUTE_APPLY,
                        grade=ResumptionGrade.LINEAR,
                        parameters=(Local(name="argument", type=argument),),
                    ),
                ),
                input_type=result,
                output_type=result,
                foreign=adapter,
            )
            signature = ComputationSignature(
                id=ComputationId.derive(source.module_name, "computation", name),
                name=name,
                telescope=(),
                parameters=inputs,
                result=result,
                effects=EMPTY_ROW,
            )
            if (
                instance.name in elaborator.instances
                or handler.name in elaborator.handlers
            ):
                elaborator._fail(
                    declaration,
                    f"relation query {name!r} conflicts with an attachment",
                    code="qiec-relation-declaration",
                )
            elaborator.instances[instance.name] = instance
            elaborator.handlers[handler.name] = handler
            elaborator.registry.register_handler(handler)
            elaborator.registry.register_computation(signature)
            elaborator.computation_signatures[name] = signature
            request = EffectRequest(
                instance=instance.entry.instance,
                effect=effect,
                operation=COMPUTE_APPLY,
                static_arguments=(),
                arguments=(
                    TupleValue(
                        items=tuple(Var(local=parameter) for parameter in parameters),
                        result_type=argument,
                    ),
                ),
                result_type=result,
                origin=SiteProvenance(
                    origin=elaborator._origin(
                        declaration, (*path, "apply"), "effect-request"
                    )
                ),
            )
            bodies.append(
                elaborator._checked_computation(
                    signature,
                    parameters,
                    Handle(
                        instance=instance.entry.instance,
                        handler=handler.id,
                        computation=Perform(request=request),
                    ),
                    declaration,
                    path,
                )
            )
    return tuple(bodies)
