"""Generate observation families, records, and queries for text relations.

A primitive or derived relation whose tapes have enumerated alphabets of
single-character symbols generates, for each tape `K`, a nominal family
`R.TapeK` of observations, a rendering `R.textK`, the records
`R.Weights`, `R.Counts`, and `R.Path`, and the queries `weight`,
`log_prob`, `expected_counts`, `best`, `sample`, and `entropy`. Each
query is a checked computation that installs one foreign `Compute`
handler around one request.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from quivers.dsl._relation_specs import TEXT_RELATION_QUERIES, text_relations
from quivers.dsl.program_elaboration import RANDOM_INSTANCE
from quivers.qiec._text_relation import (
    LIMITS_TYPE,
    query_types,
    record_types,
    relation_layout,
    weight_fields,
)
from quivers.qiec.builtins import COMPUTE_APPLY, COMPUTE_EFFECT
from quivers.qiec.canonical import sampleable_type, site_type
from quivers.qiec.checking import ComputationSignature
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.effects import (
    EMPTY_ROW,
    EffectRequest,
    EffectRow,
    HandlerClauseDef,
    HandlerDef,
    ResumptionGrade,
    RowEntry,
    SiteProvenance,
    instantiate_effect,
)
from quivers.qiec.foreign import TextRelationQuery
from quivers.qiec.identifiers import ComputationId, ConstructorId, FamilyId, HandlerId
from quivers.qiec.kinds import DATA_ROW, TypeBinder
from quivers.qiec.module import NamedComputation, NamedEffectInstance
from quivers.qiec.names import member_name
from quivers.qiec.relations import RationalRelationSpec
from quivers.qiec.rows import RowContainment
from quivers.qiec.terms import (
    Bind,
    Computation,
    DistributionValue,
    Handle,
    LiteralValue,
    Local,
    Perform,
    RecordRestriction,
    SiteValue,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.types import (
    REAL,
    STRING,
    RecordType,
    TypeApplication,
    TypeExpr,
    TypeRow,
    TypeVariable,
    product_type,
)

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator


_ROW = "r"


def _relations(elaborator: _Elaborator) -> dict[str, tuple]:
    """Read the module's text relations once per elaboration.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.

    Returns
    -------
    dict
        Each text relation's declaration, specification, and alphabets.
    """
    cached = getattr(elaborator, "_text_relations", None)
    if cached is None:
        source = elaborator.source
        cached = text_relations(source.syntax, source.module_name, source.file_path)
        elaborator._text_relations = cached  # type: ignore[attr-defined]
    return cached


def declare_text_relation_words(elaborator: _Elaborator) -> None:
    """Declare the observation families and records of every text relation.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, before computation signatures are declared.
    """
    relations = _relations(elaborator)
    if relations:
        # `R.sample` draws its seed on the module's canonical Random instance
        elaborator._program_instance(RANDOM_INSTANCE, "Random")
    for name, (declaration, spec, alphabets) in relations.items():
        families: list[TypeExpr] = []
        for index in range(len(alphabets)):
            family_name = member_name(name, f"Tape{index}")
            constructor_names = (
                member_name(name, f"tape{index}"),
                member_name(name, f"tape{index}_split"),
                member_name(name, f"any{index}"),
            )
            if family_name in elaborator.families or any(
                item in elaborator.constructors for item in constructor_names
            ):
                elaborator._fail(
                    declaration,
                    f"relation tape {index} conflicts with a declaration",
                    code="qiec-relation-declaration",
                )
            family_id = FamilyId.derive(
                elaborator.source.module_name, "family", family_name
            )
            constructors = tuple(
                ConstructorDecl(
                    id=ConstructorId.derive(family_id, role),
                    family=family_id,
                    name=constructor_name,
                    telescope=(),
                    fields=fields,
                    result_indices=(),
                )
                for constructor_name, role, fields in zip(
                    constructor_names,
                    ("text", "split", "any"),
                    (
                        (FieldDef(name="text", type=STRING),),
                        (FieldDef(name="text", type=STRING),),
                        (),
                    ),
                    strict=True,
                )
            )
            family = FamilyDecl(
                id=family_id,
                name=family_name,
                parameters=(),
                indices=(),
                constructors=tuple(item.id for item in constructors),
            )
            elaborator.families[family_name] = family
            elaborator.registry.register_family(family)
            for constructor in constructors:
                elaborator.constructors[constructor.name] = constructor
                elaborator.registry.register_constructor(constructor)
            families.append(TypeApplication(constructor=family.type_constructor))
        adapter = _adapter(elaborator, name, spec, alphabets, "weight")
        weights, counts, path = record_types(adapter, tuple(families))
        for member, record in (
            ("Weights", weights),
            ("Counts", counts),
            ("Path", path),
        ):
            record_name = member_name(name, member)
            if (
                record_name in elaborator.record_types
                or record_name in elaborator.families
            ):
                elaborator._fail(
                    declaration,
                    f"relation record {record_name!r} conflicts with a declaration",
                    code="qiec-relation-declaration",
                )
            elaborator.record_types[record_name] = ((), record)


def _adapter(
    elaborator: _Elaborator,
    name: str,
    spec: object,
    alphabets: tuple[tuple[str, ...], ...],
    operation: str,
    tape: int | None = None,
) -> TextRelationQuery:
    """Describe one generated query of a relation.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, after the observation families are declared.
    name : str
        The relation.
    spec : object
        Its authored specification.
    alphabets : tuple of tuple of str
        The symbol names of each tape.
    operation : str
        The query.
    tape : int or None
        The tape of a rendering.

    Returns
    -------
    TextRelationQuery
        The foreign descriptor.
    """
    fields = weight_fields(spec)
    words = tuple(
        (
            elaborator.constructors[member_name(name, f"tape{index}")].id,
            elaborator.constructors[member_name(name, f"tape{index}_split")].id,
            elaborator.constructors[member_name(name, f"any{index}")].id,
        )
        for index in range(len(alphabets))
    )
    return TextRelationQuery(
        relation=spec,
        alphabets=alphabets,
        words=words,
        fields=tuple(label for label, _ in fields),
        owners=tuple(owner for _, owner in fields),
        operation=operation,  # type: ignore[arg-type]
        tape=tape,
    )


def _uniform_seed(
    elaborator: _Elaborator,
    declaration: object,
    path: tuple[str | int, ...],
    site: str,
) -> tuple[EffectRequest, EffectRow]:
    """Build the request that draws the seed of a sampled path.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    declaration : object
        The source node.
    path : tuple
        The structural path of the computation.
    site : str
        The site label of the draw.

    Returns
    -------
    tuple
        The `random.sample` request and the row naming its instance.
    """
    instance = elaborator.instances[RANDOM_INSTANCE]
    random = elaborator._effect("Random")
    assert random is not None
    operation = next(item for item in random.operations if item.name == "sample")
    uniform = elaborator.distribution_families["Uniform"]
    distribution = DistributionValue(
        family=uniform.id,
        name=uniform.name,
        arguments=(
            ("low", LiteralValue(value=0.0, type=REAL)),
            ("high", LiteralValue(value=1.0, type=REAL)),
        ),
        result_type=sampleable_type(REAL),
        origin=elaborator._origin(declaration, (*path, "seed"), "distribution"),
    )
    request = EffectRequest(
        instance=instance.entry.instance,
        effect=instance.entry.effect,
        operation=operation.id,
        static_arguments=(REAL,),
        arguments=(SiteValue(label=site, result_type=site_type(REAL)), distribution),
        result_type=REAL,
        origin=SiteProvenance(
            origin=elaborator._origin(declaration, (*path, "seed"), "effect-request")
        ),
    )
    row = EffectRow(
        entries=(
            RowEntry(instance=instance.entry.instance, effect=instance.entry.effect),
        )
    )
    return request, row


def _query(
    elaborator: _Elaborator,
    name: str,
    declaration: object,
    adapter: TextRelationQuery,
    families: tuple[TypeExpr, ...],
) -> NamedComputation:
    """Declare and check one generated computation.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        The relation.
    declaration : object
        The relation's declaration, for diagnostics.
    adapter : TextRelationQuery
        The foreign descriptor of the computation.
    families : tuple of TypeExpr
        The observation family of each tape.

    Returns
    -------
    NamedComputation
        The checked computation.
    """
    source = elaborator.source
    operation = adapter.operation
    member = operation if adapter.tape is None else f"text{adapter.tape}"
    computation_name = member_name(name, member)
    if computation_name in elaborator.computation_signatures:
        elaborator._fail(
            declaration,
            f"duplicate computation {computation_name!r}",
            code="qiec-relation-declaration",
        )
    inputs, result = query_types(adapter, families)
    path = ("text_relation_queries", name, member)
    effect = COMPUTE_EFFECT.apply((product_type(*inputs), result))
    instance = NamedEffectInstance(
        name=member_name(computation_name, "compute"),
        entry=instantiate_effect(
            effect, module=source.module_name, lexical_path=(*path, "instance")
        ),
        origin=elaborator._origin(declaration, (*path, "instance"), "effect-instance"),
    )
    argument_type = product_type(*inputs)
    handler = HandlerDef(
        name=member_name(computation_name, "handler"),
        id=HandlerId.derive(source.module_name, *path, "handler"),
        effect=effect,
        clauses=(
            HandlerClauseDef(
                operation=COMPUTE_APPLY,
                grade=ResumptionGrade.LINEAR,
                parameters=(Local(name="argument", type=argument_type),),
            ),
        ),
        input_type=result,
        output_type=result,
        foreign=adapter,
    )
    if instance.name in elaborator.instances or handler.name in elaborator.handlers:
        elaborator._fail(
            declaration,
            f"relation query {computation_name!r} conflicts with an attachment",
            code="qiec-relation-declaration",
        )
    elaborator.instances[instance.name] = instance
    elaborator.handlers[handler.name] = handler
    elaborator.registry.register_handler(handler)

    telescope: tuple[TypeBinder, ...] = ()
    predicates: tuple[RowContainment, ...] = ()
    if adapter.tape is None:
        # any record with at least the weights fields is accepted and cut
        # down to exactly the weights record before the request
        weights = inputs[len(families)]
        assert isinstance(weights, RecordType)
        row = TypeVariable(name=_ROW, kind=DATA_ROW)
        telescope = (TypeBinder(name=_ROW, kind=DATA_ROW),)
        predicates = (RowContainment(smaller=weights.row, larger=TypeRow(tail=row)),)
        open_weights = RecordType(row=TypeRow(tail=row))
        parameters = (
            *(
                Local(name=f"word{index}", type=word)
                for index, word in enumerate(families)
            ),
            Local(name="weights", type=open_weights),
            Local(name="limits", type=LIMITS_TYPE),
        )
        arguments: list[Value] = [Var(local=local) for local in parameters]
        arguments[len(families)] = RecordRestriction(
            record=Var(local=parameters[len(families)]), result_type=weights
        )
    else:
        parameters = (Local(name="word", type=inputs[0]),)
        arguments = [Var(local=parameters[0])]
    effects = EMPTY_ROW
    seed: tuple[Local, EffectRequest] | None = None
    if operation == "sample":
        request, effects = _uniform_seed(
            elaborator, declaration, path, computation_name
        )
        seed = (Local(name="seed", type=REAL), request)
        arguments.append(Var(local=seed[0]))
    signature = ComputationSignature(
        id=ComputationId.derive(source.module_name, "computation", computation_name),
        name=computation_name,
        telescope=telescope,
        parameters=tuple(local.type for local in parameters),
        result=result,
        effects=effects,
        predicates=predicates,
    )
    elaborator.registry.register_computation(signature)
    elaborator.computation_signatures[computation_name] = signature
    apply = EffectRequest(
        instance=instance.entry.instance,
        effect=effect,
        operation=COMPUTE_APPLY,
        static_arguments=(),
        arguments=(TupleValue(items=tuple(arguments), result_type=argument_type),),
        result_type=result,
        origin=SiteProvenance(
            origin=elaborator._origin(declaration, (*path, "apply"), "effect-request")
        ),
    )
    body: Computation = Handle(
        instance=instance.entry.instance,
        handler=handler.id,
        computation=Perform(request=apply),
    )
    if seed is not None:
        body = Bind(binder=seed[0], first=Perform(request=seed[1]), then=body)
    return elaborator._checked_computation(
        signature, parameters, body, declaration, path
    )


def declare_text_relation_queries(
    elaborator: _Elaborator,
) -> tuple[NamedComputation, ...]:
    """Declare and check the queries and renderings of every text relation.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, after the observation families are declared.

    Returns
    -------
    tuple of NamedComputation
        The checked computations.
    """
    relations = _relations(elaborator)
    if not relations:
        return ()
    if elaborator.effects.setdefault("Compute", COMPUTE_EFFECT) != COMPUTE_EFFECT:
        first = next(iter(relations.values()))[0]
        elaborator._fail(
            first,
            "text relation queries require the prelude Compute interface",
            code="qiec-relation-declaration",
        )
    if COMPUTE_EFFECT.ref.id not in elaborator.registry.effects:
        elaborator.registry.register_effect(COMPUTE_EFFECT)
    bodies: list[NamedComputation] = []
    for name, (declaration, spec, alphabets) in relations.items():
        families = tuple(
            TypeApplication(
                constructor=elaborator.families[
                    member_name(name, f"Tape{index}")
                ].type_constructor
            )
            for index in range(len(alphabets))
        )
        layout = relation_layout(spec)
        for index in range(len(alphabets)):
            adapter = _adapter(elaborator, name, spec, alphabets, "text", index)
            bodies.append(_query(elaborator, name, declaration, adapter, families))
        for operation in TEXT_RELATION_QUERIES:
            if operation == "log_prob" and layout.input_tapes == len(layout.tapes):
                continue
            if operation == "expected_arc_counts" and not isinstance(
                spec, RationalRelationSpec
            ):
                continue
            adapter = _adapter(elaborator, name, spec, alphabets, operation)
            bodies.append(_query(elaborator, name, declaration, adapter, families))
    return tuple(bodies)
