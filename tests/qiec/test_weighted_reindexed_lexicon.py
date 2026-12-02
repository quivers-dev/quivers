"""Fold the same weighted CCG proofs through a statically reindexed carrier."""

from math import log

import didactic.api as dx
import pytest
import torch

from quivers.core.algebras import LOG_PROB
from quivers.dsl import loads
from quivers.qiec._proof_interpretation import lower_closed_interpretation
from quivers.qiec._reindexed_deduction_proofs import ReindexedDeductionProofs
from quivers.qiec.canonical import tensor_type
from quivers.qiec.checking import KernelError
from quivers.qiec.contracts import InterpretationId, OccurrenceId
from quivers.qiec.deduction_outcomes import (
    _item,
    _weights_only,
    deduction_proofs_handler,
    proof_entry_type,
    validate_outcome_adapter,
)
from quivers.qiec.effects import EffectRequest
from quivers.qiec.evaluator import (
    ClauseContext,
    EvaluationError,
    Evaluator,
    InvalidHandlerError,
    RuntimeConstructor,
    RuntimeRequest,
    TailResume,
)
from quivers.qiec.execution import run_named
from quivers.qiec.foreign import DeductionProofs
from quivers.qiec.identifiers import EffectInstanceId, SiteProvenance, SourceOrigin
from quivers.qiec.index_maps import IndexMap, IndexMapClause
from quivers.qiec.kinds import NAT
from quivers.qiec.module import validate_module
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.rules import (
    AxiomOccurrence,
    InterpretationDecl,
    RuleError,
    closed_derivation_value,
)
from quivers.qiec.reindexed_proofs import reindex_rule_presentation
from quivers.qiec.serialization import dumps, loads as load_wire
from quivers.qiec.specialized_axioms import AxiomSpecialization, specialize_axioms
from quivers.qiec.terms import Return
from quivers.qiec.types import (
    REAL,
    IndexConstructor,
    IndexLiteral,
    IndexVariable,
    TypeApplication,
)
from quivers.stochastic.forest import build_forest, fold_derivations_many


CCG = """\
import std.grammar.ccg as C
import std.semiring

index Ty = E | Deg | Prop | Arr(Ty, Ty) | Dyn(Ty)

family Expr(t : Ty) : Type
    constructor How : Expr(Dyn(Arr(Arr(Deg, Arr(E, Prop)), Arr(Arr(Arr(E, Prop), Prop), Arr(Deg, Prop)))))
    constructor Tall : Expr(Dyn(Arr(Deg, Arr(E, Prop))))
    constructor Is : Expr(Dyn(Arr(Arr(E, Prop), Arr(E, Prop))))
    constructor RaisedJo : Expr(Dyn(Arr(Arr(E, Prop), Prop)))
    constructor RaisedBo : Expr(Dyn(Arr(Arr(E, Prop), Prop)))
    constructor QuestionMark : Expr(Dyn(Arr(Arr(Deg, Prop), Arr(Deg, Prop))))
    constructor ApplyR[a : Ty, b : Ty] : Expr(Dyn(Arr(a, b))) * Expr(Dyn(a)) -> Expr(Dyn(b))
    constructor ApplyL[a : Ty, b : Ty] : Expr(Dyn(a)) * Expr(Dyn(Arr(a, b))) -> Expr(Dyn(b))
    constructor ComposeR[a : Ty, b : Ty, c : Ty] : Expr(Dyn(Arr(b, c))) * Expr(Dyn(Arr(a, b))) -> Expr(Dyn(Arr(a, c)))
    constructor ComposeL[a : Ty, b : Ty, c : Ty] : Expr(Dyn(Arr(a, b))) * Expr(Dyn(Arr(b, c))) -> Expr(Dyn(Arr(a, c)))

object Word : FinSet 5
object Mass : Real 1

deduction signature Categories
    extends C.Categorial
    atoms NP, AP, DEG, Q

deduction Scale[W = std.semiring.LogProb] : Word -> Word [start=Q, proof_nodes=18]
    extends Categories, C.CrossedComposition[n <= 1]
    atoms how, tall, is, jo, question_mark
    lexicon
        "how" : Fwd(Fwd(Q, Fwd(S, AP)), Bwd(AP, DEG)) = how
        "tall" : Bwd(AP, DEG) = tall
        "is" : Fwd(Fwd(S, NP), AP) = is
        "jo" : Bwd(S, Fwd(S, NP)) = jo
        "?" : Bwd(Q, Q) = question_mark

define forward[i : Nat, k : Nat, x : Scale.Term, y : Scale.Term, j : Nat, tx : Ty, ty : Ty](f : Expr(Dyn(Arr(ty, tx))), v : Expr(Dyn(ty))) : Expr(Dyn(tx)) !{} =
    return ApplyR(f, v)

define backward[i : Nat, k : Nat, y : Scale.Term, j : Nat, x : Scale.Term, ty : Ty, tx : Ty](v : Expr(Dyn(ty)), f : Expr(Dyn(Arr(ty, tx)))) : Expr(Dyn(tx)) !{} =
    return ApplyL(v, f)

define forward_crossed[i : Nat, k : Nat, x : Scale.Term, y : Scale.Term, j : Nat, z : Scale.Term, tx : Ty, ty : Ty, tz : Ty](f : Expr(Dyn(Arr(ty, tx))), g : Expr(Dyn(Arr(tz, ty)))) : Expr(Dyn(Arr(tz, tx))) !{} =
    return ComposeR(f, g)

define backward_crossed[i : Nat, k : Nat, y : Scale.Term, z : Scale.Term, j : Nat, x : Scale.Term, ty : Ty, tz : Ty, tx : Ty](g : Expr(Dyn(Arr(tz, ty))), f : Expr(Dyn(Arr(ty, tx)))) : Expr(Dyn(Arr(tz, tx))) !{} =
    return ComposeL(g, f)

define lex_how(word : String) : Expr(Dyn(Arr(Arr(Deg, Arr(E, Prop)), Arr(Arr(Arr(E, Prop), Prop), Arr(Deg, Prop))))) !{} =
    return How

define lex_tall(word : String) : Expr(Dyn(Arr(Deg, Arr(E, Prop)))) !{} =
    return Tall

define lex_is(word : String) : Expr(Dyn(Arr(Arr(E, Prop), Arr(E, Prop)))) !{} =
    return Is

define lex_jo(word : String) : Expr(Dyn(Arr(Arr(E, Prop), Prop))) !{} =
    return RaisedJo

define lex_bo(word : String) : Expr(Dyn(Arr(Arr(E, Prop), Prop))) !{} =
    return RaisedBo

define lex_mark(word : String) : Expr(Dyn(Arr(Arr(Deg, Prop), Arr(Deg, Prop)))) !{} =
    return QuestionMark

define proof_mass(rows : Scale.Proofs) : Real !{} =
    case rows
        Scale.proof_end =>
            return 0.0
        Scale.proof_entry[i, j, category](proof, weight, tail) =>
            let rest <- proof_mass(tail)
            return rest + exp(weight)

program run_question : Word -> Mass
    let proofs = parse_proofs(Scale, sentence, 2)
    let mass <- proof_mass(proofs)
    return mass

export run_question
"""


@pytest.fixture(scope="module")
def question_fold():
    module = loads(CCG).qiec
    assert module is not None
    descriptor = next(
        handler.foreign
        for handler in module.handlers
        if isinstance(handler.foreign, DeductionProofs)
    )
    source = descriptor.proof_presentation
    (category,) = source.index_sorts
    ty = next(sort for sort in module.index_sorts if sort.name == "Ty")
    e, deg, prop = (IndexLiteral(value=name, sort=ty) for name in ("E", "Deg", "Prop"))

    def arr(domain, result):
        return IndexConstructor(name="Arr", arguments=(domain, result), sort=ty)

    def dyn(body):
        return IndexConstructor(name="Dyn", arguments=(body,), sort=ty)

    result, argument = (IndexVariable(name=name, sort=ty) for name in ("r", "a"))
    atom_images = {
        "AP": arr(e, prop),
        "DEG": deg,
        "NP": e,
        "Q": arr(deg, prop),
        "S": prop,
    }
    slash_images = tuple(
        IndexMapClause(
            constructor=name, parameters=("r", "a"), body=arr(argument, result)
        )
        for name in ("Bwd", "Fwd")
    )
    mapping = IndexMap(
        source=category,
        target=ty,
        clauses=slash_images
        + tuple(
            IndexMapClause(
                constructor=name, parameters=(), body=atom_images.get(name, prop)
            )
            for name in category.constructors
            if category.constructor_arity(name) == 0
        ),
    )
    (span,) = source.judgments
    (slot,) = source.axioms
    entries = (
        (
            "how",
            "how",
            0,
            ("Fwd", ("Fwd", "Q", ("Fwd", "S", "AP")), ("Bwd", "AP", "DEG")),
            1.0,
        ),
        ("tall", "tall", 1, ("Bwd", "AP", "DEG"), 1.0),
        ("is", "is", 2, ("Fwd", ("Fwd", "S", "NP"), "AP"), 1.0),
        ("jo", "jo", 3, ("Bwd", "S", ("Fwd", "S", "NP")), 0.35),
        ("bo", "jo", 3, ("Bwd", "S", ("Fwd", "S", "NP")), 0.65),
        ("mark", "?", 4, ("Bwd", "Q", "Q"), 1.0),
    )
    start, end, cat = (binder.name for binder in slot.telescope)
    typed_axioms = specialize_axioms(
        source,
        tuple(
            AxiomSpecialization(name, slot.id, ((cat, ground),))
            for name, _, _, ground, _ in entries
        ),
    )
    projection = reindex_rule_presentation(
        typed_axioms.presentation, mapping, {span.id: (2,)}, name="Typed"
    )
    (typed_span,) = projection.presentation.judgments
    (typed_proof,), nodes = projection.presentation.declarations()
    module = module.with_(
        families=(*module.families, typed_proof),
        constructors=(*module.constructors, *nodes),
    )
    expr = next(decl for decl in module.families if decl.name == "Expr")
    semantic = IndexVariable(name=typed_span.indices[-1].name, sort=ty)
    carrier = TypeApplication(
        constructor=expr.type_constructor, arguments=(dyn(semantic),)
    )
    operations = {entry.name: entry.id for entry in module.computations}
    rule_operations = {
        "Scale.rule_forward_application": "forward",
        "Scale.rule_backward_application": "backward",
        "Scale.rule_forward_crossed_1_Bwd": "forward_crossed",
        "Scale.rule_backward_crossed_1_Fwd": "backward_crossed",
    }
    fold = InterpretationDecl(
        id=InterpretationId.derive(projection.presentation.id, "meaning"),
        presentation=projection.presentation.id,
        operations=tuple(
            (projection.constructors[rule.id], operations[rule_operations[rule.name]])
            for rule in source.rules
        )
        + tuple(
            (projection.constructors[identity], operations[f"lex_{name}"])
            for name, (_, identity) in typed_axioms.specializations.items()
        ),
    )
    jo = projection.constructors[typed_axioms.specializations["jo"][1]]
    mistyped = fold.with_(
        operations=tuple(
            (constructor, operations["lex_tall"] if constructor == jo else operation)
            for constructor, operation in fold.operations
        )
    )
    with pytest.raises(KernelError, match="does not match the closed interpretation"):
        lower_closed_interpretation(
            module,
            projection.presentation,
            mistyped,
            name="meaning",
            carriers={typed_span.id: carrier},
        )

    module = lower_closed_interpretation(
        module,
        projection.presentation,
        fold,
        name="meaning",
        carriers={typed_span.id: carrier},
    )
    return (
        module,
        source,
        span,
        slot,
        entries,
        (start, end, cat),
        typed_axioms,
        projection,
        f"meaning.{typed_span.name}",
        dyn(arr(deg, prop)),
        mapping,
    )


@pytest.mark.parametrize("length", [4, 5])
def test_ccg_fold_reindexes_weighted_proofs_and_distinguishes_lexical_occurrences(
    question_fold,
    length,
):
    (
        module,
        source,
        span,
        slot,
        entries,
        (start, end, cat),
        typed_axioms,
        projection,
        fold_name,
        expected_type,
        _,
    ) = question_fold
    occurrences = {}
    weights = {}
    axioms = []
    for name, word, position, category, weight in entries:
        if position >= length:
            continue
        occurrence = OccurrenceId.derive(source.id, "lexicon", position, name)
        occurrences[occurrence] = name
        weights[occurrence] = torch.tensor(log(weight), dtype=torch.float64)
        axioms.append(
            AxiomOccurrence(
                slot=slot.id,
                occurrence=occurrence,
                values=(word,),
                binding=((start, position), (end, position + 1), (cat, category)),
            )
        )
    forest = build_forest(source, axioms)
    (goal,) = (
        item
        for item in forest.items
        if item.family == span.id and item.arguments == (0, length, "Q")
    )
    proofs = fold_derivations_many(
        forest,
        (goal,),
        LOG_PROB,
        weights,
        _weights_only(forest),
        limit=2,
        like=next(iter(weights.values())),
    )[goal]
    constructors = {decl.id: decl.name for decl in module.constructors}

    def expression(value):
        assert isinstance(value, RuntimeConstructor)
        return constructors[value.constructor], tuple(
            expression(field) for field in value.fields
        )

    readings = {}
    for proof, weight, _ in proofs:
        specialized = typed_axioms.project(proof, occurrences)
        projected = projection.project(specialized)
        encoded = closed_derivation_value(projection.presentation, projected)
        assert isinstance(encoded.result_type, TypeApplication)
        value = Evaluator().evaluate(Return(value=encoded))
        result = run_named(
            module, fold_name, (value,), static_arguments=encoded.result_type.arguments
        ).value
        assert isinstance(result, RuntimeConstructor)
        assert result.result_type.arguments == (expected_type,)
        structure = expression(result)
        if length == 5:
            outer, (structure, punctuation) = structure
            assert outer == "ApplyL" and punctuation == ("QuestionMark", ())
        outer, (how_tall, is_person) = structure
        assert outer == "ApplyR" and how_tall == ("ApplyR", (("How", ()), ("Tall", ())))
        composition, (copula, person) = is_person
        assert composition == "ComposeL" and copula == ("Is", ())
        readings[person[0]] = float(weight.exp())
    assert readings == pytest.approx({"RaisedJo": 0.35, "RaisedBo": 0.65})
    with pytest.raises(RuleError, match="no specialization"):
        typed_axioms.project(proofs[0][0], {})


def test_weighted_proof_query_round_trips_its_companion_and_preserves_weights(
    question_fold,
):
    module, _, _, _, entries, _, _, _, fold_name, expected_type, mapping = question_fold
    base = next(
        handler
        for handler in module.handlers
        if isinstance(handler.foreign, DeductionProofs)
    )
    assert isinstance(base.foreign, DeductionProofs)
    entry_names, words, _, categories, masses = zip(*entries, strict=True)
    chart = base.foreign.chart.with_(words=words)
    category_constructors = {"AP", "DEG", "NP", "Q", "S", "Bwd", "Fwd"}
    mapping = mapping.with_(
        total=False,
        clauses=tuple(
            clause
            for clause in mapping.clauses
            if clause.constructor in category_constructors
        ),
    )
    assert set(mapping.source.constructors) > category_constructors
    descriptor = ReindexedDeductionProofs(
        chart=chart,
        mapping=mapping,
        entry_names=entry_names,
        entry_categories=categories,
        namespace="Typed",
        node_limit=18,
    )
    definition = base.with_(foreign=descriptor)
    wire = dumps(definition)
    restored = load_wire(wire)
    assert restored == definition and dumps(restored) == wire
    assert isinstance(restored.foreign, ReindexedDeductionProofs)
    descriptor = restored.foreign
    assert descriptor.mapping == mapping
    incomplete = mapping.with_(
        clauses=tuple(
            clause for clause in mapping.clauses if clause.constructor != "DEG"
        ),
    )
    with pytest.raises(dx.ValidationError, match="missing index map clauses for 'DEG'"):
        descriptor.with_(mapping=incomplete)

    registry = validate_module(module)
    (family,), _ = descriptor.proof_presentation.declarations()
    binders, key_type = proof_entry_type(family)
    with pytest.raises(KernelError, match="invalid result family"):
        validate_outcome_adapter(restored, descriptor, registry)
    old_row = registry.constructors[chart.entry]
    proof, *tail_fields = old_row.fields
    row = old_row.with_(
        telescope=binders, fields=(proof.with_(type=key_type), *tail_fields)
    )
    interface = registry.effects[restored.effect.id]
    (query,) = interface.operations
    sentence, lexicon, weights_arg, limit, normalize = query.arguments
    extent = (IndexLiteral(value=len(entries), sort=NAT),)
    arguments = (
        sentence,
        lexicon.with_(type=tensor_type(chart.item_type, extent)),
        weights_arg.with_(type=tensor_type(REAL, extent)),
        limit,
        normalize,
    )
    interface = interface.with_(operations=(query.with_(arguments=arguments),))
    registry = registry.with_(
        constructors={**registry.constructors, row.id: row},
        effects={**registry.effects, restored.effect.id: interface},
    )
    validate_outcome_adapter(restored, descriptor, registry)

    weights = torch.tensor(
        [
            log(mass * (2 if word == "jo" else 1))
            for word, mass in zip(words, masses, strict=True)
        ],
        dtype=torch.float64,
    )
    numbers = NumberDomain.of(weights)
    terms = tuple(
        _item(category, dict(chart.item_constructors), chart, numbers)
        for category in categories
    )
    tokens = ("how", "tall", "is", "jo", "?")
    budget, normalized = numbers.number("integer", 2), numbers.number("truth", True)
    request = RuntimeRequest(
        core=EffectRequest(
            instance=EffectInstanceId.derive(restored.id, "test"),
            effect=restored.effect,
            operation=query.id,
            static_arguments=(),
            arguments=(),
            result_type=restored.output_type,
            origin=SiteProvenance(
                origin=SourceOrigin(
                    module="proof_test",
                    structural_path=("query",),
                    role="test",
                    source_protocol="qvr",
                )
            ),
        ),
        arguments=(tokens, terms, weights, budget, normalized),
        resumption_path=(),
    )
    context = ClauseContext(Evaluator(), {}, (), (), request, ())
    handler = deduction_proofs_handler(restored, query.id, descriptor)
    result = handler.clauses[query.id].invoke(request, None, context)
    assert isinstance(result, TailResume)
    readings = {}
    row_value = result.value
    names = {decl.id: decl.name for decl in module.constructors}
    while (
        isinstance(row_value, RuntimeConstructor)
        and row_value.constructor == chart.entry
    ):
        proof_value, weight, tail = row_value.fields
        meaning = run_named(
            module,
            fold_name,
            (proof_value,),
            static_arguments=row_value.static_arguments,
        ).value
        assert meaning.result_type.arguments == (expected_type,)
        # The final backward application adds punctuation. Its left child
        # applies "how tall" to the composition of "is" with the raised name.
        person = meaning.fields[0].fields[1].fields[1]
        readings[names[person.constructor]] = float(weight.exp())
        row_value = tail
    assert row_value.constructor == chart.empty
    assert readings == pytest.approx({"RaisedJo": 0.35, "RaisedBo": 0.65})

    wrong_terms = (terms[1], *terms[1:])
    wrong = request.with_(arguments=(tokens, wrong_terms, weights, budget, normalized))
    with pytest.raises(InvalidHandlerError, match="wrong category"):
        handler.clauses[query.id].invoke(wrong, None, context)

    bounded = deduction_proofs_handler(
        restored, query.id, descriptor.with_(node_limit=17)
    )
    with pytest.raises(EvaluationError, match="node"):
        bounded.clauses[query.id].invoke(request, None, context)
