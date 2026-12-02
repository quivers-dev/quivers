"""Index maps preserve source derivations and type polymorphic proof folds."""

from __future__ import annotations

import didactic.api as dx
import pytest

from quivers.dsl import loads as load_source
from quivers.qiec._proof_interpretation import lower_closed_interpretation
from quivers.qiec._reindexed_deduction_proofs import ReindexedDeductionProofs
from quivers.qiec.checking import KernelError
from quivers.qiec.contracts import InterpretationId, OccurrenceId, PresentationId
from quivers.qiec.declarations import FieldDef
from quivers.qiec.evaluator import Evaluator, RuntimeConstructor
from quivers.qiec.execution import run_named
from quivers.qiec.identifiers import (
    ConstructorId,
    FamilyId,
)
from quivers.qiec.index_maps import IndexMap, IndexMapClause
from quivers.qiec.kinds import NAT, IndexBinder, UserIndexSort
from quivers.qiec.module import QiecModule
from quivers.qiec.reindexed_proofs import reindex_rule_presentation
from quivers.qiec.rules import (
    AxiomOccurrence,
    AxiomSlot,
    Derivation,
    InterpretationDecl,
    Item,
    Judgment,
    JudgmentDecl,
    Premise,
    Rule,
    RuleError,
    RulePresentation,
    closed_derivation_value,
    evaluate_index,
)
from quivers.qiec.terms import Return
from quivers.qiec.types import (
    STRING,
    IndexConstructor,
    IndexLiteral,
    IndexVariable,
    TypeApplication,
)
from quivers.stochastic.forest import build_forest


def test_partial_lexical_category_maps_check_rule_constructors_and_variable_sources():
    identity = PresentationId.derive("Lex")
    family = FamilyId.derive(identity, "span")
    term = UserIndexSort(
        name="Term",
        constructors=("S", "A", "form", "uncovered", "Erase"),
        arities=(0, 0, 0, 0, 2),
    )
    exported = term.with_(name="Lex.Term")
    semantic = UserIndexSort(name="Sem", constructors=("Prop",))
    prop = IndexLiteral(value="Prop", sort=semantic)
    mapping = IndexMap(
        source=exported,
        target=semantic,
        clauses=(
            IndexMapClause(constructor="S", parameters=(), body=prop),
            IndexMapClause(constructor="A", parameters=(), body=prop),
            IndexMapClause(
                constructor="Erase",
                parameters=("left", "right"),
                body=IndexVariable(name="left", sort=semantic),
            ),
        ),
        total=False,
    )
    i, j, k = (IndexVariable(name=name, sort=NAT) for name in ("i", "j", "k"))
    c, f = (IndexVariable(name=name, sort=term) for name in ("c", "f"))
    s, a, form, uncovered = (
        IndexLiteral(value=name, sort=term) for name in ("S", "A", "form", "uncovered")
    )
    indices = tuple(IndexBinder(name=v.name, sort=v.sort) for v in (i, j, c, f))
    rule = Rule(
        id=ConstructorId.derive(identity, "join"),
        name="join",
        telescope=tuple(IndexBinder(name=v.name, sort=v.sort) for v in (i, k, j, f)),
        premises=(
            Premise(judgment=Judgment(family=family, arguments=(i, k, a, f))),
            Premise(judgment=Judgment(family=family, arguments=(k, j, s, form))),
        ),
        conclusion=Judgment(family=family, arguments=(i, j, s, form)),
    )
    source = RulePresentation(
        id=identity,
        name="Lex",
        index_sorts=(term,),
        judgments=(
            JudgmentDecl(
                id=family,
                name="span",
                indices=tuple(binder.with_(refinable=True) for binder in indices),
            ),
        ),
        axioms=(
            AxiomSlot(
                id=ConstructorId.derive(identity, "lex"),
                name="lex",
                telescope=indices,
                judgment=Judgment(family=family, arguments=(i, j, c, f)),
                values=(FieldDef(name="word", type=STRING),),
            ),
        ),
        rules=(rule,),
    )
    args = (mapping, ("noun", "sent"), ("A", "S"), "meaning")
    _, projection = ReindexedDeductionProofs.prepare(source, *args)
    assert projection.presentation.rules[0].conclusion.arguments[-1] == prop

    missing = rule.with_(
        conclusion=rule.conclusion.with_(arguments=(i, j, uncovered, form))
    )
    with pytest.raises(ValueError, match="missing index map clauses for 'uncovered'"):
        ReindexedDeductionProofs.prepare(source.with_(rules=(missing,)), *args)

    erased = IndexConstructor(name="Erase", arguments=(s, f), sort=term)
    leaked = rule.with_(
        conclusion=rule.conclusion.with_(arguments=(i, j, erased, form))
    )
    leaking_source = source.with_(rules=(leaked,))
    with pytest.raises(RuleError, match="category variables 'f'.*outside"):
        ReindexedDeductionProofs.prepare(leaking_source, *args)

    complete = mapping.with_(
        total=True,
        clauses=(
            *mapping.clauses,
            IndexMapClause(constructor="form", parameters=(), body=prop),
            IndexMapClause(constructor="uncovered", parameters=(), body=prop),
        ),
    )
    _, total_projection = ReindexedDeductionProofs.prepare(
        leaking_source, complete, *args[1:]
    )
    assert total_projection.presentation.rules[0].conclusion.arguments[-1] == prop


OPERATIONS = """\
index SourceType = BoolType | FlagType | IntType | Arrow(SourceType, SourceType)
index IRType = Bit | Word | Fn(IRType, IRType)

family Code(t : IRType) : Type
    constructor Callee : String -> Code(Fn(Bit, Word))
    constructor Boolean : String -> Code(Bit)
    constructor Invoke[a : IRType, b : IRType] : Code(Fn(a, b)) * Code(a) -> Code(b)

define emit_callee(label : String) : Code(Fn(Bit, Word)) !{} =
    return Callee(label)

define emit_boolean(label : String) : Code(Bit) !{} =
    return Boolean(label)

define emit_application[a : SourceType, b : SourceType, p : IRType, q : IRType](f : Code(Fn(p, q)), x : Code(p)) : Code(q) !{} =
    return Invoke[p, q](f, x)

define wrong_application[a : SourceType, b : SourceType, p : IRType, q : IRType](f : Code(Fn(p, q)), x : Code(q)) : Code(q) !{} =
    return x
"""


@pytest.fixture(scope="module")
def fixture() -> tuple[QiecModule, RulePresentation, IndexMap]:
    """An application rule and a representation map that conflates flags and booleans."""
    module = load_source(OPERATIONS).qiec
    assert isinstance(module, QiecModule)
    source = next(sort for sort in module.index_sorts if sort.name == "SourceType")
    target = next(sort for sort in module.index_sorts if sort.name == "IRType")
    assert isinstance(source, UserIndexSort) and isinstance(target, UserIndexSort)
    variables = tuple(IndexVariable(name=name, sort=target) for name in ("p", "q"))
    mapping = IndexMap(
        source=source,
        target=target,
        clauses=(
            IndexMapClause(
                constructor="BoolType",
                parameters=(),
                body=IndexLiteral(value="Bit", sort=target),
            ),
            IndexMapClause(
                constructor="FlagType",
                parameters=(),
                body=IndexLiteral(value="Bit", sort=target),
            ),
            IndexMapClause(
                constructor="IntType",
                parameters=(),
                body=IndexLiteral(value="Word", sort=target),
            ),
            IndexMapClause(
                constructor="Arrow",
                parameters=("p", "q"),
                body=IndexConstructor(name="Fn", arguments=variables, sort=target),
            ),
        ),
    )
    identity = PresentationId.derive("source-program")
    family = FamilyId.derive(identity, "Typing")
    a, b = (IndexVariable(name=name, sort=source) for name in ("a", "b"))
    boolean, flag, integer = (
        IndexLiteral(value=kind, sort=source)
        for kind in ("BoolType", "FlagType", "IntType")
    )
    function = IndexConstructor(name="Arrow", arguments=(boolean, integer), sort=source)
    presentation = RulePresentation(
        id=identity,
        name="source_program",
        index_sorts=(source,),
        judgments=(
            JudgmentDecl(
                id=family,
                name="Typing",
                indices=(IndexBinder(name="type", sort=source, refinable=True),),
            ),
        ),
        rules=(
            Rule(
                id=ConstructorId.derive(identity, "application"),
                name="application",
                telescope=(
                    IndexBinder(name=a.name, sort=source),
                    IndexBinder(name=b.name, sort=source),
                ),
                premises=(
                    Premise(
                        judgment=Judgment(
                            family=family,
                            arguments=(
                                IndexConstructor(
                                    name="Arrow", arguments=(a, b), sort=source
                                ),
                            ),
                        )
                    ),
                    Premise(judgment=Judgment(family=family, arguments=(a,))),
                ),
                conclusion=Judgment(family=family, arguments=(b,)),
            ),
        ),
        axioms=tuple(
            AxiomSlot(
                id=ConstructorId.derive(identity, name),
                name=name,
                judgment=Judgment(family=family, arguments=(term,)),
                values=(FieldDef(name="label", type=STRING),),
            )
            for name, term in (
                ("callee", function),
                ("boolean", boolean),
                ("flag", flag),
            )
        ),
    )
    return module, presentation, mapping


def _leaf(presentation: RulePresentation, slot: AxiomSlot) -> Derivation:
    """A closed input occurrence at its axiom's type."""
    return Derivation(
        constructor=slot.id,
        item=Item(
            family=slot.judgment.family,
            arguments=tuple(
                evaluate_index(term, {}) for term in slot.judgment.arguments
            ),
        ),
        values=(slot.name,),
        occurrence=OccurrenceId.derive(presentation.id, slot.name),
    )


def _application(presentation: RulePresentation, argument: AxiomSlot) -> Derivation:
    """An application whose original premise requires a boolean."""
    rule = presentation.rules[0]
    return Derivation(
        constructor=rule.id,
        item=Item(family=rule.conclusion.family, arguments=("IntType",)),
        binding=(("a", "BoolType"), ("b", "IntType")),
        premises=(
            _leaf(presentation, presentation.axioms[0]),
            _leaf(presentation, argument),
        ),
    )


def test_reindexed_proof_folds_at_its_mapped_type(fixture) -> None:
    """A generic PL lowering consumes its mapped indices as ordinary proof indices."""
    module, source, mapping = fixture
    family = source.judgments[0].id
    companion = reindex_rule_presentation(
        source, mapping, {family: (0,)}, name="lowering"
    )
    proof = _application(source, source.axioms[1])
    projected = companion.project(proof)
    assert projected.item == Item(
        family=companion.families[family], arguments=("IntType", "Word")
    )
    assert tuple(child.values for child in projected.premises) == (
        ("callee",),
        ("boolean",),
    )
    assert tuple(child.occurrence for child in projected.premises) == tuple(
        child.occurrence for child in proof.premises
    )
    resolved = closed_derivation_value(companion.presentation, projected)
    assert isinstance(resolved.result_type, TypeApplication)
    families, constructors = companion.presentation.declarations()
    module = module.with_(
        families=(*module.families, *families),
        constructors=(*module.constructors, *constructors),
    )
    operations = {operation.name: operation.id for operation in module.computations}
    named = (
        *zip(
            source.axioms, ("emit_callee", "emit_boolean", "emit_boolean"), strict=True
        ),
        (source.rules[0], "emit_application"),
    )
    interpretation = InterpretationDecl(
        id=InterpretationId.derive(companion.presentation.id, "emit"),
        presentation=companion.presentation.id,
        operations=tuple(
            (companion.constructors[declaration.id], operations[name])
            for declaration, name in named
        ),
    )
    output = companion.presentation.judgments[0].indices[1]
    assert isinstance(output, IndexBinder)
    carrier = TypeApplication(
        constructor=module.families[0].type_constructor,
        arguments=(IndexVariable(name=output.name, sort=output.sort),),
    )
    lowered = lower_closed_interpretation(
        module,
        companion.presentation,
        interpretation,
        name="emit",
        carriers={companion.families[family]: carrier},
    )
    runtime = Evaluator().evaluate(Return(value=resolved))
    result = run_named(
        lowered,
        lowered.computations[-1].name,
        arguments=(runtime,),
        static_arguments=resolved.result_type.arguments,
    ).value
    assert isinstance(result, RuntimeConstructor)
    assert result.constructor == next(
        constructor.id
        for constructor in module.constructors
        if constructor.name == "Invoke"
    )
    assert result.result_type == carrier.with_(
        arguments=(IndexLiteral(value="Word", sort=mapping.target),)
    )
    rejected = interpretation.with_(
        operations=(
            *interpretation.operations[:-1],
            (
                companion.constructors[source.rules[0].id],
                operations["wrong_application"],
            ),
        ),
    )
    with pytest.raises(KernelError, match="does not match the closed interpretation"):
        lower_closed_interpretation(
            module,
            companion.presentation,
            rejected,
            name="emit",
            carriers={companion.families[family]: carrier},
        )


def test_reindex_preserves_distinctions_erased_by_the_map(fixture) -> None:
    """Equal target representations do not make unequal source types admissible."""
    _, source, mapping = fixture
    family = source.judgments[0].id
    companion = reindex_rule_presentation(
        source, mapping, {family: (0,)}, name="lowering"
    )
    flag = source.axioms[2]
    assert companion.project(_leaf(source, flag)).item.arguments == ("FlagType", "Bit")
    leaves = tuple(_leaf(source, slot) for slot in (source.axioms[0], flag))
    forest = build_forest(
        companion.presentation,
        tuple(
            AxiomOccurrence(
                slot=companion.constructors[leaf.constructor],
                occurrence=leaf.occurrence,
                values=leaf.values,
            )
            for leaf in leaves
        ),
    )
    assert set(forest.items) == {companion.project(leaf).item for leaf in leaves}
    with pytest.raises(RuleError, match="premise at the wrong indices"):
        companion.project(_application(source, flag))


def test_reindex_refuses_unspecialized_axiom_slots(fixture) -> None:
    """Axiom types must fix the index that the operation will interpret."""
    _, source, mapping = fixture
    family = source.judgments[0].id
    generic = AxiomSlot(
        id=ConstructorId.derive(source.id, "generic"),
        name="generic",
        telescope=(IndexBinder(name="a", sort=mapping.source),),
        judgment=Judgment(
            family=family, arguments=(IndexVariable(name="a", sort=mapping.source),)
        ),
    )
    with pytest.raises(RuleError, match="fixed source index in axiom 'generic'"):
        reindex_rule_presentation(
            source.with_(axioms=(generic,)), mapping, {family: (0,)}, name="lowering"
        )


def test_reindex_refuses_unbound_conclusion_image(fixture) -> None:
    """A rule must recover each conclusion image from the mapped premises."""
    _, source, mapping = fixture
    family = source.judgments[0].id
    erased = mapping.with_(
        clauses=tuple(
            clause.with_(body=IndexLiteral(value="Word", sort=mapping.target))
            if clause.constructor == "Arrow"
            else clause
            for clause in mapping.clauses
        )
    )
    with pytest.raises(dx.ValidationError, match=r"b_image.*which no premise binds"):
        reindex_rule_presentation(source, erased, {family: (0,)}, name="lowering")
