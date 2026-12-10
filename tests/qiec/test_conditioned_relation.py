"""Independent path counts for a live weighted spelling channel."""

import json
from pathlib import Path

import didactic.api as dx
import pytest
import torch

from quivers import FinSet, StringSet
from quivers.core.algebras import LOG_PROB, MARKOV
from quivers.core.relations import (
    EPSILON,
    Arc,
    Boundary,
    RelationLimitError,
    RelationTopology,
)
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    LOG_WEIGHT,
    REAL,
    ConditionedRelation,
    ConditionedRelationRuntimeProvider,
    CoreRuntimeProvider,
    ExecutionFailure,
    ParameterId,
    RationalRelationSpec,
    RelationTapeWord,
    RuntimeConfiguration,
    dumps,
    loads,
    run_named,
)


def _spelling(algebra):
    canonical = "followed"
    observed = "folowed"
    symbols = {letter: i for i, letter in enumerate(sorted(set(canonical)))}
    letter_l = symbols["l"]
    tapes = (
        StringSet(alphabet=FinSet(name="CanonicalLetter", cardinality=len(symbols))),
        StringSet(alphabet=FinSet(name="ObservedLetter", cardinality=len(symbols))),
    )
    arcs = tuple(
        arc
        for state in (0, 1)
        for arc in (
            *(
                Arc(source=state, target=state, labels=(symbol, symbol), weight=0)
                for symbol in symbols.values()
            ),
            Arc(source=state, target=state, labels=(letter_l, EPSILON), weight=1),
            Arc(source=state, target=state, labels=(letter_l, EPSILON), weight=2),
        )
    ) + (Arc(source=0, target=1, labels=(EPSILON, letter_l), weight=3),)
    topology = RelationTopology(
        tapes=tapes,
        input_tapes=1,
        n_states=2,
        arcs=arcs,
        initial=(Boundary(state=0, weight=4),),
        final=(Boundary(state=0, weight=4), Boundary(state=1, weight=4)),
        weight_names=("copy", "delete", "tied_delete", "insert", "boundary"),
    )
    owners = tuple(
        ParameterId.derive("spelling", name)
        for name in ("copy", "delete", "insert", "boundary")
    )
    copy, delete, insert, boundary = owners
    relation = RationalRelationSpec.of(
        topology, algebra, (copy, delete, delete, insert, boundary)
    )
    words = tuple(
        RelationTapeWord(
            tape=tape,
            alphabet=relation.tapes[tape],
            symbols=tuple(symbols[letter] for letter in word),
        )
        for tape, word in enumerate((canonical, observed))
    )
    return (
        ConditionedRelation(
            relation=relation, tapes=words, max_states=1024, max_work=4096
        ),
        tuple(int(EPSILON in arc.labels) for arc in arcs),
        owners,
    )


def _oracle(probabilities):
    copy, delete, insert, boundary = probabilities.unbind()
    # Two choices for which l to delete, each with two parallel deletion arcs.
    one_edit = 4 * copy**7 * delete
    # Both l's are deleted. Insert at any of the three positions between o's.
    three_edits = 12 * copy**6 * delete**2 * insert
    # For all outputs, each l is copied or deleted in two ways. One insertion
    # is possible at any of the nine boundaries of the eight-letter input.
    total = copy**6 * (copy + 2 * delete) ** 2 * (1 + 9 * insert)
    return (
        boundary**2 * (one_edit + three_edits),
        ((one_edit + three_edits) / total).log(),
        (one_edit + 3 * three_edits) / (one_edit + three_edits),
    )


@pytest.mark.parametrize("algebra", (MARKOV, LOG_PROB))
def test_spelling_path_sum_normalization_edits_and_live_gradients(algebra):
    query, edits, owners = _spelling(algebra)
    decoded = loads(dumps(query))
    assert isinstance(decoded, ConditionedRelation) and decoded == query
    assert decoded.weight_owners == owners
    assert decoded.path_sum_type == (REAL if algebra is MARKOV else LOG_WEIGHT)
    work = decoded.work
    for values in ((0.1, -1.2, -2.0, 1.7), (-0.4, -0.7, -1.2, 1.1)):
        logits = torch.tensor(values, requires_grad=True, dtype=torch.float64)
        probabilities = logits.sigmoid()
        weights = probabilities if algebra is MARKOV else probabilities.log()
        pair = decoded.path_sum(weights)
        expected = _oracle(probabilities)
        actual = (
            pair if algebra is MARKOV else pair.exp(),
            decoded.conditional_log_prob(weights),
            decoded.expected_edit_count(weights, edits),
        )
        for result, target in zip(actual, expected, strict=True):
            torch.testing.assert_close(result, target)
            actual_grad = torch.autograd.grad(result, logits, retain_graph=True)[0]
            target_grad = torch.autograd.grad(target, logits, retain_graph=True)[0]
            torch.testing.assert_close(actual_grad, target_grad)
        tail = decoded.expected_arc_counts(weights)
        assert len(tail.arc_ids) < len(decoded.relation.arcs)
        assert decoded.work is work


def test_rejects_tape_position_nominal_alphabet_and_symbol_mismatch():
    query, _, _ = _spelling(MARKOV)
    canonical, observed = query.tapes
    with pytest.raises(dx.ValidationError, match="expected tape 0"):
        query.with_(tapes=(observed, canonical))
    with pytest.raises(dx.ValidationError, match="expects alphabet 'CanonicalLetter'"):
        query.with_(tapes=(canonical.with_(alphabet=observed.alphabet), observed))
    with pytest.raises(dx.ValidationError, match="invalid ObservedLetter symbol"):
        observed.with_(symbols=(observed.alphabet[1],))


def test_rejects_incompatible_weights_and_edit_carrier():
    query, edits, _ = _spelling(MARKOV)
    weights = torch.ones(len(query.weight_owners))
    with pytest.raises(ValueError, match="one scalar per original weight identity"):
        query.path_sum(weights.unsqueeze(0))
    with pytest.raises(TypeError, match="dense floating-point weight vector"):
        query.path_sum(weights.to(torch.long))
    with pytest.raises(ValueError, match="nonnegative integer per original arc"):
        query.expected_edit_count(weights, (*edits[:-1], -1))


def test_zero_pair_mass_and_absent_edit_posterior_are_distinct():
    query, edits, _ = _spelling(MARKOV)
    weights = torch.tensor([0.5, 0.0, 0.1, 1.0], dtype=torch.float64)
    torch.testing.assert_close(query.path_sum(weights), weights.new_zeros(()))
    assert torch.isneginf(query.conditional_log_prob(weights))
    with pytest.raises(ValueError, match="positive finite normalizer"):
        query.expected_edit_count(weights, edits)


def test_output_normalization_applies_the_declared_work_budget():
    query, _, _ = _spelling(MARKOV)
    weights = torch.tensor([0.5, 0.1, 0.1, 1.0])
    bounded = query.with_(max_work=query.work.candidate_arcs)
    torch.testing.assert_close(bounded.path_sum(weights), query.path_sum(weights))
    with pytest.raises(RelationLimitError, match="work"):
        bounded.conditional_log_prob(weights)


def _checked_module(weight_type, result_type, weight_expression="weights"):
    source = f"""
handler spelling for Compute[{weight_type}, {result_type}] : {result_type} -> {result_type} [coverage=total, forwards=none, implementation=foreign]
    apply(weights : {weight_type}) resumes 1

define evaluate(weights : {weight_type}) : {result_type} !{{}} =
    with instance channel : Compute[{weight_type}, {result_type}] in
        handle channel with spelling in
            let result <- perform channel.apply({weight_expression})
            return result
"""
    compiler = Compiler(
        parse(source), module_name="spelling_runtime_test", file_path="spelling.qvr"
    )
    compiler.compile()
    assert compiler.qiec_module is not None
    return compiler.qiec_module


@pytest.mark.parametrize(
    "operation, algebra, output, oracle_index",
    (
        ("path_sum", MARKOV, "Real", 0),
        ("path_sum", LOG_PROB, "LogWeight", 0),
        ("conditional_log_prob", MARKOV, "LogWeight", 1),
        ("conditional_log_prob", LOG_PROB, "LogWeight", 1),
        ("expected_edit_count", MARKOV, "Real", 2),
        ("expected_edit_count", LOG_PROB, "Real", 2),
    ),
)
def test_checked_program_passes_live_weights_to_sparse_provider(
    operation, algebra, output, oracle_index
):
    query, edits, _ = _spelling(algebra)
    decoded = loads(dumps(query))
    provider = ConditionedRelationRuntimeProvider(
        decoded,
        handler_name="spelling",
        operation=operation,
        edits=edits if operation == "expected_edit_count" else None,
    )
    scalar = "Real" if algebra is MARKOV else "LogWeight"
    weight_expression = "sigmoid(weights)" if algebra is MARKOV else "weights"
    module = _checked_module(f"{scalar}[Fin 4]", output, weight_expression)
    runtime = RuntimeConfiguration(
        selections=(), providers=(CoreRuntimeProvider(), provider)
    )
    logits = torch.tensor(
        [0.1, -1.2, -2.0, 1.7], requires_grad=True, dtype=torch.float64
    )
    probabilities = logits.sigmoid()
    weights = logits if algebra is MARKOV else probabilities.log()
    result = run_named(module, "evaluate", (weights,), runtime=runtime)
    target = _oracle(probabilities)[oracle_index]
    if operation == "path_sum" and algebra is LOG_PROB:
        target = target.log()
    assert result.result_type == (REAL if output == "Real" else LOG_WEIGHT)
    torch.testing.assert_close(result.value, target)
    derivative = torch.autograd.grad(result.value, logits, retain_graph=True)[0]
    assert torch.count_nonzero(derivative) >= 2
    torch.testing.assert_close(derivative, torch.autograd.grad(target, logits)[0])


def test_provider_rejects_handler_of_wrong_weight_type():
    query, _, _ = _spelling(MARKOV)
    module = _checked_module("Real[Fin 3]", "Real")
    runtime = RuntimeConfiguration(
        selections=(),
        providers=(
            CoreRuntimeProvider(),
            ConditionedRelationRuntimeProvider(
                query, handler_name="spelling", operation="path_sum"
            ),
        ),
    )
    with pytest.raises(ExecutionFailure, match="incompatible fixed relation handler"):
        run_named(module, "evaluate", (torch.ones(3),), runtime=runtime)


def test_portable_conditioning_keeps_the_two_layers_coordinate_spaces():
    pytest.importorskip("lairs")
    from quivers.experiments.layers import LayersSnapshot, TokenAlignment

    fixture = (
        Path(__file__).parents[1]
        / "experiments"
        / "fixtures"
        / "reading-times.layers-records.json"
    )
    snapshot = LayersSnapshot.from_records(json.loads(fixture.read_text()))
    link = snapshot.token_alignment(
        "at://did:web:example.org/pub.layers.alignment.alignment/normalization"
    )
    assert isinstance(link, TokenAlignment)
    views = (link.source, link.target)
    texts = tuple(tuple(token.text for token in view.source.tokens) for view in views)
    assert (texts[0][6], texts[1][6]) == ("followed", "folowed")
    names = ("ParserWord", "PresentationWord")
    vocabularies = tuple(
        {word: i for i, word in enumerate(dict.fromkeys(tape))} for tape in texts
    )
    domains = tuple(
        StringSet(alphabet=FinSet(name=name, cardinality=len(vocabulary)))
        for name, vocabulary in zip(names, vocabularies, strict=True)
    )
    encoded = tuple(
        tuple(vocabulary[word] for word in tape)
        for vocabulary, tape in zip(vocabularies, texts, strict=True)
    )
    changed = tuple(int(left != right) for left, right in zip(*texts, strict=True))
    arcs = tuple(
        Arc(source=i, target=i + 1, labels=pair, weight=changed[i])
        for i, pair in enumerate(zip(*encoded, strict=True))
    )
    topology = RelationTopology(
        tapes=domains,
        input_tapes=1,
        n_states=len(arcs) + 1,
        arcs=arcs,
        initial=(Boundary(state=0, weight=0),),
        final=(Boundary(state=len(arcs), weight=0),),
        weight_names=("unit", "spelling"),
    )
    relation = RationalRelationSpec.of(
        topology,
        MARKOV,
        tuple(
            ParameterId.derive("layers-pair", name) for name in topology.weight_names
        ),
    )
    axes = tuple(view.qiec_axis().extent for view in views)
    tapes = tuple(
        RelationTapeWord(
            tape=i,
            alphabet=relation.tapes[i],
            symbols=symbols,
            coordinates=axes[i],
        )
        for i, symbols in enumerate(encoded)
    )
    query = ConditionedRelation(
        relation=relation, tapes=tapes, tape_axes=axes, max_states=128, max_work=128
    )
    decoded = loads(dumps(query))
    assert isinstance(decoded, ConditionedRelation)
    assert tuple(tape.coordinates for tape in decoded.tapes) == axes
    assert axes[0].value == axes[1].value and axes[0] != axes[1]
    torch.testing.assert_close(
        decoded.expected_edit_count(torch.tensor([1.0, 0.5]), changed),
        torch.tensor(float(sum(changed))),
    )
    with pytest.raises(dx.ValidationError, match="different extent"):
        decoded.tapes[0].with_(symbols=())
    with pytest.raises(dx.ValidationError, match="coordinate-space mismatch on tape 1"):
        decoded.with_(tapes=(tapes[0], tapes[1].with_(coordinates=axes[0])))
