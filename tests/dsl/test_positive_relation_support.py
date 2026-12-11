"""Positive support of an authored relation, including a study spelling image."""

from __future__ import annotations

from itertools import product

import pytest
import torch

from quivers.core.algebras import LOG_PROB, MARKOV
from quivers.core.objects import FinSet, StringSet
from quivers.core.relations import (
    Arc,
    Boundary,
    RationalRelation,
    RelationLimitError,
    RelationTopology,
    positive_support,
)
from quivers.dsl import (
    Compiler,
    QiecDiagnosticError,
    check_module_language,
    loads,
    parse,
)
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.qiec import (
    CoreRuntimeProvider,
    FixedRelationRuntimeProvider,
    FixedTransformedRelationRequest,
    ParameterId,
    RuntimeConfiguration,
    dumps,
    loads as load_wire,
    run_named,
)
from quivers.qiec.entries import invoke_entry


_MODULES = {
    "contract": """\
export signature Study
    alphabet Sigma [decoding=unique]
    alphabet Gamma
    relation spelling [algebra=markov]
        input Gamma
        output Sigma

hole Data : Study
""",
    "example": """\
export object Sigma : {a, b, c}
export object Gamma : {x, y, z}

export relation spelling [algebra=markov]
    input Gamma
    output Sigma
    state start, stop
    initial start [weight=1.0]
    arc start -> stop [labels=(x, a), weight=1e-300]
    arc start -> stop [labels=(y, a), weight=1.0]
    arc start -> stop [labels=(z, b), weight=0.0]
    final stop [weight=1.0]
""",
}


_SOURCE = """\
import contract
import Data

relation alternatives [algebra=markov]
    output Data.Gamma
    state start, step, stop
    initial start [weight=1.0]
    arc start -> step [labels=(eps), weight=1.0]
    arc step -> start [labels=(eps), weight=1.0]
    for token in Data.Gamma
        arc step -> stop [labels=(token), weight=prefer]
    final stop [weight=1.0]

relation expressible = support(join(alternatives, closure(Data.spelling), 0, 0))

relation perceive [algebra=markov]
    input Data.Sigma
    output Data.Sigma
    state start, stop
    initial start [weight=1.0]
    for x in Data.Sigma, y in Data.Sigma
        arc start -> stop [labels=(x, y), weight=move]
    final stop [weight=1.0]

relation filtered = join(perceive, expressible, 1, 0, keep_shared=true)

export define mass(word : String, prefer : Real) : Real !{} =
    expressible.weight(expressible.tape0(word), {prefer=prefer}, {states=100, work=1000, closure=0})

export define filtered_mass(prefer : Real, move : Real) : Real !{} =
    filtered.weight(filtered.tape0("c"), filtered.any1, {prefer=prefer, move=move}, {states=100, work=1000, closure=0})

export define perception(word : String, move : Real) : Real !{} =
    perceive.weight(perceive.tape0("c"), perceive.tape1(word), {move=move}, {states=100, work=1000, closure=0})

export define restricted(word : String, move : Real) : Real !{} =
    filtered.weight(filtered.tape0("c"), filtered.tape1(word), {prefer=0.5, move=move}, {states=100, work=1000, closure=0})

export define counts() : Real !{} =
    let c <- filtered.expected_counts(filtered.tape0("c"), filtered.any1, {prefer=0.5, move=0.25}, {states=100, work=1000, closure=0})
    return c.prefer + 2.0 * c.move

export define support_counts() : Real !{} =
    let c <- expressible.expected_counts(expressible.tape0("a"), {prefer=0.5}, {states=100, work=1000, closure=0})
    return c.prefer
"""


def test_positive_support_under_abstract_study_spelling() -> None:
    abstract = interpret_source(_SOURCE, loader=MappingLoader(_MODULES))
    assert check_module_language(abstract) is not None
    module = loads(_SOURCE + "\nlink Data = example\n", modules=_MODULES).qiec
    assert module is not None
    restored = load_wire(dumps(module))
    for word, preference, expected in (
        ("a", 0.5, 1.0),
        ("a", 0.0, 0.0),
        ("a", 1e-300, 1.0),
        ("b", 0.5, 0.0),
        ("c", 0.5, 0.0),
        ("", 0.5, 0.0),
        ("aa", 0.5, 0.0),
        ("a", 0.5, 1.0),
    ):
        assert (
            float(invoke_entry(restored, "mass", (word, preference)).value) == expected
        )
    assert float(invoke_entry(restored, "filtered_mass", (0.5, 0.25)).value) == 0.25
    assert float(invoke_entry(restored, "filtered_mass", (0.0, 0.25)).value) == 0.0
    move = 1.0 / 3.0
    raw = {
        word: float(invoke_entry(restored, "perception", (word, move)).value)
        for word in ("a", "b", "c")
    }
    assert sum(raw.values()) == 1.0
    assert raw["b"] == move
    assert float(invoke_entry(restored, "restricted", ("b", move)).value) == 0.0
    assert float(invoke_entry(restored, "restricted", ("a", move)).value) == raw["a"]
    assert float(invoke_entry(restored, "filtered_mass", (0.5, move)).value) == move
    assert float(invoke_entry(restored, "counts").value) == 2.0
    assert float(invoke_entry(restored, "support_counts").value) == 0.0


def test_support_refuses_a_two_tape_relation_before_binding() -> None:
    source = "import contract\nimport Data\nrelation invalid = support(Data.spelling)\n"
    abstract = interpret_source(source, loader=MappingLoader(_MODULES))
    with pytest.raises(
        QiecDiagnosticError, match="support requires a one-tape relation"
    ):
        check_module_language(abstract)


def test_positive_support_keeps_products_that_underflow() -> None:
    module = loads(
        """\
object Sigma : {a}

relation support [algebra=markov]
    output Sigma
    state start, stop
    initial start [weight=1.0]
    arc start -> stop [labels=(a), weight=tiny]
    final stop [weight=tiny]

relation recognized = support(support)

export define mass(tiny : Real) : Real !{} =
    recognized.weight(recognized.tape0("a"), {tiny=tiny}, {states=100, work=1000, closure=0})
"""
    ).qiec
    assert module is not None
    assert float(invoke_entry(module, "mass", (1e-300,)).value) == 1.0
    assert float(invoke_entry(module, "mass", (0.0,)).value) == 0.0


@pytest.mark.parametrize(
    "recipe", ("support(primitive)", "support(union(primitive, primitive))")
)
def test_fixed_relation_scores_rebuild_support_after_weights_change(
    recipe: str,
) -> None:
    syntax = parse(
        f"""\
object Sigma : {{a}}
relation primitive [algebra=markov]
    output Sigma
    state start, stop
    initial start [weight=one]
    arc start -> stop [labels=(a), weight=live]
    final stop [weight=one]
relation recognized = {recipe}
define score : Real = pair_weight(recognized)
"""
    )
    compiler = Compiler(syntax, module_name="fixed_support", file_path="support.qvr")
    compiler.compile()
    module = compiler.qiec_module
    assert module is not None
    request = FixedTransformedRelationRequest(
        relation=compiler.transformed_relation_specs["recognized"],
        words=((0,),),
        max_states=100,
        max_work=1000,
    )
    live = torch.tensor(0.125, dtype=torch.float64)
    parameters = {
        ParameterId.derive("fixed_support", "relation_weights", "one"): live.new_tensor(
            1.0
        ),
        ParameterId.derive("fixed_support", "relation_weights", "live"): live,
    }
    provider = FixedRelationRuntimeProvider.for_score("score", request, parameters)
    runtime = RuntimeConfiguration(
        selections=(), providers=(CoreRuntimeProvider(), provider)
    )
    for weight, expected in ((0.125, 1.0), (0.0, 0.0), (0.5, 1.0)):
        live.fill_(weight)
        assert float(run_named(module, "score", runtime=runtime).value) == expected


@pytest.mark.parametrize("algebra", (MARKOV, LOG_PROB))
def test_single_path_for_a_language_with_overlapping_accepting_paths(algebra) -> None:
    tape = StringSet(alphabet=FinSet(name="binary", cardinality=2))
    edges = (
        (0, 0, 0, 0),
        (0, 0, 1, 0),
        (0, 1, 1, 0),
        (0, 1, 1, 0),
        (1, 1, None, 0),
        (1, 2, 0, 0),
        (1, 2, 1, 0),
        (0, 2, 1, 1),
    )
    topology = RelationTopology(
        tapes=(tape,),
        n_states=3,
        input_tapes=1,
        weight_names=("positive", "zero"),
        arcs=tuple(
            Arc(source=source, target=target, labels=(label,), weight=weight)
            for source, target, label, weight in edges
        ),
        initial=(Boundary(state=0, weight=0), Boundary(state=1, weight=1)),
        final=(Boundary(state=2, weight=0), Boundary(state=0, weight=1)),
    )
    values = (-2.0, -float("inf")) if algebra is LOG_PROB else (0.25, 0.0)
    operand = RationalRelation(topology, torch.tensor(values), algebra=algebra)
    result = positive_support(operand, max_states=5, max_work=200)
    assert result.topology.tapes == (tape,)
    assert result.topology.input_tapes == 1
    assert result.algebra is algebra
    assert all(arc.labels[0] is not None for arc in result.topology.arcs)
    assert len({(arc.source, arc.labels) for arc in result.topology.arcs}) == len(
        result.topology.arcs
    )
    for length in range(5):
        for word in product(range(2), repeat=length):
            expected = algebra.unit if length >= 2 and word[-2] == 1 else algebra.zero
            assert float(result.weight((word,))) == expected

    with pytest.raises(RelationLimitError, match="support exceeds max_states"):
        positive_support(operand, max_states=3, max_work=200)
    with pytest.raises(RelationLimitError, match="support exceeds max_work"):
        positive_support(operand, max_states=5, max_work=15)
