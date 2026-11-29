"""Typed query aliases reuse the checked score declarations."""

from math import log
from pathlib import Path

import pytest
import torch

from quivers.cli.migrations import compose_migration
from quivers.dsl import Compiler, module_to_source, parse
from quivers.dsl.ast_nodes import DefineDecl, QiecRelationScoreDecl
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_tooling import qiec_bindings
from quivers.qiec import (
    LOG_WEIGHT,
    REAL,
    CoreRuntimeProvider,
    ExecutionFailure,
    FixedRelationRequest,
    FixedRelationRuntimeProvider,
    ParameterId,
    QiecModule,
    RuntimeConfiguration,
    TreeStringGraphRequest,
    TreeStringGraphRuntimeProvider,
    discharge_module,
    dumps,
    loads,
    run_named,
)
from quivers.transpile import project_for_target

_MODULE = "score_binding_test"
_SOURCE = (
    Path(__file__).resolve().parents[2] / "docs/examples/qiec/typed-score-bindings.qvr"
).read_text(encoding="utf-8")
_TOPOLOGY = _SOURCE.split("#! Pair weight", 1)[0]
_LEGACY = """\
#! Pair weight for the fixed channel.
relation_score pair : Real [operation=pair_weight, relation=edit]
string_graph_score evidence : Real [operation=tree_partition, graph=chain]
relation_score likelihood : LogWeight [operation=conditional_log_prob]
"""


def _compiler(source):
    compiler = Compiler(parse(source), module_name=_MODULE, file_path="scores.qvr")
    compiler.compile()
    return compiler


def _trace(execution):
    return tuple(
        (event.sequence, event.event, event.computation, dict(event.detail))
        for event in execution.trace
    )


def test_typed_score_bindings_keep_wire_trace_providers_and_gradients():
    migrate = compose_migration("legacy-score-heads", "HEAD")
    legacy = migrate((_TOPOLOGY + _LEGACY).encode()).decode()
    aliases = _SOURCE
    assert module_to_source(parse(aliases)) == module_to_source(parse(legacy))

    def outline(source):
        return tuple(
            (binding.name, binding.kind) for binding in qiec_bindings(parse(source))
        )

    assert outline(aliases) == outline(legacy)

    baseline_compiler, alias_compiler = map(_compiler, (legacy, aliases))
    baseline = baseline_compiler.qiec_module
    module = alias_compiler.qiec_module
    assert baseline is not None and module is not None
    assert dumps(module) == dumps(baseline)
    decoded = loads(dumps(module))
    assert isinstance(decoded, QiecModule)
    assert alias_compiler.relation_specs == baseline_compiler.relation_specs
    assert alias_compiler.string_graph_specs == baseline_compiler.string_graph_specs

    relation = alias_compiler.relation_specs["edit"]
    graph = alias_compiler.string_graph_specs["chain"]
    pair = FixedRelationRequest(
        relation=relation,
        operation="pair_weight",
        words=((0,), (1,)),
        max_states=60,
        max_work=180,
    )
    partition = TreeStringGraphRequest(
        graph=graph, variable="source", max_states=60, max_work=180
    )
    conditional = pair.with_(operation="conditional_log_prob")
    same = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
    different = torch.nn.Parameter(torch.tensor(0.25, dtype=torch.float64))
    parameters = {
        ParameterId.derive(_MODULE, "relation_weights", "one"): same.new_tensor(1),
        ParameterId.derive(_MODULE, "relation_weights", "same"): same,
        ParameterId.derive(_MODULE, "relation_weights", "different"): different,
    }
    runtime = RuntimeConfiguration(
        selections=(),
        providers=(
            CoreRuntimeProvider(),
            FixedRelationRuntimeProvider.for_score("pair", pair, parameters),
            TreeStringGraphRuntimeProvider.for_score("evidence", partition, parameters),
            FixedRelationRuntimeProvider.for_score(
                "likelihood", conditional, parameters
            ),
        ),
    )
    for entry, type_, expected, derivative in (
        ("invoke", REAL, 0.25, (0, 1)),
        ("evidence", REAL, 0.75, (1, 1)),
        ("likelihood", LOG_WEIGHT, log(1 / 3), (-4 / 3, 8 / 3)),
    ):
        previous = run_named(baseline, entry, runtime=runtime)
        actual = run_named(decoded, entry, runtime=runtime)
        assert actual.result_type == previous.result_type == type_
        assert _trace(actual) == _trace(previous)
        assert actual.value.item() == previous.value.item() == pytest.approx(expected)
        gradient = torch.autograd.grad(actual.value, (same, different))
        assert tuple(term.item() for term in gradient) == pytest.approx(derivative)

    wrong = pair.with_(operation="path_entropy")
    wrong_runtime = RuntimeConfiguration(
        selections=(),
        providers=(
            CoreRuntimeProvider(),
            FixedRelationRuntimeProvider.for_score("pair", wrong, parameters),
        ),
    )
    with pytest.raises(ExecutionFailure, match="different declared operation"):
        run_named(decoded, "pair", runtime=wrong_runtime)

    for target in ("stan", "bugs", "jags"):
        expected = project_for_target(baseline, discharge_module(baseline), target)
        actual = project_for_target(decoded, discharge_module(decoded), target)
        assert actual.obstacles == expected.obstacles


def test_typed_score_recipe_coexists_with_a_static_program_specialization():
    source = """\
object Letters : FinSet 2
object Row : FinSet 3
object Out : Real 1

relation channel [algebra=markov, states=1]
    input Letters
    output Letters
    initial 0 [weight=one]
    final 0 [weight=one]

program pair_weight[A : Type](x : A) : Row -> Out
    return x

define old = pair_weight[Real](channel)
export old
"""
    alias = "define pair : Real = pair_weight(channel)\n"
    legacy = "relation_score pair : Real [operation=pair_weight, relation=channel]\n"
    syntax = parse(source + alias)
    assert any(
        isinstance(item, DefineDecl) and item.name == "old"
        for item in syntax.statements
    )
    assert any(
        isinstance(item, QiecRelationScoreDecl) and item.name == "pair"
        for item in syntax.statements
    )
    new = Compiler(syntax, module_name=_MODULE, file_path="scores.qvr")
    program = new.compile()
    assert tuple(
        param.name for param in program.morphism.input_contract.parameters
    ) == ("channel",)
    migrate = compose_migration("legacy-score-heads", "HEAD")
    old = _compiler(migrate((source + legacy).encode()).decode())
    assert dumps(new.qiec_module) == dumps(old.qiec_module)


def test_score_operation_name_does_not_change_ordinary_morphism_resolution():
    source = """\
object Cell : FinSet 2
define tree_partition = identity(Cell)
contraction pair_weight(f : Cell -> Cell, g : Cell -> Cell) : Cell -> Cell [rule=product_fuzzy, wiring="ab, bc -> ac"]
define ordinary = pair_weight(tree_partition, tree_partition)
export ordinary
"""
    score = """\
define separate : Real = pair_weight()
define separate_graph : Real = tree_partition()
"""
    ordinary = Compiler(parse(source), module_name=_MODULE).compile()
    with_score = Compiler(parse(score + source), module_name=_MODULE).compile()
    assert torch.equal(ordinary.morphism.tensor, with_score.morphism.tensor)
    assert ordinary.morphism.domain == with_score.morphism.domain
    assert ordinary.morphism.codomain == with_score.morphism.codomain


@pytest.mark.parametrize(
    ("old", "new"),
    (
        (
            "relation_score entropy : Real [operation=path_entropy]",
            "define entropy : Real = path_entropy()",
        ),
        (
            "relation_score cost : Real [operation=expected_path_cost, relation=edit]",
            "define cost : Real = expected_path_cost(edit)",
        ),
        (
            "string_graph_score odds : LogWeight [operation=tree_log_prob, graph=chain]",
            "define odds : LogWeight = tree_log_prob(chain)",
        ),
        (
            "string_graph_score external : Real [operation=tree_partition]",
            "define external : Real = tree_partition()",
        ),
    ),
)
def test_all_other_score_operations_normalize_to_the_same_source(old, new):
    migrate = compose_migration("legacy-score-heads", "HEAD")
    migrated = migrate((old + "\n").encode()).decode()
    assert module_to_source(parse(migrated)) == module_to_source(parse(new + "\n"))
    assert module_to_source(parse(migrated)) == new + "\n"


@pytest.mark.parametrize(
    ("expression", "diagnostic", "message"),
    (
        ("pair_weight(chain)", "qiec-relation-score", "unknown authored relation"),
        (
            "tree_partition(edit)",
            "qiec-string-graph-score",
            "unknown authored string graph",
        ),
        ("conditional_log_prob()", "qiec-relation-score", "requires a LogWeight"),
        ("tree_log_prob(chain)", "qiec-string-graph-score", "requires a LogWeight"),
    ),
)
def test_score_bindings_keep_located_refusals(expression, diagnostic, message):
    with pytest.raises(QiecDiagnosticError, match=message) as caught:
        _compiler(_TOPOLOGY + f"define invalid : Real = {expression}\n").qiec_module
    assert caught.value.code == diagnostic
    assert caught.value.line == len(_TOPOLOGY.splitlines()) + 1
