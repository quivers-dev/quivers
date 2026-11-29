"""Checked directed arborescences against literal parent assignments."""

from itertools import product
from math import inf

import pytest
import torch

from quivers._positions import map_positions
from quivers.core._directed_tree import directed_tree_log_partition
from quivers.dsl import loads as load_source, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_tooling import target_diagnostics
from quivers.modeling import Model, VariationalMethod
from quivers.qiec import QiecModule, dumps, loads, run_program
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.numbers import NumberDomain
from quivers.transpile import UnsupportedConstruct, available_targets, transpile


SOURCE = """object Start : FinSet 1
object Result : Real 1

program tree[n : Nat](scores : Tensor[Real]([n, n]), root : Int, mask : Tensor[Bool]([n, n])) : Start -> Result
    let mass = directed_tree_log_partition(scores, root, mask)
    let result = weight_value(mass)
    return result

export tree
"""


def _arborescences(scores, root, mask):
    children = tuple(node for node in range(len(scores)) if node != root)
    admissible = tuple(
        tuple(
            parent
            for parent in range(len(scores))
            if parent != child
            and mask[parent, child]
            and torch.isfinite(scores[parent, child])
        )
        for child in children
    )
    terms = []
    edges = []
    for choices in product(*admissible):
        parents = dict(zip(children, choices, strict=True))
        for child in children:
            visited = set()
            while child != root and child not in visited:
                visited.add(child)
                child = parents[child]
            if child != root:
                break
        else:
            arcs = tuple(zip(choices, children, strict=True))
            edges.append(arcs)
            terms.append(sum((scores[arc] for arc in arcs), scores.new_zeros(())))
    return torch.stack(terms), edges


def test_source_round_trip_and_live_refits_preserve_oriented_tree_marginals():
    program = load_source(SOURCE)
    wire = dumps(program.qiec)
    module = loads(wire)
    assert isinstance(module, QiecModule) and dumps(module) == wire
    scores = torch.tensor(
        [
            [float("nan"), -0.6, inf, 0.34],
            [0.2, float("nan"), -inf, 0.65],
            [-0.25, 0.53, float("nan"), -0.41],
            [-inf, -0.11, inf, float("nan")],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    mask = torch.ones(4, 4, dtype=torch.bool)
    mask[2, 1] = False
    mask[1, 2] = False
    root = 2
    data = {"scores": scores, "root": root, "mask": mask}

    for _ in range(3):
        terms, edges = _arborescences(scores, root, mask)
        # These legal trees include a crossing and multiple children of root 2.
        assert ((2, 0), (0, 1), (2, 3)) in edges
        assert ((2, 0), (3, 1), (0, 3)) in edges
        expected = terms.logsumexp(0)
        marginals = torch.zeros_like(scores)
        for mass, arcs in zip(terms.detach().softmax(0), edges, strict=True):
            for arc in arcs:
                marginals[arc] += mass
        actual = run_program(
            module, "tree", data=data, sites={}, numbers=NumberDomain.of(scores)
        )
        ordinary = program.run("tree", data=data)
        torch.testing.assert_close(ordinary.value, expected)
        torch.testing.assert_close(actual.value, expected)
        (gradient,) = torch.autograd.grad(actual.value, scores)
        torch.testing.assert_close(gradient, marginals)
        with torch.no_grad():
            scores.add_(0.1 * gradient)


def test_matrix_of_live_scores_contributes_its_exact_partition_to_the_bound_joint():
    source = """object Start : FinSet 1
object Result : Real 1

program tree(root : Int, mask : Tensor[Bool]([3, 3])) : Start -> Result
    let z <- sample Normal(loc=0.0, scale=1.0)
    let scores = [[0.1, z, -0.3], [-z, 0.2, 0.4], [0.3, 0.55, 0.25]]
    let mass = directed_tree_log_partition(scores, root, mask)
    let result = weight_value(mass)
    score tree_mass = result
    return result

export tree
"""
    z = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
    scores = torch.stack(
        (
            torch.stack((z.new_tensor(0.1), z, z.new_tensor(-0.3))),
            torch.stack((-z, z.new_tensor(0.2), z.new_tensor(0.4))),
            z.new_tensor((0.3, 0.55, 0.25)),
        )
    )
    mask = torch.tensor([[True, True, True], [True, True, False], [True, True, True]])
    model = Model(source)
    data = {"root": 0, "mask": mask}
    trace = model.bind(data).trace({"z": z})
    terms, _ = _arborescences(scores, 0, mask)
    expected = terms.logsumexp(0) + torch.distributions.Normal(0.0, 1.0).log_prob(z)
    torch.testing.assert_close(trace.log_joint.squeeze(), expected)
    (actual,) = torch.autograd.grad(trace.log_joint.sum(), z)
    (oracle,) = torch.autograd.grad(expected, z)
    torch.testing.assert_close(actual, oracle)
    fitted = model.fit(data, method=VariationalMethod(num_steps=4, seed=265))
    assert len(fitted.losses) == 4 and all(torch.isfinite(torch.tensor(fitted.losses)))


@pytest.mark.parametrize(
    ("scores", "mask", "expected"),
    (
        ([[-inf]], [[False]], 0.0),
        ([[float("nan")]], [[True]], 0.0),
        ([[0.0, -inf], [0.4, 0.0]], [[True, True], [True, True]], -inf),
        ([[0.0, 0.8], [0.4, 0.0]], [[True, False], [True, True]], -inf),
    ),
)
def test_empty_tree_and_impossible_graphs_have_their_declared_zero_gradient(
    scores, mask, expected
):
    scores = torch.tensor(scores, dtype=torch.float64, requires_grad=True)
    program = load_source(SOURCE)
    answer = run_program(
        program.qiec,
        "tree",
        data={"scores": scores, "root": 0, "mask": torch.tensor(mask)},
        sites={},
        numbers=NumberDomain.of(scores),
    )
    torch.testing.assert_close(answer.value, scores.new_tensor(expected))
    (gradient,) = torch.autograd.grad(answer.value, scores)
    torch.testing.assert_close(gradient, torch.zeros_like(scores))


def test_many_positions_keep_legal_and_impossible_graphs_separate():
    scores = torch.tensor(
        [[0.0, 0.4, -1.0, 0.0], [0.0, -inf, 0.2, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    mask = torch.ones((2, 2), dtype=torch.bool)
    values = map_positions(
        lambda row: directed_tree_log_partition(row.reshape(2, 2), 0, mask), scores
    ).values
    torch.testing.assert_close(values, scores.new_tensor((0.4, -inf)))
    (gradient,) = torch.autograd.grad(values.sum(), scores)
    torch.testing.assert_close(
        gradient, scores.new_tensor(((0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)))
    )


@pytest.mark.parametrize(
    ("scores", "root", "message"),
    (
        ([[0.0, 0.0], [0.0, 0.0]], -1, "root -1"),
        ([[0.0, 0.0], [0.0, 0.0]], 2, "root 2"),
        ([[0.0, float("nan")], [0.0, 0.0]], 0, "finite tree range"),
        ([[0.0, inf], [0.0, 0.0]], 0, "finite tree range"),
        ([[0.0, 1e307], [0.0, 0.0]], 0, "finite tree range"),
    ),
)
def test_unusable_live_values_fail_in_checked_execution(scores, root, message):
    with pytest.raises(ExecutionFailure, match=message):
        load_source(SOURCE).run(
            "tree",
            data={
                "scores": torch.tensor(scores, dtype=torch.float64),
                "root": root,
                "mask": torch.ones(2, 2, dtype=torch.bool),
            },
        )


@pytest.mark.parametrize(
    ("original", "replacement"),
    (
        ("scores : Tensor[Real]([n, n])", "scores : Tensor[Real]([n])"),
        ("scores : Tensor[Real]([n, n])", "scores : Tensor[Real]([n, 2])"),
        ("root : Int", "root : Real"),
        ("mask : Tensor[Bool]([n, n])", "mask : Tensor[Real]([n, n])"),
        ("mask : Tensor[Bool]([n, n])", "mask : Tensor[Bool]([n, 2])"),
    ),
)
def test_incompatible_types_fail_during_lowering(original, replacement):
    with pytest.raises(QiecDiagnosticError, match="nonempty square Tensor"):
        load_source(SOURCE.replace(original, replacement))


def test_undeclared_operand_shape_does_not_come_from_the_consumers_axes():
    malformed = (
        SOURCE.replace("scores : Tensor[Real]([n, n]), ", "")
        .replace(
            "mask : Tensor[Bool]([n, n]))",
            "mask : Tensor[Bool]([n, n]), offsets : Tensor[Real]([n]))",
        )
        .replace("weight_value(mass)", "sum(weight_value(mass) + offsets)")
    )
    with pytest.raises(QiecDiagnosticError, match="scores.*square score matrix shape"):
        load_source(malformed)


def test_external_target_refusal_is_specific_to_entries_that_reach_the_query():
    combined = (
        SOURCE
        + """
program ordinary : Start -> Result
    let x <- sample Normal(loc=0.0, scale=1.0)
    return x

export ordinary
"""
    )
    module = load_source(combined).qiec
    expected = "qiec:capability:directed-tree-log-partition:tree"
    for target in available_targets():
        diagnostics = target_diagnostics(module, parse(combined), target)
        diagnostic = next(item for item in diagnostics if item.code == expected)
        assert diagnostic.line == 5
        with pytest.raises(UnsupportedConstruct) as refused:
            transpile(parse(SOURCE), target=target)
        assert expected in refused.value.kinds
    assert transpile(parse(combined.replace("export tree\n", "")), target="stan")
