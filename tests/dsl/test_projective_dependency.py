"""Independent tree enumeration and space accounting for projective parsing."""

from itertools import product
import math
from pathlib import Path

import pytest
import torch

from quivers.continuous.tensor_backend import TensorBackend
from quivers.core import _projective
from quivers.dsl import Compiler, loads as load_source, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_tooling import target_diagnostics
from quivers.qiec import QiecModule, dumps, loads, run_program
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.types import REAL
from quivers.transpile import UnsupportedConstruct, transpile


SOURCE = (
    Path(__file__).resolve().parents[2] / "docs/examples/qiec/projective-dependency.qvr"
).read_text()


def _trees(n, *, projective=True, single_root=True):
    """Enumerate parent assignments and inspect reachability and subtree yields."""
    if n == 0:
        return
    for parents in product(
        *(tuple(i for i in range(n + 1) if i != j) for j in range(n))
    ):
        if single_root and parents.count(n) != 1:
            continue
        yields = [{word} for word in range(n)]
        for word in range(n):
            reached = {word}
            head = parents[word]
            while head != n and head not in reached:
                yields[head].add(word)
                reached.add(head)
                head = parents[head]
            if head != n:
                break
        else:
            if not projective or all(
                len(span) == max(span) - min(span) + 1 for span in yields
            ):
                yield parents


def _enumerate(weights, **options):
    """Sum a finite list of distinct arc-incidence vectors."""
    n = len(weights) - 1
    masks = torch.zeros_like(weights).expand(0, -1, -1)
    trees = tuple(_trees(n, **options))
    if trees:
        masks = weights.new_zeros((len(trees), *weights.shape))
        for row, parents in enumerate(trees):
            masks[row, parents, range(n)] = 1
    scores = torch.where(masks != 0, weights, 0).sum((-2, -1))
    positive = scores.isfinite()
    if not positive.any():
        return weights.new_tensor(-math.inf), torch.zeros_like(weights)
    scores = scores[positive]
    total = torch.logsumexp(scores, 0)
    adjoints = (scores.softmax(0)[:, None, None] * masks[positive]).sum(0)
    return total, adjoints


@pytest.mark.parametrize("n", (0, 1, 2, 3, 4))
def test_endpoint_schedule_sums_each_single_root_tree_once(n):
    scores = (
        torch.arange((n + 1) ** 2, dtype=torch.float64)
        .reshape(n + 1, n + 1)
        .sin()
        .requires_grad_()
    )
    total, expected = _enumerate(scores.detach())
    actual = _projective.projective_tree_partition(scores)
    (adjoints,) = torch.autograd.grad(actual, scores)
    torch.testing.assert_close(actual, total)
    torch.testing.assert_close(adjoints, expected)
    if n:
        torch.testing.assert_close(adjoints[:, :n].sum(0), scores.new_ones(n))
        torch.testing.assert_close(adjoints[n, :].sum(), scores.new_ones(()))
    assert adjoints.diag().count_nonzero() == adjoints[:, n].count_nonzero() == 0


def test_crossing_and_second_root_controls_and_live_refits():
    # A crossing tree uses 0->2 and 1->3. Competing attractive root links
    # would also split the tree if the partition admitted multiple roots.
    scores = torch.full((5, 5), -3.0, dtype=torch.float64)
    scores[4, 0], scores[4, 1] = 2.0, 1.4
    scores[0, 1], scores[0, 2], scores[1, 3] = 1.7, 2.5, 2.3
    scores[3, 2] = -math.inf
    scores.requires_grad_()
    for _ in range(3):
        total, expected = _enumerate(scores.detach())
        actual = _projective.projective_tree_partition(scores)
        (adjoints,) = torch.autograd.grad(actual, scores)
        torch.testing.assert_close(actual, total)
        torch.testing.assert_close(adjoints, expected)
        assert adjoints[3, 2] == 0
        for options in ({"projective": False}, {"single_root": False}):
            mutant, _ = _enumerate(scores.detach(), **options)
            assert mutant > actual + 0.1
        assert (_enumerate(scores.detach().T)[0] - actual).abs() > 0.1
        with torch.no_grad():
            scores.add_(0.08 * adjoints)


def test_impossible_graph_and_common_score_offset():
    impossible = torch.full((4, 4), -math.inf, dtype=torch.float64)
    impossible[0, 1] = 1.5
    impossible.requires_grad_()
    result = _projective.projective_tree_partition(impossible)
    (gradient,) = torch.autograd.grad(result, impossible)
    assert result.isneginf() and gradient.count_nonzero() == 0

    tied = torch.zeros((4, 4), dtype=torch.float64, requires_grad=True)
    shifted = torch.full_like(tied, 2.0**60, requires_grad=True)
    (first,) = torch.autograd.grad(_projective.projective_tree_partition(tied), tied)
    (second,) = torch.autograd.grad(
        _projective.projective_tree_partition(shifted), shifted
    )
    torch.testing.assert_close(second, first)
    (higher,) = torch.autograd.grad(
        _projective.projective_tree_partition(shifted), shifted, create_graph=True
    )
    torch.testing.assert_close(higher, first)
    (curvature,) = torch.autograd.grad(higher[3, 0], shifted)
    assert float(curvature[3, 0]) == pytest.approx(
        float(first[3, 0] * (1 - first[3, 0]))
    )


@pytest.mark.parametrize("n", (2, 5, 9))
def test_inside_and_outside_recompute_split_lanes_with_quadratic_saved_state(
    n, monkeypatch
):
    calls, saved = [], []
    split = _projective._splits

    def count_split(*args):
        result = split(*args)
        calls.append(result.numel())
        return result

    def save(tensor):
        saved.append(tensor.numel())
        return tensor

    monkeypatch.setattr(_projective, "_splits", count_split)
    weights = torch.zeros((n + 1, n + 1), dtype=torch.float64, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor):
        result = _projective.projective_tree_partition(weights)
    lanes = n * (n**2 - 1) // 2
    assert sum(calls) == lanes
    assert sum(saved) == (n + 1) ** 2 + 2 * n * (n + 1)
    torch.autograd.grad(result, weights)
    assert sum(calls) == 2 * lanes


def test_authored_checked_partition_retains_gradients_and_rebinds_shape():
    compiled = load_source(SOURCE)
    wire = dumps(compiled.qiec)
    module = loads(wire)
    assert isinstance(module, QiecModule) and dumps(module) == wire
    for n in (2, 4):
        scores = (
            torch.arange((n + 1) ** 2, dtype=torch.float64)
            .reshape(n + 1, n + 1)
            .cos()
            .requires_grad_()
        )
        for _ in range(2):
            actual = run_program(
                module,
                "dependency_partition",
                data={"arcs": scores},
                sites={},
                numbers=NumberDomain.of(scores),
            ).value
            total, expected = _enumerate(scores.detach())
            torch.testing.assert_close(actual, total)
            (gradient,) = torch.autograd.grad(actual, scores)
            torch.testing.assert_close(gradient, expected)
            with torch.no_grad():
                scores.add_(0.1 * gradient)


@pytest.mark.parametrize("sum_over_vector", (False, True))
def test_symbolic_partition_does_not_give_its_matrix_shape_to_scalar_data(
    sum_over_vector,
):
    source = SOURCE
    if sum_over_vector:
        source = source.replace(
            "arcs : Real[Fin n, Fin n]",
            "arcs : Real[Fin n, Fin n], offsets : Real[Fin n]",
        ).replace(
            "let mass = projective_tree_partition(arcs)",
            "let mass = sum(projective_tree_partition(arcs) + offsets)",
        )
    source = source.replace(
        "return mass", "let answer = mass + bias\n    return answer"
    )
    module = load_source(source).qiec
    assert (
        next(
            parameter.type
            for parameter in module.entries[0].parameters
            if parameter.name == "bias"
        )
        == REAL
    )
    for size in (2, 3):
        arcs = torch.arange(size**2, dtype=torch.float64).reshape(size, size) / 10
        expected, _ = _enumerate(arcs)
        data = {"arcs": arcs, "bias": 0.2}
        if sum_over_vector:
            offsets = torch.arange(size, dtype=arcs.dtype)
            data["offsets"] = offsets
            expected = size * expected + offsets.sum()
        run = run_program(module, "dependency_partition", data=data, sites={})
        torch.testing.assert_close(run.value, expected + 0.2)
        assert run.value.ndim == 0


def test_sampled_score_matrix_loses_its_plate_and_keeps_live_scalar_score():
    source = """object Row : FinSet 2
object Result : Real 1

program score_tree : Row -> Result
    let arcs : Row <- sample Dirichlet(concentration=1.0) [over=Row, iid_over=Row]
    let mass = projective_tree_partition(arcs)
    let answer = mass + bias
    score result = answer
    return result

export score_tree
"""
    module = load_source(source).qiec
    (parameter,) = module.entries[0].parameters
    assert parameter.name == "bias" and parameter.type == REAL
    arcs = torch.tensor(
        ((0.6, 0.4), (0.7, 0.3)), dtype=torch.float64, requires_grad=True
    )
    bias = torch.tensor(0.2, dtype=arcs.dtype, requires_grad=True)
    result = run_program(
        module,
        "score_tree",
        data={"bias": bias},
        sites={"arcs": arcs},
        distributions=TensorBackend(),
    )
    # The artificial root has one possible child. The two Dirichlet(1,1)
    # rows have zero log density at this replayed matrix.
    torch.testing.assert_close(result.value, arcs[1, 0] + bias)
    torch.testing.assert_close(result.log_joint, result.value)
    arc_gradient, bias_gradient = torch.autograd.grad(result.log_joint, (arcs, bias))
    torch.testing.assert_close(arc_gradient, arcs.new_tensor(((0, 0), (1, 0))))
    torch.testing.assert_close(bias_gradient, bias.new_ones(()))


def test_untyped_score_matrix_cannot_inherit_an_outer_vector_shape():
    source = """object Row : FinSet 2
object Result : Real 1

program missing(offsets : Real[Fin Row]) : Row -> Result
    let answer = pow(projective_tree_partition(arcs), bias) + offsets
    return answer

export missing
"""
    with pytest.raises(
        QiecDiagnosticError, match="host datum 'arcs' needs a square score matrix shape"
    ):
        load_source(source)


def test_symbolic_matrix_and_inferred_scalar_refuse_incompatible_runtime_shapes():
    module = load_source(
        SOURCE.replace("return mass", "let answer = mass + bias\n    return answer")
    ).qiec
    with pytest.raises(KeyError, match="inconsistent natural-number shape equations"):
        run_program(
            module,
            "dependency_partition",
            data={"arcs": torch.ones((2, 3)), "bias": 0.2},
            sites={},
        )
    with pytest.raises(ExecutionFailure, match=r"\(bias\) does not inhabit Real"):
        run_program(
            module,
            "dependency_partition",
            data={"arcs": torch.ones((2, 2)), "bias": torch.ones(2)},
            sites={},
        )


@pytest.mark.parametrize(
    "axes", ("[Fin 5]", "[Fin 4, Fin 5]", "[Fin 0, Fin 0]", "[Fin 2, Fin 2, Fin 2]")
)
def test_bad_score_matrix_shape_cannot_enter_the_checked_term(axes):
    with pytest.raises(QiecDiagnosticError, match="nonempty square Real tensor"):
        Compiler(parse(SOURCE.replace("[Fin n, Fin n]", axes))).qiec_module


def test_only_real_score_matrices_are_checked():
    with pytest.raises(QiecDiagnosticError, match="takes a Real tensor"):
        Compiler(parse(SOURCE.replace("arcs : Real[", "arcs : Int["))).qiec_module


def test_checked_runtime_refuses_invalid_weight_range_and_zero_sized_matrix():
    module = load_source(SOURCE).qiec
    for weight in (math.inf, math.nan, torch.finfo(torch.float64).max):
        scores = torch.zeros((2, 2), dtype=torch.float64)
        scores[1, 0] = weight
        with pytest.raises(ExecutionFailure, match="working range"):
            run_program(module, "dependency_partition", data={"arcs": scores}, sites={})
    with pytest.raises(ExecutionFailure, match="nonempty square"):
        run_program(
            module,
            "dependency_partition",
            data={"arcs": torch.empty((0, 0), dtype=torch.float64)},
            sites={},
        )


def test_target_refuses_only_the_entry_requiring_projective_reduction():
    source = SOURCE.replace(
        "export dependency_partition",
        """program unrelated : Sentence -> Result
    let independent <- sample Normal(loc=0.0, scale=1.0)
    return independent
export dependency_partition
export unrelated
""",
    )
    authored = parse(source)
    module = Compiler(authored).qiec_module
    diagnostics = target_diagnostics(module, authored, "pyro")
    kind = "qiec:capability:projective-tree-partition:dependency_partition"
    assert len(diagnostics) == 1
    assert diagnostics[0].code == kind
    assert diagnostics[0].line > 0
    with pytest.raises(UnsupportedConstruct) as error:
        transpile(parse(SOURCE), target="pyro")
    assert tuple(error.value.kinds) == (kind,)
    independent = parse(source.replace("export dependency_partition\n", ""))
    assert b"Normal" in transpile(independent, target="pyro")
