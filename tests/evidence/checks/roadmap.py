"""Conformance cases for admitted roadmap inference domains.

The composition case fixes both strings so exhaustive masks give an
independent finite oracle. The two tree cases deliberately use distinct
sets of structures, one with a mask and one with projectivity and a
single child of the artificial root. The graph cases fix a finite support.
Each refused input exercises the normal entry's own capability boundary.
"""

from collections.abc import Callable
from itertools import product
from math import log
from pathlib import Path

import torch

from quivers.core import REAL, directed_tree, tree_partition
from quivers.dsl import Compiler, loads as load_source, parse
from quivers.qiec import (
    FixedRelationRuntimeProvider,
    FixedTransformedRelationRequest,
    ParameterId,
    QiecModule,
    RelationWeightComplement,
    RuntimeConfiguration,
    dumps,
    loads,
    run_named,
    run_program,
)
from tests.evidence.checks import roadmap_effects, roadmap_graphs, roadmap_models
from tests.evidence.checks._registry import Run, add
from tests.evidence.oracles import trees
from tests.evidence.spanning_controls import WEIGHTS, rational_weights, tensor_of

_EXAMPLES = Path(__file__).resolve().parents[3] / "docs/examples"


def _noisy_channel(
    n: int, m: int, p: torch.Tensor, *, max_work: int = 128
) -> tuple[QiecModule, RuntimeConfiguration]:
    page = (_EXAMPLES / "noisy-deletion-channel.md").read_text()
    source = page.split('source = """\n', 1)[1].split('\n"""', 1)[0]
    compiler = Compiler(parse(source), module_name="evidence_noisy_grid")
    module = loads(dumps(compiler.qiec_module))
    assert isinstance(module, QiecModule)
    owners = {
        name: ParameterId.derive(module.module, "relation_weights", name)
        for name in ("repeat_or_delete", "stop_or_keep", "unit_weight")
    }
    owner = owners["repeat_or_delete"]
    weights = {
        owner: p,
        owners["stop_or_keep"]: RelationWeightComplement(owner=owner),
        owners["unit_weight"]: p.new_ones(()),
    }
    providers = []
    for name, relation, words in (
        ("evidence", "observed", ((0,) * m,)),
        ("mass", "joint", ((0,) * n, (0,) * m)),
    ):
        request = FixedTransformedRelationRequest(
            relation=compiler.transformed_relation_specs[relation],
            words=words,
            max_states=64,
            max_work=max_work,
            max_closure_size=4,
        )
        providers.append(FixedRelationRuntimeProvider.for_score(name, request, weights))
    return module, RuntimeConfiguration(providers=tuple(providers))


def _composed_alignments() -> None:
    p = torch.nn.Parameter(torch.tensor(0.25, dtype=torch.float64))
    n, m = 4, 2
    masks = [choice for choice in product((False, True), repeat=n) if sum(choice) == m]
    assert len(masks) == 6
    module, runtime = _noisy_channel(n, m, p)
    for current in (0.25, 0.43):
        with torch.no_grad():
            p.fill_(current)
        exact = torch.stack(
            [
                (1 - p)
                * torch.stack([p * (1 - p if keep else p) for keep in mask]).prod()
                for mask in masks
            ]
        ).sum()
        actual = run_named(module, "mass", runtime=runtime).value
        assert isinstance(actual, torch.Tensor)
        torch.testing.assert_close(actual, exact, atol=1e-14, rtol=1e-14)
        found = torch.autograd.grad(actual, p)
        wanted = torch.autograd.grad(exact, p)
        torch.testing.assert_close(found, wanted, atol=1e-14, rtol=1e-14)


def _composition_without_work() -> object:
    parameter = torch.tensor(0.25, dtype=torch.float64)
    module, runtime = _noisy_channel(4, 2, parameter, max_work=1)
    return run_named(module, "mass", runtime=runtime)


def _directed_tree() -> None:
    values = rational_weights(WEIGHTS)
    n, root = 4, 1
    weights = tensor_of(values, n).log().requires_grad_()
    keep = torch.ones((n, n), dtype=torch.bool)
    keep[0, 2] = keep[3, 0] = False
    kept = {edge: value for edge, value in values.items() if keep[edge]}
    support = tuple(
        tree
        for tree in trees.spanning_trees(n, root)
        if all(edge in kept for edge in tree)
    )
    exact = trees.partition(support, kept, 0, 1)
    marginals = torch.zeros_like(weights)
    for edge, value in trees.edge_marginals(support, kept).items():
        marginals[edge] = float(value)
    law = directed_tree(weights, root=root, mask=keep)
    actual = law.partition()
    torch.testing.assert_close(actual, weights.new_tensor(log(float(exact))))
    torch.testing.assert_close(law.edge_marginals(), marginals)
    (gradient,) = torch.autograd.grad(actual, weights)
    torch.testing.assert_close(gradient, marginals)


def _tree_over_real_ring() -> object:
    return tree_partition(tensor_of(rational_weights(WEIGHTS), 4), 1, algebra=REAL)


def _projective_partition() -> None:
    compiled = load_source((_EXAMPLES / "qiec/projective-dependency.qvr").read_text())
    module = loads(dumps(compiled.qiec))
    assert isinstance(module, QiecModule)
    n = 4
    weights = (
        torch.arange((n + 1) ** 2, dtype=torch.float64)
        .sin()
        .reshape(n + 1, n + 1)
        .requires_grad_()
    )
    support = []
    for tree in trees.spanning_trees(n + 1, n):
        if sum(parent == n for parent, _ in tree) != 1:
            continue
        parents = {child: parent for parent, child in tree}
        descendants = [{word} for word in range(n)]
        for word in range(n):
            head = parents[word]
            while head != n:
                descendants[head].add(word)
                head = parents[head]
        if all(len(yield_) == max(yield_) - min(yield_) + 1 for yield_ in descendants):
            support.append(tree)
    assert len(support) == 30
    scores = torch.stack(
        [torch.stack([weights[edge] for edge in tree]).sum() for tree in support]
    )
    expected = scores.logsumexp(0)
    actual = run_program(
        module, "dependency_partition", data={"arcs": weights}, sites={}
    ).value
    assert isinstance(actual, torch.Tensor)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    actual_gradient = torch.autograd.grad(actual, weights)
    expected_gradient = torch.autograd.grad(expected, weights)
    torch.testing.assert_close(actual_gradient, expected_gradient)


def _projective_rectangular() -> object:
    compiled = load_source((_EXAMPLES / "qiec/projective-dependency.qvr").read_text())
    assert isinstance(compiled.qiec, QiecModule)
    return run_program(
        compiled.qiec,
        "dependency_partition",
        data={"arcs": torch.zeros((2, 3), dtype=torch.float64)},
        sites={},
    )


CASES: dict[tuple[str, str], Run] = {
    ("checked-sparse-composition", "Q12"): _composed_alignments,
    ("directed-tree", "Q19"): _directed_tree,
    ("checked-projective-tree", "Q25"): _projective_partition,
    **roadmap_effects.CASES,
    **roadmap_graphs.CASES,
    **roadmap_models.CASES,
}

REFUSALS: dict[tuple[str, str], Callable[[], object]] = {
    ("checked-sparse-composition", "Q12-budget"): _composition_without_work,
    ("directed-tree", "Q19-algebra"): _tree_over_real_ring,
    ("checked-projective-tree", "Q25-rectangular"): _projective_rectangular,
    **roadmap_effects.REFUSALS,
    **roadmap_graphs.REFUSALS,
    **roadmap_models.REFUSALS,
}

QUESTIONS = {
    "Q12-budget": "composed string query exceeding its product work budget",
    "Q19-algebra": "directed tree partition in an unsupported algebra",
    "Q25": "partition and arc gradients of a single-root projective dependency tree",
    "Q25-rectangular": "projective dependency query with a nonsquare arc matrix",
    **roadmap_effects.QUESTIONS,
    **roadmap_graphs.QUESTIONS,
    **roadmap_models.QUESTIONS,
}


for (algorithm, question), check in CASES.items():
    add(f"roadmap/{algorithm}/{question}", algorithm, question, check)
