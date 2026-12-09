"""The first-order fused path sum agrees with the plain evaluation, in value and derivatives.

Every generated case is evaluated through `ObservationQuery` with the
fused node forced on and forced off, in the log and real semirings, and
the values and gradients must agree; first and second derivatives of the
fused node are checked by finite differences; and the autograd graph a
fused call leaves behind holds one node, whatever the plan's size.
"""

from __future__ import annotations

import pytest
import torch

from quivers.core.relations.engine.options import EngineOptions
from quivers.core.relations.engine.queries import ObservationQuery
from tests.oracles.relation_random import case
from tests.relation_engine.helpers import prepared

SEEDS = range(120)
"""Pinned seeds."""

RELATIVE = 1e-10
"""Agreement of fused and plain values and gradients."""


def _query(generated, fused: bool | None, wavefront: bool) -> ObservationQuery:
    machine = prepared(generated)
    alphabets = tuple(tape.alphabet.cardinality for tape in machine.topology.tapes)
    return ObservationQuery(
        machine.leaf,
        machine.tables,
        alphabets,
        generated.observed,
        None,
        None,
        None,
        EngineOptions(fused=fused, wavefront=wavefront),
    )


def _value_and_gradient(query, log_slots, real):
    slots = (log_slots.exp() if real else log_slots).detach().requires_grad_(True)
    value = query.real_total(slots) if real else query.log_total(slots)
    if not bool(torch.isfinite(value)) or float(value) == 0:
        return float(value), None
    (gradient,) = torch.autograd.grad(value, slots)
    return float(value), gradient


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("wavefront", [True, False])
def test_fused_and_plain_path_sums_agree(seed, wavefront):
    generated = case(seed)
    log_slots = prepared(generated).log_slots
    for real in (False, True):
        if real and wavefront:
            continue
        fused = _value_and_gradient(_query(generated, True, wavefront), log_slots, real)
        plain = _value_and_gradient(
            _query(generated, False, wavefront), log_slots, real
        )
        assert fused[0] == pytest.approx(plain[0], rel=RELATIVE, abs=1e-300)
        if plain[1] is None:
            assert fused[1] is None
            continue
        assert torch.allclose(fused[1], plain[1], rtol=RELATIVE, atol=1e-12)


@pytest.mark.parametrize("seed", range(20))
def test_fused_first_and_second_derivatives_are_exact(seed):
    generated = case(seed)
    query = _query(generated, True, False)
    log_slots = prepared(generated).log_slots.detach().requires_grad_(True)
    if not bool(torch.isfinite(query.log_total(log_slots.detach()))):
        return
    assert torch.autograd.gradcheck(query.log_total, (log_slots,))
    assert torch.autograd.gradgradcheck(query.log_total, (log_slots,))


def _graph_nodes(tensor: torch.Tensor) -> int:
    seen, stack = set(), [tensor.grad_fn]
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        stack.extend(next_node for next_node, _ in node.next_functions)
    return len(seen)


def test_a_fused_call_leaves_one_node_in_the_graph():
    for seed in range(200):
        generated = case(seed)
        log_slots = prepared(generated).log_slots.detach().requires_grad_(True)
        plain = _query(generated, False, False).log_total(log_slots)
        if bool(torch.isfinite(plain)) and _graph_nodes(plain) > 10:
            break
    fused = _query(generated, None, False).log_total(log_slots)
    assert _graph_nodes(fused) <= 2
    assert _graph_nodes(plain) > 10
