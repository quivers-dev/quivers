"""Measure checked finite-unrolled EP work, tape storage, and derivatives."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass
from itertools import product
import json
from math import exp, log
from statistics import median
from time import perf_counter
from typing import cast
from weakref import ref

import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    FiniteStringEPRequest,
    FiniteStringEPRuntimeProvider,
    ParameterId,
    RuntimeConfiguration,
    run_named,
)
from tests.evidence.counters import measure, memory

_MODULE = "finite_ep_trajectory"
_DAMPING = 0.5
_REPORT = "(String * String * Int * Bool * Real * Bool * Tensor[LogWeight]([{width}]) * Tensor[Int]([3]))"
type _Word = tuple[int, ...]
type _Work = tuple[int, int, int]
type _Forward = Callable[[], tuple[torch.Tensor, _Work]]
type _Report = tuple[
    str,
    str,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


@dataclass(frozen=True)
class _Construction:
    factor_cells: int
    visited_states: int
    candidate_arcs: int
    active_arcs: int
    full_feature_cells: int
    affine_feature_cells: int


@dataclass(frozen=True)
class _Phase:
    milliseconds: float
    scalar_ops: int
    dispatched_ops: int
    allocated_bytes: int
    additional_peak_bytes: int


@dataclass(frozen=True)
class _Row:
    length: int
    sweeps: int
    construction: _Construction
    setup_ms: float
    table_build_ms: float
    first_forward_ms: float
    fit_attempts: int
    accepted_steps: int
    line_search_trials: int
    forward: _Phase
    backward: _Phase
    saved_elements: int
    retained_saved_storage_bytes: int
    zero_word_log_probability: float
    zero_word_derivative: float


def _fixture(
    length: int, sweeps: int
) -> tuple[tuple[_Word, ...], torch.Tensor, FiniteStringEPRuntimeProvider, _Forward]:
    arcs = "\n".join(
        f"    arc {i} -> {i + 1} [labels=({symbol}), weight={weight}]"
        for i in range(length)
        for symbol, weight in ((0, "zero"), (0, "zero"), (1, "unit"))
    )
    source = f"""\
object Symbol : FinSet 2

relation lexicon [algebra=logprob, states={length + 1}]
    output Symbol
    initial 0 [weight=unit]
{arcs}
    final {length} [weight=unit]

string_graph latent
    variable word : Symbol
    factor lexicon(word)
"""
    graph = Compiler(parse(source), module_name=_MODULE).string_graph_specs["latent"]
    words = tuple(product((0, 1), repeat=length))
    n = len(words)
    request = FiniteStringEPRequest(
        graph=graph,
        supports=(("word", words),),
        variable="word",
        words=words,
        sweeps=sweeps,
        damping=_DAMPING,
        projection_tolerance=0.002 * length,
        projection_max_iterations=1,
        projection_max_backtracks=0,
        max_entries=n,
        max_states=n * (length + 1),
        max_work=3 * length * n // 2,
        max_feature_cells=2 * n,
        max_site_fits=sweeps + 1,
    )
    report = _REPORT.format(width=n)
    handler = request.handler_name
    module = Compiler(
        parse(
            source
            + f"""
instance projection : Compute[Unit, {report}]
handler {handler} for Compute[Unit, {report}] : {report} -> {report} [coverage=total, forwards=none, implementation=foreign]
    apply resumes 1

define belief : {report} !{{}} =
    handle projection with {handler} in
        perform projection.apply(unit)
"""
        ),
        module_name=_MODULE,
    ).qiec_module
    assert module is not None
    owner = torch.nn.Parameter(torch.tensor(log(0.75), dtype=torch.float64))
    parameters = {
        ParameterId.derive(_MODULE, "relation_weights", "unit"): owner.new_zeros(()),
        ParameterId.derive(_MODULE, "relation_weights", "zero"): owner,
    }
    provider = FiniteStringEPRuntimeProvider(request, parameters)
    runtime = RuntimeConfiguration(providers=(provider,))

    def forward() -> tuple[torch.Tensor, _Work]:
        result = run_named(module, "belief", runtime=runtime)
        status, reason, completed, _, _, available, scores, work = cast(
            _Report, result.value
        )
        assert status == "completed" and completed.item() == sweeps, (status, reason)
        assert available.item()
        assert scores.requires_grad, "finite EP lost its live owner derivative"
        return scores, cast(_Work, tuple(work.tolist()))

    return words, owner, provider, forward


def _oracle(
    words: tuple[_Word, ...], log_weight: float, sweeps: int
) -> tuple[list[float], float]:
    # Parallel zero arcs give odds 2 exp(log_weight) at each position.
    # At the uniform cavity, Newton's variance is length/4.
    target = 2 * exp(log_weight) / (1 + 2 * exp(log_weight))
    assert 0.57 < target < 0.61
    undamped = 4 * (target - 0.5)
    update = 1 - _DAMPING**sweeps
    fitted = 1 / (1 + exp(-update * undamped))
    length = len(words[0])
    values = [
        word.count(0) * log(fitted) + word.count(1) * log(1 - fitted) for word in words
    ]
    derivative = length * (1 - fitted) * update * 4 * target * (1 - target)
    return values, derivative


def _saved_storage(forward: _Forward, owner: torch.Tensor, expected: float) -> int:
    saved = []

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        held = tensor.detach()
        saved.append(ref(held))
        return held

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        scores, _ = forward()
        score = scores[0]
    storages = {}
    for reference in saved:
        if (held := reference()) is not None:
            storage = held.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
    (gradient,) = torch.autograd.grad(score, owner)
    torch.testing.assert_close(
        gradient, gradient.new_tensor(expected), atol=1e-12, rtol=0
    )
    return sum(storages.values())


def _measure(length: int, sweeps: int, repeats: int) -> _Row:
    start = perf_counter()
    words, owner, provider, forward = _fixture(length, sweeps)
    setup_ms = 1000 * (perf_counter() - start)
    start = perf_counter()
    plan = provider._plan
    table_build_ms = 1000 * (perf_counter() - start)

    start = perf_counter()
    scores, work = forward()
    first_forward_ms = 1000 * (perf_counter() - start)
    queries = tuple(query for table in plan._tables for query in table.queries)
    assert plan._ep_families is not None
    order, families = plan._ep_families
    assert order == 1
    family = families["word"]
    n = len(words)
    construction = _Construction(
        len(queries),
        sum(query.work.visited_states for query in queries),
        sum(query.work.candidate_arcs for query in queries),
        sum(query.work.active_arcs for query in queries),
        sum(map(len, family._full_matrix)),
        sum(map(len, family._matrix)),
    )
    assert construction == _Construction(
        n, n * (length + 1), 3 * length * n // 2, 3 * length * n // 2, 2 * n, n
    )

    expected, derivative = _oracle(words, owner.item(), sweeps)
    (actual,) = torch.autograd.grad(scores[0], owner)
    torch.testing.assert_close(scores, scores.new_tensor(expected), atol=1e-12, rtol=0)
    torch.testing.assert_close(
        actual, actual.new_tensor(derivative), atol=1e-12, rtol=0
    )
    assert work == (sweeps + 1,) * 3

    forward_times, backward_times = [], []
    for _ in range(repeats):
        start = perf_counter()
        score = forward()[0][0]
        forward_times.append(1000 * (perf_counter() - start))
        start = perf_counter()
        torch.autograd.grad(score, owner)
        backward_times.append(1000 * (perf_counter() - start))

    recorded = []

    def save_forward() -> None:
        recorded.append(forward()[0][0])

    forward_work = measure(save_forward)
    (measured,) = recorded
    backward_work = measure(lambda: torch.autograd.grad(measured, owner)[0])
    forward_memory = memory(lambda: forward()[0][0])
    measured = forward()[0][0]
    backward_memory = memory(lambda: torch.autograd.grad(measured, owner)[0])
    return _Row(
        length,
        sweeps,
        construction,
        setup_ms,
        table_build_ms,
        first_forward_ms,
        *work,
        _Phase(
            median(forward_times),
            forward_work.scalar,
            forward_work.kernels,
            forward_memory.allocated_bytes,
            forward_memory.peak_bytes,
        ),
        _Phase(
            median(backward_times),
            backward_work.scalar,
            backward_work.kernels,
            backward_memory.allocated_bytes,
            backward_memory.peak_bytes,
        ),
        forward_work.saved,
        _saved_storage(forward, owner, derivative),
        scores[0].item(),
        actual.item(),
    )


def main() -> None:
    """Run the source fixture and print one JSON measurement row per case."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=(1, 3, 5))
    parser.add_argument("--sweeps", type=int, nargs="+", default=(1, 2, 4))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min((*args.lengths, *args.sweeps, args.repeats)) < 1:
        parser.error("lengths, sweeps, and repeats must be positive")
    torch.set_num_threads(1)
    for length, sweeps in product(args.lengths, args.sweeps):
        print(
            json.dumps(asdict(_measure(length, sweeps, args.repeats)), sort_keys=True)
        )


if __name__ == "__main__":
    main()
