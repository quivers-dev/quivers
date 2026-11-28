"""Measure packed and singleton training for the same contextual edit channel."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from math import prod
from statistics import median
from time import perf_counter
import tracemalloc

import torch
from torch import nn

from quivers import FinSet, StringSet
from quivers.core.relations import ContextualEditChannel
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    AttachmentId,
    ContextualEditRuntimeProvider,
    CoreRuntimeProvider,
    FixedContextualEditRequest,
    FixedGlobalContextualEditRequest,
    QiecModule,
    RuntimeConfiguration,
    dumps,
    loads,
    run_named,
)


type Word = tuple[int, ...]
type Score = Callable[[], torch.Tensor]


class _Scorer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Linear(4, 12, dtype=torch.float64)
        self.last = nn.Linear(12, 6, dtype=torch.float64)

    def forward(self, inputs: tuple[Word, ...]) -> torch.Tensor:
        width = max(map(len, inputs)) + 1
        features = [
            [
                [
                    (
                        position / 6,
                        sum(word[position:]) / 6,
                        float(word[-1]),
                        float(insertions),
                    )
                    for insertions in range(2)
                ]
                for position in range(width)
            ]
            for word in inputs
        ]
        return self.last(self.first(self.first.weight.new_tensor(features)).tanh())


def _pairs(
    size: int, length: int | None = None
) -> tuple[tuple[Word, ...], tuple[Word, ...]]:
    inputs = tuple(
        tuple(
            ((i + 5) * (position + 7) // (position + 2)) % 2
            for position in range(4 + i % 3 if length is None else length)
        )
        for i in range(size)
    )
    outputs = tuple(
        (1 - word[0], *word[1 : len(word) - (i % 2)]) for i, word in enumerate(inputs)
    )
    return inputs, outputs


def _scores(model: ContextualEditChannel, size: int) -> tuple[Score, Score]:
    inputs, outputs = _pairs(size)
    limits = dict(max_states=50_000, max_work=500_000)
    together = model.plan(inputs, outputs, **limits)
    separate = tuple(
        model.plan((source,), (target,), **limits)
        for source, target in zip(inputs, outputs, strict=True)
    )

    def singletons() -> torch.Tensor:
        return torch.cat(tuple(plan.log_prob() for plan in separate))

    return together.log_prob, singletons


def _train(
    scorer: _Scorer,
    score: Score,
    steps: int,
    *,
    profile: bool = False,
) -> tuple[tuple[torch.Tensor, ...], float]:
    parameters = tuple(scorer.parameters())
    losses = []
    peak = 0
    saved: dict[int, int] = {}

    def pack(value: torch.Tensor) -> torch.Tensor:
        storage = value.untyped_storage()
        saved[storage.data_ptr()] = storage.nbytes()
        return value.detach()

    for _ in range(steps):
        if profile:
            saved.clear()
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
                loss = -score().mean()
            peak = max(peak, sum(saved.values()))
        else:
            loss = -score().mean()
        gradients = torch.autograd.grad(loss, parameters)
        losses.append(loss.detach())
        with torch.no_grad():
            for parameter, gradient in zip(parameters, gradients, strict=True):
                parameter.add_(gradient, alpha=-0.2)
    return tuple(losses), peak / 1024


class _CountingScorer(_Scorer):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, inputs: tuple[Word, ...]) -> torch.Tensor:
        self.calls += 1
        return super().forward(inputs)


@dataclass(frozen=True)
class _NativeGlobal:
    score: Score
    suffix_states: int
    action_cells: int
    observed_states: int
    observed_arcs: int


def _native_global(
    channel: ContextualEditChannel, pairs: tuple[tuple[Word, ...], tuple[Word, ...]]
) -> _NativeGlobal:
    inputs, outputs = pairs
    name = "global_edit_benchmark"
    attachment = AttachmentId.derive(name, "conditional_edit", "scorer")
    request = loads(
        dumps(
            FixedGlobalContextualEditRequest(
                observation=FixedContextualEditRequest(
                    channel=attachment,
                    input_alphabet=("Letter", 2),
                    output_alphabet=("Letter", 2),
                    inputs=inputs,
                    outputs=outputs,
                    max_insertions=1,
                    max_states=50_000,
                    max_work=500_000,
                )
            )
        )
    )
    assert isinstance(request, FixedGlobalContextualEditRequest)
    handler = request.handler_name
    result = f"Tensor[LogWeight]([{len(inputs)}])"
    source = f"""instance batch : Compute[Unit, {result}]
handler {handler} for Compute[Unit, {result}] : {result} -> {result} [coverage=total, forwards=none, implementation=foreign]
    apply resumes 1

define likelihood : {result} !{{}} =
    handle batch with {handler} in
        let value <- perform batch.apply(unit)
        return value
"""
    compiler = Compiler(parse(source), module_name=name)
    compiler.compile()
    module = loads(dumps(compiler.qiec_module))
    assert isinstance(module, QiecModule)
    provider = ContextualEditRuntimeProvider(request, {attachment: channel})
    runtime = RuntimeConfiguration(providers=(CoreRuntimeProvider(), provider))

    def score() -> torch.Tensor:
        value = run_named(module, "likelihood", runtime=runtime).value
        assert isinstance(value, torch.Tensor)
        return value

    # Read construction counts from the actual reused chart. Padded
    # incoming gathers and boundary marks are not charged as arc units.
    shape = provider._plan._shape
    layers = provider._plan._packed.layers
    return _NativeGlobal(
        score,
        prod(shape[:-1]),
        prod(shape),
        sum(len(layer.incoming.state_order) for layer in layers),
        sum(len(layer.outgoing_sources) for layer in layers),
    )


@dataclass(frozen=True)
class _GlobalFit:
    losses: tuple[torch.Tensor, ...]
    forward_ms: float
    backward_ms: float
    saved_bytes: int


def _fit_global(
    scorer: _CountingScorer, score: Score, steps: int, *, profile_saved: bool = False
) -> _GlobalFit:
    parameters = tuple(scorer.parameters())
    storages: dict[int, torch.UntypedStorage] = {}
    losses = []
    saved_peak = 0
    forward = backward = 0.0
    initial_calls = scorer.calls

    def pack(value: torch.Tensor) -> torch.Tensor:
        storage = value.untyped_storage()
        storages[storage.data_ptr()] = storage
        return value.detach()

    for _ in range(steps):
        start = perf_counter()
        if profile_saved:
            storages.clear()
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
                loss = -score().mean()
            saved_peak = max(saved_peak, sum(s.nbytes() for s in storages.values()))
        else:
            loss = -score().mean()
        after_forward = perf_counter()
        gradients = torch.autograd.grad(loss, parameters)
        forward += after_forward - start
        backward += perf_counter() - after_forward
        losses.append(loss.detach())
        with torch.no_grad():
            for parameter, gradient in zip(parameters, gradients, strict=True):
                parameter.add_(gradient, alpha=-0.2)
    assert scorer.calls - initial_calls == steps
    return _GlobalFit(
        tuple(losses), 1000 * forward / steps, 1000 * backward / steps, saved_peak
    )


def _python_peak[T](operation: Callable[[], T]) -> tuple[T, int]:
    tracemalloc.start()
    try:
        value = operation()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return value, peak


def _benchmark_global(
    sizes: tuple[int, ...], lengths: tuple[int, ...], steps: int, repeats: int
) -> None:
    scorer = _CountingScorer()
    tape = StringSet(alphabet=FinSet(name="Letter", cardinality=2))
    channel = ContextualEditChannel(tape, tape, scorer, max_insertions=1)
    initial = {
        name: value.detach().clone() for name, value in scorer.state_dict().items()
    }
    # Warm parser dispatch, native support, and backward outside the samples.
    warmed = _native_global(channel, _pairs(1, 1))
    _fit_global(scorer, warmed.score, 1)
    del warmed
    print(
        "Length | Batch | Suffix states | Action cells per chart | Observed states | Observed arcs | "
        "Setup ms | Forward ms | Backward ms | Calls/update | Setup Python KiB | Fit Python KiB | "
        "Saved tensor KiB | Final loss"
    )
    print(" | ".join(("---",) * 14))
    for length in lengths:
        for size in sizes:
            pairs = _pairs(size, length)
            calls = scorer.calls
            fixture, setup_peak = _python_peak(lambda: _native_global(channel, pairs))
            assert scorer.calls == calls
            scorer.load_state_dict(initial)
            reference = _fit_global(scorer, fixture.score, steps)
            setup_times = []
            fits = []
            for _ in range(repeats):
                calls = scorer.calls
                start = perf_counter()
                timed = _native_global(channel, pairs)
                setup_times.append(1000 * (perf_counter() - start))
                assert scorer.calls == calls
                scorer.load_state_dict(initial)
                fitted = _fit_global(scorer, timed.score, steps)
                torch.testing.assert_close(
                    fitted.losses, reference.losses, atol=0, rtol=0
                )
                fits.append(fitted)

            scorer.load_state_dict(initial)
            measured, fit_peak = _python_peak(
                lambda: _fit_global(scorer, fixture.score, steps)
            )
            scorer.load_state_dict(initial)
            saved = _fit_global(scorer, fixture.score, steps, profile_saved=True)
            torch.testing.assert_close(
                measured.losses, reference.losses, atol=0, rtol=0
            )
            torch.testing.assert_close(saved.losses, reference.losses, atol=0, rtol=0)
            print(
                f"{length} | {size} | {fixture.suffix_states} | {fixture.action_cells} | "
                f"{fixture.observed_states} | {fixture.observed_arcs} | {median(setup_times):.2f} | "
                f"{median(f.forward_ms for f in fits):.2f} | {median(f.backward_ms for f in fits):.2f} | "
                f"1 | {setup_peak / 1024:.1f} | {fit_peak / 1024:.1f} | "
                f"{saved.saved_bytes / 1024:.1f} | {saved.losses[-1].item():.6f}"
            )


def main() -> None:
    """Compare refit time, peak Python memory, and distinct saved tensor storage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=(4, 16, 64))
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--global-lengths",
        type=int,
        nargs="+",
        help="profile checked global normalization at these fixed input lengths",
    )
    args = parser.parse_args()
    if min(*args.sizes, args.steps, args.repeats) < 1:
        parser.error("sizes, steps, and repeats must be positive")
    if args.global_lengths is not None and min(args.global_lengths) < 1:
        parser.error("global lengths must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(518)
    if args.global_lengths is not None:
        _benchmark_global(
            tuple(args.sizes), tuple(args.global_lengths), args.steps, args.repeats
        )
        return
    scorer = _Scorer()
    tape = StringSet(alphabet=FinSet(name="Letter", cardinality=2))
    channel = ContextualEditChannel(tape, tape, scorer, max_insertions=1)
    initial = {
        name: value.detach().clone() for name, value in scorer.state_dict().items()
    }
    print(
        "Batch size | Mode | Update ms | Peak Python KiB | Saved tape KiB | Final loss"
    )
    print("--- | --- | --- | --- | --- | ---")
    for size in args.sizes:
        together, separate = _scores(channel, size)
        torch.testing.assert_close(together(), separate())
        # Equal initial scores and independent parameter calls compare
        # every fitted loss and the complete final parameter vectors.
        oracle_losses = None
        oracle_parameters = None
        for mode, score in (("Packed", together), ("Singletons", separate)):
            scorer.load_state_dict(initial)
            losses, _ = _train(scorer, score, args.steps)
            final = tuple(
                parameter.detach().clone() for parameter in scorer.parameters()
            )
            if oracle_losses is None:
                oracle_losses, oracle_parameters = losses, final
            else:
                torch.testing.assert_close(losses, oracle_losses)
                torch.testing.assert_close(final, oracle_parameters)
            times = []
            for _ in range(args.repeats):
                scorer.load_state_dict(initial)
                start = perf_counter()
                _train(scorer, score, args.steps)
                times.append(1000 * (perf_counter() - start) / args.steps)
            scorer.load_state_dict(initial)
            tracemalloc.start()
            try:
                _train(scorer, score, args.steps)
                _, python_peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            scorer.load_state_dict(initial)
            _, tensor_peak = _train(scorer, score, args.steps, profile=True)
            print(
                f"{size} | {mode} | {median(times):.2f} | {python_peak / 1024:.1f} | {tensor_peak:.1f} | {losses[-1].item():.6f}"
            )


if __name__ == "__main__":
    main()
