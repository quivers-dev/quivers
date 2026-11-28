"""Compare exact, beam, and regular EP messages on compact binary string graphs."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import log
from unittest.mock import patch
from weakref import ref

import torch

from quivers.core.relations import (
    FiniteStringBeliefPlan,
    RelationLimitError,
    StringFactorGraph,
    regular_projection,
)
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    CoreRuntimeProvider,
    ParameterId,
    PrunedStringBPConfig,
    PrunedStringGraphRequest,
    PrunedStringGraphRuntimeProvider,
    QiecModule,
    RationalRelationSpec,
    RegularStringEPConfig,
    RegularStringEPRequest,
    RegularStringEPRuntimeProvider,
    RuntimeConfiguration,
    StringFactorGraphSpec,
    TreeStringGraphRequest,
    TreeStringGraphRuntimeProvider,
    dumps,
    loads,
    run_named,
)
from tests.evidence.counters import memory
from tools.benchmark_string_messages import _measure, _size


_SYMBOLS = (0, 1)
_PAIRS = tuple(product(_SYMBOLS, repeat=2))
_FEATURES = ((0,), (1,), *_PAIRS)
_NAMES = ("x", "y")
_INITIAL = ((7, 5), (6, 9))
_TRANSITIONS = (((11, 7), (5, 13)), ((13, 8), (7, 11)))
_COUPLING = ((13, 7), (6, 11))
_PENALTIES = (0.0, 0.025, 0.1, 0.3)
_MODULE = "string_message_scaling"
_MAX_ENTRIES = 5_000
_MAX_STATES = 80_000
_MAX_WORK = 250_000
_MAX_MOMENTS = 100_000
_PROFILE_MOMENTS = 512
_MAX_PREFIX_CELLS = 32
_MAX_SWEEPS = 8
_BEAM = 16

type _Word = tuple[int, ...]
type _Matrix = tuple[tuple[int, int], tuple[int, int]]
type _Arc = tuple[int, int, tuple[int, ...], str]


@dataclass(frozen=True, slots=True)
class _Model:
    source: str
    graph: StringFactorGraphSpec
    reference: RationalRelationSpec
    weights: dict[ParameterId, torch.Tensor]
    words: tuple[_Word, ...]

    def projection(self, penalty: float, iterations: int) -> RegularStringEPConfig:
        return RegularStringEPConfig(
            bases=tuple((name, self.reference) for name in _NAMES),
            features=tuple((name, _FEATURES) for name in _NAMES),
            penalty=penalty,
            max_sweeps=_MAX_SWEEPS,
            max_states=_MAX_STATES,
            max_work=_MAX_WORK,
            tolerance=5e-4,
            projection_tolerance=1e-4,
            projection_max_iterations=iterations,
        )


@dataclass(frozen=True, slots=True)
class _Row:
    status: str
    probabilities: torch.Tensor | None = None
    marginal_size: tuple[int, int] | None = None
    site_features: int | None = None
    sweeps: int | None = None
    moments: int | None = None
    beam_cells: int | None = None
    beam_arc_examinations: int | None = None
    detail: str = ""


def _transpose(matrix: _Matrix) -> _Matrix:
    (a, b), (c, d) = matrix
    return (a, c), (b, d)


def _mass(length: int, coupling: _Matrix) -> int:
    alpha = [_INITIAL[0][x] * _INITIAL[1][y] * coupling[x][y] for x, y in _PAIRS]
    left, right = _TRANSITIONS
    for _ in range(1, length):
        alpha = [
            coupling[u][v]
            * sum(
                alpha[i] * left[x][u] * right[y][v] for i, (x, y) in enumerate(_PAIRS)
            )
            for u, v in _PAIRS
        ]
    return sum(alpha)


def _word_mass(word: _Word, axis: int, coupling: _Matrix) -> int:
    other = 1 - axis
    if axis:
        coupling = _transpose(coupling)
    own, hidden = _TRANSITIONS[axis], _TRANSITIONS[other]
    letter = word[0]
    alpha = [
        _INITIAL[axis][letter] * _INITIAL[other][z] * coupling[letter][z]
        for z in _SYMBOLS
    ]
    for x, u in zip(word[:-1], word[1:], strict=True):
        alpha = [
            own[x][u] * coupling[u][v] * sum(alpha[z] * hidden[z][v] for z in _SYMBOLS)
            for v in _SYMBOLS
        ]
    return sum(alpha)


def _oracle(
    words: tuple[_Word, ...], coupling: _Matrix = _COUPLING
) -> tuple[int, tuple[tuple[Fraction, ...], ...]]:
    normalizer = _mass(len(words[0]), coupling)
    rows = tuple(
        tuple(Fraction(_word_mass(word, axis, coupling), normalizer) for word in words)
        for axis in range(2)
    )
    assert all(sum(row) == 1 for row in rows)
    return normalizer, rows


def _enumerated_weight(x: _Word, y: _Word, coupling: _Matrix) -> int:
    weight = _INITIAL[0][x[0]] * _INITIAL[1][y[0]] * coupling[x[0]][y[0]]
    left, right = _TRANSITIONS
    for i in range(1, len(x)):
        weight *= left[x[i - 1]][x[i]] * right[y[i - 1]][y[i]] * coupling[x[i]][y[i]]
    return weight


def _render_relation(
    name: str,
    sides: tuple[str, ...],
    states: int,
    arcs: Iterable[_Arc],
    finals: Iterable[int],
) -> str:
    lines = [f"relation {name} [algebra=logprob, states={states}]"]
    lines.extend(f"    {side} Bit" for side in sides)
    lines.append("    initial 0 [weight=unit]")
    for start, end, symbols, weight in arcs:
        labels = ", ".join(map(str, symbols))
        lines.append(f"    arc {start} -> {end} [labels=({labels}), weight={weight}]")
    lines.extend(f"    final {state} [weight=unit]" for state in finals)
    return "\n".join(lines)


def _fixture(length: int, coupling: _Matrix = _COUPLING) -> _Model:
    weights = {"unit": 1}
    source = ["object Bit : FinSet 2"]
    for axis, name in enumerate(("left_prior", "right_prior")):
        init = {f"{name}_start_{x}": _INITIAL[axis][x] for x in _SYMBOLS}
        step = {f"{name}_step_{x}{y}": _TRANSITIONS[axis][x][y] for x, y in _PAIRS}
        weights.update(init | step)
        starts = [(0, 1 + x, (x,), f"{name}_start_{x}") for x in _SYMBOLS]
        transitions = [
            (1 + 2 * (i - 1) + x, 1 + 2 * i + y, (y,), f"{name}_step_{x}{y}")
            for i in range(1, length)
            for x, y in _PAIRS
        ]
        source.append(
            _render_relation(
                name,
                ("output",),
                2 * length + 1,
                (*starts, *transitions),
                (2 * length - 1, 2 * length),
            )
        )
    weights.update({f"pair_{x}{y}": coupling[x][y] for x, y in _PAIRS})
    source.append(
        _render_relation(
            "coupled",
            ("input", "output"),
            length + 1,
            (
                (i, i + 1, (x, y), f"pair_{x}{y}")
                for i in range(length)
                for x, y in _PAIRS
            ),
            (length,),
        )
    )
    source.append(
        _render_relation(
            "reference",
            ("output",),
            length + 1,
            ((i, i + 1, (x,), "unit") for i in range(length) for x in _SYMBOLS),
            (length,),
        )
    )
    source.append("""string_graph aligned
    variable x : Bit
    variable y : Bit
    factor coupled(x, y)
    factor left_prior(x)
    factor right_prior(y)

string_graph_score partition : LogWeight [operation=tree_partition, graph=aligned]
string_graph_score word_score : LogWeight [operation=tree_log_prob, graph=aligned]
""")
    authored = "\n\n".join(source)
    compiler = Compiler(parse(authored), module_name=_MODULE)
    return _Model(
        authored,
        compiler.string_graph_specs["aligned"],
        compiler.relation_specs["reference"],
        {
            ParameterId.derive(_MODULE, "relation_weights", name): torch.tensor(
                log(weight), dtype=torch.float64
            )
            for name, weight in weights.items()
        },
        tuple(product(_SYMBOLS, repeat=length)),
    )


def _exact(
    graph: StringFactorGraph, words: tuple[_Word, ...], expected_mass: int
) -> _Row:
    queries = tuple(
        graph.tree_marginal(name, max_states=_MAX_STATES, max_work=_MAX_WORK)
        for name in _NAMES
    )
    for query in queries:
        torch.testing.assert_close(
            query.partition(),
            torch.tensor(log(expected_mass), dtype=torch.float64),
            rtol=0,
            atol=1e-11,
        )
    scores = torch.stack(
        tuple(
            torch.stack(tuple(query.log_prob(word).exp() for word in words))
            for query in queries
        )
    )
    return _Row("exact", scores, _size(tuple(query.relation for query in queries)))


def _projected(
    model: _Model, config: RegularStringEPConfig, *, max_moments: int = _MAX_MOMENTS
) -> _Row:
    try:
        result = config.infer(
            model.graph,
            model.weights,
            max_moment_evaluations=max_moments,
            max_prefix_group_cells=_MAX_PREFIX_CELLS,
        )
    except RelationLimitError as error:
        return _Row("resource_limit", detail=str(error))
    beliefs = tuple(result.marginals[name] for name in _NAMES)
    scores = torch.stack(
        tuple(
            torch.stack(tuple(belief.log_prob(word).exp() for word in model.words))
            for belief in beliefs
        )
    )
    return _Row(
        result.status,
        scores,
        _size(tuple(belief.relation for belief in beliefs)),
        site_features=sum(len(site.features) for site in result.sites),
        sweeps=result.sweeps,
        moments=result.moment_evaluations,
        detail=", ".join(update.fit.status for update in result.updates)
        if result.status == "projection_failed"
        else "",
    )


def _beam(graph: StringFactorGraph, words: tuple[_Word, ...]) -> _Row:
    cells = len(words) ** 2 + 2 * len(words)
    try:
        plan = FiniteStringBeliefPlan(
            graph,
            dict.fromkeys(_NAMES, words),
            max_entries=_MAX_ENTRIES,
            max_states=_MAX_STATES,
            max_work=_MAX_WORK,
        )
    except RelationLimitError as error:
        return _Row("resource_limit", beam_cells=cells, detail=str(error))
    result = plan.run_pruned(beam=min(len(words), _BEAM), max_sweeps=_MAX_SWEEPS)
    examinations = sum(
        query.work.candidate_arcs for factor in plan._tables for query in factor.queries
    )
    status = f"{result.status} (truncated)" if result.truncated else result.status
    if result.log_marginals is None:
        return _Row(
            status,
            sweeps=result.sweeps,
            beam_cells=cells,
            beam_arc_examinations=examinations,
            detail=result.diagnostic or "",
        )
    probabilities = torch.stack(
        tuple(result.log_marginals[name].exp() for name in _NAMES)
    )
    prefixes = tuple(
        len(
            {
                word[:end]
                for i, word in enumerate(words)
                if torch.isfinite(result.log_marginals[name][i])
                for end in range(len(word) + 1)
            }
        )
        for name in _NAMES
    )
    return _Row(
        status,
        probabilities,
        (sum(prefixes), sum(size - 1 for size in prefixes)),
        sweeps=result.sweeps,
        beam_cells=cells,
        beam_arc_examinations=examinations,
    )


def _native_declaration(name: str, handler: str, result: str) -> str:
    return f"""
instance {name}_compute : Compute[Unit, {result}]
handler {handler} for Compute[Unit, {result}] : {result} -> {result} [coverage=total, forwards=none, implementation=foreign]
    apply resumes 1

define {name} : {result} !{{}} =
    handle {name}_compute with {handler} in
        let report <- perform {name}_compute.apply(unit)
        return report
"""


def _projection_entry(
    model: _Model, config: RegularStringEPConfig
) -> tuple[RegularStringEPRequest, str]:
    request = RegularStringEPRequest(
        graph=model.graph, config=config, variable="x", words=model.words
    )
    n = len(model.words)
    source = _native_declaration(
        "projected",
        request.handler_name,
        f"(String * String * Int * Bool * Real * Bool * Tensor[LogWeight]([{n}]) * Int)",
    )
    return request, source


def _regular_runtime(
    model: _Model, request: RegularStringEPRequest, max_moments: int
) -> RuntimeConfiguration:
    return RuntimeConfiguration(
        providers=(
            RegularStringEPRuntimeProvider(
                request,
                model.weights,
                max_moment_evaluations=max_moments,
                max_prefix_group_cells=_MAX_PREFIX_CELLS,
            ),
        )
    )


def _verify_native(
    model: _Model,
    mass: int,
    beam: _Row,
    projected: _Row,
    config: RegularStringEPConfig,
) -> None:
    n = len(model.words)
    projection, projection_source = _projection_entry(model, config)
    pruning = PrunedStringGraphRequest(
        graph=model.graph,
        variable="x",
        config=PrunedStringBPConfig(
            supports=tuple((name, model.words) for name in _NAMES),
            beam=min(n, _BEAM),
            max_sweeps=_MAX_SWEEPS,
            max_entries=_MAX_ENTRIES,
            max_states=_MAX_STATES,
            max_work=_MAX_WORK,
        ),
    )
    source = (
        model.source
        + projection_source
        + _native_declaration(
            "pruned",
            pruning.handler_name,
            f"(String * String * Int * Real * Bool * Tensor[LogWeight]([{n}]) * Bool * Tensor[LogWeight]([4, 3]))",
        )
    )
    compiled = Compiler(parse(source), module_name=_MODULE)
    module = loads(dumps(compiled.qiec_module))
    assert isinstance(module, QiecModule)
    assert compiled.string_graph_specs["aligned"] == model.graph
    assert loads(dumps(projection)) == projection and loads(dumps(pruning)) == pruning
    exact = TreeStringGraphRequest(
        graph=model.graph,
        variable="x",
        max_states=_MAX_STATES,
        max_work=_MAX_WORK,
    )
    assert loads(dumps(exact)) == exact
    tree = TreeStringGraphRuntimeProvider.for_score("partition", exact, model.weights)
    pruned = PrunedStringGraphRuntimeProvider(pruning, model.weights)
    log_mass = run_named(
        module,
        "partition",
        runtime=RuntimeConfiguration(providers=(CoreRuntimeProvider(), tree)),
    ).value
    assert isinstance(log_mass, torch.Tensor)
    torch.testing.assert_close(
        log_mass, torch.tensor(log(mass), dtype=torch.float64), rtol=0, atol=1e-11
    )
    word = model.words[1]
    word_query = TreeStringGraphRuntimeProvider.for_score(
        "word_score", exact.with_(word=word), model.weights
    )
    score = run_named(
        module,
        "word_score",
        runtime=RuntimeConfiguration(providers=(CoreRuntimeProvider(), word_query)),
    ).value
    assert isinstance(score, torch.Tensor)
    expected = log(float(Fraction(_word_mass(word, 0, _COUPLING), mass)))
    torch.testing.assert_close(score, score.new_tensor(expected), rtol=0, atol=1e-11)
    pruned_report = run_named(
        module, "pruned", runtime=RuntimeConfiguration(providers=(pruned,))
    ).value
    assert isinstance(pruned_report, tuple)
    assert pruned_report[0] == beam.status.partition(" ")[0]
    assert int(pruned_report[2]) == (beam.sweeps or 0)
    if beam.probabilities is not None:
        torch.testing.assert_close(
            pruned_report[5].exp(), beam.probabilities[0], rtol=0, atol=0
        )
        assert bool(pruned_report[4]) == ("truncated" in beam.status)
    else:
        assert pruned_report[1] == beam.detail
        assert not bool(pruned_report[6])
    regular_report = run_named(
        module, "projected", runtime=_regular_runtime(model, projection, _MAX_MOMENTS)
    ).value
    assert isinstance(regular_report, tuple)
    assert regular_report[0] == projected.status
    assert int(regular_report[2]) == (projected.sweeps or 0)
    if projected.probabilities is not None:
        assert bool(regular_report[5])
        torch.testing.assert_close(
            regular_report[6].exp(), projected.probabilities[0], rtol=0, atol=0
        )
    else:
        assert not bool(regular_report[5])


@dataclass(frozen=True, slots=True)
class _MomentStorage:
    calls: int
    moments_with_unpack: int
    largest_first_unpack_bytes: int


def _observe_moment_storage[T](body: Callable[[], T]) -> tuple[T, _MomentStorage]:
    # Restrict the measurement to each normalizer's own coefficient
    # backward. A weak reference leaves ownership with the autograd tape.
    evaluate = regular_projection._MomentPlan.__call__
    calls = unpacked = largest = 0

    def observed(plan, coefficients):
        nonlocal calls, unpacked, largest
        calls += 1
        saved: list[ref[torch.Tensor]] = []
        first = True

        def pack(value: torch.Tensor) -> torch.Tensor:
            held = value.detach()
            saved.append(ref(held))
            return held

        def unpack(value: torch.Tensor) -> torch.Tensor:
            nonlocal first, unpacked, largest
            if first:
                first = False
                unpacked += 1
                storages = {}
                for weak in saved:
                    if (held := weak()) is not None:
                        storage = held.untyped_storage()
                        storages[storage.data_ptr()] = storage.nbytes()
                largest = max(largest, sum(storages.values()))
            return value

        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            return evaluate(plan, coefficients)

    with patch.object(regular_projection._MomentPlan, "__call__", observed):
        result = body()
    return result, _MomentStorage(calls, unpacked, largest)


@dataclass(frozen=True, slots=True)
class _RegularMemory:
    status: str
    site_features: int | None
    mean_word_tv: float | None
    storage: _MomentStorage
    allocated_bytes: int
    additional_peak_bytes: int


def _profile_regular_memory(
    model: _Model,
    config: RegularStringEPConfig,
    exact: torch.Tensor,
    *,
    max_moments: int = _PROFILE_MOMENTS,
) -> _RegularMemory:
    projected = _projected(model, config, max_moments=max_moments)
    request, source = _projection_entry(model, config)
    module = loads(
        dumps(Compiler(parse(model.source + source), module_name=_MODULE).qiec_module)
    )
    assert isinstance(module, QiecModule)
    runtime = _regular_runtime(model, request, max_moments)

    def run() -> tuple:
        result = run_named(module, "projected", runtime=runtime).value
        assert isinstance(result, tuple)
        return result

    (status, reason, sweeps, _, _, available, scores, _), storage = (
        _observe_moment_storage(run)
    )
    assert status == projected.status
    assert scores.dtype == torch.float64 and not scores.requires_grad
    assert bool(available) == (projected.probabilities is not None)
    error = None
    if projected.probabilities is None:
        assert reason == projected.detail and scores.isneginf().all()
    else:
        assert int(sweeps) == projected.sweeps
        torch.testing.assert_close(
            scores.exp(), projected.probabilities[0], rtol=0, atol=0
        )
        assert storage.calls == projected.moments
        error = (projected.probabilities - exact).abs().sum(dim=1).mean().item() / 2

    cpu_reports = []

    def cpu_pass() -> None:
        cpu_reports.append(run())

    allocator = memory(cpu_pass)
    (reference,) = cpu_reports
    assert reference[0] == status and reference[1] == reason
    torch.testing.assert_close(reference[6], scores, rtol=0, atol=0)
    return _RegularMemory(
        status,
        projected.site_features,
        error,
        storage,
        allocator.allocated_bytes,
        allocator.peak_bytes,
    )


def _print_regular_memory(iterations: int) -> None:
    model = _fixture(2)
    _, rows = _oracle(model.words)
    exact = torch.tensor(rows, dtype=torch.float64)
    print(
        "Penalty | Status | Mean word TV | Site features | Moment calls | "
        "Moments with unpack | Largest first-unpack saved bytes | "
        "CPU allocated bytes | CPU additional peak bytes"
    )
    print(" | ".join(("---",) * 9))
    for penalty in _PENALTIES:
        row = _profile_regular_memory(
            model, model.projection(penalty, iterations), exact
        )
        fields = (
            penalty,
            row.status,
            f"{row.mean_word_tv:.8g}" if row.mean_word_tv is not None else None,
            row.site_features,
            row.storage.calls,
            row.storage.moments_with_unpack,
            row.storage.largest_first_unpack_bytes,
            row.allocated_bytes,
            row.additional_peak_bytes,
        )
        print(" | ".join("—" if field is None else str(field) for field in fields))


def _verify_small() -> None:
    outcomes = []
    for coupling in (_COUPLING, _transpose(_COUPLING)):
        model = _fixture(2, coupling)
        normalizer, row = _oracle(model.words, coupling)
        entries = {
            (x, y): _enumerated_weight(x, y, coupling)
            for x, y in product(model.words, repeat=2)
        }
        assert sum(entries.values()) == normalizer
        assert row == (
            tuple(
                Fraction(sum(entries[x, y] for y in model.words), normalizer)
                for x in model.words
            ),
            tuple(
                Fraction(sum(entries[x, y] for x in model.words), normalizer)
                for y in model.words
            ),
        )
        outcome = _exact(model.graph.bind(model.weights), model.words, normalizer)
        torch.testing.assert_close(
            outcome.probabilities,
            torch.tensor(row, dtype=torch.float64),
            rtol=0,
            atol=1e-12,
        )
        outcomes.append((normalizer, outcome.probabilities))
    assert outcomes[0][0] != outcomes[1][0]
    assert not torch.equal(outcomes[0][1], outcomes[1][1])


def main() -> None:
    """Report accuracy, representation, counted work, time, and Python allocation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=(2, 4, 6, 8, 10))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--projection-iterations", type=int, default=2048)
    parser.add_argument(
        "--profile-moment-memory",
        action="store_true",
        help="measure checked regular EP local backward storage on length two",
    )
    args = parser.parse_args()
    if args.repeats < 1 or any(not 2 <= length <= 10 for length in args.lengths):
        parser.error("use positive repeats and word lengths from 2 through 10")
    if args.projection_iterations < 0:
        parser.error("projection iterations must be nonnegative")
    if args.profile_moment_memory and tuple(args.lengths) != (2,):
        parser.error("--profile-moment-memory requires --lengths 2")
    torch.set_num_threads(1)
    _verify_small()
    if args.profile_moment_memory:
        _print_regular_memory(args.projection_iterations)
        return
    print(
        "Length | Method | Status | Mean word TV | Marginal states/arcs | Site features | Sweeps | Moment calls | Beam cells requested | Beam build arc examinations | Median ms | Peak Python KiB"
    )
    print("--- | " * 11 + "---", flush=True)
    for length in args.lengths:
        model = _fixture(length)
        mass, expected_rows = _oracle(model.words)
        probabilities = torch.tensor(expected_rows, dtype=torch.float64)
        runs = {
            "exact sparse tree": lambda: _exact(
                model.graph.bind(model.weights), model.words, mass
            ),
            "finite beam": lambda: _beam(model.graph.bind(model.weights), model.words),
        }
        configurations = {
            penalty: model.projection(penalty, args.projection_iterations)
            for penalty in _PENALTIES
        }
        for penalty, config in configurations.items():
            runs[f"regular EP λ={penalty:g}"] = lambda config=config: _projected(
                model, config
            )
        results = {}
        for name, run in runs.items():
            result, ms, kib = _measure(run, args.repeats)
            results[name] = result
            error = "—"
            if result.probabilities is not None:
                deviations = (result.probabilities - probabilities).abs().sum(dim=1)
                error = f"{deviations.mean().item() / 2:.8g}"
                torch.testing.assert_close(
                    result.probabilities.sum(dim=1),
                    torch.ones(2, dtype=torch.float64),
                    rtol=0,
                    atol=1e-11,
                )
                if name == "exact sparse tree" or (
                    name == "finite beam" and len(model.words) <= _BEAM
                ):
                    torch.testing.assert_close(
                        result.probabilities, probabilities, rtol=0, atol=1e-12
                    )
            fields = (
                length,
                name,
                f"{result.status}: {result.detail}" if result.detail else result.status,
                error,
                "/".join(map(str, result.marginal_size))
                if result.marginal_size
                else None,
                result.site_features,
                result.sweeps,
                result.moments,
                result.beam_cells,
                result.beam_arc_examinations,
                f"{ms:.1f}",
                f"{kib:.1f}",
            )
            print(
                " | ".join("—" if field is None else str(field) for field in fields),
                flush=True,
            )
        if length in {2, 6, max(args.lengths)}:
            _verify_native(
                model,
                mass,
                results["finite beam"],
                results["regular EP λ=0.1"],
                configurations[0.1],
            )


if __name__ == "__main__":
    main()
