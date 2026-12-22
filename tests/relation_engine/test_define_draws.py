"""Seeded runs of a `define` that draws through `R.sample`.

A `define` whose row names the module's canonical `random` instance leaves
that instance to its caller. Run directly (`invoke_entry`, `qvr run`, an
experiment with `infer sample`), it is wrapped in a computation that
handles the instance with the core provider's `draw` kind, so the run's
seed drives every draw: the same seed draws the same paths, another seed
other paths, and an unseeded run continues the reference generator. A
program calling the same `define` keeps its own handlers, and its draws
are pinned for each path sampler: the fixed-word sampler, which draws
forward through the observation graph, and the engine's `PathSampler`,
which draws backward through the compiled plan. Each run's seed fixes
its draws under either sampler.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import pytest
import torch

from quivers.cli import main
from quivers.core.relations.switches import engine_options
from quivers.dsl import loads
from quivers.qiec import QiecModule, entries
from quivers.qiec.distributions import seed_reference_rng
from quivers.qiec.entries import invoke_entry
from quivers.qiec.program_runtime import computation_runtime
from quivers.qiec.execution import (
    ExecutionFailure,
    RuntimeConfiguration,
    RuntimeSelection,
)

_SOURCE = """import std.strings as S

object Phones : {a, b}

relation perceive [algebra=markov, states=1]
    input Phones
    output Phones
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0, 0), weight=copy]
    arc 0 -> 0 [labels=(1, 1), weight=copy]
    arc 0 -> 0 [labels=(0, 1), weight=substitute]
    arc 0 -> 0 [labels=(1, 0), weight=substitute]
    arc 0 -> 0 [labels=(0, eps), weight=delete]
    arc 0 -> 0 [labels=(1, eps), weight=delete]
    arc 0 -> 0 [labels=(eps, 0), weight=insert]
    arc 0 -> 0 [labels=(eps, 1), weight=insert]
    final 0 [weight=stop]

define weights(iota : Real) : {one : Real, copy : Real, substitute : Real, delete : Real, insert : Real, stop : Real} !{} =
    let keep = 1.0 - iota
    return {one = 1.0, copy = keep * 0.75, substitute = keep * 0.15, delete = keep * 0.1, insert = 0.5 * iota, stop = keep}

export define draw(iota : Real) : Real !{random} =
    let w <- weights(iota)
    let lim = {states = 4000, work = 40000, closure = 64}
    let path <- perceive.sample(perceive.tape0("abba"), perceive.any1, w, lim)
    let again <- perceive.sample(perceive.tape0("ab"), perceive.any1, w, lim)
    return path.weight + 10.0 * again.weight

export define mass(iota : Real) : Real !{} =
    let w <- weights(iota)
    let lim = {states = 4000, work = 40000, closure = 64}
    perceive.weight(perceive.tape0("abba"), perceive.any1, w, lim)

object Item : FinSet 1
object Out : Real 1

export program drawn(iota : Real) : Item -> Out
    let value <- draw(iota)
    return value

experiment direct
    program draw
    fix iota = 0.1
    infer sample
    seed 7

experiment direct_again
    program draw
    fix iota = 0.1
    infer sample
    seed 7

experiment direct_other
    program draw
    fix iota = 0.1
    infer sample
    seed 8

experiment through_program
    program drawn
    fix iota = 0.1
    infer sample
    seed 7
"""

_SAMPLER_DRAWS = {
    # the program's draws at seeds 7, 8 and 11 under the fixed-word sampler
    False: {7: 4.105607259375001, 8: 4.287459726562501, 11: 0.3918659765625001},
    # the same draws under the engine's sampler
    True: {7: 0.7335847265625002, 8: 0.5716612968750002, 11: 0.8275983890625003},
}
"""The pinned draws, keyed by whether the relation engine is on."""


@pytest.fixture(params=[False, True], ids=["fixed_word", "engine"])
def program_draws(request):
    """The pinned draws of one sampler, with the engine set to use it."""
    with engine_options(enabled=request.param):
        yield _SAMPLER_DRAWS[request.param]


@cache
def _module() -> QiecModule:
    module = loads(_SOURCE).qiec
    assert module is not None
    return module


def _draw(seed: int | None) -> float:
    return float(
        torch.as_tensor(invoke_entry(_module(), "draw", (0.1,), seed=seed).value)
    )


def _project(tmp_path: Path) -> Path:
    (tmp_path / ".qvr").mkdir(exist_ok=True)
    path = tmp_path / "draws.qvr"
    path.write_text(_SOURCE)
    return path


def test_a_program_calling_the_define_draws_as_before(program_draws):
    for seed, expected in program_draws.items():
        run = invoke_entry(_module(), "drawn", data={"iota": 0.1}, seed=seed)
        assert float(torch.as_tensor(run.value)) == expected


def test_the_same_seed_draws_the_same_and_another_seed_differs():
    assert _draw(7) == _draw(7)
    assert _draw(8) == _draw(8)
    assert len({_draw(seed) for seed in (7, 8, 11)}) == 3


def test_a_direct_run_draws_what_a_program_calling_it_draws(program_draws):
    for seed, expected in program_draws.items():
        assert _draw(seed) == expected


def test_an_unseeded_run_continues_the_reference_generator(program_draws):
    seed_reference_rng(7)
    assert _draw(None) == program_draws[7]
    following = _draw(None)
    seed_reference_rng(7)
    assert [_draw(None), _draw(None)] == [program_draws[7], following]


def test_the_run_reports_the_define_and_its_runtime():
    run = invoke_entry(_module(), "draw", (0.1,), seed=7)
    assert run.entry.name == "draw"
    assert run.result.computation == "draw"
    assert run.result.runtime == "core"
    assert run.result.trace
    assert run.to_data()["kind"] == "computation"


def test_only_a_define_drawing_from_random_is_wrapped():
    module = _module()
    assert entries._draw_wrapper(module, "mass") is None
    wrapped = entries._draw_wrapper(module, "draw")
    assert wrapped is not None
    extended, name = wrapped
    assert name == "__draw_draw"
    assert entries._draw_wrapper(module, "draw") is wrapped
    wrapper = next(item for item in extended.computations if item.name == name)
    assert not wrapper.type.effects.entries
    # the wrapper is not an entry of the module the caller holds
    assert all(point.name != name for point in entries.entry_points(module))


def test_an_explicit_core_runtime_keeps_its_handlers_and_draws(program_draws):
    module = _module()
    assert module is not None
    # the draw handler joins an explicit core configuration and keeps its
    # options, here the default runtime's, which configure the relation's
    # query handlers to be served by their declaration
    runtime = computation_runtime(module, "draw")
    run = invoke_entry(module, "draw", (0.1,), runtime=runtime, seed=7)
    assert float(torch.as_tensor(run.value)) == program_draws[7]
    # an explicit configuration is the whole runtime: one configuring no
    # handler leaves the relation's query handler unbound, and the draw
    # handler alone does not bind it
    unconfigured = RuntimeConfiguration(
        selections=(RuntimeSelection(provider="core", options={"handlers": {}}),)
    )
    for bare in (unconfigured, RuntimeConfiguration()):
        with pytest.raises(ExecutionFailure, match="no runtime clauses are attached"):
            invoke_entry(module, "draw", (0.1,), runtime=bare, seed=7)


def test_a_runtime_without_a_core_selection_is_left_alone():
    assert (
        entries._with_draw_handler(
            RuntimeConfiguration(selections=(RuntimeSelection(provider="other"),))
        )
        is None
    )


def test_a_draw_without_the_wrapper_is_still_unhandled(monkeypatch):
    monkeypatch.setattr(entries, "_draw_wrapper", lambda module, name: None)
    with pytest.raises(ExecutionFailure) as refused:
        invoke_entry(_module(), "draw", (0.1,), seed=7)
    assert refused.value.diagnostic.code == "qiec-run-unhandled"
    assert "requests Random.sample on the instance 'random' of its row" in str(
        refused.value.diagnostic.message
    )


def test_qvr_run_with_a_seed_draws_reproducibly(tmp_path, capsys, program_draws):
    path = _project(tmp_path)

    def run(seed: str) -> float:
        assert main(["run", str(path), "draw", "0.1", "--seed", seed, "--json"]) == 0
        return float(json.loads(capsys.readouterr().out)["value"])

    first = run("7")
    assert first == program_draws[7]
    assert run("7") == first
    assert run("8") == program_draws[8]


def test_experiments_with_infer_sample_draw_reproducibly(
    tmp_path, capsys, program_draws
):
    path = _project(tmp_path)

    def value(experiment: str) -> float:
        assert main(["experiment", "run", f"{path}:{experiment}", "--json"]) == 0
        record = json.loads(capsys.readouterr().out)["points"][0]["record"]
        return float(record["outputs"]["result"]["value"])

    direct = value("direct")
    assert direct == program_draws[7]
    assert value("direct_again") == direct
    assert value("direct_other") == program_draws[8]
    assert value("through_program") == direct
