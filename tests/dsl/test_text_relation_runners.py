"""Every generated query member of a recipe over a recipe, through every way of running code.

The relation `channel = compose(heard, prefer)` with `heard = compose(perceive, spell)`
is a recipe over a recipe whose three primitives share the weight name `one`. The
weights record gives several fields the same constant, so the record's values can be
one object. Each member is called from a `define` run directly (the path of `qvr run`),
from a `define` that an experiment runs, from a `program` run by `infer sample`, and from
a `program` fit by `svi`, and every run reproduces the directly computed values. A
`define` that samples runs directly under a seed and by an experiment alike.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import pytest

from quivers.cli import main
from quivers.dsl import loads
from quivers.qiec.entries import invoke_entry

_SOURCE = """import std.strings as S

object Phones : {a, b}
object Letters : {a, b}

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

relation spell [algebra=markov, states=1]
    input Phones
    output Letters
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0, 0), weight=one]
    arc 0 -> 0 [labels=(1, 1), weight=one]
    final 0 [weight=one]

relation prefer [algebra=markov, states=3]
    input Letters
    output Letters
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0, 0), weight=token_a]
    arc 0 -> 0 [labels=(1, 1), weight=token_b]
    arc 0 -> 1 [labels=(0, 0), weight=token_ab]
    arc 1 -> 0 [labels=(1, 1), weight=one]
    arc 0 -> 2 [labels=(1, 1), weight=token_ba]
    arc 2 -> 0 [labels=(0, 0), weight=one]
    final 0 [weight=token_end]

relation heard = compose(perceive, spell)
relation channel = compose(heard, prefer)

define weights(iota : Real) : {one : Real, copy : Real, substitute : Real, delete : Real, insert : Real, stop : Real, token_a : Real, token_b : Real, token_ab : Real, token_ba : Real, token_end : Real} !{} =
    let keep = 1.0 - iota
    return {one = 1.0, copy = keep * 0.75, substitute = keep * 0.15, delete = keep * 0.1, insert = 0.5 * iota, stop = keep, token_a = 0.2, token_b = 0.2, token_ab = 0.25, token_ba = 0.25, token_end = 0.1}

export define limits() : S.Limits !{} =
    return {states = 4000, work = 40000, closure = 64}

export define scores(iota : Real) : Real * Real * Real * Real * Real * Real !{} =
    let w <- weights(iota)
    let lim <- limits()
    let mass <- channel.weight(channel.tape0("abba"), channel.any1, w, lim)
    let conditional <- channel.log_prob(channel.tape0("abba"), channel.tape1("aba"), w, lim)
    let counts <- channel.expected_counts(channel.tape0("abba"), channel.any1, w, lim)
    let top <- channel.best(channel.tape0("abba"), channel.any1, w, lim)
    let spread <- channel.entropy(channel.tape0("abba"), channel.any1, w, lim)
    return (mass, weight_value(conditional), counts.insert, counts.token_b, top.weight, spread)

export define summary(iota : Real) : Real !{} =
    let (mass, conditional, inserts, tokens, top, spread) <- scores(iota)
    return mass + conditional + inserts + tokens + top + spread

export define conditional(iota : Real) : Real !{} =
    let w <- weights(iota)
    let lim <- limits()
    let value <- channel.log_prob(channel.tape0("abba"), channel.tape1("aba"), w, lim)
    return weight_value(value)

export define draw(iota : Real) : Real !{random} =
    let w <- weights(iota)
    let lim <- limits()
    let path <- channel.sample(channel.tape0("abba"), channel.any1, w, lim)
    return path.weight

define members(pair : String[Fin 2], iota : Real) : Real !{} =
    let w <- weights(iota)
    let lim <- limits()
    let mass <- channel.weight(channel.tape0(pair[0]), channel.any1, w, lim)
    let conditional <- channel.log_prob(channel.tape0(pair[0]), channel.tape1(pair[1]), w, lim)
    let counts <- channel.expected_counts(channel.tape0(pair[0]), channel.tape1(pair[1]), w, lim)
    let top <- channel.best(channel.tape0(pair[0]), channel.tape1(pair[1]), w, lim)
    let spread <- channel.entropy(channel.tape0(pair[0]), channel.any1, w, lim)
    return mass + weight_value(conditional) + counts.delete + top.weight + spread

define drawn_pair(pair : String[Fin 2], iota : Real) : Real !{random} =
    let w <- weights(iota)
    let lim <- limits()
    let path <- channel.sample(channel.tape0(pair[0]), channel.any1, w, lim)
    return path.weight

define pairs() : String[Fin 2, Fin 2] !{} =
    return [["abba", "aba"], ["ba", "bba"]]

export define traversed(iota : Real) : Real !{} =
    let data <- pairs()
    let values <- traverse(data, pair -> members(pair, iota))
    return sum(values)

object Item : FinSet 1
object Out : Real 1

export program simulate(iota : Real) : Item -> Out
    let drawn <- draw(iota)
    let total <- summary(iota)
    let out = total + 0.0 * drawn
    return out

export program profile : Item -> Out
    let iota <- sample Beta(concentration1=2.0, concentration0=8.0)
    let data <- pairs()
    let values <- traverse(data, pair -> members(pair, iota))
    let draws <- traverse(data, pair -> drawn_pair(pair, iota))
    let ll = sum(values) + 0.0 * sum(draws)
    score likelihood = ll
    return ll

export program fit : Item -> Out
    let iota <- sample Beta(concentration1=2.0, concentration0=8.0)
    let total <- summary(iota)
    let ll <- conditional(iota)
    let drawn <- draw(iota)
    score observed = ll
    let out = total + 0.0 * drawn
    return out

experiment scored
    program scores
    fix iota = 0.1
    infer sample
    seed 3

experiment simulated
    program simulate
    fix iota = 0.1
    infer sample
    seed 3

experiment traversal
    program traversed
    fix iota = 0.1
    infer sample
    seed 3

experiment drawn_directly
    program draw
    fix iota = 0.1
    infer sample
    seed 3

experiment profiled
    program profile
    infer sample
    seed 3

experiment profile_fit
    program profile
    infer svi(steps = 2, draws = 3)
    seed 1

experiment fitted
    program fit
    infer svi(steps = 2, draws = 3)
    seed 1
"""


@cache
def _module():
    return loads(_SOURCE).qiec


def _direct() -> list[float]:
    value = invoke_entry(_module(), "scores", (0.1,)).value
    return [float(item) for item in value]


def _project(tmp_path: Path) -> Path:
    (tmp_path / ".qvr").mkdir(exist_ok=True)
    path = tmp_path / "channel.qvr"
    path.write_text(_SOURCE)
    return path


def test_every_member_of_a_recipe_over_a_recipe_runs_directly():
    values = _direct()
    assert all(value == value for value in values)
    drawn = invoke_entry(_module(), "simulate", data={"iota": 0.1}, seed=5).value
    assert float(drawn) == pytest.approx(sum(values))


def test_a_define_run_by_an_experiment_reproduces_the_direct_run(tmp_path, capsys):
    path = _project(tmp_path)
    assert main(["experiment", "run", f"{path}:scored", "--json"]) == 0
    record = json.loads(capsys.readouterr().out)["points"][0]["record"]
    assert record["outputs"]["result"]["value"] == pytest.approx(_direct(), rel=1e-12)


def test_members_in_an_inner_define_under_traverse_reproduce_the_direct_run(
    tmp_path, capsys
):
    direct = float(invoke_entry(_module(), "traversed", (0.1,)).value)
    path = _project(tmp_path)
    assert main(["experiment", "run", f"{path}:traversal", "--json"]) == 0
    record = json.loads(capsys.readouterr().out)["points"][0]["record"]
    assert record["outputs"]["result"]["value"] == pytest.approx(direct, rel=1e-12)


def test_a_define_that_samples_runs_directly_and_by_an_experiment(tmp_path, capsys):
    seeded = [
        float(invoke_entry(_module(), "draw", (0.1,), seed=3).value) for _ in "ab"
    ]
    assert seeded[0] == seeded[1]
    path = _project(tmp_path)
    assert main(["experiment", "run", f"{path}:drawn_directly", "--json"]) == 0
    record = json.loads(capsys.readouterr().out)["points"][0]["record"]
    assert record["outputs"]["result"]["value"] == seeded[0]


@pytest.mark.parametrize(
    "experiment", ["simulated", "fitted", "profiled", "profile_fit"]
)
def test_programs_with_every_member_run_under_sampling_and_a_fit(
    tmp_path, capsys, experiment
):
    path = _project(tmp_path)
    assert main(["experiment", "run", f"{path}:{experiment}"]) == 0, capsys.readouterr()
