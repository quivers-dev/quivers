"""A declared instance keeps one identity in its own module and in every importer.

A module that declares `instance random : Random` or `instance score : Score`
makes that instance the one its programs and its generated draws perform.
Checked as the root, the module's declaration is bare; flattened into an
importer, it is qualified by the module. Every request that performs the
instance and every row and `handle` that names it must agree on which of
the two it is, wherever the module is checked.

The tests build each case from a use that waits on it: a module of latency
races, whose functor handles the module's declared `score`, imported by a
module of binned races and, through it, by a module of examples that also
weighs a program of its own; a functor that handles the module's declared
`random`; and a string graph whose generated `sample` draws its seed on the
module's declared `random`.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from quivers.cli import main
from quivers.dsl import loads
from quivers.dsl.loading import load
from quivers.testing import run_module

_CHRON = """object Values : Real 1

export signature LatencyLaw
    family Params : Type
    define law(p : Params) : Sampleable[Real] !{}

export signature RecordedLatency
    include LatencyLaw
    define record(p : Params, time : Real, code : Int) : Real !{score}

object Trial : FinSet 1

export module Recorded(L : LatencyLaw) : RecordedLatency
    export family Params : Type = L.Params
    export define law(p : Params) : Sampleable[Real] !{} =
        L.law(p)
    program clock(p : L.Params, time : Real, code : Int) : Trial -> Values
        let law <- L.law(p)
        observe time <- law [cens=code]
        return time
    export define record(p : Params, time : Real, code : Int) : Real !{score} =
        clock(p, time, code)
"""

_LAWS = """import lexi.chron as C

module ExponentialFamily : C.LatencyLaw
    record Parameters {rate : Real}
    export family Params : Type = Parameters
    export define law(p : Params) : Sampleable[Real] !{} =
        return Exponential(rate=p.rate)

export module ExponentialLaw = C.Recorded(ExponentialFamily)
"""

_RACES = """import lexi.chron as C
import std.data as D
import std.weights as weights

export family Record : Type
    constructor Finish : Int, Real -> Record
    constructor Deadline : Real -> Record

instance score : Score

object Trial : FinSet 1

family Measurement : Type = Real

program clock(law : Sampleable[Real], time : Real, code : Int) : Trial -> Measurement
    observe time <- law [cens=code]
    return time
export clock

define each(laws : D.List[Sampleable[Real]], time : Real, winner : Int) : Int !{score} =
    D.fold_left[Sampleable[Real], Int](advance, 0, laws)
where
    define advance(position : Int, law : Sampleable[Real]) : Int !{score} =
        let observed <- clock(law, time, select(position == winner, 0, 1))
        return position + 1

program clocks(laws : D.List[Sampleable[Real]], time : Real, winner : Int) : Trial -> Measurement
    let count <- each(laws, time, winner)
    return time
export clocks

define clocks_run(laws : D.List[Sampleable[Real]], time : Real, winner : Int) : Real * LogWeight !{} =
    handle score with weights.weigh in
        clocks(laws, time, winner)

export module Race(Law : C.LatencyLaw)
    program race[Clock : Nat](p : Law.Params, time : Real[Fin Clock], code : Int[Fin Clock]) : Clock -> Measurement
        let law <- Law.law(p)
        observe time : Clock <- law [cens=code]
        return time
    export race
    export define run[Clock : Nat](p : Law.Params, time : Real[Fin Clock], code : Int[Fin Clock]) : Real[Fin Clock] * LogWeight !{} =
        handle score with weights.weigh in
            race[Clock](p, time, code)

export define score(laws : D.List[Sampleable[Real]], observation : Record) : Real !{} =
    case observation
        Deadline(time) =>
            let run <- clocks_run(laws, time, -1)
            return weight_value(run[1])
        Finish(winner, time) =>
            let run <- clocks_run(laws, time, winner)
            return weight_value(run[1])
"""

_RACING = """import lexi.races as Race
import std.data as D

export define unfinished(laws : D.List[Sampleable[Real]], deadline : Real) : Real !{} =
    let scored <- Race.score(laws, Race.Deadline(deadline))
    return exp(scored)
"""

# Two exponential clocks of rates 2 and 3: none has finished by 0.4 with
# probability exp(-2). The plated race of two right-censored rate-2 clocks at
# 0.4 weighs -1.6, and the examples' own exact rate-2 time at 0.5 weighs
# log(2) - 1.
_EXAMPLES = f"""import std.weights as Weights
import std.data as D
import lexi.racing as Racing
import lexi.races as Races
import lexi.laws as Laws

object Trial : FinSet 1

module Rated = Races.Race(Laws.ExponentialLaw)

family Measurement : Type = Real

program reach(rate : Real, time : Real) : Trial -> Measurement
    observe time <- Exponential(rate=rate)
    return time

define reached(rate : Real, time : Real) : Real * LogWeight !{{}} =
    handle score with Weights.weigh in
        reach(rate, time)

define binned() : Bool !{{}} =
    let laws : D.List[Sampleable[Real]] = D.Cons(Exponential(rate=2.0), D.Cons(Exponential(rate=3.0), D.Nil))
    let left <- Racing.unfinished(laws, 0.4)
    return abs(left - ({math.exp(-2.0)!r})) <= 1e-12

define plated() : Bool !{{}} =
    let p : Laws.ExponentialLaw.Params = {{rate = 2.0}}
    let run <- Rated.run[2](p, [0.4, 0.4], [1, 1])
    return abs(weight_value(run[1]) - (-1.6)) <= 1e-12

define own() : Bool !{{}} =
    let run <- reached(2.0, 0.5)
    return abs(weight_value(run[1]) - ({math.log(2.0) - 1.0!r})) <= 1e-12

test "a binned race scores through the imported race" [numbers=float64] =
    expect binned()

test "the imported functor weighs its race in the importer" [numbers=float64] =
    expect plated()

test "the importer weighs its own program on the built-in instance" [numbers=float64] =
    expect own()
"""


def _write(tmp_path: Path, modules: dict[str, str]) -> Path:
    package = tmp_path / "lexi"
    package.mkdir()
    for name, text in modules.items():
        (package / f"{name}.qvr").write_text(text)
    return package


def _races_project(tmp_path: Path, races: str = _RACES) -> Path:
    return _write(
        tmp_path,
        {
            "chron": _CHRON,
            "laws": _LAWS,
            "races": races,
            "racing": _RACING,
            "examples": _EXAMPLES,
        },
    )


def test_an_importer_of_the_race_checks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The race, a binned race importing it, and their examples all check."""
    package = _races_project(tmp_path)
    files = [str(package / f"{name}.qvr") for name in ("races", "racing", "examples")]
    assert main(["check", "--no-cache", "--root", str(tmp_path), *files]) == 0
    assert capsys.readouterr().out == "".join(f"OK {file}\n" for file in files)


def test_the_examples_run_the_imported_race(tmp_path: Path) -> None:
    """Both instances are weighed: the race's declared one and the built-in one."""
    package = _races_project(tmp_path)
    report = run_module(package / "examples.qvr", roots=(tmp_path,))
    assert not report.error, report.error
    assert {result.name: result.status for result in report.results} == {
        "a binned race scores through the imported race": "passed",
        "the imported functor weighs its race in the importer": "passed",
        "the importer weighs its own program on the built-in instance": "passed",
    }


def test_the_race_without_its_declaration_also_runs(tmp_path: Path) -> None:
    """Control: on the built-in instance the same chain runs alike."""
    races = _RACES.replace("instance score : Score\n\n", "")
    package = _races_project(tmp_path, races=races)
    report = run_module(package / "examples.qvr", roots=(tmp_path,))
    assert not report.error, report.error
    assert all(result.status == "passed" for result in report.results)


_DRAWING = """instance random : Random

object Trial : FinSet 1

handler remember for Random : Real -> Real [coverage=partial, forwards=unknown, implementation=foreign]
    sample resumes aff

object Values : Real 1

export signature LawSig
    define law(rate : Real) : Sampleable[Real] !{}

export module Plate(Law : LawSig)
    program draw(rate : Real) : Trial -> Values
        let law <- Law.law(rate)
        let z <- sample law
        return z
    export draw
    export define run(rate : Real) : Real !{random} =
        handle random with remember in
            draw(rate)

export define one() : Real !{} =
    return 1.0
"""

_IMPORTER = 'import lexi.{module} as P\n\ntest "one" =\n    expect 1.0 == 1.0 exactly\n'


def test_a_functor_handling_the_declared_random_is_importable() -> None:
    """The functor's `handle random` and its program's draw name one instance."""
    loads(_IMPORTER.format(module="drawing"), modules={"lexi.drawing": _DRAWING})


def test_a_functor_handling_the_declared_random_checks_alone() -> None:
    loads(_DRAWING)


_RELATIONS = """import std.strings as S

instance random : Random

object Sigma : {a, b}

relation prior [algebra=markov, states=1]
    input Sigma
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0), weight=pa]
    arc 0 -> 0 [labels=(1), weight=pb]
    final 0 [weight=stop]

relation channel [algebra=markov, states=1]
    input Sigma
    output Sigma
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0, 0), weight=keep]
    arc 0 -> 0 [labels=(1, 1), weight=keep]
    arc 0 -> 0 [labels=(0, 1), weight=change]
    arc 0 -> 0 [labels=(1, 0), weight=change]
    final 0 [weight=one]
"""

_GRAPH = (
    _RELATIONS
    + """
string_graph recording
    variable message : Sigma
    variable first : Sigma
    factor prior(message)
    factor channel(message, first)

define weights() : recording.Weights !{} =
    return {one = 1.0, pa = 0.3, pb = 0.2, stop = 0.5, keep = 0.8, change = 0.1}

export define heard(t1 : String) : String !{random} =
    let w <- weights()
    let limits <- S.limits()
    let path <- recording.sample({first = recording.first.word(t1)}, w, limits)
    recording.message.text(path.words.message)
"""
)

_SPELLING = (
    _RELATIONS
    + """
export define spelled(t : String) : String !{random} =
    let w : channel.Weights = {one = 1.0, keep = 0.8, change = 0.1}
    let limits <- S.limits()
    let path <- channel.sample(channel.tape0(t), channel.any1, w, limits)
    channel.text1(path.tape1)
"""
)


def test_a_generated_sample_draws_on_the_declared_random_in_an_importer() -> None:
    """`recording.sample` draws its seed on the instance `heard`'s row names."""
    loads(_IMPORTER.format(module="graph"), modules={"lexi.graph": _GRAPH})


def test_a_relation_sample_draws_on_the_declared_random_in_an_importer() -> None:
    """`channel.sample` draws its seed on the instance `spelled`'s row names."""
    loads(_IMPORTER.format(module="spelling"), modules={"lexi.spelling": _SPELLING})


def test_a_generated_sample_draws_on_the_declared_random_alone(tmp_path: Path) -> None:
    package = _write(tmp_path, {"graph": _GRAPH})
    load(package / "graph.qvr", roots=(tmp_path,))


def test_a_generated_sample_without_a_declaration_is_importable() -> None:
    """Control: on the built-in instance the importer checks alike."""
    graph = _GRAPH.replace("instance random : Random\n\n", "")
    loads(_IMPORTER.format(module="graph"), modules={"lexi.graph": graph})
