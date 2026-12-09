"""Structured JSON data in experiment data clauses and in fits.

A data clause binds a JSON file to a parameter of any checked type: a
tensor of records whose fields hold strings, options (``null`` for the
empty case), and lists of records of varying length; a tensor of options.
A ragged collection is a list of records or a tensor of options. Each fit
method (``svi``, ``nuts``, ``pathfinder``) reads the data at the program's
checked types, and so does a run of a computation; a datum that does not
read is refused at its clause, naming the path into it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from quivers.cli import main

MODULE = """family Seq[A : Type] : Type
    constructor Stop : Seq[A]
    constructor Push : A * Seq[A] -> Seq[A]

family Maybe[A : Type] : Type
    constructor Nothing : Maybe[A]
    constructor Just : A -> Maybe[A]

record Ref {who : String, text : String}
record Recording {hyp : String, refs : Seq[Ref], value : Maybe[Real]}

object Row : FinSet _
object Out : Real 1

define heard(refs : Seq[Ref]) : Real !{} =
    case refs
        Stop =>
            return 0.0
        Push(head, rest) =>
            let n <- heard(rest)
            return n + 1.0

define reading(r : Recording) : Real !{} =
    let n <- heard(r.refs)
    case r.value
        Nothing =>
            return n
        Just(v) =>
            return n + v

define offset(o : Maybe[Real]) : Real !{} =
    case o
        Nothing =>
            return 0.0
        Just(v) =>
            return v

export program fit(recordings : Recording[Fin Row], shifts : (Maybe[Real])[Fin Row], y : Real[Fin Row]) : Row -> Out
    let mu <- sample Normal(loc=0.0, scale=1.0)
    let xs <- traverse(recordings, r -> reading(r))
    let ds <- traverse(shifts, o -> offset(o))
    let loc = mu * xs + ds
    observe y : Row <- Normal(loc=loc, scale=0.5)
    return mu

export define total_refs(recordings : Recording[Fin 3]) : Real !{} =
    let xs <- traverse(recordings, r -> reading(r))
    return xs[0] + xs[1] + xs[2]

experiment by_svi
    program fit
    data recordings <- "recordings.json"
    data shifts <- "shifts.json"
    data y <- "y.json"
    infer svi(steps = 30)
    seed 1

experiment by_nuts
    program fit
    data recordings <- "recordings.json"
    data shifts <- "shifts.json"
    data y <- "y.json"
    infer nuts(warmup = 20, draws = 20, chains = 1)
    seed 1

experiment by_pathfinder
    program fit
    data recordings <- "recordings.json"
    data shifts <- "shifts.json"
    data y <- "y.json"
    infer pathfinder(paths = 2, draws = 50)
    seed 1

experiment summed
    program total_refs
    data recordings <- "recordings.json"
    infer sample
    seed 1
"""

RECORDINGS = [
    {
        "hyp": "ab",
        "refs": [{"who": "t1", "text": "ab"}, {"who": "t2", "text": "b"}],
        "value": 0.5,
    },
    {"hyp": "b", "refs": [], "value": None},
    {"hyp": "ba", "refs": [{"who": "t2", "text": "ba"}], "value": 1.0},
]
SHIFTS = [0.25, None, -0.25]
Y = [5.25, 0.1, 3.75]


def _project(tmp_path: Path, recordings: object = RECORDINGS) -> Path:
    (tmp_path / ".qvr").mkdir(exist_ok=True)
    (tmp_path / "recordings.json").write_text(json.dumps(recordings))
    (tmp_path / "shifts.json").write_text(json.dumps(SHIFTS))
    (tmp_path / "y.json").write_text(json.dumps(Y))
    module = tmp_path / "model.qvr"
    module.write_text(MODULE, encoding="utf-8")
    return module


def _mean(output: str) -> float:
    found = re.search(r"mu: mean (-?[0-9.]+)", output)
    assert found is not None, output
    return float(found.group(1))


@pytest.mark.parametrize("experiment", ["by_svi", "by_nuts", "by_pathfinder"])
def test_each_fit_reads_structured_and_ragged_data(tmp_path, capsys, experiment):
    module = _project(tmp_path)
    assert main(["experiment", "run", f"{module}:{experiment}"]) == 0
    mean = _mean(capsys.readouterr().out)
    # readings are 2.5, 0, 2 and offsets 0.25, 0, -0.25, so y says mu near 2
    if experiment != "by_svi":
        assert 1.5 < mean < 2.5


def test_a_computation_experiment_reads_records_lists_and_options(tmp_path, capsys):
    module = _project(tmp_path)
    assert main(["experiment", "run", f"{module}:summed", "--json"]) == 0
    record = json.loads(capsys.readouterr().out)["points"][0]["record"]
    assert record["outputs"]["result"]["value"] == pytest.approx(4.5)


def test_a_datum_that_does_not_read_is_refused_at_its_clause(tmp_path, capsys):
    broken = [dict(RECORDINGS[0]), RECORDINGS[1], RECORDINGS[2]]
    broken[0]["refs"] = [{"who": "t1"}]
    module = _project(tmp_path, broken)
    assert main(["experiment", "run", f"{module}:by_svi"]) != 0
    error = capsys.readouterr().err
    assert "cannot bind 'recordings' from 'recordings.json'" in error
    assert "$recordings[0].refs[0]" in error
    assert "missing text" in error
