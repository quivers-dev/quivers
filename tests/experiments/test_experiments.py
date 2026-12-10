"""Experiments are closed, hashable runs stored under their hashes.

Running an experiment twice reuses every stored record; changing any input
the run depends on changes the point's hash and runs it again, while
renaming, reordering, comments, and spelled-out defaults keep it. A sweep is
one record per point. Data whose content does not match its pin is refused,
and every refusal names its clause's line.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pytest

from quivers.dsl.parser import ParseError
from quivers.experiments import (
    ExperimentError,
    PointRun,
    plan_experiment,
    run_experiment,
)
from typing import cast

from quivers.experiments.plan import ExperimentPoint
from quivers.qiec.entries import invoke_entry
from quivers.qiec.serialization import JsonValue

from tests.experiments._support import (
    at,
    items,
    obj,
    DATA,
    pin_of,
    store_of,
    write_handlers,
    write_linked,
    write_program,
)


def _value(run: PointRun) -> JsonValue:
    return at(run.record, "outputs", "result", "value")


def test_point_run_keeps_mutable_json_data() -> None:
    point = ExperimentPoint(index=(), sweep=(), hash="point")
    entries: list[JsonValue] = [1]
    run = PointRun(point=point, key="key", hit=False, record={"entries": entries})
    original_hash = hash(run)

    assert run == run.with_(hit=False)
    assert run != run.with_(record={"entries": [1]})
    entries.append(2)
    recovered = pickle.loads(pickle.dumps(run))
    assert recovered.record == json.loads(json.dumps(run.record)) == {"entries": [1, 2]}
    assert hash(run) == original_hash


def test_running_twice_reuses_every_record(tmp_path: Path) -> None:
    module = write_program(tmp_path)
    plan = plan_experiment(module, "forward")
    store = store_of(tmp_path)
    first = run_experiment(plan, store=store)
    assert [run.hit for run in first] == [False, False, False]
    second = run_experiment(plan_experiment(module, "forward"), store=store)
    assert [run.hit for run in second] == [True, True, True]
    assert [run.record for run in second] == [run.record for run in first]


def test_experiment_serializes_records_inside_a_family(tmp_path: Path) -> None:
    source = tmp_path / "rows.qvr"
    source.write_text("""\
import std.data as D

record Row {trial : Int, measured : Bool}

export define rows() : D.List[Row] !{} =
    return D.Cons({trial = 8, measured = true}, D.Nil)

experiment projected
    program rows
    infer sample
    seed 1
""")
    (run,) = run_experiment(plan_experiment(source), store=store_of(tmp_path))
    assert at(run.record, "outputs", "result", "value", "fields", 0) == {
        "measured": True,
        "trial": 8,
    }


def test_a_sweep_is_one_record_per_point_each_with_its_own_hash(tmp_path: Path) -> None:
    module = write_program(tmp_path)
    plan = plan_experiment(module, "forward")
    store = store_of(tmp_path)
    runs = run_experiment(plan, store=store)
    assert [run.point.index for run in runs] == [(0,), (1,), (2,)]
    hashes = {run.point.hash for run in runs}
    assert len(hashes) == 3
    assert [at(run.record, "point", "values") for run in runs] == [
        {"scale": 0.5},
        {"scale": 1.0},
        {"scale": 2.0},
    ]
    assert [at(run.record, "hash") for run in runs] == [run.point.hash for run in runs]
    stored = store.entries("experiment")
    assert sorted(entry.key for entry in stored) == sorted(run.key for run in runs)
    assert len({json.dumps(_value(run)) for run in runs}) == 3


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))


def _change_data(root: Path, module: Path) -> None:
    (root / "y.json").write_text("[0.1, 0.2, 0.3, 0.9]\n")
    text = module.read_text()
    start = text.index("@blake3:")
    end = text.index("\n", start)
    module.write_text(text[:start] + pin_of(root / "y.json") + text[end:])


@pytest.mark.parametrize(
    ("experiment", "edit"),
    [
        (
            "forward",
            lambda root, module: _edit(
                module,
                "observe y : Obs <- Normal(loc=a, scale=0.5)",
                "observe y : Obs <- Normal(loc=a, scale=0.4)",
            ),
        ),
        ("forward", _change_data),
        ("tripled", lambda root, module: _edit(module, "fix n = 4", "fix n = 5")),
        (
            "forward",
            lambda root, module: _edit(
                module,
                "    infer sample\n    seed 3",
                "    infer sample(fuel = 100000)\n    seed 3",
            ),
        ),
        ("forward", lambda root, module: _edit(module, "seed 3", "seed 4")),
        ("tripled", lambda root, module: _edit(module, "return n * 3", "return n * 4")),
    ],
    ids=["program", "data", "fix", "infer", "seed", "computation"],
)
def test_changing_a_hashed_input_runs_again(
    tmp_path: Path, experiment: str, edit
) -> None:
    module = write_program(tmp_path)
    store = store_of(tmp_path)
    before = run_experiment(plan_experiment(module, experiment), store=store)
    edit(tmp_path, module)
    plan = plan_experiment(module, experiment)
    assert not {point.hash for point in plan.points} & {
        run.point.hash for run in before
    }
    after = run_experiment(plan, store=store)
    assert all(not run.hit for run in after)


def test_changing_one_sweep_point_runs_only_that_point(tmp_path: Path) -> None:
    module = write_program(tmp_path)
    store = store_of(tmp_path)
    run_experiment(plan_experiment(module, "forward"), store=store)
    _edit(module, "[0.5, 1.0, 2.0]", "[0.5, 1.0, 3.0]")
    after = run_experiment(plan_experiment(module, "forward"), store=store)
    assert [run.hit for run in after] == [True, True, False]


def test_a_link_clause_fills_the_hole_and_enters_the_hash(tmp_path: Path) -> None:
    module = write_linked(tmp_path, "link Worlds = worlds.boolean")
    store = store_of(tmp_path)
    boolean = run_experiment(plan_experiment(module), store=store)
    assert _value(boolean[0]) == 2.0
    module = write_linked(tmp_path, "link Worlds = worlds.graded")
    plan = plan_experiment(module)
    graded = run_experiment(plan, store=store)
    assert plan.points[0].hash != boolean[0].point.hash
    assert not graded[0].hit
    assert _value(graded[0]) == pytest.approx(0.6)


def test_an_unfilled_hole_is_refused_naming_the_link_to_write(tmp_path: Path) -> None:
    module = write_linked(tmp_path, "")
    with pytest.raises(ExperimentError) as caught:
        plan_experiment(module)
    assert caught.value.code == "experiment-link"
    assert "Worlds" in str(caught.value)
    assert caught.value.line == 3


def test_installed_handlers_run_as_a_handwritten_handle_does(tmp_path: Path) -> None:
    for n in (3, 4):
        module = write_handlers(tmp_path, n=n)
        plan = plan_experiment(module)
        (run,) = run_experiment(plan, store=store_of(tmp_path))
        handwritten = invoke_entry(plan.module, "handled", (n,))
        assert _value(run) == float(cast(float, handwritten.value))
    assert _value(run) == 1.0


def test_changing_an_installed_handler_runs_again(tmp_path: Path) -> None:
    store = store_of(tmp_path)
    module = write_handlers(tmp_path, n=3, handler="parity")
    (parity,) = run_experiment(plan_experiment(module), store=store)
    module = write_handlers(tmp_path, n=3, handler="always")
    plan = plan_experiment(module)
    (always,) = run_experiment(plan, store=store)
    assert plan.points[0].hash != parity.point.hash
    assert not always.hit
    assert (_value(parity), _value(always)) == (0.25, 1.0)


def test_hashes_ignore_names_order_comments_and_spelled_defaults(
    tmp_path: Path,
) -> None:
    module = write_program(tmp_path)
    base = plan_experiment(module, "forward")
    text = module.read_text()
    renamed = (
        text.replace("regression", "reg")
        .replace("experiment forward", "experiment ahead")
        .replace(
            "    infer sample\n    seed 3",
            "    seed 3\n    # a comment\n    infer sample",
        )
    )
    module.write_text(renamed)
    moved = plan_experiment(module, "ahead")
    assert moved.hash == base.hash
    assert [point.hash for point in moved.points] == [
        point.hash for point in base.points
    ]
    module.write_text(text)
    tripled = plan_experiment(module, "tripled")
    module.write_text(
        text.replace("fix n = 4\n    infer sample", "fix n = 4\n    infer exact")
    )
    assert plan_experiment(module, "tripled").hash != tripled.hash


def test_a_spelled_out_default_keeps_the_hash(tmp_path: Path) -> None:
    module = write_program(tmp_path)
    text = module.read_text()
    module.write_text(
        text.replace("infer sample\n    seed 1", "infer exact\n    seed 1")
    )
    implicit = plan_experiment(module, "tripled")
    assert [item.value for item in implicit.options] == ["null"]
    module.write_text(
        text.replace("infer sample\n    seed 1", "infer exact()\n    seed 1")
    )
    assert plan_experiment(module, "tripled").hash == implicit.hash


def test_a_data_file_whose_hash_does_not_match_is_refused(tmp_path: Path) -> None:
    module = write_program(tmp_path)
    store = store_of(tmp_path)
    run_experiment(plan_experiment(module, "forward"), store=store)
    (tmp_path / "y.json").write_text(DATA.replace("0.4", "0.5"))
    with pytest.raises(ExperimentError) as caught:
        run_experiment(plan_experiment(module, "forward"), store=store)
    error = caught.value
    assert error.code == "experiment-data-pin"
    assert (error.line, error.column) == (13, 4)
    assert "not the pinned" in error.message
    assert pin_of(tmp_path / "y.json") in error.message


def test_unpinned_data_has_the_same_hash_and_requires_a_pin_in_locked_mode(
    tmp_path: Path,
) -> None:
    module = write_program(tmp_path)
    pinned = plan_experiment(module, "forward")
    text = module.read_text()
    start = text.index(" @blake3:")
    module.write_text(text[:start] + text[text.index("\n", start) :])
    assert plan_experiment(module, "forward").hash == pinned.hash
    with pytest.raises(ExperimentError) as caught:
        plan_experiment(module, "forward", locked=True)
    assert caught.value.code == "experiment-data-pin"
    assert "qvr experiment lock" in caught.value.message


@pytest.mark.parametrize(
    ("old", "new", "code", "line"),
    [
        ("program triple", "program quadruple", "experiment-entry", 19),
        ("fix n = 4", "fix m = 4", "experiment-name", 20),
        ("    fix n = 4\n", "", "experiment-name", 18),
        (
            "infer sample\n    seed 1",
            "infer gibbs\n    seed 1",
            "experiment-method",
            21,
        ),
        (
            "infer sample\n    seed 1",
            "infer sample(steps = 3)\n    seed 1",
            "experiment-option",
            21,
        ),
        (
            "infer sample\n    seed 1",
            "infer sample(fuel = 0)\n    seed 1",
            "experiment-option",
            21,
        ),
        (
            "infer sample\n    seed 1",
            "infer sample(fuel = 1.5)\n    seed 1",
            "experiment-option",
            21,
        ),
        ("infer sample\n    seed 1", "infer nuts\n    seed 1", "experiment-method", 21),
    ],
    ids=[
        "unknown-entry",
        "unknown-name",
        "missing-parameter",
        "unknown-method",
        "unknown-option",
        "below-minimum",
        "wrong-type",
        "fit-of-computation",
    ],
)
def test_planning_refuses_with_the_clause_location(
    tmp_path: Path, old: str, new: str, code: str, line: int
) -> None:
    module = write_program(tmp_path)
    text = module.read_text()
    head, tail = text.split("experiment tripled", 1)
    module.write_text(head + "experiment tripled" + tail.replace(old, new, 1))
    with pytest.raises(ExperimentError) as caught:
        plan_experiment(module, "tripled")
    assert caught.value.code == code
    assert caught.value.line == line


def test_a_program_installs_no_handlers(tmp_path: Path) -> None:
    module = write_program(tmp_path)
    text = module.read_text()
    module.write_text(
        text.replace("    sweep scale", "    handle world with h\n    sweep scale")
    )
    with pytest.raises(ExperimentError) as caught:
        plan_experiment(module, "forward")
    assert caught.value.code == "experiment-handler"
    assert caught.value.line == 16


def test_typed_holes_are_refused_before_an_experiment_runs(tmp_path: Path) -> None:
    module = write_program(tmp_path)
    module.write_text(
        module.read_text().replace("return n * 3", "return n * (?k : Int)")
    )
    with pytest.raises(ExperimentError) as caught:
        plan_experiment(module, "tripled")
    assert caught.value.code == "qiec-hole"
    assert "an experiment run" in caught.value.message


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            "    program triple\n    program triple\n    infer sample\n    seed 1\n",
            "second program",
        ),
        ("    program triple\n    infer sample\n", "no seed clause"),
        ("    infer sample\n    seed 1\n", "no program clause"),
        (
            "    program triple\n    fix n = Green\n    infer sample\n    seed 1\n",
            "names no literal",
        ),
    ],
    ids=["duplicate", "no-seed", "no-program", "non-literal"],
)
def test_malformed_experiments_do_not_parse(
    tmp_path: Path, body: str, message: str
) -> None:
    module = tmp_path / "bad.qvr"
    module.write_text(
        "define triple(n : Int) : Int !{} =\n    return n * 3\n\nexperiment bad\n"
        + body
    )
    with pytest.raises(ParseError, match=message):
        plan_experiment(module)


def test_a_fit_is_stored_and_reused(tmp_path: Path) -> None:
    module = write_program(tmp_path)
    text = module.read_text()
    module.write_text(
        text
        + "\nexperiment posterior\n    program regression\n"
        + '    data y <- "y.json" '
        + pin_of(tmp_path / "y.json")
        + "\n"
        + "    fix scale = 1.0\n    infer nuts(warmup = 20, draws = 20, chains = 2)\n"
        + "    seed 5\n"
    )
    store = store_of(tmp_path)
    plan = plan_experiment(module, "posterior")
    assert plan.kind == "fit"
    (fit,) = run_experiment(plan, store=store)
    assert at(fit.record, "outputs", "kind") == "fit"
    draws = items(fit.record, "outputs", "draws", "a")
    assert (len(draws), len(items(draws, 0))) == (2, 20)
    assert set(obj(fit.record, "outputs", "summary", "a")) == {
        "mean",
        "sd",
        "r_hat",
        "ess_bulk",
        "ess_tail",
        "mcse_mean",
        "mcse_sd",
    }
    (again,) = run_experiment(plan_experiment(module, "posterior"), store=store)
    assert again.hit and again.record == fit.record


def test_an_imported_program_fits_with_its_data_names(tmp_path: Path) -> None:
    write_program(tmp_path)
    (tmp_path / "client.qvr").write_text(
        "import model\n\nexperiment remote\n    program model.regression\n"
        f'    data y <- "y.json" {pin_of(tmp_path / "y.json")}\n'
        "    fix scale = 1.0\n    infer svi(steps = 5, draws = 10)\n    seed 1\n"
    )
    plan = plan_experiment(tmp_path / "client.qvr")
    assert (plan.kind, plan.entry) == ("fit", "model:regression")
    assert plan.model is not None
    assert [item.path for item in plan.model.source.modules] == ["model"]
    (run,) = run_experiment(plan, store=store_of(tmp_path))
    assert at(run.record, "outputs", "kind") == "fit"
    module = tmp_path / "client.qvr"
    module.write_text(module.read_text().replace("fix scale", "fix spread"))
    with pytest.raises(ExperimentError) as caught:
        plan_experiment(module)
    assert caught.value.code == "experiment-name"


def test_an_imported_entry_runs_with_sample(tmp_path: Path) -> None:
    write_program(tmp_path)
    (tmp_path / "client.qvr").write_text(
        "import model\n\nexperiment remote\n    program model.triple\n"
        "    fix n = 7\n    infer sample\n    seed 1\n"
    )
    plan = plan_experiment(tmp_path / "client.qvr")
    assert plan.entry == "model:triple"
    (run,) = run_experiment(plan, store=store_of(tmp_path))
    assert _value(run) == 21


def test_the_exact_method_runs_in_rationals(tmp_path: Path) -> None:
    module = write_program(tmp_path)
    module.write_text(
        module.read_text().replace(
            "fix n = 4\n    infer sample", "fix n = 4\n    infer exact"
        )
    )
    (run,) = run_experiment(
        plan_experiment(module, "tripled"), store=store_of(tmp_path)
    )
    assert _value(run) == 12


def test_experiment_cli_reports_source_type_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from quivers.cli import main

    source = tmp_path / "invalid.qvr"
    source.write_text(
        """define bad() : Int !{} =
    return false

experiment bad_return
    program bad
    infer sample
    seed 1
"""
    )

    assert main(["experiment", "run", f"{source}:bad_return"]) == 1
    diagnostic = capsys.readouterr().err
    assert f"{source}:1:0: [qiec-kind]" in diagnostic
    assert "Bool" in diagnostic and "Int" in diagnostic
    assert "Traceback" not in diagnostic
