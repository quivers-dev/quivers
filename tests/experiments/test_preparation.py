"""Check experiment preparation, binding, and independent cache keys."""

from pathlib import Path

import pytest

from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import parse
from quivers.experiments import ExperimentError, plan_experiment, run_experiment

from tests.experiments._support import at, store_of


SOURCE = """define inputs(weight : Real, include_weight : Bool) : Real !{} =
    return select(include_weight, weight, 0.0)

export define estimate(predictor : Real) : Real !{} =
    return predictor + 1.0

experiment compare
    program estimate
    data raw <- "source.json"
    sweep include_weight in [true, false]
    let weight = raw * 2.0
    let predictor <- inputs(weight, include_weight)
    infer sample
    seed 1
"""


def _write(directory: Path, source: str = SOURCE) -> Path:
    (directory / "source.json").write_text("4.0\n")
    file = directory / "main.qvr"
    file.write_text(source)
    return file


def test_a_fixed_stage_is_shared_across_sweep_points_and_runs(tmp_path: Path) -> None:
    file = _write(tmp_path)
    store = store_of(tmp_path)
    original = plan_experiment(file)
    first, second = run_experiment(original, store=store)
    assert [
        at(run.record, "outputs", "result", "value") for run in (first, second)
    ] == [
        9.0,
        1.0,
    ]
    assert at(first.record, "log", 0).endswith(": computed")
    assert at(second.record, "log", 0).endswith(": reused")
    assert at(second.record, "log", 1).endswith(": computed")
    file.write_text(SOURCE.replace("seed 1", "seed 2"))
    changed = plan_experiment(file)
    assert changed.hash != original.hash
    runs = run_experiment(changed, store=store)
    assert all(
        not run.hit and at(run.record, "log", 0).endswith(": reused") for run in runs
    )


def test_a_changed_input_pin_and_preparation_change_the_run_identity(
    tmp_path: Path,
) -> None:
    file = _write(tmp_path)
    store = store_of(tmp_path)
    original = plan_experiment(file)
    run_experiment(original, store=store)
    (tmp_path / "source.json").write_text(" 4.0\n")
    changed = plan_experiment(file)
    assert changed.hash != original.hash
    run, _ = run_experiment(changed, store=store)
    assert at(run.record, "log", 0).endswith(": computed")
    file.write_text(SOURCE.replace("raw * 2.0", "raw * 3.0"))
    edited = plan_experiment(file)
    assert edited.hash != changed.hash
    run, _ = run_experiment(edited, store=store)
    assert at(run.record, "outputs", "result", "value") == 13.0


@pytest.mark.parametrize(
    ("source", "diagnostic"),
    [
        (
            SOURCE.replace(
                "estimate(predictor : Real)", "estimate(predictor : Bool)"
            ).replace("return predictor + 1.0", "return select(predictor, 1.0, 0.0)"),
            "predictor has type Real, expected Bool",
        ),
        (
            SOURCE.replace("inputs(weight, include_weight)", "inputs(weight, missing)"),
            "missing",
        ),
        (
            SOURCE.replace("inputs(weight, include_weight)", "inputs(weight)"),
            "declaration takes 2",
        ),
        (
            SOURCE.replace("let weight = raw * 2.0", "let raw = raw * 2.0"),
            "binding 'raw' is already defined",
        ),
        (
            SOURCE.replace(
                "let predictor <- inputs(weight, include_weight)",
                "let unused = weight\n    let predictor <- inputs(weight, include_weight)",
            ),
            "binding 'unused' is unused",
        ),
    ],
)
def test_preparation_binding_refusals(
    tmp_path: Path, source: str, diagnostic: str
) -> None:
    with pytest.raises(ExperimentError, match=diagnostic) as refusal:
        plan_experiment(_write(tmp_path, source))
    assert refusal.value.code == "experiment-binding"
    assert refusal.value.line > 0


def test_preparation_round_trips() -> None:
    parsed = parse(SOURCE)
    actual = parse(module_to_source(parsed)).experiments[0].bindings
    expected = parsed.experiments[0].bindings
    assert [(step.binder.name, step.rhs.kind) for step in actual] == [
        ("weight", "qiec_return_computation"),
        ("predictor", "qiec_call_computation"),
    ]
    assert len(actual) == len(expected)


def test_cached_stage_preserves_nominal_values_records_and_tensor_axes(
    tmp_path: Path,
) -> None:
    source = """index Item = First | Second

family Box : Type
    constructor Boxed : {label : String, amount : Real} -> Box

define package(raw : {label : String, amount : Real}) : {box : Box, weights : Real[Item]} !{} =
    return {box = Boxed(raw), weights = for _ : Item. raw.amount}

define measure(box : Box, weights : Real[Item], enabled : Bool) : {result : Real} !{} =
    case box
        Boxed(raw) =>
            return {result = select(enabled, raw.amount + weights[First], 0.0)}

export define estimate(result : Real) : Real !{} =
    return result

experiment compare
    program estimate
    data raw <- "source.json"
    sweep enabled in [true, false]
    let package_data <- package(raw)
    let measured <- measure(package_data.box, package_data.weights, enabled)
    let result = measured.result
    infer sample
    seed 1
"""
    file = _write(tmp_path, source)
    (tmp_path / "source.json").write_text('{"label": "a", "amount": 4.0}')
    plan = plan_experiment(file)
    first, second = run_experiment(plan, store=store_of(tmp_path))
    assert at(first.record, "outputs", "result", "value") == 8.0
    assert at(second.record, "outputs", "result", "value") == 0.0
    assert at(first.record, "inputs", "preparation", 0, "reused") is False
    assert at(second.record, "inputs", "preparation", 0, "reused") is True
    assert at(first.record, "inputs", "preparation", 0, "key") == at(
        second.record, "inputs", "preparation", 0, "key"
    )


def test_equal_size_named_axes_do_not_cross_preparation_stages(tmp_path: Path) -> None:
    source = """index First = A | B
index Second = A2 | B2

define stage(x : Real) : {items : Real[First]} !{} =
    return {items = for _ : First. x}

export define finish(items : Real[Second]) : Real !{} =
    return items[A2]

experiment compare
    program finish
    fix x = 1.0
    let bundle <- stage(x)
    let items = bundle.items
    infer sample
    seed 1
"""
    with pytest.raises(ExperimentError, match=r"items has type.*First.*Second"):
        plan_experiment(_write(tmp_path, source))


def test_prepared_observations_match_direct_observations_in_nuts(
    tmp_path: Path,
) -> None:
    file = _write(
        tmp_path,
        """object Obs : FinSet 3

define center(raw : Real[Fin 3]) : {y : Real[Fin 3]} !{} =
    return {y = for i : Fin 3. raw[i] - 1.0}

object Values : Real 1

export program regression : Obs -> Values
    let a <- sample Normal(loc=0.0, scale=1.0)
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return a

experiment prepared
    program regression
    data raw <- "source.json"
    let centered <- center(raw)
    let y = centered.y
    infer nuts(warmup = 20, draws = 20, chains = 2)
    seed 5

experiment direct
    program regression
    fix y = [1.0, 2.0, 3.0]
    infer nuts(warmup = 20, draws = 20, chains = 2)
    seed 5
""",
    )
    (tmp_path / "source.json").write_text("[2.0, 3.0, 4.0]")
    (prepared,) = run_experiment(
        plan_experiment(file, "prepared"), store=store_of(tmp_path / "prepared")
    )
    (direct,) = run_experiment(
        plan_experiment(file, "direct"), store=store_of(tmp_path / "direct")
    )
    assert at(prepared.record, "outputs", "draws") == at(
        direct.record, "outputs", "draws"
    )


def test_preparation_resolves_an_imported_computation(tmp_path: Path) -> None:
    (tmp_path / "derive.qvr").write_text(
        """export define scale(raw : Real) : {x : Real} !{} =
    return {x = raw * 2.0}
"""
    )
    file = _write(
        tmp_path,
        """import derive as D

export define estimate(x : Real) : Real !{} =
    return x

experiment compare
    program estimate
    data raw <- "source.json"
    let scaled <- D.scale(raw)
    let x = scaled.x
    infer sample
    seed 1
""",
    )
    (run,) = run_experiment(plan_experiment(file), store=store_of(tmp_path))
    assert at(run.record, "outputs", "result", "value") == 8.0


def test_preparation_refuses_an_unhandled_effect(tmp_path: Path) -> None:
    file = _write(
        tmp_path,
        """effect Reader
    value : Real

instance source : Reader

define load_value() : {x : Real} !{source} =
    let x <- perform source.value()
    return {x = x}

export define estimate(x : Real) : Real !{} =
    return x

experiment trial
    program estimate
    let loaded <- load_value()
    let x = loaded.x
    infer sample
    seed 1
""",
    )
    with pytest.raises(ExperimentError, match="closed empty effect row"):
        plan_experiment(file)


def test_malformed_data_is_reported_at_its_binding(tmp_path: Path) -> None:
    file = _write(tmp_path)
    (tmp_path / "source.json").write_text("null")
    with pytest.raises(ExperimentError, match="cannot bind 'raw'.*null") as rejected:
        run_experiment(plan_experiment(file), store=store_of(tmp_path))
    assert rejected.value.code == "experiment-data-read"
    assert rejected.value.line == 9


def test_cli_runs_and_rechecks_a_locked_preparation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from quivers.cli import main

    file = _write(tmp_path)
    target = f"{file}:compare"
    (tmp_path / ".qvr").mkdir()
    assert main(["experiment", "lock", target]) == 0
    capsys.readouterr()
    command = ["experiment", "run", target, "--locked", "--json"]
    assert main(command) == 0
    records = json.loads(capsys.readouterr().out)["points"]
    assert [row["record"]["outputs"]["result"]["value"] for row in records] == [
        9.0,
        1.0,
    ]
    assert records[1]["record"]["inputs"]["preparation"][0]["reused"]
    assert main(command) == 0
    assert all(row["stored"] for row in json.loads(capsys.readouterr().out)["points"])
    (tmp_path / "source.json").write_text("6.0")
    assert main(command) == 1
    assert "error[experiment-data-pin]" in capsys.readouterr().err


def test_pure_lambda_binding_keeps_captures_when_reused(tmp_path: Path) -> None:
    source = """export define answer(result : Real) : Real !{} =
    return result

experiment compare
    program answer
    fix offset = 3.0
    sweep x in [1.0, 2.0]
    let adjust = value -> value + offset
    let result <- adjust(x)
    infer sample
    seed 0
"""
    file = _write(tmp_path, source)
    first, second = run_experiment(plan_experiment(file), store=store_of(tmp_path))
    assert at(first.record, "outputs", "result", "value") == 4.0
    assert at(second.record, "outputs", "result", "value") == 5.0
    assert at(second.record, "inputs", "preparation", 0, "reused") is True


def test_locked_let_hash_does_not_need_data_bytes(tmp_path: Path) -> None:
    from quivers.experiments.plan import lock_experiment

    file = _write(tmp_path)
    lock_experiment(file, "compare")
    (tmp_path / "source.json").unlink()
    plan = plan_experiment(file, locked=True)
    assert len(plan.points) == 2
    assert [stage.arguments for stage in plan.preparation] == [
        ("raw",),
        ("include_weight", "weight"),
    ]


def test_closed_stage_refuses_a_handler_without_declared_semantics(
    tmp_path: Path,
) -> None:
    file = _write(
        tmp_path,
        """effect Source
    read : Int

instance source : Source

handler from_host for Source : Int -> Int [coverage=total, forwards=none, implementation=foreign]
    read resumes 1

define read_data() : Int !{} =
    handle source with from_host in
        perform source.read()

export define model(x : Int) : Int !{} =
    return x

experiment trial
    program model
    let x <- read_data()
    infer sample
    seed 1
""",
    )
    with pytest.raises(
        ExperimentError, match="declared handler semantics for from_host"
    ):
        plan_experiment(file)


def test_experiment_runs_and_reuses_checked_chart_goals(tmp_path: Path) -> None:
    file = _write(
        tmp_path,
        """import std.semiring

object Token : FinSet 2

deduction G[Weight = std.semiring.Boolean] : Token -> Token [start=accepted]
    atoms span, fact, accepted, S, First
    rule check : span(I,J,S), fact(I,J,X) |- accepted(I,J,X)
    lexicon
        "word" : S = First

define query(words : String[Fin 1]) : G.WeightedItems !{} =
    let facts = G.weighted_cons(G.fact(0, 1, G.First), true, G.weighted_nil)
    G.goals(words, facts)

define accepted(goals : G.WeightedItems) : Bool !{} =
    case goals
        G.weighted_nil =>
            return false
        G.weighted_cons(_, weight, _) =>
            return weight

export define model(x : Bool) : Bool !{} =
    return x

experiment trial
    program model
    fix words = ["word"]
    sweep gate in [true, false]
    let goals <- query(words)
    let positive <- accepted(goals)
    let x = positive && gate
    infer sample
    seed 1
""",
    )
    first, second = run_experiment(plan_experiment(file), store=store_of(tmp_path))
    assert at(first.record, "outputs", "result", "value") is True
    assert at(second.record, "outputs", "result", "value") is False
    assert at(second.record, "inputs", "preparation", 0, "reused") is True
