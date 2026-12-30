"""A data clause reads another experiment's result.

``data x <- experiment NAME`` binds the value of a run, read back at its
checked type, and ``[select=...]`` binds a projection of a fit: the
posterior mean of a site (``mean(SITE)``) or of every site (``mean``), or
``K`` draws evenly spaced over the chains (``draws(K, SITE)``,
``draws(K)``). The upstream point's hash enters the reading point's hash,
the upstream runs when its record is absent and is reused when stored, and
a swept upstream is read point by point under the same sweep. Unknown
experiments, cycles, a projection of a run, a fit without one, an unknown
site, a mismatched sweep, a value of the wrong type, and more draws than
the fit kept are refused at the clause. A run's PROV account names the
upstream result it read.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quivers.cli import main
from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import ParseError, parse
from quivers.experiments import (
    ExperimentError,
    lock_experiment,
    plan_experiment,
    prov_document,
    run_experiment,
)
from quivers.literate import check_document, weave_document
from quivers.qiec.serialization import JsonValue

from tests.experiments._support import at, obj, pin_of, store_of
from tests.experiments.test_provenance import _validator

MODULE = """family Seq[A : Type] : Type
    constructor Stop : Seq[A]
    constructor Push : A, Seq[A] -> Seq[A]

family Maybe[A : Type] : Type
    constructor Nothing : Maybe[A]
    constructor Just : A -> Maybe[A]

record Ref {who : String, weight : Maybe[Real]}

object Obs : FinSet 4

export define make(k : Int) : Seq[Ref] !{} =
    let w = k * 1.0
    return Push({who = "a", weight = Just(w)}, Push({who = "b", weight = Nothing}, Stop))

define weigh(refs : Seq[Ref]) : Real !{} =
    case refs
        Stop =>
            return 0.0
        Push(head, rest) =>
            let n <- weigh(rest)
            case head.weight
                Nothing =>
                    return n + 1.0
                Just(v) =>
                    return n + v

export define summed(refs : Seq[Ref]) : Real !{} =
    let n <- weigh(refs)
    return n

export define scaled(refs : Seq[Ref], k : Int) : Real !{} =
    let n <- weigh(refs)
    return n * k

export program regression(scale : Real) : Obs -> Real 1
    let a <- sample Normal(loc=0.0, scale=scale)
    let b <- sample Normal(loc=0.0, scale=1.0)
    let mu = a + b
    observe y : Obs <- Normal(loc=mu, scale=0.5)
    return a

export program refs_fit(refs : Seq[Ref], y : Real[Fin Obs]) : Obs -> Real 1
    let mu <- sample Normal(loc=0.0, scale=1.0)
    let w <- weigh(refs)
    let loc = mu + w
    observe y : Obs <- Normal(loc=loc, scale=0.5)
    return mu

export define shifted(a : Real) : Real !{} =
    return a + 1.0

export define spread(a : Real[Fin 5]) : Real !{} =
    return a[0] + a[4]

export define both(m : {a : Real, b : Real}) : Real !{} =
    return m.a + m.b

export define first_draws(d : {a : Real[Fin 3], b : Real[Fin 3]}) : Real !{} =
    return d.a[0] + d.b[2]

experiment made
    program make
    sweep k in [2, 3]
    infer sample
    seed 1

experiment weighed
    program summed
    data refs <- experiment made
    sweep k in [2, 3]
    infer sample
    seed 1

experiment weighed_scaled
    program scaled
    data refs <- experiment made
    sweep k in [2, 3]
    infer sample
    seed 1

experiment refit_made
    program refs_fit
    data refs <- experiment made
    data y <- "y.json" {pin}
    sweep k in [2, 3]
    infer svi(steps = 20, draws = 20)
    seed 5

experiment refit_file
    program refs_fit
    data refs <- "refs.json"
    data y <- "y.json" {pin}
    infer svi(steps = 20, draws = 20)
    seed 5

experiment fitted
    program regression
    data y <- "y.json" {pin}
    fix scale = 1.0
    infer svi(steps = 20)
    seed 3

experiment from_mean
    program shifted
    data a <- experiment fitted [select=mean(a)]
    infer sample
    seed 1

experiment from_draws
    program spread
    data a <- experiment fitted [select=draws(5, a)]
    infer sample
    seed 1

experiment from_means
    program both
    data m <- experiment fitted [select=mean]
    infer sample
    seed 1

experiment from_all_draws
    program first_draws
    data d <- experiment fitted [select=draws(3)]
    infer sample
    seed 1
"""


def _write(root: Path, text: str = MODULE) -> Path:
    (root / ".qvr").mkdir(parents=True, exist_ok=True)
    (root / "y.json").write_text("[0.1, 0.2, 0.3, 0.4]\n")
    path = root / "chain.qvr"
    path.write_text(text.replace("{pin}", pin_of(root / "y.json")))
    return path


ROWS = """object Obs : FinSet 1
object Row : FinSet _

export define levels(k : Int) : Real[Fin 3] !{} =
    let v = k * 1.0
    return [v, v + 1.0, v + 2.0]

export program by_row(ys : Real[Fin Row]) : Row -> Real 1
    let mu <- sample Normal(loc=0.0, scale=10.0)
    observe ys : Row <- Normal(loc=mu, scale=0.5)
    return mu

experiment leveled
    program levels
    fix k = 2
    infer sample
    seed 1

experiment fit_rows
    program by_row
    data ys <- experiment leveled
    infer svi(steps = 20, draws = 20)
    seed 5

experiment fit_rows_file
    program by_row
    data ys <- "levels.json"
    infer svi(steps = 20, draws = 20)
    seed 5
"""


def _value(record: JsonValue) -> float:
    return float(at(record, "outputs", "result", "value"))  # type: ignore[arg-type]


def _flat(value: JsonValue) -> list[JsonValue]:
    assert isinstance(value, list)
    return [draw for chain in value for draw in chain]  # type: ignore[union-attr]


def test_a_run_value_is_read_back_at_its_type_point_by_point(tmp_path: Path) -> None:
    path = _write(tmp_path)
    store = store_of(tmp_path)
    runs = run_experiment(plan_experiment(path, "weighed"), store=store)
    # make(k) holds weights k and none, which weigh() reads as k + 1
    assert [_value(run.record) for run in runs] == [3.0, 4.0]
    made = run_experiment(plan_experiment(path, "made"), store=store)
    assert [run.hit for run in made] == [True, True]
    for run, upstream in zip(runs, made, strict=True):
        assert at(run.record, "inputs", "upstream") == [
            {
                "name": "refs",
                "module": "chain",
                "experiment": "made",
                "select": None,
                "hash": upstream.point.hash,
                "record": upstream.key,
            }
        ]
        # the sweep that indexes the upstream is recorded with the point
        assert at(run.record, "inputs", "values") == {
            "k": json.loads(run.point.sweep[0].value)
        }
    again = run_experiment(plan_experiment(path, "weighed"), store=store)
    assert [run.hit for run in again] == [True, True]


def test_a_fit_reads_a_run_s_returned_records_as_its_data(tmp_path: Path) -> None:
    path = _write(tmp_path)
    # the value make(2) returns, written as a data file reads
    (tmp_path / "refs.json").write_text(
        json.dumps([{"who": "a", "weight": 2.0}, {"who": "b", "weight": None}])
    )
    store = store_of(tmp_path)
    runs = run_experiment(plan_experiment(path, "refit_made"), store=store)
    made = run_experiment(plan_experiment(path, "made"), store=store)
    assert [at(run.record, "inputs", "upstream", 0, "hash") for run in runs] == [
        upstream.point.hash for upstream in made
    ]
    (from_file,) = run_experiment(plan_experiment(path, "refit_file"), store=store)
    # the same seed and the same records give the same posterior
    assert at(runs[0].record, "outputs", "summary") == at(
        from_file.record, "outputs", "summary"
    )
    assert at(runs[1].record, "outputs", "summary") != at(
        from_file.record, "outputs", "summary"
    )


def test_an_open_extent_is_read_off_the_run_s_value(tmp_path: Path) -> None:
    path = _write(tmp_path, ROWS)
    (tmp_path / "levels.json").write_text(json.dumps([2.0, 3.0, 4.0]))
    store = store_of(tmp_path)
    # Real[Fin 3] fills Real[Fin Row], with Row read off the value as a
    # data file's extent is
    (run,) = run_experiment(plan_experiment(path, "fit_rows"), store=store)
    (from_file,) = run_experiment(plan_experiment(path, "fit_rows_file"), store=store)
    assert at(run.record, "outputs", "summary") == at(
        from_file.record, "outputs", "summary"
    )


def test_a_sweep_the_entry_takes_is_given_to_it_and_indexes_the_upstream(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path)
    runs = run_experiment(
        plan_experiment(path, "weighed_scaled"), store=store_of(tmp_path)
    )
    assert [_value(run.record) for run in runs] == [6.0, 12.0]


def test_a_fit_is_read_through_its_projection(tmp_path: Path) -> None:
    path = _write(tmp_path)
    store = store_of(tmp_path)
    (mean_run,) = run_experiment(plan_experiment(path, "from_mean"), store=store)
    (fit,) = run_experiment(plan_experiment(path, "fitted"), store=store)
    assert fit.hit
    summary = at(fit.record, "outputs", "summary")
    mean_a = float(at(summary, "a", "mean"))  # type: ignore[arg-type]
    mean_b = float(at(summary, "b", "mean"))  # type: ignore[arg-type]
    assert _value(mean_run.record) == pytest.approx(mean_a + 1.0, abs=1e-12)

    flat_a = _flat(at(fit.record, "outputs", "draws", "a"))
    flat_b = _flat(at(fit.record, "outputs", "draws", "b"))
    count = len(flat_a)
    # draws(5) takes positions floor(i * N / 5), chains first
    (draws_run,) = run_experiment(plan_experiment(path, "from_draws"), store=store)
    expected = float(flat_a[0]) + float(flat_a[(4 * count) // 5])  # type: ignore[arg-type]
    assert _value(draws_run.record) == pytest.approx(expected, abs=1e-12)

    (means_run,) = run_experiment(plan_experiment(path, "from_means"), store=store)
    assert _value(means_run.record) == pytest.approx(mean_a + mean_b, abs=1e-12)

    (all_run,) = run_experiment(plan_experiment(path, "from_all_draws"), store=store)
    expected = float(flat_a[0]) + float(flat_b[(2 * count) // 3])  # type: ignore[arg-type]
    assert _value(all_run.record) == pytest.approx(expected, abs=1e-12)
    assert at(all_run.record, "inputs", "upstream", 0, "select") == "draws(3)"


def test_the_upstream_hash_enters_the_reading_hash(tmp_path: Path) -> None:
    path = _write(tmp_path)
    before = plan_experiment(path, "from_mean")
    unrelated = plan_experiment(path, "made")
    path.write_text(
        path.read_text().replace(
            "infer svi(steps = 20)\n    seed 3", "infer svi(steps = 20)\n    seed 4"
        )
    )
    after = plan_experiment(path, "from_mean")
    assert after.points[0].hash != before.points[0].hash
    assert after.hash != before.hash
    assert plan_experiment(path, "made").hash == unrelated.hash


def test_running_the_reader_runs_an_absent_upstream_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path)
    fitted = plan_experiment(path, "fitted").points[0].hash
    assert main(["experiment", "run", f"{path}:from_mean"]) == 0
    out = capsys.readouterr().out
    assert f"    reads fitted point {fitted}: computed\n" in out
    assert main(["experiment", "run", f"{path}:fitted"]) == 0
    assert f"point {fitted}: stored\n" in capsys.readouterr().out
    assert main(["experiment", "run", f"{path}:from_draws", "--json"]) == 0
    (point,) = json.loads(capsys.readouterr().out)["points"]
    assert point["upstream"] == [
        {"experiment": "fitted", "hash": fitted, "stored": True}
    ]
    assert main(["experiment", "run", f"{path}:from_mean"]) == 0
    out = capsys.readouterr().out
    assert ": stored\n" in out
    assert "reads fitted" not in out


def _refusal(tmp_path: Path, text: str, name: str) -> ExperimentError:
    path = _write(tmp_path, text)
    with pytest.raises(ExperimentError) as error:
        run_experiment(plan_experiment(path, name), store=store_of(tmp_path))
    return error.value


@pytest.mark.parametrize(
    ("old", "new", "name", "message"),
    [
        (
            "data a <- experiment fitted [select=mean(a)]",
            "data a <- experiment fit [select=mean(a)]",
            "from_mean",
            "the module declares no experiment of that name; it declares fitted,",
        ),
        (
            "data a <- experiment fitted [select=mean(a)]",
            "data a <- experiment fitted",
            "from_mean",
            "fitted is a fit, whose result is a posterior; choose what to read",
        ),
        (
            "data refs <- experiment made\n    sweep k in [2, 3]\n    infer sample\n"
            "    seed 1\n\nexperiment weighed_scaled",
            "data refs <- experiment made [select=mean]\n    sweep k in [2, 3]\n"
            "    infer sample\n    seed 1\n\nexperiment weighed_scaled",
            "weighed",
            "made is a run, whose value is read as it is; select projects a fit",
        ),
        (
            "data a <- experiment fitted [select=mean(a)]",
            "data a <- experiment fitted [select=mean(c)]",
            "from_mean",
            "regression has no site or report c; it has a, b",
        ),
        (
            "data refs <- experiment made\n    sweep k in [2, 3]\n    infer sample\n"
            "    seed 1\n\nexperiment weighed_scaled",
            "data refs <- experiment made\n    sweep k in [2, 4]\n    infer sample\n"
            "    seed 1\n\nexperiment weighed_scaled",
            "weighed",
            "made sweeps k in [2, 3], so weighed reads it point by point only with "
            "the same sweep k in [2, 3]",
        ),
        (
            "data a <- experiment fitted [select=mean(a)]",
            "data a <- experiment made",
            "from_mean",
            "made sweeps k in [2, 3], so from_mean reads it",
        ),
        (
            "data a <- experiment fitted [select=draws(5, a)]",
            "data a <- experiment from_mean",
            "from_draws",
            "data a <- experiment from_mean binds Real, but the entry expects "
            "Real[Fin 5]",
        ),
        (
            "data a <- experiment fitted [select=draws(5, a)]",
            "data a <- experiment fitted [select=draws(100000, a)]",
            "from_draws",
            "select asks for 100000 draws of a, but the fit kept",
        ),
    ],
    ids=[
        "unknown",
        "fit-without-projection",
        "run-with-projection",
        "unknown-site",
        "sweep-values",
        "sweep-missing",
        "type",
        "too-many-draws",
    ],
)
def test_an_upstream_clause_that_does_not_read_is_refused_at_the_clause(
    tmp_path: Path, old: str, new: str, name: str, message: str
) -> None:
    assert old in MODULE
    error = _refusal(tmp_path, MODULE.replace(old, new, 1), name)
    assert error.code == "experiment-upstream"
    assert message in error.message
    line = (
        MODULE.replace(old, new, 1).splitlines().index("    " + new.splitlines()[0]) + 1
    )
    assert (error.line, error.column) == (line, 4)


def test_experiments_that_read_one_another_are_refused(tmp_path: Path) -> None:
    text = (
        MODULE
        + """
experiment loop_a
    program shifted
    data a <- experiment loop_b
    infer sample
    seed 1

experiment loop_b
    program shifted
    data a <- experiment loop_a
    infer sample
    seed 1
"""
    )
    error = _refusal(tmp_path, text, "loop_a")
    assert error.code == "experiment-upstream"
    assert "the experiments read one another (loop_a -> loop_b -> loop_a)" in (
        error.message
    )


def test_an_experiment_that_reads_itself_is_refused(tmp_path: Path) -> None:
    text = (
        MODULE
        + """
experiment selfish
    program shifted
    data a <- experiment selfish
    infer sample
    seed 1
"""
    )
    error = _refusal(tmp_path, text, "selfish")
    assert "(selfish -> selfish)" in error.message


SELECTING = """export define f(x : Real) : Real !{} =
    return x

experiment b
    program f
    data x <- experiment a SELECT
    infer sample
    seed 2
"""


@pytest.mark.parametrize(
    "select",
    [
        "",
        "[select=mean]",
        "[select=mean(b)]",
        "[select=draws(10)]",
        "[select=draws(10, rate)]",
    ],
)
def test_an_upstream_clause_prints_back_as_written(select: str) -> None:
    source = SELECTING.replace("SELECT", select).replace(" \n", "\n")
    module = parse(source)
    ((_, upstream),) = module.experiments[0].upstream_data()
    assert upstream.experiment == "a"
    assert upstream.select == (select[8:-1] if select else None)
    assert module_to_source(module).endswith(
        source.split("export define f(x : Real) : Real !{} =\n    return x\n\n")[1]
    )
    assert module_to_source(parse(module_to_source(module))) == module_to_source(module)


INTERLEAVED = """export define g(x : Real, y : Real, z : Real) : Real !{} =
    return x + y + z

experiment c
    program g
    data y <- dependency "recordings"
    data x <- experiment a [select=mean]
    data z <- "z.json"
    infer sample
    seed 2
"""


def test_data_clauses_of_every_source_keep_their_order() -> None:
    """File, dependency, and experiment clauses print back in source order.

    The three sources are alternatives of one clause, so an experiment
    reading all three keeps their authored interleaving.
    """
    module = parse(INTERLEAVED)
    (experiment,) = module.experiments
    assert [item.name for item in experiment.data] == ["y", "x", "z"]
    assert [item.name for item in experiment.content_data()] == ["y", "z"]
    assert [
        (clause.name, source.experiment, source.select)
        for clause, source in experiment.upstream_data()
    ] == [("x", "a", "mean")]
    assert module_to_source(module).endswith(
        INTERLEAVED.split("return x + y + z\n\n")[1]
    )
    assert module_to_source(parse(module_to_source(module))) == module_to_source(module)


@pytest.mark.parametrize(
    ("select", "message"),
    [
        ("[select=draws(0)]", "select is 'draws(0)'; a projection of a fit is written"),
        ("[select=sd]", "select is 'sd'"),
        ("[select=draws(2, a, b)]", "select is 'draws(2, a, b)'"),
        ("[pick=mean]", "an upstream data clause takes the option select, not 'pick'"),
        ("[select=mean, select=mean]", "select is given twice"),
    ],
)
def test_an_upstream_clause_with_another_option_is_refused(
    select: str, message: str
) -> None:
    with pytest.raises(ParseError) as error:
        parse(SELECTING.replace("SELECT", select))
    assert message in str(error.value)
    assert "line 6" in str(error.value)


DOCUMENT = """# Chained

```qvr
export define triple(n : Int) : Int !{} =
    return n * 3

export define double(n : Int) : Int !{} =
    return n * 2

experiment tripled
    program triple
    fix n = 4
    infer sample
    seed 1

experiment doubled
    program double
    data n <- experiment tripled
    infer sample
    seed 1
```

```{experiment} doubled
```
"""


def test_a_document_weaves_an_experiment_that_reads_another(tmp_path: Path) -> None:
    (tmp_path / ".qvr").mkdir()
    path = tmp_path / "chained.qvr.md"
    path.write_text(DOCUMENT)
    result = weave_document(path, store=store_of(tmp_path))
    assert result.computed == 2
    assert "value = 24\n" in result.text
    path.write_text(result.text)
    assert check_document(path) == ()
    path.write_text(result.text.replace("fix n = 4", "fix n = 5"))
    (problem,) = check_document(path)
    assert problem.code == "woven-stale"


def test_the_prov_account_names_the_upstream_result_read(tmp_path: Path) -> None:
    path = _write(tmp_path)
    store = store_of(tmp_path)
    (run,) = run_experiment(plan_experiment(path, "from_draws"), store=store)
    (fit,) = run_experiment(plan_experiment(path, "fitted"), store=store)
    document = prov_document(run.record)
    _validator().validate(document)
    key = f"run:{run.point.hash}"
    bundle = obj(document, "bundle", key)
    assert obj(bundle, "entity", f"{key}.upstream0") == {
        "prov:type": {"$": "qvr:UpstreamResult", "type": "prov:QUALIFIED_NAME"},
        "prov:label": "a",
        "qvr:experiment": "fitted",
        "qvr:module": "chain",
        "qvr:pointHash": fit.point.hash,
        "qvr:recordKey": fit.key,
        "qvr:select": "draws(5, a)",
    }
    derived = obj(bundle, "wasDerivedFrom")
    assert at(derived, "_:upstream0_from_result", "prov:usedEntity") == (
        f"run:{fit.point.hash}.result"
    )
    assert at(derived, "_:result_from_upstream0", "prov:usedEntity") == (
        f"{key}.upstream0"
    )


def test_an_upstream_data_file_is_checked_against_its_pin_on_every_run(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path)
    store = store_of(tmp_path)
    run_experiment(plan_experiment(path, "from_mean"), store=store)
    plan = plan_experiment(path, "from_mean")
    (tmp_path / "y.json").write_text("[0.1, 0.2, 0.3, 0.9]\n")
    with pytest.raises(ExperimentError) as error:
        run_experiment(plan, store=store)
    assert error.value.code == "experiment-data-pin"
    # the clause of the upstream fit from_mean reads, not of from_mean itself
    lines = MODULE.splitlines()
    line = (
        lines.index('    data y <- "y.json" {pin}', lines.index("experiment fitted"))
        + 1
    )
    assert error.value.line == line


def test_locking_a_reader_locks_the_files_of_its_upstream(tmp_path: Path) -> None:
    path = _write(tmp_path, MODULE.replace(' "y.json" {pin}', ' "y.json"'))
    pinned = plan_experiment(path, "from_mean")
    with pytest.raises(ExperimentError) as caught:
        plan_experiment(path, "from_mean", locked=True)
    assert caught.value.code == "experiment-data-pin"
    lock_experiment(path, "from_mean")
    assert plan_experiment(path, "from_mean", locked=True).hash == pinned.hash
    assert plan_experiment(path, "fitted", locked=True).hash == (
        pinned.upstream_plans[0].hash
    )


FITS = """object Obs : FinSet 1
object Row : FinSet _

export program by_row(ys : Real[Fin Row]) : Row -> Real 1
    let mu <- sample Normal(loc=0.0, scale=10.0)
    observe ys : Row <- Normal(loc=mu, scale=0.5)
    return mu
"""

FLOW = """# Flow

```qvr
import fits as F

export define levels(k : Int) : Real[Fin 3] !{} =
    let v = k * 1.0
    return [v, v + 1.0, v + 2.0]

experiment leveled
    program levels
    fix k = 2
    infer sample
    seed 1

experiment fit_rows
    program F.by_row
    data ys <- experiment leveled
    infer svi(steps = 20, draws = 20)
    seed 5
```

```{experiment} fit_rows
```
"""

SIBLINGS = """
```qvr
export define spread(k : Int) : Real[Fin 3] !{} =
    let v = k * 2.0
    return [v, v, v]

experiment spread_out
    program spread
    fix k = 3
    infer sample
    seed 2

experiment fit_spread
    program F.by_row
    data ys <- experiment spread_out
    infer svi(steps = 20, draws = 20)
    seed 5
```
"""


def _flow(root: Path) -> Path:
    (root / ".qvr").mkdir(exist_ok=True)
    (root / "fits.qvr").write_text(FITS)
    path = root / "flow.qvr.md"
    path.write_text(FLOW)
    return path


def _flow_hashes(path: Path) -> tuple[str, str]:
    return (
        plan_experiment(path, "leveled").hash,
        plan_experiment(path, "fit_rows").hash,
    )


def test_sibling_experiments_leave_a_draw_and_its_fit_unchanged(
    tmp_path: Path,
) -> None:
    path = _flow(tmp_path)
    before = _flow_hashes(path)
    path.write_text(FLOW + SIBLINGS)
    assert _flow_hashes(path) == before


def test_editing_the_draw_changes_the_draw_and_its_fit(tmp_path: Path) -> None:
    path = _flow(tmp_path)
    draw, fit = _flow_hashes(path)
    path.write_text(FLOW.replace("v + 2.0]", "v + 3.0]"))
    edited_draw, edited_fit = _flow_hashes(path)
    assert edited_draw != draw
    assert edited_fit != fit


def test_a_woven_fit_of_a_draw_stays_current_when_experiments_are_added(
    tmp_path: Path,
) -> None:
    path = _flow(tmp_path)
    woven = weave_document(path, store=store_of(tmp_path))
    assert woven.computed == 2
    path.write_text(woven.text + SIBLINGS)
    assert check_document(path) == ()
    path.write_text(woven.text.replace("v + 2.0]", "v + 3.0]"))
    (problem,) = check_document(path)
    assert problem.code == "woven-stale"
