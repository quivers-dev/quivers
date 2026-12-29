"""A fit reports derived quantities at each retained draw.

``report NAME = EXPR`` in a program binds ``NAME`` as ``let`` does, and a
fit evaluates it at each retained draw on the reference machine, with the
draw's sites given, and summarizes it beside the sites: its draws, mean,
standard deviation, and quantiles, selected as a site's are. The returned
value is reported the same way, each item under its label or name, unless
it is a site or a parameter the fit already summarizes or reads. A report
that names a site, a name reported twice, a return label naming a site,
and a value that is not numbers are refused.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.experiments import ExperimentError, plan_experiment, run_experiment
from quivers.experiments.plan import point_hash
from quivers.literate import weave_document
from quivers.qiec.serialization import JsonValue

from tests.experiments._support import at, pin_of, store_of

MODULE = """object Obs : FinSet 4

export program regression(scale : Real) : Obs -> Real 1 * Real 1
    let a <- sample Normal(loc=0.0, scale=scale)
    let b <- sample Normal(loc=0.0, scale=1.0)
    let mu = a + b
    report total = a + b
    report gap = a - b
    observe y : Obs <- Normal(loc=mu, scale=0.5)
    return (effect: a, location: mu)

export program plain(scale : Real) : Obs -> Real 1
    let a <- sample Normal(loc=0.0, scale=scale)
    let shifted = a + 1.0
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return shifted

export program site_only(scale : Real) : Obs -> Real 1
    let a <- sample Normal(loc=0.0, scale=scale)
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return a

export define shifted(t : Real) : Real !{} =
    return t + 1.0

experiment fitted
    program regression
    data y <- "y.json" {pin}
    fix scale = 1.0
    infer svi(steps = 20, draws = 50)
    seed 3

experiment plain_fit
    program plain
    data y <- "y.json" {pin}
    fix scale = 1.0
    infer svi(steps = 20, draws = 50)
    seed 3

experiment site_fit
    program site_only
    data y <- "y.json" {pin}
    fix scale = 1.0
    infer svi(steps = 20, draws = 50)
    seed 3

experiment from_total
    program shifted
    data t <- experiment fitted [select=mean(total)]
    infer sample
    seed 1
"""


def _write(root: Path, text: str = MODULE) -> Path:
    (root / ".qvr").mkdir(parents=True, exist_ok=True)
    (root / "y.json").write_text("[0.1, 0.2, 0.3, 0.4]\n")
    path = root / "reports.qvr"
    path.write_text(text.replace("{pin}", pin_of(root / "y.json")))
    return path


def _flat(record: JsonValue, site: str) -> list[float]:
    chains = at(record, "outputs", "draws", site)
    assert isinstance(chains, list)
    return [float(draw) for chain in chains for draw in chain]  # type: ignore[union-attr, arg-type]


def test_reports_are_evaluated_at_each_draw_and_summarized(tmp_path: Path) -> None:
    path = _write(tmp_path)
    plan = plan_experiment(path, "fitted")
    # report values in label order, then the returned items in order
    assert [item.name for item in plan.reports] == [
        "gap",
        "total",
        "effect",
        "location",
    ]
    (run,) = run_experiment(plan, store=store_of(tmp_path))
    a, b = _flat(run.record, "a"), _flat(run.record, "b")
    assert len(a) == 50
    for name, expected in [
        ("total", [x + y for x, y in zip(a, b, strict=True)]),
        ("gap", [x - y for x, y in zip(a, b, strict=True)]),
        ("effect", a),
        ("location", [x + y for x, y in zip(a, b, strict=True)]),
    ]:
        assert _flat(run.record, name) == pytest.approx(expected, abs=1e-6)
        mean = float(at(run.record, "outputs", "summary", name, "mean"))  # type: ignore[arg-type]
        assert mean == pytest.approx(sum(expected) / len(expected), abs=1e-6)
        assert at(run.record, "outputs", "draw_schema", name, "shape") == [1, 50]


def test_an_unreported_let_return_is_reported_and_a_site_return_is_not(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path)
    plain = plan_experiment(path, "plain_fit")
    assert [(item.name, item.item) for item in plain.reports] == [("shifted", 0)]
    assert plain.report_entry == "plain"
    (run,) = run_experiment(plain, store=store_of(tmp_path))
    assert _flat(run.record, "shifted") == pytest.approx(
        [x + 1.0 for x in _flat(run.record, "a")], abs=1e-6
    )
    site = plan_experiment(path, "site_fit")
    assert site.reports == () and site.report_entry is None
    (run,) = run_experiment(site, store=store_of(tmp_path))
    assert sorted(at(run.record, "outputs", "summary")) == ["a"]  # type: ignore[arg-type]


def test_reports_enter_the_point_hash_only_when_there_are_any() -> None:
    inputs = {
        "kind": "fit",
        "entry_hash": "entry",
        "data": (),
        "values": (),
        "method": "svi",
        "options": (),
        "seed": 3,
    }
    plain = point_hash(**inputs)  # type: ignore[arg-type]
    assert point_hash(**inputs, reports=()) == plain  # type: ignore[arg-type]
    assert point_hash(**inputs, reports=("gap",)) != plain  # type: ignore[arg-type]
    assert point_hash(**inputs, reports=("gap",)) != point_hash(  # type: ignore[arg-type]
        **inputs, reports=("total",)
    )


def test_a_report_is_read_through_an_upstream_projection(tmp_path: Path) -> None:
    path = _write(tmp_path)
    store = store_of(tmp_path)
    (run,) = run_experiment(plan_experiment(path, "from_total"), store=store)
    (fit,) = run_experiment(plan_experiment(path, "fitted"), store=store)
    mean = float(at(fit.record, "outputs", "summary", "total", "mean"))  # type: ignore[arg-type]
    value = float(at(run.record, "outputs", "result", "value"))  # type: ignore[arg-type]
    assert value == pytest.approx(mean + 1.0, abs=1e-9)


def test_a_report_prints_back_as_written() -> None:
    module = parse(MODULE.replace("{pin}", "@blake3:" + "0" * 64))
    text = module_to_source(module)
    assert "    report total = a + b\n" in text
    assert module_to_source(parse(text)) == text


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            "report gap = a - b",
            "report b = a - b",
            "variable 'b' already bound in program",
        ),
        (
            "report gap = a - b",
            "report total = a - b",
            "variable 'total' already bound in program",
        ),
    ],
    ids=["site", "twice"],
)
def test_a_report_that_does_not_name_a_new_value_is_refused(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    path = _write(tmp_path, MODULE.replace(old, new, 1))
    with pytest.raises(QiecDiagnosticError) as error:
        plan_experiment(path, "fitted")
    assert message in error.value.message


def test_a_return_label_naming_a_site_is_refused(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        MODULE.replace(
            "return (effect: a, location: mu)", "return (b: a, location: mu)"
        ),
    )
    with pytest.raises(ExperimentError) as error:
        plan_experiment(path, "fitted")
    assert error.value.code == "experiment-report"
    assert "the return label b of regression names a site" in error.value.message


DOCUMENT = """# Reported

```qvr
object Obs : FinSet 4

export program regression(scale : Real) : Obs -> Real 1
    let a <- sample Normal(loc=0.0, scale=scale)
    report doubled = a * 2.0
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return a

experiment fitted
    program regression
    data y <- "y.json"
    fix scale = 1.0
    infer svi(steps = 20, draws = 20)
    seed 3
```

```{experiment} fitted
```
"""


def test_a_woven_fit_shows_its_reports_beside_its_sites(tmp_path: Path) -> None:
    (tmp_path / ".qvr").mkdir()
    (tmp_path / "y.json").write_text("[0.1, 0.2, 0.3, 0.4]\n")
    path = tmp_path / "reported.qvr.md"
    path.write_text(DOCUMENT)
    text = weave_document(path, store=store_of(tmp_path)).text
    lines = [line for line in text.splitlines() if ": mean " in line]
    assert [line.split(":")[0] for line in lines] == ["a", "doubled"]
