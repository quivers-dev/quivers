"""``qvr experiment check`` compares runs with pinned reference results.

A reference written from the current results checks; a reference perturbed
beyond the pinned tolerance fails naming the statistic; a reference whose
content does not match its pin, an unpinned one, and a comparison with an
unpinned tolerance are refused.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quivers.experiments import (
    ExperimentError,
    check_experiment,
    plan_experiment,
    run_experiment,
    write_reference,
)

from tests.experiments._support import pin_of, store_of, write_program


def _with_reference(root: Path, clauses: str) -> Path:
    module = write_program(root)
    text = module.read_text()
    module.write_text(
        text.replace(
            "    sweep scale in [0.5, 1.0, 2.0]\n",
            "    sweep scale in [0.5, 1.0, 2.0]\n" + clauses,
        )
    )
    return module


def _reference(root: Path, module: Path) -> Path:
    plan = plan_experiment(module, "forward")
    runs = run_experiment(plan, store=store_of(root))
    path = root / "reference.json"
    pin = write_reference(plan, runs, path)
    assert pin == pin_of(path)
    return path


def _pinned(module: Path, reference: Path) -> None:
    text = module.read_text()
    marker = '    reference "reference.json"\n'
    module.write_text(
        text.replace(marker, f'    reference "reference.json" {pin_of(reference)}\n')
    )


def test_a_run_checks_against_its_own_reference(tmp_path: Path) -> None:
    module = _with_reference(
        tmp_path, '    reference "reference.json"\n    tolerance value = 0.001\n'
    )
    reference = _reference(tmp_path, module)
    _pinned(module, reference)
    plan = plan_experiment(module, "forward")
    report = check_experiment(plan, run_experiment(plan, store=store_of(tmp_path)))
    assert report.passed
    assert [len(point.comparisons) for point in report.points] == [1, 1, 1]


def test_a_reference_outside_the_tolerance_fails_naming_the_statistic(
    tmp_path: Path,
) -> None:
    module = _with_reference(
        tmp_path, '    reference "reference.json"\n    tolerance value = 0.001\n'
    )
    reference = _reference(tmp_path, module)
    data = json.loads(reference.read_text())
    data["points"][1]["value"] += 0.01
    reference.write_text(json.dumps(data))
    _pinned(module, reference)
    plan = plan_experiment(module, "forward")
    report = check_experiment(plan, run_experiment(plan, store=store_of(tmp_path)))
    assert not report.passed
    assert [point.passed for point in report.points] == [True, False, True]
    (failed,) = report.points[1].comparisons
    assert failed.statistic == "value"
    assert failed.bound == pytest.approx(0.001)


def test_a_reference_whose_content_changed_is_refused(tmp_path: Path) -> None:
    module = _with_reference(
        tmp_path, '    reference "reference.json"\n    tolerance value = 0.001\n'
    )
    reference = _reference(tmp_path, module)
    _pinned(module, reference)
    reference.write_text(reference.read_text() + "\n")
    plan = plan_experiment(module, "forward")
    with pytest.raises(ExperimentError) as caught:
        check_experiment(plan, run_experiment(plan, store=store_of(tmp_path)))
    assert caught.value.code == "experiment-data-pin"
    assert caught.value.line == 17


def test_an_unpinned_reference_is_refused(tmp_path: Path) -> None:
    module = _with_reference(
        tmp_path, '    reference "reference.json"\n    tolerance value = 0.001\n'
    )
    _reference(tmp_path, module)
    plan = plan_experiment(module, "forward")
    with pytest.raises(ExperimentError, match="write @blake3:"):
        check_experiment(plan, run_experiment(plan, store=store_of(tmp_path)))


@pytest.mark.parametrize(
    ("tolerance", "message"),
    [
        ("", "pins no tolerance for value"),
        ("    tolerance mean = 0.1\n", "not one of them"),
    ],
)
def test_every_compared_statistic_needs_a_pinned_tolerance(
    tmp_path: Path, tolerance: str, message: str
) -> None:
    module = _with_reference(tmp_path, '    reference "reference.json"\n' + tolerance)
    reference = _reference(tmp_path, module)
    _pinned(module, reference)
    plan = plan_experiment(module, "forward")
    with pytest.raises(ExperimentError, match=message):
        check_experiment(plan, run_experiment(plan, store=store_of(tmp_path)))


def test_a_fit_compares_means_and_standard_deviations(tmp_path: Path) -> None:
    module = write_program(tmp_path)
    module.write_text(
        module.read_text()
        + "\nexperiment posterior\n    program regression\n"
        + f'    data y <- "y.json" {pin_of(tmp_path / "y.json")}\n'
        + "    fix scale = 1.0\n    infer nuts(warmup = 20, draws = 20, chains = 2)\n"
        + '    seed 5\n    reference "posterior.json"\n    tolerance mean = 0.5, sd = 0.5\n'
    )
    plan = plan_experiment(module, "posterior")
    runs = run_experiment(plan, store=store_of(tmp_path))
    reference = tmp_path / "posterior.json"
    write_reference(plan, runs, reference)
    text = module.read_text()
    module.write_text(
        text.replace(
            'reference "posterior.json"',
            f'reference "posterior.json" {pin_of(reference)}',
        )
    )
    plan = plan_experiment(module, "posterior")
    report = check_experiment(plan, run_experiment(plan, store=store_of(tmp_path)))
    assert report.passed
    assert {item.statistic for item in report.points[0].comparisons} == {"mean", "sd"}
    data = json.loads(reference.read_text())
    summary = data["points"][0]["summary"]["a"]
    summary["mean"] = summary["mean"] + 3 * summary["sd"]
    reference.write_text(json.dumps(data))
    module.write_text(
        text.replace(
            'reference "posterior.json"',
            f'reference "posterior.json" {pin_of(reference)}',
        )
    )
    plan = plan_experiment(module, "posterior")
    report = check_experiment(plan, run_experiment(plan, store=store_of(tmp_path)))
    assert not report.passed
    assert [
        item.statistic for item in report.points[0].comparisons if not item.passed
    ] == ["mean"]
