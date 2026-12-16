"""An experiment fit by proximal MAP estimation.

The regression fixture of the posterior-method tests has a conjugate normal
posterior, so its mode is known in closed form. It has no non-smooth term,
so the estimator runs the accelerated scheme on the smooth objective alone;
the record must hold the mode, the estimator's own diagnostics, and be
reused under the point's hash.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from quivers.experiments import plan_experiment, run_experiment
from tests.experiments._support import items, obj, pin_of, store_of, write_program

Y = np.array([0.1, 0.2, 0.3, 0.4])
SCALE = 1.0


def _experiment(root: Path, infer: str) -> Path:
    module = write_program(root)
    module.write_text(
        module.read_text()
        + "\nexperiment posterior\n    program regression\n"
        + '    data y <- "y.json" '
        + pin_of(root / "y.json")
        + "\n"
        + f"    fix scale = {SCALE}\n    infer {infer}\n    seed 5\n"
    )
    return module


def _number(value: object) -> float:
    assert isinstance(value, int | float)
    return float(value)


def test_proximal_map_reports_the_mode_and_its_diagnostics(tmp_path: Path) -> None:
    module = _experiment(tmp_path, "proximal_map(tolerance = 1e-12)")
    store = store_of(tmp_path)
    plan = plan_experiment(module, "posterior")
    assert plan.kind == "fit"
    (run,) = run_experiment(plan, store=store)
    precision = 1 / SCALE**2 + len(Y) / 0.25
    mode = float(Y.sum() / 0.25 / precision)
    draws = items(run.record, "outputs", "draws", "a")
    assert len(draws) == 1 and len(items(draws, 0)) == 1
    assert _number(items(draws, 0)[0]) == pytest.approx(mode, abs=1e-5)
    diagnostics = obj(run.record, "outputs", "diagnostics")
    assert diagnostics["scheme"] == "accelerated"
    assert diagnostics["stopped_by"] == "tolerance"
    assert diagnostics["zeros"] == {}
    assert _number(diagnostics["gradient_mapping"]) <= 1e-4
    (again,) = run_experiment(plan_experiment(module, "posterior"), store=store)
    assert again.hit and again.record == run.record


def test_proximal_map_options_take_defaults_and_overrides(tmp_path: Path) -> None:
    first = plan_experiment(_experiment(tmp_path, "proximal_map"), "posterior")
    other_root = tmp_path / "other"
    other_root.mkdir()
    second = plan_experiment(
        _experiment(other_root, "proximal_map(restart = false)"), "posterior"
    )
    written = tmp_path / "written"
    written.mkdir()
    default = plan_experiment(
        _experiment(written, "proximal_map(iterations = 5000)"), "posterior"
    )
    assert first.option_values()["restart"] is True
    assert second.option_values()["restart"] is False
    assert first.option_values() == default.option_values()
