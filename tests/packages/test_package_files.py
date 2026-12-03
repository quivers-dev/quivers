"""A module file of a package is read in its package's build by every command.

``qvr check`` and ``qvr run`` read a ``.qvr`` file in the namespace of a
package in the package's build, so its imports of sibling modules resolve
below the package's module root, not below the file's own directory.
``qvr test`` and ``qvr experiment`` read a file the same way
(`load_package_file`). A file that no manifest covers, or that lies outside
its package's namespace, keeps the file-relative reading.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl.modules import ModuleError, module_display
from quivers.experiments import file_digest, plan_experiment, render_pin
from quivers.packages.workspace import (
    load_package_file,
    package_module_of,
)
from quivers.testing.runner import run_paths

from tests.packages._support import package_manifest

PRIOR = """export define scale() : Real !{} =
    return 2.0

test "the scale is two" =
    expect scale() == 2 exactly
"""

MODEL = """import coins.prior as P

object Obs : FinSet 4

export program center : Obs -> Obs
    let s <- P.scale()
    let a <- sample Normal(loc=0.0, scale=s)
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return a

test "the imported scale is two" =
    expect P.scale() == 2 exactly

experiment prior_draw
    program center
    data y <- "y.json" {pin}
    infer sample
    seed 1
"""


def _package(root: Path) -> Path:
    (root / "coins").mkdir(parents=True)
    (root / "qvr.toml").write_text(
        package_manifest("coins", "0.1.0", modules=("coins.prior", "coins.model"))
    )
    (root / "coins" / "prior.qvr").write_text(PRIOR)
    data = root / "coins" / "y.json"
    data.write_text("[0.1, 0.2, 0.3, 0.4]\n")
    model = root / "coins" / "model.qvr"
    model.write_text(MODEL.format(pin=render_pin(file_digest(data.read_bytes()))))
    return model


def test_a_file_in_the_namespace_is_a_module_of_its_package(tmp_path: Path) -> None:
    model = _package(tmp_path)
    found = package_module_of(model)
    assert found is not None
    workspace, module = found
    assert workspace.root == tmp_path.resolve()
    assert module == "coins.model"


def test_a_file_outside_the_namespace_or_any_package_is_not(tmp_path: Path) -> None:
    _package(tmp_path / "package")
    stray = tmp_path / "package" / "scratch.qvr"
    stray.write_text(PRIOR)
    assert package_module_of(stray) is None
    loose = tmp_path / "loose.qvr"
    loose.write_text(PRIOR)
    assert package_module_of(loose) is None
    assert load_package_file(loose) is None


def test_the_graph_of_a_package_file_resolves_its_sibling_imports(
    tmp_path: Path,
) -> None:
    graph = load_package_file(_package(tmp_path))
    assert graph is not None
    modules = [module_display(identity) for identity in graph.order]
    assert modules[-1] == "coins.model"
    assert "coins.prior" in modules


def test_qvr_test_reads_a_package_module_in_its_build(tmp_path: Path) -> None:
    model = _package(tmp_path)
    report = run_paths([tmp_path], cache=None)
    by_path = {Path(module.path).resolve(): module for module in report.modules}
    tested = by_path[model.resolve()]
    assert tested.error == ""
    assert [result.status for result in tested.results] == ["passed"]
    assert report.counts()["passed"] == 2


def test_an_experiment_of_a_package_module_plans_in_its_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _package(tmp_path)
    monkeypatch.chdir(tmp_path)
    plan = plan_experiment(model, "prior_draw")
    assert plan.kind == "run"
    assert len(plan.points) == 1


def test_explicit_roots_keep_the_file_relative_reading(tmp_path: Path) -> None:
    model = _package(tmp_path)
    plan = plan_experiment(model, "prior_draw", roots=(tmp_path,))
    assert len(plan.points) == 1
    with pytest.raises(ModuleError, match="coins.prior"):
        plan_experiment(model, "prior_draw", roots=(tmp_path / "coins",))
