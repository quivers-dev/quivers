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
from quivers.testing.runner import discover, run_paths

from tests.packages._support import package_manifest

PRIOR = """export define scale() : Real !{} =
    return 2.0

test "the scale is two" =
    expect scale() == 2 exactly
"""

MODEL = """import coins.prior as P

object Obs : FinSet 4

export program center : Obs -> Real 1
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
    from quivers.dsl import load

    model = _package(tmp_path)
    load(model)
    load(model, roots=(tmp_path,))
    with pytest.raises(ModuleError, match="coins.prior"):
        load(model, roots=(tmp_path / "coins",))
    plan = plan_experiment(model, "prior_draw", roots=(tmp_path,))
    assert len(plan.points) == 1
    with pytest.raises(ModuleError, match="coins.prior"):
        plan_experiment(model, "prior_draw", roots=(tmp_path / "coins",))


@pytest.mark.parametrize("literate", [("prior",), ("model",), ("prior", "model")])
def test_a_package_can_mix_source_formats_without_changing_its_interface(
    tmp_path: Path, literate: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    from quivers.packages.workspace import Workspace

    model = _package(tmp_path)
    monkeypatch.chdir(tmp_path)
    ws = Workspace(tmp_path)
    lock = ws.lock()
    _, original = ws.build(offline=True)
    for stem in literate:
        plain = model.parent / f"{stem}.qvr"
        doc = plain.with_suffix(".qvr.md")
        code = plain.read_text()
        plain.rename(doc)
        doc.write_text(f"# {stem}\n\n```qvr\n{code}```\n")
        found = package_module_of(doc)
        assert found is not None and found[1] == f"coins.{stem}"
    if "model" in literate:
        model = model.with_suffix(".qvr.md")
    rebuilt, modules = ws.build(offline=True)
    assert rebuilt == lock
    assert [m.pin() for m in modules] == [m.pin() for m in original]
    report = run_paths([model.parent], cache=None)
    assert report.ok and report.counts()["passed"] == 2
    assert len(plan_experiment(model, "prior_draw").points) == 1


def test_a_literate_dependency_pins_code_and_keeps_private_modules_private(
    tmp_path: Path,
) -> None:
    from quivers.packages.workspace import PackageError, Workspace
    from tests.packages._support import write_package

    library = write_package(tmp_path / "coins", package_manifest("coins", "0.1.0"), {})
    (library / "coins").mkdir()
    module = library / "coins/lib.qvr.md"
    doc = f"# Coins\n\n```qvr\n{PRIOR}```\n"
    module.write_text(doc)
    (library / "coins/secret.qvr.md").write_text(doc)
    app = write_package(
        tmp_path / "app",
        package_manifest("app", "0.1.0", 'coins = { path = "../coins" }\n'),
        {
            "app.lib": "import coins.lib as C\nexport define result() : Real !{} =\n    C.scale()\n"
        },
    )
    ws = Workspace(app)
    lock = ws.lock()
    module.write_text("A prose edit.\n\n" + doc)
    assert ws.build(offline=True)[0] == lock
    module.write_text(
        '---\ntitle: "Coins"\ndescription: "Set the prior scale."\n---\n\n'
        + doc.removeprefix("# Coins\n\n")
    )
    assert ws.build(offline=True)[0] == lock
    module.write_text(doc.replace("2.0", "3.0"))
    with pytest.raises(PackageError, match="qvr.lock"):
        ws.build(offline=True)
    module.write_text(doc)
    (app / "app/lib.qvr").write_text("import coins.secret as C\n")
    with pytest.raises(PackageError, match="private"):
        ws.lock()
    (app / "app/lib.qvr").write_text("import coins.lib as C\n")
    module.with_suffix("").write_text(PRIOR)
    with pytest.raises(ModuleError, match="ambiguous|more than one"):
        ws.lock()


def test_project_discovery_skips_downloaded_dependency_tests(tmp_path: Path) -> None:
    source = tmp_path / "coins.qvr.md"
    source.write_text(f"# Coins\n\n```qvr\n{PRIOR}```\n")
    cached = tmp_path / ".qvr/packages/src/library"
    cached.mkdir(parents=True)
    dependency = cached / "examples.qvr.md"
    failing = PRIOR.replace("== 2", "== 3")
    dependency.write_text(f"# Library\n\n```qvr\n{failing}```\n")
    (cached / "private.qvr").write_text("invalid program")
    assert discover([tmp_path]) == (source,)
    assert discover([dependency]) == (dependency,)
    report = run_paths([tmp_path])
    assert report.ok and report.counts()["passed"] == 1
