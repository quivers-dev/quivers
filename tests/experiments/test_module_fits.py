"""A fit of a program spread over modules is the fit of the same program in one file.

The program imports two modules and fills a hole through the experiment's
``link`` clause. Its model is compiled from its program source (the root and
every module it imports), so NUTS and SVI fit it exactly as they fit the same
program written as one file: the same seed gives the same posterior within a
pinned Monte Carlo tolerance, the log joint at fixed parameters agrees to
1e-12, and the fit survives a save and a reload. Editing an imported module
changes the experiment's hash and runs it again.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.experiments import ExperimentPlan, plan_experiment, run_experiment
from quivers.incremental.fits import entry_source_digest, program_source_digest
from quivers.modeling import Model, ModelFit, ProgramSource, load_fit, save_fit
from quivers.modeling.methods import VariationalMethod

from tests.experiments._support import at, obj, pin_of, store_of

DATA = "[0.3, -0.1, 0.4, 0.2]\n"

SIGNATURES = """export signature Prior
    define scale() : Real !{}

hole Priors : Prior
"""

NOISE = """export define noise() : Real !{} =
    return 0.5
"""

WIDE = """export define scale() : Real !{} =
    return 2.0
"""

REGRESSOR = """import sigs
import Priors
import noise

object Obs : FinSet 4

export program regression : Obs -> Real 1
    let s <- Priors.scale()
    let e <- noise.noise()
    let a <- sample Normal(loc=0.0, scale=s)
    observe y : Obs <- Normal(loc=a, scale=e)
    return a
"""

ROOT = (
    REGRESSOR
    + """
experiment posterior
    program regression
    data y <- "y.json" {pin}
    infer {method}
    seed 11
    link Priors = priors.wide
"""
)

SINGLE = """object Obs : FinSet 4

define scale() : Real !{{}} =
    return 2.0

define noise() : Real !{{}} =
    return 0.5

export program regression : Obs -> Real 1
    let s <- scale()
    let e <- noise()
    let a <- sample Normal(loc=0.0, scale=s)
    observe y : Obs <- Normal(loc=a, scale=e)
    return a

experiment posterior
    program regression
    data y <- "y.json" {pin}
    infer {method}
    seed 11
"""

METHODS = {
    "nuts": "nuts(warmup = 200, draws = 200, chains = 2)",
    "svi": "svi(steps = 300, learning_rate = 0.05, draws = 400)",
}
"""Each method with the budget its posterior is compared at."""

MEAN_TOLERANCE = 0.15
"""How far the two fits' posterior means of ``a`` may lie apart."""

SD_TOLERANCE = 0.1
"""How far the two fits' posterior standard deviations of ``a`` may lie apart."""


def _package(root: Path, method: str) -> Path:
    (root / ".qvr").mkdir(parents=True, exist_ok=True)
    (root / "priors").mkdir(exist_ok=True)
    (root / "y.json").write_text(DATA)
    (root / "sigs.qvr").write_text(SIGNATURES)
    (root / "noise.qvr").write_text(NOISE)
    (root / "priors" / "wide.qvr").write_text(WIDE)
    module = root / "main.qvr"
    module.write_text(ROOT.format(pin=pin_of(root / "y.json"), method=METHODS[method]))
    return module


def _single(root: Path, method: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / ".qvr").mkdir(exist_ok=True)
    (root / "y.json").write_text(DATA)
    module = root / "single.qvr"
    module.write_text(
        SINGLE.format(pin=pin_of(root / "y.json"), method=METHODS[method])
    )
    return module


def _summary(plan: ExperimentPlan, root: Path) -> dict[str, float]:
    (run,) = run_experiment(plan, store=store_of(root))
    site = obj(run.record, "outputs", "summary", "a")
    mean, sd = at(site, "mean"), at(site, "sd")
    assert isinstance(mean, float) and isinstance(sd, float)
    return {"mean": mean, "sd": sd}


@pytest.mark.parametrize("method", sorted(METHODS))
def test_a_fit_across_modules_matches_the_one_file_program(
    tmp_path: Path, method: str
) -> None:
    spread = plan_experiment(_package(tmp_path / "package", method))
    single = plan_experiment(_single(tmp_path / "single", method))
    assert spread.kind == single.kind == "fit"
    assert spread.model is not None and single.model is not None
    assert [item.path for item in spread.model.source.modules] == [
        "noise",
        "priors.wide",
        "sigs",
    ]
    ours = _summary(spread, tmp_path / "package")
    theirs = _summary(single, tmp_path / "single")
    assert abs(ours["mean"] - theirs["mean"]) <= MEAN_TOLERANCE
    assert abs(ours["sd"] - theirs["sd"]) <= SD_TOLERANCE
    data = {"y": torch.tensor([0.3, -0.1, 0.4, 0.2], dtype=torch.float64)}
    for value in (-0.7, 0.0, 0.35, 1.2):
        sites = {"a": torch.tensor([value], dtype=torch.float64)}
        spread_joint = spread.model.bind(data).trace(sites).log_joint
        single_joint = single.model.bind(data).trace(sites).log_joint
        torch.testing.assert_close(spread_joint, single_joint, rtol=0.0, atol=1e-12)


def test_a_fit_across_modules_saves_and_reloads(tmp_path: Path) -> None:
    plan = plan_experiment(_package(tmp_path, "svi"))
    assert plan.model is not None
    fitted = plan.model.fit(
        {"y": torch.tensor([0.3, -0.1, 0.4, 0.2])},
        method=VariationalMethod(num_steps=5, seed=3),
    )
    save_fit(fitted, tmp_path / "fit.pt")
    restored = load_fit(tmp_path / "fit.pt")
    assert isinstance(restored, ModelFit)
    assert restored.model.specification.source == plan.model.source
    sites = {"a": torch.tensor([0.25])}
    torch.testing.assert_close(
        restored.model.trace(sites).log_joint, fitted.model.trace(sites).log_joint
    )


def test_editing_an_imported_module_runs_the_fit_again(tmp_path: Path) -> None:
    module = _package(tmp_path, "svi")
    store = store_of(tmp_path)
    before = plan_experiment(module)
    (first,) = run_experiment(before, store=store)
    (tmp_path / "noise.qvr").write_text(NOISE.replace("0.5", "0.6"))
    after = plan_experiment(module)
    assert after.points[0].hash != before.points[0].hash
    (second,) = run_experiment(after, store=store)
    assert not first.hit and not second.hit
    (tmp_path / "noise.qvr").write_text(NOISE.replace("0.5", "0.6") + "\n# a comment\n")
    assert plan_experiment(module).points[0].hash == after.points[0].hash


@pytest.mark.parametrize(
    ("module_link", "experiment_link"),
    [("link Priors = priors.wide", ""), ("", "    link Priors = priors.wide")],
    ids=["module", "experiment"],
)
def test_an_imported_fit_reaches_its_study_filling(
    tmp_path: Path, module_link: str, experiment_link: str
) -> None:
    path = _package(tmp_path, "svi")
    (tmp_path / "regressor.qvr").write_text(REGRESSOR)
    data = tmp_path / "y.json"
    study = tmp_path / "priors" / "wide.qvr"
    experiment = f"""import sigs
import regressor as R
{module_link}

experiment posterior
    program R.regression
    data y <- "y.json" {pin_of(data)}
    infer svi(steps = 5, draws = 5)
    seed 11
{experiment_link}
"""
    path.write_text(experiment)
    plan = plan_experiment(path)
    assert plan.entry == "regressor(priors.wide):regression"
    assert plan.data[0].path == str(data.resolve())
    assert plan.model is not None
    source = plan.model.source
    assert entry_source_digest(source, plan.entry) == entry_source_digest(
        source, "regressor:regression"
    )

    study.write_text(WIDE + "\ndefine unused() : Real !{} =\n    return 3.0\n")
    assert plan_experiment(path).hash == plan.hash
    study.write_text(WIDE.replace("2.0", "1.5"))
    assert plan_experiment(path).entry_hash != plan.entry_hash

    study.write_text(WIDE)
    (study.parent / "narrow.qvr").write_text(WIDE.replace("2.0", "0.2"))
    path.write_text(experiment.replace("priors.wide", "priors.narrow"))
    assert plan_experiment(path).entry_hash != plan.entry_hash

    old_pin = pin_of(data)
    data.write_text(DATA.replace("0.3", "0.7"))
    path.write_text(experiment.replace(old_pin, pin_of(data)))
    changed = plan_experiment(path)
    assert changed.entry_hash == plan.entry_hash
    assert changed.hash != plan.hash


def test_a_one_file_program_is_the_program_source_with_only_a_root(
    tmp_path: Path,
) -> None:
    module = _single(tmp_path, "svi")
    text = module.read_text()
    from_file = Model.from_file(module, entry="regression")
    from_text = Model(text, entry="regression")
    assert from_file.source.modules == from_text.source.modules == ()
    assert program_source_digest(from_file.source) == program_source_digest(
        ProgramSource.of_text(text).with_(module_path=from_file.source.module_path)
    )
