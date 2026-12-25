"""An experiment reads the result of an experiment another module declares.

``data x <- experiment Study.recordings`` reads the experiment
``recordings`` of the module the reader imports as ``Study``; an unaliased
import's path qualifies the name the same way. The upstream is planned at
its own file, exactly as a direct run of it is, so its point hashes are
that run's, its data and dependencies resolve against its own file and
package, and its pins are its own module's. Experiments are identified by
their declaring module and name, so two modules may each declare one of a
name. A prefix that names no import, a hole, and a missing experiment are
refused at the clause. The surface is the released one: the dotted name
already parsed, and the migration from the released grammar is the
identity.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import compose_unit_migration
from quivers.cli.migrations._common import parse_validated_source
from quivers.cli.migrations._features import tree_signature
from quivers.cli.migrations._unit import MigrationUnit
from quivers.experiments import (
    ExperimentError,
    lock_experiment,
    plan_experiment,
    run_experiment,
)
from quivers.packages.workspace import Workspace

from tests.experiments._support import at, store_of
from tests.packages._support import LIBRARY, package_manifest, write_package

STUDY = """export define levels(k : Int) : Real[Fin 3] !{} =
    let v = k * 1.0
    return [v, v + 1.0, v + 2.0]

experiment recordings
    program levels
    fix k = 2
    infer sample
    seed 1
"""
"""The module declaring the upstream experiment ``recordings``."""

READER = """import {imported}

export define echo(ys : Real[Fin 3]) : Real[Fin 3] !{{}} =
    return ys

export define levels(k : Int) : Real[Fin 3] !{{}} =
    let v = k * 10.0
    return [v, v, v]

experiment recordings
    program levels
    fix k = 1
    infer sample
    seed 1

experiment echoed
    program echo
    data ys <- experiment {written}
    infer sample
    seed 4

experiment echoed_own
    program echo
    data ys <- experiment recordings
    infer sample
    seed 4
"""
"""A reader that declares its own ``recordings`` beside the one it imports."""


def _project(root: Path, imported: str, written: str) -> Path:
    (root / ".qvr").mkdir(exist_ok=True)
    study = root / "studies" / "example"
    study.mkdir(parents=True)
    (study / "study.qvr").write_text(STUDY)
    simulations = root / "simulations"
    simulations.mkdir()
    reader = simulations / "reader.qvr"
    reader.write_text(READER.format(imported=imported, written=written))
    return reader


ALIASED = ("studies.example.study as Study", "Study.recordings")
UNALIASED = ("studies.example.study", "studies.example.study.recordings")


@pytest.mark.parametrize(
    ("imported", "written"), [ALIASED, UNALIASED], ids=["alias", "path"]
)
def test_a_dotted_upstream_is_planned_as_its_own_module_plans_it(
    tmp_path: Path, imported: str, written: str
) -> None:
    """The upstream's points are those of a direct plan at its own file.

    Parameters
    ----------
    tmp_path : Path
        The project directory.
    imported : str
        The reader's import statement's body.
    written : str
        The name the reader's data clause writes.
    """
    reader = _project(tmp_path, imported, written)
    study = tmp_path / "studies" / "example" / "study.qvr"
    plan = plan_experiment(reader, "echoed", roots=(tmp_path,))
    direct = plan_experiment(study, "recordings", roots=(tmp_path,))
    (upstream,) = plan.upstreams
    (source,) = plan.upstream_plans
    assert (upstream.experiment, upstream.module) == (
        "recordings",
        "studies.example.study",
    )
    assert upstream.file == str(study.resolve())
    assert [point.hash for point in source.points] == [
        point.hash for point in direct.points
    ]


def test_two_modules_each_declaring_an_experiment_are_planned_apart(
    tmp_path: Path,
) -> None:
    """The reader's own ``recordings`` and the study's are different experiments.

    Parameters
    ----------
    tmp_path : Path
        The project directory.
    """
    reader = _project(tmp_path, *ALIASED)
    theirs = plan_experiment(reader, "echoed", roots=(tmp_path,))
    mine = plan_experiment(reader, "echoed_own", roots=(tmp_path,))
    assert theirs.upstreams[0].module == "studies.example.study"
    assert mine.upstreams[0].module != theirs.upstreams[0].module
    assert (
        theirs.upstream_plans[0].points[0].hash != mine.upstream_plans[0].points[0].hash
    )
    assert theirs.points[0].hash != mine.points[0].hash


def test_a_run_reads_the_upstream_value_and_records_its_module(
    tmp_path: Path,
) -> None:
    """The reader's value is the study's levels, and its record names the study.

    Parameters
    ----------
    tmp_path : Path
        The project directory.
    """
    reader = _project(tmp_path, *ALIASED)
    plan = plan_experiment(reader, "echoed", roots=(tmp_path,))
    (run,) = run_experiment(plan, store=store_of(tmp_path))
    assert at(run.record, "outputs", "result", "value") == [2.0, 3.0, 4.0]
    assert at(run.record, "inputs", "upstream", 0, "module") == "studies.example.study"
    assert at(run.record, "inputs", "upstream", 0, "experiment") == "recordings"
    assert (
        at(run.record, "inputs", "upstream", 0, "hash")
        == plan.upstream_plans[0].points[0].hash
    )


@pytest.mark.parametrize(
    ("written", "message"),
    [
        ("Other.recordings", "Other names no import of the module; it imports Study"),
        (
            "Study.missing",
            "studies.example.study declares no experiment missing; it declares "
            "recordings",
        ),
    ],
    ids=["no-import", "no-experiment"],
)
def test_a_dotted_upstream_that_names_nothing_is_refused_at_its_clause(
    tmp_path: Path, written: str, message: str
) -> None:
    """A prefix naming no import and a module without the experiment are refused.

    Parameters
    ----------
    tmp_path : Path
        The project directory.
    written : str
        The name the data clause writes.
    message : str
        A part of the refusal.
    """
    reader = _project(tmp_path, ALIASED[0], written)
    with pytest.raises(ExperimentError) as error:
        plan_experiment(reader, "echoed", roots=(tmp_path,))
    assert error.value.code == "experiment-upstream"
    assert message in str(error.value)
    assert error.value.line == 18


HOLED = """import sigs
import Priors

export define echo(x : Real) : Real !{} =
    return x

experiment echoed
    program echo
    data x <- experiment Priors.recordings
    infer sample
    seed 4
    link Priors = priors.wide
"""


def test_a_hole_declares_no_experiments(tmp_path: Path) -> None:
    """A dotted upstream through a hole is refused, even when a link fills it.

    Parameters
    ----------
    tmp_path : Path
        The project directory.
    """
    (tmp_path / ".qvr").mkdir()
    (tmp_path / "priors").mkdir()
    (tmp_path / "sigs.qvr").write_text(
        "export signature Prior\n    define scale() : Real !{}\n\nhole Priors : Prior\n"
    )
    (tmp_path / "priors" / "wide.qvr").write_text(
        "export define scale() : Real !{} =\n    return 2.0\n"
    )
    reader = tmp_path / "main.qvr"
    reader.write_text(HOLED)
    with pytest.raises(ExperimentError) as error:
        plan_experiment(reader, "echoed", roots=(tmp_path,))
    assert error.value.code == "experiment-upstream"
    assert "Priors is a hole" in str(error.value)


PACKAGED = """object Obs : FinSet 4

export define responses(y : Real[Fin Obs]) : Real[Fin Obs] !{} =
    return y

experiment recordings
    program responses
    data y <- dependency "responses"
    infer sample
    seed 3
"""

PACKAGE_READER = """import study.model as Study

object Obs : FinSet 4

export define echo(ys : Real[Fin Obs]) : Real[Fin Obs] !{} =
    return ys

experiment echoed
    program echo
    data ys <- experiment Study.recordings
    infer sample
    seed 4
"""


def test_an_upstream_resolves_its_dependency_in_its_own_package(
    tmp_path: Path,
) -> None:
    """The study's ``dependency`` clause reads the study package's lock.

    The reader is outside the package, so the dependency resolves only
    against the upstream's own file. Locking the reader writes the study's
    pins to the study's own lockfile.

    Parameters
    ----------
    tmp_path : Path
        The directory holding the package and the reader.
    """
    package = tmp_path / "study"
    write_package(
        package,
        package_manifest(
            "study",
            "0.1.0",
            extra='[data]\nresponses = { path = "data/y.json" }\n',
        ),
        {"study.lib": LIBRARY.format(value=0.0)},
    )
    (package / ".qvr").mkdir(exist_ok=True)
    (package / "data").mkdir()
    (package / "data" / "y.json").write_text("[0.25, 0.5, 0.75, 1.0]\n")
    Workspace(package).lock()
    (package / "model.qvr").write_text(PACKAGED)
    (tmp_path / ".qvr").mkdir()
    readers = tmp_path / "readers"
    readers.mkdir()
    reader = readers / "reader.qvr"
    reader.write_text(PACKAGE_READER)
    plan = plan_experiment(reader, "echoed", roots=(tmp_path,))
    (source,) = plan.upstream_plans
    (data,) = source.data
    assert data.dependency == "responses"
    lock = lock_experiment(reader, "echoed", roots=(tmp_path,))
    assert lock.parent == tmp_path
    assert "responses" in (package / "qvr.experiments.lock").read_text()
    (run,) = run_experiment(plan, store=store_of(tmp_path))
    assert at(run.record, "outputs", "result", "value") == [0.25, 0.5, 0.75, 1.0]


PROBE = """import studies.example.study as Study
import studies.example.study

experiment own
    program f
    data x <- experiment recordings
    infer sample
    seed 1

experiment aliased
    program f
    data x <- experiment Study.recordings [select=mean]
    infer sample
    seed 1

experiment pathed
    program f
    data x <- experiment studies.example.study.recordings
    infer sample
    seed 1
"""


def test_the_dotted_spelling_parses_at_the_released_grammar_and_migrates_unchanged(
    tmp_path: Path,
) -> None:
    """Each spelling parses at v0.86.0 and at the working grammar, unchanged.

    The reader is migrated with the module it imports, as one unit: the hop
    reads what each name refers to.

    Parameters
    ----------
    tmp_path : Path
        The project directory.
    """
    released = parse_validated_source("v0.86.0", PROBE.encode())
    working = parse_validated_source("HEAD", PROBE.encode())
    assert tree_signature(released) == tree_signature(working)
    study = tmp_path / "studies" / "example" / "study.qvr"
    unit = MigrationUnit.of(
        (
            (str(study), STUDY.encode()),
            (str(tmp_path / "reader.qvr"), PROBE.encode()),
        ),
        roots=(str(tmp_path),),
    )
    result = compose_unit_migration("v0.86.0", "HEAD")(unit)
    assert {item.path: item.source for item in result.files}[
        str(tmp_path / "reader.qvr")
    ] == PROBE.encode()
