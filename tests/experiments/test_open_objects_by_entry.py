"""A fit sizes exactly the open objects its program reaches.

Data bound to a fitted program size the ``FinSet _`` objects that the
checked entry's telescope binds: the objects its parameters and body
reach, whether declared in its own module or in an imported one. A
datum binds only the fitted program's own parameters, so a datum that
shares a name with another module's parameter does not size that
module's objects. An open object the program never reaches is not asked
for, and one it reaches that no datum sizes is refused at the
experiment's ``program`` clause, by name.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from quivers.dsl._data_inference import data_object_extents
from quivers.dsl.ast_nodes import ObjectDecl
from quivers.dsl.compiler import CompileError
from quivers.experiments import ExperimentError, plan_experiment, run_experiment
from tests.experiments._support import store_of

LIBRARY = """export object Row : FinSet _
object Out : Real 1

export program fit_a(xs : Real[Fin Row, Fin Row]) : Row -> Out
    let mu <- sample Normal(loc=0.0, scale=1.0)
    score likelihood = 0.0
    return mu
"""
"""An imported module with an open object and a program over it."""

FIT = """import lib.a as A

object Item : FinSet _
object Out : Real 1

export program fit_b({name} : Real[Fin Item]) : Item -> Out
    let mu <- sample Normal(loc=0.0, scale=1.0)
    let total = fold({name}, 0.0, acc -> y -> acc - (y - mu) * (y - mu))
    score likelihood = total
    return mu

experiment fitted
    program fit_b
    data {name} <- "{name}.json"
    infer svi(steps = 3, learning_rate = 0.05, draws = 10)
    seed 1
"""
"""A fit that imports the library and never reaches its open object."""

RECORDINGS = """import lib.a as A

object Out : Real 1

export program fit_rows(rs : Real[Fin 10, Fin A.Row]) : A.Row -> Out
    let mu <- sample Normal(loc=0.0, scale=1.0)
    let total = fold(rs, 0.0, acc -> row -> fold(row, acc, inner -> r -> inner - (r - mu) * (r - mu)))
    score likelihood = total
    return mu

experiment fitted
    program fit_rows
    data rs <- "rs.json"
    infer svi(steps = 3, learning_rate = 0.05, draws = 10)
    seed 1
"""
"""A fit whose two-dimensional datum sizes the imported object."""


def _project(root: Path, source: str, data: dict[str, object]) -> Path:
    (root / ".qvr").mkdir(exist_ok=True)
    (root / "lib").mkdir(exist_ok=True)
    (root / "lib" / "a.qvr").write_text(LIBRARY)
    for name, value in data.items():
        (root / f"{name}.json").write_text(json.dumps(value))
    path = root / "fit.qvr"
    path.write_text(source)
    return path


@pytest.mark.parametrize("name", ["ys", "xs"])
def test_a_fit_sizes_its_own_objects_whatever_its_data_are_named(
    tmp_path: Path, name: str
) -> None:
    path = _project(tmp_path, FIT.format(name=name), {name: [0.1, 0.2, 0.3]})
    plan = plan_experiment(path, "fitted")
    (run,) = run_experiment(plan, store=store_of(tmp_path))
    assert run.point.hash == plan.points[0].hash


def test_a_datum_binds_only_the_fitted_programs_parameters(tmp_path: Path) -> None:
    # ``xs`` is also the library's parameter, at rank two; read there, the
    # one-dimensional datum would shape nothing and leave ``lib.a:Row``
    # unsized, and the fit would be refused for an object it never reaches
    path = _project(tmp_path, FIT.format(name="xs"), {"xs": [0.1, 0.2, 0.3]})
    model = plan_experiment(path, "fitted").model
    assert model is not None
    data = {"xs": torch.tensor([0.1, 0.2, 0.3])}
    source = (model.syntax, model.checked_module)
    assert data_object_extents(
        model.syntax, data, entry_name="fit_b", checked_source=source
    ) == {"Item": 3}
    with pytest.raises(CompileError, match="size of 'Row'") as refused:
        data_object_extents(model.syntax, data, checked_source=source)
    # The message shows the bare name, and the position is the library's object.
    (row,) = (
        item
        for item in model.syntax.statements
        if isinstance(item, ObjectDecl) and "lib.a:Row" in item.names
    )
    assert (refused.value.line, refused.value.col) == (row.line, row.col)


def test_a_two_dimensional_datum_sizes_an_imported_object(tmp_path: Path) -> None:
    rows = [[0.1 * column for column in range(4)] for _ in range(10)]
    path = _project(tmp_path, RECORDINGS, {"rs": rows})
    plan = plan_experiment(path, "fitted")
    (run,) = run_experiment(plan, store=store_of(tmp_path))
    assert run.point.hash == plan.points[0].hash


def test_an_object_the_program_reaches_and_no_datum_sizes_is_refused_at_the_clause(
    tmp_path: Path,
) -> None:
    # a two-dimensional datum for a one-dimensional parameter shapes nothing
    path = _project(tmp_path, FIT.format(name="ys"), {"ys": [[0.1, 0.2, 0.3]]})
    with pytest.raises(ExperimentError) as raised:
        run_experiment(plan_experiment(path, "fitted"), store=store_of(tmp_path))
    error = raised.value
    assert error.code == "experiment-data-read"
    assert error.line == 13
    assert "open object 'Item'" in error.message
    assert "lib.a:Row" not in error.message
