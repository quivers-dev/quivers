"""Binding labeled data to tensors indexed by finite types."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch
import xarray as xr

from quivers.dsl import Compiler, parse
from quivers.incremental import ArtifactStore, FitCache
from quivers.modeling import Model, VariationalMethod
from quivers.qiec import (
    AxisDataError,
    ExecutionFailure,
    ModuleDeclarations,
    align_value,
    invoke_entry,
)

SOURCE = """index Subject = Ann | Bo | Cy
index Item = I1 | I2
record World {linguist : Bool, knows : Bool}

define predict(ability : Real[Subject], difficulty : Real[Item]) : Real[Subject, Item] !{} =
    return for s : Subject, i : Item. ability[s] - difficulty[i]

define weigh(t : Real[World]) : Real !{} =
    return t[{knows = true, linguist = false}]

object Out : Real 1

program irt(y : Real[Subject, Item]) : Subject -> Out
    let ability : Subject <- sample Normal(loc=0.0, scale=1.0)
    let difficulty : Item <- sample Normal(loc=0.0, scale=1.0)
    let eta <- predict(ability, difficulty)
    score fit = sum over s : Subject, i : Item. eta[s, i] * y[s, i]
    return ability

export irt
"""

CELLS = {
    ("Ann", "I1"): 1.0,
    ("Ann", "I2"): 2.0,
    ("Bo", "I1"): 3.0,
    ("Bo", "I2"): 4.0,
    ("Cy", "I1"): 5.0,
    ("Cy", "I2"): 6.0,
}
"""Each cell's value; the canonical layout is Item-major, as Item < Subject."""

CANONICAL = ((1.0, 3.0, 5.0), (2.0, 4.0, 6.0))


@pytest.fixture(scope="module")
def module():
    return Compiler(parse(SOURCE)).qiec_module


def _y_type(module):
    entry = next(item for item in module.entries if item.name == "irt")
    return entry.parameters[0].type


def _columns(order: list[tuple[str, str]]) -> dict[str, object]:
    return {
        "columns": {
            "Subject": [subject for subject, _ in order],
            "Item": [item for _, item in order],
            "value": [CELLS[cell] for cell in order],
        }
    }


ROW_ORDERS = [
    sorted(CELLS),
    sorted(CELLS, reverse=True),
    sorted(CELLS, key=lambda cell: (cell[1], cell[0])),
    [
        ("Cy", "I2"),
        ("Ann", "I1"),
        ("Bo", "I2"),
        ("Cy", "I1"),
        ("Ann", "I2"),
        ("Bo", "I1"),
    ],
]


@pytest.mark.parametrize("order", ROW_ORDERS)
def test_columnar_rows_in_any_order_align_to_the_canonical_layout(
    module, order
) -> None:
    aligned = align_value(
        _columns(order), _y_type(module), ModuleDeclarations(module), name="y"
    )
    assert aligned == CANONICAL


def test_arrays_tables_and_their_dictionary_forms_align_alike(module) -> None:
    declarations = ModuleDeclarations(module)
    y = _y_type(module)
    array = xr.DataArray(
        [[2.0, 1.0], [6.0, 5.0], [4.0, 3.0]],
        dims=("Subject", "Item"),
        coords={"Subject": ["Ann", "Cy", "Bo"], "Item": ["I2", "I1"]},
    )
    assert align_value(array, y, declarations, name="y") == CANONICAL
    assert align_value(array.to_dict(), y, declarations, name="y") == CANONICAL
    frame = pd.DataFrame(_columns(ROW_ORDERS[3])["columns"])
    assert align_value(frame, y, declarations, name="y") == CANONICAL


def test_a_labeled_tensor_aligns_as_a_tensor_that_keeps_its_gradient(module) -> None:
    y = _y_type(module)
    data = torch.tensor([[2.0, 1.0], [6.0, 5.0], [4.0, 3.0]], requires_grad=True)
    labeled = {
        "dims": ["Subject", "Item"],
        "coords": {"Subject": ["Ann", "Cy", "Bo"], "Item": ["I2", "I1"]},
        "data": data,
    }
    aligned = align_value(labeled, y, ModuleDeclarations(module), name="y")
    assert isinstance(aligned, torch.Tensor)
    assert aligned.tolist() == [list(row) for row in CANONICAL]
    # each given entry reaches the cell it labels, once
    (aligned * torch.arange(6.0).reshape(2, 3)).sum().backward()
    assert data.grad is not None
    assert data.grad.tolist() == [[3.0, 0.0], [5.0, 2.0], [4.0, 1.0]]


def test_a_record_axis_reads_one_column_per_field(module) -> None:
    computation = next(item for item in module.computations if item.name == "weigh")
    world = computation.parameters[0].type
    table = {
        "columns": {
            "linguist": [True, False, True, False],
            "knows": [True, True, False, False],
            "value": [11.0, 1.0, 10.0, 0.0],
        }
    }
    assert align_value(table, world, ModuleDeclarations(module), name="t") == (
        0.0,
        10.0,
        1.0,
        11.0,
    )


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (_columns(sorted(CELLS)[1:]), "missing the cell Item = I1, Subject = Ann"),
        (
            {
                "dims": ["Subject", "Item"],
                "coords": {"Subject": ["Ann", "Bo"], "Item": ["I1", "I2"]},
                "data": [[1.0, 2.0], [3.0, 4.0]],
            },
            "axis Subject is missing coordinate 'Cy'",
        ),
        (
            {
                "dims": ["Subject", "Item"],
                "coords": {"Subject": ["Ann", "Bo", "Dee"], "Item": ["I1", "I2"]},
                "data": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            },
            "axis Subject has no coordinate 'Dee'",
        ),
        (
            {
                "dims": ["Subject", "Item"],
                "coords": {"Subject": ["Ann", "Ann", "Cy"], "Item": ["I1", "I2"]},
                "data": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            },
            "states coordinate 'Ann' twice",
        ),
        (
            _columns([*sorted(CELLS), ("Ann", "I1")]),
            "states the cell Item = I1, Subject = Ann twice",
        ),
        (
            {
                "dims": ["Person", "Item"],
                "coords": {"Person": ["Ann", "Bo", "Cy"], "Item": ["I1", "I2"]},
                "data": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            },
            "dimensions \\[Person, Item\\] are not the axes \\[Item, Subject\\]",
        ),
        (((1.0, 3.0, 5.0), (2.0, 4.0, 6.0)), "never by position"),
    ],
)
def test_misaligned_data_is_refused_with_the_coordinate_named(
    module, value, message
) -> None:
    with pytest.raises(AxisDataError, match=message):
        align_value(value, _y_type(module), ModuleDeclarations(module), name="y")


def test_permuted_rows_give_identical_runs_and_an_identical_data_hash(
    module, tmp_path: Path
) -> None:
    cache = FitCache(ArtifactStore(tmp_path / "cache"))
    values = []
    keys = []
    for order in ROW_ORDERS:
        data = {"y": _columns(order)}
        values.append(invoke_entry(module, "irt", data=data, seed=7).value)
        keys.append(cache.run_key(module, "irt", data=data, seed=7))
    for value in values[1:]:
        assert torch.equal(value, values[0])
    assert len({key.digest() for key in keys}) == 1
    assert len({key.data for key in keys}) == 1


def test_a_run_with_a_missing_coordinate_fails_naming_it(module) -> None:
    with pytest.raises(
        ExecutionFailure, match="missing the cell Item = I2, Subject = Cy"
    ):
        invoke_entry(module, "irt", data={"y": _columns(sorted(CELLS)[:-1])}, seed=7)


def test_permuted_rows_key_and_bind_a_model_alike(tmp_path: Path) -> None:
    cache = FitCache(ArtifactStore(tmp_path / "fits"))
    model = Model(SOURCE, entry="irt")
    keys = {
        cache.fit_key(
            model,
            {"y": _columns(order)},
            method=VariationalMethod(num_steps=1, seed=3),
        ).digest()
        for order in ROW_ORDERS
    }
    assert len(keys) == 1
    aligned = model.aligned_data({"y": _columns(ROW_ORDERS[3])})
    assert torch.equal(aligned["y"], torch.tensor(CANONICAL, dtype=torch.float64))
    with pytest.raises(AxisDataError, match="missing the cell"):
        model.aligned_data({"y": _columns(sorted(CELLS)[1:])})
