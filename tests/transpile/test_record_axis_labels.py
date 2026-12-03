"""A record axis is named on every target by the name it is written with.

A record type is known by its fields, so ``Real[World]`` for
``record World {linguist : Bool, knows : Bool}`` is the type
``Real[{knows : Bool, linguist : Bool}]``. The axis keeps ``World`` as a
display label: the index map, plates, and dimensions are named by it, while
the type and every content hash ignore it. The programs take an object
``In`` rather than ``World``: a program's domain is hashed as written, so
renaming a type its domain names changes the program's hash whatever the
type.
"""

from __future__ import annotations

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.content_hash import ModuleHashes, module_hashes
from quivers.qiec.module import QiecModule
from quivers.qiec.serialization import dumps, loads
from quivers.qiec.types import AxisExtent
from quivers.transpile import index_map, transpile
from quivers.transpile.axis_layout import IndexedAxis, IndexedParameter

SOURCE = """record World {linguist : Bool, knows : Bool}

object In : Real 1
object Out : Real 1

program prior(y : Real[World]) : In -> Out
    let weight : World <- sample Normal(loc=0.0, scale=1.0)
    score fit = sum over w : World. weight[w] * y[w]
    return weight

export prior
"""

IDENTIFIERS: dict[str, tuple[str, ...]] = {
    "pyro": ('pyro.plate("World" ,4)',),
    "numpyro": ('numpyro.plate("World" ,4)',),
    "pymc": ('"World" :np.arange(4)', 'dims=("World" ,)'),
    "gen": ("for m_World in 1:4",),
}
"""Targets that name a plate or dimension, with the identifier each writes."""


def _module(source: str) -> QiecModule:
    module = Compiler(parse(source)).qiec_module
    assert module is not None
    return module


def _parameter(source: str, parameter: str) -> IndexedParameter:
    return next(
        item
        for item in index_map(_module(source)).parameters
        if item.entry == "prior" and item.parameter == parameter
    )


def _axes(source: str, parameter: str) -> list[str]:
    return [axis.name for axis in _parameter(source, parameter).axes]


def _all_hashes(hashes: ModuleHashes) -> tuple[str, dict[tuple[str, str], str]]:
    return hashes.module, {
        (item.kind, item.name): item.hash for item in hashes.declarations
    }


@pytest.mark.parametrize("target", sorted(IDENTIFIERS))
def test_a_record_axis_is_named_by_its_record(target: str) -> None:
    rendered = transpile(parse(SOURCE), target=target).decode()
    for identifier in IDENTIFIERS[target]:
        assert identifier in rendered
    assert "knows_____pmp" not in rendered


def test_the_index_map_names_a_record_axis_and_lists_its_coordinates() -> None:
    assert _parameter(SOURCE, "y").axes == (
        IndexedAxis(
            name="World",
            extent=4,
            coordinates=(
                "{knows = false, linguist = false}",
                "{knows = false, linguist = true}",
                "{knows = true, linguist = false}",
                "{knows = true, linguist = true}",
            ),
            named=True,
        ),
    )


def test_the_label_is_kept_on_the_wire_and_left_out_of_equality() -> None:
    module = _module(SOURCE)
    decoded = loads(dumps(module))
    assert decoded == module
    response = next(
        parameter
        for item in module.computations
        if item.name == "prior"
        for parameter in item.parameters
        if parameter.name == "y"
    )
    shape = tensor_shape(response.type)
    assert shape is not None
    dimension = shape[1][0]
    assert isinstance(dimension, AxisExtent)
    assert dimension.label == "World"
    assert dimension == dimension.with_(label=None)


def test_renaming_the_record_keeps_every_hash_and_renames_the_identifiers() -> None:
    renamed = SOURCE.replace("World", "Belief")
    assert _all_hashes(module_hashes(_module(SOURCE))) == _all_hashes(
        module_hashes(_module(renamed))
    )
    pyro = transpile(parse(renamed), target="pyro").decode()
    assert 'pyro.plate("Belief" ,4)' in pyro
    assert 'pyro.plate("World" ,4)' not in pyro
    assert _axes(renamed, "y") == ["Belief"]


TWO = """record World {linguist : Bool, knows : Bool}
record Belief {knows : Bool, linguist : Bool}

object In : Real 1
object Out : Real 1

program prior(y : Real[World, Belief]) : In -> Out
    let weight : World <- sample Normal(loc=0.0, scale=1.0)
    let trust : Belief <- sample Normal(loc=0.0, scale=1.0)
    score fit = sum over w : World, b : Belief. weight[w] * trust[b] * y[w, b]
    return weight

export prior
"""
"""Two records with one field row: one type, two labels."""


def test_two_equal_records_keep_distinct_deterministic_labels() -> None:
    assert _axes(TWO, "y") == ["World", "Belief"]
    assert _axes(TWO, "y") == _axes(TWO, "y")
    pyro = transpile(parse(TWO), target="pyro").decode()
    assert 'pyro.plate("World" ,4)' in pyro
    assert 'pyro.plate("Belief" ,4)' in pyro
