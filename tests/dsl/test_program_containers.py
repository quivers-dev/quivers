"""A program's containers hold one decoded copy of the program they carry."""

from __future__ import annotations

from quivers.dsl import parse
from quivers.dsl.ast_nodes import Module
from quivers.dsl.modules import interpret, load_source_graph
from quivers.dsl.modules.interpret import FlatProgram

SOURCE = """family Mark : Type
    constructor Dot : Mark

define keep(x : Int) : Int !{} =
    return x
"""


def _flat() -> FlatProgram:
    """The flat program of `SOURCE`.

    Returns
    -------
    FlatProgram
        The interpreted module graph.
    """
    return interpret(load_source_graph(SOURCE, label="keep.qvr"))


def test_a_module_reads_the_same_statements_each_time() -> None:
    module = parse(SOURCE)
    assert module.statements is module.statements
    assert len(module.statements) == 2


def test_a_flat_program_reads_the_same_program_each_time() -> None:
    flat = _flat()
    assert flat.module is flat.module
    assert flat.module.statements is flat.module.statements


def test_reading_a_container_changes_neither_its_value_nor_its_text() -> None:
    read, unread = _flat(), _flat()
    assert read.module.statements
    assert read == unread
    assert hash(read) == hash(unread)
    assert read.model_dump_json() == unread.model_dump_json()
    assert Module.model_validate_json(read.module.model_dump_json()) == unread.module


def test_an_updated_module_reads_its_own_statements() -> None:
    module = parse(SOURCE)
    first = module.statements[:1]
    shorter = module.with_(statements=first)
    assert shorter.statements == first
    assert len(module.statements) == 2
    assert shorter != module
