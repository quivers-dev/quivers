"""A signature's `family T : Type` item is matched by an enumerated object.

A family item without parameters or indices asks for a type, any type. An
enumerated object is one, the type of its symbols, so it matches the item as
a family does, and generic code over the signature tabulates over it at the
instance. An object that is not a type of values is refused at the match: a
space such as ``Real 3``, and a ``FinSet n`` object, which no computation
reads as a type.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.check import check_file
from quivers.dsl import loads
from quivers.dsl.modules import ModuleError
from quivers.testing.runner import run_module

JOINED = """\
signature Joined
    family Component : FinSet
    define rest() : Real[Component] !{}

module Plain : Joined
    export STATE
    export define rest() : Real[Component] !{} =
        return for k : Component. 1.0

module Count(J : Joined)
    export define total() : Real !{} =
        let r <- J.rest()
        return sum(r)
    export define doubled() : Real !{} =
        return sum(for k : J.Component. 2.0)

module Counted = Count(Plain)

define total() : Real !{} =
    Counted.total()

define doubled() : Real !{} =
    Counted.doubled()

test "the instance counts three states" =
    expect total() == 3.0 exactly
"""

STATES = {
    "an enumerated object": "object Component : {x, y, z}",
    "a variant": "family Component : Type = <x : Unit, y : Unit, z : Unit>",
}

REFUSED = {
    "a FinSet object": "object Component : FinSet 3",
    "a space": "object Component : Real 3",
}

REFUSAL = (
    "module main.Plain does not match signature main.Joined: 'Component' is an "
    "object that is not a type of values; a family item is matched by a type, "
    "such as a family, an index sort, or an enumerated object"
)


@pytest.mark.parametrize("state", STATES.values(), ids=STATES.keys())
def test_a_family_item_is_matched_by_an_enumerated_type(
    tmp_path: Path, state: str
) -> None:
    source = JOINED.replace("STATE", state)
    program = loads(source)
    for entry, expected in (("total", 3.0), ("doubled", 6.0)):
        value = program.run(entry).value
        assert isinstance(value, torch.Tensor)
        assert value.item() == expected
    path = tmp_path / "main.qvr"
    path.write_text(source, encoding="utf-8")
    assert [d for d in check_file(path) if d.severity == "error"] == []
    report = run_module(path, None, roots=(tmp_path,))
    assert report.ok, report.error


@pytest.mark.parametrize("state", REFUSED.values(), ids=REFUSED.keys())
def test_an_object_that_enumerates_nothing_is_no_type(
    tmp_path: Path, state: str
) -> None:
    source = JOINED.replace("STATE", state)
    with pytest.raises(ModuleError) as caught:
        loads(source)
    assert caught.value.code == "signature-mismatch"
    assert caught.value.diagnostic.message == REFUSAL
    path = tmp_path / "main.qvr"
    path.write_text(source, encoding="utf-8")
    (error,) = [d for d in check_file(path) if d.severity == "error"]
    assert (error.code, error.message) == ("signature-mismatch", REFUSAL)
    assert REFUSAL in run_module(path, None, roots=(tmp_path,)).error


def test_an_alphabet_item_still_refuses_a_space() -> None:
    source = (
        "signature Letters\n"
        "    alphabet Symbol\n\n"
        "module Wide : Letters\n"
        "    export object Symbol : Real 3\n"
    )
    with pytest.raises(ModuleError) as caught:
        loads(source)
    assert caught.value.code == "signature-mismatch"
    assert "'Symbol' must enumerate its symbols" in caught.value.diagnostic.message
