"""The source emitter writes typed holes back so they re-parse to the same goals."""

from __future__ import annotations

from quivers.dsl import parse
from quivers.dsl.emit import module_to_source
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec.goals import hole_goals, type_hole_names

SOURCE = """\
define scaled(x : Real) : Real !{} =
    let y = ?factor : Real
    return x * y

define project(p : ?P) : ?P !{} =
    return ?todo

?helper(n : Int) : Int
"""


def test_emitted_holes_reparse_to_the_same_goals() -> None:
    emitted = module_to_source(parse(SOURCE))
    assert "let y = (?factor : Real)" in emitted
    assert "define project(p : ?P) : ?P !{} =" in emitted
    assert "define helper(n : Int) : Int !{} =\n    return ?helper" in emitted
    original = lower_qvr_to_qiec(parse(SOURCE))
    again = lower_qvr_to_qiec(parse(emitted))
    assert [goal.render() for goal in hole_goals(again)] == [
        goal.render() for goal in hole_goals(original)
    ]
    assert type_hole_names(again) == type_hole_names(original) == ("P",)
    assert module_to_source(parse(emitted)) == emitted
