"""The refusal writer changes recorded text only, never the refusing cells."""

from __future__ import annotations

import pytest

from tests.evidence.pin import refusal_record

RECORDED = {"a/Q1": "old one", "b/Q2": "old two"}
"""Two recorded refusals."""


def _diagnose(row: str, column: str) -> str | None:
    return f"new {row} {column}"


def test_the_writer_records_the_current_text_of_the_recorded_cells() -> None:
    assert refusal_record(["b/Q2", "a/Q1"], RECORDED, _diagnose) == {
        "a/Q1": "new a Q1",
        "b/Q2": "new b Q2",
    }


@pytest.mark.parametrize(
    ("refusing", "named"),
    [
        (["a/Q1", "b/Q2", "c/Q3"], "added ['c/Q3']"),
        (["a/Q1"], "dropped ['b/Q2']"),
        (["a/Q1", "c/Q3"], "added ['c/Q3'], dropped ['b/Q2']"),
    ],
)
def test_the_writer_refuses_a_run_that_adds_or_drops_a_refusing_cell(
    refusing: list[str], named: str
) -> None:
    with pytest.raises(SystemExit, match=named.replace("[", r"\[").replace("]", r"\]")):
        refusal_record(refusing, RECORDED, _diagnose)


def test_the_writer_refuses_a_recorded_cell_that_answers() -> None:
    def answers_b(row: str, column: str) -> str | None:
        return None if row == "b" else _diagnose(row, column)

    with pytest.raises(SystemExit, match="b/Q2 no longer refuses"):
        refusal_record(["a/Q1", "b/Q2"], RECORDED, answers_b)
