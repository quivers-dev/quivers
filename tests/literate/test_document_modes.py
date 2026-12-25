"""The package, refusal, and fragment-reason modes of documentation blocks."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl.literate.blocks import scan_blocks
from quivers.literate import DocumentError, compile_unit, document_units

_SIGS = """<!-- compile: file sigs.qvr -->
```qvr
export signature WorldModel
    define weight(n : Int) : Real !{}

hole Worlds : WorldModel
```
"""

_CLIENT = """<!-- compile: file client.qvr -->
```qvr
import sigs
import Worlds

export define score(n : Int) : Real !{} =
    let w <- Worlds.weight(n)
    return w * 2.0
```
"""


def _filler(body: str) -> str:
    return f"""<!-- compile: file worlds/flat.qvr -->
```qvr
{body}```

<!-- compile: file run.qvr -->
```qvr
import client
link Worlds = worlds.flat

define run(n : Int) : Real !{{}} =
    let s <- client.score(n)
    return s
```
"""


def _units(tmp_path: Path, text: str):
    document = tmp_path / "page.md"
    document.write_text(text, encoding="utf-8")
    return document_units(document)


def test_file_blocks_are_one_package_checked_file_by_file(tmp_path: Path) -> None:
    text = (
        _SIGS
        + "\n"
        + _CLIENT
        + "\n"
        + _filler("export define weight(n : Int) : Real !{} =\n    return 1.0\n")
    )
    (unit,) = _units(tmp_path, text)
    assert unit.routes == ("package",)
    assert [file.path for file in unit.files] == [
        "sigs.qvr",
        "client.qvr",
        "worlds/flat.qvr",
        "run.qvr",
    ]
    compile_unit(unit)


def test_a_filler_that_misses_an_item_of_the_hole_is_refused(tmp_path: Path) -> None:
    text = (
        _SIGS
        + "\n"
        + _CLIENT
        + "\n"
        + _filler("export define other(n : Int) : Real !{} =\n    return 1.0\n")
    )
    (unit,) = _units(tmp_path, text)
    with pytest.raises(DocumentError, match="weight"):
        compile_unit(unit)


def test_two_file_blocks_of_one_path_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sigs.qvr"):
        _units(tmp_path, _SIGS + "\n" + _SIGS)


_LOOP = """deduction Loop : Term -> Term [start=B]
    atoms A, B
    rule ab : A |- B
    rule ba : B |- A
"""

_FINE = """define one() : Int !{} =
    return 1
"""


def test_a_refused_block_must_be_refused_with_its_text(tmp_path: Path) -> None:
    (unit,) = _units(
        tmp_path, f'<!-- compile: refused "form a cycle" -->\n```qvr\n{_LOOP}```\n'
    )
    assert unit.routes == ("refused",)
    compile_unit(unit)


def test_a_refused_block_refused_for_another_reason_fails(tmp_path: Path) -> None:
    (unit,) = _units(
        tmp_path, f'<!-- compile: refused "no such text" -->\n```qvr\n{_LOOP}```\n'
    )
    with pytest.raises(DocumentError, match="does not contain"):
        compile_unit(unit)


def test_a_refused_block_that_compiles_fails(tmp_path: Path) -> None:
    (unit,) = _units(
        tmp_path, f'<!-- compile: refused "form a cycle" -->\n```qvr\n{_FINE}```\n'
    )
    with pytest.raises(DocumentError, match="compiles"):
        compile_unit(unit)


def test_a_fragment_marker_carries_its_reason() -> None:
    text = (
        "<!-- compile: false, because a lone bind step needs a program body -->\n"
        "```qvr\nlet x <- sample Normal(loc=0.0, scale=1.0)\n```\n\n"
        "<!-- compile: false -->\n```qvr\nx\n```\n"
    )
    first, second = scan_blocks(text, literate=False)
    assert (first.mode, first.reason) == (
        "false",
        "a lone bind step needs a program body",
    )
    assert (second.mode, second.reason) == ("false", "")


def test_a_package_file_whose_body_does_not_check_is_refused(tmp_path: Path) -> None:
    text = (
        "<!-- compile: file lib.qvr -->\n```qvr\n"
        "export define half(x : Real) : Real !{} =\n    return 0.5 * x\n```\n\n"
        "<!-- compile: file main.qvr -->\n```qvr\nimport lib\n\n"
        "export define run(x : Real) : Bool !{} =\n    lib.half(x)\n```\n"
    )
    (unit,) = _units(tmp_path, text)
    with pytest.raises(DocumentError, match=r"main\.qvr\]:1[12]:"):
        compile_unit(unit)


@pytest.mark.parametrize("mode", ["qiec", "qiec-cumulative", "file loop.qvr"])
def test_a_document_refuses_a_cycle_in_a_statement(tmp_path: Path, mode: str) -> None:
    """Even a valid QIEC computation cannot excuse an invalid deduction."""
    (unit,) = _units(
        tmp_path, f"<!-- compile: {mode} -->\n```qvr\n{_LOOP}\n{_FINE}```\n"
    )
    with pytest.raises(DocumentError, match="form a cycle"):
        compile_unit(unit)
