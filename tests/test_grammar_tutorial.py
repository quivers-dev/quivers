"""The grammar composition tutorial's package is the one on disk, and its
tests pass.

The page ``docs/tutorials/qvr/16-grammar-composition.md`` shows the modules
of the package ``fragment`` as ``<!-- compile: file PATH -->`` blocks, which
the documentation gate checks as one package; its Python block loads the
same modules from the package at ``docs/tutorials/qvr/source/grammar``,
whose manifest the page also shows. These tests keep the page and the
package identical and run the package's tests, which state the derivation
counts the page reports.
"""

from __future__ import annotations

import re
from pathlib import Path

from quivers.dsl.literate.blocks import scan_blocks
from quivers.testing.runner import run_paths

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PAGE = _REPO_ROOT / "docs" / "tutorials" / "qvr" / "16-grammar-composition.md"
_SOURCE = _REPO_ROOT / "docs" / "tutorials" / "qvr" / "source" / "grammar"
_FENCE = re.compile(r"^```([a-z]*)\n(.*?)^```", re.M | re.S)


def _file_blocks() -> dict[str, str]:
    """The page's package files, each the body of the block that is it."""
    text = _PAGE.read_text("utf-8")
    return {
        block.path: block.body
        for block in scan_blocks(text, literate=False)
        if block.mode == "file"
    }


def test_the_page_shows_every_module_of_the_package_as_it_is_on_disk() -> None:
    shown = _file_blocks()
    on_disk = {
        str(path.relative_to(_SOURCE)): path.read_text("utf-8")
        for path in sorted((_SOURCE / "fragment").glob("*.qvr"))
    }
    assert sorted(shown) == sorted(on_disk)
    for name, body in shown.items():
        assert body == on_disk[name], name
    (manifest,) = (
        match.group(2)
        for match in _FENCE.finditer(_PAGE.read_text("utf-8"))
        if match.group(1) == "toml"
    )
    assert manifest == (_SOURCE / "qvr.toml").read_text("utf-8")


def test_the_package_tests_pass_with_the_output_the_page_shows() -> None:
    report = run_paths([_SOURCE / "fragment" / "grammar.qvr"], cache=None)
    counts = report.counts()
    assert counts["modules_failed"] == 0, report.modules
    assert counts["failed"] == 0 and counts["error"] == 0, report.modules
    assert counts["passed"] == len(
        re.findall(r"^test ", _file_blocks()["fragment/grammar.qvr"], re.M)
    )
    text = _PAGE.read_text("utf-8")
    marker = "qvr test fragment/grammar.qvr\n```\n"
    shown = _FENCE.search(text, text.index(marker) + len(marker))
    assert shown is not None
    source = _file_blocks()["fragment/grammar.qvr"]
    declared = [
        f"ok    fragment/grammar.qvr:{number} test '{match.group(1)}'"
        for number, line in enumerate(source.splitlines(), start=1)
        if (match := re.match(r'^test "([^"]+)"', line))
    ]
    assert shown.group(2).splitlines() == [
        *declared,
        f"{counts['passed']} passed (0 cached), 0 failed, 0 errors, "
        "0 modules failed to load",
    ]
