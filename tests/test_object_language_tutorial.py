"""The object language tutorial shows the `qvr test` report its tests give.

The page ``docs/tutorials/qvr/15-object-languages.qvr.md`` is a literate
module whose tests the documentation gate runs. Its displayed report names
each test by its document line, so a prose edit above a test moves the line;
this test keeps the report in step with the tests the page declares.
"""

from __future__ import annotations

import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PAGE = Path("docs") / "tutorials" / "qvr" / "15-object-languages.qvr.md"
_FENCE = re.compile(r"^```([a-z]*)\n(.*?)^```", re.M | re.S)


def test_the_displayed_report_names_each_test_at_its_line() -> None:
    text = (_REPO_ROOT / _PAGE).read_text("utf-8")
    declared = [
        f"ok    {_PAGE.as_posix()}:{number} test '{match.group(1)}'"
        for number, line in enumerate(text.splitlines(), start=1)
        if (match := re.match(r'^test "([^"]+)"', line))
    ]
    marker = f"qvr test {_PAGE.as_posix()}\n```\n"
    shown = _FENCE.search(text, text.index(marker) + len(marker))
    assert shown is not None
    assert shown.group(2).splitlines() == [
        *declared,
        f"{len(declared)} passed (0 cached), 0 failed, 0 errors, 0 modules failed to load",
    ]
