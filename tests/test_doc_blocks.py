"""Compile QVR documentation and run tutorials and marked Python examples.

QVR documents
-------------

Every Markdown document under ``docs/`` (and ``README.md``) is compiled as
the modules it contains (`quivers.literate.document_units`). An uppercase
```R fence is a QVR fence too; the root README uses GitHub's R lexer as the
closest available syntax-highlighting fallback for QVR. An HTML comment on
the line before a fence sets the block's *compile mode*:

* ``<!-- compile: false, because REASON -->`` : not code; the block is an
  illustrative fragment (e.g. a bind step shown outside any program body),
  and the marker says why it cannot be a module.
* ``<!-- compile: cumulative -->`` : the block continues the document's
  earlier cumulative blocks. The document's cumulative blocks are one
  module, its tangle. Use when a guide walks the reader through one model
  in incrementally elaborated fragments.
* ``<!-- compile: qiec -->``       : the block is a module of its own,
  lowered through the exact QVR to QIEC route.
* ``<!-- compile: file PATH -->``  : the block is the file ``PATH`` of the
  document's package; the document's file blocks are written below one
  root and each is checked as ``qvr check`` checks a file.
* ``<!-- compile: refused "TEXT" -->`` : the block is a module shown for the
  diagnostic it is refused with; it must be refused, with a message that
  contains ``TEXT``.
* ``<!-- compile: qiec-cumulative -->`` : a cumulative block whose module
  is also lowered through the QIEC route.
* (no marker)                      : ``standalone``: the block is a module of
  its own. In a literate ``.qvr.md`` module an unmarked block is part of
  the document's module instead, and the document's prose references and
  woven experiment results are checked too
  (`quivers.literate.check_document`).

Every unit keeps its blocks on their document lines, so a failure names the
document's line. `test_the_document_gate_covers_every_block` pins that the
units cover exactly the blocks that the per-block gate compiled. The
```` ```qvr example ```` fences of a literate document are tests of its
module, and `test_literate_document_examples_pass` runs them.

Python blocks
-------------

Each fenced ```python block under ``docs/tutorials/`` is executed in
order, with per-file shared state: every block sees the namespace
built by the previous blocks in the same file (matching the way a
reader copies the chapter into a REPL). A page's blocks are thus one
test, `test_python_doc_page`, so they run in one process under any
pytest-xdist distribution. Outside tutorials, an explicit
``<!-- python: run -->`` marker opts an example into the same execution.
The block's mode is chosen by
the same HTML-comment surface, scoped to a separate marker so QVR and
Python markers don't collide:

* ``<!-- python: skip -->`` : not a test case. Use for blocks that
  reference on-disk files (``open("foo.qvr")``), shell commands, or
  illustrative fragments that aren't meant to run.
* ``<!-- python: run -->`` : run in any documentation page.
* (no marker) : run in tutorials; elsewhere remain illustrative.

Run with the rest of the suite::

    pytest tests/test_doc_blocks.py

CI gates the doc surface on this file: a release-blocking failure here
means a published example doesn't compile or doesn't run.
"""

from __future__ import annotations

import re
import subprocess
import traceback
from pathlib import Path

import pytest

from quivers.dsl.literate import is_literate_path
from quivers.dsl.literate.blocks import marker_before, scan_blocks
from quivers.literate import DocumentUnit, check_document, compile_unit, document_units
from quivers.testing import run_module

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DOC_ROOTS = (_REPO_ROOT / "docs", _REPO_ROOT / "README.md")
_TUTORIAL_ROOT = _REPO_ROOT / "docs" / "tutorials"

_QVR_FENCE_RE = re.compile(r"^([ \t]*)```(?:qvr|R)\n(.*?)^\1```", re.M | re.S)
_PY_FENCE_RE = re.compile(r"^([ \t]*)```python\n(.*?)^\1```", re.M | re.S)
_QVR_INCLUDE_RE = re.compile(r'--8<-- "(docs/examples/[a-zA-Z0-9_/-]+\.qvr)"')


def _dedent_fence_body(indent: str, body: str) -> str:
    """Strip ``indent`` from the start of every line in ``body``.

    Material-for-MkDocs requires fenced blocks inside ``=== "..."`` tabs
    to be indented (typically by four spaces). The fence regex captures
    that indent so we can strip it before compiling.
    """
    if not indent:
        return body
    out_lines: list[str] = []
    for line in body.splitlines(keepends=True):
        if line.startswith(indent):
            out_lines.append(line[len(indent) :])
        elif line.strip() == "":
            out_lines.append(line)
        else:
            # A line shorter than ``indent`` that isn't blank: leave it
            # alone so the compiler reports an accurate column.
            out_lines.append(line)
    return "".join(out_lines)


_PY_MARKER_RE = re.compile(r"<!--\s*python:\s*(skip|run)\s*-->")


def _qvr_marker_before(text: str, fence_start: int) -> str:
    """Return the compile-mode marker on the line preceding ``fence_start``."""
    return marker_before(text, fence_start) or "standalone"


def _py_marker_before(text: str, fence_start: int, *, default: str = "run") -> str:
    line_start = text.rfind("\n", 0, fence_start - 1)
    prev_line = text[line_start + 1 : fence_start].strip()
    m = _PY_MARKER_RE.search(prev_line)
    return m.group(1) if m else default


def _iter_md_files() -> list[Path]:
    """The Markdown files the documentation is made of.

    These are the Markdown files git tracks under each documentation root,
    so a file the repository does not hold, such as an operating system's
    sidecar beside a doc page or an editor's backup, is never collected.

    Returns
    -------
    list[Path]
        The files, root by root, each root's in path order.

    Raises
    ------
    subprocess.CalledProcessError
        If the repository root is not a git work tree.
    """
    files: list[Path] = []
    for root in _DOC_ROOTS:
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--", str(root.relative_to(_REPO_ROOT))],
            cwd=_REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        files.extend(
            sorted(
                _REPO_ROOT / name for name in listed.split("\0") if name.endswith(".md")
            )
        )
    return files


def _collect_qvr_blocks() -> list[tuple[str, int, str, str]]:
    out: list[tuple[str, int, str, str]] = []
    for md in _iter_md_files():
        text = md.read_text()
        rel = str(md.relative_to(_REPO_ROOT))
        cumulative_prefix = ""
        for idx, m in enumerate(_QVR_FENCE_RE.finditer(text)):
            indent, body = m.group(1), m.group(2)
            body = _dedent_fence_body(indent, body)
            mode = _qvr_marker_before(text, m.start())
            if mode == "false":
                continue
            include = _QVR_INCLUDE_RE.fullmatch(body.strip())
            if include is not None:
                body = (_REPO_ROOT / include[1]).read_text(encoding="utf-8")
            if mode in ("cumulative", "qiec-cumulative"):
                source = cumulative_prefix + body
                cumulative_prefix = source + "\n"
            else:
                source = body
            out.append((rel, idx, mode, source))
    return out


def _collect_py_blocks() -> list[tuple[str, int, str, str]]:
    """Collect tutorial blocks and explicitly runnable examples on other pages."""
    out: list[tuple[str, int, str, str]] = []
    for md in _iter_md_files():
        text = md.read_text()
        rel = str(md.relative_to(_REPO_ROOT))
        default = "run" if md.is_relative_to(_TUTORIAL_ROOT) else "skip"
        for idx, m in enumerate(_PY_FENCE_RE.finditer(text)):
            indent, body = m.group(1), m.group(2)
            body = _dedent_fence_body(indent, body)
            mode = _py_marker_before(text, m.start(), default=default)
            if mode == "skip":
                continue
            out.append((rel, idx, mode, body))
    return out


def _per_block_gate_lines() -> set[tuple[str, int]]:
    """The fence lines the per-block gate compiled: every block not marked false."""
    lines: set[tuple[str, int]] = set()
    for md in _iter_md_files():
        text = md.read_text()
        rel = str(md.relative_to(_REPO_ROOT))
        for m in _QVR_FENCE_RE.finditer(text):
            if _qvr_marker_before(text, m.start()) != "false":
                lines.add((rel, text.count("\n", 0, m.start()) + 1))
    return lines


_UNITS = [
    (str(md.relative_to(_REPO_ROOT)), unit)
    for md in _iter_md_files()
    for unit in document_units(md)
]
_LITERATE = [md for md in _iter_md_files() if is_literate_path(md)]
# Every compiled block on its own, with its compile mode: the emitter's
# round-trip suite (tests/test_emit_roundtrip.py) reads these sources.
_QVR_BLOCKS = _collect_qvr_blocks()
_PY_BLOCKS = _collect_py_blocks()


@pytest.mark.parametrize(
    ("path", "unit"),
    _UNITS,
    ids=[f"{path}:{unit.line}:{'+'.join(unit.routes)}" for path, unit in _UNITS],
)
def test_document_module_compiles(path: str, unit: DocumentUnit) -> None:
    del path  # carried only for readable test ids
    compile_unit(unit)


def test_the_document_gate_covers_every_block() -> None:
    covered = {(path, line) for path, unit in _UNITS for line in unit.blocks}
    assert covered == _per_block_gate_lines()
    assert len(covered) > 250


def test_every_fragment_states_why_it_is_not_a_module() -> None:
    """A ``compile: false`` block says why it is not a module, so a reviewer
    can accept the reason or make the block compile."""
    unexplained = [
        f"{md.relative_to(_REPO_ROOT)}:{block.line}"
        for md in _iter_md_files()
        for block in scan_blocks(md.read_text(), literate=is_literate_path(md))
        if block.mode == "false" and not block.reason
    ]
    assert not unexplained, "compile: false without a reason:\n" + "\n".join(
        unexplained
    )


@pytest.mark.parametrize(
    "document",
    _LITERATE,
    ids=[str(md.relative_to(_REPO_ROOT)) for md in _LITERATE],
)
def test_literate_document_examples_pass(document: Path) -> None:
    """Every example fence of a literate document passes as a test of its
    module."""
    report = run_module(document)
    assert not report.error, report.error
    failures = [
        f"{document.relative_to(_REPO_ROOT)}:{result.line}: {result.message}"
        for result in report.results
        if result.status != "passed"
    ]
    assert not failures, "\n".join(failures)


def test_literate_documents_check() -> None:
    """Every literate document's prose references resolve and its woven
    results are current."""
    problems = [
        problem.render()
        for document in _LITERATE
        for problem in check_document(document)
    ]
    assert not problems, "\n".join(problems)


def _python_pages() -> dict[str, list[tuple[int, str]]]:
    """Group the collected Python blocks by page, in page order.

    Returns
    -------
    dict[str, list[tuple[int, str]]]
        Each page's blocks, as their index and source.
    """
    pages: dict[str, list[tuple[int, str]]] = {}
    for path, index, _, source in _PY_BLOCKS:
        pages.setdefault(path, []).append((index, source))
    return pages


def run_python_page(path: str, blocks: list[tuple[int, str]]) -> list[str]:
    """Run a page's Python blocks in order, in the page's one namespace.

    A block reads what the blocks before it define, so a page is run as a
    whole. After a failing block the rest run in a fresh namespace, so one
    failure is reported where it happens rather than in every later block
    that would read its names.

    Parameters
    ----------
    path : str
        The page, relative to the repository root.
    blocks : list[tuple[int, str]]
        The page's blocks, as their index and source, in page order.

    Returns
    -------
    list[str]
        Each failing block, as ``PATH:pyblkINDEX`` and its traceback.
    """
    failures: list[str] = []
    namespace: dict[str, object] = {"__name__": "__doc_block__"}
    for index, source in blocks:
        try:
            exec(compile(source, f"{path}:pyblk{index}", "exec"), namespace)
        except Exception:
            failures.append(f"{path}:pyblk{index}\n{traceback.format_exc()}")
            namespace = {"__name__": "__doc_block__"}
    return failures


_PY_PAGES = _python_pages()


@pytest.mark.parametrize(
    ("path", "blocks"), list(_PY_PAGES.items()), ids=list(_PY_PAGES)
)
def test_python_doc_page(path: str, blocks: list[tuple[int, str]]) -> None:
    failures = run_python_page(path, blocks)
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize(
    ("document", "heading", "fixture"),
    (
        (
            "docs/reference/qvr/generated-computations.md",
            "## Typed score bindings",
            "docs/examples/qiec/typed-score-bindings.qvr",
        ),
        (
            "docs/api/qiec/effects.md",
            "### Bounded weighted totals in QVR",
            "docs/examples/qiec/bounded-weighted-total.qvr",
        ),
    ),
)
def test_displayed_qiec_fragment_occurs_in_its_runnable_fixture(
    document: str, heading: str, fixture: str
) -> None:
    text = (_REPO_ROOT / document).read_text(encoding="utf-8")
    _, marker, section = text.partition(heading + "\n")
    assert marker
    fence = _QVR_FENCE_RE.search(section)
    assert fence is not None
    excerpt = _dedent_fence_body(*fence.groups())
    assert excerpt in (_REPO_ROOT / fixture).read_text(encoding="utf-8")
