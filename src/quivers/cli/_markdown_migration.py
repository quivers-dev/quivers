"""Migrate the fenced QVR blocks of Markdown and literate ``.qvr.md`` files.

A fenced block opens with a line of three backticks and ``qvr`` (or ``R``,
the closest lexer GitHub offers, which the root README uses for QVR), possibly
indented inside a tabbed section, and closes with three backticks at the same
indentation. An HTML comment on the line before the opening fence sets the
block's compile mode, the vocabulary the documentation tests use:

* ``<!-- compile: false -->``: an illustrative fragment. It is migrated on
  its own when it parses, and listed for review whether or not it does.
* ``<!-- compile: cumulative -->`` and ``<!-- compile: qiec-cumulative -->``:
  the block continues every earlier cumulative block of the file. It is
  migrated as part of that accumulated source, so a rewrite that reads a
  declaration from an earlier block sees it.
* ``<!-- compile: qiec -->``, ``<!-- compile: standalone -->``, or no marker:
  a complete file on its own.

In a literate ``.qvr.md`` module every unmarked block is part of the tangled
module, so it is migrated cumulatively. A block whose body is a single
``--8<-- "docs/examples/....qvr"`` include is left alone; the included file is
migrated as a ``.qvr`` file.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import didactic.api as dx

from quivers.cli.migrations import MigrationError
from quivers.cli.migrations._grammar import HistoricalGrammarUnavailable


FENCE = re.compile(r"^([ \t]*)```(?:qvr|R)\n(.*?)^\1```", re.M | re.S)
"""A fenced QVR block: its indentation and its body."""

MARKER = re.compile(
    r"<!--\s*compile:\s*(false|standalone|cumulative|qiec|qiec-cumulative)\s*-->"
)
"""The compile-mode marker on the line before a fence."""

INCLUDE = re.compile(r'--8<-- "(docs/examples/[a-zA-Z0-9_/-]+\.qvr)"')
"""A block whose whole body includes a corpus file."""

Mode = Literal["false", "standalone", "cumulative", "qiec", "qiec-cumulative"]
Status = Literal["migrated", "unchanged", "included", "review"]
_CUMULATIVE: frozenset[str] = frozenset({"cumulative", "qiec-cumulative"})


class FencedBlock(dx.Model):
    """One fenced QVR block of a Markdown file.

    Parameters
    ----------
    line : int
        The 1-based line of the opening fence.
    mode : str
        The block's compile mode.
    indent : str
        The fence's indentation, stripped from every body line.
    start : int
        The character offset of the body in the file.
    end : int
        The character offset one past the body.
    body : str
        The body with the indentation removed.
    include : str
        The included corpus path, or empty.
    """

    line: int
    mode: Mode
    indent: str
    start: int
    end: int
    body: str
    include: str = ""


class BlockOutcome(dx.Model):
    """What migration did to one block.

    Parameters
    ----------
    line : int
        The 1-based line of the opening fence.
    mode : str
        The block's compile mode.
    status : str
        ``"migrated"``, ``"unchanged"``, ``"included"``, or ``"review"``
        for a ``compile: false`` fragment.
    detail : str
        For a fragment, whether it migrated and why not.
    """

    line: int
    mode: Mode
    status: Status
    detail: str = ""


class MarkdownMigration(dx.Model):
    """A migrated Markdown file.

    Parameters
    ----------
    text : str
        The complete migrated file.
    outcomes : tuple[BlockOutcome, ...]
        One outcome per fenced QVR block, in document order.
    """

    text: str
    outcomes: tuple[BlockOutcome, ...]


def _dedent(indent: str, body: str) -> str:
    if not indent:
        return body
    return "".join(
        line[len(indent) :] if line.startswith(indent) else line
        for line in body.splitlines(keepends=True)
    )


def _indent(indent: str, body: str) -> str:
    if not indent:
        return body
    return "".join(
        indent + line if line.strip() else line
        for line in body.splitlines(keepends=True)
    )


def _marker_before(text: str, fence_start: int) -> Mode | None:
    line_start = text.rfind("\n", 0, max(fence_start - 1, 0))
    previous = text[line_start + 1 : fence_start].strip()
    match = MARKER.search(previous)
    if match is None:
        return None
    mode = match.group(1)
    for candidate in ("false", "standalone", "cumulative", "qiec", "qiec-cumulative"):
        if mode == candidate:
            return candidate
    raise MigrationError(f"unknown compile mode {mode!r}")


def scan_blocks(text: str, *, literate: bool) -> tuple[FencedBlock, ...]:
    """Find the fenced QVR blocks of a Markdown file.

    Parameters
    ----------
    text : str
        The file.
    literate : bool
        Whether the file is a literate ``.qvr.md`` module, whose unmarked
        blocks tangle into one module.

    Returns
    -------
    tuple[FencedBlock, ...]
        The blocks in document order.
    """
    blocks: list[FencedBlock] = []
    for match in FENCE.finditer(text):
        indent, raw = match.group(1), match.group(2)
        marker = _marker_before(text, match.start())
        mode: Mode = marker or ("cumulative" if literate else "standalone")
        body = _dedent(indent, raw)
        include = INCLUDE.fullmatch(body.strip())
        blocks.append(
            FencedBlock(
                line=text.count("\n", 0, match.start()) + 1,
                mode=mode,
                indent=indent,
                start=match.start(2),
                end=match.end(2),
                body=body,
                include="" if include is None else include.group(1),
            )
        )
    return tuple(blocks)


def _included_source(path: Path, include: str) -> str:
    for parent in path.resolve().parents:
        candidate = parent / include
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    raise MigrationError(f"included file {include!r} is not found above {path}")


def _run(migrate: Callable[[bytes], bytes], source: str) -> str:
    return migrate(source.encode("utf-8")).decode("utf-8")


def migrate_markdown(
    text: str,
    migrate: Callable[[bytes], bytes],
    *,
    path: Path,
    literate: bool,
) -> MarkdownMigration:
    """Migrate every fenced QVR block of a Markdown file.

    Parameters
    ----------
    text : str
        The file.
    migrate : Callable[[bytes], bytes]
        The composed migration of complete ``.qvr`` sources.
    path : Path
        The file's path, to resolve included corpus files.
    literate : bool
        Whether the file is a literate ``.qvr.md`` module.

    Returns
    -------
    MarkdownMigration
        The migrated text and one outcome per block.

    Raises
    ------
    MigrationError
        If a block that is not a ``compile: false`` fragment does not
        migrate, or if a cumulative block's migration changes the source
        of an earlier block, so that the blocks cannot be separated again.
    """
    blocks = scan_blocks(text, literate=literate)
    rewritten: dict[int, str] = {}
    outcomes: list[BlockOutcome] = []
    accumulated = ""
    migrated_prefix = ""
    for index, block in enumerate(blocks):
        if block.include and block.mode not in _CUMULATIVE:
            outcomes.append(
                BlockOutcome(line=block.line, mode=block.mode, status="included")
            )
            continue
        source = _included_source(path, block.include) if block.include else block.body
        if block.mode in _CUMULATIVE:
            combined = accumulated + source
            try:
                output = _run(migrate, combined)
            except (MigrationError, HistoricalGrammarUnavailable) as error:
                raise MigrationError(
                    f"cumulative block at line {block.line}: {error}"
                ) from error
            if not output.startswith(migrated_prefix):
                raise MigrationError(
                    f"cumulative block at line {block.line}: migrating it changes "
                    "an earlier block of the same file, so the blocks cannot be "
                    "separated; merge them or mark them standalone"
                )
            migrated = output[len(migrated_prefix) :]
            accumulated = combined + "\n"
            migrated_prefix = output + "\n"
        elif block.mode == "false":
            try:
                migrated = _run(migrate, source)
            except (MigrationError, HistoricalGrammarUnavailable) as error:
                outcomes.append(
                    BlockOutcome(
                        line=block.line,
                        mode=block.mode,
                        status="review",
                        detail=f"fragment not migrated: {error}",
                    )
                )
                continue
            outcomes.append(
                BlockOutcome(
                    line=block.line,
                    mode=block.mode,
                    status="review",
                    detail="fragment migrated"
                    if migrated != source
                    else "fragment unchanged",
                )
            )
            if migrated != source and not block.include:
                rewritten[index] = migrated
            continue
        else:
            try:
                migrated = _run(migrate, source)
            except (MigrationError, HistoricalGrammarUnavailable) as error:
                raise MigrationError(f"block at line {block.line}: {error}") from error
        if block.include:
            outcomes.append(
                BlockOutcome(line=block.line, mode=block.mode, status="included")
            )
            continue
        changed = migrated != source
        if changed:
            rewritten[index] = migrated
        outcomes.append(
            BlockOutcome(
                line=block.line,
                mode=block.mode,
                status="migrated" if changed else "unchanged",
            )
        )
    pieces: list[str] = []
    cursor = 0
    for index, block in enumerate(blocks):
        if index not in rewritten:
            continue
        pieces.append(text[cursor : block.start])
        pieces.append(_indent(block.indent, rewritten[index]))
        cursor = block.end
    pieces.append(text[cursor:])
    return MarkdownMigration(text="".join(pieces), outcomes=tuple(outcomes))


def is_markdown(path: Path) -> bool:
    """Whether ``qvr migrate`` treats a path as Markdown.

    Parameters
    ----------
    path : Path
        A file path.

    Returns
    -------
    bool
        True for ``.md`` files, including literate ``.qvr.md`` modules.
    """
    return path.suffix == ".md"


def is_literate(path: Path) -> bool:
    """Whether a path is a literate ``.qvr.md`` module.

    Parameters
    ----------
    path : Path
        A file path.

    Returns
    -------
    bool
        True when the name ends in ``.qvr.md``.
    """
    return path.name.endswith(".qvr.md")


__all__ = [
    "BlockOutcome",
    "FencedBlock",
    "MarkdownMigration",
    "is_literate",
    "is_markdown",
    "migrate_markdown",
    "scan_blocks",
]
