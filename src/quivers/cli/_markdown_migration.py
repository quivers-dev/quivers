"""Migrate the fenced QVR blocks of Markdown and literate ``.qvr.md`` files.

A fenced block opens with a line of three backticks and ``qvr`` (or ``R``,
the closest lexer GitHub offers, which the root README uses for QVR), possibly
indented inside a tabbed section, and closes with three backticks at the same
indentation. An HTML comment on the line before the opening fence sets the
block's compile mode, the vocabulary the documentation tests use:

* ``<!-- compile: false, because REASON -->``: an illustrative fragment. It is migrated on
  its own when it parses, and listed for review whether or not it does.
* ``<!-- compile: cumulative -->`` and ``<!-- compile: qiec-cumulative -->``:
  the block continues every earlier cumulative block of the file. The
  cumulative blocks of a file tangle into one module, which is migrated
  once as a whole, and each block receives its part of the migrated module,
  so a rewrite that reads a declaration from another block sees it.
* ``<!-- compile: qiec -->``, ``<!-- compile: standalone -->``, or no
  marker: a complete file on its own.
* ``<!-- compile: file PATH -->``: the file ``PATH`` of the document's
  package. A document's file blocks are migrated together as one unit, each
  at its package path, so a rewrite that reads a declaration from another
  file of the package sees it.
* ``<!-- compile: refused "TEXT" -->``: a module shown for the diagnostic it
  is refused with. It is migrated like a fragment and listed for review,
  since its refusal may be one the source grammar reports and the target
  grammar does not.

In a literate ``.qvr.md`` module every unmarked block is part of the tangled
module, so it is migrated cumulatively. A block whose body is a single
``--8<-- "docs/examples/....qvr"`` include is left alone; the included file is
migrated as a ``.qvr`` file. A ```` ```qvr example ```` fence holds an
example's steps; it is migrated as the ``example`` declaration it spells,
and listed for review when the migration cannot read that declaration (a
source revision older than examples).
Blocks are found by [`scan_blocks`][quivers.dsl.literate.blocks.scan_blocks],
the scanner the literate tangler and the documentation gate share.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
import re
from typing import Literal

import didactic.api as dx

from quivers.cli.migrations import MigrationError
from quivers.dsl.literate.blocks import (
    CUMULATIVE_MODES,
    FencedBlock,
    Mode,
    dedent,
    indent_body,
    scan_blocks,
)
from quivers.cli.migrations._grammar import HistoricalGrammarUnavailable


Status = Literal["migrated", "unchanged", "included", "review"]
_CUMULATIVE = CUMULATIVE_MODES
_EXAMPLE_HEADER = 'example "block" =\n'
_EXAMPLE_INDENT = "    "
_BOUNDARY = "# qvr migrate: the boundary of a cumulative block"
"""The comment line that separates two cumulative blocks in their module."""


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
        for a ``compile: false`` fragment or an example the migration
        cannot read.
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


def _included_source(path: Path, include: str) -> str:
    for parent in path.resolve().parents:
        candidate = parent / include
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    raise MigrationError(f"included file {include!r} is not found above {path}")


def _run(migrate: Callable[[bytes], bytes], source: str) -> str:
    return migrate(source.encode("utf-8")).decode("utf-8")


def _migrate_example(migrate: Callable[[bytes], bytes], steps: str, line: int) -> str:
    """Migrate the steps of an example fence as the example they spell.

    Parameters
    ----------
    migrate : Callable[[bytes], bytes]
        The composed migration of complete sources.
    steps : str
        The fence's body: an example's steps.
    line : int
        The fence's line, for the refusal.

    Returns
    -------
    str
        The migrated steps.

    Raises
    ------
    MigrationError
        If the example does not migrate, or its migration rewrites the
        example's own header so that the steps cannot be separated again.
    """
    source = _EXAMPLE_HEADER + indent_body(_EXAMPLE_INDENT, steps)
    try:
        output = _run(migrate, source)
    except (MigrationError, HistoricalGrammarUnavailable) as error:
        raise MigrationError(f"example block at line {line}: {error}") from error
    if not output.startswith(_EXAMPLE_HEADER):
        raise MigrationError(
            f"example block at line {line}: migrating it rewrites the example "
            "header, so its steps cannot be separated again"
        )
    return dedent(_EXAMPLE_INDENT, output[len(_EXAMPLE_HEADER) :])


PackageMigrator = Callable[[tuple[tuple[str, str], ...]], tuple[str, ...]]
"""A migration of a document's package files together: each file's package
path and source in, each migrated source out, in the same order."""


def _migrate_package_blocks(
    blocks: tuple[FencedBlock, ...], path: Path, migrate_package: PackageMigrator
) -> dict[int, str]:
    """Migrate a document's ``compile: file`` blocks together.

    Parameters
    ----------
    blocks : tuple[FencedBlock, ...]
        The document's blocks.
    path : Path
        The document, to resolve included corpus files.
    migrate_package : PackageMigrator
        The migration of the package's files as one unit.

    Returns
    -------
    dict[int, str]
        Each file block's migrated source, by its index among the blocks.

    Raises
    ------
    MigrationError
        If two file blocks name one package path, or the package does not
        migrate.
    """
    members = [
        (index, block) for index, block in enumerate(blocks) if block.mode == "file"
    ]
    if not members:
        return {}
    paths = [block.path for _, block in members]
    repeated = sorted({name for name in paths if paths.count(name) > 1})
    if repeated:
        raise MigrationError(
            f"file blocks name one package path twice: {', '.join(repeated)}"
        )
    files = tuple(
        (
            block.path,
            _included_source(path, block.include) if block.include else block.body,
        )
        for _, block in members
    )
    try:
        migrated = migrate_package(files)
    except (MigrationError, HistoricalGrammarUnavailable) as error:
        raise MigrationError(
            f"file blocks at line {members[0][1].line}: {error}"
        ) from error
    return {index: source for (index, _), source in zip(members, migrated, strict=True)}


def _boundary(sources: Iterable[str]) -> str:
    """A boundary comment line that none of the sources spells.

    Parameters
    ----------
    sources : Iterable[str]
        The sources of a file's cumulative blocks.

    Returns
    -------
    str
        `_BOUNDARY`, numbered from 2 when a source contains it, so that a
        line of the migrated module equal to the boundary is one the
        tangling wrote.
    """
    texts = tuple(sources)
    boundary = _BOUNDARY
    number = 1
    while any(boundary in source for source in texts):
        number += 1
        boundary = f"{_BOUNDARY} {number}"
    return boundary


def _block_lines(blocks: Iterable[FencedBlock]) -> str:
    """Name blocks by the lines of their opening fences.

    Parameters
    ----------
    blocks : Iterable[FencedBlock]
        One or more cumulative blocks.

    Returns
    -------
    str
        ``"cumulative block at line N"`` for one block, or ``"cumulative
        blocks at lines N, M"`` for several.
    """
    lines = [str(block.line) for block in blocks]
    if len(lines) == 1:
        return f"cumulative block at line {lines[0]}"
    return f"cumulative blocks at lines {', '.join(lines)}"


def _migrate_cumulative_blocks(
    blocks: tuple[FencedBlock, ...],
    path: Path,
    migrate: Callable[[bytes], bytes],
) -> dict[int, str]:
    """Migrate a file's cumulative blocks once, as the module they tangle into.

    The blocks are joined in order as the documentation tests tangle them,
    each block after the first starting on the line after the one that ends
    the block before it. The line between two blocks is the boundary
    comment (`_boundary`): it takes the place of the empty line that ends a
    block whose source ends with a newline, as every fenced body does, so
    each line of the module has the number it has in the tangled module and
    a diagnostic of the migration names it there. An included file that
    does not end with a newline is ended with one before its boundary; an
    included block is not written back. The migrated module is split at
    its boundary lines, each block receiving the text between two of them.

    Parameters
    ----------
    blocks : tuple[FencedBlock, ...]
        The document's blocks.
    path : Path
        The document, to resolve included corpus files.
    migrate : Callable[[bytes], bytes]
        The composed migration of complete sources.

    Returns
    -------
    dict[int, str]
        Each cumulative block's migrated source, by its index among the
        blocks.

    Raises
    ------
    MigrationError
        If the module does not migrate, or its migration rewrites a
        boundary line, so that the blocks cannot be separated again.
    """
    members = [
        (index, block)
        for index, block in enumerate(blocks)
        if block.mode in _CUMULATIVE
    ]
    if not members:
        return {}
    sources = [
        _included_source(path, block.include) if block.include else block.body
        for _, block in members
    ]
    boundary = _boundary(sources)
    tangled = (
        "".join(
            (source if source == "" or source.endswith("\n") else source + "\n")
            + boundary
            + "\n"
            for source in sources[:-1]
        )
        + sources[-1]
    )
    where = _block_lines(block for _, block in members)
    try:
        output = _run(migrate, tangled)
    except (MigrationError, HistoricalGrammarUnavailable) as error:
        raise MigrationError(f"{where}: {error}") from error
    lines = list(re.finditer(rf"^{re.escape(boundary)}\n", output, re.M))
    if len(lines) != len(members) - 1 or output.count(boundary) != len(lines):
        raise MigrationError(
            f"{where}: migrating the module they tangle into rewrites a "
            "boundary between two of them, so the blocks cannot be separated; "
            "merge them or mark them standalone"
        )
    starts = [0, *(line.end() for line in lines)]
    ends = [*(line.start() for line in lines), len(output)]
    return {
        index: output[start:end]
        for (index, _), start, end in zip(members, starts, ends, strict=True)
    }


def migrate_markdown(
    text: str,
    migrate: Callable[[bytes], bytes],
    *,
    path: Path,
    literate: bool,
    migrate_package: PackageMigrator,
    migrate_fragment: Callable[[bytes], bytes] | None = None,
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
    migrate_package : PackageMigrator
        The migration of the document's ``compile: file`` blocks as one
        unit; called once, and only when the document has such blocks.
    migrate_fragment : Callable[[bytes], bytes] | None
        The composed migration of a source nothing claims checks: a
        ``compile: false`` or refused block, and an example's steps, whose
        names the document's other blocks declare. None is ``migrate``.

    Returns
    -------
    MarkdownMigration
        The migrated text and one outcome per block.

    Raises
    ------
    MigrationError
        If a block that is not a ``compile: false`` fragment does not
        migrate, if the migration of the module the cumulative blocks
        tangle into rewrites a boundary between two of them, so that the
        blocks cannot be separated again, or if two file blocks name one
        package path.
    """
    fragment = migrate if migrate_fragment is None else migrate_fragment
    blocks = scan_blocks(text, literate=literate)
    rewritten: dict[int, str] = {}
    outcomes: list[BlockOutcome] = []
    package = _migrate_package_blocks(blocks, path, migrate_package)
    tangled = _migrate_cumulative_blocks(blocks, path, migrate)
    for index, block in enumerate(blocks):
        if block.include and block.mode not in _CUMULATIVE:
            outcomes.append(
                BlockOutcome(line=block.line, mode=block.mode, status="included")
            )
            continue
        source = _included_source(path, block.include) if block.include else block.body
        if block.mode == "file":
            migrated = package[index]
        elif block.mode == "example":
            try:
                migrated = _migrate_example(fragment, source, block.line)
            except MigrationError as error:
                # An example is a test of the document, not code: one the hop
                # cannot read (its source revision predates examples, or a
                # rewrite reaches into the example's header) is listed for
                # review, never dropped.
                outcomes.append(
                    BlockOutcome(
                        line=block.line,
                        mode=block.mode,
                        status="review",
                        detail=f"example not migrated: {error}",
                    )
                )
                continue
        elif block.mode in _CUMULATIVE:
            migrated = tangled[index]
        elif block.mode in ("false", "refused"):
            try:
                migrated = _run(fragment, source)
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
        pieces.append(indent_body(block.indent, rewritten[index]))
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
