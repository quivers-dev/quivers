"""Documents compiled as modules: the units of the documentation gate.

Every Markdown document of the documentation is checked by compiling the
modules it contains, as `document_units` reads them from its fenced blocks
(`scan_blocks`):

* the document's cumulative blocks (unmarked ones in a literate ``.qvr.md``
  module, and those marked ``cumulative`` or ``qiec-cumulative``) form one
  module, its tangle;
* each block marked ``standalone`` or ``qiec``, and each unmarked block of
  an ordinary document, is a module of its own;
* a block that includes a corpus file compiles that file, its imports
  found as that file's own package finds them;
* the blocks marked ``file PATH`` are the files of one package, written
  to their paths below a fresh root and each checked as a module of that
  package, the way ``qvr check`` checks a file;
* a block marked ``refused "TEXT"`` is a module that must be refused, with
  a diagnostic whose message contains ``TEXT``;
* ``compile: false`` fragments and example fences are not modules (an
  example is a test of the document's module, run by ``qvr test``).

A unit's source keeps every block line on its document line and blanks
every other line, so a diagnostic names the document's own line. A unit
compiles through the module system, with the document's directory as the
root its imports are found below; a unit holding a ``qiec`` block also has
its flat program lowered through the exact QVR to QIEC route.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Literal

import didactic.api as dx

from quivers.dsl import check_flat_program, load, loads, lower_flat_to_qiec
from quivers.dsl.literate.blocks import CUMULATIVE_MODES, FencedBlock, scan_blocks
from quivers.dsl.literate.tangle import is_literate_path, module_stem
from quivers.dsl.modules import (
    FlatProgram,
    interpret,
    interpret_source,
    load_file_graph,
)
from quivers.packages.manifest import find_package_root, read_manifest

type UnitRoute = Literal["module", "qiec", "package", "refused"]
"""How a unit is compiled: as a module through the categorical compiler,
lowered through the exact QVR to QIEC route, as the files of a package, or
as a module the compiler must refuse."""


class PackageFile(dx.Model):
    """One file of a document's package.

    Parameters
    ----------
    path : str
        Its path below the package root, such as ``worlds/boolean.qvr``.
    source : str
        Its source, with its block's lines on their document lines.
    """

    path: str
    source: str


class DocumentUnit(dx.Model):
    """One module a document contains.

    Parameters
    ----------
    document : str
        The document's path.
    line : int
        The fence line of the unit's first block.
    blocks : tuple[int, ...]
        The fence lines of every block the unit compiles.
    routes : tuple[UnitRoute, ...]
        How the unit is compiled; each route is checked.
    source : str
        The unit's QVR source.
    include : str
        The corpus file an include block compiles, or empty.
    files : tuple[PackageFile, ...]
        The files of a package unit, or empty.
    refusal : str
        The text the diagnostic of a refused unit contains, or empty.
    """

    document: str
    line: int
    blocks: tuple[int, ...]
    routes: tuple[UnitRoute, ...]
    source: str
    include: str = ""
    files: tuple[PackageFile, ...] = ()
    refusal: str = ""

    @property
    def label(self) -> str:
        """The unit's name in diagnostics.

        Returns
        -------
        str
            ``<document>:<line>``.
        """
        return f"{self.document}:{self.line}"


def _line_preserving(text: str, blocks: tuple[FencedBlock, ...]) -> str:
    lines = [""] * (text.count("\n") + 1)
    for block in blocks:
        first = block.first_body_line - 1
        for offset, line in enumerate(block.body.split("\n")[:-1]):
            lines[first + offset] = line.rstrip()
    return "\n".join(lines).rstrip("\n") + "\n"


def _included_path(document: Path, include: str) -> Path:
    for parent in document.resolve().parents:
        candidate = parent / include
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"{document}: included file {include} is not found")


def _included(document: Path, include: str) -> str:
    return _included_path(document, include).read_text(encoding="utf-8")


def _import_root(unit: DocumentUnit) -> Path:
    """The directory a unit's imports are found below.

    A unit that includes a module of a package (a file below a directory
    with a ``qvr.toml``) finds its imports below the package's module root,
    as the package's own build does; every other unit finds them below its
    document's directory.

    Parameters
    ----------
    unit : DocumentUnit
        The unit.

    Returns
    -------
    Path
        The import root.

    Raises
    ------
    FileNotFoundError
        If the unit's included file is not found.
    ManifestError
        If the included file's package manifest is malformed.
    """
    document = Path(unit.document)
    if unit.include:
        package = find_package_root(_included_path(document, unit.include))
        if package is not None:
            return package / read_manifest(package).source
    return document.resolve().parent


def _route(mode: str) -> UnitRoute:
    if mode == "refused":
        return "refused"
    return "qiec" if mode in ("qiec", "qiec-cumulative") else "module"


def document_units(
    path: str | Path, text: str | None = None
) -> tuple[DocumentUnit, ...]:
    """The modules a document contains.

    Parameters
    ----------
    path : str | Path
        The document; a name ending in ``.qvr.md`` makes it a literate
        module.
    text : str | None
        Its text; read from ``path`` when None.

    Returns
    -------
    tuple[DocumentUnit, ...]
        Its cumulative module first (when it has cumulative blocks), then
        its package (when it has file blocks), then its other units in
        document order.

    Raises
    ------
    OSError
        If the document or an included file cannot be read.
    ValueError
        If two file blocks name one path.
    """
    document = Path(path)
    if text is None:
        text = document.read_text(encoding="utf-8")
    label = str(path)
    blocks = scan_blocks(text, literate=is_literate_path(document))
    chain = tuple(block for block in blocks if block.mode in CUMULATIVE_MODES)
    units: list[DocumentUnit] = []
    if chain:
        sources: list[FencedBlock] = []
        for block in chain:
            sources.append(
                block.with_(body=_included(document, block.include))
                if block.include
                else block
            )
        included = tuple(block for block in sources if block.include)
        if included:
            # An include's file is not on the document's lines; the chain
            # then compiles as the concatenation its blocks spell.
            source = "\n".join(block.body for block in sources)
        else:
            source = _line_preserving(text, tuple(sources))
        units.append(
            DocumentUnit(
                document=label,
                line=chain[0].line,
                blocks=tuple(block.line for block in chain),
                routes=tuple(sorted({_route(block.mode) for block in chain})),
                source=source,
            )
        )
    package = tuple(block for block in blocks if block.mode == "file")
    if package:
        paths = [block.path for block in package]
        repeated = sorted({path for path in paths if paths.count(path) > 1})
        if repeated:
            raise ValueError(
                f"{label}: file blocks name one path twice: {', '.join(repeated)}"
            )
        units.append(
            DocumentUnit(
                document=label,
                line=package[0].line,
                blocks=tuple(block.line for block in package),
                routes=("package",),
                source="",
                files=tuple(
                    PackageFile(
                        path=block.path, source=_line_preserving(text, (block,))
                    )
                    for block in package
                ),
            )
        )
    for block in blocks:
        if block.mode in CUMULATIVE_MODES or block.mode in ("false", "example", "file"):
            continue
        units.append(
            DocumentUnit(
                document=label,
                line=block.line,
                blocks=(block.line,),
                routes=(_route(block.mode),),
                source=_included(document, block.include)
                if block.include
                else _line_preserving(text, (block,)),
                include=block.include,
                refusal=block.refusal,
            )
        )
    return tuple(units)


class DocumentError(ValueError):
    """A unit of a document that does not compile, located at its document."""


class _NotRefused(Exception):
    """A unit marked refused that the compiler accepted."""


def _check_qiec(
    flat: FlatProgram, *, module_name: str, file_path: str, allow_holes: bool = False
) -> None:
    """Check every statement and the exact core, sharing the checked lowering.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted document unit.
    module_name : str
        The stable name of the unit.
    file_path : str
        The location of its diagnostics.
    allow_holes : bool
        Whether a package file may still need a link.
    """
    checked = check_flat_program(flat, module_name=module_name, file_path=file_path)
    # A unit with no QIEC surface has no run-time core. Its exact lowering
    # still has to succeed. A package may contain a file awaiting a link.
    if checked.runtime is None and not (allow_holes and flat.unfilled):
        lower_flat_to_qiec(flat, module_name=module_name, file_path=file_path)


def _check_refused(unit: DocumentUnit, root: Path) -> None:
    """Compile a unit that must be refused, and check its diagnostic.

    The unit is refused when any check of the gate refuses it: compiling it
    as a module, checking its module layer, or lowering it through the exact
    QVR to QIEC route.

    Parameters
    ----------
    unit : DocumentUnit
        A unit whose route is ``refused``.
    root : Path
        The directory its imports are found below.

    Raises
    ------
    _NotRefused
        If the unit compiles.
    DocumentError
        If it is refused with a diagnostic that does not contain the text
        its marker names.
    """
    try:
        loads(unit.source, roots=(root,), file_path=unit.document)
        flat = interpret_source(unit.source, label=unit.document, roots=(root,))
        _check_qiec(
            flat,
            module_name=f"docs.{module_stem(unit.document)}.{unit.line}",
            file_path=unit.document,
        )
    except Exception as error:  # noqa: BLE001 - any refusal is the unit's verdict
        message = f"{type(error).__name__}: {error}"
        if unit.refusal not in str(error):
            raise DocumentError(
                f"{unit.label}: refused with {message!r}, which does not contain "
                f"{unit.refusal!r}"
            ) from error
        return
    raise _NotRefused(
        f"the block compiles, but its marker says it is refused with {unit.refusal!r}"
    )


def _check_package(unit: DocumentUnit) -> None:
    """Write a package unit's files below a fresh root and check each one.

    Each file is the root of its own module graph, as ``qvr check FILE``
    reads it: its module layer is checked through its checking program, and
    a file whose holes are all filled is compiled and lowered through the
    exact QVR to QIEC route, which checks every computation's body, effects
    and handlers included. A file that needs a hole no link fills is checked
    through its checking program only, since it is not compiled for running.

    Parameters
    ----------
    unit : DocumentUnit
        A unit whose route is ``package``.

    Raises
    ------
    ModuleError, CompileError, ParseError
        The first failure, located at its file and document line.
    """
    with tempfile.TemporaryDirectory(prefix="qvr-doc-package-") as directory:
        root = Path(directory)
        for file in unit.files:
            target = root / file.path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(file.source, encoding="utf-8")
        for file in unit.files:
            flat = interpret(load_file_graph(root / file.path, roots=(root,)))
            label = f"{unit.document}[{file.path}]"
            _check_qiec(
                flat,
                module_name=f"docs.{module_stem(unit.document)}.{module_stem(file.path)}",
                file_path=label,
                allow_holes=True,
            )


def compile_unit(unit: DocumentUnit) -> None:
    """Compile one unit of a document along each of its routes.

    Parameters
    ----------
    unit : DocumentUnit
        The unit.

    Raises
    ------
    DocumentError
        If the unit does not parse, resolve, or compile on a route; the
        message names the document and the unit's first block, and the
        underlying error (which names the document's line) is its cause.
    """
    root = _import_root(unit)
    for route in unit.routes:
        try:
            if route == "package":
                _check_package(unit)
            elif route == "refused":
                _check_refused(unit, root)
            elif route == "module":
                if unit.include:
                    load(_included_path(Path(unit.document), unit.include))
                else:
                    loads(unit.source, roots=(root,), file_path=unit.document)
            else:
                _check_qiec(
                    interpret_source(unit.source, label=unit.document, roots=(root,)),
                    module_name=f"docs.{module_stem(unit.document)}.{unit.line}",
                    file_path=unit.document,
                )
        except Exception as error:  # noqa: BLE001 - every failure is the unit's
            raise DocumentError(
                f"{unit.label} ({route}): {type(error).__name__}: {error}"
            ) from error


__all__ = [
    "DocumentError",
    "DocumentUnit",
    "PackageFile",
    "UnitRoute",
    "compile_unit",
    "document_units",
]
