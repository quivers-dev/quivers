"""Documents compiled as modules: the units of the documentation gate.

Every Markdown document of the documentation is checked by compiling the
modules it contains, as `document_units` reads them from its fenced blocks
(`scan_blocks`):

* the document's cumulative blocks (unmarked ones in a literate ``.qvr.md``
  module, and those marked ``cumulative`` or ``qiec-cumulative``) form one
  module, its tangle;
* each block marked ``standalone`` or ``qiec``, and each unmarked block of
  an ordinary document, is a module of its own;
* a block that includes a corpus file compiles that file;
* ``compile: false`` fragments and example fences are not modules (an
  example is a test of the document's module, run by ``qvr test``).

A unit's source keeps every block line on its document line and blanks
every other line, so a diagnostic names the document's own line. A unit
compiles through the module system, with the document's directory as the
root its imports are found below; a unit holding a ``qiec`` block is also
lowered through the exact QVR to QIEC route.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import didactic.api as dx

from quivers.dsl import loads
from quivers.dsl.literate.blocks import CUMULATIVE_MODES, FencedBlock, scan_blocks
from quivers.dsl.literate.tangle import is_literate_path, module_stem
from quivers.dsl.parser import parse
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec

type UnitRoute = Literal["module", "qiec"]
"""How a unit is compiled: as a module through the categorical compiler, or
lowered through the exact QVR to QIEC route."""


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
    """

    document: str
    line: int
    blocks: tuple[int, ...]
    routes: tuple[UnitRoute, ...]
    source: str
    include: str = ""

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


def _included(document: Path, include: str) -> str:
    for parent in document.resolve().parents:
        candidate = parent / include
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    raise FileNotFoundError(f"{document}: included file {include} is not found")


def _route(mode: str) -> UnitRoute:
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
        its other units in document order.

    Raises
    ------
    OSError
        If the document or an included file cannot be read.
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
    for block in blocks:
        if block.mode in CUMULATIVE_MODES or block.mode in ("false", "example"):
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
            )
        )
    return tuple(units)


class DocumentError(ValueError):
    """A unit of a document that does not compile, located at its document."""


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
    root = Path(unit.document).resolve().parent
    for route in unit.routes:
        try:
            if route == "module":
                loads(unit.source, roots=(root,))
            else:
                lower_qvr_to_qiec(
                    parse(unit.source, unit.document),
                    module_name=f"docs.{module_stem(unit.document)}.{unit.line}",
                )
        except Exception as error:  # noqa: BLE001 - every failure is the unit's
            raise DocumentError(
                f"{unit.label} ({route}): {type(error).__name__}: {error}"
            ) from error


__all__ = [
    "DocumentError",
    "DocumentUnit",
    "UnitRoute",
    "compile_unit",
    "document_units",
]
