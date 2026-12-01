"""Cross-module navigation for the language server.

The workspace knows the directories module paths are relative to (the
editor's workspace folders) and the text of every open buffer, which it
lays over the files on disk. It loads the module graph rooted at any
file, finds the declaration a name resolves to in whichever module
declares it, and finds every module that refers to one declaration, so
go-to-definition, find-references, and rename work across files.

A name is located by its byte span in its file; `Workspace` converts
spans to and from editor positions (lines and UTF-16 columns are the
server's concern).
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import unquote, urlparse

import didactic.api as dx

from quivers.dsl.modules import (
    ChainLoader,
    FileSystemLoader,
    MODULE_SUFFIX,
    ModuleError,
    ModuleGraph,
    ModuleSource,
    Resolution,
    SourceModule,
    Symbol,
    load_graph,
    parse_module_path,
)
from quivers.dsl.parser import ParseError


class SpanLocation(dx.Model):
    """A name's span in one file.

    Attributes
    ----------
    file : str
        The absolute file path.
    start, end : int
        The byte span.
    """

    file: str
    start: int
    end: int


class _OverlayLoader:
    """Serve open buffers below the roots ahead of the files on disk."""

    def __init__(self, roots: tuple[Path, ...], overlay: dict[str, str]) -> None:
        self.roots = roots
        self.overlay = overlay

    def _path_of(self, file: Path) -> tuple[str, ...] | None:
        for root in self.roots:
            if file.is_relative_to(root):
                relative = file.relative_to(root).with_suffix("")
                try:
                    return parse_module_path(".".join(relative.parts))
                except ValueError:
                    return None
        return None

    def find(self, path: tuple[str, ...]) -> tuple[ModuleSource, ...]:
        found: list[ModuleSource] = []
        for file, text in self.overlay.items():
            if self._path_of(Path(file)) == path:
                found.append(
                    ModuleSource(
                        identity=SourceModule(path=path),
                        label=file,
                        text=text,
                        file=file,
                    )
                )
        return tuple(found)

    def available(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                ".".join(path)
                for file in self.overlay
                if (path := self._path_of(Path(file))) is not None
            )
        )


class Workspace:
    """The module roots and open buffers of one editor session.

    Parameters
    ----------
    roots : tuple[Path, ...]
        The directories module paths are relative to.
    """

    def __init__(self, roots: tuple[Path, ...] = ()) -> None:
        self.roots = tuple(root.resolve() for root in roots)
        self.overlay: dict[str, str] = {}

    def set_roots(self, roots: tuple[Path, ...]) -> None:
        """Replace the module roots.

        Parameters
        ----------
        roots : tuple[Path, ...]
            The new roots.
        """
        self.roots = tuple(root.resolve() for root in roots)

    def open(self, file: Path, text: str) -> None:
        """Lay an open buffer over its file.

        Parameters
        ----------
        file : Path
            The buffer's file.
        text : str
            Its current text.
        """
        self.overlay[str(file.resolve())] = text

    def close(self, file: Path) -> None:
        """Stop laying a closed buffer over its file.

        Parameters
        ----------
        file : Path
            The buffer's file.
        """
        self.overlay.pop(str(file.resolve()), None)

    def text_of(self, file: Path) -> str:
        """The current text of a file: its open buffer, or what is on disk.

        Parameters
        ----------
        file : Path
            The file.

        Returns
        -------
        str
            Its text.

        Raises
        ------
        OSError
            If the file is not open and cannot be read.
        """
        resolved = str(file.resolve())
        if resolved in self.overlay:
            return self.overlay[resolved]
        return Path(resolved).read_text(encoding="utf-8")

    def roots_for(self, file: Path) -> tuple[Path, ...]:
        """The roots a file's module path is relative to.

        Parameters
        ----------
        file : Path
            A module file.

        Returns
        -------
        tuple[Path, ...]
            The workspace roots when one contains the file; otherwise the
            file's own directory.
        """
        resolved = file.resolve()
        if any(resolved.is_relative_to(root) for root in self.roots):
            return self.roots
        return (resolved.parent,)

    def graph_for(self, file: Path) -> ModuleGraph:
        """Load and check the module graph rooted at a file.

        Parameters
        ----------
        file : Path
            The root module's file.

        Returns
        -------
        ModuleGraph
            The checked graph, open buffers laid over disk.

        Raises
        ------
        ModuleError
            If the graph does not load or resolve.
        ParseError
            If a module does not parse.
        """
        resolved = file.resolve()
        roots = self.roots_for(resolved)
        files = FileSystemLoader(roots)
        root = ModuleSource(
            identity=SourceModule(path=files.module_path_of(resolved)),
            label=str(resolved),
            text=self.text_of(resolved),
            file=str(resolved),
        )
        loader = ChainLoader((_OverlayLoader(roots, self.overlay), files))
        return load_graph(root, loader)

    def module_files(self) -> tuple[Path, ...]:
        """Every module file below the roots, open buffers included.

        Returns
        -------
        tuple[Path, ...]
            The files, sorted.
        """
        found = {
            file.resolve()
            for root in self.roots
            for file in root.rglob("*" + MODULE_SUFFIX)
        }
        found |= {Path(file) for file in self.overlay}
        return tuple(sorted(found))

    # -- navigation -------------------------------------------------------

    @staticmethod
    def resolution_at(graph: ModuleGraph, offset: int) -> Resolution | None:
        """The resolution of the root module whose name spans a byte offset.

        Parameters
        ----------
        graph : ModuleGraph
            A graph rooted at the file.
        offset : int
            A byte offset in the root file.

        Returns
        -------
        Resolution | None
            The resolution whose own-name segment covers the offset.
        """
        for resolution in graph.checked[graph.root].resolutions:
            if (
                resolution.symbol is not None
                and resolution.name_start <= offset < resolution.name_end
            ):
                return resolution
        return None

    @staticmethod
    def declaration_of(graph: ModuleGraph, symbol: Symbol) -> SpanLocation | None:
        """Where a module-level name is declared.

        Parameters
        ----------
        graph : ModuleGraph
            A graph containing the declaring module.
        symbol : Symbol
            The name.

        Returns
        -------
        SpanLocation | None
            The first declaring token, or ``None`` when the declaring
            module has no file.
        """
        checked = graph.checked.get(symbol.module)
        if checked is None or checked.source.file is None:
            return None
        for resolution in checked.resolutions:
            if (
                resolution.role == "declaration"
                and resolution.symbol is not None
                and resolution.symbol.name == symbol.name
            ):
                return SpanLocation(
                    file=checked.source.file,
                    start=resolution.name_start,
                    end=resolution.name_end,
                )
        return None

    def definition(self, file: Path, offset: int) -> SpanLocation | None:
        """Where the module-level name at a position is declared.

        Parameters
        ----------
        file : Path
            The file.
        offset : int
            A byte offset in it.

        Returns
        -------
        SpanLocation | None
            The declaration, or ``None`` when the position names no
            module-level declaration.

        Raises
        ------
        ModuleError
            If the file's graph does not load or resolve.
        ParseError
            If a module does not parse.
        """
        graph = self.graph_for(file)
        resolution = self.resolution_at(graph, offset)
        if resolution is None or resolution.symbol is None:
            return None
        return self.declaration_of(graph, resolution.symbol)

    def symbol_at(self, file: Path, offset: int) -> Symbol | None:
        """The module-level name at a position.

        Parameters
        ----------
        file : Path
            The file.
        offset : int
            A byte offset in it.

        Returns
        -------
        Symbol | None
            The name, or ``None``.

        Raises
        ------
        ModuleError
            If the file's graph does not load or resolve.
        ParseError
            If a module does not parse.
        """
        resolution = self.resolution_at(self.graph_for(file), offset)
        return None if resolution is None else resolution.symbol

    def references(self, symbol: Symbol) -> tuple[SpanLocation, ...]:
        """Every place in the workspace that spells a module-level name.

        Each module file is checked as a root; a file whose graph does not
        load contributes nothing, since none of its names resolve.

        Parameters
        ----------
        symbol : Symbol
            The name, identified by its declaring module.

        Returns
        -------
        tuple[SpanLocation, ...]
            The spans of its own-name segment in declarations, references,
            exports, and import lists, sorted by file and offset.
        """
        found: set[tuple[str, int, int]] = set()
        for file in self.module_files():
            try:
                graph = self.graph_for(file)
            except ModuleError, ParseError, ValueError, OSError:
                continue
            checked = graph.checked[graph.root]
            for resolution in checked.resolutions:
                if resolution.symbol is not None and _same(resolution.symbol, symbol):
                    found.add((str(file), resolution.name_start, resolution.name_end))
        return tuple(
            SpanLocation(file=file, start=start, end=end)
            for file, start, end in sorted(found)
        )


def _same(left: Symbol, right: Symbol) -> bool:
    return left.module == right.module and left.name == right.name


def file_of_uri(uri: str) -> Path | None:
    """The file a ``file://`` document URI names.

    Parameters
    ----------
    uri : str
        A document URI.

    Returns
    -------
    Path | None
        The file, or ``None`` for a URI of another scheme.
    """
    parsed = urlparse(uri)
    if parsed.scheme != "file":
        return None
    return Path(unquote(parsed.path))


def byte_offset(text: str, line: int, column: int) -> int:
    """The byte offset of a line and character column.

    Parameters
    ----------
    text : str
        The file's text.
    line : int
        A 0-based line.
    column : int
        A 0-based character column.

    Returns
    -------
    int
        The UTF-8 byte offset.
    """
    lines = text.split("\n")
    prefix = "\n".join(lines[:line])
    offset = len(prefix.encode("utf-8")) + (1 if line > 0 else 0)
    return (
        offset + len(lines[line][:column].encode("utf-8"))
        if line < len(lines)
        else offset
    )


def line_column(text: str, offset: int) -> tuple[int, int]:
    """The 0-based line and character column of a byte offset.

    Parameters
    ----------
    text : str
        The file's text.
    offset : int
        A UTF-8 byte offset.

    Returns
    -------
    tuple[int, int]
        The line and the character column.
    """
    before = text.encode("utf-8")[:offset].decode("utf-8")
    line = before.count("\n")
    return line, len(before) - (before.rfind("\n") + 1)


__all__ = [
    "SpanLocation",
    "Workspace",
    "byte_offset",
    "file_of_uri",
    "line_column",
]
