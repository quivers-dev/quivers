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

from quivers.dsl.literate.tangle import code_blocks, is_literate_path, tangle
from quivers.dsl.modules import (
    MODULE_SUFFIXES,
    ChainLoader,
    FileSystemLoader,
    ModuleError,
    ModuleGraph,
    ModuleSource,
    Resolution,
    SourceModule,
    StandardLibraryLoader,
    Symbol,
    load_graph,
)
from quivers.dsl.modules.elaborate import ModuleSystem, RegionRef
from quivers.dsl.modules.identity import ParameterModule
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
        self.files = FileSystemLoader(roots)
        self.overlay = overlay

    def _path_of(self, file: Path) -> tuple[str, ...] | None:
        if not file.name.endswith(MODULE_SUFFIXES):
            return None
        try:
            return self.files.module_path_of(file)
        except ValueError:
            return None

    def find(self, path: tuple[str, ...]) -> tuple[ModuleSource, ...]:
        found: list[ModuleSource] = []
        for file, text in self.overlay.items():
            if self._path_of(Path(file)) == path:
                found.append(
                    ModuleSource(
                        identity=SourceModule(path=path),
                        label=file,
                        text=tangle(text) if is_literate_path(file) else text,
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
        text = self.text_of(resolved)
        root = ModuleSource(
            identity=SourceModule(path=files.root_path_of(resolved)),
            label=str(resolved),
            text=tangle(text) if is_literate_path(resolved) else text,
            file=str(resolved),
        )
        loader = ChainLoader(
            (StandardLibraryLoader(), _OverlayLoader(roots, self.overlay), files)
        )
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
            for suffix in MODULE_SUFFIXES
            for file in root.rglob("*" + suffix)
        }
        found |= {Path(file) for file in self.overlay if file.endswith(MODULE_SUFFIXES)}
        return tuple(sorted(found))

    # -- navigation -------------------------------------------------------

    def core_offset(self, file: Path, offset: int) -> int:
        """Translate a document offset to its checked module, or -1 on prose."""
        if not is_literate_path(file):
            return offset
        text = self.text_of(file)
        line, column = line_column(text, offset)
        indentation = _code_indentation(text, line)
        if indentation is None or column < indentation:
            return -1
        return byte_offset(tangle(text), line, column - indentation)

    def source_span(self, span: SpanLocation) -> SpanLocation:
        """Translate a checked module range to its Markdown source."""
        if not is_literate_path(span.file):
            return span
        text = self.text_of(Path(span.file))
        code = tangle(text)
        offsets = []
        for offset in (span.start, span.end):
            line, column = line_column(code, offset)
            indentation = _code_indentation(text, line) or 0
            offsets.append(byte_offset(text, line, column + indentation))
        return span.with_(start=offsets[0], end=offsets[1])

    @staticmethod
    def file_resolutions(graph: ModuleGraph) -> tuple[Resolution, ...]:
        """Every resolution of the root file, its module bodies included.

        A module, signature, or functor declared in the file, and a
        computation with module parameters, resolve their names in scopes
        of their own (`quivers.dsl.modules.elaborate`); their resolutions
        join the file's own. A body whose names do not resolve contributes
        nothing.

        Parameters
        ----------
        graph : ModuleGraph
            A graph rooted at the file.

        Returns
        -------
        tuple[Resolution, ...]
            The resolutions, the file's first.
        """
        found = list(graph.checked[graph.root].resolutions)
        names = graph.loaded[graph.root].names
        if not names.regions:
            return tuple(found)
        system = ModuleSystem(graph, {})
        for region in names.regions:
            try:
                found.extend(
                    system.checked(
                        RegionRef(file=graph.root, vid=region.vid)
                    ).resolutions
                )
            except ModuleError:
                continue
        return tuple(found)

    @classmethod
    def resolution_at(cls, graph: ModuleGraph, offset: int) -> Resolution | None:
        """The resolution of the root file whose name spans a byte offset.

        Parameters
        ----------
        graph : ModuleGraph
            A graph rooted at the file.
        offset : int
            A byte offset in the root file.

        Returns
        -------
        Resolution | None
            The resolution whose own-name segment covers the offset, in the
            file or in a module body declared in it.
        """
        for resolution in cls.file_resolutions(graph):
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
        if checked is None:
            return _nested_declaration(graph, symbol)
        if checked.source.file is None:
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
        resolution = self.resolution_at(graph, self.core_offset(file, offset))
        if resolution is None or resolution.symbol is None:
            return None
        span = self.declaration_of(graph, resolution.symbol)
        return self.source_span(span) if span is not None else None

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
        resolution = self.resolution_at(
            self.graph_for(file), self.core_offset(file, offset)
        )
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
            for resolution in self.file_resolutions(graph):
                if resolution.symbol is not None and _same(resolution.symbol, symbol):
                    span = self.source_span(
                        SpanLocation(
                            file=str(file),
                            start=resolution.name_start,
                            end=resolution.name_end,
                        )
                    )
                    found.add((span.file, span.start, span.end))
        return tuple(
            SpanLocation(file=file, start=start, end=end)
            for file, start, end in sorted(found)
        )


def _code_indentation(text: str, line: int) -> int | None:
    for block in code_blocks(text):
        first = block.first_body_line - 1
        if first <= line < first + block.body.count("\n"):
            raw = text.split("\n")[line]
            return len(block.indent) if raw.startswith(block.indent) else 0
    return None


def _nested_declaration(graph: ModuleGraph, symbol: Symbol) -> SpanLocation | None:
    """Where a name declared in a module body, or a parameter's item, is declared.

    A name of a module declared inside a file is declared in that module's
    body; an item of a functor's parameter is declared in the parameter's
    signature.

    Parameters
    ----------
    graph : ModuleGraph
        A graph containing the declaring file.
    symbol : Symbol
        The name.

    Returns
    -------
    SpanLocation | None
        The declaring token, or ``None`` when no body or signature of the
        graph's files declares it.
    """
    system = ModuleSystem(graph, {})
    owner = symbol.module
    try:
        if isinstance(owner, ParameterModule):
            owner = system.parameter_signature(owner).identity
        context = system.context(owner)
        checked = system.checked(context.region)
    except ModuleError, TypeError:
        return None
    file = graph.loaded[context.region.file].source.file
    if file is None:
        return None
    for resolution in checked.resolutions:
        if (
            resolution.role == "declaration"
            and resolution.symbol is not None
            and resolution.symbol.name == symbol.name
        ):
            return SpanLocation(
                file=file, start=resolution.name_start, end=resolution.name_end
            )
    return None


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
