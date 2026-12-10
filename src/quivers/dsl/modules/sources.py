"""Load and interpret the module graph rooted at a file, a path, or source text.

Each entry point loads the root module and every module it imports through
a chain of loaders (the standard library, a caller's loader, then the
search roots), checks the graph, and, for the ``interpret_*`` forms,
interprets it into one flat program.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from quivers.dsl.literate.tangle import read_module_text
from quivers.dsl.modules.errors import (
    ModuleDiagnostic,
    ModuleError,
    SourceLocation,
    near_misses,
)
from quivers.dsl.modules.graph import ModuleGraph, load_graph
from quivers.dsl.modules.identity import (
    ROOT_MODULE_NAME,
    SourceModule,
    parse_module_path,
)
from quivers.dsl.modules.interpret import FlatProgram, interpret
from quivers.dsl.modules.loader import (
    ChainLoader,
    FileSystemLoader,
    ModuleLoader,
    ModuleSource,
    StandardLibraryLoader,
)


def _loader(roots: tuple[Path, ...], extra: ModuleLoader | None) -> ModuleLoader:
    files = FileSystemLoader(roots)
    loaders: tuple[ModuleLoader, ...] = (StandardLibraryLoader(),)
    return ChainLoader((*loaders, files) if extra is None else (*loaders, extra, files))


def load_file_graph(
    path: str | Path,
    *,
    roots: tuple[str | Path, ...] | None = None,
    loader: ModuleLoader | None = None,
    links: Mapping[str, str] | None = None,
) -> ModuleGraph:
    """Load and check the module graph rooted at a file.

    Parameters
    ----------
    path : str | Path
        The root module's file.
    roots : tuple[str | Path, ...] | None
        The directories module paths are relative to; the file's own
        directory when omitted.
    loader : ModuleLoader | None
        Consulted before the roots, for sources not on disk (an editor's
        unsaved buffers).
    links : Mapping[str, str] | None
        Fillings of the package's holes, hole path to module path, besides
        the graph's own ``link`` statements.

    Returns
    -------
    ModuleGraph
        The checked graph.

    Raises
    ------
    OSError
        If the file cannot be read.
    ValueError
        If the file lies below none of the roots.
    ModuleError
        If the graph does not load or a name does not resolve.
    """
    file = Path(path).resolve()
    search = tuple(Path(root).resolve() for root in roots) if roots else (file.parent,)
    files = FileSystemLoader(search)
    module_path = files.root_path_of(file)
    root = ModuleSource(
        identity=SourceModule(path=module_path),
        label=str(path),
        text=read_module_text(file),
        file=str(file),
    )
    return load_graph(root, _loader(search, loader), links=links)


def interpret_file(
    path: str | Path,
    *,
    roots: tuple[str | Path, ...] | None = None,
    loader: ModuleLoader | None = None,
    links: Mapping[str, str] | None = None,
) -> FlatProgram:
    """Interpret the module graph rooted at a file as one flat program.

    Parameters
    ----------
    path : str | Path
        The root module's file.
    roots : tuple[str | Path, ...] | None
        The directories module paths are relative to; the file's own
        directory when omitted.
    loader : ModuleLoader | None
        Consulted before the roots.
    links : Mapping[str, str] | None
        Fillings of the package's holes, hole path to module path, besides
        the graph's own ``link`` statements.

    Returns
    -------
    FlatProgram
        The flat program.

    Raises
    ------
    OSError
        If the file cannot be read.
    ValueError
        If the file lies below none of the roots.
    ModuleError
        If the graph does not load or a name does not resolve.
    """
    return interpret(load_file_graph(path, roots=roots, loader=loader, links=links))


def interpret_module(
    module_path: str,
    *,
    roots: tuple[str | Path, ...] = (Path("."),),
    loader: ModuleLoader | None = None,
    links: Mapping[str, str] | None = None,
) -> FlatProgram:
    """Interpret the module graph rooted at a module path.

    Parameters
    ----------
    module_path : str
        The root module's dotted path, e.g. ``pkg.experiments.boolean``.
    roots : tuple[str | Path, ...]
        The directories module paths are relative to.
    loader : ModuleLoader | None
        Consulted before the roots.
    links : Mapping[str, str] | None
        Fillings of the package's holes, hole path to module path, besides
        the graph's own ``link`` statements.

    Returns
    -------
    FlatProgram
        The flat program.

    Raises
    ------
    ModuleError
        If no root (or more than one) provides the module, or the graph
        does not load or resolve.
    """
    search = tuple(Path(root).resolve() for root in roots)
    combined = _loader(search, loader)
    path = parse_module_path(module_path)
    found: tuple[ModuleSource, ...] = combined.find(path)
    location = SourceLocation(file=module_path)
    if not found:
        raise ModuleError(
            ModuleDiagnostic(
                code="module-unknown",
                message=f"no module {module_path} below "
                + ", ".join(str(root) for root in search),
                location=location,
                suggestions=near_misses(module_path, combined.available()),
            )
        )
    if len(found) > 1:
        raise ModuleError(
            ModuleDiagnostic(
                code="module-ambiguous-path",
                message=f"module {module_path} is provided by "
                + " and by ".join(item.label for item in found),
                location=location,
            )
        )
    source = next(iter(found))
    return interpret(load_graph(source, combined, links=links))


def load_source_graph(
    text: str,
    *,
    label: str = "<source>",
    module_path: str = ROOT_MODULE_NAME,
    loader: ModuleLoader | None = None,
    roots: tuple[str | Path, ...] = (),
    links: Mapping[str, str] | None = None,
) -> ModuleGraph:
    """Load and check the module graph of source text, as the root module.

    Parameters
    ----------
    text : str
        The root module's source.
    label : str
        The label its diagnostics name.
    module_path : str
        The root module's path.
    loader : ModuleLoader | None
        Finds the modules it imports.
    roots : tuple[str | Path, ...]
        Directories searched after ``loader``.
    links : Mapping[str, str] | None
        Fillings of the package's holes, hole path to module path, besides
        the graph's own ``link`` statements.

    Returns
    -------
    ModuleGraph
        The loaded and checked graph.

    Raises
    ------
    ModuleError
        If the graph does not load or a name does not resolve.
    """
    search = tuple(Path(root).resolve() for root in roots)
    combined = _loader(search, loader)
    root = ModuleSource(
        identity=SourceModule(path=parse_module_path(module_path)),
        label=label,
        text=text,
    )
    return load_graph(root, combined, links=links)


def interpret_source(
    text: str,
    *,
    label: str = "<source>",
    module_path: str = ROOT_MODULE_NAME,
    loader: ModuleLoader | None = None,
    roots: tuple[str | Path, ...] = (),
    links: Mapping[str, str] | None = None,
) -> FlatProgram:
    """Interpret source text, as the root module, with its imports.

    Parameters
    ----------
    text : str
        The root module's source.
    label : str
        The label its diagnostics name.
    module_path : str
        The root module's path.
    loader : ModuleLoader | None
        Finds the modules it imports.
    roots : tuple[str | Path, ...]
        Directories searched after ``loader``.
    links : Mapping[str, str] | None
        Fillings of the package's holes, hole path to module path, besides
        the graph's own ``link`` statements.

    Returns
    -------
    FlatProgram
        The flat program.

    Raises
    ------
    ModuleError
        If the graph does not load or a name does not resolve.
    """
    return interpret(
        load_source_graph(
            text,
            label=label,
            module_path=module_path,
            loader=loader,
            roots=roots,
            links=links,
        )
    )


__all__ = [
    "load_file_graph",
    "interpret_file",
    "interpret_module",
    "load_source_graph",
    "interpret_source",
]
