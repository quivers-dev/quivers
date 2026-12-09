"""Files as modules: imports, qualified names, visibility, and re-exports.

Each ``.qvr`` file is a module whose path follows the directory layout
below a search root, so ``syntax/lambda.qvr`` is ``syntax.lambda``. A
module is a triple of its identity (`ModuleIdentity`), its public
interface (`ModuleInterface`), and its body. Importing includes another
module's interface and keeps the identity of every name it brings in, so a
declaration reached along two import paths is one declaration.

Compilation interprets the module graph statically into one flat program
(`interpret`) before any code generation, so the compiler, the reference
machine, and every transpile target see a single, fully qualified program.

The entry points are `interpret_file`, `interpret_module`, and
`interpret_source`; `quivers.dsl.load` and `quivers.dsl.loads` compile
their result.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from quivers.dsl.literate.tangle import read_module_text
from quivers.dsl.modules.errors import (
    ModuleDiagnostic,
    ModuleError,
    ModuleErrorCode,
    SourceLocation,
    module_error,
    near_misses,
)
from quivers.dsl.modules.generativity import (
    ALLOCATING_EFFECTS,
    PROGRAM_INSTANCES,
    allocation,
)
from quivers.dsl.modules.generic_uses import (
    DeductionRequirement,
    Locate,
    infer_requirements,
    render_slots,
)
from quivers.dsl.modules.graph import (
    LoadedModule,
    ModuleGraph,
    load_graph,
    visible_constructors,
)
from quivers.dsl.modules.identity import (
    HOLE_MARK,
    ROOT_MODULE_NAME,
    HoleModule,
    ModuleIdentity,
    SourceModule,
    flat_name,
    module_display,
    parse_module_path,
    source_module,
    AppliedModule,
    ModuleArgument,
    NestedModule,
    ParameterModule,
    SealedModule,
)
from quivers.dsl.modules.interface import InterfaceEntry, ModuleInterface
from quivers.dsl.modules.interpret import (
    FlatProgram,
    SourceMap,
    SourceSpan,
    interpret,
    meta_only_modules,
    name_view,
    symbol_flat_name,
    CheckSite,
)
from quivers.dsl.modules.linking import (
    HoleDeclaration,
    LinkDeclaration,
    check_well_founded,
    describe_links,
    hole_closure,
    hole_interface,
    hole_of,
    hole_records,
    link_records,
    linked_identity,
    resolve_signature,
    unfilled,
)
from quivers.dsl.modules.sites import (
    OwnerTie,
    ShareError,
    SiteAddress,
    SiteError,
    SiteKind,
    SitePattern,
    SiteRecord,
    SiteTable,
    SiteTie,
    SiteTies,
    address_segments,
    site_table,
    site_ties,
)
from quivers.dsl.modules.quoted_names import (
    QUOTED_NAME_POSITIONS,
    NameParameter,
    NameParameters,
    NameResolver,
    module_name_resolver,
    resolve_quoted_names,
)
from quivers.dsl.modules.loader import (
    ChainLoader,
    FileSystemLoader,
    MODULE_SUFFIX,
    MappingLoader,
    ModuleLoader,
    ModuleSource,
    STANDARD_LIBRARY_NAME,
    STANDARD_LIBRARY_ROOT,
    StandardLibraryLoader,
    MODULE_SUFFIXES,
)
from quivers.dsl.modules.resolve import (
    CheckedModule,
    Resolution,
    ResolutionRole,
    ResolvedImport,
    Symbol,
    check_module,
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
    "QUOTED_NAME_POSITIONS",
    "NameParameter",
    "NameParameters",
    "NameResolver",
    "module_name_resolver",
    "resolve_quoted_names",
    "HoleDeclaration",
    "LinkDeclaration",
    "check_well_founded",
    "describe_links",
    "hole_closure",
    "hole_interface",
    "hole_of",
    "hole_records",
    "link_records",
    "linked_identity",
    "resolve_signature",
    "unfilled",
    "OwnerTie",
    "ShareError",
    "SiteAddress",
    "SiteError",
    "SiteKind",
    "SitePattern",
    "SiteRecord",
    "SiteTable",
    "SiteTie",
    "SiteTies",
    "address_segments",
    "site_table",
    "site_ties",
    "ChainLoader",
    "CheckedModule",
    "FileSystemLoader",
    "FlatProgram",
    "HOLE_MARK",
    "HoleModule",
    "InterfaceEntry",
    "LoadedModule",
    "MODULE_SUFFIX",
    "MappingLoader",
    "ModuleDiagnostic",
    "ModuleError",
    "ModuleErrorCode",
    "ModuleGraph",
    "ModuleIdentity",
    "ModuleInterface",
    "ModuleLoader",
    "ModuleSource",
    "STANDARD_LIBRARY_NAME",
    "STANDARD_LIBRARY_ROOT",
    "StandardLibraryLoader",
    "ROOT_MODULE_NAME",
    "Resolution",
    "ResolutionRole",
    "ResolvedImport",
    "SourceLocation",
    "SourceMap",
    "SourceModule",
    "SourceSpan",
    "Symbol",
    "check_module",
    "flat_name",
    "interpret",
    "meta_only_modules",
    "interpret_file",
    "interpret_module",
    "interpret_source",
    "load_file_graph",
    "load_source_graph",
    "load_graph",
    "module_display",
    "name_view",
    "module_error",
    "near_misses",
    "parse_module_path",
    "source_module",
    "symbol_flat_name",
    "visible_constructors",
    "CheckSite",
    "MODULE_SUFFIXES",
    "AppliedModule",
    "ModuleArgument",
    "NestedModule",
    "ParameterModule",
    "SealedModule",
    "ALLOCATING_EFFECTS",
    "PROGRAM_INSTANCES",
    "allocation",
    "DeductionRequirement",
    "Locate",
    "infer_requirements",
    "render_slots",
]
