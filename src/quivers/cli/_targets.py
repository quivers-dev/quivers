"""How the commands that take a program name it: a file or a module path.

``qvr check``, ``qvr run``, ``qvr transpile``, and ``qvr doc`` accept either
a ``.qvr`` file or a dotted module path resolved below the ``--root``
directories (``pkg.experiments.boolean``). ``qvr run`` also accepts an
entry point after a colon, ``pkg.experiments.boolean:fit``. Either way the
named module is the root of a module graph, which is interpreted into one
flat program.
"""

from __future__ import annotations

from pathlib import Path

import didactic.api as dx

from quivers.dsl.modules import (
    FlatProgram,
    ModuleError,
    interpret,
    interpret_file,
    interpret_module,
    module_display,
)
from quivers.dsl.modules.errors import SourceLocation
from quivers.dsl.modules.loader import MODULE_SUFFIXES
from quivers.packages.lockfile import read_lockfile
from quivers.packages.manifest import find_package_root
from quivers.packages.workspace import Workspace

MODULE_PATH_HINT = "a .qvr file or a dotted module path below --root"
"""How a program argument is described in help text."""


class ProgramTarget(dx.Model):
    """A program argument, split into what it names.

    Attributes
    ----------
    text : str
        The module part as written: a file path or a dotted module path.
    is_file : bool
        Whether it names a file.
    entry : str | None
        The entry point after ``:``, when given.
    """

    text: str
    is_file: bool
    entry: str | None = None


def parse_target(text: str) -> ProgramTarget:
    """Split a program argument into its module part and entry point.

    A file path is one that ends in ``.qvr`` or ``.qvr.md`` or names an
    existing file; any other text is a module path. A ``:`` that follows the module part
    separates an entry point.

    Parameters
    ----------
    text : str
        The argument as typed.

    Returns
    -------
    ProgramTarget
        The module part, whether it is a file, and the entry point.
    """
    module, separator, entry = text.rpartition(":")
    if not separator or not module or "/" in entry or entry.endswith(MODULE_SUFFIXES):
        module, entry = text, ""
    is_file = module.endswith(MODULE_SUFFIXES) or Path(module).is_file()
    return ProgramTarget(text=module, is_file=is_file, entry=entry or None)


def search_roots(roots: list[str] | None) -> tuple[Path, ...] | None:
    """The ``--root`` directories, or ``None`` when none was given.

    Parameters
    ----------
    roots : list[str] | None
        The repeated ``--root`` values.

    Returns
    -------
    tuple[Path, ...] | None
        The directories.
    """
    return tuple(Path(root) for root in roots) if roots else None


def _package_module(
    target: ProgramTarget, roots: tuple[Path, ...] | None
) -> tuple[Workspace, str] | None:
    """The package build and module path a program argument names, if any.

    Without ``--root``, a file that is a module of a package (a ``.qvr`` file
    in the package's namespace below its module root) and a module path
    given inside a package are read in the package's build.
    """
    if roots is not None:
        return None
    start = Path(target.text) if target.is_file else Path.cwd()
    directory = find_package_root(start)
    if directory is None:
        return None
    workspace = Workspace(directory)
    package = workspace.sources.root_package()
    if not target.is_file:
        return workspace, target.text
    file = Path(target.text).resolve()
    module_root = package.module_root().resolve()
    if not file.is_relative_to(module_root) or not file.name.endswith(".qvr"):
        return None
    parts = file.relative_to(module_root).with_suffix("").parts
    if not parts or parts[0] != package.name:
        return None
    return workspace, ".".join(parts)


def interpret_target(
    target: ProgramTarget, roots: tuple[Path, ...] | None
) -> FlatProgram:
    """Interpret the module graph a program argument roots.

    A file's imports are found below ``roots``, or below the file's own
    directory when none is given; a module path is found below ``roots``,
    or below the working directory. Without ``--root``, a module of a
    package (a file in its namespace, or a module path given inside it) is
    read in the package's build: the build its ``qvr.lock`` records, or the
    one its manifest resolves to when it has no lockfile.

    Parameters
    ----------
    target : ProgramTarget
        The parsed argument.
    roots : tuple[Path, ...] | None
        The ``--root`` directories.

    Returns
    -------
    FlatProgram
        The flat program.

    Raises
    ------
    OSError
        If a file cannot be read.
    ValueError
        If a file lies below none of the roots, or a package's manifest,
        lockfile, or build is refused.
    ModuleError
        If the graph does not load or resolve.
    """
    packaged = _package_module(target, roots)
    if packaged is not None:
        workspace, module = packaged
        locked = read_lockfile(workspace.root)
        build = (
            workspace.locked_build(locked)
            if locked is not None
            else workspace.resolve()
        )
        return interpret(workspace.load(module, build))
    if target.is_file:
        return interpret_file(target.text, roots=roots)
    return interpret_module(target.text, roots=roots or (Path("."),))


def target_label(target: ProgramTarget) -> str:
    """The name diagnostics use for a program argument.

    Parameters
    ----------
    target : ProgramTarget
        The parsed argument.

    Returns
    -------
    str
        The file path, or the module path.
    """
    return target.text


def module_error_location(error: ModuleError) -> SourceLocation:
    """Where a module diagnostic points.

    Parameters
    ----------
    error : ModuleError
        The error.

    Returns
    -------
    SourceLocation
        Its location.
    """
    return error.diagnostic.location


def root_label(flat: FlatProgram) -> str:
    """The root module's path, for listings.

    Parameters
    ----------
    flat : FlatProgram
        The program.

    Returns
    -------
    str
        The dotted path.
    """
    return module_display(flat.root)


__all__ = [
    "MODULE_PATH_HINT",
    "ProgramTarget",
    "interpret_target",
    "module_error_location",
    "parse_target",
    "root_label",
    "search_roots",
    "target_label",
]
