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
    interpret_file,
    interpret_module,
    module_display,
)
from quivers.dsl.modules.errors import SourceLocation
from quivers.dsl.modules.loader import MODULE_SUFFIXES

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


def interpret_target(
    target: ProgramTarget, roots: tuple[Path, ...] | None
) -> FlatProgram:
    """Interpret the module graph a program argument roots.

    A file's imports are found below ``roots``, or below the file's own
    directory when none is given; a module path is found below ``roots``,
    or below the working directory.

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
        If a file lies below none of the roots.
    ModuleError
        If the graph does not load or resolve.
    """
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
