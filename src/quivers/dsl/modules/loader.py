"""Finding the source of a module from its path.

A module path names a file below a search root: ``syntax.lambda`` is
``<root>/syntax/lambda.qvr``. A `ModuleLoader` answers which sources a
path names. `FileSystemLoader` searches directories, `MappingLoader` holds
sources in memory (for tests, notebooks, and source given as text), and
`ChainLoader` consults several loaders, so an editor can lay its unsaved
buffers over the files on disk.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Protocol

import didactic.api as dx

from quivers.dsl.modules.identity import SourceModule, parse_module_path

MODULE_SUFFIX = ".qvr"
"""The file suffix of a module."""


class ModuleSource(dx.Model):
    """The source of one module.

    Attributes
    ----------
    identity : SourceModule
        The module's identity.
    label : str
        The file path (or label) diagnostics name.
    text : str
        The source text.
    file : str | None
        The absolute file path, when the source is a file.
    """

    identity: SourceModule
    label: str
    text: str
    file: str | None = None


class ModuleLoader(Protocol):
    """Answers which sources a module path names."""

    def find(self, path: tuple[str, ...]) -> tuple[ModuleSource, ...]:
        """Every source named by a module path.

        Parameters
        ----------
        path : tuple[str, ...]
            The module path's segments.

        Returns
        -------
        tuple[ModuleSource, ...]
            The sources, one per root that has the module (empty when none
            does).
        """
        ...

    def available(self) -> tuple[str, ...]:
        """Every module path this loader can find, dotted.

        Returns
        -------
        tuple[str, ...]
            The paths, sorted.
        """
        ...


class FileSystemLoader:
    """Find modules as ``.qvr`` files below search roots.

    Parameters
    ----------
    roots : Iterable[str | Path]
        The directories module paths are relative to.
    """

    def __init__(self, roots: Iterable[str | Path]) -> None:
        self.roots = tuple(Path(root).resolve() for root in roots)

    def find(self, path: tuple[str, ...]) -> tuple[ModuleSource, ...]:
        """Every root's file for a module path.

        Parameters
        ----------
        path : tuple[str, ...]
            The module path's segments.

        Returns
        -------
        tuple[ModuleSource, ...]
            One source per root that has ``<root>/<path>.qvr``.
        """
        found: list[ModuleSource] = []
        for root in self.roots:
            candidate = root.joinpath(*path[:-1], path[-1] + MODULE_SUFFIX)
            if candidate.is_file():
                found.append(
                    ModuleSource(
                        identity=SourceModule(path=path),
                        label=str(candidate),
                        text=candidate.read_text(encoding="utf-8"),
                        file=str(candidate),
                    )
                )
        return tuple(found)

    def available(self) -> tuple[str, ...]:
        """Every module below the roots.

        Returns
        -------
        tuple[str, ...]
            The dotted paths of every ``.qvr`` file whose relative path is
            a module path.
        """
        paths: set[str] = set()
        for root in self.roots:
            for file in root.rglob("*" + MODULE_SUFFIX):
                relative = file.relative_to(root).with_suffix("")
                dotted = ".".join(relative.parts)
                try:
                    parse_module_path(dotted)
                except ValueError:
                    continue
                paths.add(dotted)
        return tuple(sorted(paths))

    def module_path_of(self, file: str | Path) -> tuple[str, ...]:
        """The module path of a file below one of the roots.

        Parameters
        ----------
        file : str | Path
            A ``.qvr`` file.

        Returns
        -------
        tuple[str, ...]
            Its module path.

        Raises
        ------
        ValueError
            If the file lies below no root, or its relative path is not a
            module path.
        """
        resolved = Path(file).resolve()
        for root in self.roots:
            if resolved.is_relative_to(root):
                relative = resolved.relative_to(root).with_suffix("")
                return parse_module_path(".".join(relative.parts))
        raise ValueError(
            f"{file} lies below none of the module roots "
            + ", ".join(str(root) for root in self.roots)
        )

    def root_path_of(self, file: str | Path) -> tuple[str, ...]:
        """The path of a file compiled as a root module.

        A root is named by its location like any module, but it is never
        found by an import, so its file name need not be an identifier:
        ``lexical-uncertainty.qvr`` is a root module named
        ``lexical-uncertainty``, which no module can import.

        Parameters
        ----------
        file : str | Path
            A ``.qvr`` file.

        Returns
        -------
        tuple[str, ...]
            Its path segments relative to the root containing it.

        Raises
        ------
        ValueError
            If the file lies below no root.
        """
        resolved = Path(file).resolve()
        for root in self.roots:
            if resolved.is_relative_to(root):
                return resolved.relative_to(root).with_suffix("").parts
        raise ValueError(
            f"{file} lies below none of the module roots "
            + ", ".join(str(root) for root in self.roots)
        )


class MappingLoader:
    """Hold module sources in memory, keyed by dotted module path.

    Parameters
    ----------
    modules : Mapping[str, str]
        Each dotted module path mapped to its source text.
    label : str
        The prefix of the label each module's diagnostics name.
    """

    def __init__(self, modules: Mapping[str, str], *, label: str = "<module>") -> None:
        self.modules = {parse_module_path(path): text for path, text in modules.items()}
        self.label = label

    def find(self, path: tuple[str, ...]) -> tuple[ModuleSource, ...]:
        """The held source of a module path.

        Parameters
        ----------
        path : tuple[str, ...]
            The module path's segments.

        Returns
        -------
        tuple[ModuleSource, ...]
            The source, or nothing when the path is not held.
        """
        text = self.modules.get(path)
        if text is None:
            return ()
        dotted = ".".join(path)
        return (
            ModuleSource(
                identity=SourceModule(path=path),
                label=f"{self.label} {dotted}",
                text=text,
            ),
        )

    def available(self) -> tuple[str, ...]:
        """Every held module path.

        Returns
        -------
        tuple[str, ...]
            The dotted paths, sorted.
        """
        return tuple(sorted(".".join(path) for path in self.modules))


class ChainLoader:
    """Consult several loaders, the first that has a module winning.

    Parameters
    ----------
    loaders : Iterable[ModuleLoader]
        The loaders, in priority order.
    """

    def __init__(self, loaders: Iterable[ModuleLoader]) -> None:
        self.loaders = tuple(loaders)

    def find(self, path: tuple[str, ...]) -> tuple[ModuleSource, ...]:
        """The sources of the first loader that has the module.

        Parameters
        ----------
        path : tuple[str, ...]
            The module path's segments.

        Returns
        -------
        tuple[ModuleSource, ...]
            That loader's sources, or nothing.
        """
        for loader in self.loaders:
            found = loader.find(path)
            if found:
                return found
        return ()

    def available(self) -> tuple[str, ...]:
        """Every path any loader can find.

        Returns
        -------
        tuple[str, ...]
            The dotted paths, sorted.
        """
        return tuple(
            sorted({path for loader in self.loaders for path in loader.available()})
        )


__all__ = [
    "ChainLoader",
    "FileSystemLoader",
    "MODULE_SUFFIX",
    "MappingLoader",
    "ModuleLoader",
    "ModuleSource",
]
