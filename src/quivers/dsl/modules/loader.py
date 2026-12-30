"""Finding the source of a module from its path.

A module path names a file below a search root: ``syntax.lambda`` is
``<root>/syntax/lambda.qvr``, or the literate module
``<root>/syntax/lambda.qvr.md``, whose source is the QVR it tangles to
(`quivers.dsl.literate.tangle`). A `ModuleLoader` answers which sources a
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

from quivers.dsl.literate.tangle import LITERATE_SUFFIX, module_stem, read_module_text
from quivers.dsl.modules.identity import (
    SourceModule,
    StatedSignature,
    parse_module_path,
)

MODULE_SUFFIX = ".qvr"
"""The file suffix of a module."""

MODULE_SUFFIXES = (MODULE_SUFFIX, LITERATE_SUFFIX)
"""The file suffixes of a module: QVR source and literate Markdown."""


def _relative_module_parts(relative: Path) -> tuple[str, ...]:
    """The path segments of a module file relative to its root.

    Parameters
    ----------
    relative : Path
        The file's path relative to a search root.

    Returns
    -------
    tuple[str, ...]
        The directories and the file name without its module suffix.
    """
    return (*relative.parts[:-1], module_stem(relative))


class ModuleSource(dx.Model):
    """The source of one module.

    Attributes
    ----------
    identity : SourceModule | StatedSignature
        The module's identity.
    label : str
        The file path (or label) diagnostics name.
    text : str
        The source text.
    file : str | None
        The absolute file path, when the source is a file.
    """

    identity: SourceModule | StatedSignature
    label: str
    text: str
    file: str | None = None

    def line_count(self) -> int:
        """How many lines the source takes in a flat program.

        Returns
        -------
        int
            One more than its line breaks.
        """
        return self.text.count("\n") + 1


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
    """Find modules as ``.qvr`` and ``.qvr.md`` files below search roots.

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
            One source per file ``<root>/<path>.qvr`` or
            ``<root>/<path>.qvr.md``; a root with both provides the module
            twice, which loading refuses as ambiguous.
        """
        found: list[ModuleSource] = []
        for root in self.roots:
            for suffix in MODULE_SUFFIXES:
                candidate = root.joinpath(*path[:-1], path[-1] + suffix)
                if candidate.is_file():
                    found.append(
                        ModuleSource(
                            identity=SourceModule(path=path),
                            label=str(candidate),
                            text=read_module_text(candidate),
                            file=str(candidate),
                        )
                    )
        return tuple(found)

    def available(self) -> tuple[str, ...]:
        """Every module below the roots.

        Returns
        -------
        tuple[str, ...]
            The dotted paths of every ``.qvr`` and ``.qvr.md`` file whose
            relative path is a module path.
        """
        paths: set[str] = set()
        for root in self.roots:
            for suffix in MODULE_SUFFIXES:
                for file in root.rglob("*" + suffix):
                    dotted = ".".join(_relative_module_parts(file.relative_to(root)))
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
                relative = resolved.relative_to(root)
                return parse_module_path(".".join(_relative_module_parts(relative)))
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
                return _relative_module_parts(resolved.relative_to(root))
        raise ValueError(
            f"{file} lies below none of the module roots "
            + ", ".join(str(root) for root in self.roots)
        )


STANDARD_LIBRARY_NAME = "std"
"""The first segment of every module path of the shipped standard library."""

STANDARD_LIBRARY_ROOT = Path(__file__).resolve().parents[2] / "stdlib"
"""The directory the standard library's modules live in, as ``std/...``."""


class StandardLibraryLoader:
    """Find the modules of the standard library that ships with quivers.

    It answers exactly the paths whose first segment is ``std``, from the
    package's own directory, so a module path ``std.semiring`` names the
    shipped module wherever the program is loaded from.

    Parameters
    ----------
    root : Path
        The directory holding ``std/``; the shipped one by default.
    """

    def __init__(self, root: Path = STANDARD_LIBRARY_ROOT) -> None:
        self.files = FileSystemLoader((root,))

    def find(self, path: tuple[str, ...]) -> tuple[ModuleSource, ...]:
        """The shipped source of a standard library module path.

        Parameters
        ----------
        path : tuple[str, ...]
            The module path's segments.

        Returns
        -------
        tuple[ModuleSource, ...]
            The module's source, or nothing for a path outside ``std``.
        """
        if not path or path[0] != STANDARD_LIBRARY_NAME:
            return ()
        return self.files.find(path)

    def available(self) -> tuple[str, ...]:
        """Every module of the standard library.

        Returns
        -------
        tuple[str, ...]
            The dotted paths below ``std``, sorted.
        """
        return tuple(
            path
            for path in self.files.available()
            if path.split(".")[0] == STANDARD_LIBRARY_NAME
        )


class MappingLoader:
    """Hold module sources in memory, keyed by dotted module path.

    Parameters
    ----------
    modules : Mapping[str, str]
        Each dotted module path mapped to its source text.
    label : str
        The prefix of the label each module's diagnostics name.
    labels : Mapping[str, str] or None
        A module's own label by dotted path, in place of the prefixed one:
        the file a module was read from, which its relative table paths
        are read against.
    """

    def __init__(
        self,
        modules: Mapping[str, str],
        *,
        label: str = "<module>",
        labels: Mapping[str, str] | None = None,
    ) -> None:
        self.modules = {parse_module_path(path): text for path, text in modules.items()}
        self.label = label
        self.labels = {
            parse_module_path(path): item for path, item in (labels or {}).items()
        }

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
                label=self.labels.get(path, f"{self.label} {dotted}"),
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
    "MODULE_SUFFIXES",
    "MappingLoader",
    "ModuleLoader",
    "ModuleSource",
]
