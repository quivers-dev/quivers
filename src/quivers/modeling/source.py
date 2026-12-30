"""The source a model is compiled from: a root module and the modules it imports.

A model is compiled from a *program source*: the text of its root module,
the text of every module the root imports (directly or through other
imports, including the modules that fill its holes), and the hole fillings
given from outside the program. A program written in one file is the
program source with a root and nothing else, so every model, a fit's
artifact, and a parallel chain's worker rebuild the same flat program the
same way: by interpreting the module graph the sources spell
(`quivers.dsl.modules.interpret`).

A program source is closed: it names no search root, so a fit saved from
it reloads anywhere, and the fit cache identifies the program by its digest
([`program_source_digest`][quivers.incremental.fits.program_source_digest]).
It does record the file each module was read from, when it was read from
one, since a table-backed relation reads its table relative to its
module's file; the files are not part of the program's identity (the
table's content enters the relation's checked identity).
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import cast

import didactic.api as dx

from quivers.dsl import check_module_language
from quivers.dsl.literate.tangle import module_stem
from quivers.dsl.modules import (
    ROOT_MODULE_NAME,
    FlatProgram,
    MappingLoader,
    ModuleGraph,
    ModuleSource,
    SourceLocation,
    SourceModule,
    interpret,
    load_graph,
    load_file_graph,
    load_source_graph,
    module_display,
    module_error,
)
from quivers.qiec.serialization import JsonValue


class ModuleText(dx.Model):
    """The source text of one imported module.

    Parameters
    ----------
    path : str
        The module's dotted path.
    text : str
        Its QVR source (a literate module's tangle).
    """

    path: str
    text: str


class ModuleFile(dx.Model):
    """The file one module of a program was read from.

    Parameters
    ----------
    path : str
        The module's dotted path.
    file : str
        The absolute path of the file (``.qvr`` or ``.qvr.md``).
    """

    path: str
    file: str


class HoleFilling(dx.Model):
    """A hole of the program filled from outside it.

    Parameters
    ----------
    hole : str
        The hole's module path.
    module : str
        The filling module's path.
    """

    hole: str
    module: str


class ProgramSource(dx.Model):
    """The complete source of a program: its root and every module it imports.

    Parameters
    ----------
    root : str
        The root module's source text.
    module_path : str
        The root module's dotted path.
    modules : tuple[ModuleText, ...]
        Every other module of the program, sorted by path.
    links : tuple[HoleFilling, ...]
        The hole fillings given from outside the program, sorted by hole.
    files : tuple[ModuleFile, ...]
        The file each module was read from, for those read from a file,
        sorted by module path; relative table paths are read against them.
    """

    root: str
    module_path: str = ROOT_MODULE_NAME
    modules: tuple[ModuleText, ...] = ()
    links: tuple[HoleFilling, ...] = ()
    files: tuple[ModuleFile, ...] = ()

    @property
    def root_file(self) -> str | None:
        """The file the root module was read from, if it was read from one.

        Returns
        -------
        str or None
            The absolute path.
        """
        return next(
            (item.file for item in self.files if item.path == self.module_path), None
        )

    @classmethod
    def of_text(cls, text: str) -> ProgramSource:
        """The program written as one module's text.

        Parameters
        ----------
        text : str
            The source.

        Returns
        -------
        ProgramSource
            A root with no other modules.
        """
        return cls(root=text)

    @classmethod
    def of_graph(
        cls, graph: ModuleGraph, links: Mapping[str, str] | None = None
    ) -> ProgramSource:
        """The source of a loaded module graph.

        Parameters
        ----------
        graph : ModuleGraph
            The graph, loaded with ``links`` as fillings.
        links : Mapping[str, str] | None
            The hole fillings the graph was loaded with besides its own
            ``link`` statements, hole path to module path.

        Returns
        -------
        ProgramSource
            The root's text, the text of every other source module of the
            graph, and the fillings.
        """
        # Package defaults and workspace overrides have no link statement
        # in these texts. Keep the actual fillings chosen by the loader.
        applied = {
            ".".join(hole.path): module_display(link.filler)
            for hole, link in graph.links.items()
            if link.location.file == "<links>"
        }
        applied.update(links or {})
        modules = tuple(
            sorted(
                (
                    ModuleText(path=".".join(identity.path), text=loaded.source.text)
                    for identity, loaded in graph.loaded.items()
                    if identity != graph.root and isinstance(identity, SourceModule)
                ),
                key=lambda item: item.path,
            )
        )
        files = tuple(
            sorted(
                (
                    ModuleFile(
                        path=module_display(identity),
                        file=str(Path(loaded.source.label).resolve()),
                    )
                    for identity, loaded in graph.loaded.items()
                    if isinstance(identity, SourceModule)
                    and Path(loaded.source.label).is_file()
                ),
                key=lambda item: item.path,
            )
        )
        return cls(
            root=graph.loaded[graph.root].source.text,
            module_path=module_display(graph.root),
            modules=modules,
            links=tuple(
                HoleFilling(hole=hole, module=module)
                for hole, module in sorted(applied.items())
            ),
            files=files,
        )

    @classmethod
    def of_file(
        cls,
        path: str | Path,
        *,
        roots: tuple[str | Path, ...] | None = None,
        links: Mapping[str, str] | None = None,
    ) -> ProgramSource:
        """The source of the program rooted at a module file.

        Parameters
        ----------
        path : str | Path
            A ``.qvr`` or ``.qvr.md`` file.
        roots : tuple[str | Path, ...] | None
            Explicit module search roots. By default a package module
            uses its package build and a loose file uses its directory.
        links : Mapping[str, str] | None
            Hole fillings given from outside the program.

        Returns
        -------
        ProgramSource
            The file's module graph as a closed source.

        Raises
        ------
        OSError
            If a file cannot be read.
        ModuleError
            If the graph does not load or resolve.
        """
        if roots is None:
            from quivers.packages.workspace import load_package_file

            graph = load_package_file(path, links=links)
            if graph is not None:
                return cls.of_graph(graph)
        return cls.of_graph(load_file_graph(path, roots=roots, links=links), links)

    def graph(self) -> ModuleGraph:
        """Load and check the source's module graph.

        Returns
        -------
        ModuleGraph
            The graph rooted at the root module, with the other modules
            read from the source and the fillings applied.

        Raises
        ------
        ModuleError
            If the graph does not load or resolve.
        """
        links = {item.hole: item.module for item in self.links}
        if self.root_file is not None:
            # A file root need not be importable. Recover its segments
            # from the recorded filename without opening the file again.
            file = Path(self.root_file)
            parts = (module_stem(file),)
            for parent in file.parents:
                if ".".join(parts) == self.module_path:
                    root = ModuleSource(
                        identity=SourceModule(path=parts),
                        label=self.root_file,
                        text=self.root,
                    )
                    return load_graph(root, self._loader(), links=links)
                parts = (parent.name, *parts)
        return load_source_graph(
            self.root,
            label=self.root_file or self.module_path,
            module_path=self.module_path,
            loader=self._loader(),
            links=links,
        )

    def _loader(self) -> MappingLoader:
        """The loader of the source's other modules.

        Returns
        -------
        MappingLoader
            Each module's text by path, labelled with its file when read
            from one.
        """
        return MappingLoader(
            {item.path: item.text for item in self.modules},
            labels={
                item.path: item.file
                for item in self.files
                if item.path != self.module_path
            },
        )

    def program(self) -> FlatProgram:
        """Interpret the source's module graph as one flat program, and check it.

        The module layer is checked as compilation checks it: every hole the
        program needs is filled, and signatures, functors, and sealing are
        checked through the checking program.

        Returns
        -------
        FlatProgram
            The flat program.

        Raises
        ------
        ModuleError
            If the graph does not load or resolve, a hole is unfilled, or a
            module does not match its signature.
        CompileError
            If the checking program does not compile.
        """
        label = self.root_file or self.module_path
        flat = interpret(self.graph())
        if flat.unfilled:
            raise module_error(
                "hole-unfilled",
                "the program needs holes no link fills: "
                + ", ".join(".".join(hole.path) for hole in flat.unfilled)
                + "; fill each with `link <hole> = <module>`",
                SourceLocation(file=self.module_path),
            )
        check_module_language(flat, module_name=self.module_path, file_path=label)
        return flat

    def to_json(self) -> str:
        """The source as canonical JSON text, as a fit's artifact and recipe store it.

        Returns
        -------
        str
            The JSON text of `to_data`, keys sorted.
        """
        return json.dumps(self.to_data(), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> ProgramSource:
        """Read a source stored by `to_json`.

        Parameters
        ----------
        text : str
            The stored JSON text.

        Returns
        -------
        ProgramSource
            The source.

        Raises
        ------
        ValueError
            If the text is not a stored program source.
        """
        return cls.from_data(cast(JsonValue, json.loads(text)))

    def to_data(self) -> dict[str, JsonValue]:
        """The source as JSON data, as a fit's artifact stores it.

        Returns
        -------
        dict[str, JsonValue]
            The root, its path, the modules, and the fillings.
        """
        return {
            "root": self.root,
            "module_path": self.module_path,
            "modules": [
                {"path": item.path, "text": item.text} for item in self.modules
            ],
            "links": [
                {"hole": item.hole, "module": item.module} for item in self.links
            ],
            **(
                {
                    "files": [
                        {"path": item.path, "file": item.file} for item in self.files
                    ]
                }
                if self.files
                else {}
            ),
        }

    @classmethod
    def from_data(cls, data: JsonValue) -> ProgramSource:
        """Read a source stored by `to_data`.

        Parameters
        ----------
        data : JsonValue
            The stored data.

        Returns
        -------
        ProgramSource
            The source.

        Raises
        ------
        ValueError
            If the data is not a stored program source.
        """
        if not isinstance(data, dict):
            raise ValueError("a stored program source is an object")
        root, module_path = data.get("root"), data.get("module_path")
        modules, links = data.get("modules"), data.get("links")
        if not (
            isinstance(root, str)
            and isinstance(module_path, str)
            and isinstance(modules, list)
            and isinstance(links, list)
        ):
            raise ValueError(
                "a stored program source needs root, module_path, modules, links"
            )
        texts: list[ModuleText] = []
        for item in modules:
            if not isinstance(item, dict):
                raise ValueError("a stored module is an object")
            path, text = item.get("path"), item.get("text")
            if not isinstance(path, str) or not isinstance(text, str):
                raise ValueError("a stored module has a path and a text")
            texts.append(ModuleText(path=path, text=text))
        fillings: list[HoleFilling] = []
        for item in links:
            if not isinstance(item, dict):
                raise ValueError("a stored filling is an object")
            hole, module = item.get("hole"), item.get("module")
            if not isinstance(hole, str) or not isinstance(module, str):
                raise ValueError("a stored filling has a hole and a module")
            fillings.append(HoleFilling(hole=hole, module=module))
        files: list[ModuleFile] = []
        stored_files = data.get("files", [])
        if not isinstance(stored_files, list):
            raise ValueError("a stored program source's files are a list")
        for item in stored_files:
            if not isinstance(item, dict):
                raise ValueError("a stored module file is an object")
            path, file = item.get("path"), item.get("file")
            if not isinstance(path, str) or not isinstance(file, str):
                raise ValueError("a stored module file has a path and a file")
            files.append(ModuleFile(path=path, file=file))
        return cls(
            root=root,
            module_path=module_path,
            modules=tuple(texts),
            links=tuple(fillings),
            files=tuple(files),
        )


__all__ = ["HoleFilling", "ModuleFile", "ModuleText", "ProgramSource"]
