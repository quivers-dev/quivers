"""Where the gallery's examples live.

A gallery example is either one module, ``docs/examples/source/<stem>.qvr``,
or a package: a directory ``docs/examples/source/<stem>/`` holding a
``qvr.toml`` manifest, whose root module is ``<stem>.qvr`` in that directory
and whose other modules sit below it by module path (``ccg.lexicon`` is
``ccg/lexicon.qvr``). Every test that walks the gallery finds examples
through this module, so a package is compiled, fitted, and transpiled like
a single file.
"""

from __future__ import annotations

from pathlib import Path

from quivers.dsl import load
from quivers.dsl.ast_nodes import Module
from quivers.dsl.modules import interpret, interpret_file
from quivers.packages import load_package_file
from quivers.program import Program
from quivers.stochastic.agenda import DeductionSystem

GALLERY_SOURCE = Path(__file__).resolve().parents[1] / "docs" / "examples" / "source"
"""The directory of the gallery's examples."""

MANIFEST = "qvr.toml"
"""The file that makes a directory of the gallery a package."""


def gallery_stems() -> list[str]:
    """Every gallery example's stem, sorted.

    Returns
    -------
    list[str]
        The stems of the single-module examples and of the packages.
    """
    modules = {path.stem for path in GALLERY_SOURCE.glob("*.qvr")}
    packages = {path.parent.name for path in GALLERY_SOURCE.glob(f"*/{MANIFEST}")}
    return sorted(modules | packages)


def is_package(stem: str) -> bool:
    """Whether an example is a package.

    Parameters
    ----------
    stem : str
        The example's stem.

    Returns
    -------
    bool
        True when ``docs/examples/source/<stem>/qvr.toml`` exists.
    """
    return (GALLERY_SOURCE / stem / MANIFEST).is_file()


def gallery_root(stem: str) -> Path:
    """The root module of an example.

    Parameters
    ----------
    stem : str
        The example's stem.

    Returns
    -------
    Path
        ``<stem>/<stem>.qvr`` for a package, ``<stem>.qvr`` otherwise.

    Raises
    ------
    FileNotFoundError
        If the gallery has no example of that stem.
    """
    path = (
        GALLERY_SOURCE / stem / f"{stem}.qvr"
        if is_package(stem)
        else GALLERY_SOURCE / f"{stem}.qvr"
    )
    if not path.is_file():
        raise FileNotFoundError(f"the gallery has no example {stem!r} ({path})")
    return path


def gallery_module(stem: str) -> Module:
    """An example as one flat module, its imports interpreted.

    Parameters
    ----------
    stem : str
        The example's stem.

    Returns
    -------
    Module
        The flat program of the example's module graph.

    Raises
    ------
    FileNotFoundError
        If the gallery has no example of that stem.
    """
    path = gallery_root(stem)
    graph = load_package_file(path)
    if graph is not None:
        return interpret(graph).module
    return interpret_file(path).module


def gallery_roots() -> list[Path]:
    """Every example's root module, in stem order.

    Returns
    -------
    list[Path]
        One root module per example.
    """
    return [gallery_root(stem) for stem in gallery_stems()]


def program_deductions(program: Program) -> dict[str, DeductionSystem]:
    """A compiled program's deductions, by name.

    Parameters
    ----------
    program : Program
        The compiled program.

    Returns
    -------
    dict[str, DeductionSystem]
        Each deduction the program declares.

    Raises
    ------
    TypeError
        If the program's deductions are not a mapping of deduction systems.
    """
    members = getattr(program, "deductions")
    if not isinstance(members, dict):
        raise TypeError(f"a program's deductions are a dict, not {type(members)}")
    systems: dict[str, DeductionSystem] = {}
    for name, system in members.items():
        if not isinstance(name, str) or not isinstance(system, DeductionSystem):
            raise TypeError(
                f"the program's deduction {name!r} is not a DeductionSystem"
            )
        systems[name] = system
    return systems


def gallery_deduction(stem: str, name: str) -> DeductionSystem:
    """One deduction of a gallery example, compiled.

    Parameters
    ----------
    stem : str
        The example's stem.
    name : str
        The deduction's name.

    Returns
    -------
    DeductionSystem
        The compiled deduction.

    Raises
    ------
    KeyError
        If the example declares no deduction of that name.
    """
    return program_deductions(load(gallery_root(stem)))[name]
