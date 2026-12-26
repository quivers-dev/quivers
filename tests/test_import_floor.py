"""The import floor: each package imports alone, and importing loads only what it uses.

The static checks read the module-level import graph of the source tree
(`tests._import_graph`); the dynamic ones import modules in fresh
interpreters, where no earlier import has fixed an order.
"""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import quivers
from quivers._lazy import lazy_exports
from tests._fresh_python import fresh_python
from tests._import_graph import (
    ImportGraph,
    import_graph,
    import_time_effects,
    local_imports,
    strong_components,
)

SRC = Path(quivers.__file__).resolve().parents[1]

FIVE = frozenset({"continuous", "effects", "inference", "dsl", "modeling"})

ABOVE: dict[str, frozenset[str]] = {
    "continuous": frozenset(
        {"effects", "inference", "dsl", "modeling", "transpile", "cli"}
    ),
    "effects": frozenset({"inference", "dsl", "modeling", "cli"}),
    "inference": frozenset({"modeling", "cli"}),
    "dsl": frozenset({"modeling", "inference", "cli"}),
    "modeling": frozenset({"cli", "incremental", "experiments"}),
}
"""The packages each of the five must not load, the ones above it."""

KNOWN_CROSSINGS = frozenset(
    {
        ("quivers.continuous.inline", "quivers.dsl.ast_nodes"),
        ("quivers.continuous.inline", "quivers.dsl.ast_nodes.program_steps"),
        ("quivers.continuous.inline", "quivers.dsl.draw_args"),
        ("quivers.continuous.inline", "quivers.dsl.family_schemas"),
        ("quivers.effects.reparam.neutra", "quivers.inference.guides.flow"),
        ("quivers.transpile", "quivers.dsl"),
        ("quivers.transpile.ir", "quivers.dsl.ast_nodes.let_expressions"),
    }
)
"""The import edges by which `continuous` and `effects` reach a package above.

Inline distributions build from the DSL's draw arguments, the NeuTra
reparameterization trains an inference guide, and conjugacy reads the
transpiler's family table, whose package loads the DSL. None closes a
cycle. The set is exact, so a new crossing fails, and so does one removed
without updating it.
"""


IMPORT_TIME_EFFECTS = frozenset(
    {
        "quivers.dsl.parser.core",
        "quivers.dsl.parser.qiec",
        "quivers.effects.joint_plan",
        "quivers.qiec.effects",
    }
)
"""The modules of lazy packages that register something when imported.

The parse entry module completes the type and expression walker tables,
and imports the QIEC walker module, which adds its own; every parse enters
the first. ``bind_effect_rows`` completes the row type its own module
defines, and the continuous programs import the module that installs the
compiled evaluator when they first need one. Any other registration
in a lazy package would take effect only for callers that happened to
import its module, so the set is exact.
"""


@pytest.fixture(scope="module")
def graph() -> ImportGraph:
    """The import graph of the installed source tree.

    Returns
    -------
    ImportGraph
        The graph.
    """
    return import_graph(SRC)


def _package(module: str) -> str:
    """The subpackage of ``quivers`` a module belongs to.

    Parameters
    ----------
    module : str
        The module's dotted name.

    Returns
    -------
    str
        The second component of the name, or ``""`` for the root.
    """
    parts = module.split(".")
    return parts[1] if len(parts) > 1 else ""


def _fresh_import(module: str, then: str = "") -> tuple[str, frozenset[str]]:
    """Import a module in a fresh interpreter.

    Parameters
    ----------
    module : str
        The module to import.
    then : str
        A statement to run after the import.

    Returns
    -------
    tuple of str and frozenset of str
        The interpreter's error output, empty when the import succeeded,
        and the subpackages of ``quivers`` it loaded.
    """
    env = None
    if sys.platform != "emscripten":
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(SRC), *sys.path])}
    script = (
        f"import sys, {module}\n{then}\n"
        "print(' '.join(sorted({m.split('.')[1] for m in sys.modules "
        "if m.startswith('quivers.')})))"
    )
    done = fresh_python(script, env=env)
    if done.returncode != 0:
        return done.stderr.strip() or f"exit {done.returncode}", frozenset()
    lines = done.stdout.strip().splitlines()
    return "", frozenset(lines[-1].split()) if lines else frozenset()


def _fresh_imports(modules: frozenset[str]) -> dict[str, str]:
    """Import each module in its own fresh interpreter, two at a time.

    Parameters
    ----------
    modules : frozenset of str
        The modules.

    Returns
    -------
    dict of str to str
        Each module whose import failed, with the interpreter's error.
    """
    if sys.platform == "emscripten":
        results = {name: _fresh_import(name) for name in sorted(modules)}
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = dict(
                zip(sorted(modules), pool.map(_fresh_import, sorted(modules)))
            )
    return {module: error for module, (error, _) in results.items() if error}


@pytest.mark.parametrize("package", sorted(FIVE))
def test_each_package_imports_alone(package: str) -> None:
    error, _ = _fresh_import(f"quivers.{package}")
    assert error == ""


def test_root_import_loads_none_of_the_five() -> None:
    error, loaded = _fresh_import("quivers")
    assert error == ""
    assert loaded & FIVE == frozenset()


def test_root_names_resolve_on_use() -> None:
    error, loaded = _fresh_import("quivers", "quivers.Program")
    assert error == ""
    assert "program" in loaded


def test_no_cycle_spans_two_of_the_five(graph: ImportGraph) -> None:
    spanning = [
        sorted(component)
        for component in strong_components(graph)
        if len({_package(m) for m in component} & FIVE) > 1
    ]
    assert spanning == []


def test_modules_on_a_cycle_import_alone(graph: ImportGraph) -> None:
    members = frozenset(
        module
        for component in strong_components(graph)
        if {_package(m) for m in component} & FIVE
        for module in component
    )
    assert members
    assert _fresh_imports(members) == {}


@pytest.mark.slow
def test_modules_the_five_share_import_alone(graph: ImportGraph) -> None:
    shared = frozenset(
        target
        for module, targets in graph.edges.items()
        if _package(module) in FIVE
        for target in targets
        if _package(target) in FIVE - {_package(module)}
    )
    assert _fresh_imports(shared) == {}


def test_lazy_packages_register_nothing_when_imported(graph: ImportGraph) -> None:
    effects = import_time_effects(SRC, frozenset(graph.lazy))
    assert {effect.module for effect in effects} == IMPORT_TIME_EFFECTS
    assert "quivers.dsl.parser.qiec" in graph.reachable("quivers.dsl.parser.core")


def test_programs_run_without_importing_effects() -> None:
    error, loaded = _fresh_import(
        "torch",
        "from quivers.continuous.programs import _evaluator; _evaluator()",
    )
    assert error == ""
    assert "effects" in loaded


def test_no_function_imports_cross_the_five() -> None:
    assert local_imports(SRC, FIVE) == ()


@pytest.mark.parametrize("package", sorted(FIVE))
def test_package_loads_nothing_above_it(graph: ImportGraph, package: str) -> None:
    reached = frozenset(
        target
        for module in graph.edges
        if _package(module) == package
        for target in graph.reachable(module)
    )
    crossings = frozenset(
        (module, target)
        for module in reached
        if _package(module) not in ABOVE[package]
        for target in graph.edges[module]
        if _package(target) in ABOVE[package]
    )
    expected = frozenset(
        (module, target)
        for module, target in KNOWN_CROSSINGS
        if module in reached and _package(target) in ABOVE[package]
    )
    assert crossings == expected


def test_lazy_packages_bind_every_export(graph: ImportGraph) -> None:
    assert graph.lazy
    mismatched: list[str] = []
    for package, exports in graph.lazy.items():
        loaded = importlib.import_module(package)
        for name in getattr(loaded, "__all__", ()):
            if name not in exports:
                mismatched.append(f"{package}.{name} is in __all__ but not declared")
        for name, export in exports.items():
            defining = importlib.import_module(
                f"{package}.{export.attribute}"
                if export.module == package
                else export.module
            )
            leaf = (
                defining
                if export.attribute is None or export.module == package
                else getattr(defining, export.attribute)
            )
            if getattr(loaded, name) is not leaf:
                mismatched.append(f"{package}.{name} is not {export.module}")
            if name not in dir(loaded):
                mismatched.append(f"{package}.{name} is missing from dir()")
    assert mismatched == []


def _write(root: Path, files: dict[str, str]) -> Path:
    """Write a source tree.

    Parameters
    ----------
    root : Path
        The directory to write it under.
    files : dict of str to str
        Each file's path below ``root``, mapped to its text.

    Returns
    -------
    Path
        ``root``.
    """
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


_CYCLE_TREE = {
    "quivers/__init__.py": "",
    "quivers/dsl/__init__.py": (
        "from typing import TYPE_CHECKING\n"
        "from quivers._lazy import lazy_package\n"
        "if TYPE_CHECKING:\n"
        "    from quivers.dsl.a import A\n"
        "__all__ = ['A']\n"
        "__getattr__, __dir__ = lazy_package(__name__)\n"
    ),
    "quivers/dsl/a.py": "from quivers.modeling.b import B\nA = B\n",
    "quivers/modeling/__init__.py": "",
    "quivers/modeling/b.py": (
        "from quivers.dsl import A\n"
        "B = 1\n"
        "def later():\n"
        "    from quivers.dsl.a import A\n"
        "    return A\n"
    ),
}


def test_graph_resolves_a_lazy_export_to_its_module(tmp_path: Path) -> None:
    graph = import_graph(_write(tmp_path, _CYCLE_TREE))
    assert "quivers.dsl.a" in graph.edges["quivers.modeling.b"]
    assert graph.lazy["quivers.dsl"]["A"].module == "quivers.dsl.a"


def test_graph_finds_a_cycle_through_a_lazy_package(tmp_path: Path) -> None:
    graph = import_graph(_write(tmp_path, _CYCLE_TREE))
    assert frozenset({"quivers.dsl.a", "quivers.modeling.b"}) in strong_components(
        graph
    )


def test_graph_reaches_parent_packages(tmp_path: Path) -> None:
    graph = import_graph(_write(tmp_path, _CYCLE_TREE))
    assert "quivers.modeling" in graph.reachable("quivers.modeling.b")
    assert "quivers.modeling" not in graph.edges["quivers.modeling.b"]


def test_scan_finds_a_function_import_across_packages(tmp_path: Path) -> None:
    found = local_imports(_write(tmp_path, _CYCLE_TREE), frozenset({"dsl", "modeling"}))
    assert [(item.module, item.target, item.line) for item in found] == [
        ("quivers.modeling.b", "quivers.dsl.a", 4)
    ]


def test_scan_finds_an_import_time_registration(tmp_path: Path) -> None:
    root = _write(
        tmp_path,
        {
            **_CYCLE_TREE,
            "quivers/dsl/b.py": (
                "from quivers.modeling.b import TABLE, register\n"
                "TABLE['x'] = 1\n"
                "register(2)\n"
                "LOCAL = {}\n"
                "LOCAL['y'] = 3\n"
            ),
        },
    )
    effects = import_time_effects(root, frozenset({"quivers.dsl"}))
    assert [(e.module, e.statement) for e in effects] == [
        ("quivers.dsl.b", "TABLE['x'] = 1"),
        ("quivers.dsl.b", "register(2)"),
    ]
    assert import_time_effects(root, frozenset({"quivers.modeling"})) == ()


def test_scan_ignores_a_function_import_within_a_package(tmp_path: Path) -> None:
    found = local_imports(_write(tmp_path, _CYCLE_TREE), frozenset({"modeling"}))
    assert found == ()


def test_lazy_exports_refuse_a_star_import() -> None:
    source = (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from quivers.qiec.types import *\n"
    )
    with pytest.raises(ValueError, match="must name what it imports"):
        lazy_exports("quivers.example", source)


def test_lazy_exports_read_aliases_and_submodules() -> None:
    source = (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from quivers.qiec.types import REAL as real\n"
        "    from quivers.example import helpers\n"
        "    import quivers.qiec.names as names\n"
        "    import quivers.qiec.module\n"
        "from quivers.qiec.types import TypeExpr\n"
    )
    exports = lazy_exports("quivers.example", source)
    assert {name: (e.module, e.attribute) for name, e in exports.items()} == {
        "real": ("quivers.qiec.types", "REAL"),
        "helpers": ("quivers.example", "helpers"),
        "names": ("quivers.qiec.names", None),
    }


@pytest.fixture
def lazy_example(tmp_path: Path) -> Iterator[str]:
    """A lazy package on the path, removed from the import system afterwards.

    Parameters
    ----------
    tmp_path : Path
        The directory to write it under.

    Yields
    ------
    str
        The package's name.
    """
    _write(
        tmp_path,
        {
            "lazy_example/__init__.py": (
                "from typing import TYPE_CHECKING\n"
                "from quivers._lazy import lazy_package\n"
                "if TYPE_CHECKING:\n"
                "    from lazy_example.leaf import VALUE\n"
                "    from lazy_example import other\n"
                "    from lazy_example.shadow import shadow\n"
                "__getattr__, __dir__ = lazy_package(__name__)\n"
            ),
            "lazy_example/leaf.py": "VALUE = object()\n",
            "lazy_example/other.py": "",
            "lazy_example/extra.py": "",
            "lazy_example/shadow.py": "def shadow():\n    return 1\n",
        },
    )
    sys.path.insert(0, str(tmp_path))
    try:
        yield "lazy_example"
    finally:
        sys.path.remove(str(tmp_path))
        for name in [m for m in sys.modules if m.partition(".")[0] == "lazy_example"]:
            del sys.modules[name]


def test_lazy_package_binds_on_first_use(lazy_example: str) -> None:
    package = importlib.import_module(lazy_example)
    assert f"{lazy_example}.leaf" not in sys.modules
    value = package.VALUE
    assert value is importlib.import_module(f"{lazy_example}.leaf").VALUE
    assert vars(package)["VALUE"] is value


def test_lazy_package_imports_submodules(lazy_example: str) -> None:
    package = importlib.import_module(lazy_example)
    assert package.other is sys.modules[f"{lazy_example}.other"]
    assert package.extra is sys.modules[f"{lazy_example}.extra"]


def test_lazy_package_refuses_an_unknown_name(lazy_example: str) -> None:
    package = importlib.import_module(lazy_example)
    with pytest.raises(AttributeError, match="has no attribute 'missing'"):
        _ = package.missing


def test_lazy_package_lists_its_exports(lazy_example: str) -> None:
    package = importlib.import_module(lazy_example)
    assert {"VALUE", "other"} <= set(dir(package))


def test_lazy_package_keeps_an_export_over_its_namesake_submodule(
    lazy_example: str,
) -> None:
    package = importlib.import_module(lazy_example)
    submodule = importlib.import_module(f"{lazy_example}.shadow")
    assert package.shadow is submodule.shadow
