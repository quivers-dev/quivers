"""The module-level import graph of the quivers source tree.

An edge runs from a module to each module its top-level statements import.
Imports inside a function or lambda, or under ``if TYPE_CHECKING:``, run
later or never, so they are no edges. A ``from P import n`` reaches ``P``,
the submodule ``P.n`` when there is one, and, when ``P`` binds its
re-exports lazily, the module that defines ``n``.

Importing a module also runs its parent packages first. Those runs are no
edges, since a package init that imports its own submodules while a
submodule is being imported is no cycle Python can fail on, but
`ImportGraph.reachable` follows them, since they load what the inits
import.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from pathlib import Path

import didactic.api as dx

from quivers._lazy import LazyExport, lazy_exports

__all__ = [
    "ImportGraph",
    "ImportTimeEffect",
    "LocalImport",
    "deferred_nodes",
    "import_graph",
    "import_time_effects",
    "local_imports",
    "strong_components",
]


class LocalImport(dx.Model):
    """An import statement inside a function body.

    Parameters
    ----------
    module : str
        The module holding the statement.
    target : str
        The absolute module the statement imports from.
    line : int
        The statement's 1-based line.
    """

    module: str
    target: str
    line: int


class ImportTimeEffect(dx.Model):
    """A top-level statement that changes an object another module owns.

    Parameters
    ----------
    module : str
        The module holding the statement.
    statement : str
        The statement, as source.
    """

    module: str
    statement: str


class ImportGraph(dx.Model):
    """The modules of a source tree and what importing each executes.

    Parameters
    ----------
    edges : dict of str to tuple of str
        Each module's name, mapped to the modules its top-level statements
        import.
    lazy : dict of str to dict of str to LazyExport
        Each package that binds its re-exports lazily, mapped to those
        re-exports.
    """

    edges: dict[str, tuple[str, ...]]
    lazy: dict[str, dict[str, LazyExport]]

    def reachable(self, module: str) -> frozenset[str]:
        """Every module that importing ``module`` loads, itself included.

        Loading a module loads its parent packages, and each module they
        and it import.

        Parameters
        ----------
        module : str
            The module imported first.

        Returns
        -------
        frozenset of str
            The modules reached.
        """
        edges = self.edges
        seen = {module}
        stack = [module]
        while stack:
            current = stack.pop()
            parent = (current.rsplit(".", 1)[0],) if "." in current else ()
            for target in (*edges.get(current, ()), *parent):
                if target not in seen:
                    seen.add(target)
                    stack.append(target)
        return frozenset(seen)


def _module_names(src: Path) -> dict[str, Path]:
    """Name every module of the ``quivers`` package under ``src``.

    Parameters
    ----------
    src : Path
        The directory holding the ``quivers`` package.

    Returns
    -------
    dict of str to Path
        Each module's dotted name, mapped to its file.
    """
    names: dict[str, Path] = {}
    for path in sorted(src.joinpath("quivers").rglob("*.py")):
        parts = list(path.relative_to(src).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        names[".".join(parts)] = path
    return names


def deferred_nodes(tree: ast.Module) -> frozenset[int]:
    """The ids of the nodes that importing a module does not run.

    Parameters
    ----------
    tree : ast.Module
        The module's syntax tree.

    Returns
    -------
    frozenset of int
        The ``id`` of every node inside a function, a lambda, or an
        ``if TYPE_CHECKING:`` block.
    """
    deferred: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            deferred.update(id(inner) for inner in ast.walk(node) if inner is not node)
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            for statement in node.body:
                deferred.update(id(inner) for inner in ast.walk(statement))
    return frozenset(deferred)


def _absolute(module: str, is_package: bool, level: int, name: str | None) -> str:
    """Resolve the module a ``from`` import names.

    Parameters
    ----------
    module : str
        The module holding the import.
    is_package : bool
        Whether ``module`` is a package's ``__init__``.
    level : int
        The number of leading dots.
    name : str or None
        The module after the dots.

    Returns
    -------
    str
        The absolute module name.
    """
    if level == 0:
        assert name is not None
        return name
    base = module.split(".") if is_package else module.split(".")[:-1]
    base = base[: len(base) - (level - 1)]
    return ".".join([*base, name] if name else base)


def _imports(
    module: str, path: Path, tree: ast.Module, deferred: frozenset[int], inside: bool
) -> Iterator[tuple[ast.Import | ast.ImportFrom, str]]:
    """The import statements of a module and the module each names.

    Parameters
    ----------
    module : str
        The module's name.
    path : Path
        Its file.
    tree : ast.Module
        Its syntax tree.
    deferred : frozenset of int
        The nodes its import does not run.
    inside : bool
        Whether to yield the deferred statements instead of the others.

    Yields
    ------
    tuple of ast.Import or ast.ImportFrom, and str
        Each statement, with the absolute module of an ``import`` alias or
        of a ``from`` import.
    """
    is_package = path.name == "__init__.py"
    for node in ast.walk(tree):
        if (id(node) in deferred) != inside:
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node, alias.name
        elif isinstance(node, ast.ImportFrom):
            yield node, _absolute(module, is_package, node.level, node.module)


def import_graph(src: Path) -> ImportGraph:
    """Build the module-level import graph of the ``quivers`` package.

    Parameters
    ----------
    src : Path
        The directory holding the ``quivers`` package.

    Returns
    -------
    ImportGraph
        The graph.
    """
    paths = _module_names(src)
    trees = {
        name: ast.parse(path.read_text(encoding="utf-8"))
        for name, path in paths.items()
    }
    lazy = {
        name: lazy_exports(name, paths[name].read_text(encoding="utf-8"))
        for name, tree in trees.items()
        if paths[name].name == "__init__.py"
        and "lazy_package(__name__)" in ast.unparse(tree)
    }
    edges: dict[str, tuple[str, ...]] = {}
    for name, tree in trees.items():
        targets: set[str] = set()
        for node, target in _imports(
            name, paths[name], tree, deferred_nodes(tree), False
        ):
            targets.add(target)
            if not isinstance(node, ast.ImportFrom):
                continue
            exports: Mapping[str, LazyExport] = lazy.get(target, {})
            for alias in node.names:
                if f"{target}.{alias.name}" in paths:
                    targets.add(f"{target}.{alias.name}")
                elif alias.name in exports:
                    export = exports[alias.name]
                    targets.add(
                        f"{target}.{export.attribute}"
                        if export.module == target
                        else export.module
                    )
        edges[name] = tuple(sorted(t for t in targets if t in paths and t != name))
    return ImportGraph(edges=edges, lazy=lazy)


def local_imports(src: Path, packages: frozenset[str]) -> tuple[LocalImport, ...]:
    """The function-level imports that cross between two of ``packages``.

    Parameters
    ----------
    src : Path
        The directory holding the ``quivers`` package.
    packages : frozenset of str
        Subpackage names of ``quivers``, such as ``"dsl"``.

    Returns
    -------
    tuple of LocalImport
        Each import inside a function of one of the packages that names a
        module of another of them.
    """
    found: list[LocalImport] = []
    for name, path in _module_names(src).items():
        home = name.split(".")[1] if "." in name else ""
        if home not in packages:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        deferred = deferred_nodes(tree)
        type_checking = {
            id(inner)
            for node in ast.walk(tree)
            if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test)
            for inner in ast.walk(node)
        }
        for node, target in _imports(name, path, tree, deferred, True):
            if id(node) in type_checking:
                continue
            parts = target.split(".")
            if (
                parts[0] == "quivers"
                and len(parts) > 1
                and parts[1] in packages - {home}
            ):
                found.append(LocalImport(module=name, target=target, line=node.lineno))
    return tuple(found)


def strong_components(graph: ImportGraph) -> tuple[frozenset[str], ...]:
    """The import cycles of a graph, as its strongly connected components.

    Parameters
    ----------
    graph : ImportGraph
        The graph.

    Returns
    -------
    tuple of frozenset of str
        Every strongly connected component with more than one module.
    """
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[frozenset[str]] = []
    edges = graph.edges
    for root in edges:
        if root in index:
            continue
        # iterative Tarjan: each frame is a module and its next edge
        work: list[tuple[str, int]] = [(root, 0)]
        while work:
            node, edge = work.pop()
            if edge == 0:
                index[node] = low[node] = len(index)
                stack.append(node)
                on_stack.add(node)
            targets = edges.get(node, ())
            if edge < len(targets):
                work.append((node, edge + 1))
                target = targets[edge]
                if target not in index:
                    work.append((target, 0))
                elif target in on_stack:
                    low[node] = min(low[node], index[target])
                continue
            if low[node] == index[node]:
                component: set[str] = set()
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.add(member)
                    if member == node:
                        break
                if len(component) > 1:
                    components.append(frozenset(component))
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
    return tuple(components)


def import_time_effects(
    src: Path, lazy: frozenset[str]
) -> tuple[ImportTimeEffect, ...]:
    """The registrations a module of a lazy package performs when imported.

    A module that fills another module's table or registry when it is
    imported, by assigning into an imported object or by calling an
    imported function as a statement, takes effect only once something
    imports it. A package that loads its modules lazily no longer imports
    it for every caller, so each such module has to be imported by the
    module that reads what it registers.

    Parameters
    ----------
    src : Path
        The directory holding the ``quivers`` package.
    lazy : frozenset of str
        The packages that bind their re-exports lazily.

    Returns
    -------
    tuple of ImportTimeEffect
        Each such statement of a module whose package is in ``lazy``.
    """
    found: list[ImportTimeEffect] = []
    for name, path in _module_names(src).items():
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        if package not in lazy:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = {
            (alias.asname or alias.name).split(".")[0]
            for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in node.names
        }
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AugAssign)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                for target in targets:
                    base = target
                    while isinstance(base, (ast.Subscript, ast.Attribute)):
                        base = base.value
                    if (
                        base is not target
                        and isinstance(base, ast.Name)
                        and base.id in imported
                    ):
                        found.append(
                            ImportTimeEffect(module=name, statement=ast.unparse(node))
                        )
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                base = node.value.func
                while isinstance(base, ast.Attribute):
                    base = base.value
                if isinstance(base, ast.Name) and base.id in imported:
                    found.append(
                        ImportTimeEffect(module=name, statement=ast.unparse(node))
                    )
    return tuple(found)
