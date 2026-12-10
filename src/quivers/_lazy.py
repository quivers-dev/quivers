"""Bind a package's re-exports when they are first used.

A package that re-exports names from its modules declares them as imports
inside an ``if TYPE_CHECKING:`` block of its ``__init__``, which type
checkers and the API documentation read as ordinary imports. At run time
`lazy_package` reads the same imports from the ``__init__``'s syntax tree and
returns the PEP 562 ``__getattr__`` and ``__dir__`` that import a name's
module when the name is first used. Importing one module of a package thus
loads that module's own dependencies and not the whole package, so a package
lower in the import order can use one module of a higher one without
importing the higher package's imports of it.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import didactic.api as dx

from quivers._values import HeldValue

__all__ = ["LazyExport", "lazy_exports", "lazy_package"]

_EXPORTS: dict[str, dict[str, LazyExport]] = {}
"""Each lazy package's re-exports, by the package's name."""


class LazyExport(dx.Model):
    """Where one re-exported name of a package is defined.

    Parameters
    ----------
    module : str
        The absolute name of the module that defines the name.
    attribute : str or None
        The name in that module, or None when the export is the module
        itself (``import quivers.x.y as y``).
    """

    module: str
    attribute: str | None = None


def _is_type_checking(test: ast.expr) -> bool:
    """Whether an ``if`` test is ``TYPE_CHECKING`` or ``typing.TYPE_CHECKING``.

    Parameters
    ----------
    test : ast.expr
        The test of an ``if`` statement.

    Returns
    -------
    bool
        True for the two spellings of the constant.
    """
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _absolute(package: str, level: int, module: str | None) -> str:
    """Resolve the module of a ``from`` import written in a package's init.

    Parameters
    ----------
    package : str
        The package whose ``__init__`` holds the import.
    level : int
        The number of leading dots.
    module : str or None
        The module after the dots.

    Returns
    -------
    str
        The absolute module name.
    """
    if level == 0:
        assert module is not None
        return module
    base = package.split(".")
    base = base[: len(base) - (level - 1)]
    return ".".join([*base, module] if module else base)


def lazy_exports(package: str, source: str) -> dict[str, LazyExport]:
    """Read the re-exports a package's init declares for type checking.

    Parameters
    ----------
    package : str
        The package's absolute name.
    source : str
        The text of its ``__init__``.

    Returns
    -------
    dict of str to LazyExport
        Each name the ``if TYPE_CHECKING:`` blocks of the init's top level
        import, with where it is defined.

    Raises
    ------
    ValueError
        If a block imports with ``*``, which names nothing to bind.
    """
    exports: dict[str, LazyExport] = {}
    for statement in ast.parse(source).body:
        if not (isinstance(statement, ast.If) and _is_type_checking(statement.test)):
            continue
        for node in statement.body:
            if isinstance(node, ast.ImportFrom):
                module = _absolute(package, node.level, node.module)
                for alias in node.names:
                    if alias.name == "*":
                        raise ValueError(
                            f"{package}: a lazy re-export of {module} must name "
                            "what it imports, not '*'"
                        )
                    exports[alias.asname or alias.name] = LazyExport(
                        module=module, attribute=alias.name
                    )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname is None:
                        continue
                    exports[alias.asname] = LazyExport(module=alias.name)
    return exports


def _names_submodule(export: LazyExport, package: str, name: str) -> bool:
    """Whether a re-export is the package's submodule ``name`` itself.

    Parameters
    ----------
    export : LazyExport
        The re-export.
    package : str
        The package's name.
    name : str
        The name it is exported under.

    Returns
    -------
    bool
        True for ``from package import name`` and for
        ``import package.name as name``.
    """
    if export.module == package:
        return export.attribute == name
    return export.attribute is None and export.module == f"{package}.{name}"


class _LazyPackage(ModuleType):
    """A package whose re-exports take precedence over its submodules' names."""

    def __setattr__(self, name: str, value: HeldValue) -> None:
        """Bind a name, unless it binds a submodule over a re-export.

        Parameters
        ----------
        name : str
            The name.
        value : HeldValue
            The value bound to it.
        """
        export = _EXPORTS[self.__name__].get(name)
        if (
            export is not None
            and isinstance(value, ModuleType)
            and value.__name__ == f"{self.__name__}.{name}"
            and not _names_submodule(export, self.__name__, name)
        ):
            return
        super().__setattr__(name, value)


def lazy_package(
    package: str,
) -> tuple[Callable[[str], HeldValue], Callable[[], list[str]]]:
    """Make a package bind its re-exports on first use.

    The package's class becomes one whose re-exports take precedence over
    the bindings of its submodules of the same name.

    Parameters
    ----------
    package : str
        The package's absolute name, its ``__name__``.

    Returns
    -------
    tuple of two callables
        The package's ``__getattr__`` and ``__dir__``.
    """
    module: ModuleType = sys.modules[package]
    assert module.__file__ is not None
    exports = lazy_exports(package, Path(module.__file__).read_text(encoding="utf-8"))
    _EXPORTS[package] = exports
    module.__class__ = _LazyPackage

    def __getattr__(name: str) -> HeldValue:
        """Bind a re-export or a submodule on first access.

        Parameters
        ----------
        name : str
            The attribute asked for.

        Returns
        -------
        HeldValue
            The object the package re-exports under ``name``, or its
            submodule ``name``.

        Raises
        ------
        AttributeError
            If the package neither re-exports nor contains ``name``.
        """
        export = exports.get(name)
        value: HeldValue
        if export is not None and export.module == package:
            # ``from package import submodule`` names a submodule
            value = importlib.import_module(f"{package}.{export.attribute}")
        elif export is not None:
            defining = importlib.import_module(export.module)
            value = (
                defining
                if export.attribute is None
                else getattr(defining, export.attribute)
            )
        elif importlib.util.find_spec(f"{package}.{name}") is not None:
            value = importlib.import_module(f"{package}.{name}")
        else:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        setattr(module, name, value)
        return value

    def __dir__() -> list[str]:
        """List the package's bound names and its re-exports.

        Returns
        -------
        list of str
            The names, sorted.
        """
        return sorted({*vars(module), *exports})

    return __getattr__, __dir__
