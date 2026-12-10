"""Modules the package imports on first use rather than at its own import.

Importing `quivers` loads neither NumPy nor the modules built on it: the
relation engine, the runtime of relation queries, and exact arithmetic
reach NumPy only when they run. Each such dependency is declared once, at
the top of the module that uses it, as a `lazy_module`, so every deferred
import of the package is found by searching for that one name.

A declaration is typically paired with the eager import for the type
checker, which reads the real module's names and signatures::

    if TYPE_CHECKING:
        from quivers.qiec import _text_relation
    else:
        _text_relation = lazy_module("quivers.qiec._text_relation")
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType


class LazyModule(ModuleType):
    """A named module imported by the first read of one of its attributes.

    The placeholder is not entered in `sys.modules`: until an attribute is
    read, the module is not imported, and once it is, the module in
    `sys.modules` is the one the import system made, shared with every
    ordinary import of the name. Each read of an attribute is a read of
    the real module, so a global the module rebinds is seen as rebound.

    The first read imports through `importlib.import_module`, under the
    import system's own lock for the module. Two threads that read at once
    therefore execute the module once: the second waits for the first to
    finish and then reads the initialized module. A cycle of imports
    between threads is resolved by the import system's deadlock detection
    as for any import, since the placeholder holds no lock of its own.

    Parameters
    ----------
    name : str
        The absolute name of the module.
    """

    def __init__(self, name: str) -> None:
        super().__init__(name)
        object.__setattr__(self, "_LazyModule__target", None)

    def _target(self) -> ModuleType:
        """The real module, imported on the first call.

        Returns
        -------
        types.ModuleType
            The module of the placeholder's name.

        Raises
        ------
        ImportError
            If the module cannot be imported.
        """
        target = object.__getattribute__(self, "_LazyModule__target")
        if target is None:
            target = import_module(object.__getattribute__(self, "__name__"))
            object.__setattr__(self, "_LazyModule__target", target)
        return target

    def __getattr__(self, name: str):
        """Read an attribute of the real module, importing it first.

        Parameters
        ----------
        name : str
            The attribute.

        Returns
        -------
        object
            The module's attribute, of whatever type the module binds.

        Raises
        ------
        ImportError
            If the module cannot be imported.
        AttributeError
            If the module has no such attribute.
        """
        return getattr(self._target(), name)

    def __setattr__(self, name: str, value) -> None:
        """Bind an attribute of the real module, importing it first.

        Parameters
        ----------
        name : str
            The attribute.
        value : object
            Its new value.
        """
        setattr(self._target(), name, value)

    def __delattr__(self, name: str) -> None:
        """Delete an attribute of the real module, importing it first.

        Parameters
        ----------
        name : str
            The attribute.
        """
        delattr(self._target(), name)

    def __dir__(self) -> list[str]:
        """The names of the real module, importing it first.

        Returns
        -------
        list of str
            The module's attribute names.
        """
        return dir(self._target())

    def __repr__(self) -> str:
        """Name the placeholder and whether its module is imported.

        Returns
        -------
        str
            The representation.
        """
        name = object.__getattribute__(self, "__name__")
        loaded = object.__getattribute__(self, "_LazyModule__target") is not None
        return f"<lazy module {name!r} ({'imported' if loaded else 'not imported'})>"

    @property
    def imported(self) -> bool:
        """Whether an attribute read has imported the module.

        Returns
        -------
        bool
            True once the module is imported through the placeholder.
        """
        return object.__getattribute__(self, "_LazyModule__target") is not None


def lazy_module(name: str) -> LazyModule:
    """Declare a module the package imports on the first read of its names.

    Parameters
    ----------
    name : str
        The absolute name of the module.

    Returns
    -------
    LazyModule
        The placeholder; reading any attribute of it imports the module
        and reads the module's attribute.

    Raises
    ------
    ValueError
        If the name is relative.
    """
    if not name or name.startswith("."):
        raise ValueError(f"a lazy module needs an absolute name, not {name!r}")
    return LazyModule(name)


__all__ = ["LazyModule", "lazy_module"]
