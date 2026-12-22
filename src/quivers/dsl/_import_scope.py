"""The root module's names, hidden from the code of the modules it imports.

Static interpretation flattens a module graph into one program
(`quivers.dsl.modules.interpret`). An imported module's declarations get
module-qualified flat names, ``helper:twice``, while the root module's keep
their source names, and a builtin an imported body names (``exp``,
``weight``, ``Normal``) stays the bare name it is written as. The root's
declaration ``exp`` and an imported body's builtin ``exp`` are thus the same
string in the flat program.

An imported module cannot see the root, since the module graph is acyclic,
so a bare name it writes and no module declares never denotes a declaration
of the root. The lowering reads the flat program through an `ImportScope`:
while it lowers code on an imported module's lines, the name tables of
module-level declarations (`ScopedNames`) pass over each root declaration
whose name that code writes for a builtin, and the name reads as the
builtin. The root's own code still reads its declarations before any
builtin, and a root declaration that generic code of an imported functor
is instantiated at stays visible to that code.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from typing import Concatenate, Protocol

import didactic.api as dx

from quivers.dsl.ast_nodes.module import ImportedCode
from quivers.qiec.names import MEMBER_SEPARATOR, split_module


class ImportScope:
    """Which module's code the lowering is reading, and what it can see.

    Parameters
    ----------
    imported : ImportedCode | None
        The imported modules' lines and the builtins their code names, or
        ``None`` for a program without imports, whose code is all the
        root's.
    statements : Iterable[dx.Model]
        The flat program's statements. Each one off the imported lines is
        the root's, and the names it declares are the root's names.
    """

    def __init__(
        self, imported: ImportedCode | None, statements: Iterable[dx.Model]
    ) -> None:
        self.imported_lines = imported.lines if imported is not None else None
        self.reading_import = False
        names: set[str] = set()
        if imported is not None:
            builtins = frozenset(imported.builtins)
            for statement in statements:
                line = getattr(statement, "line", 0)
                if isinstance(line, int) and imported.lines.holds(line):
                    continue
                declared = getattr(statement, "name", None)
                if isinstance(declared, str):
                    names.add(declared)
                several = getattr(statement, "names", None)
                if isinstance(several, tuple):
                    names.update(item for item in several if isinstance(item, str))
            names &= builtins
        # The root's names that imported code writes for a builtin. Only
        # these are hidden: generic code an imported functor declares may
        # be instantiated at a root declaration, which it then names.
        self.shadowing = frozenset(names)

    def hides(self, name: str) -> bool:
        """Whether the code being read cannot see a module-level name.

        Parameters
        ----------
        name : str
            A key of a name table: a flat declaration name, possibly with
            the member path of a declaration it generates.

        Returns
        -------
        bool
            True while imported code is read and the name is a root
            declaration whose name that code writes for a builtin.
        """
        if not self.reading_import or split_module(name)[0] is not None:
            return False
        return name.split(MEMBER_SEPARATOR, 1)[0] in self.shadowing

    @contextmanager
    def reading(self, node: dx.Model) -> Iterator[None]:
        """Read the code of a node's module for the duration of a block.

        A node without a line, or with line 0, is read in whatever module
        encloses it.

        Parameters
        ----------
        node : dx.Model
            The syntax node about to be lowered.

        Yields
        ------
        None
            Control, with the reading module set; the enclosing reading
            module is restored on exit.
        """
        enclosing = self.reading_import
        line = getattr(node, "line", 0)
        if self.imported_lines is not None and isinstance(line, int) and line > 0:
            self.reading_import = self.imported_lines.holds(line)
        try:
            yield
        finally:
            self.reading_import = enclosing


class ReadsModules(Protocol):
    """A lowering that reads a flat program through an `ImportScope`."""

    @property
    def import_scope(self) -> ImportScope:
        """The scope its name tables read through."""
        ...


def in_own_module[S: ReadsModules, N: dx.Model, **P, R](
    method: Callable[Concatenate[S, N, P], R],
) -> Callable[Concatenate[S, N, P], R]:
    """Lower a syntax node in the scope of the module that wrote it.

    Parameters
    ----------
    method : Callable[Concatenate[S, N, P], R]
        A lowering method whose first argument is the node it lowers.

    Returns
    -------
    Callable[Concatenate[S, N, P], R]
        The method, run with its node's module as the reading module.
    """

    @functools.wraps(method)
    def lower(self: S, node: N, /, *args: P.args, **kwargs: P.kwargs) -> R:
        scope = self.import_scope
        if scope.imported_lines is None:
            return method(self, node, *args, **kwargs)
        with scope.reading(node):
            return method(self, node, *args, **kwargs)

    return lower


class ScopedNames[V](MutableMapping[str, V]):
    """A table of module-level declarations, read through an `ImportScope`.

    Entries are stored under their flat names. A lookup made while the
    scope reads imported code passes over the root's entries and reaches
    the prelude's entry of that name, if there is one; a lookup in the
    root's code finds a declaration before the prelude's entry.

    Parameters
    ----------
    scope : ImportScope
        The scope that decides which entries the code being read sees.
    prelude : Mapping[str, V] | None
        Entries every module sees without declaring them, each shadowed
        in the root's code by a declaration of its name.
    """

    def __init__(self, scope: ImportScope, prelude: Mapping[str, V] | None = None):
        self._scope = scope
        self._prelude: Mapping[str, V] = prelude if prelude is not None else {}
        self._entries: dict[str, V] = {}

    def __getitem__(self, name: str) -> V:
        """The entry the code being read sees under a name.

        Parameters
        ----------
        name : str
            The flat name.

        Returns
        -------
        V
            The declaration, or the prelude's entry when there is no
            visible declaration.

        Raises
        ------
        KeyError
            If neither a visible declaration nor the prelude has the name.
        """
        if name in self._entries and not self._scope.hides(name):
            return self._entries[name]
        if name in self._prelude:
            return self._prelude[name]
        raise KeyError(name)

    def __setitem__(self, name: str, value: V) -> None:
        """Declare an entry.

        Parameters
        ----------
        name : str
            Its flat name.
        value : V
            The declaration.
        """
        self._entries[name] = value

    def __delitem__(self, name: str) -> None:
        """Remove a declared entry.

        Parameters
        ----------
        name : str
            Its flat name.

        Raises
        ------
        KeyError
            If no entry is declared under the name.
        """
        del self._entries[name]

    def __iter__(self) -> Iterator[str]:
        """The names the code being read sees.

        Returns
        -------
        Iterator[str]
            The prelude's names in its order, then each visible declared
            name the prelude lacks, in declaration order; a declaration
            shadowing a prelude entry takes the prelude entry's place.
        """
        if not self._scope.reading_import and not self._prelude:
            return iter(self._entries)
        declared = [
            name
            for name in self._entries
            if name not in self._prelude and not self._scope.hides(name)
        ]
        return iter([*self._prelude, *declared])

    def __len__(self) -> int:
        """How many names the code being read sees.

        Returns
        -------
        int
            The number of names `__iter__` yields.
        """
        if not self._scope.reading_import and not self._prelude:
            return len(self._entries)
        return sum(1 for _ in self)

    def declared(self, name: str) -> V | None:
        """The declaration stored under a name, whether or not it is visible.

        Parameters
        ----------
        name : str
            The flat name.

        Returns
        -------
        V | None
            The declaration, or ``None`` when none is stored under the name.
        """
        return self._entries.get(name)


__all__ = ["ImportScope", "ReadsModules", "ScopedNames", "in_own_module"]
