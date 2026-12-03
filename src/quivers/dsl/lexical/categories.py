"""Declared category sets: regular sets of terms over a deduction's atoms.

``categories Conj = S, N, Bwd(Conj, Arg)`` declares the least set of terms
holding ``S``, ``N``, and every ``Bwd(c, a)`` with ``c`` in ``Conj`` and
``a`` in ``Arg``. A member names a set (itself or another) wherever it
takes any element of that set, so a declaration is a regular tree grammar
whose nonterminals are the sets. Membership of a term is
decided by recursion on the term; a set is finite when no set reaches
itself through a member, and a finite set is enumerated.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from functools import cached_property
from itertools import product

from quivers.dsl.ast_nodes.lexical import CategorySetDecl
from quivers.dsl.lexical.errors import LexicalError
from quivers.dsl.lexical.terms import Node, Term, Variable, from_object, render


class CategorySets:
    """The category sets of one deduction.

    Parameters
    ----------
    declarations : Iterable[CategorySetDecl]
        The ``categories`` lines.
    is_atom : Callable[[str], bool]
        Whether a name is one of the deduction's atoms.
    owner : str
        The deduction, for diagnostics.

    Raises
    ------
    LexicalError
        If two sets share a name, a set is named like an atom, a member
        names something that is neither an atom nor a set, or a set is a
        member of itself without a constructor in between (so membership
        would not be decided by recursion on terms).
    """

    def __init__(
        self,
        declarations: Iterable[CategorySetDecl],
        is_atom: Callable[[str], bool],
        owner: str,
    ) -> None:
        self.owner = owner
        decls = tuple(declarations)
        self.declarations: dict[str, CategorySetDecl] = {}
        for decl in decls:
            if decl.name in self.declarations:
                raise LexicalError(
                    f"{owner}: category set {decl.name!r} is declared twice",
                    decl.line,
                    decl.col,
                )
            if is_atom(decl.name):
                raise LexicalError(
                    f"{owner}: category set {decl.name!r} is named like an atom",
                    decl.line,
                    decl.col,
                )
            self.declarations[decl.name] = decl
        names = frozenset(self.declarations)
        self.members: dict[str, tuple[Term, ...]] = {}
        for decl in decls:
            members: list[Term] = []
            for expr in decl.members:
                term = from_object(
                    expr,
                    lambda name: is_atom(name) or name in names,
                    owner=f"{owner}: category set {decl.name!r}",
                )
                stray = [
                    variable
                    for variable in _variables(term)
                    if variable not in names and not is_atom(variable)
                ]
                if stray:
                    raise LexicalError(
                        f"{owner}: category set {decl.name!r} names "
                        f"{stray[0]!r}, which is neither an atom nor a category set",
                        decl.line,
                        decl.col,
                    )
                members.append(term)
            self.members[decl.name] = tuple(members)
        self._check_productive()
        self._memo: dict[tuple[str, Term], bool] = {}

    def __contains__(self, name: str) -> bool:
        """Whether a set of that name is declared.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        bool
            Whether it names a set.
        """
        return name in self.declarations

    def _is_reference(self, term: Term) -> str | None:
        """The set a member position names, if any.

        Parameters
        ----------
        term : Term
            A position of a member.

        Returns
        -------
        str | None
            The set, or None.
        """
        if isinstance(term, Node) and not term.args and term.head in self.members:
            return term.head
        return None

    def _check_productive(self) -> None:
        """Refuse a set that reaches itself through bare set members.

        Raises
        ------
        LexicalError
            Naming the cycle.
        """
        edges = {
            name: tuple(
                reference
                for member in members
                if (reference := self._is_reference(member)) is not None
            )
            for name, members in self.members.items()
        }

        def visit(name: str, path: tuple[str, ...]) -> None:
            if name in path:
                cycle = " -> ".join((*path[path.index(name) :], name))
                decl = self.declarations[name]
                raise LexicalError(
                    f"{self.owner}: category set {name!r} contains itself with no "
                    f"constructor in between ({cycle}), so its members are not "
                    "decided by the shape of a category",
                    decl.line,
                    decl.col,
                )
            for target in edges[name]:
                visit(target, (*path, name))

        for name in self.members:
            visit(name, ())

    def require(self, name: str, line: int, col: int) -> None:
        """Refuse a name that is no declared set.

        Parameters
        ----------
        name : str
            The name.
        line : int
            Where it is used.
        col : int
            Where it is used.

        Raises
        ------
        LexicalError
            If no category set has that name.
        """
        if name not in self.members:
            declared = ", ".join(sorted(self.members)) or "none"
            raise LexicalError(
                f"{self.owner}: {name!r} is not a declared category set "
                f"(declared: {declared})",
                line,
                col,
            )

    def contains(self, name: str, term: Term) -> bool:
        """Whether a ground term belongs to a set.

        Parameters
        ----------
        name : str
            The set.
        term : Term
            The term.

        Returns
        -------
        bool
            Membership.
        """
        key = (name, term)
        cached = self._memo.get(key)
        if cached is not None:
            return cached
        result = any(self._matches(member, term) for member in self.members[name])
        self._memo[key] = result
        return result

    def _matches(self, member: Term, term: Term) -> bool:
        """Whether a term is an instance of one member.

        Parameters
        ----------
        member : Term
            The member, whose set references stand for their sets.
        term : Term
            The term.

        Returns
        -------
        bool
            Whether it is.
        """
        reference = self._is_reference(member)
        if reference is not None:
            return self.contains(reference, term)
        if not isinstance(term, Node) or not isinstance(member, Node):
            return False
        if (
            member.head != term.head
            or member.form != term.form
            or len(member.args) != len(term.args)
        ):
            return False
        return all(
            self._matches(m, t) for m, t in zip(member.args, term.args, strict=True)
        )

    @cached_property
    def finite(self) -> frozenset[str]:
        """The sets no set reaches itself from: the finite ones.

        Returns
        -------
        frozenset[str]
            Their names.
        """
        reaches: dict[str, frozenset[str]] = {}

        def references(term: Term) -> set[str]:
            reference = self._is_reference(term)
            if reference is not None:
                return {reference}
            if isinstance(term, Node):
                return {name for a in term.args for name in references(a)}
            return set()

        direct = {
            name: frozenset(r for m in members for r in references(m))
            for name, members in self.members.items()
        }

        def closure(name: str) -> frozenset[str]:
            if name in reaches:
                return reaches[name]
            reaches[name] = frozenset()
            seen: set[str] = set()
            stack = list(direct[name])
            while stack:
                current = stack.pop()
                if current in seen:
                    continue
                seen.add(current)
                stack.extend(direct[current])
            reaches[name] = frozenset(seen)
            return reaches[name]

        return frozenset(name for name in self.members if name not in closure(name))

    def enumerate(self, name: str) -> tuple[Term, ...]:
        """Every member of a finite set, in declaration order.

        Parameters
        ----------
        name : str
            The set.

        Returns
        -------
        tuple[Term, ...]
            Its members, each once.

        Raises
        ------
        LexicalError
            If the set is infinite.
        """
        if name not in self.finite:
            decl = self.declarations[name]
            raise LexicalError(
                f"{self.owner}: category set {name!r} contains itself under a "
                "constructor, so it is infinite and has no list of members",
                decl.line,
                decl.col,
            )
        found: dict[Term, None] = {}
        for member in self.members[name]:
            for term in self._expand(member):
                found.setdefault(term, None)
        return tuple(found)

    def _expand(self, member: Term) -> tuple[Term, ...]:
        """The terms one member of a finite set stands for.

        Parameters
        ----------
        member : Term
            The member.

        Returns
        -------
        tuple[Term, ...]
            The terms.
        """
        reference = self._is_reference(member)
        if reference is not None:
            return self.enumerate(reference)
        assert isinstance(member, Node)
        if not member.args:
            return (member,)
        choices = [self._expand(a) for a in member.args]
        return tuple(member.with_(args=tuple(args)) for args in product(*choices))

    def describe(self, name: str) -> str:
        """Spell a set's declaration.

        Parameters
        ----------
        name : str
            The set.

        Returns
        -------
        str
            ``Name = m1, m2, ...``.
        """
        return f"{name} = " + ", ".join(render(m) for m in self.members[name])


def _variables(term: Term) -> list[str]:
    """The variables of a member as read, in order.

    Parameters
    ----------
    term : Term
        The member.

    Returns
    -------
    list[str]
        The names.
    """
    if isinstance(term, Variable):
        return [term.name]
    assert isinstance(term, Node)
    return [name for a in term.args for name in _variables(a)]


def empty_sets(owner: str) -> CategorySets:
    """No category sets.

    Parameters
    ----------
    owner : str
        The deduction, for diagnostics.

    Returns
    -------
    CategorySets
        The empty collection.
    """
    return CategorySets((), lambda _: False, owner)


def binder_sets(
    binders: Mapping[str, str], sets: CategorySets, line: int, col: int
) -> None:
    """Refuse binders over undeclared sets.

    Parameters
    ----------
    binders : Mapping[str, str]
        Each category variable's set.
    sets : CategorySets
        The deduction's sets.
    line : int
        Where the binders are written.
    col : int
        Where the binders are written.

    Raises
    ------
    LexicalError
        If a set is undeclared.
    """
    for set_name in binders.values():
        sets.require(set_name, line, col)


__all__ = ["CategorySets", "binder_sets", "empty_sets"]
