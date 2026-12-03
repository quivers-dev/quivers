"""Beta normal forms of the meanings on a semantic CCG chart.

A chart item of ``std.grammar.ccg.semantics`` carries its meaning as the
agenda's nested tuple: ``("atom", c)`` for a constant, ``("var", name)``
for a bound name, ``("Var", x)`` for a variable written as such,
``("App", f, a)`` and ``("Lam", ("var", name), body)``. `normal_form`
reads one into de Bruijn form and beta-normalizes it, giving a string that
names the term up to the names of its bound variables.
"""

from __future__ import annotations

from collections.abc import Mapping

type Term = tuple[str | Term, ...]
"""A de Bruijn term: ``("c", name)``, ``("i", index)``, ``("lam", body)``,
or ``("app", function, argument)``; an index is spelled as a string."""


def _read(meaning: tuple[object, ...], depth: int, binders: Mapping[str, int]) -> Term:
    """The de Bruijn term of a chart meaning under ``depth`` binders.

    Parameters
    ----------
    meaning : tuple[object, ...]
        The meaning as the agenda writes it.
    depth : int
        The binders above it.
    binders : Mapping[str, int]
        Each bound name's binder depth.

    Returns
    -------
    Term
        The term.

    Raises
    ------
    ValueError
        If the meaning has a free name or a head the reader has no reading of.
    """
    head = meaning[0]
    if head == "atom":
        return ("c", str(meaning[1]))
    if head == "var":
        name = str(meaning[1])
        if name not in binders:
            raise ValueError(f"the name {name!r} is free")
        return ("i", str(depth - 1 - binders[name]))
    if head == "Var":
        inner = meaning[1]
        assert isinstance(inner, tuple)
        return _read(inner, depth, binders)
    if head == "App":
        function, argument = meaning[1], meaning[2]
        assert isinstance(function, tuple) and isinstance(argument, tuple)
        return ("app", _read(function, depth, binders), _read(argument, depth, binders))
    if head == "Lam":
        bound, body = meaning[1], meaning[2]
        assert isinstance(bound, tuple) and isinstance(body, tuple)
        return ("lam", _read(body, depth + 1, {**binders, str(bound[1]): depth}))
    raise ValueError(f"no reading of a meaning headed {head!r}")


def _index(term: Term) -> int:
    """The index an index term names."""
    spelled = term[1]
    assert isinstance(spelled, str)
    return int(spelled)


def _shift(term: Term, by: int, cutoff: int) -> Term:
    """``term`` with every index at or above ``cutoff`` raised by ``by``."""
    if term[0] == "i":
        index = _index(term)
        return ("i", str(index + by)) if index >= cutoff else term
    if term[0] == "lam":
        body = term[1]
        assert isinstance(body, tuple)
        return ("lam", _shift(body, by, cutoff + 1))
    if term[0] == "app":
        function, argument = term[1], term[2]
        assert isinstance(function, tuple) and isinstance(argument, tuple)
        return ("app", _shift(function, by, cutoff), _shift(argument, by, cutoff))
    return term


def _substitute(term: Term, index: int, value: Term) -> Term:
    """``term`` with ``value`` for the index ``index``, lowering those above."""
    if term[0] == "i":
        found = _index(term)
        if found == index:
            return _shift(value, index, 0)
        return ("i", str(found - 1)) if found > index else term
    if term[0] == "lam":
        body = term[1]
        assert isinstance(body, tuple)
        return ("lam", _substitute(body, index + 1, value))
    if term[0] == "app":
        function, argument = term[1], term[2]
        assert isinstance(function, tuple) and isinstance(argument, tuple)
        return (
            "app",
            _substitute(function, index, value),
            _substitute(argument, index, value),
        )
    return term


def _normalize(term: Term) -> Term:
    """The beta normal form of a term that has one."""
    if term[0] == "lam":
        body = term[1]
        assert isinstance(body, tuple)
        return ("lam", _normalize(body))
    if term[0] == "app":
        function, argument = term[1], term[2]
        assert isinstance(function, tuple) and isinstance(argument, tuple)
        head = _normalize(function)
        if head[0] == "lam":
            body = head[1]
            assert isinstance(body, tuple)
            return _normalize(_substitute(body, 0, argument))
        return ("app", head, _normalize(argument))
    return term


def _render(term: Term) -> str:
    """A term written out, ``λ.`` for an abstraction and ``#k`` for an index."""
    if term[0] == "c":
        return str(term[1])
    if term[0] == "i":
        return f"#{term[1]}"
    if term[0] == "lam":
        body = term[1]
        assert isinstance(body, tuple)
        return f"(λ. {_render(body)})"
    function, argument = term[1], term[2]
    assert isinstance(function, tuple) and isinstance(argument, tuple)
    return f"({_render(function)} {_render(argument)})"


def normal_form(meaning: tuple[object, ...]) -> str:
    """The beta normal form of a closed chart meaning, written out.

    Parameters
    ----------
    meaning : tuple[object, ...]
        The meaning as the agenda writes it.

    Returns
    -------
    str
        Its normal form, the same for meanings equal up to beta reduction
        and the names of bound variables.
    """
    return _render(_normalize(_read(meaning, 0, {})))
