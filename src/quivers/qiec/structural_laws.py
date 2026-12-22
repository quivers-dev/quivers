"""Matching and canonical forms of deduction items modulo structural laws.

A deduction that extends a view from a theory into one of its deduction
signatures is taken modulo the image of the theory's equations. Each
operation ``f`` of the theory is sent to a linear *template* over the
deduction's item terms, such as ``fork(x, y) => fork(plain, x, y)``. Each
equation ``l = r`` becomes a *law* between the template images of its two
sides, and the laws generate a congruence on item terms.

Every law is *permutative*: its two sides contain the same multiset of
operations and the same multiset of variables. An equivalence class is then
finite, and all its members have the same size. This module computes with
the classes without enumerating them.

* A *top decomposition* of a class is an operation and the classes of its
  arguments, ``(f, C1, ..., Ck)``, such that ``f(c1, ..., ck)`` is a member
  for members ``ci`` of ``Ci``. The decompositions of a class are closed
  under law applications at the root, and an application inside an
  argument leaves the argument's class unchanged. So `decompositions`
  closes one decomposition under root applications, matching nested
  operations of a law against the decompositions of the argument
  classes, which are smaller.
* The *canonical member* of a class is its least member in the order that
  compares heads, then arguments from left to right. A member is
  ``tau_f(c1, ..., ck)`` for some decomposition, and the order compares the
  arguments lexicographically, so the least member is the least
  ``tau_f(min C1, ..., min Ck)`` over the decompositions.
* An *occurrence* is a subterm in a hole of an operation image that is not
  itself an image. `StructuralQuotient.label` tags each occurrence of a term
  with a distinct `Occurrence`, and laws move tags with their subterms. Two
  sequences of law applications are identified exactly when they produce the
  same labelled term: a swap followed by its inverse is the empty sequence,
  while a swap of two equal occurrences is a distinct arrangement.
* A *match* of a premise pattern against a class assigns to each variable
  occurrence of the pattern a labelled class, so that the instantiated
  pattern is a member of the labelled class of the item. Matches are
  enumerated through the decompositions and deduplicated as labelled
  classes. Each yields the *member* ``p[canon(theta)]``, the pattern
  instantiated with the canonical members of its erased bindings, which an
  ordinary syntactic matcher binds to exactly those values. Equal members
  of distinct matches are kept, once per match.
* A *conversion* is the list of `StructuralStep` values that turns an item
  into the member of one match. Each step names the law by its flat name,
  the direction, the substitution of the law's variables and the position
  of the rewritten subterm, as the zero-based argument indices from the
  item's root. `StructuralQuotient.apply_step` replays one step and
  refuses a step that its law does not license.

Terms are generic: an application is a tuple whose first element is its
head, and anything else is a leaf. The QIEC `Ground` representation and
the agenda's chart spelling both have this shape. Patterns mark their
variables with `PatternHole`.

References
----------
Equational matching and rewriting modulo permutative theories are treated
in [Baader and Nipkow (1998)](<https://doi.org/10.1017/CBO9781139172752>).
The coherence of the structural isomorphisms of a symmetric monoidal
category, by which two composites are equal when they induce the same
permutation, is [Mac Lane (1963)](<https://www.jstor.org/stable/42744227>).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from itertools import count
from typing import Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE
from quivers.qiec._ground_values import text_ground
from quivers.qiec._models import QiecModel
from quivers.qiec.kinds import TextSort
from quivers.qiec.types import (
    IndexConstructor,
    IndexInstantiation,
    IndexLiteral,
    IndexProduct,
    IndexSum,
    IndexTerm,
    IndexVariable,
)

__all__ = [
    "DEFAULT_CLASS_LIMIT",
    "Direction",
    "PatternHole",
    "Occurrence",
    "StructuralClassLimit",
    "StructuralLaw",
    "StructuralLaws",
    "StructuralMatch",
    "StructuralOperation",
    "StructuralQuotient",
    "StructuralStep",
    "StructuralStepError",
    "Term",
    "TermPattern",
    "ITEM_ROOT",
    "erase",
    "ground_pattern",
    "item_pattern",
    "quotient_of",
]

ITEM_ROOT = ""
"""The head of the term that stands for a judgment item's arguments.

A step's position is a path of argument indices from this root, so its
first index is the argument of the item it rewrites in.
"""

DEFAULT_CLASS_LIMIT = 100_000
"""The default bound on the decompositions explored for one class."""

type Direction = Literal["forward", "backward"]
"""Whether a step rewrites a law's left side to its right, or the converse."""


class PatternHole(QiecModel):
    """A variable of a pattern.

    Parameters
    ----------
    name : str
        The variable.
    """

    name: str


class Occurrence(QiecModel):
    """An occurrence of a term in a hole of an operation image, with its tag.

    Parameters
    ----------
    label : int
        The tag, distinct among the occurrences of one labelled term.
    content : Term
        The occurrence's subterm, itself labelled.
    """

    label: int
    content: Term = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


type Term = int | str | tuple[Term, ...] | Occurrence
"""An item term: an application ``(head, *arguments)`` or a leaf."""

type TermPattern = int | str | tuple[TermPattern, ...] | PatternHole
"""A term with variables."""

type _Witness = (
    tuple[Literal["image"], tuple[str, tuple[Term, ...]], tuple[_Witness | None, ...]]
    | tuple[Literal["node"], tuple[_Witness | None, ...]]
    | tuple[Literal["occurrence"], _Witness | None]
)
"""How a match met a term: the decomposition it chose at each image node."""

type _Binding = dict[str, Term]
"""Values of pattern variables during matching."""


class StructuralClassLimit(ValueError):
    """A class has more decompositions than the declared limit.

    Parameters
    ----------
    message : str
        The diagnostic, naming the class and the limit.
    """


class StructuralStepError(ValueError):
    """A structural step that its law does not license."""


class StructuralOperation(QiecModel):
    """A theory operation sent to a template over a deduction's item terms.

    Parameters
    ----------
    name : str
        The operation.
    origin : str
        The theory that declares it.
    template : IndexTerm
        The item term it is sent to, headed by a constructor, with one
        `IndexVariable` per input of the operation.
    holes : tuple of str
        The template's variables in the order of the operation's inputs.
    """

    name: str
    origin: str
    template: IndexTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    holes: tuple[str, ...] = ()


class StructuralLaw(QiecModel):
    """An equation of a theory, read as a law between item terms.

    Parameters
    ----------
    name : str
        The flat name, ``origin.local``.
    origin : str
        The theory that declares the equation.
    local : str
        The equation's name in that theory.
    variables : tuple of str
        The equation's variables.
    lhs, rhs : IndexTerm
        The template images of the equation's two sides.
    """

    name: str
    origin: str
    local: str
    variables: tuple[str, ...] = ()
    lhs: IndexTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    rhs: IndexTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class StructuralLaws(QiecModel):
    """The structural laws a deduction is taken modulo.

    Parameters
    ----------
    views : tuple of str
        The views the deduction extends, in order.
    theories : tuple of str
        The origin of each view's domain theory, in the same order.
    operations : tuple of StructuralOperation
        The operations and their templates.
    laws : tuple of StructuralLaw
        The selected equations, each with its origin.
    class_limit : int
        The most decompositions one class may have before a run stops.
    """

    views: tuple[str, ...] = ()
    theories: tuple[str, ...] = ()
    operations: tuple[StructuralOperation, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    laws: tuple[StructuralLaw, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    class_limit: int = DEFAULT_CLASS_LIMIT

    def __bool__(self) -> bool:
        """Whether the deduction is taken modulo any operation.

        Returns
        -------
        bool
            ``False`` for the presentation without laws, which the wire
            format omits.
        """
        return bool(self.operations)

    def law(self, name: str) -> StructuralLaw | None:
        """The law with a flat name.

        Parameters
        ----------
        name : str
            The flat name.

        Returns
        -------
        StructuralLaw or None
            The law, or ``None`` when the deduction selects none of that name.
        """
        for law in self.laws:
            if law.name == name:
                return law
        return None


class StructuralStep(QiecModel):
    """One application of a structural law.

    Parameters
    ----------
    law : str
        The law's flat name.
    direction : Direction
        ``"forward"`` rewrites an instance of the left side to the right side.
    substitution : tuple of tuple of str and Term
        The value of each of the law's variables, in the law's order.
    position : tuple of int
        The zero-based argument indices from the item's root to the
        rewritten subterm.
    """

    law: str
    direction: Direction
    substitution: tuple[tuple[str, Term], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    position: tuple[int, ...] = ()

    def inverse(self) -> StructuralStep:
        """The step that undoes this one.

        Returns
        -------
        StructuralStep
            The same law, substitution and position, in the other direction.
        """
        return self.with_(
            direction="backward" if self.direction == "forward" else "forward"
        )

    def under(self, index: int) -> StructuralStep:
        """This step applied inside one argument of a term.

        Parameters
        ----------
        index : int
            The argument.

        Returns
        -------
        StructuralStep
            The step with ``index`` prefixed to its position.
        """
        return self.with_(position=(index, *self.position))


class StructuralMatch(QiecModel):
    """One match of a premise pattern against a class.

    Parameters
    ----------
    member : Term
        The pattern instantiated with the canonical members of its bindings.
    bindings : tuple of tuple of str and Term
        The canonical member bound to each variable, in order of first
        occurrence.
    labelled : tuple of Term
        The labelled value of each variable occurrence, in pattern order:
        the identity of the match, relative to the labelling of the term
        it was found against.
    witness : object
        The decompositions the match chose at each image node, from which
        `StructuralQuotient.conversion` rebuilds its steps.
    """

    member: Term = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    bindings: tuple[tuple[str, Term], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    labelled: tuple[Term, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    witness: _Witness | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )


def ground_pattern(term: IndexTerm) -> TermPattern:
    """The pattern of an index term in the QIEC ground representation.

    Parameters
    ----------
    term : IndexTerm
        A variable, a literal, or a constructor application.

    Returns
    -------
    TermPattern
        A `PatternHole` per variable; a nullary constructor is its name and an
        application is ``(name, *arguments)``, as `Ground` spells them.

    Raises
    ------
    TypeError
        If the term is a sum or product of naturals.
    """
    if isinstance(term, IndexVariable):
        return PatternHole(name=term.name)
    if isinstance(term, IndexLiteral):
        assert isinstance(term.value, int | str)
        if isinstance(term.sort, TextSort):
            assert isinstance(term.value, str)
            return text_ground(term.value)
        return term.value
    if isinstance(term, IndexConstructor):
        if not term.arguments:
            return term.name
        return (term.name, *(ground_pattern(item) for item in term.arguments))
    raise TypeError(f"a structural law has no term {term!r}")


type OrderKey = tuple[
    int, int | str | tuple[OrderKey, ...] | tuple[int | str, OrderKey]
]
"""The key of the total order on terms that canonical members minimize."""


def _order_key(term: Term) -> OrderKey:
    """The key of the total order canonical members minimize.

    Parameters
    ----------
    term : Term
        A term.

    Returns
    -------
    tuple
        Leaves before applications; applications by head, then arguments
        from left to right; an occurrence by its tag, then its content.

    Raises
    ------
    TypeError
        If the term is not a `Term`.
    """
    if isinstance(term, bool):
        return (0, int(term))
    if isinstance(term, int):
        return (0, term)
    if isinstance(term, str):
        return (1, term)
    if isinstance(term, tuple):
        return (2, tuple(_order_key(item) for item in term))
    if isinstance(term, Occurrence):
        return (3, (term.label, _order_key(term.content)))
    raise TypeError(f"{term!r} is not an item term")


def _syntactic(pattern: TermPattern, term: Term, binding: _Binding) -> bool:
    """Match a pattern against a term syntactically, extending a binding.

    Parameters
    ----------
    pattern : TermPattern
        The pattern.
    term : Term
        The term.
    binding : dict
        Values bound so far, extended in place.

    Returns
    -------
    bool
        Whether the term is an instance of the pattern.
    """
    if isinstance(pattern, PatternHole):
        found = binding.get(pattern.name)
        if found is None:
            binding[pattern.name] = term
            return True
        return found == term
    if isinstance(pattern, tuple):
        if not isinstance(term, tuple) or len(term) != len(pattern):
            return False
        return all(
            _syntactic(item, value, binding)
            for item, value in zip(pattern, term, strict=True)
        )
    return pattern == term


def _instantiate(pattern: TermPattern, binding: Mapping[str, Term]) -> Term:
    """Substitute a binding into a pattern.

    Parameters
    ----------
    pattern : TermPattern
        The pattern.
    binding : Mapping
        A value for each of its variables.

    Returns
    -------
    Term
        The instance.
    """
    if isinstance(pattern, PatternHole):
        return binding[pattern.name]
    if isinstance(pattern, tuple):
        return tuple(_instantiate(item, binding) for item in pattern)
    return pattern


def _holes(pattern: TermPattern) -> list[str]:
    """The variable occurrences of a pattern, in order.

    Parameters
    ----------
    pattern : TermPattern
        The pattern.

    Returns
    -------
    list of str
        One name per occurrence.
    """
    if isinstance(pattern, PatternHole):
        return [pattern.name]
    if isinstance(pattern, tuple):
        return [name for item in pattern for name in _holes(item)]
    return []


def _numbered(pattern: TermPattern, counter: Iterator[int]) -> TermPattern:
    """Give each variable occurrence of a pattern its own name.

    Parameters
    ----------
    pattern : TermPattern
        The pattern.
    counter : Iterator of int
        The source of occurrence numbers.

    Returns
    -------
    TermPattern
        The pattern with the ``k``-th occurrence renamed ``"k"``.
    """
    if isinstance(pattern, PatternHole):
        return PatternHole(name=str(next(counter)))
    if isinstance(pattern, tuple):
        return tuple(_numbered(item, counter) for item in pattern)
    return pattern


def _hole_paths(
    pattern: TermPattern, prefix: tuple[int, ...]
) -> Iterator[tuple[int, ...]]:
    """The position of each variable occurrence of a pattern.

    Parameters
    ----------
    pattern : TermPattern
        The pattern.
    prefix : tuple of int
        The position of the pattern itself.

    Yields
    ------
    tuple of int
        Each variable occurrence's position, in order.
    """
    if isinstance(pattern, PatternHole):
        yield prefix
    elif isinstance(pattern, tuple):
        for index, item in enumerate(pattern[1:]):
            yield from _hole_paths(item, (*prefix, index))


def erase(term: Term) -> Term:
    """Remove the occurrence tags of a labelled term.

    Parameters
    ----------
    term : Term
        A labelled term.

    Returns
    -------
    Term
        The same term without tags.
    """
    if isinstance(term, Occurrence):
        return erase(term.content)
    if isinstance(term, tuple):
        return tuple(erase(item) for item in term)
    return term


def _subterm(term: Term, position: tuple[int, ...]) -> Term:
    """The subterm at a position.

    Parameters
    ----------
    term : Term
        The term.
    position : tuple of int
        Zero-based argument indices.

    Returns
    -------
    Term
        The subterm.

    Raises
    ------
    StructuralStepError
        If the position leaves the term.
    """
    for index in position:
        while isinstance(term, Occurrence):
            term = term.content
        if not isinstance(term, tuple) or not 0 <= index < len(term) - 1:
            raise StructuralStepError(f"position {position!r} is not in the item")
        term = term[index + 1]
    return term


def _replaced(term: Term, position: tuple[int, ...], value: Term) -> Term:
    """A term with the subterm at a position replaced.

    Parameters
    ----------
    term : Term
        The term.
    position : tuple of int
        Zero-based argument indices.
    value : Term
        The replacement.

    Returns
    -------
    Term
        The new term.
    """
    if not position:
        return value
    if isinstance(term, Occurrence):
        return Occurrence(
            label=term.label, content=_replaced(term.content, position, value)
        )
    assert isinstance(term, tuple)
    index = position[0] + 1
    return (
        *term[:index],
        _replaced(term[index], position[1:], value),
        *term[index + 1 :],
    )


class StructuralQuotient:
    """Canonical members, matches and conversions modulo permutative laws.

    The caches memoize functions of terms alone (canonical members,
    decompositions, conversion paths, labelled classes, order keys), so
    they stay valid for as long as the quotient lives; a compiled
    deduction keeps one quotient for all its runs, and the caches grow
    with the distinct terms those runs reach.

    Work modulo the laws is part of the run that asks for it: inside
    `metered`, every class member a decomposition reaches, every law
    step tried, and every match attempted spends one unit of the run's
    budget, so a run bounded by fuel is bounded through its quotient
    too.

    Parameters
    ----------
    operations : Sequence of tuple of str, TermPattern and tuple of str
        Each operation's name, its template in the run's term spelling,
        and the template's variables in input order.
    laws : Sequence of tuple of str, TermPattern and TermPattern
        Each law's flat name and the images of its two sides, whose
        variables are the law's.
    class_limit : int
        The most decompositions one class may have.

    Raises
    ------
    ValueError
        If two templates share a head and could match one term.
    """

    def __init__(
        self,
        operations: Sequence[tuple[str, TermPattern, tuple[str, ...]]],
        laws: Sequence[tuple[str, TermPattern, TermPattern]],
        class_limit: int = DEFAULT_CLASS_LIMIT,
    ) -> None:
        self._operations: dict[
            Term, list[tuple[str, TermPattern, tuple[str, ...]]]
        ] = {}
        self._templates: dict[str, tuple[TermPattern, tuple[str, ...]]] = {}
        for name, template, holes in operations:
            if not isinstance(template, tuple) or not template:
                raise ValueError(f"the template of {name!r} is not an application")
            head = template[0]
            if not isinstance(head, (int, str)):
                raise ValueError(f"the head of {name!r} is not a constant")
            self._operations.setdefault(head, []).append((name, template, holes))
            self._templates[name] = (template, holes)
        self._laws = tuple(laws)
        self._by_name = {name: (lhs, rhs) for name, lhs, rhs in self._laws}
        self._variables = {
            name: tuple(dict.fromkeys((*_holes(lhs), *_holes(rhs))))
            for name, lhs, rhs in self._laws
        }
        self.class_limit = class_limit
        self._spend: Callable[[], None] | None = None
        self._keys: dict[Term, OrderKey] = {}
        self._canonical: dict[Term, Term] = {}
        self._decompositions: dict[Term, frozenset[tuple[str, tuple[Term, ...]]]] = {}
        self._paths: dict[Term, tuple[StructuralStep, ...]] = {}
        self._labelled: dict[Term, Term] = {}
        self._premises: dict[TermPattern, tuple[TermPattern, tuple[str, ...]]] = {}
        self._ordered: dict[
            Term, tuple[tuple[tuple[str, tuple[Term, ...]], Term], ...]
        ] = {}
        self.largest_class = 0

    @contextmanager
    def metered(self, spend: Callable[[], None]) -> Iterator[None]:
        """Charge the work of this quotient to a run's budget.

        Parameters
        ----------
        spend : Callable[[], None]
            Spends one unit of the run's budget; it raises when the budget
            is exhausted, which ends the work modulo the laws with it.

        Yields
        ------
        None
            Within the block, quotient work spends through ``spend``; a
            run nested in it charges its own budget until it ends.
        """
        enclosing = self._spend
        self._spend = spend
        try:
            yield
        finally:
            self._spend = enclosing

    def _tick(self) -> None:
        """Spend one unit of the metering run's budget, if one meters."""
        if self._spend is not None:
            self._spend()

    def order_key(self, term: Term) -> OrderKey:
        """The key of a term in the order canonical members minimize.

        Parameters
        ----------
        term : Term
            A term.

        Returns
        -------
        OrderKey
            `_order_key` of the term, memoized for it and its subterms.
        """
        found = self._keys.get(term)
        if found is not None:
            return found
        if isinstance(term, tuple):
            key: OrderKey = (2, tuple(self.order_key(item) for item in term))
        elif isinstance(term, Occurrence):
            key = (3, (term.label, self.order_key(term.content)))
        else:
            key = _order_key(term)
        self._keys[term] = key
        return key

    # -- images -------------------------------------------------------------

    def image(self, term: Term) -> tuple[str, tuple[Term, ...]] | None:
        """The operation a term is an image of, with its arguments.

        Parameters
        ----------
        term : Term
            A term.

        Returns
        -------
        tuple of str and tuple of Term, or None
            The operation and the subterms in its holes, or ``None`` when the
            term is no operation's image.
        """
        if not isinstance(term, tuple) or not term:
            return None
        for name, template, holes in self._operations.get(term[0], ()):
            binding: _Binding = {}
            if _syntactic(template, term, binding):
                return name, tuple(binding[hole] for hole in holes)
        return None

    def build(self, operation: str, arguments: Sequence[Term]) -> Term:
        """The image of an operation applied to arguments.

        Parameters
        ----------
        operation : str
            The operation.
        arguments : Sequence of Term
            One per input.

        Returns
        -------
        Term
            The template with its holes filled.
        """
        template, holes = self._templates[operation]
        return _instantiate(template, dict(zip(holes, arguments, strict=True)))

    # -- classes ------------------------------------------------------------

    def canonical(self, term: Term) -> Term:
        """The canonical member of a term's class.

        Parameters
        ----------
        term : Term
            A term, labelled or not.

        Returns
        -------
        Term
            The least member of its class.

        Raises
        ------
        StructuralClassLimit
            If a class reached has more decompositions than the limit.
        """
        found = self._canonical.get(term)
        if found is not None:
            return found
        self._tick()
        if isinstance(term, Occurrence):
            result: Term = Occurrence(
                label=term.label, content=self.canonical(term.content)
            )
        elif not isinstance(term, tuple):
            result = term
        else:
            inner = tuple(self.canonical(item) for item in term)
            image = self.image(inner)
            if image is None:
                result = inner
            else:
                result = min(
                    (
                        self.build(*decomposition)
                        for decomposition in self.decompositions(inner)
                    ),
                    key=self.order_key,
                )
        self._canonical[term] = result
        self._canonical[result] = result
        return result

    def decompositions(self, term: Term) -> frozenset[tuple[str, tuple[Term, ...]]]:
        """The top decompositions of the class of an image whose arguments are canonical.

        Parameters
        ----------
        term : Term
            An operation image with canonical arguments.

        Returns
        -------
        frozenset of tuple of str and tuple of Term
            Each operation and canonical argument tuple whose image is in
            the class.

        Raises
        ------
        StructuralClassLimit
            If the class has more decompositions than the limit.
        """
        found = self._decompositions.get(term)
        if found is not None:
            return found
        start = self.image(term)
        assert start is not None
        seen = {start}
        queue = deque([start])
        while queue:
            current = queue.popleft()
            for _law, _direction, binding, _witness, target in self._root_steps(
                current
            ):
                self._tick()
                image = self.image(target)
                assert image is not None
                following = (
                    image[0],
                    tuple(self.canonical(item) for item in image[1]),
                )
                if following not in seen:
                    seen.add(following)
                    queue.append(following)
                    if len(seen) > self.class_limit:
                        raise StructuralClassLimit(
                            f"the structural class of {erase(term)!r} has more than "
                            f"{self.class_limit} decompositions, the structural class "
                            "limit; the run stops rather than enumerate it"
                        )
        result = frozenset(seen)
        self.largest_class = max(self.largest_class, len(result))
        for decomposition in result:
            self._decompositions[self.build(*decomposition)] = result
        return result

    def tops(self, term: Term) -> tuple[Term, ...]:
        """One member of a term's class per top decomposition.

        Parameters
        ----------
        term : Term
            A term.

        Returns
        -------
        tuple of Term
            The images of the class's decompositions with canonical
            arguments, or the canonical member alone when the term is no
            operation's image. Every member of the class has the head and
            length of one of these.
        """
        canonical = self.canonical(term)
        if self.image(canonical) is None:
            return (canonical,)
        return tuple(
            self.build(*decomposition)
            for decomposition in self.decompositions(canonical)
        )

    def class_size(self, term: Term) -> int:
        """The number of members of a term's class.

        Parameters
        ----------
        term : Term
            A term.

        Returns
        -------
        int
            The size: a member is one decomposition with members of its
            argument classes, and distinct choices give distinct members.
        """
        if isinstance(term, Occurrence):
            return self.class_size(term.content)
        if not isinstance(term, tuple):
            return 1
        inner = self.canonical(term)
        assert isinstance(inner, tuple)
        if self.image(inner) is None:
            size = 1
            for item in inner:
                size *= self.class_size(item)
            return size
        total = 0
        for _operation, arguments in self.decompositions(inner):
            size = 1
            for item in arguments:
                size *= self.class_size(item)
            total += size
        return total

    def _root_steps(
        self, decomposition: tuple[str, tuple[Term, ...]]
    ) -> Iterator[tuple[str, Direction, _Binding, tuple[_Witness | None, ...], Term]]:
        """Every law application at the root of a decomposition's image.

        Parameters
        ----------
        decomposition : tuple of str and tuple of Term
            An operation with canonical arguments.

        Yields
        ------
        tuple
            The law, the direction, the binding of its variables to
            canonical members, the decompositions chosen in each argument,
            and the rewritten term.
        """
        node = self.build(*decomposition)
        assert isinstance(node, tuple)
        for name, lhs, rhs in self._laws:
            orientations: tuple[tuple[Direction, TermPattern, TermPattern], ...] = (
                ("forward", lhs, rhs),
                ("backward", rhs, lhs),
            )
            for direction, source, target in orientations:
                assert isinstance(source, tuple)
                if len(source) != len(node):
                    continue
                for binding, witnesses in self._children(
                    source, node, {}, 0, (), canonical_variables=True
                ):
                    yield (
                        name,
                        direction,
                        binding,
                        witnesses,
                        _instantiate(target, binding),
                    )

    # -- matching -----------------------------------------------------------

    def _children(
        self,
        pattern: tuple[TermPattern, ...],
        term: tuple[Term, ...],
        binding: _Binding,
        index: int,
        witnesses: tuple[_Witness | None, ...],
        *,
        canonical_variables: bool,
    ) -> Iterator[tuple[_Binding, tuple[_Witness | None, ...]]]:
        """Match the elements of an application from one index on.

        Parameters
        ----------
        pattern : tuple of TermPattern
            The pattern application.
        term : tuple of Term
            An application of the same length.
        binding : dict
            Values bound so far; not modified.
        index : int
            The next element.
        witnesses : tuple
            The witnesses of the elements matched so far.
        canonical_variables : bool
            Whether a repeated variable must have equal canonical members,
            rather than equal values.

        Yields
        ------
        tuple of dict and tuple
            Each extended binding with the witness of every element.
        """
        if index == len(pattern):
            yield binding, witnesses
            return
        for extended, witness in self._match(
            pattern[index],
            term[index],
            binding,
            canonical_variables=canonical_variables,
        ):
            yield from self._children(
                pattern,
                term,
                extended,
                index + 1,
                (*witnesses, witness),
                canonical_variables=canonical_variables,
            )

    def _match(
        self,
        pattern: TermPattern,
        term: Term,
        binding: _Binding,
        *,
        canonical_variables: bool,
    ) -> Iterator[tuple[_Binding, _Witness | None]]:
        """Match a pattern against the class of a term with canonical subterms.

        Parameters
        ----------
        pattern : TermPattern
            The pattern.
        term : Term
            The term, whose subterms are canonical.
        binding : dict
            Values bound so far; not modified.
        canonical_variables : bool
            Whether a repeated variable must have equal canonical members.

        Yields
        ------
        tuple of dict and witness
            Each binding, with the decompositions it chose.
        """
        self._tick()
        if isinstance(pattern, PatternHole):
            found = binding.get(pattern.name)
            if found is None:
                yield {**binding, pattern.name: term}, None
            elif (
                self.canonical(erase(found)) == self.canonical(erase(term))
                if canonical_variables
                else found == term
            ):
                yield binding, None
            return
        if isinstance(term, Occurrence):
            if isinstance(pattern, tuple):
                for extended, witness in self._match(
                    pattern,
                    term.content,
                    binding,
                    canonical_variables=canonical_variables,
                ):
                    yield extended, ("occurrence", witness)
            elif pattern == erase(term):
                yield binding, None
            return
        if not isinstance(pattern, tuple):
            if pattern == term:
                yield binding, None
            return
        if not isinstance(term, tuple):
            return
        if self.image(term) is None:
            if len(term) != len(pattern):
                return
            for extended, witnesses in self._children(
                pattern, term, binding, 0, (), canonical_variables=canonical_variables
            ):
                yield extended, ("node", witnesses)
            return
        for decomposition, member in self._ordered_members(term):
            assert isinstance(member, tuple)
            if len(member) != len(pattern):
                continue
            for extended, witnesses in self._children(
                pattern,
                member,
                binding,
                0,
                (),
                canonical_variables=canonical_variables,
            ):
                yield extended, ("image", decomposition, witnesses)

    def _ordered_members(
        self, term: Term
    ) -> tuple[tuple[tuple[str, tuple[Term, ...]], Term], ...]:
        """The top decompositions of a term's class with their members, ordered.

        Parameters
        ----------
        term : Term
            An operation's image.

        Returns
        -------
        tuple of tuple of decomposition and Term
            Each decomposition of the class with the member it builds, in
            the order of the members, so matches are found in one order.

        Raises
        ------
        StructuralClassLimit
            If the class has more decompositions than the limit.
        """
        found = self._ordered.get(term)
        if found is None:
            found = tuple(
                sorted(
                    (
                        (decomposition, self.build(*decomposition))
                        for decomposition in self.decompositions(term)
                    ),
                    key=lambda pair: self.order_key(pair[1]),
                )
            )
            self._ordered[term] = found
        return found

    def _labelled_canonical(self, term: Term) -> Term:
        """The canonical member of a term's class with its occurrences labelled.

        Parameters
        ----------
        term : Term
            A term without tags.

        Returns
        -------
        Term
            The canonical member of the labelled term's class.

        Raises
        ------
        StructuralClassLimit
            If a class reached has more decompositions than the limit.
        """
        found = self._labelled.get(term)
        if found is None:
            found = self.canonical(self.label(term))
            self._labelled[term] = found
        return found

    def _premise(self, pattern: TermPattern) -> tuple[TermPattern, tuple[str, ...]]:
        """A premise pattern with numbered occurrences, and its variables.

        Parameters
        ----------
        pattern : TermPattern
            A premise pattern.

        Returns
        -------
        tuple of TermPattern and tuple of str
            The pattern with its ``k``-th variable occurrence named ``"k"``,
            and the variable each occurrence stands for, in order.
        """
        found = self._premises.get(pattern)
        if found is None:
            found = (_numbered(pattern, count()), tuple(_holes(pattern)))
            self._premises[pattern] = found
        return found

    def label(self, term: Term) -> Term:
        """Tag each occurrence of a term with a distinct label.

        Parameters
        ----------
        term : Term
            A term without tags.

        Returns
        -------
        Term
            The labelled term, with labels numbered from zero in order.
        """
        counter = count()

        def walk(value: Term, in_hole: bool) -> Term:
            image = self.image(value)
            if image is not None:
                return self.build(
                    image[0], tuple(walk(item, True) for item in image[1])
                )
            if in_hole:
                return Occurrence(label=next(counter), content=walk(value, False))
            if isinstance(value, tuple):
                return tuple(walk(item, False) for item in value)
            return value

        return walk(term, False)

    def members(self, pattern: TermPattern, term: Term) -> tuple[StructuralMatch, ...]:
        """Every match of a pattern against the class of a term.

        Parameters
        ----------
        pattern : TermPattern
            A premise pattern in the run's spelling.
        term : Term
            An item, canonical or not.

        Returns
        -------
        tuple of StructuralMatch
            One per distinct match, in a deterministic order. Two matches
            have equal members when their labelled values differ only in
            occurrences of equal terms.

        Raises
        ------
        StructuralClassLimit
            If a class reached has more decompositions than the limit.
        """
        return tuple(
            StructuralMatch(
                member=_instantiate(pattern, erased),
                bindings=tuple(erased.items()),
                labelled=values,
                witness=witness,
            )
            for values, erased, witness in self._distinct_matches(pattern, term)
        )

    def member_terms(self, pattern: TermPattern, term: Term) -> tuple[Term, ...]:
        """The member of each match of a pattern against the class of a term.

        Parameters
        ----------
        pattern : TermPattern
            A premise pattern in the run's spelling.
        term : Term
            An item, canonical or not.

        Returns
        -------
        tuple of Term
            The `StructuralMatch.member` of each match `members` returns,
            in the same order, without building the matches.

        Raises
        ------
        StructuralClassLimit
            If a class reached has more decompositions than the limit.
        """
        return tuple(
            _instantiate(pattern, erased)
            for _values, erased, _witness in self._distinct_matches(pattern, term)
        )

    def _distinct_matches(
        self, pattern: TermPattern, term: Term
    ) -> Iterator[tuple[tuple[Term, ...], dict[str, Term], _Witness | None]]:
        """The distinct matches of a pattern against the class of a term.

        Parameters
        ----------
        pattern : TermPattern
            A premise pattern in the run's spelling.
        term : Term
            An item, canonical or not.

        Yields
        ------
        tuple of tuple of Term, dict of str to Term, and witness
            The labelled value of each variable occurrence, the canonical
            member bound to each variable, and the decompositions chosen,
            once per distinct tuple of labelled values whose occurrences of
            one variable agree.

        Raises
        ------
        StructuralClassLimit
            If a class reached has more decompositions than the limit.
        """
        numbered, names = self._premise(pattern)
        labelled = self._labelled_canonical(term)
        seen: set[tuple[Term, ...]] = set()
        for binding, witness in self._match(
            numbered, labelled, {}, canonical_variables=False
        ):
            values = tuple(
                self.canonical(binding[str(index)]) for index in range(len(names))
            )
            if values in seen:
                continue
            seen.add(values)
            erased: dict[str, Term] = {}
            consistent = True
            for name, value in zip(names, values, strict=True):
                plain = self.canonical(erase(value))
                if erased.setdefault(name, plain) != plain:
                    consistent = False
                    break
            if consistent:
                yield values, erased, witness

    # -- conversions --------------------------------------------------------

    def conversion(
        self, term: Term, pattern: TermPattern, match: StructuralMatch
    ) -> tuple[StructuralStep, ...]:
        """The steps turning an item into the member of one of its matches.

        Parameters
        ----------
        term : Term
            The item the match was found against.
        pattern : TermPattern
            The premise pattern.
        match : StructuralMatch
            One of ``members(pattern, term)``.

        Returns
        -------
        tuple of StructuralStep
            Steps on terms without tags whose replay from ``term`` gives
            ``match.member``, moving each occurrence as the match does.

        Raises
        ------
        StructuralStepError
            If the steps do not reproduce the member, which would be an
            internal inconsistency.
        """
        labelled = self.label(term)
        found = list(self._to_canonical(labelled))
        current = self.canonical(labelled)
        if match.witness is not None:
            found.extend(self._realize(match.witness, current))
        for step in found[len(self._to_canonical(labelled)) :]:
            current = self.apply_step(current, step)
        # A variable is bound to the canonical member of its value without
        # labels, and the order of labelled terms can pick another member, so
        # each hole is converted from its erased value.
        for path in _hole_paths(pattern, ()):
            found.extend(
                step.with_(position=(*path, *step.position))
                for step in self._to_canonical(erase(_subterm(current, path)))
            )
        steps = tuple(
            step.with_(
                substitution=tuple(
                    (name, erase(value)) for name, value in step.substitution
                )
            )
            for step in found
        )
        replayed = term
        for step in steps:
            replayed = self.apply_step(replayed, step)
        if replayed != match.member:
            raise StructuralStepError(
                f"the conversion of {term!r} reaches {replayed!r}, not {match.member!r}"
            )
        return steps

    def normalization(self, term: Term) -> tuple[StructuralStep, ...]:
        """The steps turning a term into the canonical member of its class.

        Parameters
        ----------
        term : Term
            A term without tags.

        Returns
        -------
        tuple of StructuralStep
            Steps whose replay from ``term`` gives ``canonical(term)``.

        Raises
        ------
        StructuralStepError
            If the steps do not reproduce the canonical member, which would
            be an internal inconsistency.
        StructuralClassLimit
            If a class reached has more decompositions than the limit.
        """
        steps = self._to_canonical(term)
        replayed = term
        for step in steps:
            replayed = self.apply_step(replayed, step)
        if replayed != self.canonical(term):
            raise StructuralStepError(
                f"the normalization of {term!r} reaches {replayed!r}, not its "
                "canonical member"
            )
        return steps

    def _to_canonical(self, term: Term) -> tuple[StructuralStep, ...]:
        """Steps turning a labelled term into its canonical member.

        Parameters
        ----------
        term : Term
            A labelled term.

        Returns
        -------
        tuple of StructuralStep
            Steps with labelled substitutions; positions ignore tags.
        """
        found = self._paths.get(term)
        if found is not None:
            return found
        if isinstance(term, Occurrence):
            result = self._to_canonical(term.content)
            self._paths[term] = result
            return result
        if not isinstance(term, tuple):
            return ()
        steps: list[StructuralStep] = []
        current = list(term)
        for index in range(1, len(term)):
            inner = self._to_canonical(term[index])
            steps.extend(step.under(index - 1) for step in inner)
            current[index] = self.canonical(term[index])
        node: Term = tuple(current)
        start = self.image(node)
        if start is not None:
            start = (start[0], tuple(self.canonical(item) for item in start[1]))
            steps.extend(self._root_path(start))
        result = tuple(steps)
        self._paths[term] = result
        return result

    def _root_path(self, start: tuple[str, tuple[Term, ...]]) -> list[StructuralStep]:
        """Steps from a decomposition's image to the class's canonical member.

        Parameters
        ----------
        start : tuple of str and tuple of Term
            A decomposition with canonical arguments.

        Returns
        -------
        list of StructuralStep
            Root applications, each preceded by the conversions its nested
            pattern needs in the arguments and followed by the conversions
            that make the new arguments canonical.
        """
        goal = self.canonical(self.build(*start))
        parents: dict[
            tuple[str, tuple[Term, ...]],
            tuple[
                tuple[str, tuple[Term, ...]],
                str,
                Direction,
                _Binding,
                tuple[_Witness | None, ...],
                Term,
            ]
            | None,
        ] = {start: None}
        queue = deque([start])
        reached = start if self.build(*start) == goal else None
        while queue and reached is None:
            current = queue.popleft()
            for law, direction, binding, witnesses, target in self._root_steps(current):
                image = self.image(target)
                assert image is not None
                following = (image[0], tuple(self.canonical(item) for item in image[1]))
                if following in parents:
                    continue
                parents[following] = (
                    current,
                    law,
                    direction,
                    binding,
                    witnesses,
                    target,
                )
                if self.build(*following) == goal:
                    reached = following
                    break
                queue.append(following)
        assert reached is not None
        edges = []
        node = reached
        while (edge := parents[node]) is not None:
            edges.append(edge)
            node = edge[0]
        steps: list[StructuralStep] = []
        for current, law, direction, binding, witnesses, target in reversed(edges):
            member = self.build(*current)
            assert isinstance(member, tuple)
            for index, witness in enumerate(witnesses[1:], start=1):
                if witness is not None:
                    steps.extend(
                        step.under(index - 1)
                        for step in self._realize(witness, member[index])
                    )
            steps.append(
                StructuralStep(
                    law=law,
                    direction=direction,
                    substitution=tuple(
                        (name, binding[name]) for name in self._variables[law]
                    ),
                    position=(),
                )
            )
            assert isinstance(target, tuple)
            for index in range(1, len(target)):
                steps.extend(
                    step.under(index - 1) for step in self._to_canonical(target[index])
                )
        return steps

    def _realize(self, witness: _Witness, term: Term) -> list[StructuralStep]:
        """Steps turning a canonical member into the shape a match chose.

        Parameters
        ----------
        witness : witness
            The decompositions the match chose within the term.
        term : Term
            The canonical member the match met.

        Returns
        -------
        list of StructuralStep
            Steps after which the term has the chosen decomposition at
            every image node of the witness.
        """
        steps: list[StructuralStep] = []
        match witness:
            case ("occurrence", inner):
                assert isinstance(term, Occurrence)
                return [] if inner is None else self._realize(inner, term.content)
            case ("image", (operation, arguments), children):
                member = self.build(operation, arguments)
                steps.extend(
                    step.inverse() for step in reversed(self._to_canonical(member))
                )
            case ("node", children):
                member = term
        assert isinstance(member, tuple)
        for index, child in enumerate(children[1:], start=1):
            if child is not None:
                steps.extend(
                    step.under(index - 1)
                    for step in self._realize(child, member[index])
                )
        return steps

    # -- replay -------------------------------------------------------------

    def apply_step(self, term: Term, step: StructuralStep) -> Term:
        """Replay one structural step.

        Parameters
        ----------
        term : Term
            The term before the step.
        step : StructuralStep
            The step.

        Returns
        -------
        Term
            The term after it.

        Raises
        ------
        StructuralStepError
            If the deduction selects no law of that name, the substitution
            does not give each of the law's variables one value, the
            position is not in the term, or the subterm there is not the
            instance of the side the direction rewrites.
        """
        sides = self._by_name.get(step.law)
        if sides is None:
            raise StructuralStepError(
                f"{step.law!r} is not a structural law of this deduction"
            )
        variables = self._variables[step.law]
        names = tuple(name for name, _ in step.substitution)
        if sorted(names) != sorted(variables) or len(set(names)) != len(names):
            raise StructuralStepError(
                f"the substitution of a {step.law!r} step must give "
                f"{', '.join(variables)} one value each"
            )
        lhs, rhs = sides
        source, target = (lhs, rhs) if step.direction == "forward" else (rhs, lhs)
        binding = dict(step.substitution)
        subterm = _subterm(term, step.position)
        expected = _instantiate(source, binding)
        if subterm != expected:
            raise StructuralStepError(
                f"the {step.direction} {step.law!r} step at {list(step.position)} "
                f"expects {expected!r} and finds {subterm!r}"
            )
        return _replaced(term, step.position, _instantiate(target, binding))


def item_pattern(arguments: Sequence[IndexTerm]) -> TermPattern:
    """The pattern of a judgment's arguments, rooted at `ITEM_ROOT`.

    A sum or a product of naturals is a position, which no law rewrites,
    and an instantiation of a term of a syntax is computed by substitution
    from its variables; each stands for a variable of its own here, and
    the caller matches it against the member.

    Parameters
    ----------
    arguments : Sequence of IndexTerm
        The judgment's arguments.

    Returns
    -------
    TermPattern
        ``(ITEM_ROOT, *patterns)``.
    """

    def pattern(term: IndexTerm, path: str) -> TermPattern:
        """The pattern of one argument at a path of the judgment.

        Parameters
        ----------
        term : IndexTerm
            The argument or a subterm of it.
        path : str
            Its position, which names the variable it may stand for.

        Returns
        -------
        TermPattern
            Its pattern.
        """
        if isinstance(term, IndexSum | IndexProduct | IndexInstantiation):
            return PatternHole(name=f"#{path}")
        if isinstance(term, IndexConstructor) and term.arguments:
            return (
                term.name,
                *(
                    pattern(argument, f"{path}.{position}")
                    for position, argument in enumerate(term.arguments)
                ),
            )
        return ground_pattern(term)

    return (
        ITEM_ROOT,
        *(pattern(term, str(index)) for index, term in enumerate(arguments)),
    )


def quotient_of(laws: StructuralLaws) -> StructuralQuotient | None:
    """The quotient of ground item terms by a presentation's laws.

    Parameters
    ----------
    laws : StructuralLaws
        The laws.

    Returns
    -------
    StructuralQuotient or None
        The quotient over terms spelled as `ground_pattern` spells them,
        or ``None`` when there is no operation.
    """
    if not laws.operations:
        return None
    return StructuralQuotient(
        tuple(
            (operation.name, ground_pattern(operation.template), operation.holes)
            for operation in laws.operations
        ),
        tuple(
            (law.name, ground_pattern(law.lhs), ground_pattern(law.rhs))
            for law in laws.laws
        ),
        laws.class_limit,
    )
