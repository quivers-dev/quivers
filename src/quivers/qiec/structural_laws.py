"""Matching and canonical forms of deduction items modulo structural laws.

A deduction that extends a view from a theory into one of its deduction
signatures is taken modulo the image of the theory's equations. Each
operation ``f`` of the theory is sent to a linear *template* over the
deduction's item terms, such as ``fork(x, y) => fork(plain, x, y)``. Each
equation ``l = r`` becomes a *law* between the template images of its two
sides, and the laws generate a congruence on item terms.

A law is *permutative* when its two sides contain the same multiset of
operations and the same multiset of variables. The classes of the
permutative laws are finite, and all members of a class have the same size.
A law is a *unit law* when one side is a variable ``x`` and the other the
image of a binary operation applied to ``x`` and to the image of a constant,
the *unit*: ``f(e, x) = x`` or ``f(x, e) = x``. No other law is admitted. This
module computes with the classes without enumerating them.

* A *top decomposition* of a class is an operation and the classes of its
  arguments, ``(f, C1, ..., Ck)``, such that ``f(c1, ..., ck)`` is a member
  for members ``ci`` of ``Ci``. The decompositions of a class are closed
  under law applications at the root, and an application inside an
  argument leaves the argument's class unchanged. So `decompositions`
  closes one decomposition under root applications, matching nested
  operations of a law against the decompositions of the argument
  classes, which are smaller.
* An operation is *recognized* when it is binary and the laws that mention
  it are exactly its associativity, its commutativity or both, mentioning
  no other operation. The canonical member of its class is the standard
  normal form modulo those laws: nested applications are flattened, their
  canonical arguments sorted (with commutativity) in the order that
  compares heads, then arguments from left to right, and nested to the
  right (with associativity), in ``O(n log n)`` comparisons. Its
  decompositions are generated as the splits of the flattened arguments,
  and a normalization rotates the application to the right and sorts it
  by adjacent exchanges. Terms with bound variables are spelled with de
  Bruijn indices, so the order respects alpha-equivalence.
* For any other operation the *canonical member* of a class is its least
  member in that order. A member is ``tau_f(c1, ..., ck)`` for some
  decomposition, and the order compares the arguments lexicographically,
  so the least member is the least ``tau_f(min C1, ..., min Ck)`` over the
  decompositions, enumerated up to the class limit with every step
  charged to the metering run.
* A unit law is read as the reduction of ``f(e, x)`` to ``x``. The reductions
  terminate, since each removes one operation, and a term has one *reduced*
  form, in which no unit law applies. The canonical member of a class is the
  canonical member, modulo the permutative laws, of its reduced form. This is
  one term per class exactly when the reductions respect the permutative
  laws, which `StructuralQuotient.incoherence` decides: every law, under
  every assignment of units to its variables, reduces to two terms equal
  modulo the permutative laws, and a left and a right unit of one operation
  are one constant.
* A *match* modulo unit laws need not decompose a class through units, which
  would not end. A pattern has finitely many *unit instances*: at each place
  where some assignment of constants to its variables makes a unit law apply,
  either the variables take those constants and the pattern reduces, or they
  do not. A reduced class is matched against the reduced pattern of each
  instance modulo the permutative laws, and a match that takes an excluded
  assignment is dropped, so each match arises from one instance.
* An *occurrence* is a subterm in a hole of an operation image that is not
  itself an image. The image of a constant is an image, so it is no
  occurrence, and inserting or removing a unit moves no occurrence. `StructuralQuotient.label` tags each occurrence of a term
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
from itertools import count, product
from typing import Literal, cast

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
    "UnitIncoherence",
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

type _Shape = str | tuple[str, tuple[_Shape, ...]]
"""A law side read through the templates: a variable, or an operation of shapes."""

type _Part = Literal["any", "leaf", "compound"]
"""What a pattern argument admits of a recognized operation's argument.

``leaf`` admits a term that is not an image of the operation, ``compound``
one that is, and ``any`` either.
"""


class _Structure(QiecModel):
    """An operation whose laws are recognized as associativity and commutativity.

    Parameters
    ----------
    operation : str
        The binary operation.
    associativity : str or None
        The law ``f(f(x, y), z) = f(x, f(y, z))``, in either orientation.
    nesting : Direction
        The direction of the associativity law that nests to the right.
    commutativity : str or None
        The law ``f(x, y) = f(y, x)``.
    first, second : tuple of int
        The positions of the operation's two inputs in its template.
    """

    operation: str
    associativity: str | None = None
    nesting: Direction = "forward"
    commutativity: str | None = None
    first: tuple[int, ...] = ()
    second: tuple[int, ...] = ()


class _Unit(QiecModel):
    """A unit law of a binary operation, oriented to remove the unit.

    Parameters
    ----------
    law : str
        The law's flat name.
    removal : Direction
        The direction that rewrites ``f(e, x)`` or ``f(x, e)`` to ``x``.
    variable : str
        The law's variable.
    operation : str
        The operation.
    slot : int
        The input that holds the unit, 0 or 1.
    term : Term
        The unit, the image of a constant.
    """

    law: str
    removal: Direction
    variable: str
    operation: str
    slot: int
    term: Term = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


type _Removal = tuple[tuple[int, ...], _Unit, Term | TermPattern]
"""A unit removed from a term: where, by which law, and the argument kept."""


class _UnitInstance(QiecModel):
    """A pattern with constants assigned to some variables, reduced by the unit laws.

    Parameters
    ----------
    pattern : TermPattern
        The reduced pattern.
    assigned : tuple of tuple of str and Term
        The variables it assigns, with their constants.
    excluded : tuple of tuple of tuple of str and Term
        Assignments under which a unit law would still apply. A match that
        takes one of them whole belongs to another instance.
    """

    pattern: TermPattern = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    assigned: tuple[tuple[str, Term], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    excluded: tuple[tuple[tuple[str, Term], ...], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class UnitIncoherence(QiecModel):
    """A law that the unit laws do not respect.

    Parameters
    ----------
    law : str
        The law's flat name.
    reason : str
        What the unit laws make of it.
    """

    law: str
    reason: str


class StructuralClassLimit(ValueError):
    """A class has more decompositions than the declared limit.

    Its message names the class and the limit.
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
    reduced : TermPattern
        The pattern of the unit instance the match arises from; the premise
        pattern itself without unit laws.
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
    reduced: TermPattern = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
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


def _leaf(variable: str) -> str:
    """A leaf that stands for a law's variable and is no term of a deduction.

    Parameters
    ----------
    variable : str
        The variable.

    Returns
    -------
    str
        The leaf.
    """
    return f"\0{variable}"


def _rendered(term: Term) -> str:
    """A term as a diagnostic writes it.

    Parameters
    ----------
    term : Term
        A term, in which a law's variable may stand as a leaf.

    Returns
    -------
    str
        The term as an application, its atoms and variables by name.
    """
    if isinstance(term, Occurrence):
        return _rendered(term.content)
    if not isinstance(term, tuple):
        return str(term).removeprefix("\0")
    if len(term) == 2 and term[0] == "atom":
        return _rendered(term[1])
    return f"{_rendered(term[0])}({', '.join(_rendered(item) for item in term[1:])})"


def _assign(pattern: TermPattern, values: Mapping[str, Term]) -> TermPattern:
    """A pattern with some of its variables replaced by terms.

    Parameters
    ----------
    pattern : TermPattern
        The pattern.
    values : Mapping of str to Term
        The replaced variables' terms.

    Returns
    -------
    TermPattern
        The pattern; variables without a value stay.
    """
    if isinstance(pattern, PatternHole):
        return cast(TermPattern, values.get(pattern.name, pattern))
    if isinstance(pattern, tuple):
        return tuple(_assign(item, values) for item in pattern)
    return pattern


def _instance_assignment(
    side: TermPattern, pattern: TermPattern, assignment: dict[str, Term]
) -> dict[str, Term] | None:
    """The least assignment of ground terms that makes a pattern an instance of a side.

    Parameters
    ----------
    side : TermPattern
        A linear pattern with one variable, which any subpattern instantiates.
    pattern : TermPattern
        The pattern, whose variables are assigned.
    assignment : dict of str to Term
        The assignments so far, extended in place.

    Returns
    -------
    dict of str to Term or None
        The assignment, or ``None`` when no assignment does.
    """
    if isinstance(side, PatternHole):
        return assignment
    if isinstance(pattern, PatternHole):
        if _holes(side):
            return None
        value = _instantiate(side, {})
        return (
            assignment if assignment.setdefault(pattern.name, value) == value else None
        )
    if isinstance(side, tuple) and isinstance(pattern, tuple):
        if len(side) != len(pattern):
            return None
        for part, item in zip(side, pattern, strict=True):
            if _instance_assignment(part, item, assignment) is None:
                return None
        return assignment
    return assignment if side == pattern else None


def _heads(pattern: TermPattern) -> set[int | str]:
    """The heads of the applications in a pattern.

    Parameters
    ----------
    pattern : TermPattern
        The pattern.

    Returns
    -------
    set of int or str
        The constant head of every application in it.
    """
    if not isinstance(pattern, tuple) or not pattern:
        return set()
    found: set[int | str] = set()
    head = pattern[0]
    if isinstance(head, (int, str)):
        found.add(head)
    for item in pattern:
        found |= _heads(item)
    return found


def _template_arguments(
    template: TermPattern, pattern: TermPattern
) -> dict[str, TermPattern] | None:
    """The subpatterns in the holes of a template, when a pattern is its image.

    Parameters
    ----------
    template : TermPattern
        A linear template.
    pattern : TermPattern
        A pattern.

    Returns
    -------
    dict of str to TermPattern, or None
        The subpattern at each hole, or ``None`` when the pattern does not
        have the template's constants at the template's positions.
    """
    if isinstance(template, PatternHole):
        return {template.name: pattern}
    if isinstance(template, tuple):
        if not isinstance(pattern, tuple) or len(pattern) != len(template):
            return None
        found: dict[str, TermPattern] = {}
        for item, value in zip(template, pattern, strict=True):
            inner = _template_arguments(item, value)
            if inner is None:
                return None
            found |= inner
        return found
    return {} if template == pattern else None


def _unifiable(template: TermPattern, pattern: TermPattern) -> bool:
    """Whether a template and a pattern have a common instance.

    Parameters
    ----------
    template : TermPattern
        A linear template.
    pattern : TermPattern
        A pattern.

    Returns
    -------
    bool
        Whether they agree wherever both are not variables.
    """
    if isinstance(template, PatternHole) or isinstance(pattern, PatternHole):
        return True
    if isinstance(template, tuple):
        return (
            isinstance(pattern, tuple)
            and len(pattern) == len(template)
            and all(
                _unifiable(item, value)
                for item, value in zip(template, pattern, strict=True)
            )
        )
    return template == pattern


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
    """Canonical members, matches and conversions modulo structural laws.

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
        If the template of an operation with inputs is not an application
        headed by a constant, or a law with a variable as a side is no
        unit law.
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
        self._constants: dict[Term, str] = {}
        for name, template, holes in operations:
            if not holes:
                self._constants[_instantiate(template, {})] = name
                self._templates[name] = (template, holes)
                continue
            if not isinstance(template, tuple) or not template:
                raise ValueError(f"the template of {name!r} is not an application")
            head = template[0]
            if not isinstance(head, (int, str)):
                raise ValueError(f"the head of {name!r} is not a constant")
            self._operations.setdefault(head, []).append((name, template, holes))
            self._templates[name] = (template, holes)
        self._laws = tuple(
            law
            for law in laws
            if not any(isinstance(side, PatternHole) for side in law[1:])
        )
        self._units: dict[str, tuple[_Unit, ...]] = {}
        for law in laws:
            if law not in self._laws:
                unit = self._read_unit(*law)
                self._units[unit.operation] = (
                    *self._units.get(unit.operation, ()),
                    unit,
                )
        self._by_name = {name: (lhs, rhs) for name, lhs, rhs in laws}
        self._variables = {
            name: tuple(dict.fromkeys((*_holes(lhs), *_holes(rhs))))
            for name, lhs, rhs in laws
        }
        self._reductions: dict[
            TermPattern | Occurrence, tuple[Term | TermPattern, tuple[_Removal, ...]]
        ] = {}
        self._instances: dict[TermPattern, tuple[_UnitInstance, ...]] = {}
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
        self._splits: dict[
            tuple[Term, _Part, _Part],
            tuple[tuple[tuple[str, tuple[Term, ...]], Term], ...],
        ] = {}
        self._multisets: dict[Term, tuple[tuple[Term, ...], tuple[Term, ...]]] = {}
        self.largest_class = 0
        self._structures = self._recognize()

    # -- unit laws ----------------------------------------------------------

    def _read_unit(self, name: str, lhs: TermPattern, rhs: TermPattern) -> _Unit:
        """Read a law with a variable as a side as a unit law.

        Parameters
        ----------
        name : str
            The law's flat name.
        lhs, rhs : TermPattern
            Its sides.

        Returns
        -------
        _Unit
            The unit law.

        Raises
        ------
        ValueError
            If the other side is not a binary operation of the variable and
            the image of a constant.
        """
        removal: Direction = "forward" if isinstance(rhs, PatternHole) else "backward"
        kept, applied = (rhs, lhs) if removal == "forward" else (lhs, rhs)
        assert isinstance(kept, PatternHole)
        if isinstance(applied, tuple) and applied:
            for operation, template, holes in self._operations.get(applied[0], ()):
                arguments = _template_arguments(template, applied)
                if arguments is None or len(holes) != 2:
                    continue
                for slot in (0, 1):
                    unit, other = arguments[holes[slot]], arguments[holes[1 - slot]]
                    if other == kept and unit in self._constants:
                        return _Unit(
                            law=name,
                            removal=removal,
                            variable=kept.name,
                            operation=operation,
                            slot=slot,
                            term=cast(Term, unit),
                        )
        raise ValueError(
            f"the structural law {name!r} has a variable as a side and is no unit law"
        )

    def _reduction(
        self, term: TermPattern | Occurrence
    ) -> tuple[Term | TermPattern, tuple[_Removal, ...]]:
        """A term with every unit removed, and where each was.

        Parameters
        ----------
        term : TermPattern or Occurrence
            A term, labelled or not, or a pattern, whose variables are read
            as leaves.

        Returns
        -------
        tuple of Term or TermPattern and tuple of _Removal
            The reduced form, and the removals that lead to it, the
            innermost first.
        """
        if not self._units or not isinstance(term, (tuple, Occurrence)):
            return term, ()
        found = self._reductions.get(term)
        if found is not None:
            return found
        self._tick()
        reduced: Term | TermPattern
        if isinstance(term, Occurrence):
            content, removals = self._reduction(cast(TermPattern, term.content))
            reduced = Occurrence(label=term.label, content=cast(Term, content))
        else:
            children: list[TermPattern] = []
            removals = ()
            for index, item in enumerate(term):
                child, inner = self._reduction(item)
                children.append(cast(TermPattern, child))
                removals += tuple(
                    ((index - 1, *position), unit, kept)
                    for position, unit, kept in inner
                )
            reduced = tuple(children)
            image = self.image(cast(Term, reduced))
            for unit in () if image is None else self._units.get(image[0], ()):
                assert image is not None
                if image[1][unit.slot] == unit.term:
                    reduced = image[1][1 - unit.slot]
                    removals += (((), unit, reduced),)
                    break
        self._reductions[term] = reduced, removals
        return reduced, removals

    def _reduced(self, term: Term) -> tuple[Term, tuple[StructuralStep, ...]]:
        """A term's reduced form, with the unit-law steps that lead to it.

        Parameters
        ----------
        term : Term
            The term.

        Returns
        -------
        tuple of Term and tuple of StructuralStep
            The reduced form and the steps from the term to it.
        """
        reduced, removals = self._reduction(cast(TermPattern, term))
        return cast(Term, reduced), tuple(
            StructuralStep(
                law=unit.law,
                direction=unit.removal,
                substitution=((unit.variable, cast(Term, kept)),),
                position=position,
            )
            for position, unit, kept in removals
        )

    def _redexes(self, pattern: TermPattern) -> Iterator[dict[str, Term]]:
        """The assignments of constants under which a unit law applies in a pattern.

        Parameters
        ----------
        pattern : TermPattern
            A reduced pattern.

        Yields
        ------
        dict of str to Term
            For each application in the pattern and each unit law, the least
            assignment that makes the application an instance of the law's
            side with the unit, if there is one.
        """
        if not isinstance(pattern, tuple) or not pattern:
            return
        for units in self._units.values():
            for unit in units:
                template, holes = self._templates[unit.operation]
                assignment = _instance_assignment(
                    _assign(template, {holes[unit.slot]: unit.term}),
                    pattern,
                    {},
                )
                if assignment:
                    yield assignment
        for item in pattern:
            yield from self._redexes(item)

    def _unit_instances(self, pattern: TermPattern) -> tuple[_UnitInstance, ...]:
        """The unit instances of a pattern, which partition its instances.

        Every assignment of reduced terms to the pattern's variables extends
        exactly one unit instance, and the reduced form of the instantiated
        pattern is then the instantiated reduced pattern.

        Parameters
        ----------
        pattern : TermPattern
            The pattern.

        Returns
        -------
        tuple of _UnitInstance
            The instances, those with fewer constants last.
        """
        if not self._units:
            return (_UnitInstance(pattern=pattern),)
        found = self._instances.get(pattern)
        if found is not None:
            return found
        instances: list[_UnitInstance] = []
        pending = [_UnitInstance(pattern=pattern)]
        while pending:
            self._tick()
            instance = pending.pop()
            reduced = cast(TermPattern, self._reduction(instance.pattern)[0])
            redex = next(
                (
                    assignment
                    for assignment in self._redexes(reduced)
                    if not any(
                        set(barred) <= set(assignment.items())
                        for barred in instance.excluded
                    )
                ),
                None,
            )
            if redex is None:
                instances.append(instance.with_(pattern=reduced))
                continue
            pending.append(
                instance.with_(
                    pattern=reduced,
                    excluded=(*instance.excluded, tuple(redex.items())),
                )
            )
            # An exclusion the assignment meets in part bars the rest of
            # itself, and one it contradicts bars nothing.
            excluded = tuple(
                tuple(pair for pair in barred if pair[0] not in redex)
                for barred in instance.excluded
                if all(redex.get(name, value) == value for name, value in barred)
            )
            assert all(excluded)
            pending.append(
                _UnitInstance(
                    pattern=_assign(reduced, redex),
                    assigned=(*instance.assigned, *redex.items()),
                    excluded=excluded,
                )
            )
        result = tuple(instances)
        self._instances[pattern] = result
        return result

    def unit_patterns(self, pattern: TermPattern) -> tuple[TermPattern, ...]:
        """The reduced forms of a pattern under each assignment of units.

        Parameters
        ----------
        pattern : TermPattern
            The pattern.

        Returns
        -------
        tuple of TermPattern
            The reduced pattern of each unit instance; the pattern alone
            without unit laws. The reduced form of every instance of the
            pattern is an instance of one of these.
        """
        return tuple(instance.pattern for instance in self._unit_instances(pattern))

    def incoherence(self) -> UnitIncoherence | None:
        """A law the reductions by the unit laws do not respect, if there is one.

        Two terms equal modulo the permutative laws have reduced forms equal
        modulo those laws exactly when this holds of the two sides of each
        law under each assignment of units to its variables. The other
        variables stay leaves: a reduction reads an argument only to compare
        it with a unit, so any term that is no unit behaves as a leaf. With a
        left unit ``e`` and a right unit ``d`` of one operation, ``f(e, d)``
        reduces to both, so they must be one constant. No proper subterm of
        an operation's template may be reducible, or a reduction could turn
        an operation's image into a term that is no image.

        Returns
        -------
        UnitIncoherence or None
            The first law that fails, with the reason; ``None`` when every
            class has one canonical member.
        """
        if not self._units:
            return None
        for operation, units in self._units.items():
            for unit in units:
                broken = self._broken_template(unit)
                if broken is not None:
                    return UnitIncoherence(
                        law=unit.law,
                        reason=f"the image of {broken!r} contains an application of "
                        f"{operation!r} that the law may reduce, after which it is "
                        f"no image of {broken!r}",
                    )
                nested = self._nested_image(unit.term)
                if nested is not None:
                    return UnitIncoherence(
                        law=unit.law,
                        reason=f"its unit {_rendered(unit.term)} contains the image "
                        f"{_rendered(nested)}, which the laws may rewrite",
                    )
                for other in units:
                    if other.slot != unit.slot and other.term != unit.term:
                        return UnitIncoherence(
                            law=other.law,
                            reason=f"{operation!r} has the unit {_rendered(unit.term)} "
                            f"on one side by {unit.law!r} and "
                            f"{_rendered(other.term)} on the other, so the "
                            "operation applied to the two reduces to both",
                        )
        constants = tuple(
            dict.fromkeys(unit.term for units in self._units.values() for unit in units)
        )
        for name, lhs, rhs in self._laws:
            variables = self._variables[name]
            for choice in product((None, *constants), repeat=len(variables)):
                binding = {
                    variable: _leaf(variable) if value is None else value
                    for variable, value in zip(variables, choice, strict=True)
                }
                left, right = (
                    self._reduced(_instantiate(side, binding))[0] for side in (lhs, rhs)
                )
                if self.canonical(left) == self.canonical(right):
                    continue
                units_taken = ", ".join(
                    f"{variable} := {_rendered(value)}"
                    for variable, value in zip(variables, choice, strict=True)
                    if value is not None
                )
                return UnitIncoherence(
                    law=name,
                    reason=(f"with {units_taken}, " if units_taken else "")
                    + f"the unit laws reduce its sides to {_rendered(left)} and "
                    f"{_rendered(right)}, which the other laws do not equate",
                )
        return None

    def _broken_template(self, unit: _Unit) -> str | None:
        """An operation whose template holds a subterm a unit law may reduce.

        Parameters
        ----------
        unit : _Unit
            The unit law.

        Returns
        -------
        str or None
            The first operation with a proper subterm of its template that
            some assignment of its variables makes the law's side.
        """
        template, holes = self._templates[unit.operation]
        side = _assign(template, {holes[unit.slot]: unit.term})

        def reducible(pattern: TermPattern) -> bool:
            """Whether a subterm of a template may become the law's side.

            Parameters
            ----------
            pattern : TermPattern
                The subterm.

            Returns
            -------
            bool
                Whether it, or a subterm of it, has an instance of the side.
            """
            if not isinstance(pattern, tuple):
                return False
            return _instance_assignment(side, pattern, {}) is not None or any(
                reducible(item) for item in pattern
            )

        return next(
            (
                name
                for name, (image, _) in self._templates.items()
                if isinstance(image, tuple) and any(reducible(item) for item in image)
            ),
            None,
        )

    def _nested_image(self, term: Term) -> Term | None:
        """An operation image properly inside a term, if there is one.

        Parameters
        ----------
        term : Term
            A term.

        Returns
        -------
        Term or None
            The first such subterm.
        """
        if not isinstance(term, tuple):
            return None
        for item in term[1:]:
            if self.image(item) is not None:
                return item
            found = self._nested_image(item)
            if found is not None:
                return found
        return None

    # -- recognized structure ---------------------------------------------

    def _shape(self, pattern: TermPattern) -> _Shape | None:
        """A law side read as operations over variables.

        Parameters
        ----------
        pattern : TermPattern
            A law side.

        Returns
        -------
        _Shape or None
            The variable, or the operation with the shapes of its inputs;
            ``None`` when a subterm is neither.
        """
        if isinstance(pattern, PatternHole):
            return pattern.name
        if not isinstance(pattern, tuple) or not pattern:
            return None
        head = pattern[0]
        if not isinstance(head, (int, str)):
            return None
        for name, template, holes in self._operations.get(head, ()):
            arguments = _template_arguments(template, pattern)
            if arguments is None:
                continue
            shapes = tuple(self._shape(arguments[hole]) for hole in holes)
            if any(shape is None for shape in shapes):
                return None
            return name, cast(tuple[_Shape, ...], shapes)
        return None

    def _recognize(self) -> dict[str, _Structure]:
        """The operations whose laws are associativity and commutativity alone.

        An operation is recognized when it is binary, no other template
        shares its head, and every law that mentions it mentions no other
        operation and is its associativity, in either orientation, or its
        commutativity. Its classes are then the bracketings (associative),
        the two orders (commutative), or the bracketings of every order
        (both) of its arguments, and they have canonical members computed
        by flattening and sorting rather than by enumeration.

        Returns
        -------
        dict of str to _Structure
            The structure of each recognized operation.
        """
        found: dict[str, _Structure] = {}
        for head, entries in self._operations.items():
            if len(entries) != 1:
                continue
            ((operation, template, holes),) = entries
            if len(holes) != 2:
                continue
            laws = [
                (name, lhs, rhs)
                for name, lhs, rhs in self._laws
                if head in _heads(lhs) | _heads(rhs)
            ]
            if not laws:
                continue
            paths = dict(zip(_holes(template), _hole_paths(template, ()), strict=True))
            structure = _Structure(
                operation=operation, first=paths[holes[0]], second=paths[holes[1]]
            )
            for name, lhs, rhs in laws:
                if _heads(lhs) | _heads(rhs) != {head}:
                    break
                read = self._law_kind(operation, self._shape(lhs), self._shape(rhs))
                if read is None:
                    break
                if read == "commutativity":
                    structure = structure.with_(commutativity=name)
                else:
                    structure = structure.with_(associativity=name, nesting=read)
            else:
                found[operation] = structure
        return found

    @staticmethod
    def _law_kind(
        operation: str, lhs: _Shape | None, rhs: _Shape | None
    ) -> Literal["commutativity"] | Direction | None:
        """Read a law as an operation's commutativity or associativity.

        Parameters
        ----------
        operation : str
            The operation.
        lhs, rhs : _Shape or None
            The shapes of the law's sides.

        Returns
        -------
        str or None
            ``"commutativity"``; for associativity, the direction that
            nests to the right; ``None`` for any other law.
        """

        def node(shape: _Shape | None) -> tuple[_Shape, _Shape] | None:
            """The two sides of a shape headed by the operation.

            Parameters
            ----------
            shape : _Shape or None
                A side's shape.

            Returns
            -------
            tuple of _Shape or None
                Its left and right shapes, or None when the operation does
                not head it.
            """
            if isinstance(shape, tuple) and shape[0] == operation:
                left, right = shape[1]
                return left, right
            return None

        left, right = node(lhs), node(rhs)
        if left is None or right is None:
            return None
        if (
            isinstance(left[0], str)
            and isinstance(left[1], str)
            and left[0] != left[1]
            and right == (left[1], left[0])
        ):
            return "commutativity"
        for direction, nested, flat in (
            ("forward", left, right),
            ("backward", right, left),
        ):
            inner = node(nested[0])
            outer = node(flat[1])
            if (
                inner is not None
                and outer is not None
                and isinstance(nested[1], str)
                and isinstance(flat[0], str)
                and all(isinstance(item, str) for item in (*inner, *outer))
                and len({inner[0], inner[1], nested[1]}) == 3
                and (inner[0], inner[1], nested[1]) == (flat[0], *outer)
            ):
                return cast(Direction, direction)
        return None

    def _leaves(self, operation: str, arguments: Sequence[Term]) -> list[Term]:
        """The arguments of nested applications of an operation, in order.

        Parameters
        ----------
        operation : str
            The operation.
        arguments : Sequence of Term
            The arguments of one application.

        Returns
        -------
        list of Term
            The maximal subterms that are not images of the operation.
        """
        found: list[Term] = []
        for argument in arguments:
            image = self.image(argument)
            if image is not None and image[0] == operation:
                found.extend(self._leaves(operation, image[1]))
            else:
                found.append(argument)
        return found

    def _nested(self, operation: str, leaves: Sequence[Term]) -> Term:
        """The right-nested application of an operation to leaves.

        Parameters
        ----------
        operation : str
            The operation.
        leaves : Sequence of Term
            At least one leaf.

        Returns
        -------
        Term
            The leaf alone, or ``f(l1, f(l2, ... f(ln-1, ln)))``.
        """
        result = leaves[-1]
        for leaf in reversed(leaves[:-1]):
            result = self.build(operation, (leaf, result))
        return result

    def _sorted(self, structure: _Structure, arguments: Sequence[Term]) -> Term:
        """The canonical member of a recognized operation's class.

        Parameters
        ----------
        structure : _Structure
            The operation's structure.
        arguments : Sequence of Term
            Its two canonical arguments.

        Returns
        -------
        Term
            For associativity, the arguments flattened and nested to the
            right, sorted first under commutativity; for commutativity
            alone, the two arguments in order.
        """
        operation = structure.operation
        if structure.associativity is None:
            first, second = arguments
            if self.order_key(second) < self.order_key(first):
                first, second = second, first
            return self.build(operation, (first, second))
        leaves = self._leaves(operation, arguments)
        if structure.commutativity is not None:
            leaves.sort(key=self.order_key)
        return self._nested(operation, leaves)

    def _split(
        self, structure: _Structure, term: Term, first: _Part, second: _Part
    ) -> list[tuple[str, tuple[Term, ...]]]:
        """The top decompositions of a recognized class that a pattern admits.

        Parameters
        ----------
        structure : _Structure
            The operation's structure.
        term : Term
            An image of the operation with canonical arguments.
        first, second : _Part
            What the pattern's two arguments admit.

        Returns
        -------
        list of tuple of str and tuple of Term
            Each decomposition whose arguments the parts admit: for
            commutativity alone the two orders, and otherwise each split of
            the flattened arguments into two nonempty runs (associativity)
            or sub-multisets (with commutativity), each nested canonically.

        Raises
        ------
        StructuralClassLimit
            If the class has more decompositions than the limit and the
            parts admit all of them.
        """
        operation = structure.operation
        image = self.image(term)
        assert image is not None and image[0] == operation

        def admits(part: _Part, size: int) -> bool:
            """Whether a pattern part admits a member of a size.

            Parameters
            ----------
            part : _Part
                What the pattern's argument requires there.
            size : int
                The member's number of leaves.

            Returns
            -------
            bool
                True for ``"any"``, and for a leaf part exactly when the
                member is one leaf.
            """
            return part == "any" or (part == "leaf") == (size == 1)

        if structure.associativity is None:
            left, right = image[1]
            orders = dict.fromkeys(((left, right), (right, left)))
            return [
                (operation, pair)
                for pair in orders
                if all(
                    admits(part, 1 if self._leaves(operation, (item,)) == [item] else 2)
                    for part, item in zip((first, second), pair, strict=True)
                )
            ]
        leaves = self._leaves(operation, image[1])
        if structure.commutativity is None:
            cuts = range(1, len(leaves))
            if "leaf" in (first, second):
                # A leaf part admits only the cut that leaves it one leaf.
                cuts = [
                    index
                    for index in dict.fromkeys((1, len(leaves) - 1))
                    if 0 < index < len(leaves)
                    and (first != "leaf" or index == 1)
                    and (second != "leaf" or index == len(leaves) - 1)
                ]
            splits: list[tuple[list[Term], list[Term]]] = [
                (leaves[:index], leaves[index:]) for index in cuts
            ]
        else:
            leaves.sort(key=self.order_key)
            distinct = list(dict.fromkeys(leaves))
            counts = [leaves.count(item) for item in distinct]
            total = 1
            for number in counts:
                total *= number + 1
            if first == second == "any" and total - 2 > self.class_limit:
                raise StructuralClassLimit(
                    f"the structural class of {erase(term)!r} has more than "
                    f"{self.class_limit} decompositions, the structural class "
                    "limit; the run stops rather than enumerate it"
                )
            if "leaf" in (first, second):
                splits = []
                for item in distinct:
                    rest = list(leaves)
                    rest.remove(item)
                    if rest:
                        splits.append(
                            ([item], rest) if first == "leaf" else (rest, [item])
                        )
            else:
                splits = []
                for chosen in product(*(range(number + 1) for number in counts)):
                    part = [
                        item
                        for item, number in zip(distinct, chosen, strict=True)
                        for _ in range(number)
                    ]
                    if 0 < len(part) < len(leaves):
                        rest = list(leaves)
                        for item in part:
                            rest.remove(item)
                        splits.append((part, rest))
        found: list[tuple[str, tuple[Term, ...]]] = []
        for left, right in splits:
            if admits(first, len(left)) and admits(second, len(right)):
                self._tick()
                found.append(
                    (
                        operation,
                        (
                            self._nested(operation, left),
                            self._nested(operation, right),
                        ),
                    )
                )
        return found

    def _pattern_parts(
        self, structure: _Structure, pattern: TermPattern
    ) -> tuple[_Part, _Part] | None:
        """What a pattern's two arguments admit of a recognized operation.

        Parameters
        ----------
        structure : _Structure
            The operation's structure.
        pattern : TermPattern
            A pattern.

        Returns
        -------
        tuple of _Part, or None
            For each argument: ``any`` for a variable or a pattern that may
            meet an image of the operation, ``compound`` for an image of
            the operation, and ``leaf`` otherwise. ``None`` when the
            pattern is not itself an image of the operation.
        """
        template, holes = self._templates[structure.operation]
        arguments = _template_arguments(template, pattern)
        if arguments is None:
            return None

        def part(argument: TermPattern) -> _Part:
            """What a pattern argument requires of the member it matches.

            Parameters
            ----------
            argument : TermPattern
                The pattern's argument at one side of the operation.

            Returns
            -------
            _Part
                ``"any"`` for a hole or an argument that may unify with an
                application, ``"compound"`` for an application of the
                operation, and ``"leaf"`` otherwise.
            """
            if isinstance(argument, PatternHole):
                return "any"
            if _template_arguments(template, argument) is not None:
                return "compound"
            if _unifiable(template, argument):
                return "any"
            return "leaf"

        return part(arguments[holes[0]]), part(arguments[holes[1]])

    def _ordered_splits(
        self, structure: _Structure, term: Term, first: _Part, second: _Part
    ) -> tuple[tuple[tuple[str, tuple[Term, ...]], Term], ...]:
        """The admitted decompositions of a recognized class with their members, ordered.

        Parameters
        ----------
        structure : _Structure
            The operation's structure.
        term : Term
            An image of the operation with canonical arguments.
        first, second : _Part
            What a pattern's two arguments admit.

        Returns
        -------
        tuple of tuple of decomposition and Term
            Each admitted decomposition with the member it builds, in the
            order of the members.

        Raises
        ------
        StructuralClassLimit
            If the parts admit every decomposition and there are more than
            the limit.
        """
        key = (term, first, second)
        found = self._splits.get(key)
        if found is None:
            found = tuple(
                sorted(
                    (
                        (decomposition, self.build(*decomposition))
                        for decomposition in self._split(
                            structure, self.canonical(term), first, second
                        )
                    ),
                    key=lambda pair: self.order_key(pair[1]),
                )
            )
            self._splits[key] = found
        return found

    def _rewrite(
        self, current: Term, law: str, direction: Direction, position: tuple[int, ...]
    ) -> tuple[Term, StructuralStep]:
        """Apply one law at a position, reading its substitution off the term.

        Parameters
        ----------
        current : Term
            The term.
        law : str
            The law.
        direction : Direction
            The direction to apply it in.
        position : tuple of int
            Where.

        Returns
        -------
        tuple of Term and StructuralStep
            The rewritten term and the step.

        Raises
        ------
        StructuralStepError
            If the subterm there is not an instance of the law's side, which
            would be an internal inconsistency.
        """
        self._tick()
        lhs, rhs = self._by_name[law]
        source = lhs if direction == "forward" else rhs
        binding: _Binding = {}
        if not _syntactic(source, _subterm(current, position), binding):
            raise StructuralStepError(
                f"the {direction} {law!r} step does not apply at {list(position)}"
            )
        step = StructuralStep(
            law=law,
            direction=direction,
            substitution=tuple((name, binding[name]) for name in self._variables[law]),
            position=position,
        )
        return self.apply_step(current, step), step

    def _sorting_path(
        self, structure: _Structure, start: tuple[str, tuple[Term, ...]]
    ) -> list[StructuralStep]:
        """Steps from a recognized operation's image to its canonical member.

        Parameters
        ----------
        structure : _Structure
            The operation's structure.
        start : tuple of str and tuple of Term
            An application with canonical arguments.

        Returns
        -------
        list of StructuralStep
            Associativity steps that nest the application to the right,
            then, under commutativity, adjacent exchanges that sort its
            arguments: one commutativity step at the last pair, and
            associativity, commutativity and associativity elsewhere.

        Raises
        ------
        StructuralStepError
            If the steps do not reach the canonical member, which would be
            an internal inconsistency.
        """
        operation = structure.operation
        current = self.build(*start)
        steps: list[StructuralStep] = []
        if structure.associativity is None:
            assert structure.commutativity is not None
            first, second = start[1]
            if self.order_key(second) < self.order_key(first):
                current, step = self._rewrite(
                    current, structure.commutativity, "forward", ()
                )
                steps.append(step)
        else:
            position: tuple[int, ...] = ()
            while (image := self.image(_subterm(current, position))) is not None and (
                image[0] == operation
            ):
                while (left := self.image(image[1][0])) is not None and (
                    left[0] == operation
                ):
                    current, step = self._rewrite(
                        current, structure.associativity, structure.nesting, position
                    )
                    steps.append(step)
                    image = self.image(_subterm(current, position))
                    assert image is not None
                position = (*position, *structure.second)
            if structure.commutativity is not None:
                image = self.image(current)
                assert image is not None
                keys = [
                    self.order_key(leaf) for leaf in self._leaves(operation, image[1])
                ]
                backward: Direction = (
                    "backward" if structure.nesting == "forward" else "forward"
                )
                for end in range(len(keys) - 1, 0, -1):
                    for index in range(end):
                        if keys[index] <= keys[index + 1]:
                            continue
                        node = structure.second * index
                        if index + 1 == len(keys) - 1:
                            exchanges = ((structure.commutativity, "forward", node),)
                        else:
                            exchanges = (
                                (structure.associativity, backward, node),
                                (
                                    structure.commutativity,
                                    "forward",
                                    (*node, *structure.first),
                                ),
                                (structure.associativity, structure.nesting, node),
                            )
                        for law, direction, where in exchanges:
                            current, step = self._rewrite(
                                current, law, cast(Direction, direction), where
                            )
                            steps.append(step)
                        keys[index], keys[index + 1] = keys[index + 1], keys[index]
        if current != self.canonical(self.build(*start)):
            raise StructuralStepError(
                f"the sorting of {erase(self.build(*start))!r} reaches "
                f"{erase(current)!r}, not its canonical member"
            )
        return steps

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
        constant = self._constants.get(term) if self._constants else None
        if constant is not None:
            return constant, ()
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
            The least member of its reduced form's class modulo the
            permutative laws.

        Raises
        ------
        StructuralClassLimit
            If a class reached has more decompositions than the limit.
        """
        found = self._canonical.get(term)
        if found is not None:
            return found
        self._tick()
        reduced = cast(Term, self._reduction(cast(TermPattern, term))[0])
        if reduced != term:
            result: Term = self.canonical(reduced)
        elif isinstance(term, Occurrence):
            result = Occurrence(label=term.label, content=self.canonical(term.content))
        elif not isinstance(term, tuple):
            result = term
        else:
            inner = tuple(self.canonical(item) for item in term)
            image = self.image(inner)
            structure = None if image is None else self._structures.get(image[0])
            if image is None or not image[1]:
                result = inner
            elif structure is not None:
                result = self._sorted(structure, image[1])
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
        structure = self._structures.get(start[0])
        if structure is not None:
            canonical = self.canonical(term)
            result = frozenset(self._split(structure, canonical, "any", "any"))
            self.largest_class = max(self.largest_class, len(result))
            self._decompositions[term] = result
            self._decompositions[canonical] = result
            return result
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
            operation's image or an image of a recognized operation, whose
            members are all its images. Every member of the class has the
            head and length of one of these.
        """
        canonical = self.canonical(term)
        image = self.image(canonical)
        if image is None or not image[1] or image[0] in self._structures:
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
        peers: Mapping[str, tuple[str, ...]] | None = None,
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
        peers : Mapping of str to tuple of str, or None
            For each hole, the other holes that stand for the same variable
            (`_agrees`); None when holes are independent.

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
            peers=peers,
        ):
            yield from self._children(
                pattern,
                term,
                extended,
                index + 1,
                (*witnesses, witness),
                canonical_variables=canonical_variables,
                peers=peers,
            )

    def _match(
        self,
        pattern: TermPattern,
        term: Term,
        binding: _Binding,
        *,
        canonical_variables: bool,
        peers: Mapping[str, tuple[str, ...]] | None = None,
    ) -> Iterator[tuple[_Binding, _Witness | None]]:
        """Match a pattern against the class of a term with canonical subterms.

        Under a commutative and associative operation, a pattern argument
        that can only be one leaf is matched against each distinct leaf
        before any decomposition is built (`_leaf_splits`), so a match
        whose leaf is fixed by a bound variable costs the class's size,
        not its size squared.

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
        peers : Mapping of str to tuple of str, or None
            For each hole, the other holes that stand for the same variable;
            a hole is bound only to a value that agrees with theirs
            (`_agrees`). None when holes are independent.

        Yields
        ------
        tuple of dict and witness
            Each binding, with the decompositions it chose.
        """
        self._tick()
        if isinstance(pattern, PatternHole):
            found = binding.get(pattern.name)
            if found is None:
                if peers is not None and not self._agrees(
                    pattern.name, term, binding, peers
                ):
                    return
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
                    peers=peers,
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
        image = self.image(term)
        if image is None or not image[1]:
            if len(term) != len(pattern):
                return
            for extended, witnesses in self._children(
                pattern,
                term,
                binding,
                0,
                (),
                canonical_variables=canonical_variables,
                peers=peers,
            ):
                yield extended, ("node", witnesses)
            return
        structure = self._structures.get(image[0])
        parts = None if structure is None else self._pattern_parts(structure, pattern)
        if structure is None or parts is None:
            candidates = self._ordered_members(term)
        elif (
            "leaf" in parts
            and structure.associativity is not None
            and structure.commutativity is not None
        ):
            candidates = self._leaf_splits(
                structure,
                term,
                pattern,
                parts,
                binding,
                canonical_variables=canonical_variables,
                peers=peers,
            )
        else:
            candidates = self._ordered_splits(structure, term, *parts)
        for decomposition, member in candidates:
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
                peers=peers,
            ):
                yield extended, ("image", decomposition, witnesses)

    def _agrees(
        self,
        hole: str,
        value: Term,
        binding: _Binding,
        peers: Mapping[str, tuple[str, ...]],
    ) -> bool:
        """Whether a hole's value agrees with the bound holes of its variable.

        Two occurrences of a variable agree when their values have equal
        canonical members once their labels are erased, the test
        `_distinct_matches` makes of a whole match. Making it as each hole
        is bound prunes a match at its first disagreeing occurrence, and
        it is a necessary condition, so no match is lost.

        Parameters
        ----------
        hole : str
            The hole being bound.
        value : Term
            Its value.
        binding : dict
            The holes bound so far.
        peers : Mapping of str to tuple of str
            For each hole, the other holes of its variable.

        Returns
        -------
        bool
            False when a bound hole of the same variable has a different
            class.
        """
        others = [binding[other] for other in peers.get(hole, ()) if other in binding]
        if not others:
            return True
        plain = self._plain(value)
        return all(self._plain(other) == plain for other in others)

    def _plain(self, value: Term) -> Term:
        """The canonical member of a labelled value's class, labels erased.

        Parameters
        ----------
        value : Term
            A value bound to a hole of a labelled term.

        Returns
        -------
        Term
            ``canonical(erase(canonical(value)))``, as `_distinct_matches`
            compares the occurrences of a variable.

        Raises
        ------
        StructuralClassLimit
            If a class reached has more decompositions than the limit.
        """
        return self.canonical(erase(self.canonical(value)))

    def _multiset(
        self, structure: _Structure, term: Term
    ) -> tuple[tuple[Term, ...], tuple[Term, ...]]:
        """The sorted leaves of a commutative, associative class, and its distinct ones.

        Parameters
        ----------
        structure : _Structure
            The operation's structure, commutative and associative.
        term : Term
            An image of the operation with canonical arguments.

        Returns
        -------
        tuple of tuple of Term and tuple of Term
            The leaves in the canonical order, and each distinct leaf once
            in that order.
        """
        found = self._multisets.get(term)
        if found is None:
            image = self.image(self.canonical(term))
            assert image is not None and image[0] == structure.operation
            leaves = self._leaves(structure.operation, image[1])
            leaves.sort(key=self.order_key)
            found = (tuple(leaves), tuple(dict.fromkeys(leaves)))
            self._multisets[term] = found
        return found

    def _leaf_splits(
        self,
        structure: _Structure,
        term: Term,
        pattern: tuple[TermPattern, ...],
        parts: tuple[_Part, _Part],
        binding: _Binding,
        *,
        canonical_variables: bool,
        peers: Mapping[str, tuple[str, ...]] | None,
    ) -> tuple[tuple[tuple[str, tuple[Term, ...]], Term], ...]:
        """The decompositions a pattern with a leaf part can match, ordered.

        A pattern argument that cannot be an image of the operation matches
        a single leaf. It is matched against each distinct leaf under the
        binding so far, and the rest of the class is built only for a leaf
        it matches. Matching under fewer bindings than the full match makes
        is a necessary condition, so the decompositions skipped are exactly
        ones the full match would refuse. The ones kept are those
        `_ordered_splits` admits, in its order, so matches are found in
        the same order.

        The cost is one leaf match per distinct leaf plus the size of the
        class per kept decomposition. A leaf whose key a bound variable
        fixes keeps one decomposition, so the whole costs the class's size;
        a leaf pattern whose variables are not yet bound keeps one per leaf
        it matches, each of which is a match the caller receives.

        Parameters
        ----------
        structure : _Structure
            The operation's structure, commutative and associative.
        term : Term
            An image of the operation with canonical arguments.
        pattern : tuple of TermPattern
            The pattern, an image of the operation.
        parts : tuple of _Part and _Part
            What the pattern's two arguments admit; at least one is a leaf.
        binding : dict
            Values bound so far.
        canonical_variables : bool
            Whether a repeated variable must have equal canonical members.
        peers : Mapping of str to tuple of str, or None
            The holes of each variable (`_match`).

        Returns
        -------
        tuple of tuple of decomposition and Term
            Each decomposition kept with the member it builds, in the order
            of the members.
        """
        operation = structure.operation
        template, holes = self._templates[operation]
        arguments = _template_arguments(template, pattern)
        assert arguments is not None
        side = 0 if parts[0] == "leaf" else 1
        leaf_pattern = arguments[holes[side]]
        other = parts[1 - side]
        leaves, distinct = self._multiset(structure, term)
        if other != "any" and (other == "leaf") != (len(leaves) == 2):
            return ()
        found: list[tuple[tuple[str, tuple[Term, ...]], Term]] = []
        for leaf in distinct:
            if (
                next(
                    self._match(
                        leaf_pattern,
                        leaf,
                        binding,
                        canonical_variables=canonical_variables,
                        peers=peers,
                    ),
                    None,
                )
                is None
            ):
                continue
            rest = list(leaves)
            rest.remove(leaf)
            self._tick()
            remainder = self._nested(operation, rest)
            # The rest of a sorted multiset is sorted, so it is canonical.
            self._canonical[remainder] = remainder
            pair = (leaf, remainder) if side == 0 else (remainder, leaf)
            decomposition = (operation, pair)
            found.append((decomposition, self.build(*decomposition)))
        found.sort(key=lambda pair: self.order_key(pair[1]))
        return tuple(found)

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
            """Label each member of an operation's class in a term.

            Parameters
            ----------
            value : Term
                The term.
            in_hole : bool
                Whether the term is a member of an enclosing class.

            Returns
            -------
            Term
                The term with each member wrapped in a numbered occurrence.
            """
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
        return tuple(self._class_matches(pattern, term))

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
        return tuple(match.member for match in self._class_matches(pattern, term))

    def _class_matches(
        self, pattern: TermPattern, term: Term
    ) -> Iterator[StructuralMatch]:
        """The matches of a pattern against a term's class, by unit instance.

        Parameters
        ----------
        pattern : TermPattern
            The pattern.
        term : Term
            A term without tags.

        Yields
        ------
        StructuralMatch
            Each distinct match, once: a match belongs to the one unit
            instance whose constants its variables take and none of whose
            exclusions they meet.
        """
        for instance in self._unit_instances(pattern):
            assigned = dict(instance.assigned)
            for values, erased, witness in self._distinct_matches(
                instance.pattern, term
            ):
                if any(
                    all(erased[name] == value for name, value in barred)
                    for barred in instance.excluded
                ):
                    continue
                kept = iter(values)
                holes = _holes(pattern)
                bindings = {
                    name: assigned[name] if name in assigned else erased[name]
                    for name in holes
                }
                yield StructuralMatch(
                    member=_instantiate(pattern, bindings),
                    reduced=instance.pattern,
                    bindings=tuple(bindings.items()),
                    # Reducing a pattern drops constants alone, so its
                    # variables are the unassigned ones, in order.
                    labelled=tuple(
                        assigned[name] if name in assigned else next(kept)
                        for name in holes
                    ),
                    witness=witness,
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
        occurrences: dict[str, list[str]] = {}
        for index, name in enumerate(names):
            occurrences.setdefault(name, []).append(str(index))
        peers = {
            hole: tuple(other for other in group if other != hole)
            for group in occurrences.values()
            if len(group) > 1
            for hole in group
        }
        seen: set[tuple[Term, ...]] = set()
        for binding, witness in self._match(
            numbered, labelled, {}, canonical_variables=False, peers=peers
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
        for path in _hole_paths(match.reduced, ()):
            found.extend(
                step.with_(position=(*path, *step.position))
                for step in self._to_canonical(erase(_subterm(current, path)))
            )
        # The member is the reduced instance with the units its match takes.
        removals = self._reduced(match.member)[1]
        found.extend(step.inverse() for step in reversed(removals))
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
        reduced, removals = self._reduced(term)
        if removals:
            result = (*removals, *self._to_canonical(reduced))
            self._paths[term] = result
            return result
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
        if start is not None and start[1]:
            start = (start[0], tuple(self.canonical(item) for item in start[1]))
            structure = self._structures.get(start[0])
            steps.extend(
                self._root_path(start)
                if structure is None
                else self._sorting_path(structure, start)
            )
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
