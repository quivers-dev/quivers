"""A multi-sorted binding signature with random terms and two oracles.

The signature is a polymorphic lambda calculus with annotated
abstraction, ``Let``, monadic ``Bind``, a two-variable ``Split``, and type
abstraction, so it has binding and unbound arguments side by side, binders
of two sorts, and an argument that binds two variables.

The oracles are independent of `quivers.structural.binding`:

- `HandDeBruijn` is the textbook shift-and-substitute implementation
  written out per constructor for this calculus, with no use of the
  signature's arity tables;
- `named_substitute` is capture-avoiding substitution on named terms,
  which renames a binder whenever it would capture.
"""

from __future__ import annotations

import itertools
import random

from quivers.structural.signature import (
    BoundVariable,
    Constructor,
    Signature,
    Sort,
    SortSubstitution,
    SortVocabEntry,
    Substitution,
    Term,
    TermArg,
    bound_var,
)

NAMES = ("a", "b", "c")
"""The vocabulary of the data sort."""

SYSTEM_F = Signature(
    name="SystemF",
    sorts_t=(
        Sort(name="Term", kind="object"),
        Sort(name="Type", kind="object"),
        Sort(
            name="Name",
            kind="data",
            vocab=tuple(SortVocabEntry(kind="string", value=v) for v in NAMES),
        ),
    ),
    constructors_t=(
        Constructor(name="Base", domain=("Name",), codomain="Type"),
        Constructor(name="Arr", domain=("Type", "Type"), codomain="Type"),
        Constructor(
            name="Forall",
            domain=("Type",),
            codomain="Type",
            scopes=((BoundVariable(name="a", sort="Type"),),),
        ),
        Constructor(name="Const", domain=("Name",), codomain="Term"),
        Constructor(
            name="Lam",
            domain=("Type", "Term"),
            codomain="Term",
            scopes=((), (BoundVariable(name="x", sort="Term", annotation=0),)),
            labels=("ty", ""),
        ),
        Constructor(name="App", domain=("Term", "Term"), codomain="Term"),
        Constructor(
            name="Let",
            domain=("Term", "Term"),
            codomain="Term",
            scopes=((), (BoundVariable(name="x", sort="Term"),)),
        ),
        Constructor(
            name="Bind",
            domain=("Term", "Term"),
            codomain="Term",
            scopes=((), (BoundVariable(name="x", sort="Term"),)),
        ),
        Constructor(
            name="Split",
            domain=("Term", "Term"),
            codomain="Term",
            scopes=(
                (),
                (
                    BoundVariable(name="x", sort="Term"),
                    BoundVariable(name="y", sort="Term"),
                ),
            ),
        ),
        Constructor(
            name="TLam",
            domain=("Term",),
            codomain="Term",
            scopes=((BoundVariable(name="a", sort="Type"),),),
        ),
        Constructor(name="TApp", domain=("Term", "Type"), codomain="Term"),
    ),
)
"""The calculus."""


def random_term(
    rng: random.Random, context: tuple[str, ...], sort: str, size: int
) -> Term:
    """A random well-scoped, well-sorted term.

    Parameters
    ----------
    rng : random.Random
        The generator.
    context : tuple of str
        The sorts of the free variables, outermost first.
    sort : str
        The sort of the term.
    size : int
        A bound on its depth.

    Returns
    -------
    Term
        The term.
    """
    variables = range(context.count(sort))
    constructors = [c for c in SYSTEM_F.constructors_t if c.codomain == sort]
    leaves = [c for c in constructors if all(d == "Name" for d in c.domain)]
    if size <= 0 or rng.random() < 0.2:
        if variables and rng.random() < 0.6:
            return bound_var(sort, rng.choice(variables))
        chosen = rng.choice(leaves)
    else:
        if variables and rng.random() < 0.25:
            return bound_var(sort, rng.choice(variables))
        chosen = rng.choice(constructors)
    arguments: list[TermArg] = []
    for position, argument_sort in enumerate(chosen.domain):
        if argument_sort == "Name":
            arguments.append(rng.choice(NAMES))
            continue
        inner = context + tuple(v.sort for v in chosen.bound_at(position))
        arguments.append(random_term(rng, inner, argument_sort, size - 1))
    return Term(op=chosen.name, args=tuple(arguments))


def random_context(rng: random.Random, length: int) -> tuple[str, ...]:
    """A random context of term and type variables.

    Parameters
    ----------
    rng : random.Random
        The generator.
    length : int
        Its length.

    Returns
    -------
    tuple of str
        The sorts, outermost first.
    """
    return tuple(rng.choice(("Term", "Type")) for _ in range(length))


def random_substitution(
    rng: random.Random,
    source: tuple[str, ...],
    target: tuple[str, ...],
    size: int,
) -> Substitution:
    """A random sort-respecting substitution from one context to another.

    Parameters
    ----------
    rng : random.Random
        The generator.
    source, target : tuple of str
        The contexts.
    size : int
        A bound on the depth of the replacements.

    Returns
    -------
    Substitution
        Each variable of ``source`` goes to a term of its sort in
        ``target``.
    """
    return Substitution.of(
        SortSubstitution(
            sort=sort,
            replacements=tuple(
                random_term(rng, target, sort, size) for _ in range(source.count(sort))
            ),
            shift=target.count(sort),
        )
        for sort in ("Term", "Type")
    )


# ---------------------------------------------------------------------------
# the hand-written de Bruijn implementation


class HandDeBruijn:
    """Shift and single-variable substitution written per constructor.

    ``shift(t, S, d, c)`` adds ``d`` to every variable of sort ``S`` at or
    above the cutoff ``c``; ``subst(t, S, j, s)`` replaces variable ``j`` of
    sort ``S`` by ``s`` and lowers the variables of that sort above it, as
    in Pierce's TAPL, chapter 6. A binder of one sort leaves the cutoff of
    the other alone. The cases of the calculus are spelled out one by one.
    """

    def shift(self, term: Term, sort: str, amount: int, cutoff: int = 0) -> Term:
        """Shift the free variables of one sort in a term.

        Parameters
        ----------
        term : Term
            The term.
        sort : str
            The sort.
        amount : int
            How far to shift.
        cutoff : int
            The first free index.

        Returns
        -------
        Term
            The shifted term.
        """
        op, args = term.op, term.args
        if op == "BoundVar":
            own, index = args
            assert isinstance(own, str) and isinstance(index, int)
            if own != sort or index < cutoff:
                return term
            return bound_var(own, index + amount)
        if op in ("Base", "Const"):
            return term
        if op in ("Arr", "App", "TApp"):
            left, right = args
            assert isinstance(left, Term) and isinstance(right, Term)
            return Term(
                op=op,
                args=(
                    self.shift(left, sort, amount, cutoff),
                    self.shift(right, sort, amount, cutoff),
                ),
            )
        if op in ("Forall", "TLam"):
            (body,) = args
            assert isinstance(body, Term)
            return Term(
                op=op, args=(self.shift(body, sort, amount, cutoff + (sort == "Type")),)
            )
        if op in ("Lam", "Let", "Bind"):
            head, body = args
            assert isinstance(head, Term) and isinstance(body, Term)
            return Term(
                op=op,
                args=(
                    self.shift(head, sort, amount, cutoff),
                    self.shift(body, sort, amount, cutoff + (sort == "Term")),
                ),
            )
        if op == "Split":
            head, body = args
            assert isinstance(head, Term) and isinstance(body, Term)
            return Term(
                op=op,
                args=(
                    self.shift(head, sort, amount, cutoff),
                    self.shift(body, sort, amount, cutoff + 2 * (sort == "Term")),
                ),
            )
        raise AssertionError(op)

    def subst(self, term: Term, sort: str, index: int, value: Term) -> Term:
        """Replace one variable and close the gap it leaves.

        Parameters
        ----------
        term : Term
            The term.
        sort : str
            The variable's sort.
        index : int
            Its index among the variables of that sort.
        value : Term
            Its replacement, in the term's context minus the variable.

        Returns
        -------
        Term
            The result.
        """
        op, args = term.op, term.args
        if op == "BoundVar":
            own, found = args
            assert isinstance(own, str) and isinstance(found, int)
            if own != sort or found < index:
                return term
            return value if found == index else bound_var(own, found - 1)
        if op in ("Base", "Const"):
            return term
        if op in ("Arr", "App", "TApp"):
            left, right = args
            assert isinstance(left, Term) and isinstance(right, Term)
            return Term(
                op=op,
                args=(
                    self.subst(left, sort, index, value),
                    self.subst(right, sort, index, value),
                ),
            )
        if op in ("Forall", "TLam"):
            (body,) = args
            assert isinstance(body, Term)
            under = self.shift(value, "Type", 1)
            return Term(
                op=op, args=(self.subst(body, sort, index + (sort == "Type"), under),)
            )
        if op in ("Lam", "Let", "Bind"):
            head, body = args
            assert isinstance(head, Term) and isinstance(body, Term)
            return Term(
                op=op,
                args=(
                    self.subst(head, sort, index, value),
                    self.subst(
                        body,
                        sort,
                        index + (sort == "Term"),
                        self.shift(value, "Term", 1),
                    ),
                ),
            )
        if op == "Split":
            head, body = args
            assert isinstance(head, Term) and isinstance(body, Term)
            return Term(
                op=op,
                args=(
                    self.subst(head, sort, index, value),
                    self.subst(
                        body,
                        sort,
                        index + 2 * (sort == "Term"),
                        self.shift(value, "Term", 2),
                    ),
                ),
            )
        raise AssertionError(op)

    def free(self, term: Term, terms: int = 0, types: int = 0) -> set[tuple[str, int]]:
        """The free variables of a term.

        Parameters
        ----------
        term : Term
            The term.
        terms, types : int
            The binders of term and of type variables passed so far.

        Returns
        -------
        set of tuple of str and int
            The sort of each and its index among the variables of that sort.
        """
        op, args = term.op, term.args
        if op == "BoundVar":
            sort, index = args
            assert isinstance(sort, str) and isinstance(index, int)
            passed = terms if sort == "Term" else types
            return {(sort, index - passed)} if index >= passed else set()
        binds = {
            "Forall": ((0, 1),),
            "TLam": ((0, 1),),
            "Lam": ((0, 0), (1, 0)),
            "Let": ((0, 0), (1, 0)),
            "Bind": ((0, 0), (1, 0)),
            "Split": ((0, 0), (2, 0)),
            "Arr": ((0, 0), (0, 0)),
            "App": ((0, 0), (0, 0)),
            "TApp": ((0, 0), (0, 0)),
        }
        found: set[tuple[str, int]] = set()
        for position, argument in enumerate(args):
            if isinstance(argument, Term):
                more_terms, more_types = binds[op][position]
                found |= self.free(argument, terms + more_terms, types + more_types)
        return found


# ---------------------------------------------------------------------------
# the named oracle


type Binding = tuple[str, str]
"""The name of a variable in scope and its sort."""

type Named = tuple
"""A named term: ``("var", name)``, or ``(op, *arguments)`` where an
argument that binds variables is ``("bind", names, body)``."""

_FRESH = itertools.count()


def named_free(term: Named) -> set[str]:
    """The free names of a named term.

    Parameters
    ----------
    term : Named
        The term.

    Returns
    -------
    set of str
        Its free variables.
    """
    if term[0] == "var":
        return {term[1]}
    found: set[str] = set()
    for argument in term[1:]:
        if isinstance(argument, tuple) and argument[0] == "bind":
            found |= named_free(argument[2]) - set(argument[1])
        elif isinstance(argument, tuple):
            found |= named_free(argument)
    return found


def named_substitute(term: Named, mapping: dict[str, Named]) -> Named:
    """Capture-avoiding substitution on named terms.

    A binder whose name occurs free in a replacement it would go under is
    renamed to a fresh name first.

    Parameters
    ----------
    term : Named
        The term.
    mapping : dict of str to Named
        The replacement of each free name.

    Returns
    -------
    Named
        The result.
    """
    if term[0] == "var":
        return mapping.get(term[1], term)
    arguments: list = []
    for argument in term[1:]:
        if isinstance(argument, tuple) and argument[0] == "bind":
            names, body = argument[1], argument[2]
            incoming: set[str] = set()
            for key, value in mapping.items():
                if key not in names and key in named_free(body):
                    incoming |= named_free(value)
            inner = {k: v for k, v in mapping.items() if k not in names}
            renamed: list[str] = []
            for name in names:
                if name in incoming:
                    new = f"_{next(_FRESH)}"
                    inner[name] = ("var", new)
                    renamed.append(new)
                else:
                    renamed.append(name)
            arguments.append(("bind", tuple(renamed), named_substitute(body, inner)))
        elif isinstance(argument, tuple):
            arguments.append(named_substitute(argument, mapping))
        else:
            arguments.append(argument)
    return (term[0], *arguments)


def to_named(
    term: Term, names: tuple[Binding, ...], clashes: tuple[str, ...] = ()
) -> Named:
    """A named term for a de Bruijn term whose binders provoke capture.

    Each binder takes the first name of ``clashes`` not already in scope,
    and a fresh name only when they are exhausted. Choosing ``clashes`` as
    the free names of the replacements makes a substitution under these
    binders capture unless it renames.

    Parameters
    ----------
    term : Term
        The term.
    names : tuple of tuple of str and str
        The name and the sort of each free variable, outermost first.
    clashes : tuple of str
        The names binders prefer.

    Returns
    -------
    Named
        The named term.
    """
    if term.op == "BoundVar":
        sort, index = term.args
        assert isinstance(index, int)
        return ("var", [name for name, own in names if own == sort][-1 - index])
    constructor = SYSTEM_F.constructor(term.op)
    arguments: list = []
    for position, argument in enumerate(term.args):
        bound = constructor.bound_at(position)
        if bound:
            assert isinstance(argument, Term)
            scope = names
            for variable in bound:
                taken = {name for name, _ in scope}
                free_clash = [c for c in clashes if c not in taken]
                chosen = free_clash[0] if free_clash else f"_b{next(_FRESH)}"
                scope = (*scope, (chosen, variable.sort))
            chosen_names = tuple(name for name, _ in scope[len(names) :])
            arguments.append(("bind", chosen_names, to_named(argument, scope, clashes)))
        elif isinstance(argument, Term):
            arguments.append(to_named(argument, names, clashes))
        else:
            arguments.append(argument)
    return (term.op, *arguments)


def from_named(term: Named, names: tuple[Binding, ...]) -> Term:
    """The de Bruijn term of a named term.

    Parameters
    ----------
    term : Named
        The term.
    names : tuple of tuple of str and str
        The name and the sort of each free variable, outermost first.

    Returns
    -------
    Term
        The term.
    """
    if term[0] == "var":
        passed: list[str] = []
        for name, sort in reversed(names):
            if name == term[1]:
                return bound_var(sort, passed.count(sort))
            passed.append(sort)
        raise KeyError(term[1])
    arguments: list[TermArg] = []
    for position, argument in enumerate(term[1:]):
        if isinstance(argument, tuple) and argument[0] == "bind":
            sorts = [v.sort for v in SYSTEM_F.constructor(term[0]).bound_at(position)]
            scope = names + tuple(zip(argument[1], sorts, strict=True))
            arguments.append(from_named(argument[2], scope))
        elif isinstance(argument, tuple):
            arguments.append(from_named(argument, names))
        else:
            arguments.append(argument)
    return Term(op=term[0], args=tuple(arguments))
