"""Generated operations on the terms of a second-order binding signature.

Following Fiore, Plotkin, and Turi, the terms of a signature with binding
are the initial algebra of a signature endofunctor on presheaves over
contexts, and substitution is its monoid structure
[@fiore1999abstract]. The terms of a `Signature` are well-scoped de Bruijn
terms over one scope for each sort of variables, as Autosubst 2 indexes a
multi-sorted term. A variable is ``BoundVar(S, i)``, the ``i``-th enclosing
bound variable of sort ``S`` counted from the innermost, and an argument
that binds variables is a term in a context extended by them, in which the
index of a variable of another sort is unchanged. A substitution is then a
vector of parallel substitutions, one component for each sort
[@stark2019autosubst]. Bound names are kept by the signature for printing
only, so alpha-equivalent terms are structurally equal and alpha-equality,
hashing, and ordering are structural.

Every signature has the operations of this module, generated from its
binding arities rather than written per signature:

- `rename` and `weaken`, the renamings;
- `substitute` (from `quivers.structural.signature`), the simultaneous
  substitution, and `instantiate`, the substitution of the variables of
  one binder;
- `free_variables`;
- `alpha_equal`, `content_hash`, `compare`, and `sort_key`;
- `to_named`, `from_named`, and `show`, which print with fresh names;
- `fold`, the unique map into an algebra that respects substitution, the
  Sigma-monoid fold of Fiore and Szamozvancev [@fiore2022formal].

A context is written as a tuple of sorts, outermost first, so ``BoundVar(S,
i)`` is a variable of a context when the context has more than ``i`` entries
of sort ``S``. A context whose variables have names is a tuple of `Binding`
pairs.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Callable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import Literal, Protocol

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.structural.signature import (
    BOUND_VAR,
    DataLeaf,
    Signature,
    Substitution,
    SubstitutionError,
    Term,
    TermArg,
    Variable,
    bound_var,
    free_indices,
    substitute,
    variable_of,
)

type Binding = tuple[str, str]
"""A named variable of a context: its name and its sort."""


class BindingError(ValueError):
    """A term does not fit the scope or the sorts its signature declares."""


# ---------------------------------------------------------------------------
# arities and scopes


def binder_arity(signature: Signature, op: str) -> tuple[int, ...]:
    """How many variables each argument of a constructor binds.

    A binder pattern ``Lam(x. body)`` is well formed exactly when it gives
    each argument as many names as this arity says.

    Parameters
    ----------
    signature : Signature
        The signature.
    op : str
        A constructor of it.

    Returns
    -------
    tuple of int
        One count per argument.

    Raises
    ------
    KeyError
        If ``op`` is not a constructor.
    """
    return signature.constructor(op).binding_arity


def argument_context(
    signature: Signature, op: str, position: int, context: tuple[str, ...]
) -> tuple[str, ...]:
    """The context of one argument of a constructor.

    Parameters
    ----------
    signature : Signature
        The signature.
    op : str
        The constructor.
    position : int
        The argument.
    context : tuple of str
        The sorts of the variables in scope at the constructor, outermost
        first.

    Returns
    -------
    tuple of str
        The context extended by the argument's bound variables.
    """
    scope = signature.constructor(op).bound_at(position)
    return context + tuple(variable.sort for variable in scope)


def sort_of(term: Term, signature: Signature) -> str:
    """The sort of a term, read off its outermost node.

    Parameters
    ----------
    term : Term
        The term.
    signature : Signature
        Its signature.

    Returns
    -------
    str
        A variable's own sort, or the codomain of the constructor.
    """
    if term.op == BOUND_VAR:
        return variable_of(term)[0]
    return signature.constructor(term.op).codomain


def check_term(
    term: Term,
    signature: Signature,
    context: tuple[str, ...] = (),
    sort: str | None = None,
) -> str:
    """Check that a term is well scoped and well sorted, and give its sort.

    Parameters
    ----------
    term : Term
        The term.
    signature : Signature
        Its signature.
    context : tuple of str
        The sorts of its free variables, outermost first.
    sort : str or None
        The sort it must have, or ``None`` to accept any object sort.

    Returns
    -------
    str
        The term's sort.

    Raises
    ------
    BindingError
        If a constructor is undeclared or applied to the wrong number of
        arguments, an argument has the wrong kind or sort, or a variable is
        out of scope or of an undeclared sort.
    """
    stack: list[tuple[Term, tuple[str, ...], str | None]] = [(term, context, sort)]
    root_sort: str | None = None
    while stack:
        node, scope, expected = stack.pop()
        found = _node_sort(node, signature, scope)
        if expected is not None and found != expected:
            raise BindingError(
                f"{_describe(node)} has sort {found!r} where {expected!r} is required"
            )
        if root_sort is None:
            root_sort = found
        if node.op == BOUND_VAR:
            continue
        constructor = signature.constructor(node.op)
        for position, (argument_sort, argument) in enumerate(
            zip(constructor.domain, node.args, strict=True)
        ):
            inner = argument_context(signature, node.op, position, scope)
            declared = signature.sorts[argument_sort]
            if declared.kind == "object":
                if not isinstance(argument, Term):
                    raise BindingError(
                        f"{node.op!r} takes a term of sort {argument_sort!r} at "
                        f"position {position}, got {type(argument).__name__}"
                    )
                stack.append((argument, inner, argument_sort))
            elif declared.kind == "index":
                if not isinstance(argument, int) or isinstance(argument, bool):
                    raise BindingError(
                        f"{node.op!r} takes a variable index at position {position}"
                    )
                _check_scope(argument_sort, argument, inner)
            elif isinstance(argument, Term):
                raise BindingError(
                    f"{node.op!r} takes a data value at position {position}, got a term"
                )
    assert root_sort is not None
    return root_sort


def _describe(term: Term) -> str:
    """A short description of a node for diagnostics.

    Parameters
    ----------
    term : Term
        The node.

    Returns
    -------
    str
        ``variable i`` or ``constructor 'op'``.
    """
    if term.op == BOUND_VAR:
        return "variable " + " ".join(str(part) for part in reversed(term.args))
    return f"constructor {term.op!r}"


def _check_scope(sort: str, index: int, context: tuple[str, ...]) -> None:
    """Require a variable to be in scope.

    Parameters
    ----------
    sort : str
        Its sort.
    index : int
        Its index among the variables of that sort.
    context : tuple of str
        The context.

    Raises
    ------
    BindingError
        If it is out of scope.
    """
    known = context.count(sort)
    if index < 0 or index >= known:
        raise BindingError(
            f"variable {index} of sort {sort!r} is out of scope in a context with "
            f"{known} variables of that sort"
        )


def _node_sort(node: Term, signature: Signature, context: tuple[str, ...]) -> str:
    """The sort of one node.

    Parameters
    ----------
    node : Term
        The node.
    signature : Signature
        The signature.
    context : tuple of str
        Its context.

    Returns
    -------
    str
        Its sort.

    Raises
    ------
    BindingError
        If it is an undeclared constructor, has the wrong arity, or is an
        out-of-scope variable.
    """
    if node.op == BOUND_VAR:
        try:
            sort, index = variable_of(node)
        except ValueError as error:
            raise BindingError("a variable carries its sort and one index") from error
        declared = signature.sorts.get(sort)
        if declared is None or declared.kind != "object":
            raise BindingError(
                f"a variable is a term of an object sort of signature "
                f"{signature.name!r}, and {sort!r} is not one"
            )
        _check_scope(sort, index, context)
        return sort
    constructor = signature.constructors.get(node.op)
    if constructor is None:
        raise BindingError(
            f"{node.op!r} is not a constructor of signature {signature.name!r}"
        )
    if len(node.args) != constructor.arity:
        raise BindingError(
            f"{node.op!r} takes {constructor.arity} arguments, got {len(node.args)}"
        )
    return constructor.codomain


# ---------------------------------------------------------------------------
# renaming, substitution, instantiation


def weaken(term: Term, binders: Sequence[str], signature: Signature) -> Term:
    """Move a term under new innermost variables.

    Parameters
    ----------
    term : Term
        The term.
    binders : Sequence of str
        The sort of each variable that is added.
    signature : Signature
        Its signature.

    Returns
    -------
    Term
        The term with each free index raised by the number of added
        variables of its sort.
    """
    return substitute(term, Substitution.weakening(binders), signature)


def rename(
    term: Term,
    targets: Mapping[str, Sequence[int]],
    signature: Signature,
    shifts: Mapping[str, int] | None = None,
) -> Term:
    """Apply a renaming: free variable ``i`` of a sort becomes ``targets[sort][i]``.

    Parameters
    ----------
    term : Term
        The term.
    targets : Mapping of str to Sequence of int
        For each sort, the new index of each of the innermost variables of
        the sort; a sort that is absent has none.
    signature : Signature
        Its signature.
    shifts : Mapping of str to int, or None
        Where the variables beyond ``targets`` go: variable ``i`` of a sort
        becomes ``i - len(targets[sort]) + shifts[sort]``. A sort that is
        absent, or ``None``, keeps them in place.

    Returns
    -------
    Term
        The renamed term.
    """
    given = {} if shifts is None else shifts
    kept = {sort: len(images) for sort, images in targets.items()}
    return substitute(
        term, Substitution.renaming(targets, {**kept, **given}), signature
    )


def instantiate(body: Term, values: Sequence[Term], signature: Signature) -> Term:
    """Instantiate the variables of one binder in its argument.

    ``body`` is an argument that binds ``len(values)`` variables, in
    declaration order, and ``values`` are terms in the binder's outer
    context, each of its variable's sort. ``instantiate(M, (N,))`` is the
    ``M[N]`` of beta reduction.

    Parameters
    ----------
    body : Term
        The argument, in the extended context.
    values : Sequence of Term
        One term per bound variable, outermost first.
    signature : Signature
        The signature.

    Returns
    -------
    Term
        The body with the bound variables replaced, in the outer context.
    """
    sorts = tuple(sort_of(value, signature) for value in values)
    return substitute(body, Substitution.instantiating(sorts, values), signature)


def free_variables(term: Term, signature: Signature) -> frozenset[Variable]:
    """The free variables of a term.

    Parameters
    ----------
    term : Term
        The term.
    signature : Signature
        Its signature.

    Returns
    -------
    frozenset of tuple of str and int
        The sort of each, and its index among the variables of that sort in
        the term's context.
    """
    return free_indices(term, signature)


def strengthen(
    term: Term, drop: frozenset[Variable], signature: Signature
) -> Term | None:
    """Remove unused variables from a term's context.

    Parameters
    ----------
    term : Term
        The term.
    drop : frozenset of tuple of str and int
        Variables of its context to remove, each its sort and its index;
        the others of the same sort are renumbered.
    signature : Signature
        Its signature.

    Returns
    -------
    Term or None
        The term in the smaller context, or ``None`` when it uses one of
        the dropped variables.
    """
    if not drop:
        return term
    if free_indices(term, signature) & drop:
        return None
    targets: dict[str, list[int]] = {}
    shifts: dict[str, int] = {}
    for sort in {sort for sort, _ in drop}:
        dropped = {index for own, index in drop if own == sort}
        images: list[int] = []
        kept = 0
        for index in range(max(dropped) + 1):
            images.append(0 if index in dropped else kept)
            kept += index not in dropped
        targets[sort] = images
        shifts[sort] = kept
    return rename(term, targets, signature, shifts)


def level_name(level: int) -> str:
    """The canonical name of the variable bound at a de Bruijn level.

    Naming every bound variable by its level (the number of binders
    outside it) makes alpha-equivalent named terms identical, which is how
    a deduction's ``binders`` identify alpha-equivalent logical forms.

    Parameters
    ----------
    level : int
        The level, counted from the outermost binder.

    Returns
    -------
    str
        ``#v<level>``, which no source name can spell.
    """
    return f"#v{level}"


# ---------------------------------------------------------------------------
# equality, hashing, ordering


def alpha_equal(left: Term, right: Term) -> bool:
    """Whether two terms are alpha-equivalent.

    Terms are de Bruijn, so alpha-equivalence is structural equality.

    Parameters
    ----------
    left, right : Term
        The terms.

    Returns
    -------
    bool
        ``True`` when they differ at most in the names of bound variables.
    """
    return left == right


type _Token = tuple[int, str, int] | tuple[int, str, str] | tuple[int, str, bytes]


def _leaf_token(value: DataLeaf | int) -> tuple[int, str, str] | tuple[int, str, bytes]:
    """The ordering token of a data leaf.

    Leaves compare first by type, then by value, so ``1``, ``1.0`` and
    ``True`` are distinct and ordered.

    Parameters
    ----------
    value : DataLeaf
        The leaf.

    Returns
    -------
    tuple
        The token.
    """
    if isinstance(value, bytes):
        return (3, "bytes", value)
    if isinstance(value, bool):
        return (3, "bool", "1" if value else "0")
    if isinstance(value, int):
        sign = "0" if value < 0 else "1"
        digits = str(abs(value))
        if value < 0:
            digits = "".join(chr(ord("9") - ord(c) + ord("0")) for c in digits)
            return (3, "int", f"{sign}{chr(255 - len(digits))}{digits}")
        return (3, "int", f"{sign}{chr(len(digits))}{digits}")
    if isinstance(value, float):
        bits = struct.unpack(">Q", struct.pack(">d", value))[0]
        key = bits ^ 0xFFFFFFFFFFFFFFFF if bits >> 63 else bits | (1 << 63)
        return (3, "float", f"{key:016x}")
    return (3, "str", value)


def tokens(term: Term) -> Iterator[_Token]:
    """The prefix encoding of a term, one token per node and leaf.

    The encoding records each operator with its arity, so it is
    injective; comparing encodings lexicographically is a total order
    consistent with equality.

    Parameters
    ----------
    term : Term
        The term.

    Yields
    ------
    tuple
        The tokens, in prefix order.
    """
    stack: list[TermArg] = [term]
    while stack:
        node = stack.pop()
        if isinstance(node, Term):
            if node.op == BOUND_VAR:
                yield (1, *variable_of(node))
                continue
            yield (2, node.op, len(node.args))
            stack.extend(reversed(node.args))
        else:
            yield _leaf_token(node)


def sort_key(term: Term) -> tuple[_Token, ...]:
    """A key that orders terms totally, consistently with equality.

    Variables precede constructor applications and compare by sort, then
    index; applications compare by operator name, then arity, then arguments
    from left to right.

    Parameters
    ----------
    term : Term
        The term.

    Returns
    -------
    tuple
        The key.
    """
    return tuple(tokens(term))


def compare(left: Term, right: Term) -> int:
    """Compare two terms in the total order of `sort_key`.

    Parameters
    ----------
    left, right : Term
        The terms.

    Returns
    -------
    int
        ``-1``, ``0``, or ``1``.
    """
    for one, two in zip(tokens(left), tokens(right)):
        if one != two:
            return -1 if one < two else 1
    one_key, two_key = sort_key(left), sort_key(right)
    if len(one_key) == len(two_key):
        return 0
    return -1 if len(one_key) < len(two_key) else 1


def content_hash(term: Term) -> str:
    """A stable, alpha-invariant content hash of a term.

    The hash is the SHA-256 digest of the prefix encoding, so it is the
    same in every process and for alpha-equivalent terms, unlike Python's
    salted ``hash``.

    Parameters
    ----------
    term : Term
        The term.

    Returns
    -------
    str
        The hexadecimal digest.
    """
    digest = hashlib.sha256()
    for kind, name, payload in tokens(term):
        encoded_name = name.encode()
        digest.update(bytes((kind,)))
        digest.update(len(encoded_name).to_bytes(4, "big"))
        digest.update(encoded_name)
        if isinstance(payload, bytes):
            data = payload
        elif isinstance(payload, int):
            data = str(payload).encode()
        else:
            data = payload.encode()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# named terms and printing


class Name(dx.Model):
    """A variable written by name in a named term.

    Parameters
    ----------
    name : str
        The variable's name.
    """

    name: str


class Abstraction(ValueModel):
    """An argument that binds names: the ``x, y. body`` of ``Op(x, y. body)``.

    Parameters
    ----------
    names : tuple of str
        The bound names, outermost first.
    body : NamedTerm or Name
        The argument.
    """

    names: tuple[str, ...] = ()
    body: NamedTerm | Name = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


type NamedArgument = NamedTerm | Name | Abstraction | DataLeaf
"""An argument of a named term."""


class NamedTerm(ValueModel):
    """A term written with named variables.

    An argument that binds variables is an `Abstraction`; a variable is a
    `Name`. Named terms are what a reader writes and what `show` prints;
    `from_named` gives the de Bruijn term.

    Parameters
    ----------
    op : str
        The constructor.
    args : tuple of NamedArgument
        Its arguments.
    """

    op: str
    args: tuple = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)


def from_named(
    term: NamedTerm | Name,
    signature: Signature,
    context: Sequence[Binding] = (),
) -> Term:
    """The de Bruijn term of a named term.

    A name refers to the innermost enclosing binder of that name, then to
    ``context``. Its index counts the variables of its own sort bound inside
    that binder.

    Parameters
    ----------
    term : NamedTerm or Name
        The named term.
    signature : Signature
        Its signature.
    context : Sequence of tuple of str and str
        The name and the sort of each free variable, outermost first.

    Returns
    -------
    Term
        The term.

    Raises
    ------
    BindingError
        If a name is unbound or its variable has another sort than its
        position, an abstraction binds the wrong number of names, or a
        binding argument is given without an abstraction.
    """
    names = tuple(context)
    if isinstance(term, Name):
        return bound_var(*_variable_named(term.name, names))
    constructor = signature.constructors.get(term.op)
    if constructor is None:
        raise BindingError(
            f"{term.op!r} is not a constructor of signature {signature.name!r}"
        )
    if len(term.args) != constructor.arity:
        raise BindingError(
            f"{term.op!r} takes {constructor.arity} arguments, got {len(term.args)}"
        )
    arguments: list[TermArg] = []
    for position, argument in enumerate(term.args):
        scope = constructor.bound_at(position)
        declared = signature.sorts[constructor.domain[position]]
        if isinstance(argument, Abstraction):
            if len(argument.names) != len(scope):
                raise BindingError(
                    f"{term.op!r} binds {len(scope)} variables at position "
                    f"{position}, got {len(argument.names)} names"
                )
            arguments.append(
                from_named(
                    argument.body,
                    signature,
                    names
                    + tuple(
                        (name, variable.sort)
                        for name, variable in zip(argument.names, scope, strict=True)
                    ),
                )
            )
            continue
        if scope:
            raise BindingError(
                f"{term.op!r} binds {len(scope)} variables at position {position}; "
                "write them as names before a dot"
            )
        if isinstance(argument, NamedTerm):
            arguments.append(from_named(argument, signature, names))
        elif isinstance(argument, Name):
            sort, index = _variable_named(argument.name, names)
            if sort != declared.name:
                raise BindingError(
                    f"variable {argument.name!r} of sort {sort!r} stands where "
                    f"{term.op!r} takes {declared.name!r}"
                )
            arguments.append(
                index if declared.kind == "index" else bound_var(sort, index)
            )
        else:
            arguments.append(argument)
    return Term(op=term.op, args=tuple(arguments))


def _variable_named(name: str, names: tuple[Binding, ...]) -> Variable:
    """The variable a name refers to in a context.

    Parameters
    ----------
    name : str
        The name.
    names : tuple of tuple of str and str
        The context, outermost first.

    Returns
    -------
    tuple of str and int
        The sort of its innermost occurrence, and the index among the
        variables of that sort.

    Raises
    ------
    BindingError
        If the name is not in the context.
    """
    passed: list[str] = []
    for candidate, sort in reversed(names):
        if candidate == name:
            return sort, passed.count(sort)
        passed.append(sort)
    raise BindingError(f"variable {name!r} is not bound")


def _fresh(base: str, taken: set[str]) -> str:
    """A name not yet taken, derived from a base.

    Parameters
    ----------
    base : str
        The preferred name.
    taken : set of str
        The names in use.

    Returns
    -------
    str
        ``base`` or ``base`` followed by the least positive integer that
        makes it free.
    """
    if base not in taken:
        return base
    suffix = 1
    while f"{base}{suffix}" in taken:
        suffix += 1
    return f"{base}{suffix}"


def to_named(
    term: Term,
    signature: Signature,
    context: Sequence[Binding] = (),
    naming: Literal["fresh", "level"] = "fresh",
) -> NamedTerm | Name:
    """A named term for a de Bruijn term, with fresh bound names.

    With ``naming="fresh"`` each binder uses its declared variable names,
    renamed apart from every name in scope. With ``naming="level"`` a bound
    variable is named by its declared name followed by the number of
    binders of any sort around it inside the term, so names are distinct by
    construction; this is how
    the generated QIEC ``show`` names them. Either way no variable is
    captured: the result read back by `from_named` is the original term.

    Parameters
    ----------
    term : Term
        The term.
    signature : Signature
        Its signature.
    context : Sequence of tuple of str and str
        The name and the sort of each free variable, outermost first; a
        free variable beyond them is named ``#k`` for its index ``k`` past
        those of its sort, after the sort's name when the signature has
        variables of several sorts.
    naming : str
        ``"fresh"`` or ``"level"``.

    Returns
    -------
    NamedTerm or Name
        The named term.
    """
    names = tuple(context)
    outer = len(names)

    several = len(signature.variable_sorts) > 1

    def name_of(sort: str, index: int, scope: tuple[Binding, ...]) -> str:
        """The name of a variable in scope.

        Parameters
        ----------
        sort : str
            Its sort.
        index : int
            Its index among the variables of that sort.
        scope : tuple of tuple of str and str
            The variables in scope.

        Returns
        -------
        str
            Its name; ``#k`` for the ``k``-th variable outside the scope,
            and ``#`` with the index for a negative one, which names none.
        """
        own = [name for name, of in scope if of == sort]
        if 0 <= index < len(own):
            return own[-1 - index]
        beyond = index if index < 0 else index - len(own)
        return f"{sort if several else ''}#{beyond}"

    def visit(node: Term, scope: tuple[Binding, ...]) -> NamedTerm | Name:
        """Name one subterm.

        Parameters
        ----------
        node : Term
            The subterm.
        scope : tuple of tuple of str and str
            The variables in scope.

        Returns
        -------
        NamedTerm or Name
            Its named form.
        """
        if node.op == BOUND_VAR:
            return Name(name=name_of(*variable_of(node), scope))
        constructor = signature.constructor(node.op)
        arguments: list[NamedArgument] = []
        for position, argument in enumerate(node.args):
            bound = constructor.bound_at(position)
            declared = signature.sorts[constructor.domain[position]]
            if bound:
                taken = {name for name, _ in scope}
                fresh: list[Binding] = []
                for offset, variable in enumerate(bound):
                    if naming == "level":
                        chosen = f"{variable.name}{len(scope) - outer + offset}"
                    else:
                        chosen = _fresh(variable.name, taken)
                    taken.add(chosen)
                    fresh.append((chosen, variable.sort))
                assert isinstance(argument, Term)
                arguments.append(
                    Abstraction(
                        names=tuple(name for name, _ in fresh),
                        body=visit(argument, scope + tuple(fresh)),
                    )
                )
            elif isinstance(argument, Term):
                arguments.append(visit(argument, scope))
            elif declared.kind == "index":
                assert isinstance(argument, int)
                arguments.append(Name(name=name_of(declared.name, argument, scope)))
            else:
                arguments.append(argument)
        return NamedTerm(op=node.op, args=tuple(arguments))

    return visit(term, names)


_AS_NAMED: Mapping[str, str] = MappingProxyType({})


def render(
    term: NamedTerm | Name, quote: str = "", written: Mapping[str, str] = _AS_NAMED
) -> str:
    """The text of a named term.

    Parameters
    ----------
    term : NamedTerm or Name
        The named term.
    quote : str
        Empty to write data leaves as Python literals, or a quotation mark
        written around string leaves instead, with other leaves bare.
    written : Mapping of str to str
        How to write a constructor, by its name; one left out is written
        as it is named.

    Returns
    -------
    str
        ``Op(arg, ...)`` with ``x, y. body`` for an abstraction and names
        bare.
    """
    if isinstance(term, Name):
        return term.name
    head = written.get(term.op, term.op)
    if not term.args:
        return head
    parts: list[str] = []
    for argument in term.args:
        if isinstance(argument, Abstraction):
            body = render(argument.body, quote, written)
            parts.append(f"{', '.join(argument.names)}. {body}")
        elif isinstance(argument, NamedTerm | Name):
            parts.append(render(argument, quote, written))
        elif quote and isinstance(argument, str):
            parts.append(f"{quote}{argument}{quote}")
        elif quote:
            parts.append(str(argument))
        else:
            parts.append(repr(argument))
    return f"{head}({', '.join(parts)})"


def show(
    term: Term,
    signature: Signature,
    context: Sequence[Binding] = (),
    naming: Literal["fresh", "level"] = "fresh",
) -> str:
    """Print a term with fresh names for its bound variables.

    Parameters
    ----------
    term : Term
        The term.
    signature : Signature
        Its signature.
    context : Sequence of tuple of str and str
        The name and the sort of each free variable, outermost first.
    naming : str
        ``"fresh"`` for minimal renaming apart, or ``"level"`` for the
        names and string quoting of the generated QIEC ``show``.

    Returns
    -------
    str
        The text, as `render` writes `to_named` of the term, with a
        constructor of an extending sort under the name it is written with.
    """
    named = to_named(term, signature, context, naming)
    written = {item.name: item.member for item in signature.constructors_t}
    return render(named, '"' if naming == "level" else "", written)


# ---------------------------------------------------------------------------
# folds into substitution-respecting algebras


class Scoped[V](ValueModel):
    """The value of a binding argument: a function of its bound variables.

    Applying it to one value per bound variable, outermost first, folds the
    argument in the environment extended by them. It is the abstraction of
    a Sigma-monoid's operations over the context presheaf.

    Parameters
    ----------
    arity : int
        The number of variables bound.
    apply : Callable
        The fold of the argument as a function of the bound values.
    """

    arity: int
    apply: Callable[[tuple[V, ...]], V] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def __call__(self, *values: V) -> V:
        """Fold the argument with its bound variables given values.

        Parameters
        ----------
        *values : V
            One value per bound variable, outermost first.

        Returns
        -------
        V
            The fold of the argument.

        Raises
        ------
        BindingError
            If the number of values differs from the binding arity.
        """
        if len(values) != self.arity:
            raise BindingError(
                f"a binding argument takes {self.arity} values, got {len(values)}"
            )
        return self.apply(tuple(values))


type _Environment[V] = tuple[tuple[str, V], ...]
"""The sort and the value of each variable in scope, outermost first."""


def _scoped[V](
    body: Term,
    environment: _Environment[V],
    run: Callable[[Term, _Environment[V]], V],
    binders: tuple[str, ...],
) -> Scoped[V]:
    """The `Scoped` value of a binding argument.

    Parameters
    ----------
    body : Term
        The argument.
    environment : tuple
        The variables in scope at the binder.
    run : Callable
        The fold.
    binders : tuple of str
        The sorts of the variables bound, outermost first.

    Returns
    -------
    Scoped
        The function of the bound values.
    """

    def apply(values: tuple[V, ...]) -> V:
        """Fold the body in the extended environment.

        Parameters
        ----------
        values : tuple
            The bound values, outermost first.

        Returns
        -------
        V
            The fold.
        """
        return run(body, environment + tuple(zip(binders, values, strict=True)))

    return Scoped(arity=len(binders), apply=apply)


type FoldArgument[V] = V | Scoped[V] | DataLeaf
"""What an algebra operation receives at one argument position."""


class SubstitutionAlgebra[V](Protocol):
    """An algebra of a binding signature: one operation per constructor.

    ``operation`` receives, for each argument, the fold of an unbound object
    argument, a `Scoped` function for a binding argument, the raw value of a
    data argument, or the environment's value of the variable at an index
    argument. Variables are interpreted by the environment, so the fold
    respects substitution: ``fold(substitute(t, s), env)`` equals
    ``fold(t, env')`` where ``env'`` holds the fold of each replacement.
    """

    def operation(self, op: str, arguments: tuple[FoldArgument[V], ...]) -> V:
        """Interpret one constructor.

        Parameters
        ----------
        op : str
            The constructor.
        arguments : tuple
            Its folded arguments.

        Returns
        -------
        V
            The value.
        """
        ...


def fold[V](
    term: Term,
    signature: Signature,
    algebra: SubstitutionAlgebra[V],
    environment: Sequence[tuple[str, V]] = (),
) -> V:
    """The unique substitution-respecting map from terms into an algebra.

    Unbound object arguments are folded before their parent with an
    explicit stack, so long first-order spines do not exhaust the
    interpreter's recursion limit; a binding argument is folded when the
    algebra applies its `Scoped` value.

    Parameters
    ----------
    term : Term
        The term.
    signature : Signature
        Its signature.
    algebra : SubstitutionAlgebra
        The algebra.
    environment : Sequence of tuple of str and V
        The sort and the value of each free variable, outermost first.

    Returns
    -------
    V
        The fold.

    Raises
    ------
    BindingError
        If a variable is outside the environment.
    """

    def run(node: Term, scope: _Environment[V]) -> V:
        """Fold one term in an environment.

        Parameters
        ----------
        node : Term
            The term.
        scope : tuple
            The environment.

        Returns
        -------
        V
            Its fold.
        """
        frames: list[tuple[Term, list[FoldArgument[V]]]] = []
        result: V | None = None
        current: Term | None = node
        while True:
            if current is not None:
                if current.op == BOUND_VAR:
                    value = _lookup(scope, *variable_of(current))
                    current = None
                    if not frames:
                        return value
                    frames[-1][1].append(value)
                else:
                    frames.append((current, []))
                    current = None
                continue
            parent, done = frames[-1]
            constructor = signature.constructor(parent.op)
            position = len(done)
            if position == len(parent.args):
                frames.pop()
                result = algebra.operation(parent.op, tuple(done))
                if not frames:
                    return result
                frames[-1][1].append(result)
                continue
            argument = parent.args[position]
            bound = constructor.bound_at(position)
            declared = signature.sorts[constructor.domain[position]]
            if bound:
                assert isinstance(argument, Term)
                binders = tuple(variable.sort for variable in bound)
                done.append(_scoped(argument, scope, run, binders))
            elif isinstance(argument, Term):
                current = argument
            elif declared.kind == "index":
                assert isinstance(argument, int)
                done.append(_lookup(scope, declared.name, argument))
            else:
                done.append(argument)

    return run(term, tuple(environment))


def _lookup[V](environment: _Environment[V], sort: str, index: int) -> V:
    """The value of a variable.

    Parameters
    ----------
    environment : tuple
        The sort and the value of each variable, outermost first.
    sort : str
        The variable's sort.
    index : int
        Its index among the variables of that sort.

    Returns
    -------
    V
        Its value.

    Raises
    ------
    BindingError
        If the index is outside the environment.
    """
    values = [value for of, value in environment if of == sort]
    if index < 0 or index >= len(values):
        raise BindingError(
            f"variable {index} of sort {sort!r} is outside an environment with "
            f"{len(values)} variables of that sort"
        )
    return values[-1 - index]


type Depth = Mapping[str, int]
"""How many variables of each sort a context has; an absent sort has none."""


def _deeper(depth: Depth, binders: Sequence[str]) -> Depth:
    """The depth of a context extended by some variables.

    Parameters
    ----------
    depth : Mapping of str to int
        The context's depth.
    binders : Sequence of str
        The sort of each variable that is added.

    Returns
    -------
    Mapping of str to int
        The extended context's depth.
    """
    extended = dict(depth)
    for sort in binders:
        extended[sort] = extended.get(sort, 0) + 1
    return extended


class Built(ValueModel):
    """A term as a function of the depth of the context it is placed in.

    The carrier of `TermAlgebra`: a variable is a de Bruijn level, so its
    index depends on how many variables of its sort the context has where the
    term is used.

    Parameters
    ----------
    at : Callable[[Mapping[str, int]], Term]
        The term at each depth, the number of variables of each sort.
    """

    at: Callable[[Depth], Term] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


class TermAlgebra:
    """The initial algebra: folding a term rebuilds it, as a check of `fold`.

    Parameters
    ----------
    signature : Signature
        The signature.
    """

    def __init__(self, signature: Signature) -> None:
        self.signature = signature

    def operation(self, op: str, arguments: tuple[FoldArgument[Built], ...]) -> Built:
        """Rebuild one constructor at any depth.

        Parameters
        ----------
        op : str
            The constructor.
        arguments : tuple
            Its folded arguments.

        Returns
        -------
        Built
            The node as a function of the depth of its context.
        """
        constructor = self.signature.constructor(op)

        def at(depth: Depth) -> Term:
            """Build the node in a context of some depth.

            Parameters
            ----------
            depth : Mapping of str to int
                How many variables of each sort the context has.

            Returns
            -------
            Term
                The node.
            """
            built: list[TermArg] = []
            for position, argument in enumerate(arguments):
                bound = constructor.bound_at(position)
                declared = self.signature.sorts[constructor.domain[position]]
                if isinstance(argument, Scoped):
                    binders = tuple(variable.sort for variable in bound)
                    variables = [
                        _level(sort, depth.get(sort, 0) + binders[:k].count(sort))
                        for k, sort in enumerate(binders)
                    ]
                    built.append(argument(*variables).at(_deeper(depth, binders)))
                elif isinstance(argument, Built):
                    value = argument.at(depth)
                    if declared.kind == "index":
                        built.append(variable_of(value)[1])
                    else:
                        built.append(value)
                else:
                    built.append(argument)
            return Term(op=op, args=tuple(built))

        return Built(at=at)


def _level(sort: str, level: int) -> Built:
    """The variable of a sort bound at a context level.

    Parameters
    ----------
    sort : str
        The sort.
    level : int
        The de Bruijn level among the variables of that sort, counted from
        the outermost.

    Returns
    -------
    Built
        The variable's index at each depth.
    """

    def at(depth: Depth) -> Term:
        """The variable's de Bruijn index at a depth.

        Parameters
        ----------
        depth : Mapping of str to int
            How many variables of each sort the context has.

        Returns
        -------
        Term
            ``BoundVar(sort, depth[sort] - 1 - level)``.
        """
        return bound_var(sort, depth[sort] - 1 - level)

    return Built(at=at)


def rebuild(term: Term, signature: Signature, context: tuple[str, ...] = ()) -> Term:
    """Fold a term into the initial algebra, which gives it back.

    Parameters
    ----------
    term : Term
        The term.
    signature : Signature
        Its signature.
    context : tuple of str
        The sorts of its free variables, outermost first.

    Returns
    -------
    Term
        The same term.
    """
    environment = tuple(
        (sort, _level(sort, context[:position].count(sort)))
        for position, sort in enumerate(context)
    )
    folded = fold(term, signature, TermAlgebra(signature), environment)
    return folded.at(_deeper({}, context))


__all__ = [
    "BOUND_VAR",
    "Abstraction",
    "Binding",
    "BindingError",
    "Built",
    "FoldArgument",
    "Name",
    "NamedArgument",
    "NamedTerm",
    "Scoped",
    "Substitution",
    "SubstitutionAlgebra",
    "SubstitutionError",
    "TermAlgebra",
    "alpha_equal",
    "argument_context",
    "binder_arity",
    "check_term",
    "compare",
    "content_hash",
    "fold",
    "free_variables",
    "from_named",
    "instantiate",
    "level_name",
    "rebuild",
    "rename",
    "render",
    "show",
    "sort_key",
    "sort_of",
    "strengthen",
    "substitute",
    "tokens",
    "to_named",
    "weaken",
]
