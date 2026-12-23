"""Generated operations on the terms of a second-order binding signature.

Following Fiore, Plotkin, and Turi, the terms of a signature with binding
are the initial algebra of a signature endofunctor on presheaves over
contexts, and substitution is its monoid structure
[@fiore1999abstract]. The terms of a `Signature` are well-scoped de Bruijn
terms over one context of sorted variables: a variable is ``BoundVar(i)``,
the ``i``-th enclosing bound variable of any sort counted from the
innermost, and an argument that binds ``k`` variables is a term in a
context extended by ``k``. Indices of every sort thus share one space.
Autosubst 2 instead indexes a multi-sorted term by one scope per sort of
variables and instantiates it with a vector of parallel substitutions, one
component for each sort that occurs in a variable position
[@stark2019autosubst]. Bound names are kept by the signature for
printing only, so alpha-equivalent terms are structurally equal and
alpha-equality, hashing, and ordering are structural.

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

A context is written as a tuple of sorts, outermost first, so the variable
``BoundVar(i)`` of a context ``ctx`` has sort ``ctx[-1 - i]``.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Literal, Protocol

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.structural.signature import (
    DataLeaf,
    Signature,
    Substitution,
    SubstitutionError,
    Term,
    TermArg,
    bound_var,
    free_indices,
    substitute,
)

BOUND_VAR = "BoundVar"
"""The operator of a de Bruijn variable."""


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
        out of scope or of another sort.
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
                _variable_sort(argument, inner, argument_sort)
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
        return f"variable {term.args[0]}"
    return f"constructor {term.op!r}"


def _variable_sort(index: int, context: tuple[str, ...], expected: str | None) -> str:
    """The sort of a variable in a context.

    Parameters
    ----------
    index : int
        The de Bruijn index.
    context : tuple of str
        The context.
    expected : str or None
        The sort it must have.

    Returns
    -------
    str
        Its sort.

    Raises
    ------
    BindingError
        If it is out of scope or of another sort.
    """
    if index < 0 or index >= len(context):
        raise BindingError(
            f"variable {index} is out of scope in a context of {len(context)}"
        )
    found = context[-1 - index]
    if expected is not None and found != expected:
        raise BindingError(
            f"variable {index} has sort {found!r} where {expected!r} is required"
        )
    return found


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
        if len(node.args) != 1 or not isinstance(node.args[0], int):
            raise BindingError("a variable carries one integer index")
        return _variable_sort(node.args[0], context, None)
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


def weaken(term: Term, amount: int, signature: Signature) -> Term:
    """Move a term under ``amount`` new innermost variables.

    Parameters
    ----------
    term : Term
        The term.
    amount : int
        How many variables are added; at least zero.
    signature : Signature
        Its signature.

    Returns
    -------
    Term
        The term with each free index raised by ``amount``.
    """
    return substitute(term, Substitution.weakening(amount), signature)


def rename(
    term: Term, targets: Sequence[int], signature: Signature, shift: int | None = None
) -> Term:
    """Apply a renaming: free variable ``i`` becomes ``targets[i]``.

    Parameters
    ----------
    term : Term
        The term.
    targets : Sequence of int
        The new index of each of the innermost ``len(targets)`` variables.
    signature : Signature
        Its signature.
    shift : int or None
        Where the variables beyond ``targets`` go: variable ``i`` becomes
        ``i - len(targets) + shift``. ``None`` keeps them in place.

    Returns
    -------
    Term
        The renamed term.
    """
    count = len(targets)
    return substitute(
        term,
        Substitution.renaming(tuple(targets), count if shift is None else shift),
        signature,
    )


def instantiate(body: Term, values: Sequence[Term], signature: Signature) -> Term:
    """Instantiate the variables of one binder in its argument.

    ``body`` is an argument that binds ``len(values)`` variables, in
    declaration order, and ``values`` are terms in the binder's outer
    context. ``instantiate(M, (N,))`` is the ``M[N]`` of beta reduction.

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
    return substitute(
        body, Substitution(replacements=tuple(reversed(tuple(values)))), signature
    )


def free_variables(term: Term, signature: Signature) -> frozenset[int]:
    """The free variables of a term.

    Parameters
    ----------
    term : Term
        The term.
    signature : Signature
        Its signature.

    Returns
    -------
    frozenset of int
        Their indices in the term's context.
    """
    return free_indices(term, signature)


def strengthen(term: Term, drop: frozenset[int], signature: Signature) -> Term | None:
    """Remove unused variables from a term's context.

    Parameters
    ----------
    term : Term
        The term.
    drop : frozenset of int
        Variables of its context to remove; the others are renumbered.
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
    used = free_indices(term, signature)
    if used & drop:
        return None
    bound = max(max(used, default=-1), max(drop)) + 1
    targets: list[int] = []
    kept = 0
    for index in range(bound):
        if index in drop:
            targets.append(0)
        else:
            targets.append(kept)
            kept += 1
    return rename(term, targets, signature, shift=kept)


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
                index = node.args[0]
                assert isinstance(index, int)
                yield (1, BOUND_VAR, index)
                continue
            yield (2, node.op, len(node.args))
            stack.extend(reversed(node.args))
        else:
            yield _leaf_token(node)


def sort_key(term: Term) -> tuple[_Token, ...]:
    """A key that orders terms totally, consistently with equality.

    Variables precede constructor applications; applications compare by
    operator name, then arity, then arguments from left to right.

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
    context: Sequence[str] = (),
) -> Term:
    """The de Bruijn term of a named term.

    A name refers to the innermost enclosing binder of that name, then to
    ``context``.

    Parameters
    ----------
    term : NamedTerm or Name
        The named term.
    signature : Signature
        Its signature.
    context : Sequence of str
        The names of the free variables, outermost first.

    Returns
    -------
    Term
        The term.

    Raises
    ------
    BindingError
        If a name is unbound, an abstraction binds the wrong number of
        names, or a binding argument is given without an abstraction.
    """
    names = tuple(context)
    if isinstance(term, Name):
        return bound_var(_index_of(term.name, names))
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
                from_named(argument.body, signature, names + argument.names)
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
            index = _index_of(argument.name, names)
            arguments.append(index if declared.kind == "index" else bound_var(index))
        else:
            arguments.append(argument)
    return Term(op=term.op, args=tuple(arguments))


def _index_of(name: str, names: tuple[str, ...]) -> int:
    """The de Bruijn index of a name in a context.

    Parameters
    ----------
    name : str
        The name.
    names : tuple of str
        The context, outermost first.

    Returns
    -------
    int
        The index of its innermost occurrence.

    Raises
    ------
    BindingError
        If the name is not in the context.
    """
    for index, candidate in enumerate(reversed(names)):
        if candidate == name:
            return index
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
    context: Sequence[str] = (),
    naming: Literal["fresh", "level"] = "fresh",
) -> NamedTerm | Name:
    """A named term for a de Bruijn term, with fresh bound names.

    With ``naming="fresh"`` each binder uses its declared variable names,
    renamed apart from every name in scope. With ``naming="level"`` a bound
    variable is named by its declared name followed by its de Bruijn level
    inside the term, so names are distinct by construction; this is how
    the generated QIEC ``show`` names them. Either way no variable is
    captured: the result read back by `from_named` is the original term.

    Parameters
    ----------
    term : Term
        The term.
    signature : Signature
        Its signature.
    context : Sequence of str
        The names of the free variables, outermost first; a free variable
        beyond them is named ``#k`` for its index ``k`` past the context.
    naming : str
        ``"fresh"`` or ``"level"``.

    Returns
    -------
    NamedTerm or Name
        The named term.
    """
    names = tuple(context)
    outer = len(names)

    def name_of(index: int, scope: tuple[str, ...]) -> str:
        """The name of a variable in scope.

        Parameters
        ----------
        index : int
            Its de Bruijn index.
        scope : tuple of str
            The names in scope.

        Returns
        -------
        str
            Its name.
        """
        if index < len(scope):
            return scope[-1 - index]
        return f"#{index - len(scope)}"

    def visit(node: Term, scope: tuple[str, ...]) -> NamedTerm | Name:
        """Name one subterm.

        Parameters
        ----------
        node : Term
            The subterm.
        scope : tuple of str
            The names in scope.

        Returns
        -------
        NamedTerm or Name
            Its named form.
        """
        if node.op == BOUND_VAR:
            index = node.args[0]
            assert isinstance(index, int)
            return Name(name=name_of(index, scope))
        constructor = signature.constructor(node.op)
        arguments: list[NamedArgument] = []
        for position, argument in enumerate(node.args):
            bound = constructor.bound_at(position)
            declared = signature.sorts[constructor.domain[position]]
            if bound:
                taken = set(scope)
                fresh: list[str] = []
                for offset, variable in enumerate(bound):
                    if naming == "level":
                        chosen = f"{variable.name}{len(scope) - outer + offset}"
                    else:
                        chosen = _fresh(variable.name, taken)
                    taken.add(chosen)
                    fresh.append(chosen)
                assert isinstance(argument, Term)
                arguments.append(
                    Abstraction(
                        names=tuple(fresh),
                        body=visit(argument, scope + tuple(fresh)),
                    )
                )
            elif isinstance(argument, Term):
                arguments.append(visit(argument, scope))
            elif declared.kind == "index":
                assert isinstance(argument, int)
                arguments.append(Name(name=name_of(argument, scope)))
            else:
                arguments.append(argument)
        return NamedTerm(op=node.op, args=tuple(arguments))

    return visit(term, names)


def render(term: NamedTerm | Name, quote: str = "") -> str:
    """The text of a named term.

    Parameters
    ----------
    term : NamedTerm or Name
        The named term.
    quote : str
        Empty to write data leaves as Python literals, or a quotation mark
        written around string leaves instead, with other leaves bare.

    Returns
    -------
    str
        ``Op(arg, ...)`` with ``x, y. body`` for an abstraction and names
        bare.
    """
    if isinstance(term, Name):
        return term.name
    if not term.args:
        return term.op
    parts: list[str] = []
    for argument in term.args:
        if isinstance(argument, Abstraction):
            parts.append(f"{', '.join(argument.names)}. {render(argument.body, quote)}")
        elif isinstance(argument, NamedTerm | Name):
            parts.append(render(argument, quote))
        elif quote and isinstance(argument, str):
            parts.append(f"{quote}{argument}{quote}")
        elif quote:
            parts.append(str(argument))
        else:
            parts.append(repr(argument))
    return f"{term.op}({', '.join(parts)})"


def show(
    term: Term,
    signature: Signature,
    context: Sequence[str] = (),
    naming: Literal["fresh", "level"] = "fresh",
) -> str:
    """Print a term with fresh names for its bound variables.

    Parameters
    ----------
    term : Term
        The term.
    signature : Signature
        Its signature.
    context : Sequence of str
        Names of the free variables, outermost first.
    naming : str
        ``"fresh"`` for minimal renaming apart, or ``"level"`` for the
        names and string quoting of the generated QIEC ``show``.

    Returns
    -------
    str
        The text, as `render` writes `to_named` of the term.
    """
    named = to_named(term, signature, context, naming)
    return render(named, '"' if naming == "level" else "")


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


def _scoped[V](
    body: Term,
    environment: tuple[V, ...],
    run: Callable[[Term, tuple[V, ...]], V],
    arity: int,
) -> Scoped[V]:
    """The `Scoped` value of a binding argument.

    Parameters
    ----------
    body : Term
        The argument.
    environment : tuple
        The values in scope at the binder.
    run : Callable
        The fold.
    arity : int
        The number of variables bound.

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
        return run(body, environment + values)

    return Scoped(arity=arity, apply=apply)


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
    environment: Sequence[V] = (),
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
    environment : Sequence
        The value of each free variable, outermost first.

    Returns
    -------
    V
        The fold.

    Raises
    ------
    BindingError
        If a variable is outside the environment.
    """

    def run(node: Term, scope: tuple[V, ...]) -> V:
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
                    index = current.args[0]
                    assert isinstance(index, int)
                    value = _lookup(scope, index)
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
                done.append(_scoped(argument, scope, run, len(bound)))
            elif isinstance(argument, Term):
                current = argument
            elif declared.kind == "index":
                assert isinstance(argument, int)
                done.append(_lookup(scope, argument))
            else:
                done.append(argument)

    return run(term, tuple(environment))


def _lookup[V](environment: tuple[V, ...], index: int) -> V:
    """The value of a variable.

    Parameters
    ----------
    environment : tuple
        The values, outermost first.
    index : int
        The de Bruijn index.

    Returns
    -------
    V
        Its value.

    Raises
    ------
    BindingError
        If the index is outside the environment.
    """
    if index < 0 or index >= len(environment):
        raise BindingError(
            f"variable {index} is outside an environment of {len(environment)}"
        )
    return environment[-1 - index]


class Built(ValueModel):
    """A term as a function of the depth of the context it is placed in.

    The carrier of `TermAlgebra`: a variable is a de Bruijn level, so its
    index depends on how deep the context is where the term is used.

    Parameters
    ----------
    at : Callable[[int], Term]
        The term at each depth.
    """

    at: Callable[[int], Term] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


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

        def at(depth: int) -> Term:
            """Build the node in a context of ``depth`` variables.

            Parameters
            ----------
            depth : int
                The depth.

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
                    variables = [_level(depth + k) for k in range(len(bound))]
                    built.append(argument(*variables).at(depth + len(bound)))
                elif isinstance(argument, Built):
                    value = argument.at(depth)
                    if declared.kind == "index":
                        index = value.args[0]
                        assert value.op == BOUND_VAR and isinstance(index, int)
                        built.append(index)
                    else:
                        built.append(value)
                else:
                    built.append(argument)
            return Term(op=op, args=tuple(built))

        return Built(at=at)


def _level(level: int) -> Built:
    """The variable bound at a context level.

    Parameters
    ----------
    level : int
        The de Bruijn level, counted from the outermost variable.

    Returns
    -------
    Built
        The variable's index at each depth.
    """

    def at(depth: int) -> Term:
        """The variable's de Bruijn index at a depth.

        Parameters
        ----------
        depth : int
            The depth of the context.

        Returns
        -------
        Term
            ``BoundVar(depth - 1 - level)``.
        """
        return bound_var(depth - 1 - level)

    return Built(at=at)


def rebuild(term: Term, signature: Signature, depth: int = 0) -> Term:
    """Fold a term into the initial algebra, which gives it back.

    Parameters
    ----------
    term : Term
        A term in a context of ``depth`` variables.
    signature : Signature
        Its signature.
    depth : int
        The size of its context.

    Returns
    -------
    Term
        The same term.
    """
    environment = tuple(_level(level) for level in range(depth))
    return fold(term, signature, TermAlgebra(signature), environment).at(depth)


def environment_of(
    substitution: Mapping[int, Term] | Sequence[Term],
) -> tuple[Term, ...]:
    """Replacements of a finite context as an environment.

    Parameters
    ----------
    substitution : Mapping or Sequence
        The replacement of each variable, by index.

    Returns
    -------
    tuple of Term
        The replacements, outermost first.
    """
    if isinstance(substitution, Mapping):
        size = max(substitution, default=-1) + 1
        return tuple(substitution[size - 1 - i] for i in range(size))
    return tuple(reversed(tuple(substitution)))


__all__ = [
    "BOUND_VAR",
    "Abstraction",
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
    "environment_of",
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
    "strengthen",
    "substitute",
    "tokens",
    "to_named",
    "weaken",
]
