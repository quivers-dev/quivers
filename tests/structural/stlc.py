"""The simply typed lambda calculus with products and a monad.

The signature, its typing judgment written as moded rules, and seeded
generators of well-typed terms, shared by the rewriting, normalization,
and judgment tests.
"""

from __future__ import annotations

import random

from quivers.structural.theories.judgments import (
    JudgmentArgument,
    JudgmentForm,
    JudgmentRule,
    JudgmentSystem,
    rule_from_text,
)
from quivers.structural.signature import (
    BoundVariable,
    Constructor,
    Signature,
    Sort,
    SortVocabEntry,
    Term,
    bound_var,
)

CONSTANTS = ("c", "d", "f", "g", "id", "succ", "zero")
"""The names of the constants."""

BASES = ("o", "nat")
"""The base types."""


def _binder(name: str) -> tuple[tuple[BoundVariable, ...], ...]:
    """The scopes of a constructor whose last argument binds one term.

    Parameters
    ----------
    name : str
        The bound variable's display name.

    Returns
    -------
    tuple
        The scopes, filled in by the caller's arity.
    """
    return ((BoundVariable(name=name, sort="Term"),),)


SIGNATURE = Signature(
    name="Lambda",
    sorts_t=(
        Sort(name="Term", kind="object"),
        Sort(name="Type", kind="object"),
        Sort(
            name="Name",
            kind="data",
            vocab=tuple(
                SortVocabEntry(kind="string", value=v) for v in (*CONSTANTS, *BASES)
            ),
        ),
    ),
    constructors_t=(
        Constructor(name="Base", domain=("Name",), codomain="Type"),
        Constructor(name="Arr", domain=("Type", "Type"), codomain="Type"),
        Constructor(name="Prod", domain=("Type", "Type"), codomain="Type"),
        Constructor(name="T", domain=("Type",), codomain="Type"),
        Constructor(name="Const", domain=("Name",), codomain="Term"),
        Constructor(name="Lam", domain=("Term",), codomain="Term", scopes=_binder("x")),
        Constructor(name="App", domain=("Term", "Term"), codomain="Term"),
        Constructor(name="Pair", domain=("Term", "Term"), codomain="Term"),
        Constructor(name="Fst", domain=("Term",), codomain="Term"),
        Constructor(name="Snd", domain=("Term",), codomain="Term"),
        Constructor(name="Ret", domain=("Term",), codomain="Term"),
        Constructor(
            name="Bind",
            domain=("Term", "Term"),
            codomain="Term",
            scopes=((), (BoundVariable(name="x", sort="Term"),)),
        ),
    ),
)
"""The signature: types and terms."""

TY = JudgmentForm(
    name="Ty",
    arguments=(
        JudgmentArgument(name="ctx", sort="Type", mode="in", context=True),
        JudgmentArgument(name="t", sort="Term", mode="in"),
        JudgmentArgument(name="ty", sort="Type", mode="out"),
    ),
)
"""Simple typing: ``Ty(ctx, t, A)``."""

RULES_TEXT = {
    "var": "lookup(ctx, i, A) |- Ty(ctx, Term.var(i), A)",
    "lam": "Ty((ctx, x : A), M[x], B) |- Ty(ctx, Lam(x. M[x]), Arr(A, B))",
    "app": "Ty(ctx, F, Arr(A, B)), Ty(ctx, N, A) |- Ty(ctx, App(F, N), B)",
    "pair": "Ty(ctx, P, A), Ty(ctx, Q, B) |- Ty(ctx, Pair(P, Q), Prod(A, B))",
    "fst": "Ty(ctx, P, Prod(A, B)) |- Ty(ctx, Fst(P), A)",
    "snd": "Ty(ctx, P, Prod(A, B)) |- Ty(ctx, Snd(P), B)",
    "ret": "Ty(ctx, P, A) |- Ty(ctx, Ret(P), T(A))",
    "bind": (
        "Ty(ctx, P, T(A)), Ty((ctx, x : A), K[x], T(B)) "
        "|- Ty(ctx, Bind(P, x. K[x]), T(B))"
    ),
}
"""The structural rules."""

SCHEMES = {
    "c": ('|- Ty(ctx, Const("c"), Base("o"))', ()),
    "d": ('|- Ty(ctx, Const("d"), Base("o"))', ()),
    "zero": ('|- Ty(ctx, Const("zero"), Base("nat"))', ()),
    "succ": ('|- Ty(ctx, Const("succ"), Arr(Base("nat"), Base("nat")))', ()),
    "f": ('|- Ty(ctx, Const("f"), Arr(Base("o"), T(Base("o"))))', ()),
    "g": ('|- Ty(ctx, Const("g"), Arr(Base("o"), Arr(Base("o"), Base("o"))))', ()),
    "id": ('|- Ty(ctx, Const("id"), Arr(a, a))', ("a",)),
}
"""The constants' type schemes, each an axiom."""


def rules() -> tuple[JudgmentRule, ...]:
    """The typing rules, structural rules first.

    Returns
    -------
    tuple of JudgmentRule
        The rules.
    """
    forms = {"Ty": TY}
    built = [
        rule_from_text(name, text, forms, SIGNATURE)
        for name, text in RULES_TEXT.items()
    ]
    for name, (text, schematic) in SCHEMES.items():
        built.append(
            rule_from_text(f"const_{name}", text, forms, SIGNATURE, schematic=schematic)
        )
    return tuple(built)


def system() -> JudgmentSystem:
    """The typing judgment.

    Returns
    -------
    JudgmentSystem
        The system.
    """
    return JudgmentSystem(SIGNATURE, (TY,), rules())


# ---------------------------------------------------------------------------
# types and terms


def base(name: str) -> Term:
    """A base type.

    Parameters
    ----------
    name : str
        Its name.

    Returns
    -------
    Term
        ``Base(name)``.
    """
    return Term(op="Base", args=(name,))


def arr(left: Term, right: Term) -> Term:
    """A function type.

    Parameters
    ----------
    left, right : Term
        Domain and codomain.

    Returns
    -------
    Term
        ``Arr(left, right)``.
    """
    return Term(op="Arr", args=(left, right))


def prod(left: Term, right: Term) -> Term:
    """A product type.

    Parameters
    ----------
    left, right : Term
        The components.

    Returns
    -------
    Term
        ``Prod(left, right)``.
    """
    return Term(op="Prod", args=(left, right))


def monad(inner: Term) -> Term:
    """A computation type.

    Parameters
    ----------
    inner : Term
        The value type.

    Returns
    -------
    Term
        ``T(inner)``.
    """
    return Term(op="T", args=(inner,))


CONSTANT_TYPES = {
    "c": base("o"),
    "d": base("o"),
    "zero": base("nat"),
    "succ": arr(base("nat"), base("nat")),
    "f": arr(base("o"), monad(base("o"))),
    "g": arr(base("o"), arr(base("o"), base("o"))),
}
"""The monomorphic constants' types."""


def random_type(rng: random.Random, size: int) -> Term:
    """A random type.

    Parameters
    ----------
    rng : random.Random
        The generator.
    size : int
        A depth bound.

    Returns
    -------
    Term
        The type.
    """
    if size <= 0 or rng.random() < 0.35:
        return base(rng.choice(BASES))
    kind = rng.choice(("Arr", "Prod", "T"))
    if kind == "T":
        return monad(random_type(rng, size - 1))
    return Term(op=kind, args=(random_type(rng, size - 1), random_type(rng, size - 1)))


def random_term(
    rng: random.Random, context: tuple[Term, ...], target: Term, size: int
) -> Term:
    """A random term of a type in a context, by type-directed generation.

    Parameters
    ----------
    rng : random.Random
        The generator.
    context : tuple of Term
        The types of the free variables, outermost first.
    target : Term
        The type to inhabit.
    size : int
        A depth bound; elimination forms are tried while it lasts.

    Returns
    -------
    Term
        A term of that type.
    """
    variables = [i for i, t in enumerate(reversed(context)) if t == target]
    constants = [n for n, t in CONSTANT_TYPES.items() if t == target]
    if size > 0 and rng.random() < 0.3:
        argument = random_type(rng, 1)
        choice = rng.choice(("app", "fst", "snd", "beta", "bind_ret"))
        if choice == "app":
            function = random_term(rng, context, arr(argument, target), size - 1)
            return Term(
                op="App",
                args=(function, random_term(rng, context, argument, size - 1)),
            )
        if choice in ("fst", "snd"):
            pair_type = (
                prod(target, argument) if choice == "fst" else prod(argument, target)
            )
            return Term(
                op="Fst" if choice == "fst" else "Snd",
                args=(random_term(rng, context, pair_type, size - 1),),
            )
        if choice == "beta":
            body = random_term(rng, (*context, argument), target, size - 1)
            return Term(
                op="App",
                args=(
                    Term(op="Lam", args=(body,)),
                    random_term(rng, context, argument, size - 1),
                ),
            )
        if target.op == "T":
            computation = random_term(rng, context, monad(argument), size - 1)
            rest = random_term(rng, (*context, argument), target, size - 1)
            return Term(op="Bind", args=(computation, rest))
    if variables and rng.random() < 0.5:
        return bound_var("Term", rng.choice(variables))
    if constants and rng.random() < 0.5:
        return Term(op="Const", args=(rng.choice(constants),))
    if target.op == "Arr":
        domain, codomain = target.args
        assert isinstance(domain, Term) and isinstance(codomain, Term)
        body = random_term(rng, (*context, domain), codomain, size - 1)
        return Term(op="Lam", args=(body,))
    if target.op == "Prod":
        left, right = target.args
        assert isinstance(left, Term) and isinstance(right, Term)
        return Term(
            op="Pair",
            args=(
                random_term(rng, context, left, size - 1),
                random_term(rng, context, right, size - 1),
            ),
        )
    if target.op == "T":
        (inner,) = target.args
        assert isinstance(inner, Term)
        if size > 0 and rng.random() < 0.4:
            computation = random_term(rng, context, monad(base("o")), size - 1)
            rest = random_term(rng, (*context, base("o")), target, size - 1)
            return Term(op="Bind", args=(computation, rest))
        return Term(op="Ret", args=(random_term(rng, context, inner, size - 1),))
    if variables:
        return bound_var("Term", rng.choice(variables))
    if constants:
        return Term(op="Const", args=(rng.choice(constants),))
    return Term(
        op="App",
        args=(
            Term(op="Const", args=("id",)),
            random_term(rng, context, target, size - 1),
        ),
    )


# ---------------------------------------------------------------------------
# a hand-written inferencer: algorithm W over these types


class HandInference:
    """Algorithm W for the calculus, written directly over its terms.

    Type variables are ``Var:<n>`` nodes, a substitution is a dictionary,
    and unification is the textbook first-order algorithm with an occurs
    check. It shares nothing with the judgment machinery.
    """

    def __init__(self) -> None:
        self.counter = 0
        self.solution: dict[int, Term] = {}
        self.types: dict[int, Term] = {}

    def fresh(self) -> Term:
        """A fresh type variable.

        Returns
        -------
        Term
            ``Base("?n")`` with a fresh number, as an opaque variable.
        """
        self.counter += 1
        return Term(op="Base", args=(f"?{self.counter}",))

    @staticmethod
    def variable(type_: Term) -> int | None:
        """The number of a type variable, or ``None``.

        Parameters
        ----------
        type_ : Term
            A type.

        Returns
        -------
        int or None
            Its number when it is a variable.
        """
        if type_.op == "Base":
            name = type_.args[0]
            assert isinstance(name, str)
            if name.startswith("?"):
                return int(name[1:])
        return None

    def resolve(self, type_: Term) -> Term:
        """Apply the solution everywhere in a type.

        Parameters
        ----------
        type_ : Term
            The type.

        Returns
        -------
        Term
            The resolved type.
        """
        number = self.variable(type_)
        if number is not None:
            bound = self.solution.get(number)
            return type_ if bound is None else self.resolve(bound)
        if type_.op == "Base":
            return type_
        return Term(
            op=type_.op,
            args=tuple(
                self.resolve(a) if isinstance(a, Term) else a for a in type_.args
            ),
        )

    def occurs(self, number: int, type_: Term) -> bool:
        """Whether a variable occurs in a resolved type.

        Parameters
        ----------
        number : int
            The variable.
        type_ : Term
            The type.

        Returns
        -------
        bool
            ``True`` when it does.
        """
        type_ = self.resolve(type_)
        if self.variable(type_) == number:
            return True
        return any(isinstance(a, Term) and self.occurs(number, a) for a in type_.args)

    def unify(self, left: Term, right: Term) -> bool:
        """Unify two types, extending the solution.

        Parameters
        ----------
        left, right : Term
            The types.

        Returns
        -------
        bool
            Whether they unify.
        """
        left, right = self.resolve(left), self.resolve(right)
        one, two = self.variable(left), self.variable(right)
        if one is not None and one == two:
            return True
        if one is not None:
            if self.occurs(one, right):
                return False
            self.solution[one] = right
            return True
        if two is not None:
            return self.unify(right, left)
        if left.op != right.op or len(left.args) != len(right.args):
            return False
        for a, b in zip(left.args, right.args, strict=True):
            if isinstance(a, Term) and isinstance(b, Term):
                if not self.unify(a, b):
                    return False
            elif a != b:
                return False
        return True

    def infer(self, term: Term, context: tuple[Term, ...] = ()) -> Term | None:
        """The principal type of a term, or ``None`` when it has none.

        Parameters
        ----------
        term : Term
            The term.
        context : tuple of Term
            The types of its free variables, outermost first.

        Returns
        -------
        Term or None
            The resolved type.
        """
        found = self._infer(term, context)
        return None if found is None else self.resolve(found)

    def _infer(self, term: Term, context: tuple[Term, ...]) -> Term | None:
        """Infer a type, recording each node's type by identity.

        Parameters
        ----------
        term : Term
            The term.
        context : tuple of Term
            The context.

        Returns
        -------
        Term or None
            The type, unresolved.
        """
        result = self._infer_node(term, context)
        if result is not None:
            self.types[id(term)] = result
        return result

    def _infer_node(self, term: Term, context: tuple[Term, ...]) -> Term | None:
        """Infer the type of one node.

        Parameters
        ----------
        term : Term
            The node.
        context : tuple of Term
            The context.

        Returns
        -------
        Term or None
            The type, unresolved.
        """
        op, args = term.op, term.args
        if op == "BoundVar":
            index = args[1]
            assert isinstance(index, int)
            return context[-1 - index] if index < len(context) else None
        if op == "Const":
            name = args[0]
            assert isinstance(name, str)
            if name == "id":
                a = self.fresh()
                return arr(a, a)
            return CONSTANT_TYPES.get(name)
        if op == "Lam":
            domain = self.fresh()
            body = args[0]
            assert isinstance(body, Term)
            codomain = self._infer(body, (*context, domain))
            return None if codomain is None else arr(domain, codomain)
        if op == "App":
            function, argument = args
            assert isinstance(function, Term) and isinstance(argument, Term)
            f = self._infer(function, context)
            a = self._infer(argument, context)
            if f is None or a is None:
                return None
            result = self.fresh()
            return result if self.unify(f, arr(a, result)) else None
        if op == "Pair":
            left, right = args
            assert isinstance(left, Term) and isinstance(right, Term)
            one = self._infer(left, context)
            two = self._infer(right, context)
            return None if one is None or two is None else prod(one, two)
        if op in ("Fst", "Snd"):
            (pair,) = args
            assert isinstance(pair, Term)
            found = self._infer(pair, context)
            one, two = self.fresh(), self.fresh()
            if found is None or not self.unify(found, prod(one, two)):
                return None
            return one if op == "Fst" else two
        if op == "Ret":
            (value,) = args
            assert isinstance(value, Term)
            inner = self._infer(value, context)
            return None if inner is None else monad(inner)
        if op == "Bind":
            computation, rest = args
            assert isinstance(computation, Term) and isinstance(rest, Term)
            first = self._infer(computation, context)
            value = self.fresh()
            if first is None or not self.unify(first, monad(value)):
                return None
            after = self._infer(rest, (*context, value))
            inner = self.fresh()
            if after is None or not self.unify(after, monad(inner)):
                return None
            return monad(inner)
        raise AssertionError(op)


def canonical_type(type_: Term, names: dict[str, str] | None = None) -> Term:
    """Rename a type's variables in order of first appearance.

    Parameters
    ----------
    type_ : Term
        A type whose variables are ``Base("?...")`` or ``?type`` nodes.
    names : dict or None
        The renaming so far.

    Returns
    -------
    Term
        The type with variables ``Base("'a")``, ``Base("'b")``, ...
    """
    names = {} if names is None else names
    if type_.op in ("Base", "?type"):
        name = type_.args[0]
        assert isinstance(name, str)
        if type_.op == "?type" or name.startswith("?"):
            if name not in names:
                names[name] = f"'{len(names)}"
            return Term(op="Base", args=(names[name],))
        return type_
    return Term(
        op=type_.op,
        args=tuple(
            canonical_type(a, names) if isinstance(a, Term) else a for a in type_.args
        ),
    )
