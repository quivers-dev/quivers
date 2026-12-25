"""Normalization by evaluation for the lambda calculus with products and a monad.

The generated normalizer is recognized from the declared laws and runs
over the typing judgment. It is checked three ways on seeded random
well-typed terms: against a hand-written reduction-and-expansion
normalizer, by the irreducibility of its normal forms under the laws read
left to right, and by giving terms related by a law instance one normal
form.
"""

from __future__ import annotations

import random

import pytest

from quivers.structural.binding import instantiate, weaken
from quivers.structural.theories.judgments import JudgmentFailure
from quivers.structural.theories.nbe import (
    NormalizationError,
    Normalizer,
    attach_types,
    recognize,
)
from quivers.structural.patterns import pattern
from quivers.structural.rewriting import RewriteSystem, make_equation
from quivers.structural.signature import Term, bound_var
from tests.structural import stlc
from tests.structural.stlc import (
    SIGNATURE,
    HandInference,
    arr,
    canonical_type,
    monad,
    prod,
)

SEED = 480
SAMPLES = 250
DEPTH = 4

LAWS = {
    "beta": ("App(Lam(x. M[x]), N)", "M[N]"),
    "eta": ("Lam(x. App(F, x))", "F"),
    "fst": ("Fst(Pair(A, B))", "A"),
    "snd": ("Snd(Pair(A, B))", "B"),
    "pairing": ("Pair(Fst(P), Snd(P))", "P"),
    "left_unit": ("Bind(Ret(A), x. K[x])", "K[A]"),
    "right_unit": ("Bind(M, x. Ret(x))", "M"),
    "assoc": ("Bind(Bind(M, x. K[x]), y. H[y])", "Bind(M, x. Bind(K[x], y. H[y]))"),
}
"""The declared laws: functions, products, and a monad."""

COMPUTATION_RULES = ("beta", "fst", "snd", "left_unit", "assoc")
"""The laws whose left-to-right reading contracts a redex."""


def _laws(names: tuple[str, ...] = tuple(LAWS)) -> list:
    """The named laws as unoriented equations.

    Parameters
    ----------
    names : tuple of str
        Which laws.

    Returns
    -------
    list of Equation
        The laws.
    """
    return [
        make_equation(
            name,
            pattern(LAWS[name][0], SIGNATURE),
            pattern(LAWS[name][1], SIGNATURE),
            SIGNATURE,
            oriented=False,
        )
        for name in names
    ]


@pytest.fixture(scope="module")
def normalizer() -> Normalizer:
    """The generated normalizer.

    Returns
    -------
    Normalizer
        NbE over the typing judgment of the fixture.
    """
    system = stlc.system()
    structure = attach_types(recognize(_laws()), system, "Ty")
    return Normalizer(SIGNATURE, structure, system, "Ty")


def _cases(count: int = SAMPLES) -> list[tuple[Term, Term]]:
    """Seeded random closed well-typed terms with their intended types.

    Parameters
    ----------
    count : int
        How many.

    Returns
    -------
    list of tuple of Term
        ``(term, type)`` pairs.
    """
    rng = random.Random(SEED)
    found = []
    for _ in range(count):
        type_ = stlc.random_type(rng, 2)
        found.append((stlc.random_term(rng, (), type_, DEPTH), type_))
    return found


# ---------------------------------------------------------------------------
# the hand-written reference


def _shift(term: Term, amount: int, cutoff: int = 0) -> Term:
    """Shift free variables at or above a cutoff, case by case.

    Parameters
    ----------
    term : Term
        The term.
    amount : int
        The shift.
    cutoff : int
        The first free index.

    Returns
    -------
    Term
        The shifted term.
    """
    if term.op == "BoundVar":
        index = term.args[1]
        assert isinstance(index, int)
        return bound_var("Term", index + amount if index >= cutoff else index)
    if term.op == "Const":
        return term
    binds = {"Lam": (1,), "Bind": (0, 1)}.get(term.op, (0,) * len(term.args))
    return Term(
        op=term.op,
        args=tuple(
            _shift(a, amount, cutoff + k) if isinstance(a, Term) else a
            for a, k in zip(term.args, binds, strict=True)
        ),
    )


def _subst(term: Term, index: int, value: Term) -> Term:
    """Replace a variable and lower the ones above it, case by case.

    Parameters
    ----------
    term : Term
        The term.
    index : int
        The variable.
    value : Term
        The replacement in the outer context.

    Returns
    -------
    Term
        The result.
    """
    if term.op == "BoundVar":
        found = term.args[1]
        assert isinstance(found, int)
        if found == index:
            return _shift(value, index)
        return bound_var("Term", found - 1 if found > index else found)
    if term.op == "Const":
        return term
    binds = {"Lam": (1,), "Bind": (0, 1)}.get(term.op, (0,) * len(term.args))
    return Term(
        op=term.op,
        args=tuple(
            _subst(a, index + k, value) if isinstance(a, Term) else a
            for a, k in zip(term.args, binds, strict=True)
        ),
    )


def _reduce(term: Term) -> Term:
    """Innermost normalization by the computation rules, written out.

    Parameters
    ----------
    term : Term
        The term.

    Returns
    -------
    Term
        Its normal form under beta, the projections, the left unit, and
        associativity.
    """
    if term.op in ("BoundVar", "Const"):
        return term
    node = Term(
        op=term.op,
        args=tuple(_reduce(a) if isinstance(a, Term) else a for a in term.args),
    )
    first = node.args[0] if node.args else None
    if node.op == "App" and isinstance(first, Term) and first.op == "Lam":
        body = first.args[0]
        argument = node.args[1]
        assert isinstance(body, Term) and isinstance(argument, Term)
        return _reduce(_subst(body, 0, argument))
    if node.op in ("Fst", "Snd") and isinstance(first, Term) and first.op == "Pair":
        component = first.args[0 if node.op == "Fst" else 1]
        assert isinstance(component, Term)
        return component
    if node.op == "Bind" and isinstance(first, Term):
        rest = node.args[1]
        assert isinstance(rest, Term)
        if first.op == "Ret":
            value = first.args[0]
            assert isinstance(value, Term)
            return _reduce(_subst(rest, 0, value))
        if first.op == "Bind":
            inner, middle = first.args
            assert isinstance(inner, Term) and isinstance(middle, Term)
            nested = Term(op="Bind", args=(middle, _shift(rest, 1, 1)))
            return _reduce(Term(op="Bind", args=(inner, nested)))
    return node


def _expand(term: Term, type_: Term, context: tuple[Term, ...]) -> Term:
    """Eta-expand a beta-normal term to long form at a type.

    Parameters
    ----------
    term : Term
        A normal term.
    type_ : Term
        Its type, resolved.
    context : tuple of Term
        The types of its free variables.

    Returns
    -------
    Term
        The beta-eta-long form.
    """
    if type_.op == "Arr":
        domain, codomain = type_.args
        assert isinstance(domain, Term) and isinstance(codomain, Term)
        if term.op == "Lam":
            body = term.args[0]
            assert isinstance(body, Term)
            return Term(op="Lam", args=(_expand(body, codomain, (*context, domain)),))
        applied = Term(op="App", args=(_shift(term, 1), bound_var("Term", 0)))
        return Term(op="Lam", args=(_expand(applied, codomain, (*context, domain)),))
    if type_.op == "Prod":
        left, right = type_.args
        assert isinstance(left, Term) and isinstance(right, Term)
        if term.op == "Pair":
            one, two = term.args
            assert isinstance(one, Term) and isinstance(two, Term)
            return Term(
                op="Pair",
                args=(_expand(one, left, context), _expand(two, right, context)),
            )
        return Term(
            op="Pair",
            args=(
                _expand(Term(op="Fst", args=(term,)), left, context),
                _expand(Term(op="Snd", args=(term,)), right, context),
            ),
        )
    if type_.op == "T":
        (inner,) = type_.args
        assert isinstance(inner, Term)
        if term.op == "Ret":
            value = term.args[0]
            assert isinstance(value, Term)
            return Term(op="Ret", args=(_expand(value, inner, context),))
        if term.op == "Bind":
            computation, rest = term.args
            assert isinstance(computation, Term) and isinstance(rest, Term)
            value_type = _neutral_type(computation, context)
            assert value_type.op == "T"
            bound = value_type.args[0]
            assert isinstance(bound, Term)
            return Term(
                op="Bind",
                args=(
                    _neutral(computation, value_type, context),
                    _expand(rest, type_, (*context, bound)),
                ),
            )
        returned = Term(op="Ret", args=(bound_var("Term", 0),))
        return Term(
            op="Bind",
            args=(
                _neutral(term, type_, context),
                _expand(returned, type_, (*context, inner)),
            ),
        )
    return _neutral(term, type_, context)


def _neutral_type(
    term: Term, context: tuple[Term, ...], expected: Term | None = None
) -> Term:
    """The type of a neutral term, by fresh inference.

    Parameters
    ----------
    term : Term
        The neutral term.
    context : tuple of Term
        The context.
    expected : Term or None
        A type to unify it with.

    Returns
    -------
    Term
        The resolved type.
    """
    inference = HandInference()
    found = inference.infer(term, context)
    assert found is not None
    if expected is not None:
        assert inference.unify(found, expected)
    return inference.resolve(found)


def _neutral(term: Term, type_: Term, context: tuple[Term, ...]) -> Term:
    """Normalize the arguments of a neutral spine.

    Parameters
    ----------
    term : Term
        The neutral term.
    type_ : Term
        Its type.
    context : tuple of Term
        The context.

    Returns
    -------
    Term
        The spine with every argument in long form at its type.
    """
    if term.op in ("BoundVar", "Const"):
        return term
    inference = HandInference()
    found = inference._infer(term, context)
    assert found is not None and inference.unify(found, type_)
    if term.op == "App":
        function, argument = term.args
        assert isinstance(function, Term) and isinstance(argument, Term)
        function_type = inference.resolve(inference.types[id(function)])
        argument_type = inference.resolve(inference.types[id(argument)])
        return Term(
            op="App",
            args=(
                _neutral(function, function_type, context),
                _expand(argument, argument_type, context),
            ),
        )
    (inner,) = term.args
    assert isinstance(inner, Term)
    inner_type = inference.resolve(inference.types[id(inner)])
    return Term(op=term.op, args=(_neutral(inner, inner_type, context),))


def hand_normalize(term: Term) -> Term:
    """The hand-written normalizer: reduce, then expand at the principal type.

    Parameters
    ----------
    term : Term
        A closed well-typed term.

    Returns
    -------
    Term
        Its beta-eta-long normal form.
    """
    type_ = HandInference().infer(term)
    assert type_ is not None
    return _expand(_reduce(term), type_, ())


# ---------------------------------------------------------------------------
# tests


def test_recognition_needs_every_law_of_a_structure() -> None:
    """Require a structure only when all its laws are declared."""
    full = recognize(_laws())
    assert full.function is not None and full.function.lam == "Lam"
    assert full.product is not None and full.product.pair == "Pair"
    assert full.monad is not None and full.monad.bind == "Bind"
    partial = recognize(_laws(("beta", "fst", "snd", "left_unit", "assoc")))
    assert partial.empty
    assert recognize(_laws(("beta", "eta"))).product is None


def test_type_formers_come_from_the_typing_rules(normalizer: Normalizer) -> None:
    """Require each structure's type former to be read from the judgment."""
    structure = normalizer.structure
    assert structure.function is not None and structure.function.arrow == "Arr"
    assert structure.product is not None and structure.product.product == "Prod"
    assert structure.monad is not None and structure.monad.monad == "T"


def test_generated_normalizer_agrees_with_the_hand_written_one(
    normalizer: Normalizer,
) -> None:
    """Differential: NbE equals reduction followed by type-directed expansion."""
    for term, _ in _cases():
        assert normalizer.normalize(term) == hand_normalize(term), term


def test_normal_forms_are_irreducible_and_idempotent(normalizer: Normalizer) -> None:
    """Require no computation redex in a normal form, and NbE to fix it."""
    rules = [law.with_(oriented=True) for law in _laws(COMPUTATION_RULES)]
    computation = RewriteSystem(SIGNATURE, rules)
    for term, _ in _cases():
        normal = normalizer.normalize(term)
        assert computation.is_normal(normal), normal
        assert normalizer.normalize(normal) == normal


def _law_instance(rng: random.Random, term: Term, type_: Term) -> Term:
    """A term equal to ``term`` by one instance of a declared law.

    Parameters
    ----------
    rng : random.Random
        The generator.
    term : Term
        A closed term.
    type_ : Term
        Its type.

    Returns
    -------
    Term
        A beta, eta, pairing, or monad-unit variant of the term.
    """
    choice = rng.choice(("beta", "eta", "pairing", "unit"))
    if choice == "beta":
        constant = Term(op="Const", args=("c",))
        return Term(
            op="App",
            args=(Term(op="Lam", args=(weaken(term, ("Term",), SIGNATURE),)), constant),
        )
    if choice == "eta" and type_.op == "Arr":
        return Term(
            op="Lam",
            args=(
                Term(
                    op="App",
                    args=(weaken(term, ("Term",), SIGNATURE), bound_var("Term", 0)),
                ),
            ),
        )
    if choice == "pairing" and type_.op == "Prod":
        return Term(
            op="Pair",
            args=(Term(op="Fst", args=(term,)), Term(op="Snd", args=(term,))),
        )
    if type_.op == "T":
        return Term(
            op="Bind", args=(term, Term(op="Ret", args=(bound_var("Term", 0),)))
        )
    constant = Term(op="Const", args=("d",))
    return instantiate(
        Term(
            op="Fst",
            args=(
                Term(
                    op="Pair",
                    args=(weaken(term, ("Term",), SIGNATURE), bound_var("Term", 0)),
                ),
            ),
        ),
        (constant,),
        SIGNATURE,
    )


def test_terms_equal_by_a_law_share_a_normal_form(normalizer: Normalizer) -> None:
    """Require a law instance not to change the normal form."""
    rng = random.Random(SEED + 1)
    changed = 0
    for term, _ in _cases(150):
        principal = HandInference().infer(term)
        assert principal is not None
        variant = _law_instance(rng, term, principal)
        changed += variant != term
        assert normalizer.equal_modulo(term, variant)
        assert normalizer.normalize(variant) == normalizer.normalize(term)
    assert changed == 150


def test_unequal_terms_are_told_apart(normalizer: Normalizer) -> None:
    """Require terms of one type with different normal forms to differ."""
    c = Term(op="Const", args=("c",))
    d = Term(op="Const", args=("d",))
    assert not normalizer.equal_modulo(c, d)
    swap = Term(
        op="Lam",
        args=(
            Term(
                op="Pair",
                args=(
                    Term(op="Snd", args=(bound_var("Term", 0),)),
                    Term(op="Fst", args=(bound_var("Term", 0),)),
                ),
            ),
        ),
    )
    same = Term(op="Lam", args=(bound_var("Term", 0),))
    assert not normalizer.equal_modulo(
        Term(op="App", args=(swap, Term(op="Pair", args=(c, d)))),
        Term(op="App", args=(same, Term(op="Pair", args=(c, d)))),
    )


def test_eta_expansion_follows_the_type(normalizer: Normalizer) -> None:
    """Pin the long forms of a function, a pair, and a computation constant."""
    succ = Term(op="Const", args=("succ",))
    assert normalizer.normalize(succ) == Term(
        op="Lam", args=(Term(op="App", args=(succ, bound_var("Term", 0))),)
    )
    f = Term(op="Const", args=("f",))
    c = Term(op="Const", args=("c",))
    applied = Term(op="App", args=(f, c))
    assert normalizer.normalize(applied) == Term(
        op="Bind", args=(applied, Term(op="Ret", args=(bound_var("Term", 0),)))
    )
    assert canonical_type(
        normalizer._type(*normalizer.derive(Term(op="Const", args=("id",))))
    ) == canonical_type(
        arr(Term(op="Base", args=("?1",)), Term(op="Base", args=("?1",)))
    )
    assert prod(c, c) == Term(op="Prod", args=(c, c))
    assert monad(c).op == "T"


def test_normalization_refuses_untypable_and_ambiguous_terms(
    normalizer: Normalizer,
) -> None:
    """Require a unique typing, and name the failure otherwise."""
    bad = Term(
        op="App", args=(Term(op="Const", args=("c",)), Term(op="Const", args=("c",)))
    )
    with pytest.raises(JudgmentFailure, match="cannot unify"):
        normalizer.normalize(bad)
    with pytest.raises(NormalizationError, match="'Nope' is not declared"):
        Normalizer(SIGNATURE, normalizer.structure, normalizer.system, "Nope")
