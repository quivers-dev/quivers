"""Equality saturation with slotted e-graphs for laws that cannot be oriented.

Associativity and commutativity of an addition are decided by saturation
and compared with a brute-force decision (flatten and sort the summands)
on seeded random sums; the slotted representation is shown to share one
class among terms that differ by a renaming of free variables, including
under binders; and laws outside the backend are refused by property.
"""

from __future__ import annotations

import random

import pytest

from quivers.structural.egraph import (
    CostModel,
    EGraph,
    Saturation,
    SaturationError,
)
from quivers.structural.patterns import pattern
from quivers.structural.rewriting import make_equation
from quivers.structural.signature import (
    BoundVariable,
    Constructor,
    Signature,
    Sort,
    Term,
    bound_var,
)

SEED = 4802
SAMPLES = 60

SUMS = Signature(
    name="Sums",
    sorts_t=(Sort(name="T", kind="object"), Sort(name="N", kind="data")),
    constructors_t=(
        Constructor(name="Plus", domain=("T", "T"), codomain="T"),
        Constructor(name="C", domain=("N",), codomain="T"),
        Constructor(name="Neg", domain=("T",), codomain="T"),
        Constructor(
            name="Lam",
            domain=("T",),
            codomain="T",
            scopes=((BoundVariable(name="x", sort="T"),),),
        ),
    ),
)
"""Sums of constants and variables, with a binder."""


def _law(name: str, left: str, right: str):
    """An unoriented law from source text.

    Parameters
    ----------
    name : str
        Its name.
    left, right : str
        Its sides.

    Returns
    -------
    Equation
        The law.
    """
    return make_equation(
        name, pattern(left, SUMS), pattern(right, SUMS), SUMS, oriented=False
    )


COMM = _law("comm", "Plus(A, B)", "Plus(B, A)")
ASSOC = _law("assoc", "Plus(Plus(A, B), D)", "Plus(A, Plus(B, D))")


def _constant(name: str) -> Term:
    """A constant.

    Parameters
    ----------
    name : str
        Its name.

    Returns
    -------
    Term
        ``C(name)``.
    """
    return Term(op="C", args=(name,))


def _random_sum(rng: random.Random, leaves: list[Term]) -> Term:
    """A random bracketing and ordering of a list of summands.

    Parameters
    ----------
    rng : random.Random
        The generator.
    leaves : list of Term
        The summands.

    Returns
    -------
    Term
        Their sum.
    """
    if len(leaves) == 1:
        return leaves[0]
    split = rng.randrange(1, len(leaves))
    return Term(
        op="Plus",
        args=(_random_sum(rng, leaves[:split]), _random_sum(rng, leaves[split:])),
    )


def _summands(term: Term) -> list[str]:
    """The flattened, sorted summands: the brute-force AC normal form.

    Parameters
    ----------
    term : Term
        A sum.

    Returns
    -------
    list of str
        Its leaves, sorted.
    """
    if term.op == "Plus":
        left, right = term.args
        assert isinstance(left, Term) and isinstance(right, Term)
        return sorted(_summands(left) + _summands(right))
    return [repr(term)]


def test_saturation_decides_associativity_and_commutativity() -> None:
    """Differential: saturation agrees with flatten-and-sort on random sums."""
    saturation = Saturation(SUMS, [COMM, ASSOC], CostModel(kind="size"))
    rng = random.Random(SEED)
    agreed = disagreed = 0
    for _ in range(SAMPLES):
        size = rng.randrange(1, 5)
        names = [rng.choice("abc") for _ in range(size)]
        left = _random_sum(rng, [_constant(n) for n in names])
        other = names if rng.random() < 0.5 else [rng.choice("abc") for _ in names]
        shuffled = list(other)
        rng.shuffle(shuffled)
        right = _random_sum(rng, [_constant(n) for n in shuffled])
        expected = _summands(left) == _summands(right)
        assert saturation.equal_modulo(left, right) is expected
        agreed += expected
        disagreed += not expected
    assert agreed >= 20 and disagreed >= 10


def test_slots_share_a_class_across_renamed_free_variables() -> None:
    """Require ``Plus(x, y)`` and ``Plus(a, b)`` to be one class at two slot maps."""
    graph = EGraph(SUMS)
    one = graph.add(Term(op="Plus", args=(bound_var("T", 0), bound_var("T", 1))))
    two = graph.add(Term(op="Plus", args=(bound_var("T", 3), bound_var("T", 5))))
    assert one.eclass == two.eclass
    assert one.slots == (("T", 0), ("T", 1))
    assert two.slots == (("T", 3), ("T", 5))
    assert not graph.same(one, two)
    body = graph.add(
        Term(
            op="Lam",
            args=(Term(op="Plus", args=(bound_var("T", 0), bound_var("T", 2))),),
        )
    )
    deeper = graph.add(
        Term(
            op="Lam",
            args=(Term(op="Plus", args=(bound_var("T", 0), bound_var("T", 4))),),
        )
    )
    assert body.eclass == deeper.eclass and body.slots == (("T", 1),)
    assert deeper.slots == (("T", 3),)


def test_commutativity_is_a_symmetry_of_one_class() -> None:
    """Require commutativity to record a slot swap, so both orders are one value."""
    saturation = Saturation(SUMS, [COMM], CostModel())
    graph = EGraph(SUMS)
    forward = graph.add(Term(op="Plus", args=(bound_var("T", 0), bound_var("T", 1))))
    backward = graph.add(Term(op="Plus", args=(bound_var("T", 1), bound_var("T", 0))))
    assert forward.eclass == backward.eclass and not graph.same(forward, backward)
    result = saturation.saturate(graph)
    assert result.saturated
    assert graph.same(forward, backward)
    under = Term(
        op="Lam", args=(Term(op="Plus", args=(bound_var("T", 0), bound_var("T", 1))),)
    )
    swapped = Term(
        op="Lam", args=(Term(op="Plus", args=(bound_var("T", 1), bound_var("T", 0))),)
    )
    assert saturation.equal_modulo(under, swapped)
    assert not saturation.equal_modulo(
        under,
        Term(
            op="Lam",
            args=(Term(op="Plus", args=(bound_var("T", 0), bound_var("T", 0))),),
        ),
    )


def test_extraction_follows_the_declared_cost() -> None:
    """Require the extracted term to be one of least cost under the model."""
    a, b, c, d = (_constant(n) for n in "abcd")
    chain = Term(
        op="Plus",
        args=(
            a,
            Term(op="Plus", args=(b, Term(op="Plus", args=(c, d)))),
        ),
    )
    deep = Saturation(SUMS, [COMM, ASSOC], CostModel(kind="depth"))
    term, result = deep.normalize(chain)
    assert result.saturated
    assert _depth(term) == 3 and _summands(term) == _summands(chain)
    weighted = Saturation(
        SUMS, [_law("double", "Neg(Neg(A))", "A")], CostModel(weights={"Neg": 5.0})
    )
    assert weighted.normalize(Term(op="Neg", args=(Term(op="Neg", args=(a,)),)))[0] == a


def _depth(term: Term) -> int:
    """The height of a term.

    Parameters
    ----------
    term : Term
        The term.

    Returns
    -------
    int
        One for a leaf.
    """
    children = [_depth(x) for x in term.args if isinstance(x, Term)]
    return 1 + max(children, default=0)


def test_laws_outside_the_backend_are_refused_by_property() -> None:
    """Require a law that copies a term or drops a variable to be refused."""
    with pytest.raises(SaturationError, match="not regular"):
        Saturation(SUMS, [_law("drop", "Plus(A, B)", "A")], CostModel())
    with pytest.raises(SaturationError, match="outside the saturation backend"):
        Saturation(
            SUMS,
            [_law("bad", 'Plus(Lam(x. M[C("k")]), N)', 'Plus(N, Lam(x. M[C("k")]))')],
            CostModel(),
        )


def test_saturation_reports_a_limit_rather_than_deciding() -> None:
    """Require an undecided equation to raise when saturation stops at a limit."""
    saturation = Saturation(SUMS, [COMM, ASSOC], CostModel(), max_iterations=1)
    terms = [_constant(n) for n in "abcde"]
    left = _random_sum(random.Random(1), terms)
    right = _random_sum(random.Random(2), [_constant("z"), *terms[1:]])
    with pytest.raises(SaturationError, match="stopped after 1 passes"):
        saturation.equal_modulo(left, right)
