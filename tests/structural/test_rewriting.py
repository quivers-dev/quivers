"""Checked higher-order pattern rewriting: normalizers, confluence, termination.

The computation rules of the lambda calculus with products and a monad
(beta, the projections, the monad's left unit and associativity) are
oriented rules in Miller's pattern fragment. Their generated normalizer is
compared with a hand-written one on seeded random well-typed terms, the
three strategies are compared with each other, and the checks are shown
to reject a rule set that does not join and one with no termination
argument.
"""

from __future__ import annotations

import random

import pytest

from quivers.core.laws import LawStatus
from quivers.structural.patterns import (
    PatternError,
    instantiate_pattern,
    match,
    pattern,
)
from quivers.structural.rewriting import (
    CONFLUENCE,
    TERMINATION,
    EquationalTheory,
    NonConfluent,
    NonTerminating,
    RewriteError,
    RewriteLimitExceeded,
    RewriteSystem,
    Strategy,
    check_theory,
    critical_pairs,
    make_equation,
    prove_termination,
)
from quivers.structural.signature import (
    Constructor,
    Signature,
    Sort,
    Term,
    bound_var,
)
from tests.structural import stlc
from tests.structural.stlc import SIGNATURE
from tests.structural.test_nbe import _reduce

SEED = 4801
SAMPLES = 250
DEPTH = 4

RULES = {
    "beta": ("App(Lam(x. M[x]), N)", "M[N]"),
    "fst": ("Fst(Pair(A, B))", "A"),
    "snd": ("Snd(Pair(A, B))", "B"),
    "left_unit": ("Bind(Ret(A), x. K[x])", "K[A]"),
    "assoc": ("Bind(Bind(M, x. K[x]), y. H[y])", "Bind(M, x. Bind(K[x], y. H[y]))"),
}


def _rule(name: str, left: str, right: str, signature: Signature = SIGNATURE):
    """An oriented rule from source text.

    Parameters
    ----------
    name : str
        Its name.
    left, right : str
        Its sides.
    signature : Signature
        The signature.

    Returns
    -------
    Equation
        The rule.
    """
    return make_equation(
        name,
        pattern(left, signature),
        pattern(right, signature),
        signature,
        oriented=True,
    )


def _system() -> RewriteSystem:
    """The computation rules as a rewrite system.

    Returns
    -------
    RewriteSystem
        The system.
    """
    return RewriteSystem(
        SIGNATURE, [_rule(name, *sides) for name, sides in RULES.items()]
    )


def _cases(count: int = SAMPLES) -> list[Term]:
    """Seeded random closed well-typed terms.

    Parameters
    ----------
    count : int
        How many.

    Returns
    -------
    list of Term
        The terms.
    """
    rng = random.Random(SEED)
    return [
        stlc.random_term(rng, (), stlc.random_type(rng, 2), DEPTH) for _ in range(count)
    ]


PEANO = Signature(
    name="Peano",
    sorts_t=(Sort(name="N", kind="object"),),
    constructors_t=(
        Constructor(name="Z", codomain="N"),
        Constructor(name="S", domain=("N",), codomain="N"),
        Constructor(name="Plus", domain=("N", "N"), codomain="N"),
        Constructor(name="Times", domain=("N", "N"), codomain="N"),
    ),
)
"""Natural numbers with addition and multiplication."""


def test_generated_normalizer_agrees_with_the_hand_written_one() -> None:
    """Differential: the rule normalizer equals the written-out reducer."""
    system = _system()
    for term in _cases():
        assert system.normalize(term) == _reduce(term)


def test_the_three_strategies_reach_one_normal_form() -> None:
    """Require innermost, outermost, and node-wise construction to agree."""
    system = _system()
    for term in _cases(120):
        innermost = system.normalize(term, Strategy.INNERMOST)
        outermost = RewriteSystem(SIGNATURE, system.rules).normalize(
            term, Strategy.OUTERMOST
        )
        assert innermost == outermost
        assert _built(system, term) == innermost
        assert system.is_normal(innermost)


def _built(system: RewriteSystem, term: Term) -> Term:
    """Rebuild a term bottom-up through node-wise normalization.

    Parameters
    ----------
    system : RewriteSystem
        The system.
    term : Term
        The term.

    Returns
    -------
    Term
        The term as `RewriteSystem.build` constructs it.
    """
    if term.op == "BoundVar":
        return term
    return system.build(
        term.op,
        tuple(_built(system, a) if isinstance(a, Term) else a for a in term.args),
    )


def test_normal_forms_are_memoized() -> None:
    """Require a second normalization of a term to contract nothing."""
    system = _system()
    term = _cases(1)[0]
    beta = Term(
        op="App",
        args=(
            Term(op="Lam", args=(bound_var("Term", 0),)),
            Term(op="Const", args=("c",)),
        ),
    )
    pair = Term(op="Pair", args=(term, beta))
    system.normalize(pair)
    assert system.steps >= 1
    system.normalize(pair)
    assert system.steps == 0


def test_a_looping_assumed_system_hits_its_budget() -> None:
    """Require normalization to stop with a diagnostic, not loop."""
    loop = _rule("swap", "Plus(A, B)", "Plus(B, A)", PEANO)
    system = RewriteSystem(PEANO, [loop], max_steps=50)
    term = Term(op="Plus", args=(Term(op="Z"), Term(op="S", args=(Term(op="Z"),))))
    with pytest.raises(RewriteLimitExceeded, match="exceeded 50 steps"):
        system.normalize(term)


def test_termination_is_proved_by_a_path_order() -> None:
    """Require a precedence for addition and multiplication over Peano."""
    rules = [
        _rule("plus_z", "Plus(Z, Y)", "Y", PEANO),
        _rule("plus_s", "Plus(S(X), Y)", "S(Plus(X, Y))", PEANO),
        _rule("times_z", "Times(Z, Y)", "Z", PEANO),
        _rule("times_s", "Times(S(X), Y)", "Plus(Y, Times(X, Y))", PEANO),
    ]
    proof = prove_termination(rules)
    assert not hasattr(proof, "reason")
    pairs = {(p.high, p.low) for p in proof.precedence}  # type: ignore[union-attr]
    assert ("Plus", "S") in pairs and ("Times", "Plus") in pairs
    report = check_theory(EquationalTheory(signature=PEANO, rules=tuple(rules)))
    statuses = {claim.law.name: claim.status for claim in report.claims}
    assert statuses == {
        TERMINATION.name: LawStatus.PROVED,
        CONFLUENCE.name: LawStatus.PROVED,
    }


def test_a_non_terminating_system_without_an_assumption_is_refused() -> None:
    """Require the check to name the rule no path order orients."""
    rules = (
        _rule("plus_z", "Plus(Z, Y)", "Y", PEANO),
        _rule("grow", "Plus(X, Y)", "Plus(S(X), Y)", PEANO),
    )
    with pytest.raises(NonTerminating, match=r"rule\(s\) 'grow'.*assume terminating"):
        check_theory(EquationalTheory(signature=PEANO, rules=rules))


def test_beta_needs_a_recorded_termination_assumption() -> None:
    """Require beta to be refused unassumed and recorded as assumed otherwise."""
    beta = _rule("beta", *RULES["beta"])
    with pytest.raises(
        NonTerminating, match="instantiates metavariable 'M' with a term"
    ):
        check_theory(EquationalTheory(signature=SIGNATURE, rules=(beta,)))
    rules = tuple(_rule(name, *sides) for name, sides in RULES.items())
    report = check_theory(
        EquationalTheory(signature=SIGNATURE, rules=rules, assume_terminating=True)
    )
    statuses = {claim.law.name: claim.status for claim in report.claims}
    assert statuses == {
        TERMINATION.name: LawStatus.ASSUMED,
        CONFLUENCE.name: LawStatus.ASSUMED,
    }
    assert report.pairs and all(pair.joinable for pair in report.pairs)


def test_a_non_confluent_system_is_refused_with_its_peak() -> None:
    """Require every non-joinable critical pair to be reported with its peak."""
    rules = (
        _rule("fst", "Fst(Pair(A, B))", "A"),
        _rule("collapse", "Fst(P)", 'Const("c")'),
    )
    with pytest.raises(NonConfluent) as refused:
        check_theory(
            EquationalTheory(signature=SIGNATURE, rules=rules, assume_terminating=True)
        )
    message = str(refused.value)
    assert "2 critical pair(s) do not join" in message
    assert "overlap at Fst(Pair(?A, ?B)), which rewrites to ?A and to Const('c')" in (
        message
    )


def test_critical_pairs_under_binders_join_for_beta_and_eta() -> None:
    """Require the beta-eta overlaps, found by pattern unification, to join."""
    beta = _rule("beta", *RULES["beta"])
    eta = _rule("eta", "Lam(x. App(F, x))", "F")
    pairs = critical_pairs(SIGNATURE, [beta, eta])
    assert {(pair.outer, pair.inner, pair.position) for pair in pairs} == {
        ("beta", "eta", (0,)),
        ("eta", "beta", (0,)),
    }
    assert all(pair.joinable for pair in pairs)


def test_a_left_side_outside_the_pattern_fragment_is_refused() -> None:
    """Require metavariables on a left side to take distinct bound variables."""
    with pytest.raises(RewriteError, match="outside the pattern fragment"):
        _rule("bad", 'App(Lam(x. M[Const("c")]), N)', "N")
    with pytest.raises(RewriteError, match="variables must be distinct"):
        _rule("twice", "Lam(x. Lam(y. M[x, x]))", "Lam(x. Lam(y. M[x, x]))")
    with pytest.raises(RewriteError, match="metavariable 'N' of the right side"):
        _rule("unbound", "Fst(P)", "N")


def test_matching_abstracts_exactly_the_named_variables() -> None:
    """Require ``M[x]`` to capture the body and refuse a stray bound variable."""
    rule = pattern("Lam(x. Fst(M))", SIGNATURE)
    inside = Term(op="Lam", args=(Term(op="Fst", args=(bound_var("Term", 0),)),))
    outside = Term(op="Lam", args=(Term(op="Fst", args=(bound_var("Term", 1),)),))
    assert match(rule, inside, SIGNATURE) is None
    solved = match(rule, outside, SIGNATURE)
    assert solved is not None and solved["M"].body == bound_var("Term", 0)
    found = match(pattern("Lam(x. M[x])", SIGNATURE), inside, SIGNATURE)
    assert found is not None
    constant = Term(op="Const", args=("c",))
    solutions = {**found, "N": found["M"].with_(binders=(), body=constant)}
    instance = instantiate_pattern(pattern("M[N]", SIGNATURE), solutions, SIGNATURE)
    assert instance == Term(op="Fst", args=(constant,))


def test_pattern_reader_refuses_wrong_binding_arity() -> None:
    """Require an abstraction to name as many variables as the argument binds."""
    with pytest.raises(PatternError, match="binds 1 variable"):
        pattern("Lam(x y. M[x, y])", SIGNATURE)
    with pytest.raises(PatternError, match="write them before a dot"):
        pattern("Lam(M)", SIGNATURE)
