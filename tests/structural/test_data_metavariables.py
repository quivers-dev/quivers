"""Metavariables at data positions in the host pattern language.

A metavariable at a data position, the ``n`` of ``Const(n, A)``, stands for
the data value there. These tests pin its sort (the position's data sort),
the refusal of a metavariable used both as a data value and as a term,
matching (which binds the value), unification (equality of values, type
included), instantiation, oriented rules and their critical pairs, equality
saturation, and a judgment whose rules pass a constant's name through,
loaded by `quivers.dsl.load`. The agreement of the two compile routes is
pinned in ``test_judgment_routes``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import quivers.structural.patterns as patterns
from quivers.dsl import load
from quivers.structural.egraph import CostModel, Saturation
from quivers.structural.patterns import (
    MetaSort,
    Metavariable,
    PatternApplication,
    PatternError,
    Solution,
    UnificationProblem,
    infer_metavariable_sorts,
    match,
    pattern,
)
from quivers.structural.rewriting import (
    EquationalTheory,
    NonConfluent,
    RewriteSystem,
    check_theory,
    critical_pairs,
    make_equation,
)
from quivers.structural.signature import (
    BoundVariable,
    Constructor,
    Signature,
    Sort,
    Term,
)
from quivers.structural.theories.judgments import ContextValue

HERE = Path(__file__).resolve().parent
MODULE = HERE / "data_judgment.qvr"

LAMBDA = "std.syntax.lambda:"
"""The prefix of the library constructors' names in a flat program."""

NAMES = Signature(
    name="Names",
    sorts_t=(
        Sort(name="T", kind="object"),
        Sort(name="Name", kind="data"),
    ),
    constructors_t=(
        Constructor(name="Lit", domain=("Name",), codomain="T"),
        Constructor(name="Wrap", domain=("T",), codomain="T"),
        Constructor(name="Pair", domain=("T", "T"), codomain="T"),
        Constructor(
            name="Lam",
            domain=("T",),
            codomain="T",
            scopes=((BoundVariable(name="x", sort="T"),),),
        ),
    ),
)
"""Named literals, a wrapper, pairs, and a binder."""


def _lit(name: str | int | bool) -> Term:
    """A literal.

    Parameters
    ----------
    name : str or int or bool
        Its data value.

    Returns
    -------
    Term
        ``Lit(name)``.
    """
    return Term(op="Lit", args=(name,))


def _pair(left: Term, right: Term) -> Term:
    """A pair.

    Parameters
    ----------
    left, right : Term
        Its components.

    Returns
    -------
    Term
        ``Pair(left, right)``.
    """
    return Term(op="Pair", args=(left, right))


def _rule(name: str, left: str, right: str):
    """An oriented rule over `NAMES` from source text.

    Parameters
    ----------
    name : str
        Its name.
    left, right : str
        Its sides.

    Returns
    -------
    Equation
        The rule.
    """
    return make_equation(
        name, pattern(left, NAMES), pattern(right, NAMES), NAMES, oriented=True
    )


# ---------------------------------------------------------------------------
# sorts


def test_a_metavariable_at_a_data_position_has_its_data_sort() -> None:
    """Require ``n`` of ``Lit(n)`` to be a data metavariable without arguments."""
    sorts = infer_metavariable_sorts(pattern("Pair(Lit(n), M)", NAMES), NAMES)
    assert sorts == {
        "n": MetaSort(arguments=(), result="Name"),
        "M": MetaSort(arguments=(), result="T"),
    }


def test_a_metavariable_used_as_data_and_as_a_term_is_refused() -> None:
    """Refuse either order of a data use and a term use, naming both sorts."""
    with pytest.raises(PatternError) as term_second:
        infer_metavariable_sorts(pattern("Pair(Lit(n), n)", NAMES), NAMES)
    assert str(term_second.value) == (
        "metavariable 'n' stands for a term of sort 'T' here and for a data value "
        "of sort 'Name' elsewhere"
    )
    with pytest.raises(PatternError) as data_second:
        infer_metavariable_sorts(pattern("Pair(n, Lit(n))", NAMES), NAMES)
    assert str(data_second.value) == (
        "metavariable 'n' stands for a data value of sort 'Name' here and for a "
        "term of sort 'T' elsewhere"
    )


def test_a_data_metavariable_takes_no_arguments_and_is_no_argument() -> None:
    """Refuse ``n[x]`` at a data position and ``M[n]`` with a data ``n``."""
    with pytest.raises(
        PatternError,
        match="stands for a data value of sort 'Name' and takes no arguments",
    ):
        infer_metavariable_sorts(pattern("Lam(x. Lit(n[x]))", NAMES), NAMES)
    with pytest.raises(
        PatternError,
        match="a data value of sort 'Name'; a metavariable's arguments are terms",
    ):
        infer_metavariable_sorts(pattern("Pair(Lit(n), M[n])", NAMES), NAMES)


def test_a_term_at_a_data_position_is_still_refused() -> None:
    """Refuse a constructor application where a data value is required."""
    with pytest.raises(
        PatternError,
        match="'Lit' takes a data value or a data metavariable at position 0, got Wrap",
    ):
        infer_metavariable_sorts(pattern("Lit(Wrap(M))", NAMES), NAMES)


# ---------------------------------------------------------------------------
# matching, instantiation, unification


def test_matching_binds_a_data_metavariable_to_the_value() -> None:
    """Require the binding, and equality of type and value for a repeat."""
    left = pattern("Pair(Lit(n), Lit(n))", NAMES)
    assert isinstance(left, PatternApplication)
    found = match(left, _pair(_lit("a"), _lit("a")), NAMES)
    assert found is not None and found["n"].same(Solution(arity=0, body="a"))
    assert match(left, _pair(_lit("a"), _lit("b")), NAMES) is None
    assert match(left, _pair(_lit(1), _lit(True)), NAMES) is None
    assert not Solution(arity=0, body=1).same(Solution(arity=0, body=True))


def test_a_rule_passes_a_data_value_through() -> None:
    """Require instantiation to put the bound value back, at every occurrence."""
    system = RewriteSystem(
        NAMES, [_rule("copy", "Wrap(Lit(n))", "Pair(Lit(n), Lit(n))")]
    )
    assert system.normalize(Term(op="Wrap", args=(_lit("a"),))) == _pair(
        _lit("a"), _lit("a")
    )


def _unify(left: str, right: str) -> tuple[UnificationProblem, bool]:
    """Unify two patterns over `NAMES`.

    Parameters
    ----------
    left, right : str
        The patterns' text.

    Returns
    -------
    tuple of UnificationProblem and bool
        The problem and whether a unifier exists.
    """
    one = pattern(left, NAMES)
    two = pattern(right, NAMES)
    sorts = {
        **infer_metavariable_sorts(one, NAMES),
        **infer_metavariable_sorts(two, NAMES),
    }
    problem = UnificationProblem(NAMES, sorts)
    return problem, problem.unify(one, two)


def test_unification_solves_a_data_metavariable_by_a_value() -> None:
    """Require solutions on either side and refusal of distinct values."""
    problem, unified = _unify('Pair(Lit(n), Lit("a"))', 'Pair(Lit("b"), Lit(m))')
    assert unified
    assert problem.full(Metavariable(name="n")) == "b"
    assert problem.full(Metavariable(name="m")) == "a"
    _, unified = _unify("Pair(Lit(n), Lit(n))", 'Pair(Lit("a"), Lit("b"))')
    assert not unified
    problem, unified = _unify("Pair(Lit(n), Lit(m))", 'Pair(Lit(m), Lit("c"))')
    assert unified
    assert problem.full(Metavariable(name="n")) == "c"


# ---------------------------------------------------------------------------
# critical pairs and saturation


def test_critical_pairs_read_a_free_data_metavariable_as_a_generic_value() -> None:
    """Require the overlap of two rules on ``Wrap(Lit(n))`` to join."""
    unwrap = _rule("unwrap", "Wrap(M)", "M")
    keep = _rule("keep", "Wrap(Lit(n))", "Lit(n)")
    pairs = critical_pairs(NAMES, [unwrap, keep])
    assert pairs and all(pair.joinable for pair in pairs)
    for pair in pairs:
        inner = pair.peak.args[0]
        assert isinstance(inner, Term) and inner.op == "Lit"
        (value,) = inner.args
        assert isinstance(value, str) and not isinstance(value, Term)


def test_a_generic_data_value_equals_no_literal() -> None:
    """Refuse a rule set whose overlap joins only if ``n`` were ``"z"``."""
    unwrap = _rule("unwrap", "Wrap(M)", "M")
    rename = _rule("rename", "Wrap(Lit(n))", 'Lit("z")')
    with pytest.raises(NonConfluent, match="do not join"):
        check_theory(
            EquationalTheory(
                signature=NAMES, rules=(unwrap, rename), assume_terminating=True
            )
        )


def test_saturation_binds_and_compares_a_data_metavariable() -> None:
    """Require a law over ``Lit(n)`` to apply only to equal names."""
    law = make_equation(
        "double",
        pattern("Pair(Lit(n), Lit(n))", NAMES),
        pattern("Wrap(Lit(n))", NAMES),
        NAMES,
        oriented=False,
    )
    saturation = Saturation(NAMES, [law], CostModel(kind="size"))
    wrapped = Term(op="Wrap", args=(_lit("a"),))
    assert saturation.equal_modulo(_pair(_lit("a"), _lit("a")), wrapped)
    assert not saturation.equal_modulo(_pair(_lit("a"), _lit("b")), wrapped)
    assert not saturation.equal_modulo(_pair(_lit("b"), _lit("b")), wrapped)


# ---------------------------------------------------------------------------
# a judgment through quivers.dsl.load


def test_a_module_importing_std_syntax_types_loads_and_infers() -> None:
    """Require ``rule constant : |- Typed(ctx, Const(n, A), A)`` to compile."""
    systems = load(MODULE).judgments
    assert isinstance(systems, dict)
    base = Term(op=LAMBDA + "Base", args=("e",))
    constant = Term(op=LAMBDA + "Const", args=("c", base))
    typed = systems["Typed"].infer("Typed", ContextValue(entries=()), constant, None)
    assert typed == ((patterns.from_term(base),),)
    head = systems["Head"].infer("Head", patterns.from_term(constant), None)
    assert head == (("c",),)
