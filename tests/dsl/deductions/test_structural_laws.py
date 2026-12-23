"""Deductions taken modulo the equations of a view into a deduction signature.

The expected numbers are computed by hand from the definition of a
derivation modulo laws: a fact of weight 2 and one of weight 3 whose items
are equal under exchange are two derivations of one class, so they count 2
and sum to 5 whatever structural steps relate them; two occurrences with
equal labels give two matches; and the four calculi differ exactly in
which structures their laws relate. Each refusal is checked by the
diagnostic it names.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from quivers.dsl import load_deduction, loads, parse
from quivers.dsl.ast_nodes import DeductionDecl
from quivers.dsl.compiler._deduction_presentation import deduction_presentation
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.deduction_composition import (
    CompositionError,
    compose_deductions,
    structural_summary,
)
from quivers.dsl.qiec_lowering import QiecDiagnosticError
from quivers.qiec._structural_obligations import check_index_map_laws
from quivers.qiec.checking import KernelError
from quivers.qiec.index_maps import IndexMap, IndexMapClause
from quivers.qiec.kinds import UserIndexSort
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.program_runtime import deduction_item, run_deduction
from quivers.qiec.types import IndexConstructor, IndexVariable
from quivers.stochastic.agenda import DeductionSystem
from quivers.qiec.structural_laws import Term


THEORIES = """theory NL
    sorts Structure
    operations
        fork : Structure, Structure -> Structure

theory NLP
    include NL
    equations
        exchange : fork(x, y) = fork(y, x)

theory L
    include NL
    equations
        associate : fork(fork(x, y), z) = fork(x, fork(y, z))

theory LP = NLP + L over NL
"""

SIGNATURE = """deduction signature Base
    atoms plain, fork, s, pair, goal, a, b, c, np
"""


def view(theory: str) -> str:
    return f"""view plain : {theory} -> Base
    Structure => Item
    fork(x, y) => fork(plain, x, y)
"""


def source(
    theory: str = "NLP",
    rules: str = "    rule finish : s(Z) |- goal\n",
    semiring: str = "Counting",
    extra: str = "",
    extends: str = "Base, plain",
) -> str:
    return f"""import std.semiring

{THEORIES}
{SIGNATURE}
{view(theory)}
{extra}
object Word : FinSet 1
deduction G[W = std.semiring.{semiring}] : Word -> Word [start=goal]
    extends {extends}
{rules}"""


def leaf(name: str) -> tuple[str, str]:
    return ("atom", name)


def fork(left: Term, right: Term) -> Term:
    return ("fork", leaf("plain"), left, right)


def s(term: Term) -> Term:
    return ("s", term)


def deduction_system(text: str, directory: Path) -> DeductionSystem:
    path = directory / f"structural_{len(list(directory.iterdir()))}.qvr"
    path.write_text(text)
    return load_deduction(path, "G")


GOAL = ("atom", "goal")


def chart_of(
    system: DeductionSystem, axioms: list[tuple[Term, torch.Tensor]]
) -> dict[Term, float]:
    result = system.run(axioms)
    return {item: float(weight) for item, weight in result.chart.items()}


# ---------------------------------------------------------------- weights


def test_two_alternatives_count_twice_and_sum_after_redundant_steps(
    tmp_path: Path,
) -> None:
    system = deduction_system(source(), tmp_path)
    swapped_three_times = fork(leaf("b"), leaf("a"))
    chart = chart_of(
        system,
        [
            (s(fork(leaf("a"), leaf("b"))), torch.tensor(2.0)),
            (s(swapped_three_times), torch.tensor(3.0)),
        ],
    )
    assert chart[GOAL] == 5.0
    (entry,) = [item for item in chart if item != GOAL]
    assert chart[entry] == 5.0


def test_distinct_rules_and_occurrences_keep_their_contributions(
    tmp_path: Path,
) -> None:
    rules = (
        "    rule left : s(fork(plain, X, Y)) |- pair(X, Y)\n"
        "    rule right : s(fork(plain, X, Y)) |- pair(X, Y)\n"
        "    rule finish : pair(X, Y) |- goal\n"
    )
    system = deduction_system(source(rules=rules), tmp_path)
    chart = chart_of(system, [(s(fork(leaf("np"), leaf("np"))), torch.tensor(1.0))])
    # two rules times two matches of the equal-labelled occurrences
    assert chart[GOAL] == 4.0
    plain = deduction_system(source(theory="NL", rules=rules), tmp_path)
    chart = chart_of(plain, [(s(fork(leaf("np"), leaf("np"))), torch.tensor(1.0))])
    assert chart[GOAL] == 2.0


def test_a_weighted_transition_stays_a_derivation_step(tmp_path: Path) -> None:
    rules = (
        "    rule swap : s(fork(plain, X, Y)) |- s(fork(plain, Y, X))\n"
        "    rule finish : s(Z) |- goal\n"
    )
    nl = deduction_system(
        source(theory="NL", rules=rules, semiring="Boolean"), tmp_path
    )
    nlp = deduction_system(source(rules=rules, semiring="Boolean"), tmp_path)
    axioms = [(s(fork(leaf("a"), leaf("b"))), torch.tensor(1.0))]
    # Without the law the swap derives a second class; with it the swap
    # concludes the class it starts from.
    assert len([item for item in chart_of(nl, axioms) if item != GOAL]) == 2
    assert len([item for item in chart_of(nlp, axioms) if item != GOAL]) == 1


def test_best_total_and_gradients_on_the_log_semirings(tmp_path: Path) -> None:
    axioms_of = lambda left, right: [  # noqa: E731
        (s(fork(leaf("a"), leaf("b"))), left),
        (s(fork(leaf("b"), leaf("a"))), right),
    ]
    viterbi = deduction_system(source(semiring="Viterbi"), tmp_path)
    best = viterbi(axioms_of(torch.tensor(math.log(2.0)), torch.tensor(math.log(3.0))))
    assert float(best.goal_weight()) == pytest.approx(math.log(3.0))
    logprob = deduction_system(source(semiring="LogProb"), tmp_path)
    left = torch.tensor(math.log(2.0), requires_grad=True)
    right = torch.tensor(math.log(3.0), requires_grad=True)
    total = logprob(axioms_of(left, right)).goal_weight()
    assert float(total.detach()) == pytest.approx(math.log(5.0))
    total.backward()
    assert left.grad is not None and right.grad is not None
    assert float(left.grad) == pytest.approx(2.0 / 5.0)
    assert float(right.grad) == pytest.approx(3.0 / 5.0)


@pytest.mark.parametrize(
    ("theory", "derivable"),
    [
        ("NL", {"abc"}),
        ("NLP", {"abc", "bac", "c(ab)", "c(ba)"}),
        ("L", {"abc", "a(bc)"}),
        (
            "LP",
            {
                "abc",
                "bac",
                "cab",
                "cba",
                "a(bc)",
                "b(ac)",
                "c(ab)",
                "a(cb)",
                "b(ca)",
                "c(ba)",
                "acb",
                "bca",
            },
        ),
    ],
)
def test_each_calculus_relates_exactly_its_structures(
    theory: str, derivable: set[str], tmp_path: Path
) -> None:
    """A goal is reached exactly from the structures its laws relate to ``(a, b), c``.

    The twelve structures are the six orders of three leaves under both
    bracketings, all distinct, so each calculus's class is checked
    against the eleven structures outside it as well.
    """
    shapes = {
        "abc": fork(fork(leaf("a"), leaf("b")), leaf("c")),
        "bac": fork(fork(leaf("b"), leaf("a")), leaf("c")),
        "cab": fork(fork(leaf("c"), leaf("a")), leaf("b")),
        "cba": fork(fork(leaf("c"), leaf("b")), leaf("a")),
        "acb": fork(fork(leaf("a"), leaf("c")), leaf("b")),
        "bca": fork(fork(leaf("b"), leaf("c")), leaf("a")),
        "a(bc)": fork(leaf("a"), fork(leaf("b"), leaf("c"))),
        "a(cb)": fork(leaf("a"), fork(leaf("c"), leaf("b"))),
        "b(ac)": fork(leaf("b"), fork(leaf("a"), leaf("c"))),
        "b(ca)": fork(leaf("b"), fork(leaf("c"), leaf("a"))),
        "c(ab)": fork(leaf("c"), fork(leaf("a"), leaf("b"))),
        "c(ba)": fork(leaf("c"), fork(leaf("b"), leaf("a"))),
    }
    assert len({repr(shape) for shape in shapes.values()}) == len(shapes)
    system = deduction_system(
        source(
            theory=theory,
            rules="    rule finish : s(fork(plain, fork(plain, a, b), c)) |- goal\n",
            semiring="Boolean",
        ),
        tmp_path,
    )
    reached = {
        name
        for name, shape in shapes.items()
        if GOAL in chart_of(system, [(s(shape), torch.tensor(1.0))])
    }
    assert reached == derivable


# --------------------------------------------------------- reference machine


def test_the_checked_chart_counts_and_sums_like_the_agenda() -> None:
    module = loads(source()).qiec
    assert module is not None

    def item(symbol: str, *fields: RuntimeConstructor) -> RuntimeConstructor:
        return deduction_item(module, "G", symbol, *fields)

    a, b, plain = item("a"), item("b"), item("plain")
    both = [
        item("s", item("fork", plain, a, b)),
        item("s", item("fork", plain, b, a)),
    ]
    run = run_deduction(module, "G", axioms=both, axiom_weights=[2, 3], fuel=2_000_000)
    assert isinstance(run.weight, torch.Tensor)
    assert float(run.weight) == 5.0


# ----------------------------------------------------------------- cycles


SWAP = "    rule swap : s(fork(plain, a, b)) |- s(fork(plain, b, a))\n"


@pytest.mark.parametrize("semiring", ["Counting", "LogProb", "Viterbi"])
def test_a_cycle_only_the_laws_close_is_refused_without_a_fixpoint(
    semiring: str,
) -> None:
    """``swap`` derives its premise's class under exchange, and only there."""
    loads(source(theory="NL", rules=SWAP, semiring=semiring))
    with pytest.raises(CompileError, match=r"rules 'swap' form a cycle"):
        loads(source(rules=SWAP, semiring=semiring))


def test_a_cycle_under_the_laws_runs_in_an_idempotent_semiring(
    tmp_path: Path,
) -> None:
    rules = SWAP + "    rule finish : s(Z) |- goal\n"
    loads(source(rules=rules, semiring="Boolean"))
    system = deduction_system(source(rules=rules, semiring="Boolean"), tmp_path)
    chart = chart_of(system, [(s(fork(leaf("a"), leaf("b"))), torch.tensor(1.0))])
    assert chart[GOAL] == 1.0
    assert len(chart) == 2


def test_the_size_measure_still_bounds_rules_under_the_laws() -> None:
    """A rule that strictly shrinks its premise is no cycle, whatever the laws."""
    shrink = "    rule left : s(fork(plain, X, Y)) |- s(X)\n"
    loads(source(theory="LP", rules=shrink, semiring="Counting"))


# ------------------------------------------------------------- refusals


def _refusal(text: str) -> str:
    with pytest.raises((CompositionError, QiecDiagnosticError)) as caught:
        compose_deductions(parse(text))
        loads(text)
    return str(caught.value)


def test_a_unit_law_is_refused_by_name_and_origin() -> None:
    extra = """theory Unital
    include NL
    operations
        e : -> Structure
    equations
        left_unit : fork(e, x) = x

view unital : Unital -> Base
    Structure => Item
    fork(x, y) => fork(plain, x, y)
    e => np
"""
    message = _refusal(source(extra=extra, extends="Base, unital"))
    assert (
        "equation 'left_unit' of 'Unital' has a variable as a side, so its "
        "classes need not be finite"
    ) in message
    assert "state such a law as rules of the deduction" in message


def test_idempotence_is_refused() -> None:
    extra = """theory Idempotent
    include NL
    equations
        idem : fork(x, x) = x

view idempotent : Idempotent -> Base
    Structure => Item
    fork(x, y) => fork(plain, x, y)
"""
    message = _refusal(source(extra=extra, extends="Base, idempotent"))
    assert "equation 'idem' of 'Idempotent' has a variable as a side" in message
    assert "state such a law as rules of the deduction" in message


def test_a_template_repeating_a_variable_is_refused() -> None:
    extra = """view repeated : NLP -> Base
    Structure => Item
    fork(x, y) => fork(x, x, y)
"""
    message = _refusal(source(extra=extra, extends="Base, repeated"))
    assert "repeated" in message


def test_assuming_an_equation_is_refused() -> None:
    extra = """view assumed : NLP -> Base
    Structure => Item
    fork(x, y) => fork(plain, x, y)
    assume exchange
"""
    message = _refusal(source(extra=extra, extends="Base, assumed"))
    assert "assume" in message


def test_a_view_whose_codomain_is_not_extended_is_refused() -> None:
    message = _refusal(source(extends="plain"))
    assert "extends Base" in message


SIGNATURE_OVER_A_VIEW = """theory Pairs
    sorts Structure
    operations
        fork : Structure, Structure -> Structure
    equations
        exchange : fork(x, y) = fork(y, x)

deduction signature S
    atoms a, b
    constructor fork : Item * Item -> Item
    rule start : |- fork(a, b)

view swapped : Pairs -> S
    Structure => Item
    fork(x, y) => fork(x, y)

deduction signature Swapped
    extends S, swapped
"""


def test_a_view_on_a_signature_extends_line_is_refused_where_it_is_named() -> None:
    """A deduction signature extends signatures only; the refusal is located
    at the view's name and says where a view goes instead."""
    with pytest.raises(CompositionError) as caught:
        compose_deductions(parse(SIGNATURE_OVER_A_VIEW))
    error = caught.value
    assert (
        "deduction signature Swapped: `extends swapped` names a view, and a "
        "deduction signature extends deduction signatures only"
    ) in str(error)
    assert "name the view on the `extends` line of the deduction" in str(error)
    assert (error.line, error.col) == (18, 15)


def test_a_guard_reading_an_item_is_refused() -> None:
    rules = "    rule split : s(fork(plain, X, Y)) |- pair(X, Y) when X != Y\n"
    with pytest.raises(QiecDiagnosticError, match="written shape"):
        loads(source(rules=rules))


# ----------------------------------------------------------------- tooling


def test_the_summary_names_each_law_with_its_origin() -> None:
    lines = structural_summary(parse(source(theory="LP")), "G")
    assert lines[0].startswith("deduction 'G' is taken modulo the laws of 'plain'")
    assert any(line.startswith("exchange of 'NLP'") for line in lines)
    assert any(line.startswith("associate of 'L'") for line in lines)
    assert structural_summary(parse(source(theory="LP")), "plain") == lines
    refused = structural_summary(parse(source(extends="plain")), "G")
    assert refused[0].startswith("structural laws refused")


# ------------------------------------------------------------ obligations


def _presentation(text: str):
    (decl,) = [
        statement
        for statement in compose_deductions(parse(text)).statements
        if isinstance(statement, DeductionDecl)
    ]
    return deduction_presentation(decl).presentation


def _structure_sort(presentation) -> UserIndexSort:
    (sort,) = [sort for sort in presentation.index_sorts if "fork" in sort.constructors]
    return sort


def _map(sort: UserIndexSort, fork_body) -> IndexMap:
    def variable(name: str) -> IndexVariable:
        return IndexVariable(name=name, sort=sort)

    clauses = [
        IndexMapClause(
            constructor=name,
            parameters=tuple(f"p{index}" for index in range(arity)),
            body=IndexConstructor(
                name=name,
                arguments=tuple(variable(f"p{index}") for index in range(arity)),
                sort=sort,
            ),
        )
        for name, arity in zip(
            sort.constructors,
            sort.arities or (0,) * len(sort.constructors),
            strict=True,
        )
        if name != "fork"
    ]
    clauses.append(
        IndexMapClause(
            constructor="fork",
            parameters=("p", "x", "y"),
            body=fork_body(variable),
        )
    )
    return IndexMap(source=sort, target=sort, clauses=tuple(clauses))


def test_an_index_map_must_identify_the_sides_of_each_law() -> None:
    presentation = _presentation(source(theory="NLP"))
    sort = _structure_sort(presentation)
    identity = _map(
        sort,
        lambda v: IndexConstructor(
            name="fork", arguments=(v("p"), v("x"), v("y")), sort=sort
        ),
    )
    with pytest.raises(KernelError, match="law 'NLP.exchange' of 'NLP'"):
        check_index_map_laws("the index map 'm'", presentation, identity)
    forgetful = _map(sort, lambda v: v("p"))
    check_index_map_laws("the index map 'm'", presentation, forgetful)
    # without laws there is nothing to establish
    check_index_map_laws(
        "the index map 'm'", _presentation(source(theory="NL")), identity
    )
