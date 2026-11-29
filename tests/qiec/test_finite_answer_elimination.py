"""Exact finite scalar and answer buckets through checked QIEC."""

from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    FiniteAlgebra,
    FiniteAlgebraLawError,
    FiniteAnswerModule,
    FiniteEliminationStep,
    FiniteEliminationWork,
    FiniteFactor,
    FiniteLawLimit,
    FiniteLawUnsupported,
    dumps,
    eliminate_finite_answer_module,
    host_value,
    loads,
    run_named,
)
from quivers.qiec import finite_answer_module as answer_modules

_EXAMPLES = Path(__file__).resolve().parents[2] / "docs/examples/qiec"
_SOURCE = (_EXAMPLES / "finite-answer-elimination.qvr").read_text(encoding="utf-8")
_MATRIX_SOURCE = (_EXAMPLES / "ranked-weighted-answer-module.qvr").read_text(
    encoding="utf-8"
)
_BITS = (False, True)
_ZERO = (False, False)


def _compiled(source):
    module = Compiler(parse(source), module_name="single-answer-buckets").qiec_module
    assert module is not None
    wire = dumps(module)
    checked = loads(wire)
    assert dumps(checked) == wire
    return checked, {owner.name: owner.id for owner in checked.computations}


def _algebra(source=_SOURCE):
    module, names = _compiled(source)
    return module, FiniteAnswerModule(
        FiniteAlgebra(names["add"], names["multiply"], False, True),
        names["plus"],
        _ZERO,
        names["scale"],
    )


def _factors(module):
    weights = (
        FiniteFactor(("p", "x"), (False, True, True, False)),
        FiniteFactor(("x",), (False, True)),
        FiniteFactor(("z", "p"), (False, True, True, False)),
    )
    answer = FiniteFactor(
        ("z", "q"),
        tuple(
            host_value(run_named(module, "answer", (z, q)).value)
            for z, q in product(_BITS, repeat=2)
        ),
    )
    return weights, answer


def _enumerate_answers(*, forget_shared_x=False):
    cells = []
    for q, p in product(_BITS, repeat=2):
        column = [False, False]
        for x, z in product(_BITS, repeat=2):
            # The faulty schedule sums the x used in the left factor
            # independently from the x used in the indicator.
            paths = _BITS if forget_shared_x else (x,)
            for indicator_x in paths:
                if (p ^ x) and indicator_x and (z ^ p):
                    column[0] ^= z ^ q
                    column[1] ^= q
        cells.append(tuple(column))
    return tuple(cells)


def test_commutative_buckets_match_exhaustive_assignment_sum():
    module, algebra = _algebra()
    weights, answer = _factors(module)
    result = eliminate_finite_answer_module(
        module,
        algebra,
        weights,
        answer,
        ("q", "p"),
        dict.fromkeys(("p", "x", "z", "q"), 2),
        max_cells=8,
        max_checks=246,
    )
    expected = ((True, False), _ZERO, (False, True), _ZERO)
    assert result.factor == FiniteFactor(("q", "p"), expected)
    assert expected == _enumerate_answers()
    assert _enumerate_answers(forget_shared_x=True)[-1] == (True, True)
    assert result.proof.scalar.carrier != result.proof.answer_type
    assert result.proof.scalar.noncommutative is None
    assert result.proof.checks == 246
    assert result.steps == (
        FiniteEliminationStep("x", (0, 1), ("p", "x"), 4),
        FiniteEliminationStep("z", (1, 2), ("p", "z", "q"), 8),
    )
    assert result.largest == 8
    assert result.scalar_work == FiniteEliminationWork(4, 20)
    assert (result.answer_additions, result.actions) == (12, 12)


def test_answer_boundary_cases_cover_empty_axes_and_empty_scalar_product():
    module, algebra = _algebra()
    answer = FiniteFactor(("q",), ((True, False), (False, True)))
    output = eliminate_finite_answer_module(
        module, algebra, (), answer, ("q",), {"q": 2}
    )
    assert output.factor == answer
    assert output.steps == ()
    assert output.scalar_work == FiniteEliminationWork(0, 0)
    assert (output.answer_additions, output.actions) == (2, 2)

    contracted = eliminate_finite_answer_module(
        module, algebra, (), answer, (), {"q": 2}
    )
    assert contracted.factor == FiniteFactor((), ((True, True),))
    assert contracted.scalar_work == FiniteEliminationWork(0, 0)
    assert (contracted.answer_additions, contracted.actions) == (3, 3)

    scalar_zero = eliminate_finite_answer_module(
        module,
        algebra,
        (FiniteFactor(("empty",), ()),),
        answer,
        ("q",),
        {"empty": 0, "q": 2},
    )
    assert scalar_zero.factor == FiniteFactor(("q",), (_ZERO, _ZERO))
    assert scalar_zero.scalar_work == FiniteEliminationWork(0, 2)
    assert (scalar_zero.answer_additions, scalar_zero.actions) == (2, 2)

    mixed_zero = eliminate_finite_answer_module(
        module,
        algebra,
        (),
        FiniteFactor(("empty", "q"), ()),
        (),
        {"empty": 0, "q": 2},
    )
    assert mixed_zero.factor == FiniteFactor((), (_ZERO,))
    assert mixed_zero.largest == 2
    assert mixed_zero.steps[0].cells == 0
    assert (mixed_zero.answer_additions, mixed_zero.actions) == (3, 3)

    huge_empty = FiniteFactor(("empty", "huge"), ())
    empty = eliminate_finite_answer_module(
        module,
        algebra,
        (),
        huge_empty,
        huge_empty.axes,
        {"empty": 0, "huge": 1 << 65},
        max_cells=1,
    )
    assert empty.factor == huge_empty
    assert empty.largest == empty.actions == empty.answer_additions == 0


def _matrix_columns(source=_MATRIX_SOURCE):
    matrix_module, names = _compiled(source)
    matrix_identity = (True, False, False, True)
    columns = FiniteAnswerModule(
        FiniteAlgebra(names["add"], names["multiply"], (False,) * 4, matrix_identity),
        names["plus"],
        _ZERO,
        names["act"],
    )
    return matrix_module, columns


def test_heterogeneous_elimination_refuses_noncommutative_scalar_or_bad_action():
    matrix_module, columns = _matrix_columns()
    with pytest.raises(FiniteLawUnsupported, match="commutative scalar multiplication"):
        eliminate_finite_answer_module(
            matrix_module,
            columns,
            (FiniteFactor((), (columns.scalar.one,)),),
            FiniteFactor((), ((True, False),)),
            (),
            {},
        )

    mutant = _SOURCE.replace("        return (false, false)", "        return v")
    module, unlawful = _algebra(mutant)
    with pytest.raises(FiniteAlgebraLawError, match="scalar zero action") as exc:
        eliminate_finite_answer_module(
            module,
            unlawful,
            (FiniteFactor((), (False,)),),
            FiniteFactor((), ((True, False),)),
            (),
            {},
        )
    assert exc.value.counterexample.left == (False, True)
    assert exc.value.counterexample.right == _ZERO


def _matrix_problem(source=_MATRIX_SOURCE):
    module, columns = _matrix_columns(source)
    left = (False, True, False, False)
    right = (False, False, True, False)
    weights = (
        FiniteFactor((), (left,)),
        FiniteFactor(("x",), (columns.scalar.one, left)),
        FiniteFactor(("y",), (right, columns.scalar.one)),
    )
    answer = FiniteFactor(("x",), ((True, False), (False, True)))
    return module, columns, weights, answer, ("y",), {"x": 2, "y": 2}


def _apply_matrix(matrix, vector):
    return tuple(
        bool(sum(matrix[2 * i + k] * vector[k] for k in range(2)) % 2) for i in range(2)
    )


def _enumerate_matrix_answers(problem, *, swap=False):
    _, _, weights, answer, _, _ = problem
    prefix, dependent, intervening = (factor.cells for factor in weights)
    output = []
    for middle in intervening:
        terms = []
        for keyed, vector in zip(dependent, answer.cells, strict=True):
            first, second = (middle, keyed) if swap else (keyed, middle)
            terms.append(
                _apply_matrix(
                    prefix[0], _apply_matrix(first, _apply_matrix(second, vector))
                )
            )
        output.append(tuple(terms[0][i] ^ terms[1][i] for i in range(2)))
    return FiniteFactor(("y",), tuple(output))


def test_ordered_answer_interval_retains_left_prefix_and_intervening_scalar():
    problem = _matrix_problem()
    result = eliminate_finite_answer_module(
        *problem, permute=False, max_cells=4, max_checks=20_000
    )
    expected = _enumerate_matrix_answers(problem)
    assert expected.cells == ((True, False), _ZERO)
    assert result.factor == expected
    assert result.proof.scalar.noncommutative is not None
    assert result.proof.checks == 20_000
    assert result.steps == (FiniteEliminationStep("x", (1, 2, 3), ("x", "y"), 4),)
    assert result.largest == 4
    assert result.scalar_work == FiniteEliminationWork(0, 10)
    assert result.answer_additions == result.actions == 6


@pytest.mark.parametrize("mutation", ("omit_gap", "reverse"))
def test_ordered_answer_oracle_separates_permuted_contractions(monkeypatch, mutation):
    problem = _matrix_problem()
    steps = answer_modules._elimination_steps
    contract = answer_modules._contract_answer

    def noncontiguous(scopes, output, axes, extents, *, permute):
        return steps(scopes, output, axes, extents, permute=True)

    def reversed_factors(scalar, tables, zero, factors, *tail):
        return contract(scalar, tables, zero, tuple(reversed(factors)), *tail)

    if mutation == "omit_gap":
        monkeypatch.setattr(answer_modules, "_elimination_steps", noncontiguous)
    else:
        monkeypatch.setattr(answer_modules, "_contract_answer", reversed_factors)
    result = eliminate_finite_answer_module(*problem, permute=False)
    wrong = _enumerate_matrix_answers(problem, swap=True)
    assert wrong.cells == (_ZERO, _ZERO)
    assert result.factor == wrong
    assert result.factor != _enumerate_matrix_answers(problem)


def test_ordered_answer_caps_preflight_before_evaluating_operator_tables(monkeypatch):
    problem = _matrix_problem()

    def forbidden(*_args, **_kwargs):
        pytest.fail("operator evaluation before the selected ordered bound")

    monkeypatch.setattr(answer_modules, "_tables", forbidden)
    monkeypatch.setattr(answer_modules, "_evaluate_finite", forbidden)
    with pytest.raises(FiniteLawLimit, match="finite bag needs 4 cells, exceeding 3"):
        eliminate_finite_answer_module(*problem, permute=False, max_cells=3)
    with pytest.raises(
        FiniteLawLimit, match="proof needs 20000 checks, exceeding 19999"
    ):
        eliminate_finite_answer_module(*problem, permute=False, max_checks=19_999)


def test_ordered_answer_checks_noncommuting_action_composition():
    # Transposition preserves both additions and the units, but reverses
    # the order in which acting matrices compose.
    source = _MATRIX_SOURCE.replace(
        "all_bits(w[1], v[1])", "all_bits(w[2], v[1])"
    ).replace("all_bits(w[2], v[0])", "all_bits(w[1], v[0])")
    with pytest.raises(FiniteAlgebraLawError, match="left action composition"):
        eliminate_finite_answer_module(*_matrix_problem(source), permute=False)


def test_commutative_answer_can_select_the_ordered_interval_budget():
    module, columns = _algebra()
    weights = (
        FiniteFactor(("x",), (True, True)),
        FiniteFactor(("y",), (True, False)),
    )
    answer = FiniteFactor(("x",), ((True, False), (False, True)))
    problem = (module, columns, weights, answer, ("y",), {"x": 2, "y": 2})
    ordinary = eliminate_finite_answer_module(*problem, max_cells=2)
    ordered = eliminate_finite_answer_module(*problem, permute=False, max_cells=4)
    assert (
        ordinary.factor == ordered.factor == FiniteFactor(("y",), ((True, True), _ZERO))
    )
    assert ordinary.steps[0].positions == (0, 2)
    assert ordered.steps[0].positions == (0, 1, 2)
    assert (ordinary.largest, ordered.largest) == (2, 4)


def test_elimination_checks_both_factor_carriers_and_geometry():
    module, algebra = _algebra()
    weights, answer = _factors(module)
    args = (("q", "p"), dict.fromkeys(("p", "x", "z", "q"), 2))
    swapped_table = replace(weights[0], cells=answer.cells)
    with pytest.raises(FiniteLawUnsupported, match="outside its finite type"):
        eliminate_finite_answer_module(
            module, algebra, (swapped_table, *weights[1:]), answer, *args
        )
    with pytest.raises(FiniteLawUnsupported, match="outside its finite type"):
        eliminate_finite_answer_module(
            module, algebra, weights, replace(answer, cells=weights[0].cells), *args
        )
    with pytest.raises(ValueError, match="cells do not match"):
        eliminate_finite_answer_module(
            module, algebra, weights, replace(answer, cells=()), *args
        )
    with pytest.raises(ValueError, match="cannot repeat an axis"):
        eliminate_finite_answer_module(
            module, algebra, weights, replace(answer, axes=("q", "q")), *args
        )


def test_bag_and_proof_caps_preflight_before_operator_evaluation(monkeypatch):
    module, algebra = _algebra()
    weights, answer = _factors(module)
    args = (("q", "p"), dict.fromkeys(("p", "x", "z", "q"), 2))

    def forbidden(*_args, **_kwargs):
        pytest.fail("operator evaluation before the bound check")

    monkeypatch.setattr(answer_modules, "_tables", forbidden)
    monkeypatch.setattr(answer_modules, "_evaluate_finite", forbidden)
    with pytest.raises(FiniteLawLimit, match="finite bag needs 8 cells, exceeding 7"):
        eliminate_finite_answer_module(
            module, algebra, weights, answer, *args, max_cells=7
        )
    with pytest.raises(FiniteLawLimit, match="finite table needs 4 cells, exceeding 3"):
        eliminate_finite_answer_module(
            module, algebra, weights, answer, *args, max_cells=3
        )
    with pytest.raises(FiniteLawLimit, match="proof needs 246 checks, exceeding 245"):
        eliminate_finite_answer_module(
            module, algebra, weights, answer, *args, max_checks=245
        )
    with pytest.raises(FiniteLawLimit, match="finite bag needs 2 cells, exceeding 1"):
        eliminate_finite_answer_module(
            module,
            algebra,
            (),
            FiniteFactor(("empty", "q"), ()),
            (),
            {"empty": 0, "q": 2},
            max_cells=1,
        )
