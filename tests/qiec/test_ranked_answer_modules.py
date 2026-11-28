"""Finite ranked answer modules through ordinary checked QVR source."""

from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    FiniteAlgebra,
    FiniteAlgebraLawError,
    FiniteAnswerModule,
    FiniteFactor,
    FiniteLawLimit,
    FiniteLawUnsupported,
    FiniteSourceFactor,
    dumps,
    eliminate_finite_source,
    loads,
    run_named,
    tabulate_ranked_weighted_answers,
)
from quivers.qiec import finite_answer_module as answer_modules
from quivers.qiec import finite_elimination as elimination

_SOURCE = (
    Path(__file__).resolve().parents[2]
    / "docs/examples/qiec/ranked-weighted-answer-module.qvr"
).read_text(encoding="utf-8")

_MATRIX_ZERO = (False,) * 4
_IDENTITY = (True, False, False, True)
_E12 = (False, True, False, False)
_E21 = (False, False, True, False)
_E22 = (False, False, False, True)
_ZERO = (False, False)
_E0 = (True, False)
_E1 = (False, True)


def _source(depth):
    return _SOURCE.replace("loop(6, include, seen)", f"loop({depth}, include, seen)")


def _fixture(source):
    compiled = Compiler(parse(source), module_name="ranked-answer-module").qiec_module
    assert compiled is not None
    encoded = dumps(compiled)
    module = loads(encoded)
    assert dumps(module) == encoded
    names = {owner.name: owner.id for owner in module.computations}
    scalar = FiniteAlgebra(names["add"], names["multiply"], _MATRIX_ZERO, _IDENTITY)
    answer = FiniteAnswerModule(scalar, names["plus"], _ZERO, names["act"])
    return module, names, answer, FiniteSourceFactor(("include",), names["chain"])


def _xor(a, b):
    return tuple(x ^ y for x, y in zip(a, b, strict=True))


def _multiply(a, b):
    return tuple(
        bool(sum(a[2 * i + k] * b[2 * k + j] for k in range(2)) % 2)
        for i, j in product(range(2), repeat=2)
    )


def _act(a, v):
    return tuple(bool(sum(a[2 * i + k] * v[k] for k in range(2)) % 2) for i in range(2))


def _word_answers(depth, include, *, reverse=False, omit=False):
    for word in product(range(2 if omit else 3), repeat=depth):
        seen = False
        weights = []
        for branch in word:
            weights.append(
                (_IDENTITY, _E21 if seen else _E12, _E22 if include else _MATRIX_ZERO)[
                    branch
                ]
            )
            seen |= branch != 0
        weight = _IDENTITY
        for matrix in reversed(weights) if reverse else weights:
            weight = _multiply(weight, matrix)
        yield _act(weight, _E1 if seen else _E0)


def _enumerate(depth, include, *, reverse=False, omit=False):
    counts = Counter(_word_answers(depth, include, reverse=reverse, omit=omit))
    return tuple(
        bool(sum(count * answer[i] for answer, count in counts.items()) % 2)
        for i in range(2)
    )


@pytest.mark.parametrize("depth", (0, 1, 2, 3, 6))
def test_ranked_matrix_action_agrees_with_native_and_exhaustive_words(depth):
    module, _, answer, factor = _fixture(_source(depth))
    result = tabulate_ranked_weighted_answers(
        module, answer, factor, max_checks=20_000, max_source_cells=2
    )
    expected = tuple(_enumerate(depth, include) for include in (False, True))
    if depth == 6:
        assert Counter(_word_answers(depth, False)) == {_E0: 7, _ZERO: 722}
        assert Counter(_word_answers(depth, True)) == {_E0: 64, _E1: 63, _ZERO: 602}
    assert result.table == FiniteFactor(("include",), expected)
    assert result.proof.checks == 20_000
    assert result.proof.scalar.checks == 17_504
    assert result.proof.scalar.values == 16
    assert result.proof.scalar.carrier != result.proof.answer_type
    assert result.proof.scalar.noncommutative is not None
    assert result.proof.answer_values == 4
    assert result.proof.answer_module == answer

    requests = (3**depth - 1) // 2
    for include, expected_answer in zip((False, True), expected, strict=True):
        native = run_named(module, "chain", (include,), fuel=2_000_000)
        assert native.value == expected_answer
        assert (
            len(
                {
                    event.detail["address"]
                    for event in native.trace
                    if event.event == "operation.requested"
                }
            )
            == requests
        )
        assert sum(event.event == "resumption.invoked" for event in native.trace) == (
            3 * requests
        )

    terminal = 2 if depth == 0 else 4
    cells = 2 + 4 * depth
    nonterminal = cells - terminal
    assert result.state_bound == cells == result.state_cells
    assert result.actions == 3 * nonterminal
    assert result.additions == 2 * nonterminal
    assert result.helper_calls == 2 + 6 * nonterminal + terminal


def test_authored_weighted_total_uses_the_ranked_matrix_action_plan():
    depth = 2
    explicit = _source(depth)
    start = explicit.index("        let v0 <- resume((false, false))")
    following = explicit.index("\n\ndefine initial(", start)
    total = (
        "        total i : 3 of [w0, w1, w2][i] * "
        "resume([(false, false), (true, false), (false, true)][i]) using (plus, act)"
    )
    source = explicit[:start] + total + explicit[following:]
    module, _, answer, factor = _fixture(source)
    result = tabulate_ranked_weighted_answers(
        module, answer, factor, max_checks=20_000, max_source_cells=2
    )
    expected = tuple(_enumerate(depth, include) for include in (False, True))
    assert result.table == FiniteFactor(("include",), expected)
    assert result.state_cells == 10 and result.actions == 18
    assert result.proof.scalar.noncommutative is not None
    assert expected[1] != _enumerate(depth, True, reverse=True)
    for include, answer_value in zip((False, True), expected, strict=True):
        execution = run_named(module, "chain", (include,))
        assert execution.value == answer_value
        assert (
            sum(event.event == "resumption.invoked" for event in execution.trace) == 12
        )


def test_ranked_answer_preserves_order_and_parallel_resume_occurrences():
    original = _source(2)
    module, _, answer, factor = _fixture(original)
    assert (
        tabulate_ranked_weighted_answers(module, answer, factor).table.cells[1] == _E1
    )
    assert _enumerate(2, True, reverse=True) == _E0
    omitted = original.replace("        let v2 <- resume((false, true))\n", "")
    omitted = omitted.replace("        let p2 <- act(w2, v2)\n", "")
    omitted = omitted.replace(
        "        let prefix <- plus(p0, p1)\n        plus(prefix, p2)",
        "        plus(p0, p1)",
    )
    mutant, _, answer, factor = _fixture(omitted)
    assert (
        run_named(mutant, "chain", (True,)).value
        == _enumerate(2, True, omit=True)
        == _E0
    )
    with pytest.raises(
        FiniteLawUnsupported, match="ordered finite literal resumptions"
    ):
        tabulate_ranked_weighted_answers(mutant, answer, factor)


def test_same_typed_unlawful_action_fails_with_exact_answer_counterexample():
    original = _source(2)
    invalid = original.replace(
        "    let a <- any_bit(a0, a1)\n",
        "    let a <- either_bit(a0, a1)\n",
    )
    invalid = (
        """define either_bit(a : Bool, b : Bool) : Bool !{} =
    if a then
        return true
    else
        return b

"""
        + invalid
    )
    module, _, answer, factor = _fixture(invalid)
    with pytest.raises(
        FiniteAlgebraLawError, match="distributes over answer addition"
    ) as exc:
        tabulate_ranked_weighted_answers(module, answer, factor)
    witness = exc.value.counterexample
    assert witness.arguments == ((True, True, False, False), _E1, _E0)
    weight, u, v = witness.arguments
    assert run_named(module, "act", (weight, _xor(u, v))).value == witness.left == _E0
    assert (
        _xor(
            run_named(module, "act", (weight, u)).value,
            run_named(module, "act", (weight, v)).value,
        )
        == witness.right
        == _ZERO
    )


def test_transposed_action_refuses_reverse_scalar_composition():
    original = _source(2)
    start = original.index("define act(")
    stop = original.index("effect WeightedModule", start)
    transposed = original[start:stop].replace("w[1], v[1]", "w[2], v[1]")
    transposed = transposed.replace("w[2], v[0]", "w[1], v[0]")
    module, _, answer, factor = _fixture(
        original[:start] + transposed + original[stop:]
    )
    with pytest.raises(FiniteAlgebraLawError, match="left action composition") as exc:
        tabulate_ranked_weighted_answers(module, answer, factor)
    witness = exc.value.counterexample
    left, right, value = witness.arguments
    assert (
        run_named(module, "act", (_multiply(left, right), value)).value == witness.left
    )
    assert (
        run_named(module, "act", (_multiply(right, left), value)).value == witness.right
    )
    assert witness.left != witness.right


def test_checked_bounds_preflight_exactly_without_evaluating_operators_or_helpers(
    monkeypatch,
):
    module, _, answer, factor = _fixture(_SOURCE)
    result = tabulate_ranked_weighted_answers(
        module,
        answer,
        factor,
        max_checks=20_000,
        max_source_cells=2,
        max_weighted_state_cells=26,
    )
    assert (
        result.state_cells,
        result.helper_calls,
        result.actions,
        result.additions,
    ) == (
        26,
        138,
        66,
        44,
    )

    def forbidden(*_args, **_kwargs):
        pytest.fail("preflight executed a checked computation")

    monkeypatch.setattr(answer_modules, "_evaluate_finite", forbidden)
    monkeypatch.setattr(elimination, "_evaluate_finite", forbidden)
    for budget, message in (
        ({"max_checks": 19_999}, "finite answer-module proof needs 20000 checks"),
        ({"max_source_cells": 1}, "2 source cells"),
        ({"max_weighted_state_cells": 25}, "26 state cells"),
    ):
        with pytest.raises(FiniteLawLimit, match=message):
            tabulate_ranked_weighted_answers(module, answer, factor, **budget)
    huge_module, _, huge_answer, huge_factor = _fixture(_source((1 << 63) - 1))
    with pytest.raises(FiniteLawLimit, match="state cells"):
        tabulate_ranked_weighted_answers(huge_module, huge_answer, huge_factor)


def test_answer_projection_requires_nominal_operators_rank_and_exact_types():
    original = _source(2)
    start = original.index("define act(")
    end = original.index("effect WeightedModule", start)
    equivalent = (
        original[:end]
        + original[start:end].replace("define act(", "define other_act(")
        + original[end:]
    )
    module, names, answer, factor = _fixture(equivalent)
    for action, message in (
        (names["other_act"], "nominal algebra operations"),
        (names["hadamard"], "exact closed type"),
    ):
        with pytest.raises(FiniteLawUnsupported, match=message):
            tabulate_ranked_weighted_answers(
                module, replace(answer, action=action), factor
            )
    wrong_factor = replace(factor, computation=names["add"])
    with pytest.raises(FiniteLawUnsupported, match="exact answer type"):
        tabulate_ranked_weighted_answers(module, answer, wrong_factor)
    broken_module, _, broken_answer, broken_factor = _fixture(
        original.replace(
            "loop(n - 1, include, next_seen)", "loop(n - 2, include, next_seen)"
        )
    )
    with pytest.raises(FiniteLawUnsupported, match="guarded weighted tail recursion"):
        tabulate_ranked_weighted_answers(broken_module, broken_answer, broken_factor)


def test_semiring_factor_entrypoint_retains_its_same_carrier_contract():
    module, names, answer, factor = _fixture(_source(2))
    hadamard = FiniteAlgebra(names["plus"], names["hadamard"], _ZERO, (True, True))
    for algebra, message in (
        (answer.scalar, "different carrier"),
        (hadamard, "needs at least two carrier weights"),
    ):
        with pytest.raises(FiniteLawUnsupported, match=message):
            eliminate_finite_source(
                module,
                algebra,
                (factor,),
                factor.axes,
                discharge_weighted_handlers=True,
            )
