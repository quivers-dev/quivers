"""A test or property body takes the pure forms a definition body takes.

A record projection and a builtin call are typed by the module's checker in
a context of the names in scope, each at its type, and run on the reference
machine in the test's number domain. Each route has a mutant whose outcome
flips: a wrong field and a wrong builtin arity are refused with the
checker's own text, and an exact property compared in floating point fails.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.testing import run_module, terms
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.testing.runner import ModuleReport, TestResult

_PARTS = """record Parts {left : Real, right : Real}

record Nested {inner : Parts, scale : Real}

define split[n : Nat](s : Real, q : Real[Fin n]) : Parts !{} =
    return {left = s * sum(q) / 2.0, right = s * sum(q) / 2.0}

define skewed(s : Real) : Parts !{} =
    return {left = s, right = 2.0 * s}

define nest(s : Real) : Nested !{} =
    let r <- skewed(s)
    return {inner = r, scale = 3.0}

define total[n : Nat](q : Real[Fin n]) : Real !{} =
    return sum(q)
"""


def _report(tmp_path: Path, body: str) -> dict[str, TestResult]:
    """Run a module of the shared declarations and the given tests.

    Parameters
    ----------
    tmp_path : Path
        A directory for the module.
    body : str
        The tests, appended to the declarations.

    Returns
    -------
    dict[str, TestResult]
        Each test's result by name.
    """
    path = tmp_path / "main.qvr"
    path.write_text(_PARTS + "\n" + body)
    report: ModuleReport = run_module(path)
    assert not report.error, report.error
    return {result.name: result for result in report.results}


def test_checked_values_and_the_full_module_take_the_same_number_domain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both routes check the record projection and the sum at each precision."""
    body = """
test "exact" =
    let p = skewed(1)
    expect p.right + p.left == 3 exactly

test "approximate" [numbers=float64] =
    let p = skewed(1.5)
    expect p.right + p.left == 4.5 within 1e-10
"""
    accepted = []
    check = terms._check_expression

    def counted(module: QiecModule, term: NamedComputation) -> bool:
        result = check(module, term)
        accepted.append(result)
        return result

    monkeypatch.setattr(terms, "_check_expression", counted)
    results = _report(tmp_path, body)
    assert accepted and all(accepted)
    assert all(r.status == "passed" for r in results.values()), results
    monkeypatch.setattr(terms, "_check_expression", lambda module, term: False)
    fallback = _report(tmp_path, body)
    assert [(r.status, r.numbers) for r in results.values()] == [
        (r.status, r.numbers) for r in fallback.values()
    ]


def test_the_parts_sum_to_the_whole(tmp_path: Path) -> None:
    """The reproducer: a projection of a computation's record, and `sum`."""
    results = _report(
        tmp_path,
        'property "the parts sum to the whole" forall (s : Real, q : Real[Fin 3]) =\n'
        "    let r = split[3](s, q)\n"
        "    expect r.left + r.right == s * sum(q) exactly\n",
    )
    result = results["the parts sum to the whole"]
    assert result.status == "passed", result.message
    assert result.numbers == "exact"
    assert result.cases > 1


def test_a_projection_reads_the_field_it_names(tmp_path: Path) -> None:
    """Distinct fields, a nested record, and the wrong-field control."""
    results = _report(
        tmp_path,
        'test "each field" =\n'
        "    let r = skewed(3/2)\n"
        "    expect r.left == 3/2 exactly\n"
        "    expect r.right == 3 exactly\n"
        'test "a nested field" =\n'
        "    let n = nest(1/3)\n"
        "    expect n.inner.right == 2/3 exactly\n"
        "    expect n.scale == 3 exactly\n"
        'test "the left field is not the right" =\n'
        "    let r = skewed(3/2)\n"
        "    expect r.left == 3 exactly\n"
        'test "no such field" =\n'
        "    let r = skewed(3/2)\n"
        "    expect r.middle == 3 exactly\n",
    )
    assert results["each field"].status == "passed", results["each field"].message
    assert results["a nested field"].status == "passed", results[
        "a nested field"
    ].message
    # Mutant: the wrong field fails the expectation rather than erring.
    assert results["the left field is not the right"].status == "failed"
    # Mutant: a field the record does not have is the checker's refusal.
    missing = results["no such field"]
    assert missing.status == "error"
    assert "middle" in (missing.message or "")
    assert "names no binding" not in (missing.message or "")


def test_sum_agrees_with_a_definition_exactly_and_in_floating_point(
    tmp_path: Path,
) -> None:
    """Exact rationals stay exact; the float twin agrees within rounding.

    The float sum of ``[1/10, 1/5, 3/10]`` is ``0.6000000000000001``, so the
    exact property passes only if `sum` runs in the exact domain, and the
    float twin fails a tolerance below its rounding error.
    """
    cases = "[[1/3, 1/3, 1/3], [1/7, 2/7, 4/7], [1/10, 1/5, 3/10]]"
    results = _report(
        tmp_path,
        f'property "exact sum" forall (q : Real[Fin 3] in {cases}) =\n'
        "    let t = total[3](q)\n"
        "    expect sum(q) == t exactly\n"
        "    expect sum(q) == q[0] + q[1] + q[2] exactly\n"
        'test "an exact sum is the rational it spells" =\n'
        "    expect sum([1/10, 1/5, 3/10]) == 3/5 exactly\n"
        f'property "float sum" [numbers=float64] forall (q : Real[Fin 3] in {cases}) =\n'
        "    let t = total[3](q)\n"
        "    expect sum(q) == t within 1e-12\n"
        'test "a float sum rounds" [numbers=float64] =\n'
        "    expect sum([1/10, 1/5, 3/10]) == 3/5 within 1e-12\n"
        'test "a float sum is not the rational" [numbers=float64] =\n'
        "    expect sum([1/10, 1/5, 3/10]) == 3/5 within 1e-18\n",
    )
    exact = results["exact sum"]
    assert exact.status == "passed", exact.message
    assert (exact.cases, exact.exhaustive) == (3, True)
    spelled = results["an exact sum is the rational it spells"]
    assert spelled.status == "passed", spelled.message
    floating = results["float sum"]
    assert floating.status == "passed", floating.message
    assert floating.numbers == "float64"
    rounds = results["a float sum rounds"]
    assert rounds.status == "passed", rounds.message
    # Mutant: the same sum in floating point misses the rational.
    assert results["a float sum is not the rational"].status == "failed"


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        (
            'test "sum of two" =\n    let q = [1, 2]\n    expect sum(q, q) == 3 exactly\n',
            "line 20, col 11: [qiec-primitive] unknown builtin 'sum'",
        ),
        (
            'test "an untyped argument" =\n'
            "    let grid = [[1, 2], [3, true]]\n"
            "    expect sum(grid[0]) == 3\n",
            "the call `sum(grid[0])` passes `grid[0]`, whose type the test does "
            "not know, and is not supported in a property",
        ),
        (
            'test "an untyped record" =\n'
            "    let rows = [skewed(1), 2]\n"
            "    let r = rows[0]\n"
            "    expect r.left == 1 exactly\n",
            "the projection `r.left` reads 'r', whose binding states no type, and "
            "is not supported in a property",
        ),
    ],
)
def test_a_form_the_runner_cannot_read_is_refused_by_name(
    tmp_path: Path, body: str, fragment: str
) -> None:
    """A wrong arity is the checker's refusal; an untyped read names the form."""
    result = next(iter(_report(tmp_path, body).values()))
    assert result.status == "error"
    assert fragment in (result.message or "")
    assert "is not a computation, program, or constructor" not in (result.message or "")


def test_a_list_literal_states_its_type(tmp_path: Path) -> None:
    """A list of typed entries is a tensor the checker reads, here an `Int` one."""
    results = _report(
        tmp_path,
        'test "sum of a literal" =\n    let q = [1, 2, 4]\n    expect sum(q) == 7\n',
    )
    result = results["sum of a literal"]
    assert result.status == "passed", result.message
