"""``qvr test``: what tests, properties, and examples accept and reject.

Every fixture outcome is pinned: which tests pass, how many cases a
property runs and whether exhaustively, the minimal counterexample a failing
property shrinks to, and the message of every refusal.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from fractions import Fraction

import pytest

import quivers.cli.test as cli_test
from quivers.cli import build_parser
from quivers.dsl import ParseError, loads, parse
from quivers.dsl.emit import module_to_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.ast_nodes.testing import TestDecl
from quivers.testing import ResultCache, register_source_loader, run_module, run_paths
from quivers.testing import render, runner
from quivers.testing.cache import code_digest, declaration_digest
from quivers.testing.runner import ModuleReport, TestResult, check_module

FIXTURES = Path(__file__).resolve().parent / "fixtures"
REPOSITORY = Path(__file__).resolve().parents[2]


def _results(report: ModuleReport) -> dict[str, TestResult]:
    assert not report.error, report.error
    return {result.name: result for result in report.results}


@pytest.fixture(scope="module")
def exact_models() -> ModuleReport:
    return run_module(FIXTURES / "exact_models.qvr")


@pytest.fixture(scope="module")
def bits() -> ModuleReport:
    return run_module(FIXTURES / "bits.qvr")


@pytest.fixture(scope="module")
def failures() -> ModuleReport:
    return run_module(FIXTURES / "failures.qvr")


def test_exact_models_pass_with_pinned_case_counts(exact_models: ModuleReport) -> None:
    results = _results(exact_models)
    assert {name: result.status for name, result in results.items()} == {
        "a quarter and three fifths": "passed",
        "a quarter prior": "passed",
        "posterior answer under joint conditioning": "passed",
        "the floating run agrees within rounding": "passed",
        "conjunction commutes": "passed",
        "doubling makes even numbers": "passed",
        "a posterior is a probability": "passed",
        "truth is a convex combination": "passed",
        "doubling three": "passed",
    }
    assert (
        results["conjunction commutes"].cases,
        results["conjunction commutes"].exhaustive,
    ) == (4, True)
    assert (
        results["a posterior is a probability"].cases,
        results["a posterior is a probability"].exhaustive,
    ) == (12, True)
    assert (
        results["doubling makes even numbers"].cases,
        results["doubling makes even numbers"].exhaustive,
    ) == (50, False)
    assert results["truth is a convex combination"].cases == 40
    assert results["posterior answer under joint conditioning"].numbers == "exact"
    assert results["the floating run agrees within rounding"].numbers == "float64"


def test_doc_comment_examples_name_their_subject(exact_models: ModuleReport) -> None:
    results = _results(exact_models)
    assert results["a quarter prior"].kind == "example"
    assert results["a quarter prior"].subject == "posterior"
    assert results["a quarter and three fifths"].subject == "truth"
    assert results["doubling three"].subject == ""


def test_an_exact_expectation_reports_both_exact_sides(
    exact_models: ModuleReport,
) -> None:
    expectation = _results(exact_models)[
        "posterior answer under joint conditioning"
    ].expectations[0]
    assert (expectation.left, expectation.relation, expectation.right) == (
        "1/4",
        "== (exactly)",
        "1/4",
    )
    assert expectation.passed


def test_data_families_are_enumerated_generated_and_shrunk(bits: ModuleReport) -> None:
    results = _results(bits)
    assert results["a two-bit word has two bits and one set"].status == "passed"
    assert results["set bits never outnumber bits"].status == "passed"
    assert results["set bits never outnumber bits"].cases == 60
    light = results["three steps return every light"]
    assert (light.status, light.cases, light.exhaustive) == ("passed", 3, True)
    short = results["every word is short"]
    assert short.status == "failed"
    assert short.counterexample == {
        "xs": "Push(false, Push(false, Push(false, Empty)))"
    }
    assert short.message.endswith("3 < 3 does not hold")


_REFUSALS = {
    "a wrong exact value fails": ("failed", "1/2 == (exactly) 1/3 does not hold"),
    "a wrong value outside the tolerance fails": ("failed", "does not hold"),
    "an equality of reals must say how": (
        "error",
        "an equality of reals states `exactly` or `within`",
    ),
    "exactly needs exact numbers": ("error", "`exactly` needs exact numbers"),
    "within needs floating numbers": ("error", "`within` states a floating tolerance"),
    "within qualifies an equality": ("error", "`within` qualifies an equality"),
    "an unknown option is refused": ("error", "unknown test option 'tolerance'"),
    "an exact run refuses a transcendental step": ("error", "sigmoid"),
    "a name must be bound": (
        "error",
        "'undefined_name' names no binding or constructor",
    ),
    "a rational is not an Int": ("error", "the rational 1/2 is passed as an Int"),
    "an expectation is a truth value": ("error", "an expectation is a truth value"),
    "an exhaustive check stays within its limit": (
        "error",
        "an exhaustive check has 16 assignments, more than the declared limit of 8",
    ),
    "doubling stays small": ("failed", "8 < 7 does not hold"),
}


@pytest.mark.parametrize(
    ("name", "outcome"), list(_REFUSALS.items()), ids=list(_REFUSALS)
)
def test_each_refusal_fails_or_errs_for_its_reason(
    failures: ModuleReport, name: str, outcome: tuple[str, str]
) -> None:
    result = _results(failures)[name]
    status, message = outcome
    assert result.status == status
    assert message in result.message


def test_the_failure_fixture_covers_every_refusal(failures: ModuleReport) -> None:
    assert set(_results(failures)) == set(_REFUSALS)


def test_a_failing_property_shrinks_to_its_minimal_counterexample(
    failures: ModuleReport,
) -> None:
    result = _results(failures)["doubling stays small"]
    assert result.counterexample == {"n": "4"}
    assert not result.exhaustive


def test_tests_are_not_statements_of_the_module() -> None:
    source = (FIXTURES / "exact_models.qvr").read_text()
    with_tests = parse(source)
    without_tests = parse(re.split(r"\ntest ", source, maxsplit=1)[0] + "\n")
    assert len(with_tests.statements) == len(without_tests.statements)
    assert len(with_tests.tests) == 9
    assert len(without_tests.tests) == 2
    checked = check_module(with_tests, "exact_models.qvr")
    bare = check_module(without_tests, "exact_models.qvr")
    assert checked.digest == bare.digest == code_digest(bare.checked)


def test_test_hashes_ignore_position_and_track_content() -> None:
    first = parse(
        'define one() : Int !{} =\n    return 1\n\ntest "t" =\n    expect one() == 1\n'
    )
    moved = parse(
        '\n\n\ndefine one() : Int !{} =\n    return 1\n\n\ntest "t" =\n    expect one() == 1\n'
    )
    changed = parse(
        'define one() : Int !{} =\n    return 1\n\ntest "t" =\n    expect one() == 2\n'
    )
    assert declaration_digest(first.tests[0]) == declaration_digest(moved.tests[0])
    assert declaration_digest(first.tests[0]) != declaration_digest(changed.tests[0])


def test_passes_are_cached_by_content_and_failures_never(tmp_path: Path) -> None:
    module = tmp_path / "cached.qvr"
    module.write_text(
        "define one() : Int !{} =\n    return 1\n\n"
        'test "one is one" =\n    expect one() == 1\n\n'
        'test "one is two" =\n    expect one() == 2\n'
    )
    cache = ResultCache(tmp_path / "cache")
    first = _results(run_module(module, cache))
    assert not first["one is one"].cached and first["one is two"].status == "failed"
    second = _results(run_module(module, cache))
    assert second["one is one"].cached and second["one is one"].status == "passed"
    assert not second["one is two"].cached
    module.write_text(module.read_text().replace("return 1", "return 3 - 2"))
    edited = _results(run_module(module, cache))
    assert not edited["one is one"].cached and edited["one is one"].status == "passed"
    module.write_text(
        module.read_text().replace(
            '"one is one" =\n    expect one() == 1',
            '"one is one" =\n    expect one() >= 1',
        )
    )
    retitled = _results(run_module(module, cache))
    assert not retitled["one is one"].cached


def test_a_pass_of_another_engine_is_run_again(tmp_path: Path) -> None:
    """The machine that runs a test decides it as much as its text does."""
    module = tmp_path / "cached.qvr"
    module.write_text(
        "define one() : Int !{} =\n    return 1\n\n"
        'test "one" =\n    expect one() == 1\n'
    )
    root = tmp_path / "cache"
    assert not _results(run_module(module, ResultCache(root)))["one"].cached
    assert _results(run_module(module, ResultCache(root)))["one"].cached
    other = ResultCache(root, engine="another engine")
    assert not _results(run_module(module, other))["one"].cached


def test_keywords_stay_names_outside_test_declarations() -> None:
    module = parse(
        "define test(expect : Real, exactly : Real) : Real !{} =\n"
        "    let within = expect * exactly\n"
        "    let property = within + 1.0\n"
        "    let forall <- test(property, within)\n"
        "    let example = forall - 1.0\n"
        "    return example\n"
    )
    assert module.tests == ()
    assert len(module.statements) == 1


def test_a_doc_comment_example_without_a_body_is_refused() -> None:
    with pytest.raises(ParseError, match="has no body"):
        parse('#! example "empty":\ndefine one() : Int !{} =\n    return 1\n')


def test_a_package_reports_every_module_and_its_counts(tmp_path: Path) -> None:
    package = tmp_path / "package"
    (package / "inner").mkdir(parents=True)
    (package / "a.qvr").write_text(
        'define one() : Int !{} =\n    return 1\n\ntest "a" =\n    expect one() == 1\n'
    )
    (package / "inner" / "b.qvr").write_text(
        'define two() : Int !{} =\n    return 2\n\ntest "b" =\n    expect two() == 3\n'
    )
    report = run_paths([package])
    data = report.to_data()
    modules = data["modules"]
    packages = data["packages"]
    assert isinstance(modules, list) and isinstance(packages, dict)
    assert [Path(module["path"]).name for module in modules] == [
        "a.qvr",
        "b.qvr",
    ]
    assert data["summary"] == {
        "passed": 1,
        "failed": 1,
        "error": 0,
        "cached": 0,
        "modules_failed": 0,
    }
    assert packages[str(package)]["failed"] == 1
    assert data["ok"] is False


def test_the_command_line_exit_status_and_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments = build_parser().parse_args(
        ["test", "--json", "--no-cache", str(FIXTURES / "exact_models.qvr")]
    )
    assert cli_test.main(arguments) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True and report["summary"]["passed"] == 9
    arguments = build_parser().parse_args(
        ["test", "--no-cache", "--match", "doubling", str(FIXTURES / "failures.qvr")]
    )
    assert cli_test.main(arguments) == 1
    output = capsys.readouterr().out
    assert "FAIL" in output and "n = 4" in output
    assert "0 passed (0 cached), 1 failed, 0 errors" in output


_FENCE = re.compile(r"^```qvr\n(.*?)^```", re.M | re.S)


_TEXT = re.compile(r"^```text\n(.*?)^```", re.M | re.S)


def test_the_reference_page_examples_run_as_documented(tmp_path: Path) -> None:
    """Every block with tests passes, except the shrinking example, whose
    failure is the one the page prints."""
    page = (REPOSITORY / "docs" / "reference" / "qvr" / "testing.md").read_text()
    blocks = [
        block
        for block in _FENCE.findall(page)
        if re.search(r"^(test|property|example) |^#! example", block, re.M)
    ]
    assert len(blocks) == 8
    failing: list[TestResult] = []
    for index, block in enumerate(blocks):
        module = tmp_path / f"block{index}.qvr"
        module.write_text(block)
        results = _results(run_module(module))
        assert results
        failing.extend(item for item in results.values() if item.status != "passed")
    assert [item.name for item in failing] == ["every word is short"]
    shown = next(text for text in _TEXT.findall(page) if "every word is short" in text)
    (result,) = failing
    assert f"[{result.cases} drawn cases]" in shown
    assert f"line {result.expectations[-1].line}: 3 < 3 does not hold" in shown
    assert f"xs = {result.counterexample['xs']}" in shown
    assert f"(shrunk in {result.shrinks} step" in shown


@pytest.mark.parametrize("fixture", ["exact_models.qvr", "bits.qvr", "failures.qvr"])
def test_emitting_a_module_keeps_its_tests_and_doc_examples(fixture: str) -> None:
    """Formatting a module (the language server re-emits it) loses no test."""
    original = parse((FIXTURES / fixture).read_text())
    emitted = module_to_source(original)
    again = parse(emitted)
    assert [declaration_digest(test) for test in again.tests] == [
        declaration_digest(test) for test in original.tests
    ]
    assert [test.subject for test in again.tests] == [
        test.subject for test in original.tests
    ]
    assert module_to_source(again) == emitted


def test_a_module_generator_draws_the_values_and_shrinking_stays_structural() -> None:
    results = _results(run_module(FIXTURES / "derived.qvr"))
    every = results["a generated word has every bit set"]
    assert (every.status, every.cases, every.exhaustive) == ("passed", 30, False)
    short = results["generated words stay short"]
    assert short.status == "failed"
    assert short.counterexample == {
        "xs": "Push(false, Push(false, Push(false, Push(false, Empty))))"
    }


_LITERATE_SUFFIX = ".qvrlit"


def _literate(path: Path) -> tuple[bytes, tuple[TestDecl, ...]]:
    """A toy literate format: indented lines are code, ``>>> `` lines a checked example."""
    lines = path.read_text().splitlines()
    code = "\n".join(line[4:] for line in lines if line.startswith("    ")) + "\n"
    checks = [line[4:] for line in lines if line.startswith(">>> ")]
    example = parse(
        'example "prose" =\n' + "".join(f"    {check}\n" for check in checks)
    )
    return code.encode("utf-8"), example.tests


def test_a_literate_format_contributes_its_examples(tmp_path: Path) -> None:
    if _LITERATE_SUFFIX not in runner._LOADERS:
        register_source_loader(_LITERATE_SUFFIX, _literate)
    with pytest.raises(ValueError, match="already registered"):
        register_source_loader(_LITERATE_SUFFIX, _literate)
    with pytest.raises(ValueError, match="already registered"):
        register_source_loader(".qvr", _literate)
    document = tmp_path / "notes.qvrlit"
    document.write_text(
        "Doubling is addition to itself.\n\n"
        "    define double(n : Int) : Int !{} =\n"
        "        return n + n\n\n"
        ">>> expect double(21) == 42\n"
    )
    report = run_paths([tmp_path])
    (module,) = report.modules
    assert [(item.kind, item.name, item.status) for item in module.results] == [
        ("example", "prose", "passed")
    ]


def test_the_compiler_never_reads_a_test_body() -> None:
    """A test calls computations with named arguments, which in code would be
    law calls; loading the module compiles its code alone."""
    program = loads((FIXTURES / "exact_models.qvr").read_text())
    assert program is not None


def test_long_integers_render_exactly_as_powers_of_ten() -> None:
    assert render(Fraction(-10) ** 300) == "1e300"
    assert render(-(Fraction(10) ** 300)) == "-1e300"
    assert render(Fraction(12345)) == "12345"
    assert render(Fraction(3, 7)) == "3/7"
    assert render(2**80) == str(2**80)


def test_a_define_leaving_its_score_row_open_errs_with_its_row(
    tmp_path: Path,
) -> None:
    """A test calling a define that scores is told which row is open."""
    path = tmp_path / "open_row.qvr"
    path.write_text(
        """instance score : Score

define scored(x : Real) : Real !{score} =
    perform score.add(weight(x))
    return x

test "a define with an open score row" [numbers=float64, seed=3] =
    expect scored(2.0) > 0.0
"""
    )
    opened = _results(run_module(path))["a define with an open score row"]
    assert opened.status == "error"
    assert opened.message == (
        "line 8, col 11: run of 'scored' failed: computation 'scored' requests "
        "Score.add on the instance 'score' of its row !{score : Score}, which it "
        "leaves to its caller, and a run of it alone has no handler there. Call "
        "it from a computation that handles the instance (`handle score with "
        "HANDLER in ...`)"
    )


@pytest.mark.parametrize(
    ("body", "line", "column", "name"),
    [
        ("define f(x : Int) : Int !{} =\n    let x = x + 1\n    return x\n", 2, 4, "x"),
        (
            "family Cursor : Type\n"
            "    constructor At : Int, Int -> Cursor\n\n"
            "define replay(words : Int, start : Int) : Int !{} =\n"
            "    let run <- read_word(At(words, start))\n"
            "    return run\n"
            "where\n"
            "    define read_word(cursor : Cursor) : Int !{} =\n"
            "        let At(words, start) = cursor\n"
            "        return words + start\n",
            9,
            15,
            "words",
        ),
    ],
)
def test_a_rebound_name_is_refused_at_its_binding(
    body: str, line: int, column: int, name: str
) -> None:
    """Rebinding a name in scope is a located diagnostic, not a kernel error."""
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(body)
    assert caught.value.code == "qiec-duplicate"
    assert (caught.value.line, caught.value.column) == (line, column)
    assert f"local already bound: {name!r}" in str(caught.value)


ONE_ENTRY = """object Tick : FinSet 1
object Total : Real 1

program cell(tick, total_prev) : Tick * Total -> Total
    let total = total_prev + 0.25
    return total

define run_all = scan(cell, init=t0)

program scanned() : Tick -> Total
    let t0 = 0.0
    let total <- apply run_all [t0]
    return total

define ticks() : Int[Fin 2] !{} =
    return for i : Fin 2. 0

test "a one-entry state compares as a tensor" [numbers=float64] =
    expect scanned(ticks()) == [0.5] within 1e-12

test "a tensor is no number" [numbers=float64] =
    expect scanned(ticks()) == 0.5 within 1e-12

test "nor in an ordering" [numbers=float64] =
    expect scanned(ticks()) <= 1.0

test "nor exactly" =
    expect [1, 2] == 3

test "an entry of it is a number" [numbers=float64] =
    let total = scanned(ticks())
    expect total[0] <= 1.0
    expect total[0] == 0.5 within 1e-12
    let grid = [[1, 2], [3, 4]]
    expect grid[1, 0] == 3

test "an entry outside it" =
    let pair = [1, 2]
    expect pair[2] == 3
"""


def test_a_tensor_compared_with_a_number_is_an_error_of_the_test(
    tmp_path: Path,
) -> None:
    # a scan whose state object is `Real 1` returns a tensor of one entry,
    # as a `Real 1` input is one; comparing it with a number is no
    # failure of the comparison but a mistake of the test, which names both
    module = tmp_path / "one_entry.qvr"
    module.write_text(ONE_ENTRY)
    results = _results(run_module(module))
    assert results["a one-entry state compares as a tensor"].status == "passed"
    mismatch = results["a tensor is no number"]
    assert mismatch.status == "error"
    assert (
        "`==` compares a tuple or tensor of 1 entry with a number" in mismatch.message
    )
    ordering = results["nor in an ordering"]
    assert ordering.status == "error"
    assert "`<=` applies to numbers, not a tuple or tensor of 1 entry" in (
        ordering.message
    )
    assert "a tuple or tensor of 2 entries with a number" in (
        results["nor exactly"].message
    )
    assert results["an entry of it is a number"].status == "passed"
    outside = results["an entry outside it"]
    assert outside.status == "error"
    assert "index 2 is outside a tuple or tensor of 2 entries" in outside.message
