"""Tests of modules that import others, and test terms over library code.

A module is tested as it runs: its module graph is interpreted into one
flat program, so a test names imported declarations through its imports.
A test term passes a computation or a constructor where a function is
expected, reads the right side of a comparison at the left side's type, and
writes a family applied to type arguments as a static argument.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.testing import run_module
from quivers.testing.runner import ModuleReport, TestResult

LIBRARY = """export family Seq[A : Type] : Type
    constructor Empty : Seq[A]
    constructor More : A * Seq[A] -> Seq[A]

export family Maybe[A : Type] : Type
    constructor Nothing : Maybe[A]
    constructor Just : A -> Maybe[A]

#! The number of elements.
#! example "two elements":
#!     expect size(A=Int, xs=More(1, More(2, Empty))) == 2
export define size[A : Type](xs : Seq[A]) : Int !{} =
    case xs
        Empty =>
            return 0
        More(_, rest) =>
            let n <- size[A](rest)
            return n + 1

#! The elements in the opposite order.
export define backwards[A : Type](xs : Seq[A]) : Seq[A] !{} =
    let done <- onto(xs, Empty)
    return done
where
    define onto(rest : Seq[A], acc : Seq[A]) : Seq[A] !{} =
        case rest
            Empty =>
                return acc
            More(x, more) =>
                let r <- onto(more, More(x, acc))
                return r

export define keep[A : Type](wanted : A -> Bool !{| rho}, xs : Seq[A]) : Seq[A] !{| rho} =
    case xs
        Empty =>
            return Empty
        More(x, rest) =>
            let kept <- wanted(x)
            let tail <- keep[A](wanted, rest)
            if kept then
                return More(x, tail)
            else
                return tail

export define first[A : Type](xs : Seq[A]) : Maybe[A] !{} =
    case xs
        Empty =>
            return Nothing
        More(x, _) =>
            return Just(x)

export define present[A : Type](m : Maybe[A]) : Bool !{} =
    case m
        Nothing =>
            return false
        Just(_) =>
            return true

export define transform[A : Type, B : Type](f : A -> B !{| rho}, m : Maybe[A]) : Maybe[B] !{| rho} =
    case m
        Nothing =>
            return Nothing
        Just(x) =>
            let y <- f(x)
            return Just(y)

export define identity[A : Type](x : A) : A !{} =
    return x

export define constant_fn[A : Type, B : Type](x : A) : B -> A !{} =
    return y -> x

export define below(a : Int, b : Int) : Bool !{} =
    return a < b

export define smallest_first(pairs : Seq[Int * Int]) : Seq[Int * Int] !{} =
    case pairs
        Empty =>
            return Empty
        More(p, rest) =>
            let ordered <- below(p[0], p[1])
            let tail <- smallest_first(rest)
            if ordered then
                return More(p, tail)
            else
                return More((p[1], p[0]), tail)
"""

CLIENT = """import lib.seqs as S
open S

define ascending(xs : Seq[Int]) : Seq[Int] !{} =
    let kept <- keep[Int](positive, xs)
    return kept
where
    define positive(x : Int) : Bool !{} =
        return x > 0

define present_only(xs : Seq[Maybe[Int]]) : Seq[Maybe[Int]] !{} =
    let kept <- keep[Maybe[Int]](present, xs)
    return kept

define last_first(xs : Seq[Int]) : Maybe[Int] !{} =
    let reversed <- S.backwards[Int](xs)
    let found <- first[Int](reversed)
    return found

test "imported declarations by their imports" =
    expect S.size(A=Int, xs=More(1, More(2, More(3, Empty)))) == 3
    expect size(A=Int, xs=Empty) == 0
    expect last_first(More(1, More(2, Empty))) == Just(2)

test "a local definition of an imported module" =
    expect backwards(A=Int, xs=More(1, More(2, Empty))) == More(2, More(1, Empty))
    expect ascending(More(-1, More(2, Empty))) == More(2, Empty)

test "an imported computation as a function value" =
    expect present_only(More(Nothing, More(Just(1), Empty))) == More(Just(1), Empty)

test "computations and constructors as functions" =
    expect keep(A=Maybe[Int], wanted=present, xs=More(Nothing, More(Just(4), Empty))) == More(Just(4), Empty)
    expect transform(A=Int, B=Int, f=identity, m=Just(5)) == Just(5)
    expect transform(A=Int, B=Maybe[Int], f=Just, m=Just(5)) == Just(Just(5))
    expect transform(A=Int, B=Int, f=identity, m=Nothing) == Nothing

test "a call that returns a function, and product statics" =
    expect transform(A=Int, B=Int, f=constant_fn(A=Int, B=Int, x=9), m=Just(1)) == Just(9)
    expect identity(A=Int * Bool, x=(1, true)) == (1, true)

test "numbers inside tuples inside data values" =
    expect smallest_first(More((3, 1), More((1, 2), Empty))) == More((1, 3), More((1, 2), Empty))
"""


def _results(report: ModuleReport) -> dict[str, TestResult]:
    assert not report.error, report.error
    return {result.name: result for result in report.results}


@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("package")
    (root / "lib").mkdir()
    (root / "lib" / "seqs.qvr").write_text(LIBRARY)
    (root / "client.qvr").write_text(CLIENT)
    return root


def test_a_module_that_imports_runs_its_tests_against_the_flat_program(
    package: Path,
) -> None:
    results = _results(run_module(package / "client.qvr"))
    assert {name: result.status for name, result in results.items()} == {
        "imported declarations by their imports": "passed",
        "a local definition of an imported module": "passed",
        "an imported computation as a function value": "passed",
        "computations and constructors as functions": "passed",
        "a call that returns a function, and product statics": "passed",
        "numbers inside tuples inside data values": "passed",
    }


def test_an_exported_declaration_runs_its_doc_examples(package: Path) -> None:
    results = _results(run_module(package / "lib" / "seqs.qvr"))
    example = results["two elements"]
    assert (example.kind, example.subject, example.status) == (
        "example",
        "size",
        "passed",
    )


def _single(tmp_path: Path, source: str) -> TestResult:
    (tmp_path / "lib").mkdir(exist_ok=True)
    (tmp_path / "lib" / "seqs.qvr").write_text(LIBRARY)
    path = tmp_path / "suite.qvr"
    path.write_text("import lib.seqs as S\nopen S\n\n" + source)
    (result,) = _results(run_module(path)).values()
    return result


def test_a_function_argument_must_name_a_function(tmp_path: Path) -> None:
    result = _single(
        tmp_path,
        'test "a number is no function" =\n'
        "    expect transform(A=Int, B=Int, f=3, m=Nothing) == Nothing\n",
    )
    assert result.status == "error"
    assert "a function argument names a computation or a constructor" in result.message


def test_a_function_argument_must_have_the_parameter_type(tmp_path: Path) -> None:
    result = _single(
        tmp_path,
        'test "a predicate where a transformation goes" =\n'
        "    expect transform(A=Int, B=Int, f=below, m=Nothing) == Nothing\n",
    )
    assert result.status == "error"
    assert "computation 'lib.seqs:below' is not a function of type" in result.message


def test_a_constructor_argument_must_build_the_result_type(tmp_path: Path) -> None:
    result = _single(
        tmp_path,
        'test "a constructor of the wrong fields" =\n'
        "    expect transform(A=Int, B=Seq[Int], f=More, m=Nothing) == Nothing\n",
    )
    assert result.status == "error"
    assert "constructor 'lib.seqs:More' is not a function of type" in result.message


def test_a_polymorphic_function_needs_the_type_to_fix_its_statics(
    tmp_path: Path,
) -> None:
    result = _single(
        tmp_path,
        'test "identity at two types" =\n'
        "    expect transform(A=Int, B=Bool, f=identity, m=Nothing) == Nothing\n",
    )
    assert result.status == "error"
    assert "is not a function of type" in result.message


def test_the_right_side_of_a_comparison_needs_a_typed_left_side(
    tmp_path: Path,
) -> None:
    result = _single(
        tmp_path,
        'test "a constructor first" =\n'
        "    expect Just(5) == transform(A=Int, B=Int, f=identity, m=Just(5))\n",
    )
    assert result.status == "error"
    assert "needs the type it is passed at" in result.message


def test_a_returned_function_must_have_the_parameter_type(tmp_path: Path) -> None:
    result = _single(
        tmp_path,
        'test "a function of the wrong result" =\n'
        "    expect transform(A=Int, B=Int, f=constant_fn(A=Bool, B=Int, x=true), m=Nothing) == Nothing\n",
    )
    assert result.status == "error"
    assert (
        "'lib.seqs:constant_fn' returns a function of type Int -> Bool, where one "
        "of type Int -> Int" in result.message
    )
