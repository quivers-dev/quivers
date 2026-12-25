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
from quivers.testing.mutation import mutate_module
from quivers.testing.runner import ModuleReport, TestResult

LIBRARY = """export family Seq[A : Type] : Type
    constructor Empty : Seq[A]
    constructor More : A, Seq[A] -> Seq[A]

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


def test_the_left_side_of_a_comparison_is_typed_by_its_arguments(
    tmp_path: Path,
) -> None:
    result = _single(
        tmp_path,
        'test "a constructor first" =\n'
        "    expect Just(5) == transform(A=Int, B=Int, f=identity, m=Just(5))\n",
    )
    assert result.status == "passed", result.message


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


TALLY = """import lib.seqs as S

#! The number of elements of a sequence and one more.
#! example "an imported computation by its alias":
#!     expect bigger(xs=S.More(1, S.Empty)) == 2
export define bigger(xs : S.Seq[Int]) : Int !{} =
    let n <- S.size[Int](xs)
    return n + 1
"""


def test_a_doc_example_names_imported_declarations_through_its_imports(
    tmp_path: Path,
) -> None:
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "seqs.qvr").write_text(LIBRARY)
    (tmp_path / "tally.qvr").write_text(TALLY)
    results = _results(run_module(tmp_path / "tally.qvr"))
    example = results["an imported computation by its alias"]
    assert (example.kind, example.subject, example.status) == (
        "example",
        "bigger",
        "passed",
    ), example.message


def test_a_doc_example_refuses_a_name_its_module_does_not_import(
    tmp_path: Path,
) -> None:
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "seqs.qvr").write_text(LIBRARY)
    (tmp_path / "tally.qvr").write_text(
        TALLY.replace("S.More(1, S.Empty)", "T.More(1, T.Empty)")
    )
    results = _results(run_module(tmp_path / "tally.qvr"))
    example = results["an imported computation by its alias"]
    assert example.status == "error"
    assert "'T.Empty' names no binding or constructor" in example.message


def test_a_value_a_test_cannot_read_is_an_error_of_the_test(tmp_path: Path) -> None:
    result = _single(
        tmp_path,
        "define successor() : Int -> Int !{} =\n"
        "    return y -> y + 1\n\n"
        'test "a function" =\n'
        "    expect successor() == successor()\n",
    )
    assert result.status == "error"
    assert "'successor' returns a value a test cannot read" in result.message


@pytest.mark.parametrize(
    ("right", "status"),
    [("{x = 0, y = 0}", "passed"), ("{x = 0, y = 1}", "failed")],
)
def test_a_record_result_compares_field_by_field(
    tmp_path: Path, right: str, status: str
) -> None:
    result = _single(
        tmp_path,
        "record Point {x : Int, y : Int}\n\n"
        "define origin() : Point !{} =\n"
        "    return {x = 0, y = 0}\n\n"
        "define other() : Point !{} =\n"
        f"    return {right}\n\n"
        'test "a record" =\n'
        "    expect origin() == other()\n",
    )
    assert result.status == status, result.message


RULES = """export define threshold() : Int !{} =
    return 3
"""

CHECKS = """import lib.rules as R

define doubled() : Int !{} =
    let t <- R.threshold()
    return t * 2

test "the threshold" =
    expect doubled() == 6
"""


@pytest.fixture
def checked(tmp_path: Path) -> Path:
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "rules.qvr").write_text(RULES)
    (tmp_path / "checks.qvr").write_text(CHECKS)
    return tmp_path / "checks.qvr"


def test_mutation_changes_the_root_module_by_default(checked: Path) -> None:
    report = mutate_module(checked)
    assert report.ok, report.error
    assert report.mutants
    assert {mutant.file for mutant in report.mutants} == {str(checked)}
    assert {mutant.line for mutant in report.mutants} == {5}


def test_mutation_changes_the_imported_modules_it_names(checked: Path) -> None:
    report = mutate_module(checked, modules=("lib.rules",))
    assert report.ok, report.error
    library = checked.parent / "lib" / "rules.qvr"
    assert {mutant.file for mutant in report.mutants} == {str(library)}
    assert {mutant.line for mutant in report.mutants} == {2}
    assert all(mutant.status == "killed" for mutant in report.mutants)


def test_mutation_refuses_a_module_the_program_does_not_import(checked: Path) -> None:
    report = mutate_module(checked, modules=("lib.absent",))
    assert not report.mutants
    assert "module lib.absent is not in the program" in report.error


GENERIC = """import std.grammar.ccg as C
import std.semiring

object Word : FinSet 4

deduction signature English
    extends C.Application
    atoms NP

deduction Grammar[W = std.semiring.Counting] : Word -> Word [start=S, depth=4]
    extends English
    atoms kim, sleeps
    lexicon
        "Kim" : NP = kim
        "sleeps" : Bwd(S, NP) = sleeps

deduction Other[W = std.semiring.Counting] : Word -> Word [start=S, depth=4]
    extends C.Application
    atoms kim
    lexicon
        "Kim" : S = kim

define is_sentence(module D : Deduction extends English, item : D.Item) : Bool !{} =
    case item
        D.span(i, j, D.S) =>
            return true
        _ =>
            return false

"""


def test_a_test_applies_a_generic_computation_to_a_deduction(tmp_path: Path) -> None:
    """A computation over any deduction extending a signature is called in
    a test at a concrete deduction, as a declaration calls it: the call is
    specialized to the computation's instance at that deduction."""
    path = tmp_path / "generic.qvr"
    path.write_text(
        GENERIC + 'test "generic code reads the items of a grammar" =\n'
        "    expect is_sentence(Grammar, Grammar.span(0, 2, Grammar.S))\n"
        "    expect not is_sentence(Grammar, Grammar.span(0, 1, Grammar.NP))\n"
    )
    (result,) = _results(run_module(path)).values()
    assert result.status == "passed", result.message


def test_a_test_passes_a_generic_computation_only_a_fitting_deduction(
    tmp_path: Path,
) -> None:
    path = tmp_path / "generic.qvr"
    path.write_text(
        GENERIC + 'test "a deduction outside the signature" =\n'
        "    expect is_sentence(Other, Other.span(0, 1, Other.S))\n"
    )
    report = run_module(path)
    assert report.error is not None
    assert "English" in report.error


def test_static_arguments_in_brackets_instantiate_a_term(tmp_path: Path) -> None:
    # `f[S](...)` in a test term is the bracketed spelling of `f(A=S, ...)`,
    # for an imported or local computation and for a constructor, whose
    # bracketed statics state the type a comparison's left side needs
    result = _single(
        tmp_path,
        'test "bracketed statics" =\n'
        "    expect S.size[Int](More(1, More(2, Empty))) == 2\n"
        "    expect backwards[Int](More(1, More(2, Empty))) == More(2, More(1, Empty))\n"
        "    expect keep[Maybe[Int]](present, More(Nothing, More(Just(4), Empty))) == More(Just(4), Empty)\n"
        "    expect identity[Int * Bool]((1, true)) == (1, true)\n"
        "    expect Just[Int](5) == transform(A=Int, B=Int, f=identity, m=Just(5))\n"
        "    expect first[Maybe[Int]](More(Just[Int](3), Empty)) == Just(Just(3))\n",
    )
    assert result.status == "passed", result.message


@pytest.mark.parametrize(
    ("term", "message"),
    [
        ("identity[Int, Bool](1) == 1", "identity' takes 1 static argument(s), got 2"),
        (
            "transform(A=Int, B=Int, f=identity, m=Just[Bool](true)) == Nothing",
            "is given as Bool but inferred as Int from the expected type",
        ),
        ("Just[Int, Int](5) == Just(5)", "Just' takes 1 static argument(s), got 2"),
        ("below[Int](1, 2)", "below' takes 0 static argument(s), got 1"),
    ],
)
def test_bracketed_static_arguments_are_checked(
    tmp_path: Path, term: str, message: str
) -> None:
    result = _single(tmp_path, f'test "bracketed statics" =\n    expect {term}\n')
    assert result.status == "error"
    assert message in result.message


def test_a_doc_example_resolves_names_in_bracketed_static_arguments(
    tmp_path: Path,
) -> None:
    # an example is resolved outside the module system, in the scope of
    # the module it documents, so a qualified type or constructor among
    # bracketed static arguments reaches its flat name as a call's does
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "seqs.qvr").write_text(LIBRARY)
    path = tmp_path / "client.qvr"
    path.write_text(
        "import lib.seqs as S\n"
        "\n"
        "#! The elements that are present.\n"
        '#! example "bracketed statics through an import":\n'
        "#!     expect only_present[Int](S.More(S.Nothing, S.More(S.Just[Int](4), S.Empty))) == S.More(S.Just(4), S.Empty)\n"
        "#!     expect S.backwards[S.Maybe[Int]](S.More(S.Nothing, S.Empty)) == S.More(S.Nothing, S.Empty)\n"
        "export define only_present[A : Type](xs : S.Seq[S.Maybe[A]]) : S.Seq[S.Maybe[A]] !{} =\n"
        "    let kept <- S.keep[S.Maybe[A]](S.present, xs)\n"
        "    return kept\n"
    )
    (result,) = _results(run_module(path)).values()
    assert (result.kind, result.status) == ("example", "passed"), result.message


INDEXED = """index Ty = Entity | Truth | Arrow(Ty, Ty)

family Reading(t : Ty) : Type
    constructor Read[a : Ty] : Int -> Reading(a)

define code[a : Ty](r : Reading(a)) : Int !{} =
    let Read(n) = r
    return n

define lift[a : Ty, b : Ty](r : Reading(a)) : Reading(Arrow(a, b)) !{} =
    let Read(n) = r
    return Read(n + 1)

"""


def test_a_constructor_solves_its_own_static_binders_as_the_checker_does(
    tmp_path: Path,
) -> None:
    # `Read` has a binder of its own, which the type it is passed at, or a
    # bracketed argument, determines
    path = tmp_path / "indexed.qvr"
    path.write_text(
        INDEXED + 'test "constructor-local statics" =\n'
        "    expect code[Entity](Read(3)) == 3\n"
        "    expect code(a=Truth, r=Read(4)) == 4\n"
        "    expect code[Arrow(Entity, Truth)](lift[Entity, Truth](Read[Entity](5))) == 6\n"
        "    expect lift[Entity, Truth](Read(1)) == Read[Arrow(Entity, Truth)](2)\n"
    )
    (result,) = _results(run_module(path)).values()
    assert result.status == "passed", result.message


@pytest.mark.parametrize(
    ("term", "message"),
    [
        (
            "code[Entity](Read[Truth](3)) == 3",
            "is given as Truth but inferred as Entity from the expected type",
        ),
        ("Read(3) == Read(3)", "cannot infer static argument 'a' of constructor"),
    ],
)
def test_a_constructor_static_binder_is_checked(
    tmp_path: Path, term: str, message: str
) -> None:
    path = tmp_path / "indexed.qvr"
    path.write_text(INDEXED + f'test "refused" =\n    expect {term}\n')
    (result,) = _results(run_module(path)).values()
    assert result.status == "error"
    assert message in result.message
