"""QIEC patterns: what coverage rejects, what matching means, and what it costs.

Every pattern form is checked three ways. A complete match is accepted; the
same match with one branch removed is rejected as non-exhaustive, naming a
value no branch matches; and the same match with a branch repeated is
rejected as redundant, naming the repeated branch's line. Matching itself
is checked on the reference machine against first-match semantics written
out by hand, and the compiled decision trees are held to a pinned size.
"""

from __future__ import annotations

import re

import pytest
import torch

from quivers.dsl import parse
from quivers.dsl.patterns.coverage import Clause, check_coverage
from quivers.dsl.patterns.decision import (
    Leaf,
    Switch,
    compile_match,
    leaf_counts,
    lowered_size,
)
from quivers.dsl.patterns.resolution import RAlternative, RWildcard, ResolvedPattern
from quivers.dsl.patterns.structures import (
    Alternative,
    FiniteStructure,
    tuple_alternative,
)
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec import QiecModule, run_named, validate_module
from quivers.qiec.elimination import eliminate, is_first_order
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.coverage import IndexEquation
from quivers.qiec.identifiers import TypeId
from quivers.qiec.terms import Bind, Case, Computation, If, LiteralValue, Return
from quivers.qiec.types import (
    TypeApplication,
    TypeConstructorRef,
    TypeExpr,
    product_type,
)


DECLARATIONS = """\
index Nat = Z | S(Nat)

family Vec[A : Type](n : Nat) : Type
    constructor Nil : Vec[A](Z)
    constructor Cons[m : Nat] : A, Vec[A](m) -> Vec[A](S(m))

family Color : Type
    constructor Red : Color
    constructor Green : Color
    constructor Blue : Color

family Term : Type
    constructor Var : Int -> Term
    constructor Const : String -> Term
    constructor Lam : Term -> Term
    constructor App : Term, Term -> Term

pattern Redex(body, arg) = App(Lam(body), arg)
"""


def _module(body: str) -> QiecModule:
    """Lower declarations and a body, validating the result.

    Parameters
    ----------
    body : str
        Computations written after the shared declarations.

    Returns
    -------
    QiecModule
        The checked module.
    """
    module = lower_qvr_to_qiec(
        parse(DECLARATIONS + "\n" + body), module_name="patterns", file_path="p.qvr"
    )
    validate_module(module)
    return module


def _refusal(body: str) -> QiecDiagnosticError:
    """The diagnostic a body is refused with.

    Parameters
    ----------
    body : str
        Computations written after the shared declarations.

    Returns
    -------
    QiecDiagnosticError
        The refusal.
    """
    with pytest.raises(QiecDiagnosticError) as caught:
        _module(body)
    return caught.value


def _line_of(body: str, needle: str) -> int:
    """The line a text first occurs on, counted in the whole source.

    Parameters
    ----------
    body : str
        The body written after the declarations.
    needle : str
        The text.

    Returns
    -------
    int
        Its 1-based line.
    """
    offset = DECLARATIONS.count("\n") + 1
    for number, line in enumerate(body.splitlines(), start=1):
        if needle in line:
            return offset + number
    raise AssertionError(f"{needle!r} not in body")


# ---------------------------------------------------------------------------
# Coverage: one complete match per form, its missing case, its repetition.
# ---------------------------------------------------------------------------


class CoverageCase:
    """A complete match, the branch whose removal it misses, and a witness.

    Parameters
    ----------
    complete : str
        A body whose match covers its scrutinee's type.
    dropped : str
        One branch of it (head line and body), removed to make it partial.
    witness : str
        The value the partial match must report as unmatched.
    repeated : str
        One branch of it, written a second time after the last branch.
    """

    def __init__(self, complete: str, dropped: str, witness: str, repeated: str):
        self.complete = complete
        self.dropped = dropped
        self.witness = witness
        self.repeated = repeated


_COVERAGE = {
    "wildcard": CoverageCase(
        complete="""\
define f(c : Color) : Int !{} =
    case c
        Red =>
            return 1
        _ =>
            return 0
""",
        dropped="        _ =>\n            return 0\n",
        witness="Green",
        repeated="        Red =>\n            return 1\n",
    ),
    "variable": CoverageCase(
        complete="""\
define f(c : Color) : Int !{} =
    case c
        Blue =>
            return 1
        other =>
            return 0
""",
        dropped="        other =>\n            return 0\n",
        witness="Red",
        repeated="        Blue =>\n            return 1\n",
    ),
    "nested-constructor": CoverageCase(
        complete="""\
define f(t : Term) : Int !{} =
    case t
        App(Lam(b), a) =>
            return 1
        App(Var(_), a) =>
            return 2
        App(_, a) =>
            return 3
        Var(_) | Const(_) | Lam(_) =>
            return 0
""",
        dropped="        App(_, a) =>\n            return 3\n",
        witness="App(Const(_), _)",
        repeated="        App(Var(_), a) =>\n            return 2\n",
    ),
    "int-literal": CoverageCase(
        complete="""\
define f(n : Int) : Int !{} =
    case n
        0 =>
            return 10
        -1 =>
            return 11
        _ =>
            return 12
""",
        dropped="        _ =>\n            return 12\n",
        witness="_ (not -1, 0)",
        repeated="        0 =>\n            return 10\n",
    ),
    "string-literal": CoverageCase(
        complete="""\
define f(s : String) : Int !{} =
    case s
        "a" =>
            return 1
        "b" =>
            return 2
        _ =>
            return 0
""",
        dropped="        _ =>\n            return 0\n",
        witness="_ (not 'a', 'b')",
        repeated='        "b" =>\n            return 2\n',
    ),
    "bool-tuple": CoverageCase(
        complete="""\
define f(x : Bool, y : Bool) : Int !{} =
    case (x, y)
        (true, true) =>
            return 3
        (true, false) =>
            return 2
        (false, _) =>
            return 0
""",
        dropped="        (false, _) =>\n            return 0\n",
        witness="(false, _)",
        repeated="        (true, true) =>\n            return 3\n",
    ),
    "tuple": CoverageCase(
        complete="""\
define f(c : Color, n : Int) : Int !{} =
    case (c, n)
        (Red, k) =>
            return k
        (Green, _) =>
            return 1
        (Blue, _) =>
            return 2
""",
        dropped="        (Blue, _) =>\n            return 2\n",
        witness="(Blue, _)",
        repeated="        (Green, _) =>\n            return 1\n",
    ),
    "or-pattern": CoverageCase(
        complete="""\
define f(c : Color) : Int !{} =
    case c
        Red | Green =>
            return 1
        Blue =>
            return 2
""",
        dropped="        Blue =>\n            return 2\n",
        witness="Blue",
        repeated="        Blue =>\n            return 2\n",
    ),
    "as-pattern": CoverageCase(
        complete="""\
define f(t : Term) : Int !{} =
    case t
        App(g, a) as whole =>
            return 1
        Var(_) as v =>
            return 2
        _ =>
            return 0
""",
        dropped="        _ =>\n            return 0\n",
        witness="Const(_)",
        repeated="        Var(_) as v =>\n            return 2\n",
    ),
    "guard": CoverageCase(
        complete="""\
define f(t : Term) : Int !{} =
    case t
        Var(n) if n > 0 =>
            return 1
        Var(_) =>
            return 2
        Const(_) | Lam(_) | App(_, _) =>
            return 0
""",
        dropped="        Var(_) =>\n            return 2\n",
        witness="Var(_)",
        repeated="        Var(_) =>\n            return 2\n",
    ),
    "synonym": CoverageCase(
        complete="""\
define f(t : Term) : Int !{} =
    case t
        Redex(b, a) =>
            return 1
        App(Var(_) | Const(_) | App(_, _), _) =>
            return 2
        Var(_) | Const(_) | Lam(_) =>
            return 0
""",
        dropped="        App(Var(_) | Const(_) | App(_, _), _) =>\n            return 2\n",
        witness="App(Var(_), _)",
        repeated="        Redex(b, a) =>\n            return 1\n",
    ),
    "indexed-family": CoverageCase(
        complete="""\
define f[A : Type, n : Nat](xs : Vec[A](n)) : Int !{} =
    case xs
        Nil =>
            return 0
        Cons(_, Nil) =>
            return 1
        Cons(_, Cons(_, _)) =>
            return 2
""",
        dropped="        Cons(_, Nil) =>\n            return 1\n",
        witness="Cons(_, Nil)",
        repeated="        Nil =>\n            return 0\n",
    ),
}


@pytest.mark.parametrize("form", sorted(_COVERAGE))
def test_a_complete_match_is_accepted(form: str) -> None:
    _module(_COVERAGE[form].complete)


@pytest.mark.parametrize("form", sorted(_COVERAGE))
def test_removing_a_branch_is_reported_with_a_witness(form: str) -> None:
    case = _COVERAGE[form]
    assert case.dropped in case.complete
    error = _refusal(case.complete.replace(case.dropped, ""))
    assert error.code == "qiec-coverage"
    assert "not exhaustive" in str(error)
    reported = re.search(r"no branch matches (.*); add", str(error))
    assert reported is not None, str(error)
    assert case.witness in reported.group(1).split(", ") or case.witness == (
        reported.group(1)
    ), str(error)


@pytest.mark.parametrize("form", sorted(_COVERAGE))
def test_repeating_a_branch_is_reported_as_redundant(form: str) -> None:
    case = _COVERAGE[form]
    assert case.repeated in case.complete
    body = case.complete + case.repeated
    error = _refusal(body)
    assert error.code == "qiec-redundant"
    assert error.line == DECLARATIONS.count("\n") + 1 + body.count("\n") - 1


def test_a_branch_the_scrutinees_indices_rule_out_is_unreachable() -> None:
    body = """\
define head[A : Type, n : Nat](xs : Vec[A](S(n))) : A !{} =
    case xs
        Cons(x, _) =>
            return x
        Nil =>
            return x
"""
    error = _refusal(body)
    assert error.code == "qiec-unreachable"
    assert error.line == _line_of(body, "Nil =>")


def test_the_scrutinees_indices_excuse_a_missing_constructor() -> None:
    module = _module(
        """\
define head[A : Type, n : Nat](xs : Vec[A](S(n))) : A !{} =
    case xs
        Cons(x, _) =>
            return x
"""
    )
    (case,) = (item.body for item in module.computations if item.name == "head")
    assert isinstance(case, Case)
    assert len(case.branches) == 1


def test_a_redundant_or_alternative_is_reported_at_the_alternative() -> None:
    body = """\
define f(c : Color) : Int !{} =
    case c
        Red | Green | Red =>
            return 1
        Blue =>
            return 2
"""
    error = _refusal(body)
    assert error.code == "qiec-redundant"
    assert "alternative" in str(error)
    assert error.line == _line_of(body, "Red | Green | Red")


def test_a_misspelled_constructor_binds_and_makes_the_rest_redundant() -> None:
    body = """\
define f(c : Color) : Int !{} =
    case c
        Gren =>
            return 1
        Blue =>
            return 2
"""
    error = _refusal(body)
    assert error.code == "qiec-redundant"
    assert error.line == _line_of(body, "Blue =>")


def test_a_let_pattern_must_match_every_value() -> None:
    error = _refusal(
        """\
define f[n : Nat](xs : Vec[Real](n)) : Real !{} =
    let Cons(x, _) = xs
    return x
"""
    )
    assert error.code == "qiec-coverage"
    assert "misses Nil" in str(error)


# ---------------------------------------------------------------------------
# Resolution: what a pattern may say about its type.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            "define f(c : Color) : Int !{} =\n    case c\n        Var(n) =>\n"
            "            return n\n        _ =>\n            return 0\n",
            "constructor 'Var' does not belong to 'Color'",
        ),
        (
            "define f(t : Term) : Int !{} =\n    case t\n        Var(a, b) =>\n"
            "            return a\n        _ =>\n            return 0\n",
            "branch 'Var' binds 2 fields; expected 1",
        ),
        (
            'define f(n : Int) : Int !{} =\n    case n\n        "one" =>\n'
            "            return 1\n        _ =>\n            return 0\n",
            "the literal pattern cannot match a value of type Int",
        ),
        (
            "define f(x : Real) : Int !{} =\n    case x\n        1.5 =>\n"
            "            return 1\n        _ =>\n            return 0\n",
            "a real literal is not a pattern",
        ),
        (
            "define f(t : Term) : Int !{} =\n    case t\n        App(Var(x), Const(x)) =>\n"
            "            return 1\n        _ =>\n            return 0\n",
            "duplicate case branch field 'x'",
        ),
        (
            "define f(t : Term) : Int !{} =\n    case t\n        Var(x) | Const(y) =>\n"
            "            return 1\n        _ =>\n            return 0\n",
            "bind different names",
        ),
        (
            "define f(t : Term) : Int !{} =\n    case t\n        Var(x) | Const(x) =>\n"
            "            return 1\n        _ =>\n            return 0\n",
            "bind 'x' at Int and String",
        ),
        (
            "define f(t : Term) : Int !{} =\n    case t\n        Lam(x. b) =>\n"
            "            return 1\n        _ =>\n            return 0\n",
            "binds 0 variable(s)",
        ),
        (
            "define f(t : Term) : Int !{} =\n    case t\n        Redex(b) =>\n"
            "            return 1\n        _ =>\n            return 0\n",
            "pattern synonym 'Redex' takes 2 sub-pattern(s), got 1",
        ),
        (
            "define f(t : Term) : Int !{} =\n    case t\n        Var(n) if n =>\n"
            "            return 1\n        _ =>\n            return 0\n",
            "a guard has type Int; it must be Bool",
        ),
        (
            "define f(c : Color) : Int !{} =\n    case (c, c)\n        (Red, Green, Blue) =>\n"
            "            return 1\n        _ =>\n            return 0\n",
            "a tuple pattern of 3 components cannot match",
        ),
    ],
)
def test_ill_formed_patterns_are_refused_where_written(body: str, message: str) -> None:
    error = _refusal(body)
    assert message in str(error), str(error)
    assert error.line == DECLARATIONS.count("\n") + 4


def test_a_synonym_defined_in_terms_of_itself_is_refused() -> None:
    with pytest.raises(QiecDiagnosticError, match="defined in terms of itself"):
        lower_qvr_to_qiec(
            parse(
                DECLARATIONS
                + "\npattern Loop(x) = Lam(Loop(x))\n\n"
                + "define f(t : Term) : Int !{} =\n    case t\n        Loop(b) =>\n"
                + "            return 1\n        _ =>\n            return 0\n"
            ),
            module_name="patterns",
            file_path="p.qvr",
        )


def test_a_synonym_that_never_uses_a_parameter_is_refused() -> None:
    with pytest.raises(QiecDiagnosticError, match="never uses its parameter 'y'"):
        lower_qvr_to_qiec(
            parse(
                DECLARATIONS
                + "\npattern Unused(x, y) = Lam(x)\n\n"
                + "define f(t : Term) : Int !{} =\n    case t\n        Unused(b, c) =>\n"
                + "            return 1\n        _ =>\n            return 0\n"
            ),
            module_name="patterns",
            file_path="p.qvr",
        )


def test_a_synonym_that_is_not_an_expression_cannot_build_a_value() -> None:
    error = _refusal(
        """\
pattern Applied(f) = App(f, _)

define build(t : Term) : Term !{} =
    return Applied(t)
"""
    )
    assert "contains a wildcard" in str(error)


# ---------------------------------------------------------------------------
# Meaning: first-match semantics on the reference machine.
# ---------------------------------------------------------------------------


_SEMANTICS = """\
define classify(t : Term, k : Int) : Int !{} =
    case t
        App(Lam(body), Var(n)) if n > k =>
            return 1
        Redex(b, a) =>
            return 6
        App(Var(_), _) =>
            return 2
        Const(name) =>
            case name
                "c" =>
                    return 3
                "d" =>
                    return 4
                _ =>
                    return 5
        Var(0) as zero =>
            return 7
        _ =>
            return 0

define classify_nested(t : Term, k : Int) : Int !{} =
    case t motive => Int
        App(f, a) =>
            case f motive => Int
                Lam(body) =>
                    case a motive => Int
                        Var(n) =>
                            if n > k then
                                return 1
                            else
                                return 6
                        Const(s) =>
                            return 6
                        Lam(x) =>
                            return 6
                        App(p, q) =>
                            return 6
                Var(i) =>
                    return 2
                Const(s) =>
                    return 0
                App(p, q) =>
                    return 0
        Const(name) =>
            if name == "c" then
                return 3
            else
                if name == "d" then
                    return 4
                else
                    return 5
        Var(i) =>
            if i == 0 then
                return 7
            else
                return 0
        Lam(b) =>
            return 0

define both(t : Term, k : Int) : Int * Int !{} =
    let x <- classify(t, k)
    let y <- classify_nested(t, k)
    return (x, y)
"""

_TERMS = (
    "App(Lam(Var(0)), Var(5))",
    "App(Lam(Var(0)), Var(1))",
    'App(Lam(Const("x")), Const("y"))',
    "App(Var(3), Lam(Var(0)))",
    'App(Const("x"), Var(9))',
    "App(App(Var(0), Var(1)), Var(2))",
    'Const("c")',
    'Const("d")',
    'Const("e")',
    "Var(0)",
    "Var(4)",
    "Lam(Var(1))",
)


@pytest.mark.parametrize("term", _TERMS)
@pytest.mark.parametrize("k", (2, 7))
def test_nested_patterns_agree_with_their_nested_case_encoding(
    term: str, k: int
) -> None:
    module = _module(
        _SEMANTICS
        + "\ndefine probe(k : Int) : Int * Int !{} =\n"
        + f"    let r <- both({term}, k)\n    return r\n"
    )
    result = run_named(module, "probe", (torch.tensor(k),)).value
    assert isinstance(result, tuple)
    assert int(result[0]) == int(result[1])


def test_first_match_semantics_on_the_reference_machine() -> None:
    module = _module(
        _SEMANTICS
        + "\ndefine probe(k : Int) : Int !{} =\n"
        + "    let a <- classify(App(Lam(Var(0)), Var(5)), k)\n"
        + "    let b <- classify(App(Lam(Var(0)), Var(1)), k)\n"
        + '    let c <- classify(Const("d"), k)\n'
        + "    let d <- classify(Var(0), k)\n"
        + "    let e <- classify(Lam(Var(0)), k)\n"
        + "    return a * 10000 + b * 1000 + c * 100 + d * 10 + e\n"
    )
    assert int(run_named(module, "probe", (torch.tensor(2),)).value) == 16470


def test_or_and_as_patterns_bind_the_matched_values() -> None:
    module = _module(
        """\
define pick(t : Term) : Term !{} =
    case t
        App(Var(_) | Const(_), a) as whole =>
            return a
        App(f, _) =>
            return f
        other =>
            return other

define probe(n : Int) : Term !{} =
    let r <- pick(App(Const("x"), Var(n)))
    return r
"""
    )
    value = run_named(module, "probe", (torch.tensor(4),)).value
    assert isinstance(value, RuntimeConstructor)
    assert int(value.fields[0]) == 4


def test_destructuring_lets_bind_components() -> None:
    module = _module(
        """\
define split(p : Real * Real, w : Vec[Real](S(Z))) : Real * Real !{} =
    let ((a, b), Cons(c, _)) = (p, w)
    return (b + c, a)

define probe(x : Real, y : Real) : Real * Real !{} =
    let r <- split((x, y), Cons(100.0, Nil))
    let (u, v) <- split((y, x), Cons(1000.0, Nil))
    return (u + r[0], v + r[1])
"""
    )
    value = run_named(
        module,
        "probe",
        (
            torch.tensor(1.0, dtype=torch.float64),
            torch.tensor(10.0, dtype=torch.float64),
        ),
    ).value
    assert isinstance(value, tuple)
    assert (float(value[0]), float(value[1])) == (1111.0, 11.0)


def test_nested_indices_are_refined_by_an_enclosing_match() -> None:
    """A tail's indices are read under the equations its match established.

    Matching ``Cons[k]`` on ``Vec(S(S(Z)))`` establishes ``S(S(Z)) = S(k)``,
    so the tail ``Vec(k)`` is ``Vec(S(Z))`` and ``Nil`` is not demanded
    there, at any depth.
    """
    module = _module(
        """\
define second(xs : Vec[Real](S(S(Z)))) : Real !{} =
    let Cons(_, Cons(b, _)) = xs
    return b

define both(xs : Vec[Real](S(S(Z)))) : Real !{} =
    case xs
        Cons(a, Cons(b, Nil)) =>
            return a - b

define probe(p : Real, q : Real) : Real !{} =
    let r <- second(Cons(p, Cons(q, Nil)))
    let s <- both(Cons(p, Cons(q, Nil)))
    return r * 100.0 + s
"""
    )
    value = run_named(
        module,
        "probe",
        (
            torch.tensor(5.0, dtype=torch.float64),
            torch.tensor(2.0, dtype=torch.float64),
        ),
    ).value
    assert float(value) == 203.0


def test_a_missing_case_under_refined_indices_is_still_reported() -> None:
    error = _refusal(
        """\
define second[n : Nat](xs : Vec[Real](S(n))) : Real !{} =
    case xs
        Cons(_, Cons(b, _)) =>
            return b
"""
    )
    assert error.code == "qiec-coverage"
    assert "no branch matches Cons(_, Nil)" in str(error)


def test_a_branch_whose_index_equations_contradict_is_unreachable() -> None:
    body = """\
define third(xs : Vec[Real](S(S(Z)))) : Real !{} =
    case xs
        Cons(a, Cons(b, Nil)) =>
            return a
        Cons(a, Cons(b, Cons(c, _))) =>
            return c
"""
    error = _refusal(body)
    assert error.code == "qiec-unreachable"
    assert "unreachable" in str(error)
    assert error.line == _line_of(body, "Cons(c, _)")


def test_the_core_refuses_a_case_missing_a_refined_constructor() -> None:
    """The checker demands what the refined indices admit, at depth."""
    module = _module(
        """\
define second[n : Nat](xs : Vec[Real](S(S(n)))) : Real !{} =
    case xs
        Cons(_, Cons(b, _)) =>
            return b
"""
    )
    second = next(item for item in module.computations if item.name == "second")
    outer = second.body
    assert isinstance(outer, Case) and len(outer.branches) == 1
    (branch,) = outer.branches
    inner = branch.body
    assert isinstance(inner, Case) and len(inner.branches) == 1
    broken = second.with_(
        body=outer.with_(
            branches=(branch.with_(body=inner.with_(branches=())),),
        )
    )
    with pytest.raises(Exception, match="case coverage is incomplete"):
        validate_module(
            module.with_(
                computations=tuple(
                    broken if item.name == "second" else item
                    for item in module.computations
                )
            )
        )


REFINED = """\
index Ty = E | T

family Ar(t : Ty) : Type
    constructor EA : Ar(E)
    constructor TA : Ar(T)

family Box(t : Ty) : Type
    constructor Boxed[index : Ty] : Int, Ar(index) -> Box(index)

family Skeleton(t : Ty) : Type
    constructor Skeletal[index : Ty] : Int, Int, Ar(index) -> Skeleton(index)

family Wrap : Type
    constructor Pack[hidden : Ty] : Ar(hidden) -> Wrap

define use[b : Ty](k : Ar(b)) : Int !{} =
    case k
        EA =>
            return 1
        TA =>
            return 2
"""


def _refined(body: str) -> QiecModule:
    """Lower the refined-index declarations and a body, validating the result.

    Parameters
    ----------
    body : str
        Computations written after the declarations.

    Returns
    -------
    QiecModule
        The checked module.
    """
    module = lower_qvr_to_qiec(
        parse(REFINED + "\n" + body), module_name="refined", file_path="r.qvr"
    )
    validate_module(module)
    return module


def _main_everywhere(module: QiecModule) -> tuple[int, ...]:
    """The value of ``main`` on the reference machine, as written and translated.

    Parameters
    ----------
    module : QiecModule
        A checked module with a ``main`` computation.

    Returns
    -------
    tuple[int, ...]
        The value as written, then after specialization, then after
        defunctionalization. Each translation is first order and checks.
    """
    modules = [module]
    for strategy in ("specialize", "defunctionalize"):
        translated = eliminate(module, strategy=strategy).module
        assert is_first_order(translated)
        validate_module(translated)
        modules.append(translated)
    values: list[int] = []
    for checked in modules:
        value = run_named(checked, "main").value
        assert isinstance(value, torch.Tensor)
        values.append(int(value))
    return tuple(values)


@pytest.mark.parametrize(
    ("body", "expected"),
    (
        pytest.param(
            """\
define f[a : Ty](x : Box(a)) : Int !{} =
    let Boxed(m, k) = x
    let n <- use[a](k)
    return m * 10 + n

define main() : Int !{} =
    let r <- f[T](Boxed(4, TA))
    return r
""",
            42,
            id="explicit-call",
        ),
        pytest.param(
            """\
define f[a : Ty](x : Box(a)) : Int !{} =
    let Boxed(m, k) = x
    let kk : Ar(a) = k
    let n <- use[a](kk)
    return m * 10 + n

define main() : Int !{} =
    let r <- f[E](Boxed(7, EA))
    return r
""",
            71,
            id="annotation",
        ),
        pytest.param(
            """\
define pick[a : Ty](x : Box(a), y : Ar(a), flag : Bool) : Ar(a) !{} =
    let Boxed(m, k) = x
    if flag then
        return k
    else
        return y

define main() : Int !{} =
    let first <- pick[T](Boxed(1, TA), TA, true)
    let second <- pick[E](Boxed(1, EA), EA, false)
    let a <- use[T](first)
    let b <- use[E](second)
    return a * 10 + b
""",
            21,
            id="if-branches",
        ),
    ),
)
def test_a_field_refined_by_its_constructor_has_the_scrutinee_index(
    body: str, expected: int
) -> None:
    """A field bound at a constructor's skolem is usable at the index it equals.

    Matching ``Boxed[index]`` on ``Box(a)`` establishes ``index = a``, so
    the field ``k : Ar(index)`` is an ``Ar(a)``: it is passed to an
    explicit instantiation at ``a``, annotated at ``Ar(a)``, and returned
    by one branch of an ``if`` whose other branch returns an ``Ar(a)``.
    """
    assert _main_everywhere(_refined(body)) == (expected, expected, expected)


def test_a_refined_field_is_passed_explicitly_to_a_generic_function() -> None:
    """The coordination pattern: a third field goes to an explicit instance.

    ``pointwise_over`` takes a function, so both strategies specialize
    ``coordinate`` at each closed index and the call reaches the
    specialization with an argument still typed at the branch's skolem.
    """
    module = _refined(
        """\
define pointwise_over[a : Ty](k : Ar(a), op : Int -> Int !{}) : Int !{} =
    let n <- use[a](k)
    let r <- op(n)
    return r

define coordinate[a : Ty](f : Skeleton(a), c : Int) : Int !{} =
    let Skeletal(m, p, k) = f
    let lifted <- pointwise_over[a](k, x -> x * 100 + p * 10 + c)
    return lifted * 10 + m

define main() : Int !{} =
    let left <- coordinate[T](Skeletal(3, 4, TA), 5)
    let right <- coordinate[E](Skeletal(6, 7, EA), 8)
    return left * 10000 + right
"""
    )
    assert not is_first_order(module)
    assert _main_everywhere(module) == (24531786, 24531786, 24531786)


@pytest.mark.parametrize(
    ("body", "code", "message"),
    (
        pytest.param(
            """\
define f[a : Ty](x : Box(a)) : Int !{} =
    let Boxed(m, k) = x
    use[E](k)
""",
            "qiec-call",
            "call to 'use' argument 0: expected Ar[E], got Ar[index]",
            id="other-index",
        ),
        pytest.param(
            """\
define g[a : Ty](w : Wrap) : Int !{} =
    let Pack(k) = w
    use[a](k)
""",
            "qiec-call",
            "call to 'use' argument 0: expected Ar[a], got Ar[hidden]",
            id="existential",
        ),
        pytest.param(
            """\
define f[a : Ty](x : Box(a)) : Int !{} =
    let Boxed(m, k) = x
    let kk : Ar(E) = k
    return m
""",
            "qiec-type",
            "bind expects Ar[E], got Ar[index]",
            id="other-annotation",
        ),
    ),
)
def test_a_refined_field_converts_only_to_the_index_its_branch_establishes(
    body: str, code: str, message: str
) -> None:
    """Conversion uses the branch's equations and nothing more.

    ``index = a`` does not make ``Ar(index)`` an ``Ar(E)``, and a binder
    the constructor's result does not mention is equated with nothing.
    """
    with pytest.raises(QiecDiagnosticError) as caught:
        _refined(body)
    assert caught.value.code == code
    assert message in str(caught.value)


def test_a_synonym_builds_the_value_it_matches() -> None:
    module = _module(
        """\
define roundtrip(n : Int) : Int !{} =
    case Redex(Var(n), Const("arg"))
        Redex(Var(m), Const(_)) =>
            return m + 1
        _ =>
            return 0
"""
    )
    assert int(run_named(module, "roundtrip", (torch.tensor(41),)).value) == 42


# ---------------------------------------------------------------------------
# Cost: decision trees for a family of wide matches.
# ---------------------------------------------------------------------------


def _wide(width: int) -> str:
    """A match of ``width`` colors whose clause ``i`` needs color ``i`` red.

    Parameters
    ----------
    width : int
        The number of scrutinees.

    Returns
    -------
    str
        The computation. Without sharing, its decision tree doubles with
        every column, since two of the three colors fall to the default.
    """
    parameters = ", ".join(f"x{i} : Color" for i in range(width))
    scrutinee = "(" + ", ".join(f"x{i}" for i in range(width)) + ")"
    rows = "".join(
        "        ("
        + ", ".join("Red" if j == i else "_" for j in range(width))
        + f") =>\n            return {i + 1}\n"
        for i in range(width)
    )
    return (
        f"define wide({parameters}) : Int !{{}} =\n    case {scrutinee}\n"
        + rows
        + "        _ =>\n            return 0\n"
    )


def _count(term: Computation, counts: dict[str, int], bodies: dict[int, int]) -> None:
    """Count the tests and the clause bodies of a lowered match.

    Parameters
    ----------
    term : Computation
        The lowered computation.
    counts : dict[str, int]
        Tests by kind, extended in place.
    bodies : dict[int, int]
        How often each clause's ``return i`` occurs, extended in place.
    """
    if isinstance(term, Case):
        counts["case"] = counts.get("case", 0) + 1
        for branch in term.branches:
            _count(branch.body, counts, bodies)
    elif isinstance(term, If):
        counts["if"] = counts.get("if", 0) + 1
        _count(term.then, counts, bodies)
        _count(term.otherwise, counts, bodies)
    elif isinstance(term, Bind):
        _count(term.first, counts, bodies)
        _count(term.then, counts, bodies)
    elif isinstance(term, Return) and isinstance(term.value, LiteralValue):
        value = term.value.value
        if isinstance(value, int) and not isinstance(value, bool):
            bodies[value] = bodies.get(value, 0) + 1


@pytest.mark.parametrize("width", range(1, 9))
def test_wide_matches_lower_each_body_once_and_grow_linearly(width: int) -> None:
    module = _module(_wide(width))
    body = next(item.body for item in module.computations if item.name == "wide")
    counts: dict[str, int] = {}
    bodies: dict[int, int] = {}
    _count(body, counts, bodies)
    assert sorted(bodies) == list(range(width + 1))
    assert set(bodies.values()) == {1}
    assert counts.get("case", 0) <= 4 * width + 1


_COLOR = TypeApplication(
    constructor=TypeConstructorRef(
        id=TypeId.derive("test", "Color"), name="Color", telescope=()
    )
)
_COLORS = tuple(
    Alternative(key=name, name=name, arity=0, form="name")
    for name in ("Red", "Green", "Blue")
)


def _abstract_structure(
    type_: TypeExpr, assumptions: tuple[IndexEquation, ...] = ()
) -> FiniteStructure:
    """Colors and tuples of colors, with no family behind them.

    Parameters
    ----------
    type_ : TypeExpr
        ``Color`` or a tuple of ``Color``.
    assumptions : tuple[IndexEquation, ...]
        Index equations, which these types have no indices to use.

    Returns
    -------
    FiniteStructure
        Three alternatives for ``Color``; one tuple alternative otherwise.
    """
    if type_ == _COLOR:
        return FiniteStructure(type=type_, lowering="case", choices=_COLORS)
    assert isinstance(type_, TypeApplication)
    return FiniteStructure(
        type=type_,
        lowering="product",
        choices=(tuple_alternative(len(type_.arguments)),),
    )


def _abstract_wide(width: int) -> tuple[tuple[ResolvedPattern, bool], ...]:
    """The clauses of `_wide` as resolved patterns.

    Parameters
    ----------
    width : int
        The number of columns.

    Returns
    -------
    tuple[tuple[ResolvedPattern, bool], ...]
        The clauses, none guarded.
    """
    tuple_alt = tuple_alternative(width)
    rows: list[tuple[ResolvedPattern, bool]] = []
    for i in range(width):
        items = tuple(
            RAlternative(alternative=_COLORS[0]) if j == i else RWildcard()
            for j in range(width)
        )
        rows.append((RAlternative(alternative=tuple_alt, arguments=items), False))
    rows.append((RWildcard(), False))
    return tuple(rows)


@pytest.mark.parametrize("width", range(2, 11))
def test_the_bound_is_earned_by_sharing_the_default(width: int) -> None:
    """Unshared, the tree doubles per column; shared, it grows linearly."""
    tree = compile_match(
        _abstract_wide(width),
        product_type(*(_COLOR for _ in range(width))),
        _abstract_structure,
    )
    shared = frozenset(
        node
        for node, count in tree.references().items()
        if count > 1 and isinstance(tree.node(node), Switch)
    )
    # Repeated lookups must index the same decoded tuple.
    assert tree.node(tree.root) is tree.nodes[tree.root]
    assert lowered_size(tree, frozenset()) >= 2**width
    assert lowered_size(tree, shared) <= 4 * width + 2
    counts = leaf_counts(tree, shared)
    assert max(counts.values()) <= width
    assert all(
        isinstance(tree.node(node), Leaf | Switch) for node in range(len(tree.nodes))
    )


def test_coverage_counts_a_guarded_clause_as_covering_nothing() -> None:
    color_or = RAlternative(alternative=_COLORS[0])
    report = check_coverage(
        (
            Clause(pattern=color_or, guarded=True),
            Clause(pattern=RAlternative(alternative=_COLORS[1])),
            Clause(pattern=RAlternative(alternative=_COLORS[2])),
        ),
        _COLOR,
        _abstract_structure,
    )
    assert tuple(witness.render() for witness in report.witnesses) == ("Red",)
    assert report.redundant == ()


# ---------------------------------------------------------------------------
# Binder patterns over a signature with binding arities.
# ---------------------------------------------------------------------------

_SIGNATURE = """\
syntax Lambda
    sorts
        Term : object [dim=8]
    constructors
        Lam : (x : Term).Term -> Term
        App : Term, Term -> Term
"""


def _signature_module(body: str) -> QiecModule:
    """Lower a signature and a body.

    Parameters
    ----------
    body : str
        Computations over the signature's ``Lambda.Term`` family.

    Returns
    -------
    QiecModule
        The checked module.
    """
    return lower_qvr_to_qiec(
        parse(_SIGNATURE + "\n" + body), module_name="binders", file_path="b.qvr"
    )


def test_a_binder_pattern_names_the_bound_variable() -> None:
    module = _signature_module(
        """\
define bound(t : Lambda.Term) : Lambda.Term !{} =
    case t
        Lam(x. App(f, Lambda.Term.var(0))) =>
            return x
        Lam(x. b) =>
            return b
        other =>
            return other

define probe(k : Int) : Lambda.Term !{} =
    let r <- bound(Lam(App(Lambda.Term.var(k), Lambda.Term.var(0))))
    return r
"""
    )
    value = run_named(module, "probe", (torch.tensor(3),)).value
    assert isinstance(value, RuntimeConstructor)
    variable = next(c for c in module.constructors if c.name == "Lambda.Term.var")
    assert value.constructor == variable.id
    assert int(value.fields[0]) == 0


def test_a_binder_pattern_must_name_as_many_variables_as_the_field_binds() -> None:
    with pytest.raises(QiecDiagnosticError, match="binds 1 variable") as caught:
        _signature_module(
            """\
define f(t : Lambda.Term) : Int !{} =
    case t
        Lam(x y. b) =>
            return 1
        _ =>
            return 0
"""
        )
    assert caught.value.line == _SIGNATURE.count("\n") + 4


def test_binder_patterns_are_covered_like_any_other() -> None:
    with pytest.raises(QiecDiagnosticError, match="no branch matches App") as caught:
        _signature_module(
            """\
define f(t : Lambda.Term) : Int !{} =
    case t
        Lam(x. b) =>
            return 1
        Lambda.Term.var(_) =>
            return 0
"""
        )
    assert caught.value.code == "qiec-coverage"


def test_record_patterns_match_labelled_components() -> None:
    module = lower_qvr_to_qiec(
        parse(
            """\
define f(r : {a : Int, b : Bool}) : Int !{} =
    case r
        {a = 0, b} =>
            return 100
        {a = n, b = true} =>
            return n
        {a, ..} =>
            return -a

define probe(k : Int) : Int !{} =
    let x <- f({a = k, b = true})
    let y <- f({a = k, b = false})
    let z <- f({a = 0, b = false})
    return x * 10000 + y * 100 + z
"""
        ),
        module_name="records",
        file_path="r.qvr",
    )
    assert int(run_named(module, "probe", (torch.tensor(3),)).value) == 29800


def test_a_closed_record_pattern_must_name_every_label() -> None:
    with pytest.raises(QiecDiagnosticError, match="leaves out b; match them"):
        lower_qvr_to_qiec(
            parse(
                "define f(r : {a : Int, b : Bool}) : Int !{} =\n    case r\n"
                "        {a} =>\n            return a\n"
            ),
            module_name="records",
            file_path="r.qvr",
        )
