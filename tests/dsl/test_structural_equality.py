"""Exact comparisons of finite values of recursive algebraic data types."""

import pytest

from quivers.dsl import lower_flat_to_qiec
from quivers.dsl.modules import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import QiecModule, dumps, loads, run_named, run_program


def test_recursive_equality_survives_a_wire_round_trip() -> None:
    checked = lower_flat_to_qiec(
        interpret_source(
            """\
family Tree : Type
    constructor Leaf : Int -> Tree
    constructor Branch : Tree, Tree -> Tree

object Input : FinSet 1
object Output : Real 1

define same(x : Int, y : Int) : Bool !{} =
    let left = (Branch(Leaf(1), Branch(Leaf(2), Leaf(x))) : Tree)
    let right = (Branch(Leaf(1), Branch(Leaf(2), Leaf(y))) : Tree)
    let different = (Branch(Leaf(1), Leaf(x)) : Tree)
    return left == right && left != different && x == y

object Flags : Bool

export program compare(x : Int, y : Int) : Input -> Flags
    let result <- same(x, y)
    return result
"""
        )
    )
    assert isinstance(checked, QiecModule)
    restored = loads(dumps(checked))
    assert isinstance(restored, QiecModule)
    assert bool(run_program(restored, "compare", data={"x": 3, "y": 3}, sites={}).value)
    assert not bool(
        run_program(restored, "compare", data={"x": 3, "y": 4}, sites={}).value
    )


def test_structural_equality_rejects_a_family_with_inexact_fields() -> None:
    with pytest.raises(QiecDiagnosticError, match="exact discrete types"):
        lower_flat_to_qiec(
            interpret_source(
                """\
family Tree : Type
    constructor Leaf : Real -> Tree

export define compare(x : Real) : Bool !{} =
    let value = (Leaf(x) : Tree)
    return value == value
"""
            )
        )


OPTION = """\
family Opt[A : Type] : Type
    constructor Nothing : Opt[A]
    constructor Just : A -> Opt[A]

"""

HELD = """\
family Held[A : Type] : Type
    constructor Hold : A -> Held[A]

"""


def _comparison(families: str, type_: str, left: str, right: str) -> QiecModule:
    """A module whose ``same`` compares two values of a type.

    Parameters
    ----------
    families : str
        The families the type applies.
    type_ : str
        The type.
    left, right : str
        The two values.

    Returns
    -------
    QiecModule
        The checked module, read back from its serialized form.
    """
    checked = lower_flat_to_qiec(
        interpret_source(
            OPTION
            + families
            + f"""\
export define same() : Bool !{{}} =
    let left = ({left} : {type_})
    let right = ({right} : {type_})
    return left == right
"""
        )
    )
    restored = loads(dumps(checked))
    assert isinstance(restored, QiecModule)
    return restored


SWAP = """\
family Swap[A : Type, B : Type] : Type
    constructor Stop : Swap[A, B]
    constructor Go : A, Swap[B, A] -> Swap[A, B]

"""

BOUNDED = (
    HELD
    + """\
family Twice[A : Type] : Type
    constructor Of : Held[Opt[A]], Held[Opt[Opt[A]]] -> Twice[A]

"""
)

TAG = """\
family Tag[A : Type] : Type
    constructor Mark : Int -> Tag[A]

"""


@pytest.mark.parametrize(
    ("families", "type_", "value", "other"),
    [
        ("", "Opt[Int]", "Just(1)", "Just(2)"),
        ("", "Opt[Int]", "Nothing", "Just(2)"),
        ("", "Opt[Opt[Bool]]", "Just(Just(true))", "Just(Nothing)"),
        (SWAP, "Swap[Int, Bool]", "Go(1, Go(true, Stop))", "Go(1, Go(false, Stop))"),
        (
            BOUNDED,
            "Twice[Int]",
            "Of(Hold(Just(1)), Hold(Nothing))",
            "Of(Hold(Just(1)), Hold(Just(Nothing)))",
        ),
        (TAG, "Tag[Real]", "Mark(1)", "Mark(2)"),
    ],
    ids=["held", "empty", "nested", "alternating", "bounded growth", "unheld real"],
)
def test_a_family_compares_at_its_arguments(
    families: str, type_: str, value: str, other: str
) -> None:
    """Equal and unequal values of families applied to exact arguments."""
    equal = _comparison(families, type_, value, value)
    unequal = _comparison(families, type_, value, other)
    assert bool(run_named(equal, "same", ()).value)
    assert not bool(run_named(unequal, "same", ()).value)


NEST = """\
family Nest[A : Type] : Type
    constructor End : Nest[A]
    constructor Deep : A, Nest[Opt[A]] -> Nest[A]

"""

MUTUAL = """\
family First[A : Type] : Type
    constructor Done : First[A]
    constructor Pass : Second[A] -> First[A]

family Second[A : Type] : Type
    constructor Back : First[Opt[A]] -> Second[A]

"""


@pytest.mark.parametrize(
    ("families", "type_", "value", "reason"),
    [
        ("", "Opt[Real]", "Nothing", "Real is outside the supported key types"),
        (SWAP, "Swap[Int, Real]", "Stop", "Real is outside the supported key types"),
        (NEST, "Nest[Int]", "End", "recursion of 'Nest' .* never repeat"),
        (MUTUAL, "First[Int]", "Done", "recursion of 'Second' .* never repeat"),
        (NEST, "Opt[Nest[Int]]", "Nothing", "recursion of 'Nest' .* never repeat"),
    ],
)
def test_a_family_is_refused_at_arguments_it_cannot_compare(
    families: str, type_: str, value: str, reason: str
) -> None:
    with pytest.raises(QiecDiagnosticError, match=reason) as error:
        _comparison(families, type_, value, value)
    assert error.value.code == "qiec-type"


@pytest.mark.parametrize("constant", ["Opt[Int]", "Box"])
def test_a_syntax_compares_a_constant_by_its_instance(constant: str) -> None:
    """A type with an ``eq`` instance over arguments keeps that instance."""
    source = (
        OPTION.replace("] : Type\n    c", "] : Type deriving (Eq)\n    c")
        + f"""\
family Box : Type deriving (Eq)
    constructor Wrap : Opt[Int] -> Box

syntax Note
    sorts
        Gloss : data [type={constant}]
        Term : object
    constructors
        Leaf : Gloss -> Term

export define same(a : Note.Term, b : Note.Term) : Bool !{{}} =
    let answer <- Note.Term.eq(a, b)
    return answer
"""
    )
    checked = lower_flat_to_qiec(interpret_source(source))
    assert "structural_equal" not in str(dumps(checked))
