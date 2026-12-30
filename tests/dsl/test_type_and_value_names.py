"""A type and a constructor of one name are read apart, in every module.

A type is named where a type is written and a constructor where a value is
built or matched, so a declaration of one hides no declaration and no builtin
of the other. Each source here is run as the root module and as an imported
one, whose names are resolved to their modules before it is compiled, and the
two readings are required to be the same values.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.dsl import QiecDiagnosticError, loads
from quivers.program import Program
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.structural.signature import Term

IMPORTER = """\
import shapes as S

define importer() : Int !{} =
    return 0
"""


@pytest.fixture(params=["root", "imported"])
def place(request: pytest.FixtureRequest) -> str:
    """Whether a source is the root module or an imported one.

    Parameters
    ----------
    request : pytest.FixtureRequest
        The request.

    Returns
    -------
    str
        ``"root"`` or ``"imported"``.
    """
    return request.param


def head(program: Program, name: str) -> str:
    """The constructor at the root of the value a computation returns.

    Parameters
    ----------
    program : Program
        The program.
    name : str
        A computation of no argument, by its flat name.

    Returns
    -------
    str
        The constructor's flat name.
    """
    value = program.run(name).value
    if isinstance(value, Term):
        return value.op
    assert isinstance(value, RuntimeConstructor) and program.qiec is not None
    return next(
        item.name for item in program.qiec.constructors if item.id == value.constructor
    )


def number(program: Program, name: str) -> float:
    """The number a computation returns.

    Parameters
    ----------
    program : Program
        The program.
    name : str
        A computation of no argument, by its flat name.

    Returns
    -------
    float
        The number.
    """
    value = program.run(name).value
    assert isinstance(value, int | float | torch.Tensor)
    return float(value)


class Placed:
    """A source compiled as the root module or as an imported one.

    Parameters
    ----------
    source : str
        The module.
    place : str
        ``"root"`` or ``"imported"``.
    """

    def __init__(self, source: str, place: str) -> None:
        self.prefix = "" if place == "root" else "shapes:"
        self.program: Program = (
            loads(source)
            if place == "root"
            else loads(IMPORTER, modules={"shapes": source})
        )

    def number(self, name: str) -> float:
        """Run a computation of the source that takes no argument.

        Parameters
        ----------
        name : str
            The computation, as the source names it.

        Returns
        -------
        float
            Its value.
        """
        return number(self.program, self.prefix + name)

    def constructor(self, name: str) -> str:
        """The constructor at the root of a computation's value.

        Parameters
        ----------
        name : str
            The computation, as the source names it.

        Returns
        -------
        str
            The constructor's name, as the source writes it.
        """
        return head(self.program, self.prefix + name).removeprefix(self.prefix)


BUILTIN_TYPES = {
    "Unit": ("unit", "1"),
    "Real": ("2.5", "2"),
    "Int": ("3", "3"),
    "String": ('"a"', "4"),
    "Bool": ("true", "5"),
    "LogWeight": ("weight(1.0)", "6"),
}
"""Built-in types, each with a value of it and a number to answer with."""


@pytest.mark.parametrize("name", BUILTIN_TYPES)
def test_a_constructor_leaves_the_builtin_type_of_its_name(
    name: str, place: str
) -> None:
    """The name is the builtin where a type is written, the constructor elsewhere."""
    value, answer = BUILTIN_TYPES[name]
    source = f"""\
export family Shape : Type
    constructor {name} : Shape
    constructor Other : Shape

export family Box[A : Type] : Type
    constructor Hold : A -> Box[A]

export define taken(x : {name}, held : Box[{name}]) : Int !{{}} =
    return {answer}

export define called() : Int !{{}} =
    let held = (Hold({value}) : Box[{name}])
    let answer <- taken({value}, held)
    return answer

export define built() : Shape !{{}} =
    return {name}

export define matched() : Int !{{}} =
    let shape <- built()
    case shape
        {name} =>
            return 7
        Other =>
            return 8
"""
    placed = Placed(source, place)
    assert placed.number("called") == int(answer)
    assert placed.constructor("built") == name
    assert placed.number("matched") == 7


def test_a_constructor_leaves_a_builtin_type_that_takes_arguments(place: str) -> None:
    """``Sampleable[Real]`` is the builtin beside a constructor ``Sampleable``.

    The value is the standard normal log density at one half, worked by hand.
    """
    source = """\
export family Shape : Type
    constructor Sampleable : Shape

export define law() : Sampleable[Real] !{} =
    return Normal(loc=0.0, scale=1.0)

export define density() : Real !{} =
    let d <- law()
    return weight_value(log_prob(d, 0.5))

export define built() : Shape !{} =
    return Sampleable
"""
    placed = Placed(source, place)
    expected = -0.125 - 0.5 * math.log(2.0 * math.pi)
    assert placed.number("density") == pytest.approx(expected, rel=1e-6)
    assert placed.constructor("built") == "Sampleable"


def test_a_syntax_constructor_leaves_the_builtin_type(place: str) -> None:
    """A syntax's constructor and its argument type may share a builtin's name."""
    source = """\
export syntax Terms
    sorts
        T : object
    constructors
        Unit : T
        Real : T -> T

export define same(x : Unit, y : Real) : Real !{} =
    return y

export define called() : Real !{} =
    let y <- same(unit, 1.5)
    return y

export define built() : Terms.T !{} =
    return Real(Unit)
"""
    placed = Placed(source, place)
    assert placed.number("called") == 1.5
    assert placed.constructor("built") == "Real"


def test_a_constructor_leaves_the_builtin_object_of_its_name(place: str) -> None:
    """A program's domain ``Unit`` is the builtin object beside a constructor.

    The program scores 0.25 and returns its parameter, so it runs only when
    its domain is read.
    """
    source = """\
export family Shape : Type
    constructor Unit : Shape

object Line : Real 1

export program scored(x : Real) : Unit -> Line
    score s = 0.25
    return x

export define built() : Shape !{} =
    return Unit
"""
    placed = Placed(source, place)
    assert placed.constructor("built") == "Unit"


def test_a_type_leaves_the_builtin_function_of_its_name(place: str) -> None:
    """``exp`` is applied as the builtin beside a family ``exp``."""
    source = """\
export family exp : Type
    constructor Kept : exp

export define grown() : Real !{} =
    return exp(log(3.0))

export define built() : exp !{} =
    return Kept
"""
    placed = Placed(source, place)
    assert placed.number("grown") == pytest.approx(3.0, rel=1e-6)
    assert placed.constructor("built") == "Kept"


def test_a_type_leaves_the_builtin_distribution_of_its_name(place: str) -> None:
    """``Normal(...)`` is the distribution beside a family ``Normal``."""
    source = """\
export family Normal : Type
    constructor Kept : Normal

export define density() : Real !{} =
    let d = (Normal(loc=0.0, scale=2.0) : Sampleable[Real])
    return weight_value(log_prob(d, 0.0))

export define built() : Normal !{} =
    return Kept
"""
    placed = Placed(source, place)
    expected = -math.log(2.0) - 0.5 * math.log(2.0 * math.pi)
    assert placed.number("density") == pytest.approx(expected, rel=1e-6)
    assert placed.constructor("built") == "Kept"


def test_an_index_constructor_is_a_term_a_type_takes(place: str) -> None:
    """``Tagged[Low]`` names the index constructor, which is no value."""
    source = """\
export index Level = Low | High

export family Tagged[n : Level] : Type
    constructor Tag : Tagged[n]

export define low(x : Tagged[Low]) : Int !{} =
    return 1

export define called() : Int !{} =
    let answer <- low((Tag : Tagged[Low]))
    return answer
"""
    assert Placed(source, place).number("called") == 1


def test_an_opened_constructor_leaves_the_builtin_type() -> None:
    """A constructor an ``open`` brings into scope hides no type either."""
    program = loads(
        """\
import shapes as S
open S (Unit)

define taken(x : Unit) : Int !{} =
    return 1

define called() : Int !{} =
    let answer <- taken(unit)
    return answer

define built() : S.Shape !{} =
    return Unit
""",
        modules={
            "shapes": "export family Shape : Type\n    constructor Unit : Shape\n"
        },
    )
    assert number(program, "called") == 1
    assert head(program, "built") == "shapes:Unit"


def test_an_opened_type_and_a_constructor_of_its_name_are_both_in_scope() -> None:
    """The module's constructor ``Thing`` does not hide the opened type."""
    program = loads(
        """\
import things as T
open T (Thing)

family Shape : Type
    constructor Thing : Shape

define taken(x : Thing) : Int !{} =
    return 1

define called() : Int !{} =
    let answer <- taken(T.Made)
    return answer

define built() : Shape !{} =
    return Thing
""",
        modules={
            "things": "export family Thing : Type\n    constructor Made : Thing\n"
        },
    )
    assert number(program, "called") == 1
    assert head(program, "built") == "Thing"


def test_a_builtin_type_of_an_import_is_no_family_of_the_root() -> None:
    """The import's ``Sampleable`` is the builtin, whatever else has the name.

    The import declares a constructor of the name and the root a family of
    it, and the import's type is neither.
    """
    program = loads(
        """\
import shapes as S

family Sampleable[A : Type] : Type
    constructor Plain : Sampleable[A]

define density() : Real !{} =
    let y <- S.density(0.0)
    return y
""",
        modules={
            "shapes": """\
export family Shape : Type
    constructor Sampleable : Shape

define law() : Sampleable[Real] !{} =
    return Normal(loc=0.0, scale=1.0)

export define density(x : Real) : Real !{} =
    let d <- law()
    return weight_value(log_prob(d, x))
"""
        },
    )
    assert number(program, "density") == pytest.approx(
        -0.5 * math.log(2.0 * math.pi), rel=1e-6
    )


def test_a_constructor_is_still_no_type(place: str) -> None:
    """A constructor written where a type is required is refused in both places."""
    source = """\
export family Shape : Type
    constructor Round : Shape

export define taken(x : Round) : Int !{} =
    return 1
"""
    with pytest.raises(QiecDiagnosticError) as caught:
        Placed(source, place)
    assert "unknown or unsaturated type 'Round'" in str(caught.value)
    assert (caught.value.line, caught.value.code) == (4, "qiec-unbound")
