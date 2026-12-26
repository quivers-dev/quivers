"""An element of a finite type is held as its position past the erasure.

The first-order boundary holds an element of a finite family or sum as an
``Int``, its position in the type's order: a construction becomes the
number, and a case analysis arithmetic on it. The erased module therefore
computes on positions what the checked module computes on elements. Each
computation here runs at every element of its type on both modules, and
both are compared with a value worked out by hand.
"""

from __future__ import annotations

import math
import re

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import Compiler, loads, parse
from quivers.effects.checked_program import CheckedProgram
from quivers.qiec import run_named
from quivers.qiec.elimination import first_order_module, nodes
from quivers.qiec.entries import HostValue
from quivers.qiec.erasure import ERASURE_ORIGIN, erase_axes, is_axis_erased
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.module import QiecModule
from quivers.qiec.primitives import primitive
from quivers.qiec.terms import (
    Case,
    ConstructorValue,
    FromOrdinal,
    LiteralValue,
    Ordinal,
    PrimitiveApplication,
    SumCase,
    SumInjection,
)
from quivers.qiec.types import BOOL, INT
from quivers.transpile import transpile
from quivers.transpile._pure_calls import settled

DECLARATIONS = """\
object Color : {red, green, blue}

family Coin : Type
    constructor Heads : Coin
    constructor Tails : Coin

family Card : Type
    constructor Blank : Card
    constructor Of : Color, Coin -> Card
    constructor Pair : Bool -> Card

family Holder : Type
    constructor Empty : Holder
    constructor Full : Real -> Holder

"""

SOURCE = (
    DECLARATIONS
    + """\
define color_of(k : Int) : Real !{} =
    let c = from_int[Color](k)
    case c
        Color.red =>
            return 1.0
        Color.green =>
            return 5.0
        Color.blue =>
            return 9.0

define card_of(k : Int) : Real !{} =
    let c = from_int[Card](k)
    case c
        Blank =>
            return 0.5
        Of(shade, coin) =>
            return real(int(shade)) * 10.0 + real(int(coin))
        Pair(flag) =>
            return select(flag, 100.0, 200.0)

define sum_of(k : Int) : Real !{} =
    let s = from_int[Color + Card](k)
    case s
        inj[0](shade) =>
            return real(int(shade))
        inj[1](card) =>
            return 1000.0 + real(int(card))

define built(k : Int) : Int !{} =
    let coin = from_int[Coin](k)
    return int(Card.Of(Color.green, coin))

define injected(k : Int) : Int !{} =
    let s : Color + Coin = inj[1](from_int[Coin](k))
    return int(s)

define same(k : Int) : Bool !{} =
    return from_int[Color](k) == Color.green

define flag(k : Int) : Bool !{} =
    return from_int[Bool](k)

define entry(k : Int, w : Real[Card]) : Real !{} =
    return w[from_int[Card](k)]

define held(x : Real) : Real !{} =
    let h = Holder.Full(x + 1.0)
    case h
        Empty =>
            return 0.0
        Full(y) =>
            return y
"""
)

VALUES: dict[str, list[float]] = {
    "color_of": [1.0, 5.0, 9.0],
    # blank, three shades by two coins, two flags
    "card_of": [0.5, 0.0, 1.0, 10.0, 11.0, 20.0, 21.0, 200.0, 100.0],
    "sum_of": [0.0, 1.0, 2.0, *(1000.0 + k for k in range(9))],
    "built": [3, 4],
    "injected": [3, 4],
    "same": [False, True, False],
    "flag": [False, True],
}


@pytest.fixture(scope="module")
def modules() -> tuple[QiecModule, QiecModule]:
    """The checked module and its first-order form.

    Returns
    -------
    tuple[QiecModule, QiecModule]
        The two modules.
    """
    checked = Compiler(parse(SOURCE)).qiec_module
    return checked, first_order_module(checked)


def _run(module: QiecModule, name: str, *arguments: torch.Tensor) -> float:
    """The scalar a computation returns.

    Parameters
    ----------
    module : QiecModule
        The module.
    name : str
        The computation.
    *arguments : torch.Tensor
        Its arguments.

    Returns
    -------
    float
        Its value.
    """
    value = run_named(module, name, arguments).value
    assert isinstance(value, torch.Tensor)
    return float(value)


@pytest.mark.parametrize(
    ("name", "position"),
    [(name, k) for name, row in VALUES.items() for k in range(len(row))],
)
def test_the_erased_module_computes_the_same_value_at_every_element(
    modules: tuple[QiecModule, QiecModule], name: str, position: int
) -> None:
    expected = pytest.approx(float(VALUES[name][position]))
    for module in modules:
        assert _run(module, name, torch.tensor(position)) == expected


@pytest.mark.parametrize("name", sorted(VALUES))
@pytest.mark.parametrize("past", [False, True], ids=["negative", "past-the-end"])
def test_a_position_outside_the_type_never_becomes_an_element(
    modules: tuple[QiecModule, QiecModule], name: str, past: bool
) -> None:
    position = torch.tensor(len(VALUES[name]) if past else -1)
    for module in modules:
        with pytest.raises(ExecutionFailure, match="outside"):
            run_named(module, name, (position,))


@pytest.mark.parametrize("position", [-1, 3])
def test_a_written_position_outside_the_type_never_becomes_an_element(
    position: int,
) -> None:
    source = f"""{DECLARATIONS}
define fixed() : Int !{{}} =
    let c = from_int[Color]({position})
    return int(c)
"""
    checked = Compiler(parse(source)).qiec_module
    for module in (checked, first_order_module(checked)):
        with pytest.raises(ExecutionFailure, match="outside"):
            run_named(module, "fixed", ())


@pytest.mark.parametrize("position", range(9))
def test_a_table_over_a_family_is_read_at_the_element(
    modules: tuple[QiecModule, QiecModule], position: int
) -> None:
    table = torch.arange(9.0) ** 2
    for module in modules:
        assert _run(module, "entry", torch.tensor(position), table) == position**2


def test_no_finite_construction_or_analysis_is_left(
    modules: tuple[QiecModule, QiecModule],
) -> None:
    erased = modules[1]
    finite = tuple(item for item in erased.computations if item.name != "held")
    assert len(finite) >= 8
    assert not any(
        isinstance(node, Case | SumCase | ConstructorValue | SumInjection | Ordinal)
        for node in nodes(finite)
    )
    assert is_axis_erased(erased)
    assert erase_axes(erased) == erased


def test_a_family_with_infinitely_many_elements_keeps_its_constructors(
    modules: tuple[QiecModule, QiecModule],
) -> None:
    erased = erase_axes(modules[0])
    (held,) = [item for item in erased.computations if item.name == "held"]
    kinds = {type(node) for node in nodes(held)}
    assert Case in kinds and ConstructorValue in kinds
    assert FromOrdinal not in kinds
    for module in modules:
        assert _run(module, "held", torch.tensor(2.5)) == 3.5


PROGRAM = (
    DECLARATIONS
    + """\
object R : Real 1

define weight(c : Card) : Real !{} =
    case c
        Blank =>
            return 0.5
        Of(shade, coin) =>
            return real(int(shade)) * 10.0 + real(int(coin))
        Pair(flag) =>
            return select(flag, 100.0, 200.0)

program p(c : Card, w : Real[Card]) : R -> R
    let m <- weight(c)
    let t = m + w[c]
    observe y <- Normal(loc=t, scale=1.0)
    return y

export p
"""
)

TARGETS = (
    "stan",
    "pyro",
    "numpyro",
    "pymc",
    "edward2",
    "turing",
    "gen",
    "webppl",
    "church",
)


@pytest.mark.parametrize("target", TARGETS)
def test_a_program_over_a_finite_family_is_emitted(target: str) -> None:
    assert transpile(parse(PROGRAM), target=target)


def test_a_host_element_is_an_integer_in_the_target() -> None:
    text = str(transpile(parse(PROGRAM), target="stan"))
    assert "int<lower=0,upper=8>c;" in text.replace(" ", "")
    assert "real c;" not in text


CALLS = (
    DECLARATIONS
    + """\
object R : Real 1

define weight(c : Card) : Real !{} =
    case c
        Blank =>
            return 0.5
        Of(shade, coin) =>
            return real(int(shade)) * 10.0 + real(int(coin))
        Pair(flag) =>
            return select(flag, 100.0, 200.0)

define pick(flag : Bool) : Card !{} =
    if flag then
        return Card.Pair(true)
    else
        return Card.Blank

"""
)


@pytest.mark.parametrize(
    ("parameters", "steps", "data", "location"),
    [
        ("c : Card", "let m <- weight(c)", {"c": {"Blank": []}}, 0.5),
        (
            "c : Card",
            "let m <- weight(c)",
            {"c": {"Of": [{"blue": []}, {"Tails": []}]}},
            21.0,
        ),
        ("", "let m <- weight(Card.Of(Color.green, Coin.Heads))", {}, 10.0),
        (
            "b : Bool",
            "let c <- pick(b)\n    let m <- weight(c)",
            {"b": True},
            100.0,
        ),
    ],
    ids=["input-blank", "input-fields", "known", "returned"],
)
def test_a_program_calls_on_an_element_however_it_is_held(
    parameters: str, steps: str, data: dict[str, HostValue], location: float
) -> None:
    source = (
        CALLS
        + f"program p({parameters}) : R -> R\n    {steps}\n"
        + "    observe y <- Normal(loc=m, scale=1.0)\n    return y\n\nexport p\n"
    )
    model = loads(source).morphism
    assert isinstance(model, MonadicProgram | CheckedProgram)
    observed: dict[str, HostValue] = {**data, "y": torch.tensor([location + 2.0])}
    joint = model.log_joint(torch.zeros(1, 1), observed)
    assert float(joint) == pytest.approx(-0.5 * math.log(2 * math.pi) - 2.0, abs=1e-3)


INDEXED = """\
index Ty = Entity | Arr(Ty, Ty)

family Expr(t : Ty) : Type
    constructor Name : Int -> Expr(Entity)
    constructor Apply[a : Ty, b : Ty] : Expr(Arr(a, b)), Expr(a) -> Expr(b)

define apply[a : Ty, b : Ty](f : Expr(Arr(a, b)), x : Expr(a)) : Expr(b) !{} =
    return Apply(f, x)

define depth(k : Int) : Int !{} =
    return k + 1
"""


def test_a_family_over_an_index_sort_passes_the_boundary() -> None:
    first = first_order_module(Compiler(parse(INDEXED)).qiec_module)
    assert _run(first, "depth", torch.tensor(1)) == 2


KNOWN = (
    DECLARATIONS
    + """\
object R : Real 1

define weight(c : Card) : Real !{} =
    case c
        Blank =>
            return 0.5
        Of(shade, coin) =>
            case coin
                Heads =>
                    return 7.25
                Tails =>
                    return 3.5
        Pair(flag) =>
            return 9.75

define own() : Real !{} =
    let c = Card.Of(Color.green, Coin.Tails)
    let w <- weight(c)
    return w

program p : R -> R
    let m <- weight(Card.Of(Color.green, Coin.Tails))
    observe y <- Normal(loc=m, scale=1.0)
    return y

export p
"""
)


@pytest.mark.parametrize("target", ["stan", "bugs", "jags", "pyro", "webppl"])
@pytest.mark.parametrize("held", ["passed", "bound"])
def test_a_case_on_a_known_element_is_its_branch_in_the_target(
    target: str, held: str
) -> None:
    source = KNOWN
    if held == "bound":
        source = source.replace("weight(Card.Of(Color.green, Coin.Tails))", "own()")
    text = str(transpile(parse(source), target=target))
    model = text[text.rindex("model") :] if target in ("bugs", "jags") else text
    assert re.search(r"\b[mw] *(=|<-) *3\.5\b", model)


@pytest.mark.parametrize(
    ("name", "arguments", "value"),
    [
        ("add_int", (3, 4), 7),
        ("div_int", (-7, 2), -3),
        ("mod_int", (-7, 2), -1),
        ("eq_int", (3, 3), True),
        ("lt_int", (3, 3), False),
        ("bool_to_int", (True,), 1),
        ("div_int", (3, 0), None),
        ("mod_int", (3, 0), None),
    ],
)
def test_arithmetic_on_known_integers_is_settled(
    name: str, arguments: tuple[int, ...], value: int | None
) -> None:
    signature = primitive(name)
    term = PrimitiveApplication(
        primitive=signature.id,
        name=signature.name,
        arguments=tuple(
            LiteralValue(value=item, type=BOOL if isinstance(item, bool) else INT)
            for item in arguments
        ),
        result_type=signature.result,
        origin=ERASURE_ORIGIN,
    )
    expected = (
        term if value is None else LiteralValue(value=value, type=signature.result)
    )
    assert settled(term) == expected


def test_repeated_extent_in_a_finite_sum_has_one_layout_binding() -> None:
    """The two copies of n in the sum denote the same static parameter."""
    source = """
define right[n : Nat](i : Fin n) : Int !{} =
    let s : Fin n + Fin n = inj[1](i)
    return int(s)

define ordinal(k : Int) : Int !{} =
    let two <- right[2](from_int[Fin 2](k))
    let five <- right[5](from_int[Fin 5](k))
    return two * 10 + five
"""
    checked = Compiler(parse(source)).qiec_module
    assert checked is not None
    first = first_order_module(checked)
    assert _run(first, "ordinal", torch.tensor(1)) == 36


def test_position_of_a_fin_preserves_the_guard_on_an_empty_axis() -> None:
    """As in Clocks, only a nonempty timeline has an earliest position."""
    source = """
define earliest[n : Nat](times : Real[Fin n]) : Int !{} =
    if length(times) == 0 then
        return -1
    else
        return int(argmin(times))

define empty() : Int !{} =
    earliest[0](for i : Fin 0. 0.0)

define tied() : Int !{} =
    earliest[3]([2.0, 1.0, 1.0])
"""
    checked = Compiler(parse(source)).qiec_module
    assert checked is not None
    first = first_order_module(checked)
    for m in (checked, first):
        assert _run(m, "empty") == -1
        assert _run(m, "tied") == 1
