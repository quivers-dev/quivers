"""Host data at a declared type are read at one boundary on every entry.

A run of a computation, a program that runs its checked computation, and
a program compiled to native steps all read a host value for a parameter
of a declared type (a family, a record holding one, a tensor of one) by
the same rule: the value is read at the type, from its JSON form or as
its position in the type's enumeration, and held against the type's
validator. A value that does not inhabit the type, a position outside the
family's elements above all, is a located ``qiec-run-argument`` refusal
naming the parameter and the type, never a failure of the computation
that reads it.
"""

from __future__ import annotations

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.modeling import Model
from quivers.qiec.execution import ExecutionFailure
from tests.dsl._checked_runtime import checked_program

COLORS = """family Color : Type
    constructor Red : Color
    constructor Green : Color
    constructor Blue : Color

define shade(c : Color) : Real !{} =
    case c
        Red =>
            return 0.0
        Green =>
            return 1.0
        Blue =>
            return 2.0

object Row : Real 1
object Out : Real 1
"""

SHADE_LINE = 6

CHECKED = (
    COLORS
    + """program p(c : Color) : Row -> Out
    let m <- shade(c)
    let y <- sample Normal(loc=m, scale=1.0)
    return y
export p
"""
)

CHECKED_RECORD = (
    COLORS
    + """program p(c : {a : Real, k : Color}) : Row -> Out
    let m <- shade(c.k)
    let y <- sample Normal(loc=m, scale=1.0)
    return y
export p
"""
)

CHECKED_TENSOR = (
    COLORS
    + """program p(c : Color[Fin 2]) : Row -> Out
    let m <- shade(c[1])
    let y <- sample Normal(loc=m, scale=1.0)
    return y
export p
"""
)

NATIVE = (
    COLORS
    + """program p(c : Color) : Row -> Out
    let y <- sample Normal(loc=0.0, scale=1.0)
    return y
export p
"""
)

NATIVE_RECORD = (
    COLORS
    + """program p(c : {a : Real, k : Color}) : Row -> Out
    let y <- sample Normal(loc=c.a, scale=1.0)
    return y
export p
"""
)

NATIVE_TENSOR = (
    COLORS
    + """program p(c : Color[Fin 2]) : Row -> Out
    let y <- sample Normal(loc=0.0, scale=1.0)
    return y
export p
"""
)

PROGRAM_LINE = 17

FAMILY_SOURCES = {"checked": CHECKED, "native": NATIVE}
RECORD_SOURCES = {"checked": CHECKED_RECORD, "native": NATIVE_RECORD}
TENSOR_SOURCES = {"checked": CHECKED_TENSOR, "native": NATIVE_TENSOR}

UNREAD = (
    "$c does not read as Color: a family value is a JSON object with one "
    "key, a constructor: Blue, Green, Red"
)
OUTSIDE = (
    "is not a position of Color, whose 3 elements are at the integer positions 0 to 2"
)


def _morphism(source: str, compiled: str) -> MonadicProgram:
    """The program a source compiles to, on the expected machine.

    Parameters
    ----------
    source : str
        The module.
    compiled : str
        ``"checked"`` for a program that runs its checked computation,
        ``"native"`` for one compiled to native steps.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    if compiled == "checked":
        return checked_program(source)
    morphism = loads(source).morphism
    assert type(morphism) is MonadicProgram
    return morphism


def _joint(morphism: MonadicProgram, datum: object) -> torch.Tensor:
    """The log joint of the program given ``c`` and an observed ``y``.

    Parameters
    ----------
    morphism : MonadicProgram
        The program.
    datum : object
        The host value of ``c``.

    Returns
    -------
    torch.Tensor
        The log joint.
    """
    return morphism.log_joint(torch.zeros(1, 1), {"c": datum, "y": torch.tensor([0.5])})


def _refusal(raised: pytest.ExceptionInfo[ExecutionFailure]) -> tuple[str, int | None]:
    """The code and line of a host-boundary refusal.

    Parameters
    ----------
    raised : pytest.ExceptionInfo[ExecutionFailure]
        The refusal.

    Returns
    -------
    tuple[str, int | None]
        Its code and the line of the entry it is located at.
    """
    diagnostic = raised.value.diagnostic
    assert diagnostic.origin is not None
    return diagnostic.code, diagnostic.origin.line


@pytest.mark.parametrize(
    ("datum", "detail"),
    [
        (7, f"$c does not read as Color: 7 {OUTSIDE}"),
        (-1, f"$c does not read as Color: -1 {OUTSIDE}"),
        (1.0, f"$c does not read as Color: 1.0 {OUTSIDE}"),
        ([{"Green": []}], UNREAD),
        (torch.tensor(7), f"$c does not read as Color: 7 {OUTSIDE}"),
        ({"Mauve": []}, "$c does not read as Color: 'Mauve' is not a constructor"),
    ],
    ids=[
        "position-past-the-end",
        "negative-position",
        "real-position",
        "array",
        "tensor-past-the-end",
        "unknown-constructor",
    ],
)
def test_a_run_refuses_a_family_argument_that_does_not_inhabit_its_family(
    datum: object, detail: str
) -> None:
    with pytest.raises(ExecutionFailure) as raised:
        loads(CHECKED).run("shade", datum)  # type: ignore[arg-type]
    assert _refusal(raised) == ("qiec-run-argument", SHADE_LINE)
    assert str(raised.value) == f"argument 0 (c) does not inhabit Color: {detail}"


@pytest.mark.parametrize("compiled", ["checked", "native"])
@pytest.mark.parametrize(
    ("datum", "detail"),
    [
        (7, f"$c does not read as Color: 7 {OUTSIDE}"),
        (1.0, f"$c does not read as Color: 1.0 {OUTSIDE}"),
        (torch.tensor(7), f"$c does not read as Color: 7 {OUTSIDE}"),
        ({"Mauve": []}, "$c does not read as Color: 'Mauve' is not a constructor"),
    ],
    ids=["position-past-the-end", "real-position", "tensor", "unknown-constructor"],
)
def test_a_compiled_program_refuses_a_family_datum_that_does_not_inhabit_its_family(
    compiled: str, datum: object, detail: str
) -> None:
    morphism = _morphism(FAMILY_SOURCES[compiled], compiled)
    with pytest.raises(ExecutionFailure) as raised:
        _joint(morphism, datum)
    assert _refusal(raised) == ("qiec-run-argument", PROGRAM_LINE)
    assert str(raised.value) == (
        f"parameter 'c' of program 'p' does not inhabit Color: {detail}"
    )


@pytest.mark.parametrize("compiled", ["checked", "native"])
def test_a_compiled_program_refuses_a_family_inside_a_record_outside_its_positions(
    compiled: str,
) -> None:
    morphism = _morphism(RECORD_SOURCES[compiled], compiled)
    assert torch.isfinite(_joint(morphism, {"a": 0.0, "k": 1})).all()
    with pytest.raises(ExecutionFailure) as raised:
        _joint(morphism, {"a": 0.0, "k": 5})
    assert _refusal(raised) == ("qiec-run-argument", PROGRAM_LINE)
    assert str(raised.value) == (
        "parameter 'c' of program 'p' does not inhabit {a : Real, k : Color}: "
        f"$c.k does not read as Color: 5 {OUTSIDE}"
    )


@pytest.mark.parametrize("compiled", ["checked", "native"])
def test_a_compiled_program_refuses_a_tensor_of_a_family_outside_its_positions(
    compiled: str,
) -> None:
    morphism = _morphism(TENSOR_SOURCES[compiled], compiled)
    assert torch.isfinite(_joint(morphism, [{"Green": []}, 2])).all()
    with pytest.raises(ExecutionFailure) as raised:
        _joint(morphism, [{"Green": []}, 3])
    assert _refusal(raised) == ("qiec-run-argument", PROGRAM_LINE)
    assert str(raised.value) == (
        "parameter 'c' of program 'p' does not inhabit Color[Fin 2]: "
        f"$c[1] does not read as Color: 3 {OUTSIDE}"
    )


@pytest.mark.parametrize("compiled", ["checked", "native"])
def test_a_compiled_program_reads_a_family_datum_that_inhabits_its_family(
    compiled: str,
) -> None:
    morphism = _morphism(FAMILY_SOURCES[compiled], compiled)
    expected = torch.distributions.Normal(
        1.0 if compiled == "checked" else 0.0, 1.0
    ).log_prob(torch.tensor(0.5))
    assert torch.allclose(_joint(morphism, {"Green": []}), expected.reshape(1))
    record = _morphism(RECORD_SOURCES[compiled], compiled)
    assert torch.isfinite(_joint(record, {"a": 0.25, "k": {"Blue": []}})).all()
    tensor = _morphism(TENSOR_SOURCES[compiled], compiled)
    assert torch.isfinite(_joint(tensor, [{"Red": []}, {"Blue": []}])).all()


@pytest.mark.parametrize("position", [0, 1, 2])
def test_every_entry_reads_a_family_given_as_its_position_by_one_rule(
    position: int,
) -> None:
    constructor = ("Red", "Green", "Blue")[position]
    program = loads(CHECKED)
    assert float(program.run("shade", position).value) == position  # type: ignore[arg-type]
    assert float(program.run("shade", torch.tensor(position)).value) == position  # type: ignore[arg-type]
    expected = torch.distributions.Normal(float(position), 1.0).log_prob(
        torch.tensor(0.5)
    )
    for compiled in ("checked", "native"):
        read = _morphism(CHECKED, compiled)
        assert torch.allclose(_joint(read, position), expected.reshape(1))
        assert torch.allclose(_joint(read, {constructor: []}), expected.reshape(1))
    assert torch.isfinite(_joint(_morphism(NATIVE, "native"), position)).all()


def test_every_entry_refuses_a_position_outside_a_family_by_one_rule() -> None:
    with pytest.raises(ExecutionFailure) as run:
        loads(CHECKED).run("shade", 3)  # type: ignore[arg-type]
    refusals = [str(run.value).removeprefix("argument 0 (c) ")]
    for compiled, source in FAMILY_SOURCES.items():
        with pytest.raises(ExecutionFailure) as raised:
            _joint(_morphism(source, compiled), 3)
        refusals.append(str(raised.value).removeprefix("parameter 'c' of program 'p' "))
    assert (
        refusals
        == [f"does not inhabit Color: $c does not read as Color: 3 {OUTSIDE}"] * 3
    )


def test_a_native_datum_given_once_per_run_is_read_with_its_run_axis() -> None:
    morphism = _morphism(NATIVE_TENSOR, "native")
    each = [[{"Red": []}, {"Blue": []}]]
    assert torch.isfinite(_joint(morphism, each)).all()
    assert torch.isfinite(_joint(morphism, [[{"Red": []}, 2]])).all()
    with pytest.raises(ExecutionFailure) as raised:
        _joint(morphism, [[{"Red": []}, 3]])
    assert _refusal(raised) == ("qiec-run-argument", PROGRAM_LINE)
    assert str(raised.value).startswith(
        "parameter 'c' of program 'p' does not inhabit Color[Fin 1, Fin 2]: "
        "$c[0][1] does not read as Color: "
    )


SIZED = """family Measurement(position : Nat) : Type
    constructor measured[n : Nat] : Real -> Measurement(n)

object Out : Real 1
program p[n : Nat](xs : Real[Fin n], m : Measurement(n)) : n -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    return b
export p
"""


@pytest.mark.parametrize("extent", [2, 3])
def test_a_native_datum_is_read_at_the_extents_its_binding_fixes(extent: int) -> None:
    with pytest.raises(ExecutionFailure) as raised:
        Model(SIZED).bind({"xs": torch.zeros(extent), "m": 3}).trace(
            {"b": torch.tensor([0.25])}
        )
    assert _refusal(raised) == ("qiec-run-argument", 5)
    assert str(raised.value) == (
        f"parameter 'm' of program 'p' does not inhabit Measurement[{extent}]: "
        f"$m does not read as Measurement[{extent}]: a family value is a JSON "
        "object with one key, a constructor: measured"
    )
