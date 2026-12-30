"""A program that ends in a computation, drawn by a program or a definition.

A program returns names, a value, or the result of a final ``case`` or
pattern binding. Drawing the program runs its body in the caller, whichever
way it ends, so the caller receives what the body written in place returns,
on the reference machine and on the compiled program alike. The names the
final computation binds are the draw's own and never the caller's.
"""

from __future__ import annotations

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.compiler import CompileError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.inference.trace import Trace, trace
from quivers.qiec.execution import ProgramAborted

HEAD = """\
object Row : FinSet 1
object Two : FinSet 2
object Out : Real 1

"""

#: The ways a body over `p` returns `2 p + 1`.
BODIES = {
    "value": """\
    let s = p * 2.0
    return s + 1.0
""",
    "case": """\
    let s = (inj[0](p * 2.0) : Real + Int)
    case s
        inj[0](r) =>
            return r + 1.0
        inj[1](n) =>
            return real(n)
""",
    "pattern": """\
    let s = {a = p * 2.0, b = 1.0}
    let {a = x, b = y} = s
    return x + y
""",
}

#: The caller's names are the body's own, so a name that leaked would be
#: read or bound twice.
CALLER = """\
program out(p : Real) : Row -> Out
    let s = p * 10.0
    let r = 100.0
    let x = 200.0
    let t <- program part{statics}(s)
    return t + r + x + p

export out
"""

LATENT = """\
    let z <- sample Normal(loc=p, scale=1.0)
    let s = (inj[0](z * 2.0) : Real + Int)
    case s
        inj[0](r) =>
            return r + 1.0
        inj[1](n) =>
            return real(n)
"""


def _run(source: str, **values: float) -> Trace:
    """Trace the exported program at given values.

    Parameters
    ----------
    source : str
        The module.
    **values : float
        The value of each parameter and latent.

    Returns
    -------
    Trace
        The trace.
    """
    morphism = loads(source).morphism
    assert isinstance(morphism, MonadicProgram)
    return trace(
        morphism,
        torch.zeros(1, 1),
        observations={
            name.replace("__", "$"): torch.tensor([value], dtype=torch.float64)
            if name.endswith("z")
            else torch.tensor(value, dtype=torch.float64)
            for name, value in values.items()
        },
    )


def _compiled(source: str, **values: float) -> float:
    """The value the exported program returns at given values.

    Parameters
    ----------
    source : str
        The module.
    **values : float
        The value of each parameter and latent.

    Returns
    -------
    float
        The returned number.
    """
    output = _run(source, **values).output
    assert isinstance(output, torch.Tensor)
    return float(output.flatten()[0])


def _machine(source: str, value: float) -> float:
    """The value the reference machine returns for ``out`` at a parameter.

    Parameters
    ----------
    source : str
        The module.
    value : float
        The parameter.

    Returns
    -------
    float
        The returned number.
    """
    return float(torch.as_tensor(loads(source).run("out", value).value).flatten()[0])


@pytest.mark.parametrize(
    ("binders", "domain", "statics"),
    [("", "Row", ""), ("[A : FinSet]", "A", "[Row]"), ("[k : Nat]", "Row", "[2]")],
    ids=["plain", "object", "size"],
)
@pytest.mark.parametrize("form", sorted(BODIES))
def test_a_drawing_program_receives_the_result(
    form: str, binders: str, domain: str, statics: str
) -> None:
    source = (
        HEAD
        + f"program part{binders}(p : Real) : {domain} -> Out\n"
        + BODIES[form]
        + "\n"
        + CALLER.format(statics=statics)
    )
    # The body at 5 is 11, and the caller adds 100, 200 and 0.5.
    assert _machine(source, 0.5) == pytest.approx(311.5, rel=1e-12)
    assert _compiled(source, p=0.5) == pytest.approx(311.5, rel=1e-12)


@pytest.mark.parametrize("form", sorted(BODIES))
def test_the_body_written_in_place_returns_the_same(form: str) -> None:
    source = (
        HEAD + "program out(p : Real) : Row -> Out\n" + BODIES[form] + "\nexport out\n"
    )
    assert _machine(source, 5.0) == pytest.approx(11.0, rel=1e-12)
    assert _compiled(source, p=5.0) == pytest.approx(11.0, rel=1e-12)


@pytest.mark.parametrize(
    ("binders", "domain", "statics"),
    [("", "Row", ""), ("[A : FinSet]", "A", "[Row]"), ("[k : Nat]", "Row", "[2]")],
    ids=["plain", "object", "size"],
)
@pytest.mark.parametrize("form", sorted(BODIES))
def test_a_definition_receives_the_result(
    form: str, binders: str, domain: str, statics: str
) -> None:
    source = (
        HEAD
        + f"program part{binders}(p : Real) : {domain} -> Out\n"
        + BODIES[form]
        + f"\ndefine out = part{statics}(v)\n\nexport out\n"
    )
    assert _compiled(source, v=5.0) == pytest.approx(11.0, rel=1e-12)


@pytest.mark.parametrize("form", ["case", "pattern"])
def test_two_draws_and_a_nested_draw_keep_their_names_apart(form: str) -> None:
    source = (
        HEAD
        + "program part(p : Real) : Row -> Out\n"
        + BODIES[form]
        + """
program middle(p : Real) : Row -> Out
    let t <- program part(p)
    let u <- program part(t)
    return u + t

program out(p : Real) : Row -> Out
    let t <- program middle(p)
    let u <- program part(t)
    return u

export out
"""
    )
    # part 1 = 3 and part 3 = 7, so middle 1 = 10 and part 10 = 21.
    assert _machine(source, 1.0) == pytest.approx(21.0, rel=1e-12)
    assert _compiled(source, p=1.0) == pytest.approx(21.0, rel=1e-12)


def test_a_literal_argument_reaches_the_final_computation() -> None:
    source = (
        HEAD
        + """\
program part(p : Real) : Row -> Out
    let s = (inj[0](1.0) : Real + Int)
    case s
        inj[0](r) =>
            return r + p
        inj[1](n) =>
            return real(n)

program out(q : Real) : Row -> Out
    let t <- program part(2.5)
    return t + q

export out
"""
    )
    assert _machine(source, 4.0) == pytest.approx(7.5, rel=1e-12)
    assert _compiled(source, q=4.0) == pytest.approx(7.5, rel=1e-12)


def test_a_static_argument_reaches_the_types_of_the_final_computation() -> None:
    source = (
        HEAD
        + """\
program part[k : Nat](p : Real) : Row -> Out
    let s = (inj[0](p) : Real + Int)
    case s
        inj[0](r) =>
            let u = (inj[0](r + 1.0) : Real + Fin k)
            case u
                inj[0](v) =>
                    return v
                inj[1](i) =>
                    return 0.0
        inj[1](n) =>
            return real(n)

program out(p : Real) : Row -> Out
    let t <- program part[2](p)
    return t

export out
"""
    )
    assert _machine(source, 0.5) == pytest.approx(1.5, rel=1e-12)
    assert _compiled(source, p=0.5) == pytest.approx(1.5, rel=1e-12)


def test_a_latent_before_the_final_computation_scores_as_in_place() -> None:
    placed = _run(
        HEAD + "program out(p : Real) : Row -> Out\n" + LATENT + "\nexport out\n",
        p=0.5,
        z=0.25,
    )
    drawn = _run(
        HEAD
        + "program part(p : Real) : Row -> Out\n"
        + LATENT
        + """
program out(p : Real) : Row -> Out
    let t <- program part(p)
    return t

export out
""",
        p=0.5,
        t__z=0.25,
    )
    assert placed.log_joint is not None and drawn.log_joint is not None
    assert isinstance(placed.output, torch.Tensor)
    assert isinstance(drawn.output, torch.Tensor)
    assert float(placed.output.flatten()[0]) == pytest.approx(1.5, rel=1e-12)
    assert float(drawn.output.flatten()[0]) == pytest.approx(1.5, rel=1e-12)
    # log N(0.25; 0.5, 1) = -(0.25 ** 2) / 2 - log(2 pi) / 2
    expected = -0.03125 - 0.9189385332046727
    assert float(placed.log_joint) == pytest.approx(expected, rel=1e-6)
    assert float(drawn.log_joint) == pytest.approx(expected, rel=1e-6)


def test_a_final_branch_that_aborts_stops_the_drawing_program() -> None:
    source = """\
object Row : FinSet 1
object Out : Real 1

family Answer : Type
    constructor Ok : Real -> Answer
    constructor Missing : Answer

instance stop : Abort[Answer]

define pick(x : Real) : Answer !{} =
    if x > 0.0 then
        return Ok(x)
    else
        return Missing

program part(x : Real) : Row -> Out
    let r <- pick(x)
    case r
        Ok(v) =>
            return v
        Missing =>
            perform stop.abort[Real](Missing)

program out(p : Real) : Row -> Out
    let t <- program part(p)
    return t + 1.0

export out
"""
    assert _machine(source, 2.0) == pytest.approx(3.0, rel=1e-12)
    assert _compiled(source, p=2.0) == pytest.approx(3.0, rel=1e-12)
    with pytest.raises(ProgramAborted, match="Missing"):
        _compiled(source, p=-1.0)


def test_the_final_computation_does_not_capture_a_name_of_the_caller() -> None:
    source = (
        HEAD
        + "program part(p : Real) : Row -> Out\n"
        + BODIES["case"].replace("return r + 1.0", "return r + scale")
        + """
program out(p : Real) : Row -> Out
    let scale = 7.0
    let t <- program part(p)
    return t + scale

export out
"""
    )
    with pytest.raises(QiecDiagnosticError, match="scale"):
        loads(source)


def test_a_pattern_of_two_names_is_refused_at_the_draw() -> None:
    source = (
        HEAD
        + "program part(p : Real) : Row -> Out\n"
        + BODIES["case"]
        + """
program out(p : Real) : Row -> Out
    let (a, b) <- program part(p)
    return a + b

export out
"""
    )
    with pytest.raises(QiecDiagnosticError, match="destructures 2 names"):
        loads(source)


def test_a_draw_over_a_plate_is_refused_naming_the_final_computation() -> None:
    source = (
        HEAD
        + "program part(p : Real) : Row -> Out\n"
        + BODIES["case"]
        + """
program out(p : Real) : Row -> Out
    let ts : Two <- program part(p)
    return ts[0]

export out
"""
    )
    with pytest.raises(CompileError, match="ends in a computation") as raised:
        loads(source)
    assert "return$value" not in str(raised.value)
