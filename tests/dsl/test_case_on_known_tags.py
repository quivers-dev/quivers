"""A callee's ``case`` on a value whose tag is known runs on the compiled runtime.

A program let that builds an element of a positional sum or a constructor
of a family is held as its construction where a later call is analyzed,
and a callee that builds such a value itself holds it the same way. A
``case`` on it in a pure callee takes the branch at the value's tag, its
binder or fields read as the value's, so the program compiles and a host
run returns what the reference machine returns. A ``case`` on a value whose
tag is chosen at run time is refused at the call, naming why, and the
program runs on the reference machine.
"""

from __future__ import annotations

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.effects.checked_program import CheckedProgram
from quivers.inference.trace import trace

HEAD = """\
object Row : FinSet 1
object Out : Real 1

family Choice : Type
    constructor Left : Real -> Choice
    constructor Right : Int -> Choice

define pick(s : Real + Int) : Real !{} =
    case s
        inj[0](r) =>
            return r
        inj[1](n) =>
            return real(n)

define choose(c : Choice) : Real !{} =
    case c
        Left(r) =>
            return r
        Right(n) =>
            return real(n)

"""


def _let_passed(value: str, callee: str) -> str:
    """A program that binds a value by a let and passes it to a callee.

    Parameters
    ----------
    value : str
        The bound value.
    callee : str
        The computation the value is passed to.

    Returns
    -------
    str
        The module.
    """
    return (
        HEAD
        + f"""program out(a : Real) : Row -> Out
    let s = {value}
    let r <- {callee}(s)
    let t = r + a
    return t

export out
"""
    )


def _built_in_callee(value: str, callee: str) -> str:
    """A program whose callee builds the value it takes apart.

    Parameters
    ----------
    value : str
        The value the callee builds from its parameter ``a``.
    callee : str
        The computation that takes the value apart.

    Returns
    -------
    str
        The module.
    """
    return (
        HEAD
        + f"""define built(a : Real) : Real !{{}} =
    let s = {value}
    let r <- {callee}(s)
    return r + a

program out(a : Real) : Row -> Out
    let t <- built(a)
    return t

export out
"""
    )


def _returned_by_callee(value: str, callee: str) -> str:
    """A program that takes apart a value another call returns.

    Parameters
    ----------
    value : str
        The value the first callee returns.
    callee : str
        The computation the value is passed to.

    Returns
    -------
    str
        The module.
    """
    type_ = "Choice" if callee == "choose" else "Real + Int"
    return (
        HEAD
        + f"""define made(a : Real) : {type_} !{{}} =
    return {value}

program out(a : Real) : Row -> Out
    let s <- made(a)
    let r <- {callee}(s)
    let t = r + a
    return t

export out
"""
    )


#: Each value, the callee taking it apart, and ``out(0.5)``.
VALUES = {
    "sum at 0": ("(inj[0](2.0 + a) : Real + Int)", "pick", 3.0),
    "sum at 1": ("(inj[1](3) : Real + Int)", "pick", 3.5),
    "constructor Left": ("Choice.Left(2.0 + a)", "choose", 3.0),
    "constructor Right": ("Choice.Right(3)", "choose", 3.5),
}

SOURCES = {
    "let passed": _let_passed,
    "built in the callee": _built_in_callee,
    "returned by a callee": _returned_by_callee,
}


def _host_value(morphism: MonadicProgram, a: float) -> float:
    """The value a host run of the program returns.

    Parameters
    ----------
    morphism : MonadicProgram
        The compiled program.
    a : float
        Its parameter.

    Returns
    -------
    float
        The program's output.
    """
    output = trace(
        morphism,
        torch.zeros(1, 1),
        observations={"a": torch.tensor(a, dtype=torch.float64)},
    ).output
    assert isinstance(output, torch.Tensor)
    return float(output.flatten()[0])


@pytest.mark.parametrize("source", sorted(SOURCES))
@pytest.mark.parametrize("form", sorted(VALUES))
def test_a_case_on_a_known_tag_compiles_and_runs_its_branch(
    form: str, source: str
) -> None:
    value, callee, expected = VALUES[form]
    module = loads(SOURCES[source](value, callee))
    morphism = module.morphism
    assert isinstance(morphism, MonadicProgram)
    assert not isinstance(morphism, CheckedProgram), getattr(morphism, "refusal", None)
    assert _host_value(morphism, 0.5) == pytest.approx(expected, rel=1e-12)
    assert float(torch.as_tensor(module.run("out", 0.5).value)) == pytest.approx(
        expected, rel=1e-12
    )


def test_a_case_on_a_nested_sum_takes_both_branches() -> None:
    source = (
        HEAD
        + """define inner(s : Real + (Int + Real)) : Real !{} =
    case s
        inj[0](r) =>
            return r
        inj[1](rest) =>
            case rest
                inj[0](n) =>
                    return real(n) * 10.0
                inj[1](x) =>
                    return x * 100.0

program out(a : Real) : Row -> Out
    let s = (inj[1]((inj[1](a) : Int + Real)) : Real + (Int + Real))
    let r <- inner(s)
    return r

export out
"""
    )
    module = loads(source)
    morphism = module.morphism
    assert isinstance(morphism, MonadicProgram)
    assert not isinstance(morphism, CheckedProgram), getattr(morphism, "refusal", None)
    assert _host_value(morphism, 0.5) == pytest.approx(50.0, rel=1e-12)


def test_a_case_on_a_sum_inside_a_product_takes_its_branch() -> None:
    source = (
        HEAD
        + """define second(p : Real * (Real + Int)) : Real !{} =
    let (x, s) = p
    case s
        inj[0](r) =>
            return r + x
        inj[1](n) =>
            return real(n) + x

program out(a : Real) : Row -> Out
    let p = (a, (inj[1](4) : Real + Int))
    let r <- second(p)
    return r

export out
"""
    )
    module = loads(source)
    morphism = module.morphism
    assert isinstance(morphism, MonadicProgram)
    assert not isinstance(morphism, CheckedProgram), getattr(morphism, "refusal", None)
    assert _host_value(morphism, 0.5) == pytest.approx(4.5, rel=1e-12)


def test_a_callee_rebinding_a_name_the_value_reads_does_not_capture_it() -> None:
    source = (
        HEAD
        + """define rebinds(s : Real + Int, k : Real) : Real !{} =
    let a = k * 100.0
    case s
        inj[0](r) =>
            return r + a
        inj[1](n) =>
            return real(n) + a

program out(a : Real) : Row -> Out
    let s = (inj[0](2.0 * a) : Real + Int)
    let r <- rebinds(s, a)
    return r

export out
"""
    )
    module = loads(source)
    morphism = module.morphism
    assert isinstance(morphism, MonadicProgram)
    assert not isinstance(morphism, CheckedProgram), getattr(morphism, "refusal", None)
    assert _host_value(morphism, 0.5) == pytest.approx(51.0, rel=1e-12)


#: A callee that scores, then takes its argument apart.
SCORING = (
    HEAD
    + """instance score : Score

define scored(c : Choice, w : Real) : Real !{score} =
    perform score.add(weight(w))
    case c
        Left(x) =>
            return x * 2.0
        Right(n) =>
            return real(n)

program out(a : Real) : Row -> Out
    let c = Choice.Left(2.0 + a)
    let r <- scored(c, a)
    return r

export out
"""
)


def test_a_scoring_callee_takes_a_case_on_a_known_tag() -> None:
    morphism = loads(SCORING).morphism
    assert isinstance(morphism, MonadicProgram)
    assert not isinstance(morphism, CheckedProgram), getattr(morphism, "refusal", None)
    recorded = trace(
        morphism,
        torch.zeros(1, 1),
        observations={"a": torch.tensor(0.5, dtype=torch.float64)},
    )
    assert isinstance(recorded.output, torch.Tensor)
    assert float(recorded.output.flatten()[0]) == pytest.approx(5.0, rel=1e-12)
    assert recorded.log_joint is not None
    assert float(recorded.log_joint.sum()) == pytest.approx(0.5, rel=1e-12)


def test_a_case_on_a_tag_chosen_at_run_time_is_refused_at_the_call() -> None:
    source = (
        HEAD
        + """program out(a : Real, c : Choice) : Row -> Out
    let r <- choose(c)
    let t = r + a
    return t

export out
"""
    )
    morphism = loads(source).morphism
    assert isinstance(morphism, CheckedProgram)
    assert (
        "`let r <- choose(...)` branches on a family value with `case` in `choose`"
        in str(morphism.refusal)
    )
