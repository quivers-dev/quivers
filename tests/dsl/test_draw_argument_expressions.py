"""An argument of a draw is the value the same text is in a ``let``.

Each case writes an expression as an argument and as the value of a ``let``
the draw reads, and compares the two on the compiled runtime and on the
reference machine.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.dsl import (
    ParseError,
    QiecDiagnosticError,
    loads,
    lower_flat_to_qiec,
    parse,
)
from quivers.dsl.ast_nodes import (
    DrawArg,
    DrawArgDist,
    DrawArgIndex,
    DrawArgList,
    DrawArgName,
    DrawArgNamed,
    DrawArgScalar,
    DrawArgValue,
    ObserveStep,
    ProgramDecl,
)
from quivers.dsl.emit import module_to_source
from quivers.dsl.modules import interpret_source
from quivers.qiec.program_runtime import run_program
from quivers.transpile import UnsupportedConstruct, transpile

_TABLE = [0.5, 1.0, 2.0]
_A = 0.7
_Y = 3.0


def _source(draw: str, *, before: str = "") -> str:
    """A program observing ``y`` from a draw, after a step.

    Parameters
    ----------
    draw : str
        The distribution, with its arguments.
    before : str
        A step before the observation.

    Returns
    -------
    str
        The module.
    """
    step = f"    {before}\n" if before else ""
    return f"""object Out : Real 1

define twice(x : Real) : Real !{{}} =
    return x * 2.0

program out(w : Real[Fin 3], a : Real, i : Fin 3) : Out -> Out
{step}    observe y <- {draw}
    return y

export out
"""


def _compiled(source: str) -> float:
    """The log joint on the compiled runtime.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    float
        The log joint at the observation.
    """
    data = {
        "w": torch.tensor(_TABLE),
        "a": torch.tensor(_A),
        "i": torch.tensor(2),
        "y": torch.tensor([_Y]),
    }
    return float(loads(source).morphism.log_joint(torch.zeros(1, 1), data))


def _reference(source: str) -> float:
    """The log joint on the reference machine.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    float
        The log joint at the observation.
    """
    module = lower_flat_to_qiec(
        interpret_source(source), module_name="m", file_path="m.qvr"
    )
    data = {"out": [0.0], "w": _TABLE, "a": _A, "i": 2, "y": _Y}
    return float(run_program(module, "out", data=data, sites={}).log_joint)


def _normal(loc: float) -> float:
    """The unit normal's log density at the observation."""
    return -0.5 * (_Y - loc) ** 2 - 0.5 * math.log(2.0 * math.pi)


_VALUES = {
    "w[i] + 1.0": 3.0,
    "-w[i]": -2.0,
    "(w[i])": 2.0,
    "sum(for k : Fin 3. w[k])": 3.5,
    "exp(a) * 2.0": 2.0 * math.exp(_A),
    "twice(a)": 1.4,
    "twice(a) + 1.0": 2.4,
    "exp(twice(a))": math.exp(1.4),
    "twice(twice(a) * w[i])": 5.6,
}


@pytest.mark.parametrize("value", _VALUES)
def test_a_computed_argument_is_the_value_its_let_is(value: str) -> None:
    """Both spellings score the location the expression has.

    Parameters
    ----------
    value : str
        The expression.
    """
    written = _source(f"Normal(loc={value}, scale=1.0)")
    bound = _source("Normal(loc=m, scale=1.0)", before=f"let m = {value}")
    expected = pytest.approx(_normal(_VALUES[value]), abs=1e-5)
    for score in (_compiled, _reference):
        assert score(written) == expected
        assert score(bound) == expected


def test_a_function_the_program_binds_is_called_in_an_argument() -> None:
    source = _source(
        "Normal(loc=shift(a), scale=1.0)", before="let shift = x -> x + 1.0"
    )
    assert _compiled(source) == pytest.approx(_normal(1.7), abs=1e-5)
    assert _reference(source) == pytest.approx(_normal(1.7), abs=1e-5)


def test_the_components_of_a_mixture_take_computed_arguments() -> None:
    """The arguments of a nested distribution are values too."""
    source = _source(
        "Mixture(weights=[0.25 * 1.0, 0.5 + 0.25], "
        "components=[Normal(loc=a + 1.0, scale=1.0), "
        "Normal(loc=twice(a), scale=exp(0.0))])"
    )
    density = 0.25 * math.exp(_normal(1.7)) + 0.75 * math.exp(_normal(1.4))
    assert _compiled(source) == pytest.approx(math.log(density), abs=1e-5)
    assert _reference(source) == pytest.approx(math.log(density), abs=1e-5)


@pytest.mark.parametrize(
    ("argument", "kind"),
    [
        ("a", DrawArgName),
        ("(a)", DrawArgName),
        ("-1.5", DrawArgScalar),
        ("w[i]", DrawArgIndex),
        ("[a, 1.0]", DrawArgList),
        ("exp(a)", DrawArgDist),
        ("factor", DrawArgName),
        ("w[i] + 1.0", DrawArgValue),
        ("-a", DrawArgValue),
        ("{q = a}", DrawArgValue),
    ],
)
def test_an_argument_parses_to_its_form_and_is_emitted(
    argument: str, kind: type[DrawArg]
) -> None:
    """Only an expression with no form of its own is a value argument.

    Parameters
    ----------
    argument : str
        The argument.
    kind : type[DrawArg]
        The node it parses to.
    """
    module = parse(_source(f"Normal(loc={argument}, scale=1.0)"))
    (program,) = [item for item in module.statements if isinstance(item, ProgramDecl)]
    (step,) = [item for item in program.draws if isinstance(item, ObserveStep)]
    assert step.args is not None
    located = step.args[0]
    assert isinstance(located, DrawArgNamed)
    assert isinstance(located.value, kind)
    emitted = module_to_source(module)
    written = "a" if argument == "(a)" else argument
    assert f"loc={written}," in emitted
    assert module_to_source(parse(emitted)) == emitted


@pytest.mark.parametrize("name", ["case", "factor", "for", "not"])
def test_a_reserved_word_can_prefix_a_draw_argument_name(name: str) -> None:
    """A keyword can begin a name, though it cannot be one itself.

    Parameters
    ----------
    name : str
        The word.
    """
    with pytest.raises(ParseError, match="reserved word"):
        parse(_source(f"Normal(loc={name}, scale=1.0)", before=f"let {name} = a + 1.0"))
    name = f"{name}_value"
    source = _source(f"Normal(loc={name}, scale=1.0)", before=f"let {name} = a + 1.0")
    assert _compiled(source) == pytest.approx(_normal(1.7), abs=1e-5)


@pytest.mark.parametrize(
    ("argument", "message"),
    [
        (
            "Normal(loc=0.0, scale=1.0)",
            "a nested distribution 'Normal' fills a parameter that takes a value",
        ),
        (
            "twice(Normal(loc=0.0, scale=1.0))",
            "a nested distribution 'Normal' fills a parameter that takes a value",
        ),
        (
            "unbound(a)",
            "'unbound', called in a draw's argument, is no builtin, computation "
            "or function in scope",
        ),
        ("{q = a}", "parameter 'loc' of 'Normal' has type {q : Real}"),
    ],
)
def test_an_argument_that_is_no_number_is_refused(argument: str, message: str) -> None:
    """The refusal is at the draw and says what the argument is.

    Parameters
    ----------
    argument : str
        The argument.
    message : str
        What the diagnostic says of it.
    """
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(_source(f"Normal(loc={argument}, scale=1.0)"))
    assert message in str(refused.value)
    assert "<source>:7:4:" in str(refused.value)


@pytest.mark.parametrize("target", ["stan", "pyro", "jags", "webppl"])
def test_a_target_compiles_a_call_and_refuses_an_operator(target: str) -> None:
    """A target reads a computation's result, and has no form for an operator.

    Parameters
    ----------
    target : str
        The target.
    """
    assert transpile(parse(_source("Normal(loc=twice(a), scale=1.0)")), target=target)
    with pytest.raises(UnsupportedConstruct, match="the `loc` argument of the draw"):
        transpile(parse(_source("Normal(loc=a + 1.0, scale=1.0)")), target=target)
