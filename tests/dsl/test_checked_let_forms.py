"""Every form of a let expression, wherever a program may write one.

A let compiler that lacks a case for a form refuses a program the checker
accepted. Each case here names the form it writes, a table of the forms is
held to the syntax tree's own variants, and the joint density of each
program is pinned on both runtimes to the one computed directly in PyTorch.
"""

from __future__ import annotations

from collections.abc import Iterator

import didactic.api as dx
import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads, parse
from quivers.dsl.ast_nodes import (
    LetExprCaseValue,
    LetExprNode,
    LetExprProjection,
    Module,
    QiecConstructorValue,
)
from quivers.dsl.compiler import CompileError, Compiler
from quivers.dsl.compiler.programs import _CHECKED_FORMS
from quivers.effects.checked_program import CheckedProgram
from quivers.program import Program
from quivers.transpile import UnsupportedConstruct, transpile

_SOURCE = """
object Resp : FinSet 3
object Values : Real 1
{declarations}
{alias}
program model(a : Real[Fin 3, Fin 3], v : Real[Fin 3]) : Resp -> {codomain}
    let s <- sample HalfNormal(scale=1.0)
    {body}
    return y

export model
"""

_OBSERVE = "\n    observe y : Resp <- Normal(loc=mu, scale=s)"

_A = torch.tensor(
    [[2.0, 0.6, 0.2], [0.6, 1.5, 0.3], [0.2, 0.3, 1.2]], dtype=torch.float64
)
_V = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
_Y = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
_S = 0.7

_SCALED = """
define scaled(k : Real, x : Real) : Real !{} =
    return k * x
"""

_DIVIDED = """
record Pair {l : Real, m : Real}

define divided(p : Pair, x : Real) : Real !{} =
    return p.l / p.m * x
"""

_LONE = """
record Lone {k : Real}

define lone(p : Lone, x : Real) : Real !{} =
    return p.k * x
"""

_TWICE = """
define twice(x : Real[Fin 3]) : Real[Fin 3] !{} =
    return 2.0 * x
"""

_SUB = """
program sub(a : Real[Fin 3, Fin 3], v : Real[Fin 3]) : Resp -> Values
    let m = slogdet(a).logabs * v
    return m
"""

_EIGENVALUES = torch.linalg.eigvalsh(_A)
_LOG_DETERMINANT = torch.linalg.slogdet(_A).logabsdet
_TRIANGLE = torch.linalg.qr(_A).R.diagonal()

#: A body that writes a field of an expression, its declarations, the mean it
#: gives, and whether the compiled runtime runs its steps itself.
_PROJECTIONS: dict[str, tuple[str, str, torch.Tensor, bool]] = {
    "whole": ("let mu = eigh(a).values" + _OBSERVE, "", _EIGENVALUES, True),
    "argument-of-a-builtin": (
        "let mu = diagonal(qr(a).r)" + _OBSERVE,
        "",
        _TRIANGLE,
        True,
    ),
    "operand": (
        "let mu = slogdet(a).logabs * v + s" + _OBSERVE,
        "",
        _LOG_DETERMINANT * _V + _S,
        True,
    ),
    "record-literal": ("let mu = {l = v, m = 2.0}.l" + _OBSERVE, "", _V, True),
    "marginalized-block": (
        "let p = [0.4, 0.6]\n"
        "    marginalize c : Coin <- Categorical(probs=p)\n"
        "        let mu = slogdet(a).logabs * v\n"
        "        observe y : Resp <- Normal(loc=mu, scale=s)",
        "object Coin : FinSet 2",
        _LOG_DETERMINANT * _V,
        True,
    ),
    "argument-of-a-call": (
        "let mu <- twice(eigh(a).values)" + _OBSERVE,
        _TWICE,
        2.0 * _EIGENVALUES,
        True,
    ),
    "drawn-program": (
        "let mu <- program sub(a, v)" + _OBSERVE,
        _SUB,
        _LOG_DETERMINANT * _V,
        True,
    ),
    "traverse-constant": (
        "let mu <- traverse(v, x -> scaled(slogdet(a).logabs, x))" + _OBSERVE,
        _SCALED,
        _LOG_DETERMINANT * _V,
        True,
    ),
    "traverse-item": (
        "let mu <- traverse(v, x -> scaled({l = x, m = 2.0}.l, x))" + _OBSERVE,
        _SCALED,
        _V * _V,
        True,
    ),
    "traverse-record": (
        "let mu <- traverse(v, x -> divided({m = s, l = x}, 3.0))" + _OBSERVE,
        _DIVIDED,
        3.0 * _V / _S,
        True,
    ),
    "traverse-lone-field": (
        "let mu <- traverse(v, x -> lone({k = x}, s))" + _OBSERVE,
        _LONE,
        _S * _V,
        True,
    ),
    "traverse-source": (
        "let mu <- traverse(eigh(a).values, x -> scaled(x, 2.0))" + _OBSERVE,
        _SCALED,
        2.0 * _EIGENVALUES,
        True,
    ),
    "traverse-source-and-record": (
        "let mu <- traverse(eigh(a).values, x -> divided({m = s, l = x}, 3.0))"
        + _OBSERVE,
        _DIVIDED,
        3.0 * _EIGENVALUES / _S,
        True,
    ),
    "draw-argument": (
        "observe y : Resp <- Normal(loc=eigh(a).values, scale=s)",
        "",
        _EIGENVALUES,
        False,
    ),
    "in-a-draw-argument": (
        "observe y : Resp <- Normal(loc=slogdet(a).logabs * v, scale=s)",
        "",
        _LOG_DETERMINANT * _V,
        False,
    ),
}

#: The other forms the let compiler reads from their checked types.
_OTHERS: dict[str, tuple[str, str, torch.Tensor, bool]] = {
    "case": (
        "let f = case { none => 0.5, some(x) => x }\n    let mu = v" + _OBSERVE,
        "",
        _V,
        False,
    ),
    "injection": (
        "let k : <none, some : Real> = <some = 0.3>\n    let mu = v" + _OBSERVE,
        "",
        _V,
        True,
    ),
    "tabulation": ("let mu = for i : Fin 3. 2.0 * v[i]" + _OBSERVE, "", 2 * _V, True),
    "reduction": (
        "let mu = v * (sum over i : Fin 3. v[i])" + _OBSERVE,
        "",
        _V * _V.sum(),
        True,
    ),
    "kernel-with-statics": (
        "let mu = 2.0 * reindex_axis[Fin 3](v, axis=0)" + _OBSERVE,
        "",
        2 * _V,
        True,
    ),
    "kernel-with-statics-drawn": (
        "observe y : Resp <- Normal(loc=reindex_axis[Fin 3](v, axis=0), scale=s)",
        "",
        _V,
        False,
    ),
}

_CASES = {**_PROJECTIONS, **_OTHERS}


def _source(name: str, *, interpreted: bool = False) -> str:
    """The program of a case.

    Parameters
    ----------
    name : str
        The case.
    interpreted : bool
        Whether its codomain is a name for a type, which interpretation of
        the module resolves.

    Returns
    -------
    str
        The source.
    """
    body, declarations, _, _ = _CASES[name]
    return (
        _SOURCE.replace("{body}", body)
        .replace("{declarations}", declarations)
        .replace("{alias}", "family Measurement : Type = Real\n" if interpreted else "")
        .replace("{codomain}", "Measurement" if interpreted else "Values")
    )


def _log_joint(mean: torch.Tensor) -> float:
    """The joint log density at the test point, computed in PyTorch.

    Parameters
    ----------
    mean : torch.Tensor
        The observation's mean.

    Returns
    -------
    float
        The density.
    """
    prior = torch.distributions.HalfNormal(torch.tensor(1.0, dtype=torch.float64))
    return float(
        prior.log_prob(torch.tensor(_S, dtype=torch.float64))
        + torch.distributions.Normal(mean, _S).log_prob(_Y).sum()
    )


def _scored(program: Program) -> float:
    """The joint log density a program's morphism gives at the test point.

    Parameters
    ----------
    program : Program
        The compiled program.

    Returns
    -------
    float
        The density.
    """
    model = program.morphism
    assert isinstance(model, MonadicProgram)
    values = {"y": _Y, "s": torch.tensor([_S], dtype=torch.float64), "a": _A, "v": _V}
    return float(model.log_joint(torch.zeros(1, 1), values))


def _forms(source: str) -> Iterator[LetExprNode]:
    """Every let expression a module writes.

    Parameters
    ----------
    source : str
        The module's text.

    Yields
    ------
    LetExprNode
        Each node.
    """
    pending: list[Module | dx.Model | tuple] = [parse(source)]
    while pending:
        node = pending.pop()
        if isinstance(node, tuple):
            pending.extend(node)
        elif isinstance(node, dx.Model):
            if isinstance(node, LetExprNode):
                yield node
            pending.extend(getattr(node, name) for name in type(node).__field_specs__)


def test_the_cases_write_every_form_read_from_its_checked_type() -> None:
    """Each form the let compiler refuses is in a program that runs."""
    written = {type(node) for name in _CASES for node in _forms(_source(name))}
    assert set(_CHECKED_FORMS) <= written
    assert all(
        any(isinstance(node, LetExprProjection) for node in _forms(_source(name)))
        for name in _PROJECTIONS
        if name not in {"traverse-record", "traverse-lone-field"}
    )
    assert {LetExprCaseValue, QiecConstructorValue} <= written


@pytest.mark.parametrize("name", sorted(_CASES))
def test_a_form_has_its_value_on_both_runtimes(name: str) -> None:
    """The density on each runtime is the one PyTorch computes."""
    _, _, mean, compiled = _CASES[name]
    source = _source(name)
    expected = _log_joint(mean)
    program = loads(source)
    assert isinstance(program.morphism, CheckedProgram) != compiled
    assert _scored(program) == pytest.approx(expected, abs=1e-10)
    assert _scored(Compiler(parse(source)).compile()) == pytest.approx(
        expected, abs=1e-10
    )
    run = program.run(
        "model",
        tuple(map(tuple, _A.tolist())),
        tuple(_V.tolist()),
        data={"y": tuple(_Y.tolist())},
        sites={"s": _S},
        seed=0,
    )
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("target", ["stan", "turing"])
@pytest.mark.parametrize("name", sorted(_CASES))
def test_a_parsed_module_reaches_its_target(name: str, target: str) -> None:
    """A target renders the program or refuses a construct of its own.

    A module that names a type is checked before a target reads it, so a
    form the let compiler lacks would be refused there for every target.
    """
    source = _source(name, interpreted=True)
    try:
        rendered = transpile(parse(source), target=target)
    except UnsupportedConstruct:
        assert name in _REFUSED_BY_A_TARGET
    else:
        assert rendered


#: The cases a target has no spelling for.
_REFUSED_BY_A_TARGET = {
    "draw-argument",
    "in-a-draw-argument",
    "injection",
    "marginalized-block",
}


def test_a_body_with_no_checked_form_refuses_one_where_it_is_written() -> None:
    """The refusal quotes the expression and its position."""
    source = (
        "composition paired [level=magmoid]\n"
        "    tensor_op(a, b) = {l = a, m = b}.l * b\n"
        "    join(t) = sum(t)\n"
        "\n"
        "object Resp : FinSet 3\n"
    )
    with pytest.raises(CompileError, match=r"`\{l = a, m = b\}\.l`") as refused:
        Compiler(parse(source)).compile()
    assert refused.value.line == 2
