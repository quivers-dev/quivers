"""Rendering of `let`-expression arithmetic and builtin calls.

Two properties are pinned per backend, built from programmatic
[`Module`][quivers.dsl.ast_nodes.module.Module] values (no parser
round-trip):

- A nested arithmetic operand keeps its grouping. ``(a + b) * c`` must
  not print as ``a + b * c`` (which reassociates under the target's
  precedence). Every backend that has a grouping construct emits the
  parentheses; the Stan and Julia renderers already did, and the
  Python / BUGS / JavaScript renderers are checked here too.
- A [`LetExprCall`][quivers.dsl.ast_nodes.let_expressions.LetExprCall]
  to a math builtin lowers to the target's own symbol (``erf`` ->
  ``torch.erf`` / ``jax.scipy.special.erf`` / ``pymc.math.erf`` /
  ``tf.math.erf``), with NumPyro emitting the import its symbol needs.
  A builtin with no mapping for a target raises rather than emit an
  undefined name.
"""

from __future__ import annotations

import re

import quivers.transpile as _transpile
from quivers.transpile import UnsupportedConstruct
from quivers.dsl.compiler.programs import _LET_EXPR_BUILTINS
from quivers.dsl.ast_nodes.declarations import (
    ExportDecl,
    ObjectDecl,
    ProgramDecl,
    TypeFromExpr,
)
from quivers.dsl.ast_nodes.expressions import ExprIdent
from quivers.dsl.ast_nodes.let_expressions import (
    LetExprBinOp,
    LetExprCall,
    LetExprNode,
    LetExprUnaryOp,
    LetExprVar,
)
from quivers.dsl.ast_nodes.module import Module
from quivers.dsl.ast_nodes.objects import (
    ContinuousConstructor,
    DiscreteConstructor,
    TypeName,
)
from quivers.dsl.ast_nodes.program_steps import (
    DrawArgName,
    DrawArgNamed,
    DrawArgScalar,
    LetStep,
    ObserveStep,
    SampleStep,
)
from quivers.transpile.renderers._python_helpers import _MATH_BUILTIN_NAMES

import pytest

_ALL_TARGETS = (
    "stan",
    "gen",
    "turing",
    "pyro",
    "numpyro",
    "pymc",
    "edward2",
    "jags",
    "bugs",
    "webppl",
)
_PYTHON_TARGETS = ("pyro", "numpyro", "pymc", "edward2")

_RESP = TypeName(name="Resp")
_REAL = ContinuousConstructor(constructor="Real", args=("1",))


def _scalar(x: float) -> DrawArgScalar:
    return DrawArgScalar(value=float(x))


def _named(name: str, value) -> DrawArgNamed:
    return DrawArgNamed(parameter=name, value=value)


def _module(let_value: LetExprNode, *, extra_samples: tuple[str, ...] = ()) -> Module:
    """A one-program module binding ``m = <let_value>`` and observing it."""
    samples = ("a", "b", "c", "u", *extra_samples)
    draws = tuple(
        SampleStep(
            vars=(name,),
            morphism="Normal",
            args=(_named("loc", _scalar(0.0)), _named("scale", _scalar(1.0))),
        )
        for name in samples
    )
    draws += (
        SampleStep(
            vars=("sigma",),
            morphism="Uniform",
            args=(_named("low", _scalar(0.0)), _named("high", _scalar(1.0))),
        ),
        LetStep(name="m", value=let_value),
        ObserveStep(
            vars=("y",),
            morphism="Normal",
            args=(
                _named("loc", DrawArgName(text="m")),
                _named("scale", DrawArgName(text="sigma")),
            ),
            index=_RESP,
        ),
    )
    return Module(
        statements=(
            ObjectDecl(
                names=("Resp",),
                init=TypeFromExpr(
                    expr=DiscreteConstructor(constructor="FinSet", args=("100",))
                ),
            ),
            ProgramDecl(
                name="model",
                domain=_RESP,
                codomain=_REAL,
                draws=draws,
                return_vars=("y",),
            ),
            ExportDecl(expr=ExprIdent(name="model")),
        )
    )


def _softmax_module() -> Module:
    """A typed vector-valued softmax used by renderer tests."""
    component = TypeName(name="Component")
    return Module(
        statements=(
            ObjectDecl(
                names=("Component",),
                init=TypeFromExpr(
                    expr=DiscreteConstructor(constructor="FinSet", args=("3",))
                ),
            ),
            ObjectDecl(
                names=("Resp",),
                init=TypeFromExpr(
                    expr=DiscreteConstructor(constructor="FinSet", args=("4",))
                ),
            ),
            ProgramDecl(
                name="model",
                domain=_RESP,
                codomain=component,
                draws=(
                    SampleStep(
                        vars=("u",),
                        morphism="Normal",
                        args=(
                            _named("loc", _scalar(0.0)),
                            _named("scale", _scalar(1.0)),
                        ),
                        index=component,
                    ),
                    LetStep(
                        name="m",
                        value=LetExprCall(func="softmax", args=(LetExprVar(name="u"),)),
                    ),
                    ObserveStep(
                        vars=("y",),
                        morphism="Categorical",
                        args=(
                            DrawArgNamed(
                                parameter="probs", value=DrawArgName(text="m")
                            ),
                        ),
                        index=_RESP,
                    ),
                ),
                return_vars=("y",),
            ),
            ExportDecl(expr=ExprIdent(name="model")),
        )
    )


#: Where the ``m`` binding starts: the name, an optional subscript, and
#: an assignment operator, not preceded by another identifier character.
_M_BINDING = re.compile(r"(?<![A-Za-z0-9_.])m(\[[^\]]*\])?\s*(?:=|<-)\s*")

#: Where the ``m`` binding's statement ends when a target puts several
#: statements on one line: a semicolon, a following loop, or a
#: following binding or draw.
_STATEMENT_END = re.compile(
    r";|\s+for\s*\(|\s+[A-Za-z_]\w*(?:\[[^\]]*\])?\s*(?:~|<-|=)"
)


def _m_line(target: str, module: Module) -> str:
    """The rendered ``m = ...`` binding statement for ``target``.

    A target may declare the binding with a type (``real m = ...``) or
    put several statements on one line; the statement is cut out of
    the line it sits on.
    """
    src = _transpile.transpile(module, target=target).decode()
    for line in src.splitlines():
        found = _M_BINDING.search(line)
        if found is None:
            continue
        rest = line[found.end() :]
        end = _STATEMENT_END.search(rest)
        value = rest[: end.start()] if end is not None else rest
        return f"{line[found.start() : found.end()]}{value}".strip()
    msg = f"no `m` binding line in {target} output:\n{src}"
    raise AssertionError(msg)


# The Julia backends materialise a scalar `let` across its plate with
# `fill(<expr>, <width>)`, because the observation that reads `m` is
# indexed over a 100-element object and Julia's `Normal` needs a
# conforming vector mean. Those parentheses belong to a call, not to a
# grouping, so the operand-grouping assertions strip the wrapper before
# reading the expression.
_BROADCAST_WRAPPER = re.compile(r"^fill\((?P<expr>.+),\s*\d+\)$")


def _m_expr(target: str, module: Module) -> str:
    """The right-hand side of the ``m`` binding, wrapper stripped.

    Normalises the four assignment spellings (Stan / Python `=`,
    BUGS / JAGS `<-`, WebPPL's trailing `;`) down to the expression the
    renderer built for the `let` value.
    """
    line = _m_line(target, module)
    rhs = line.replace("<-", "=", 1).partition("=")[2].strip().rstrip(";").strip()
    wrapped = _BROADCAST_WRAPPER.match(rhs)
    return wrapped.group("expr").strip() if wrapped else rhs


# -- #52: nested arithmetic keeps its parentheses ----------------------


@pytest.mark.parametrize("target", _ALL_TARGETS)
def test_nested_binop_operand_keeps_parens(target: str) -> None:
    """``(a + b) * c`` renders with the grouping, not ``a + b * c``."""
    a, b, c = LetExprVar(name="a"), LetExprVar(name="b"), LetExprVar(name="c")
    value = LetExprBinOp(op="*", left=LetExprBinOp(op="+", left=a, right=b), right=c)
    line = _m_line(target, _module(value))
    assert "(a + b)" in line or "(a+b)" in line, line


@pytest.mark.parametrize("target", _ALL_TARGETS)
def test_unary_operand_binop_keeps_parens(target: str) -> None:
    """``-(a + b)`` keeps the parentheses around the summed operand."""
    a, b = LetExprVar(name="a"), LetExprVar(name="b")
    value = LetExprUnaryOp(operand=LetExprBinOp(op="+", left=a, right=b))
    line = _m_line(target, _module(value))
    assert "(a + b)" in line or "(a+b)" in line, line


@pytest.mark.parametrize("target", _ALL_TARGETS)
def test_flat_operands_are_not_parenthesized(target: str) -> None:
    """A non-nested operand is left bare: ``a + b`` gains no grouping.

    Neither operand is itself a compound expression, so the rendered
    value must carry no parentheses at all.
    """
    a, b = LetExprVar(name="a"), LetExprVar(name="b")
    expr = _m_expr(target, _module(LetExprBinOp(op="+", left=a, right=b)))
    assert "(" not in expr and ")" not in expr, expr


# -- #53: builtin calls lower to the target's symbol -------------------


_ERF_SYMBOL = {
    "pyro": "torch.erf(",
    "numpyro": "jsp.erf(",
    "pymc": "pymc.math.erf(",
    "edward2": "tf.math.erf(",
}

_SOFTMAX_SYMBOL = {
    "pyro": "torch.softmax(",
    "numpyro": "jnn.softmax(",
    "pymc": "pymc.math.softmax(",
    "edward2": "tf.nn.softmax(",
}


@pytest.mark.parametrize("target", _PYTHON_TARGETS)
def test_builtin_call_maps_to_target_symbol(target: str) -> None:
    """``erf(u)`` renders as the target's namespaced symbol."""
    value = LetExprCall(func="erf", args=(LetExprVar(name="u"),))
    line = _m_line(target, _module(value))
    assert _ERF_SYMBOL[target] in line.replace(" ", ""), line


def test_numpyro_emits_special_import() -> None:
    """NumPyro emits ``import jax.scipy.special`` for its ``erf`` symbol."""
    value = LetExprCall(func="erf", args=(LetExprVar(name="u"),))
    src = _transpile.transpile(_module(value), target="numpyro").decode()
    assert "import jax.scipy.special as jsp" in src, src
    # the alias is emitted once even when several special funcs are used
    value2 = LetExprBinOp(
        op="+",
        left=LetExprCall(func="erf", args=(LetExprVar(name="u"),)),
        right=LetExprCall(func="erfc", args=(LetExprVar(name="u"),)),
    )
    src2 = _transpile.transpile(_module(value2), target="numpyro").decode()
    assert src2.count("import jax.scipy.special as jsp") == 1, src2


@pytest.mark.parametrize("target", _PYTHON_TARGETS)
def test_softmax_maps_to_trailing_axis_call(target: str) -> None:
    """QVR softmax uses the trailing event axis on every Python target."""
    line = _m_line(target, _softmax_module()).replace(" ", "")
    assert _SOFTMAX_SYMBOL[target] in line, line
    assert ("dim=-1" if target == "pyro" else "axis=-1") in line, line


@pytest.mark.parametrize("target", _PYTHON_TARGETS)
def test_unmapped_builtin_raises(target: str) -> None:
    """A builtin with no per-target mapping raises, not emits a bare name.

    ``sort`` returns target-specific structures and has no single-call
    mapping on this surface.
    """
    value = LetExprCall(func="sort", args=(LetExprVar(name="u"),))
    with pytest.raises(_transpile.UnsupportedConstruct):
        _transpile.transpile(_module(value), target=target)


@pytest.mark.parametrize("target", _PYTHON_TARGETS)
def test_non_builtin_call_is_refused(target: str) -> None:
    """A callee that is not a builtin, a lambda, or a computation of the
    module is refused rather than emitted as an unresolved name."""
    value = LetExprCall(func="my_helper", args=(LetExprVar(name="u"),))
    with pytest.raises(UnsupportedConstruct) as caught:
        _transpile.transpile(_module(value), target=target)
    assert "let:call:unknown:my_helper" in caught.value.kinds
    assert "unresolved name" in str(caught.value)


def test_math_builtin_names_match_compiler() -> None:
    """The helper's builtin-name set mirrors the native dispatch table.

    Guards against drift between the transpile renderers' notion of "a
    math builtin that must map or raise" and the compiler's actual
    let-expression primitive table.
    """
    assert _MATH_BUILTIN_NAMES == frozenset(_LET_EXPR_BUILTINS)
