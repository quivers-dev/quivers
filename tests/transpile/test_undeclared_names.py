"""A plan declares every name it reads, wherever a node reads one.

Each plan below is one node over the names `declared` gives; a name the
node reads beside them is refused, and the same node over declared names
is not.
"""

from __future__ import annotations

import pytest

from quivers.dsl.ast_nodes import LetExprVar
from quivers.dsl.parser import parse
from quivers.transpile import UnsupportedConstruct
from quivers.transpile._entry import _prepare_target
from quivers.transpile.ir import (
    CSReal,
    IRArg,
    IRArgBroadcast,
    IRArgKernel,
    IRArgList,
    IRArgMatrix,
    IRArgNumber,
    IRArgRef,
    IRCall,
    IRDeterministic,
    IRMarginalize,
    IRNode,
    IRProgram,
    IRReturn,
    IRSample,
    IRScore,
    Plate,
)
from quivers.transpile.qiec_ir import IRQiecId
from quivers.transpile.renderers._names import refuse_undeclared_names

_PLAN: IRProgram = _prepare_target(
    parse(
        "object O : Real 1\n\nprogram p : O -> O\n"
        "    let known <- sample Normal(loc=0.0, scale=1.0)\n"
        "    return known\n\nexport p\n"
    ),
    "stan",
)
_SCALAR = Plate(event_dims=(), batch_dims=())
_NOWHERE = IRArgNumber(value=0.0)


def _drawn(name: str, *arguments: IRArg) -> IRSample:
    """A draw of a name with the given arguments.

    Parameters
    ----------
    name : str
        The bound name.
    *arguments : IRArg
        The arguments.

    Returns
    -------
    IRSample
        The draw.
    """
    return IRSample(
        name=name,
        family="Normal",
        args=arguments,
        arg_names=tuple(f"a{i}" for i in range(len(arguments))),
        constraint=CSReal(),
        plate=_SCALAR,
    )


def _summed(scope: tuple[IRNode, ...], *arguments: IRArg) -> IRMarginalize:
    """A block that sums the latent ``z`` out of a scope.

    Parameters
    ----------
    scope : tuple[IRNode, ...]
        The scope.
    *arguments : IRArg
        The latent law's arguments.

    Returns
    -------
    IRMarginalize
        The block.
    """
    return IRMarginalize(
        latent="z",
        family="Bernoulli",
        args=arguments,
        arg_names=tuple(f"a{i}" for i in range(len(arguments))),
        constraint=CSReal(),
        plate=_SCALAR,
        reduction="logsumexp",
        scope=scope,
    )


def _reading(where: str, name: str) -> tuple[IRNode, ...]:
    """A body whose one read of a name is in the place named.

    Parameters
    ----------
    where : str
        The place.
    name : str
        The name read.

    Returns
    -------
    tuple[IRNode, ...]
        The body.
    """
    ref = IRArgRef(name=name)
    var = LetExprVar(name=name)
    identity = IRQiecId(namespace="computation", digest="0" * 64)
    bodies: dict[str, tuple[IRNode, ...]] = {
        "argument": (_drawn("x", ref),),
        "index": (_drawn("x", IRArgRef(name="known", indices=(ref,))),),
        "broadcast": (_drawn("x", IRArgBroadcast(value=ref, target_shape=(2,))),),
        "list": (_drawn("x", IRArgList(elements=(_NOWHERE, ref))),),
        "matrix": (_drawn("x", IRArgMatrix(rows=(IRArgList(elements=(ref,)),))),),
        "kernel": (
            _drawn(
                "x",
                IRArgKernel(
                    length_scale=_NOWHERE,
                    amplitude=_NOWHERE,
                    inputs=ref,
                    grid_size=2,
                    features=1,
                    jitter=0.0,
                ),
            ),
        ),
        "let": (
            IRDeterministic(name="x", expr=var, constraint=CSReal(), plate=_SCALAR),
        ),
        "score": (IRScore(name="x", expr=var),),
        "call": (
            IRCall(
                name="x",
                callee="f",
                computation=identity,
                static_arguments=(),
                arguments=(var,),
                random_instance=identity,
                score_instance=identity,
                plate=_SCALAR,
                constraint=CSReal(),
            ),
        ),
        "return": (IRReturn(names=(name,)),),
        "latent law": (_summed((), ref),),
        "scope": (_summed((_drawn("x", ref),), _NOWHERE),),
    }
    return bodies[where]


_PLACES = (
    "argument",
    "index",
    "broadcast",
    "list",
    "matrix",
    "kernel",
    "let",
    "score",
    "call",
    "return",
    "latent law",
    "scope",
)


def _refused(body: tuple[IRNode, ...]) -> list[str]:
    """The names a body is refused for reading, after a draw of ``known``.

    Parameters
    ----------
    body : tuple[IRNode, ...]
        The body.

    Returns
    -------
    list[str]
        The refusal's kinds, empty when the body is accepted.
    """
    plan = _PLAN.with_(inputs=(), body=(_drawn("known", _NOWHERE), *body))
    try:
        refuse_undeclared_names(plan, "stan")
    except UnsupportedConstruct as refused:
        return refused.kinds
    return []


@pytest.mark.parametrize("where", _PLACES)
def test_a_read_of_an_undeclared_name_is_refused(where: str) -> None:
    """A name nothing binds is refused, and a bound one is not.

    Parameters
    ----------
    where : str
        The place the name is read in.
    """
    assert _refused(_reading(where, "unknown")) == ["program:undeclared-name:p:unknown"]
    assert _refused(_reading(where, "known")) == []


def test_a_name_is_declared_only_after_it_is_bound() -> None:
    """A read before the binding is refused though the name is bound later."""
    later = _drawn("later", _NOWHERE)
    read = _drawn("x", IRArgRef(name="later"))
    assert _refused((later, read)) == []
    assert _refused((read, later)) == ["program:undeclared-name:p:later"]


@pytest.mark.parametrize("name", ["z", "inner"])
def test_a_summed_latent_is_declared_in_its_scope_alone(name: str) -> None:
    """What a block sums out is read in the block and not after it.

    Parameters
    ----------
    name : str
        The latent, or a name its scope binds.
    """
    inner = _drawn("inner", IRArgRef(name="z"))
    read = _drawn("x", IRArgRef(name=name))
    assert _refused((_summed((inner, read), _NOWHERE),)) == []
    assert _refused((_summed((inner,), _NOWHERE), read)) == [
        f"program:undeclared-name:p:{name}"
    ]


def test_the_refusal_names_the_program_and_the_name() -> None:
    """The message says what the program reads and how to bind it."""
    plan = _PLAN.with_(body=(IRReturn(names=("unknown",)),))
    with pytest.raises(UnsupportedConstruct) as refused:
        refuse_undeclared_names(plan, "webppl")
    assert "program `p` reads `unknown`" in str(refused.value)
