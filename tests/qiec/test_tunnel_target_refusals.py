"""Every target refuses a mask that evidence passing does not compile away.

A mask routes a request past the innermost handler of its instance. No
target renders one, so a target projection that keeps a mask refuses it
with a ``qiec:capability:tunnel`` kind naming the computation, whether the
target reads the source or the discharged module. Evidence passing removes
a mask over a tail-resumptive handler from the discharged module.
"""

from __future__ import annotations

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import Mask, QiecModule, discharge_module
from quivers.qiec.module import _children
from quivers.transpile._api import UnsupportedConstruct
from quivers.transpile.qiec_ir import project_for_target

_TARGETS = (
    "bugs",
    "church",
    "edward2",
    "gen",
    "jags",
    "numpyro",
    "pymc",
    "pyro",
    "stan",
    "turing",
    "webppl",
)

_SOURCE = """
effect Robust
    shrink : Real -> Real

instance robust : Robust

handler doubled for Robust : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    shrink(x : Real) resumes omega =>
        let a <- resume(x)
        let b <- resume(2.0 * x)
        return a + b

handler tenth for Robust : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    shrink(x : Real) resumes 1 =>
        resume(0.1 * x)

define generic(f : Real -> Real !{| rho}) : Real !{| rho} =
    handle robust with doubled in
        let own <- perform robust.shrink(1.0)
        let theirs <- f(10.0)
        return own + theirs

define shrunk(x : Real) : Real !{robust} =
    perform robust.shrink(x)

define caller() : Real !{} =
    handle robust with tenth in
        generic(shrunk)
"""

_TAIL_RESUMPTIVE = _SOURCE.replace(
    """    shrink(x : Real) resumes omega =>
        let a <- resume(x)
        let b <- resume(2.0 * x)
        return a + b""",
    """    shrink(x : Real) resumes 1 =>
        resume(2.0 * x)""",
)


def _module(source: str) -> QiecModule:
    compiler = Compiler(parse(source), module_name="tunnel", file_path="t.qvr")
    compiler.compile()
    assert compiler.qiec_module is not None
    return compiler.qiec_module


@pytest.fixture(scope="module")
def kept() -> QiecModule:
    return _module(_SOURCE)


@pytest.mark.parametrize("target", _TARGETS)
def test_a_kept_mask_is_refused_with_its_capability(
    kept: QiecModule, target: str
) -> None:
    with pytest.raises(UnsupportedConstruct) as error:
        project_for_target(kept, discharge_module(kept), target)
    kinds = [kind for kind in error.value.kinds if ":tunnel:" in kind]
    assert kinds
    assert all(kind.startswith("qiec:capability:tunnel:") for kind in kinds)


def test_a_mask_over_a_tail_resumptive_handler_compiles_away() -> None:
    """The discharged module the static targets read keeps no mask."""
    module = _module(_TAIL_RESUMPTIVE)
    discharged = discharge_module(module)
    assert discharged.obstacles == ()
    assert not any(
        isinstance(node, Mask)
        for item in discharged.module.computations
        for node in _nodes(item.body)
    )
    assert any(
        isinstance(node, Mask)
        for item in module.computations
        for node in _nodes(item.body)
    )


def _nodes(root: object) -> list[object]:
    found: list[object] = []
    pending = [root]
    while pending:
        item = pending.pop()
        found.append(item)
        pending.extend(_children(item))
    return found
