"""An axis-erased module is checked in the erased type system.

Erasing axis names is the boundary the compiled runtime and every
transpile target read past: a dimension becomes its plain extent and an
element of ``Fin n`` the integer it is. A kernel rule applied to erased
operands may still derive a name, such as the sum a join of positional
axes ranges over, so an axis-erased module compares each kernel's claim
with the derived type erased. Whether a module is axis-erased is read off
the module: it is one exactly when erasure returns it unchanged. A module
that names axes is checked strictly, so a claim that holds only up to
erasure is refused there, and a claim of the wrong size is refused on both
sides of the boundary. A kernel that leaves every entry where it is,
``reindex_axis``, renders as its operand on every target.
"""

from __future__ import annotations

import gc
import weakref

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec.erasure import erase_axes, is_axis_erased, module_layout
from tests.evidence.counters import CallCounter
from quivers.qiec.canonical import tensor_shape, tensor_type
from quivers.qiec.checking import KernelError
from quivers.qiec.elimination import first_order_module, nodes, rewrite
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.kinds import NAT
from quivers.qiec.module import QiecModule, declaration_registry, validate_module
from quivers.qiec.terms import TensorKernel
from quivers.qiec.types import IndexLiteral
from quivers.transpile import UnsupportedConstruct, available_targets, transpile

_JOIN = """\
define stacked(x : Real[Fin 2, Fin 3]) : Real[Fin 2 + Fin 2, Fin 3] !{} =
    return concat(x, x, axis=0)

define rows(x : Real[Fin 2, Fin 3]) : Real[Fin 4, Fin 3] !{} =
    return reindex_axis[Fin 4](concat(x, x, axis=0), axis=0)
"""

_PROGRAM = """\
object Resp : Real 1

program model(x : Real[Fin 2, Fin 3]) : Resp -> Resp
    let scale <- sample HalfNormal(scale=1.0)
    let t = scale * x
    let r = {joined}
    let m = sum(r)
    observe y <- Normal(loc=m, scale=0.5)
    return y

export model
"""


def _checked() -> QiecModule:
    compiler = Compiler(parse(_JOIN))
    compiler.compile()
    module = compiler.qiec_module
    assert isinstance(module, QiecModule)
    return module


def _joins(module: QiecModule) -> list[TensorKernel]:
    return [
        node
        for computation in module.computations
        for node in nodes(computation)
        if isinstance(node, TensorKernel) and node.kernel == "concat_axis"
    ]


def _claiming(module: QiecModule, rows: int | None) -> QiecModule:
    """The module with each join claiming ``rows`` plain rows, or its erased type."""

    def rule(original: object, rebuilt: object) -> object:
        if not (isinstance(rebuilt, TensorKernel) and rebuilt.kernel == "concat_axis"):
            return rebuilt
        erased = erase_axes(rebuilt.result_type)
        if rows is None:
            return rebuilt.with_(result_type=erased)
        split = tensor_shape(erased)
        assert split is not None
        element, dimensions = split
        claim = tensor_type(
            element, (IndexLiteral(value=rows, sort=NAT), *tuple(dimensions)[1:])
        )
        return rebuilt.with_(result_type=claim)

    rewritten = rewrite(module, rule)
    assert rewritten is not module
    return rewritten


def test_erasure_returns_an_axis_erased_module_and_only_it_is_one() -> None:
    module = _checked()
    assert not is_axis_erased(module)
    erased = first_order_module(module)
    assert is_axis_erased(erased)
    assert is_axis_erased(erase_axes(module))
    assert not declaration_registry(module).axis_erased
    assert declaration_registry(erased).axis_erased


def test_a_negative_erasure_check_is_kept_until_the_result_is_requested() -> None:
    """Only the first question and the eventual rewrite read the layout."""
    source = _checked()
    module = source.with_(computations=tuple(reversed(source.computations)))
    with CallCounter({"layouts": module_layout}) as calls:
        assert not is_axis_erased(module)
        assert not is_axis_erased(module)
        assert calls.counts["layouts"] == 1
        changed = erase_axes(module)
        assert changed is not module
        assert not is_axis_erased(module)
        assert erase_axes(module) is changed
        assert calls.counts["layouts"] == 2
    assert is_axis_erased(changed)


def test_a_join_claims_its_sum_and_the_erased_module_checks() -> None:
    module = _checked()
    validate_module(module)
    assert all(
        erase_axes(join.result_type) != join.result_type for join in _joins(module)
    ), "a join of named or Fin axes claims the axis over their sum"
    validate_module(first_order_module(module))


def test_a_claim_that_holds_only_up_to_erasure_is_refused_before_erasure() -> None:
    with pytest.raises(KernelError, match=r"concat_axis has type .*not the claimed"):
        validate_module(_claiming(_checked(), None))


@pytest.mark.parametrize("erased", [False, True], ids=["checked", "erased"])
def test_a_claim_of_the_wrong_size_is_refused_on_both_sides(erased: bool) -> None:
    module = first_order_module(_checked()) if erased else _checked()
    assert is_axis_erased(module) is erased
    with pytest.raises(KernelError, match=r"concat_axis has type .*not the claimed"):
        validate_module(_claiming(module, 5))


def test_reindex_axis_is_declared_the_identity_and_no_other_kernel_is() -> None:
    assert [name for name, spec in TENSOR_KERNELS.items() if spec.identity] == [
        "reindex_axis"
    ]


@pytest.mark.parametrize("target", sorted(available_targets()))
def test_a_reindexed_join_renders_wherever_the_join_does(target: str) -> None:
    joined = "concat(t, t, axis=0)"
    control = parse(_PROGRAM.format(joined=joined))
    reindexed = parse(_PROGRAM.format(joined=f"reindex_axis[Fin 4]({joined}, axis=0)"))
    try:
        transpile(control, target=target)
    except UnsupportedConstruct as refusal:
        with pytest.raises(UnsupportedConstruct) as again:
            transpile(reindexed, target=target)
        assert again.value.kinds == refusal.kinds
        return
    assert transpile(reindexed, target=target)


@pytest.mark.parametrize("erased", [False, True], ids=["checked", "erased"])
def test_judging_and_erasing_a_module_keeps_it_collectable(erased: bool) -> None:
    module = erase_axes(_checked()) if erased else _checked()
    assert is_axis_erased(module) is erased
    assert is_axis_erased(module) is erased
    erase_axes(module)
    reference = weakref.ref(module)
    del module
    gc.collect()
    assert reference() is None
