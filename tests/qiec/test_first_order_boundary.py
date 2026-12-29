"""An axis-erased module is checked in the erased type system.

Erasing axis names is the boundary the compiled runtime and every
transpile target read past: a dimension becomes its plain extent and an
element of ``Fin n`` the integer it is. A kernel rule applied to erased
operands may still derive a name, such as the sum a join of positional
axes ranges over, so an axis-erased module compares each kernel's claim
with the derived type erased. An erased module records which erasure
it had, and the record is verified by erasing it again. A module
that names axes is checked strictly, so a claim that holds only up to
erasure is refused there, and a claim of the wrong size is refused on both
sides of the boundary. A kernel that leaves every entry where it is,
``reindex_axis``, renders as its operand on every target.
"""

from __future__ import annotations

import gc
import weakref

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec._recheck_reads import RecheckReads, RecordingRegistry
from quivers.qiec.erasure import (
    ErasedForm,
    FiniteLayout,
    erase_axes,
    is_axis_erased,
    module_layout,
)
from tests.dsl.test_function_values import DYNAMIC
from tests.evidence.counters import CallCounter
from quivers.qiec.canonical import tensor_shape, tensor_type
from quivers.qiec.checking import KernelError
from quivers.qiec.content_hash import alpha_hash, module_hashes
from quivers.qiec.elimination import eliminate, first_order_module, nodes, rewrite
from quivers.qiec.execution import _check_expression, run_named
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.kinds import NAT
from quivers.qiec.module import QiecModule, declaration_registry, validate_module
from quivers.qiec.serialization import dumps, fingerprint, loads
from quivers.qiec.terms import Ordinal, StaticElement, TensorKernel
from quivers.qiec.types import IndexLiteral, render_static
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


def test_only_the_rewrite_reads_a_modules_layout() -> None:
    """Whether a module was erased is read off its record, at no cost."""
    source = _checked()
    module = source.with_(computations=tuple(reversed(source.computations)))
    with CallCounter({"layouts": module_layout}) as calls:
        assert not is_axis_erased(module)
        assert not is_axis_erased(module)
        assert calls.counts["layouts"] == 0
        changed = erase_axes(module)
        assert changed is not module
        assert not is_axis_erased(module)
        assert erase_axes(module) is changed
        assert calls.counts["layouts"] == 1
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


_FAMILY = """
family Mark : Type
    constructor plain : Mark
    constructor bold : Mark

define marked(m : Mark) : Int !{} =
    return int(m)
"""

_PINNED_JOIN = """
family Option[A : Type] : Type
    constructor None : Option[A]
    constructor Some : A -> Option[A]

family Kept[A : Type] : Type
    constructor kept : Option[A] -> Kept[A]

define held(x : Bool) : Kept[Bool] !{} =
    return kept(Some(x))

define joined(x : (Option[Bool])[Fin 2, Fin 3]) : (Option[Bool])[Fin 2 + Fin 2, Fin 3] !{} =
    return concat(x, x, axis=0)
"""


@pytest.mark.parametrize("elements", [False, True])
@pytest.mark.parametrize("declared", [_FAMILY, _PINNED_JOIN], ids=["free", "pinned"])
def test_an_erased_join_checks_beside_a_finite_family(
    declared: str, elements: bool
) -> None:
    """The recheck erases a join's type by the layout the module was erased by."""
    module = Compiler(parse(_JOIN + declared)).qiec_module
    erased = first_order_module(module, elements=elements)
    assert _joins(erased)
    validate_module(erased)
    assert declaration_registry(erased).axis_erased
    with pytest.raises(KernelError, match=r"concat_axis has type .*not the claimed"):
        validate_module(_claiming(erased, 5))


def test_a_module_records_which_erasure_it_had() -> None:
    module = Compiler(parse(_JOIN + _PINNED_JOIN)).qiec_module
    assert module.erasure is None
    axes = erase_axes(module, elements=False)
    assert axes.erasure == ErasedForm(elements=False)
    elements = erase_axes(module)
    assert elements.erasure is not None and elements.erasure.elements
    assert [render_static(item) for item in elements.erasure.pinned] == ["Option[Bool]"]
    assert erase_axes(axes).erasure == elements.erasure
    for erased in (axes, elements):
        assert erase_axes(erased, elements=erased is elements) is erased
        assert loads(dumps(erased)) == erased
    assert "erasure" not in dumps(module)


@pytest.mark.parametrize("elements", [False, True])
def test_a_record_of_an_erasure_the_module_lacks_is_refused(elements: bool) -> None:
    """The record cannot buy the erased type system for a module not in it."""
    module = Compiler(parse(_JOIN + _FAMILY)).qiec_module
    forged = module.with_(erasure=ErasedForm(elements=elements))
    with pytest.raises(KernelError, match="records an erasure it does not have"):
        validate_module(forged)


def test_the_closures_added_to_an_erased_module_are_held_as_themselves() -> None:
    """Elimination declares a family for the functions chosen at run time.

    The family is finite, and its elements are constructors until the module
    is erased again.
    """
    module = Compiler(parse(DYNAMIC + _FAMILY)).qiec_module
    erased = erase_axes(module)
    assert erased.erasure == ErasedForm(elements=True)
    added = eliminate(erased).module
    assert added.erasure == ErasedForm(elements=False)
    validate_module(added)
    again = first_order_module(erased)
    assert again.erasure == ErasedForm(elements=True)
    validate_module(again)
    assert float(torch.as_tensor(run_named(again, "main", ()).value)) == 46.0


def test_a_recheck_is_reused_only_under_the_same_layout() -> None:
    """A body typed up to one erasure is not thereby typed up to another."""
    registry = declaration_registry(
        erase_axes(Compiler(parse(_JOIN + _PINNED_JOIN)).qiec_module)
    )
    layout = registry.layout
    assert layout is not None and layout.pinned
    reads = RecheckReads(RecordingRegistry(registry))
    assert reads.same_in(registry)
    same = FiniteLayout(layout.declarations, layout.pinned, elements=layout.elements)
    assert reads.same_in(registry.with_(layout=same))
    for other in (
        None,
        FiniteLayout(layout.declarations, elements=layout.elements),
        FiniteLayout(layout.declarations, layout.pinned, elements=False),
    ):
        assert not reads.same_in(registry.with_(layout=other))


def test_an_erased_module_without_its_record_is_checked_as_a_source() -> None:
    """The refusal names the computation, since a read module has no lines."""
    erased = erase_axes(Compiler(parse(_JOIN)).qiec_module)
    unrecorded = loads(dumps(erased.with_(erasure=None)))
    assert isinstance(unrecorded, QiecModule)
    with pytest.raises(KernelError) as refused:
        validate_module(unrecorded)
    assert str(refused.value) == (
        "in computation 'stacked': concat_axis has type "
        "Real[(Fin 2 + Fin 2), Fin 3], not the claimed Real[Fin 4, Fin 3]"
    )
    recorded = loads(dumps(erased))
    assert isinstance(recorded, QiecModule)
    validate_module(recorded)


def test_a_checking_program_is_held_to_its_record() -> None:
    """The record is compared as that of a module that runs is."""
    module = Compiler(parse(_JOIN + _FAMILY)).qiec_module
    erased = erase_axes(module)
    validate_module(erased.with_(checking=True))
    kept = erase_axes(module, elements=False).with_(checking=True)
    validate_module(kept)
    for forged in (kept, module.with_(checking=True)):
        with pytest.raises(KernelError, match="records an erasure it does not have"):
            validate_module(forged.with_(erasure=ErasedForm(elements=True)))


def test_an_expression_beside_an_erased_module_is_held_as_the_module_holds_it() -> None:
    """An expression checked on its own is refused when it is not erased."""
    module = Compiler(parse(_JOIN + _FAMILY)).qiec_module
    (marked,) = [item for item in module.computations if item.name == "marked"]
    erased = erase_axes(module)
    rest = tuple(item for item in erased.computations if item.name != "marked")
    (positional,) = [item for item in erased.computations if item.name == "marked"]
    beside = erased.with_(computations=rest)
    assert _check_expression(beside, positional)
    assert not _check_expression(beside, marked)
    kept = erase_axes(module, elements=False)
    assert _check_expression(
        kept.with_(
            computations=tuple(
                item for item in kept.computations if item.name != "marked"
            )
        ),
        marked,
    )


def test_elements_kept_cannot_be_recorded_as_erased() -> None:
    module = Compiler(parse(_JOIN + _FAMILY)).qiec_module
    kept = erase_axes(module, elements=False)
    validate_module(kept)
    with pytest.raises(KernelError, match="records an erasure it does not have"):
        validate_module(kept.with_(erasure=ErasedForm(elements=True)))


_OPEN = """\
index Dir = Fwd | Bwd | Up

define pick[d : Dir]() : Dir !{} =
    return d
"""


def test_the_number_of_an_open_static_term_is_its_own_erasure() -> None:
    """The static element inside keeps its type until the term is closed.

    Met anywhere but under its ordinal, the element is one the erasure
    changes, and a module that holds it so is refused.
    """
    erased = erase_axes(Compiler(parse(_OPEN)).qiec_module)
    assert erased.erasure == ErasedForm(elements=True)
    (ordinal,) = {
        node
        for computation in erased.computations
        if computation.name == "pick"
        for node in nodes(computation)
        if isinstance(node, Ordinal)
    }
    assert isinstance(ordinal.value, StaticElement)
    assert erase_axes(ordinal, declaration_registry(erased)) is ordinal
    assert erase_axes(ordinal.value, declaration_registry(erased)) == ordinal
    validate_module(erased)
    assert erase_axes(erased) is erased
    bare = erased.with_(
        computations=tuple(
            rewrite(
                computation,
                lambda _, node: ordinal.value if node == ordinal else node,
            )
            for computation in erased.computations
        )
    )
    with pytest.raises(KernelError, match="records an erasure it does not have"):
        validate_module(bare)


_SOURCE_FINGERPRINT = "c2ac495135bc8c962ba098f465ce9d66a29cbadac04e87ea97e2dea6a8cd063b"
_SOURCE_ALPHA = "9799fc814fedfb21e4868331e73a4dc9bd9859f069635cf701e9a6e80e59bdf6"
_SOURCE_CONTENT = "8583aa436cecf90637ae64fa0fb715ab6d3f174da9eec259dedaf7ca2098b5e9"


def test_a_module_not_erased_keeps_the_digests_it_had() -> None:
    """Stores are keyed on these, so a field of an erased module leaves them alone."""
    module = Compiler(parse(_JOIN + _FAMILY)).qiec_module
    assert fingerprint(module) == _SOURCE_FINGERPRINT
    assert str(module_hashes(module).module) == _SOURCE_CONTENT
    assert alpha_hash(module) == _SOURCE_ALPHA
    erased = erase_axes(module, elements=False)
    assert fingerprint(erased) != fingerprint(erased.with_(erasure=None))
    assert alpha_hash(erased) != alpha_hash(erased.with_(erasure=None))
