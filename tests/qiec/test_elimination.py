"""The first-order translation agrees with the reference machine.

Each program is run three ways: on the reference machine as written, and
on the reference machine after the translation with each strategy,
specialization and defunctionalization. The values must agree exactly,
the translated module must hold no row, record, variant, or function, and
it must check. A program with draws is also compiled, and its log joint
compared with the reference machine's at the same sites.
"""

from __future__ import annotations

import pytest
import torch

from quivers._values import HeldValue
from quivers.continuous import MonadicProgram
from quivers.dsl import Compiler, check_module_language, loads, parse
from quivers.dsl.modules import interpret_source
from quivers.qiec import run_named
from quivers.qiec.elimination import (
    EliminationError,
    eliminate,
    first_order_module,
    is_first_order,
    nodes,
)
from quivers.qiec.module import QiecModule, validate_module
from quivers.qiec.terms import Case, ConstructorValue
from quivers.qiec.types import AbstractAxisExtent, VariantType
from tests.dsl.test_alphabets_in_generic_code import _COMPOSE
from tests.dsl.test_function_values import (
    COLLECTIONS,
    DYNAMIC,
    HIGHER_ORDER,
    LOCAL,
    TALLY,
)
from tests.dsl.test_records_and_variants import RECORDS, ROW_POLYMORPHIC, SCORER

GENERIC_BOX = """
family Box[A : Type] : Type
    constructor Boxed : A -> Box[A]

define pack[A : Type](value : A) : Box[A] !{} =
    return Boxed(value)

define unpack[A : Type](box : Box[A]) : A !{} =
    case box motive => A
        Boxed(value) =>
            return value
"""

GENERIC_CLOSURES = (
    GENERIC_BOX
    + """
define choose(offset : Real, add_offset : Bool) : Box[Real -> Real !{}] !{} =
    if add_offset then
        pack[Real -> Real !{}](value -> value + offset)
    else
        pack[Real -> Real !{}](value -> value * offset)

define main() : Real !{} =
    let first <- choose(3.0, true)
    let second <- choose(4.0, false)
    let add <- unpack[Real -> Real !{}](first)
    let multiply <- unpack[Real -> Real !{}](second)
    let two <- pack[Real](2.0)
    let constant <- unpack[Real](two)
    let left <- add(constant)
    let right <- multiply(constant)
    return left + right
"""
)

GENERIC_EFFECTFUL_CLOSURES = GENERIC_BOX + TALLY.replace(
    """define make() : Real -> Real !{tally} !{} =
    return x -> ticking(x)""",
    """define make(offset : Real) : Box[Real -> Real !{tally}] !{} =
    pack[Real -> Real !{tally}](x -> ticking(x + offset))""",
).replace(
    """    let f <- make()
    handle tally""",
    """    let wrapped <- make(1.0)
    let f <- unpack[Real -> Real !{tally}](wrapped)
    handle tally""",
)

PROGRAMS = {
    "static": HIGHER_ORDER,
    "dynamic": DYNAMIC,
    "effectful": TALLY,
    "generic_closures": GENERIC_CLOSURES,
    "generic_effectful_closures": GENERIC_EFFECTFUL_CLOSURES,
    "local": LOCAL,
    "collections": COLLECTIONS,
    "scorer": SCORER,
    "rows": ROW_POLYMORPHIC,
    "records": RECORDS,
}


def _module(source: str) -> QiecModule:
    """The checked module of a source."""
    module = Compiler(parse(source), module_name="fo", file_path="fo.qvr").qiec_module
    assert module is not None
    return module


def _flat(value: HeldValue) -> list[float]:
    """A returned value as a flat list of floats."""
    if isinstance(value, tuple):
        return [item for part in value for item in _flat(part)]
    assert isinstance(value, torch.Tensor | int | float)
    return [float(value)]


@pytest.mark.parametrize("name", sorted(PROGRAMS))
@pytest.mark.parametrize("strategy", ["specialize", "defunctionalize"])
def test_the_translation_agrees_with_the_reference_machine(
    name: str, strategy: str
) -> None:
    module = _module(PROGRAMS[name])
    expected = _flat(run_named(module, "main").value)
    translated = eliminate(module, strategy=strategy)  # type: ignore[arg-type]
    assert _flat(run_named(translated.module, "main").value) == expected


@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_the_translation_is_first_order_and_checks(name: str) -> None:
    module = _module(PROGRAMS[name])
    assert not is_first_order(module)
    for strategy in ("specialize", "defunctionalize"):
        translated = eliminate(module, strategy=strategy).module  # type: ignore[arg-type]
        assert is_first_order(translated)
        validate_module(translated)


def test_a_first_order_module_is_its_own_translation() -> None:
    module = _module("define main() : Real !{} =\n    return 1.0\n")
    assert is_first_order(module)
    assert first_order_module(module) is module


def test_first_order_translation_erases_a_variant_inside_an_abstract_shape() -> None:
    """A functor's comprehension and its tensor type use the same axis."""
    module = check_module_language(interpret_source(_COMPOSE))
    assert module is not None
    assert any(
        isinstance(node, AbstractAxisExtent) and isinstance(node.axis, VariantType)
        for node in nodes(module)
    )

    translated = first_order_module(module)
    assert is_first_order(translated)
    assert any(isinstance(node, AbstractAxisExtent) for node in nodes(translated))
    assert not any(isinstance(node, VariantType) for node in nodes(translated))


def test_a_program_applies_closures_passed_through_a_generic_family() -> None:
    source = (
        GENERIC_CLOSURES
        + """
object Trial : FinSet 1
object Result : Real 1

program boxed : Trial -> Result
    let value <- main()
    return value

export boxed
"""
    )
    assert _flat(loads(source).run("boxed").value) == [13.0]


def test_a_generic_box_keeps_effects_at_the_point_of_application() -> None:
    module = first_order_module(_module(GENERIC_EFFECTFUL_CLOSURES))
    assert _flat(run_named(module, "main").value) == [10.0, 7.0]


def _closure_cases(module: QiecModule) -> int:
    """How many cases dispatch on a closure family."""
    closures = {
        family.id for family in module.families if family.name.startswith("__Closure")
    }
    constructors = {item.id for item in module.constructors if item.family in closures}
    return sum(
        1
        for computation in module.computations
        for node in nodes(computation.body)
        if isinstance(node, Case)
        and node.branches
        and node.branches[0].constructor in constructors
    )


def test_specialization_leaves_no_closure_where_functions_are_static() -> None:
    module = _module(LOCAL)
    specialized = eliminate(module, strategy="specialize").module
    defunctionalized = eliminate(module, strategy="defunctionalize").module
    assert _closure_cases(specialized) == 0
    assert not any(
        family.name.startswith("__Closure") for family in specialized.families
    )
    assert _closure_cases(defunctionalized) > 0


def test_a_function_chosen_at_run_time_is_dispatched_on_its_constructor() -> None:
    specialized = eliminate(_module(DYNAMIC), strategy="specialize").module
    assert _closure_cases(specialized) > 0
    assert any(
        isinstance(node, ConstructorValue)
        for computation in specialized.computations
        for node in nodes(computation.body)
    )


def test_templates_are_specialized_once_per_row() -> None:
    translated = eliminate(_module(ROW_POLYMORPHIC))
    assert set(translated.templates) == {"get_prior", "merge"}
    names = {computation.name for computation in translated.module.computations}
    assert "get_prior" not in names
    assert {translated.source_name(name) for name in names} >= {"get_prior", "merge"}
    copies = [name for name in names if translated.source_name(name) == "get_prior"]
    assert len(copies) == 3


def test_polymorphic_recursion_over_rows_is_refused() -> None:
    module = _module(
        """
define grow[r : Row](x : {| r}, n : Int) : Int !{} =
    if n <= 0 then
        return 0
    else
        let y <- grow({wrapped = n}, n - 1)
        return y

define main() : Int !{} =
    let r <- grow({start = 1}, 2)
    return r
"""
    )
    assert _flat(run_named(module, "main").value) == [0.0]
    with pytest.raises(EliminationError, match="polymorphic recursion"):
        eliminate(module)


DRAWING = """
define noisy(scale : Real) : Real -> Real !{random} !{} =
    return x -> jitter(x, scale)

define jitter(x : Real, s : Real) : Real !{random} =
    let z <- perform random.sample[Real](site("z"), Normal(loc=x, scale=s))
    return z

define pick(flag : Bool) : Real -> Real !{} =
    if flag then
        return x -> x + 1.0
    else
        return x -> x * 2.0

define width(base : Real) : Real !{random} =
    let f <- noisy(0.5)
    let g <- pick(base > 1.0)
    let w <- f(base)
    let v <- g(w)
    return v

object Trial : FinSet 4
object Val : Real 1

program drawing : Trial -> Val
    let base <- sample HalfNormal(scale=1.0)
    let w <- width(base)
    observe y : Trial <- Normal(loc=0.0, scale=w)
    return base

export drawing
"""

_Y4 = (0.4, -0.3, 0.9, 0.2)


@pytest.mark.parametrize(("base", "z"), [(0.7, 0.9), (1.4, 2.2)])
def test_a_compiled_program_with_closures_has_the_reference_log_joint(
    base: float, z: float
) -> None:
    sites = {"base": base, "z": z}
    log_joint = (
        loads(DRAWING).run("drawing", data={"y": _Y4}, sites=sites, seed=0).log_joint
    )
    assert log_joint is not None
    reference = float(log_joint)
    program = loads(DRAWING).morphism
    assert isinstance(program, MonadicProgram)
    compiled = float(
        program.log_joint(
            torch.zeros(1, 1),
            {
                "base": torch.tensor([base]),
                "z": torch.tensor([z]),
                "y": torch.tensor(_Y4),
            },
        ).sum()
    )
    assert compiled == pytest.approx(reference, rel=1e-5)
    scale = z + 1.0 if base > 1.0 else 2.0 * z

    def f64(value: float | tuple[float, ...]) -> torch.Tensor:
        return torch.tensor(value, dtype=torch.float64)

    oracle = (
        torch.distributions.HalfNormal(f64(1.0)).log_prob(f64(base))
        + torch.distributions.Normal(f64(base), f64(0.5)).log_prob(f64(z))
        + torch.distributions.Normal(f64(0.0), f64(scale)).log_prob(f64(_Y4)).sum()
    )
    assert reference == pytest.approx(float(oracle), rel=1e-12)


@pytest.mark.parametrize("name", ["records", "first_order"])
@pytest.mark.parametrize("first", [0, 1])
def test_equal_modules_never_share_a_translation(name: str, first: int) -> None:
    source = (
        PROGRAMS[name]
        if name in PROGRAMS
        else "define main() : Real !{} =\n    return 1.0\n"
    )
    modules = (_module(source), _module(source))
    assert modules[0] == modules[1] and modules[0] is not modules[1]
    order = (modules[first], modules[1 - first])
    results = [eliminate(module).module for module in order]
    assert results[0] is not results[1]
    assert {id(item) for item in results[0].computations}.isdisjoint(
        id(item) for item in results[1].computations
    )
    for module, result in zip(order, results, strict=True):
        if is_first_order(module):
            assert result is module
        assert eliminate(module).module is result
