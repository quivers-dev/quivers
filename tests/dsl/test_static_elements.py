"""A static term of a finite index sort read as the value it denotes.

A finite index sort is also the type of its elements, and its constructor
written in a static position and the same constructor as a value are one
element in two phases. ``StaticElement`` reads an open static term, such as
a computation's static binder, as that element; the reflection of a closed
term is its constructor, and substitution reduces a reflection it closes to
the constructor. The element has the position its constructor has in
declared order on every machine and across the host boundary.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import Compiler, loads, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import (
    BOOL,
    IndexLiteral,
    IndexVariable,
    KernelError,
    KernelRegistry,
    StaticElement,
    infer_value,
    serialization,
)
from quivers.qiec._tensor_compile import TensorCompileError
from quivers.qiec.checking import CheckContext
from quivers.qiec.content_hash import alpha_hash
from quivers.qiec.elimination import first_order_module, nodes
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.index_sort_types import (
    index_sort_family,
    index_sort_type,
    static_element,
)
from quivers.qiec.kinds import NAT, IndexBinder, UserIndexSort
from quivers.qiec.substitution import instantiate_telescope, substitute_value
from quivers.qiec.terms import ConstructorValue
from quivers.transpile.qiec_ir import IRQiecCheckedModule, lower_qiec_ir

DIR = UserIndexSort(name="Dir", constructors=("Fwd", "Bwd", "Up"), arities=(0, 0, 0))

PICK = """\
index Dir = Fwd | Bwd | Up

define pick[d : Dir]() : Dir !{} =
    return d

"""

HOST = (
    PICK
    + """\
define reflected[d : Dir]() : Dir !{} =
    let a <- pick[d]()
    return a

define position(d : Dir) : Int !{} =
    return int(d)

define decoded(k : Int) : Dir !{} =
    return from_int[Dir](k)
"""
)

PROGRAM = (
    PICK
    + """\
object Row : FinSet 1
object Out : Real 1
program p : Row -> Out
    let a <- pick[Up]()
    let t = for e : Dir. 2.0 * real(int(e)) + 1.0
    let total = t[a]
    observe y <- Normal(loc=total, scale=1.0)
    return total
export p
"""
)


def _value(source: str, entry: str) -> object:
    return loads(source).run(entry).value


def test_a_static_binder_reads_as_the_element_it_denotes() -> None:
    source = (
        PICK + "define main() : Int !{} =\n"
        "    let a <- pick[Up]()\n"
        "    let b <- pick[Dir.Bwd]()\n"
        "    let c <- pick[Fwd]()\n"
        "    return 100 * int(a) + 10 * int(b) + int(c)\n"
    )
    assert int(_value(source, "main").item()) == 210  # type: ignore[attr-defined]


def test_a_static_binder_is_read_where_no_signature_names_the_type() -> None:
    source = (
        "index Side = Left | Right\n\n"
        "define position[s : Side]() : Int !{} =\n    return int(s)\n\n"
        "define main() : Int !{} =\n"
        "    let a <- position[Right]()\n"
        "    let b <- position[Left]()\n"
        "    return 10 * a + b\n"
    )
    assert int(_value(source, "main").item()) == 10  # type: ignore[attr-defined]


def test_a_static_whose_sort_shares_its_name_with_a_family_is_no_value() -> None:
    source = (
        "index Side = Left | Right\n\n"
        "family Side : Type\n    constructor Top : Side\n\n"
        "define position[s : Side]() : Int !{} =\n    return int(s)\n"
    )
    with pytest.raises(QiecDiagnosticError) as refused:
        Compiler(parse(source)).qiec_module
    assert refused.value.code == "qiec-kind"
    assert (refused.value.line, refused.value.column) == (7, 15)
    assert "the family Side declared here takes the name" in str(refused.value)


def test_the_reflection_of_a_closed_term_is_its_constructor() -> None:
    family = index_sort_family(DIR)
    for position, name in enumerate(DIR.constructors):
        element = static_element(IndexLiteral(value=name, sort=DIR))
        assert isinstance(element, ConstructorValue)
        declared = family.constructors[position]
        assert element.constructor == declared.id
        assert declared.name == name
        assert element.result_type == index_sort_type(DIR)


def test_the_reflection_of_an_open_term_is_a_static_element() -> None:
    variable = IndexVariable(name="d", sort=DIR)
    assert static_element(variable) == StaticElement(
        index=variable, result_type=index_sort_type(DIR)
    )


def test_substitution_closing_a_reflection_gives_the_constructor() -> None:
    binder = IndexBinder(name="d", sort=DIR)
    reflected = static_element(IndexVariable(name="d", sort=DIR))
    for name in DIR.constructors:
        closed = IndexLiteral(value=name, sort=DIR)
        substitution = instantiate_telescope((binder,), (closed,))
        assert substitute_value(reflected, substitution) == static_element(closed)


def test_substitution_renaming_a_reflection_keeps_it_open() -> None:
    binder = IndexBinder(name="d", sort=DIR)
    other = IndexVariable(name="e", sort=DIR)
    substitution = instantiate_telescope((binder,), (other,))
    reflected = static_element(IndexVariable(name="d", sort=DIR))
    assert substitute_value(reflected, substitution) == static_element(other)


@pytest.mark.parametrize("name", DIR.constructors)
def test_evaluating_a_reflection_under_a_binding_is_the_written_constructor(
    name: str,
) -> None:
    source = (
        PICK
        + f"define via() : Dir !{{}} =\n    let a <- pick[{name}]()\n    return a\n\n"
        f"define written() : Dir !{{}} =\n    return {name}\n"
    )
    via, written = _value(source, "via"), _value(source, "written")
    assert isinstance(via, RuntimeConstructor)
    assert via == written


@pytest.mark.parametrize("position", range(3))
def test_a_reflected_element_crosses_the_host_boundary_at_its_declared_position(
    position: int,
) -> None:
    name = DIR.constructors[position]
    source = (
        HOST + f"define reflect() : Dir !{{}} =\n"
        f"    let a <- reflected[{name}]()\n"
        "    return a\n"
    )
    program = loads(source)
    element = program.run("reflect").value
    assert element == program.run("decoded", position).value
    assert int(program.run("position", element).value.item()) == position  # type: ignore[attr-defined]
    written = {name: []}
    assert int(program.run("position", written).value.item()) == position  # type: ignore[attr-defined]


def test_a_static_binder_refined_by_a_case_reads_as_its_element() -> None:
    source = (
        "index Dir = Fwd | Bwd\n\n"
        "family Box(d : Dir) : Type\n"
        "    constructor FwdBox : Box(Fwd)\n"
        "    constructor BwdBox : Int -> Box(Bwd)\n\n"
        "define which[d : Dir](b : Box(d)) : Dir !{} =\n    return d\n\n"
        "define main() : Int !{} =\n"
        "    let a <- which[Bwd](BwdBox(3))\n"
        "    let b <- which[Fwd](FwdBox)\n"
        "    return 10 * int(a) + int(b)\n"
    )
    assert int(_value(source, "main").item()) == 10  # type: ignore[attr-defined]


def test_both_machines_agree_on_a_reflected_element() -> None:
    run = loads(PROGRAM).run("p", data={"y": 0.5}, seed=0)
    compiled = loads(PROGRAM).morphism.log_joint(
        torch.zeros(1, 1), {"y": torch.tensor([0.5])}
    )
    expected = (
        -0.5 * torch.log(torch.tensor(2 * torch.pi, dtype=torch.float64))
        - 0.5 * (0.5 - 5.0) ** 2
    )
    assert float(run.value) == 5.0
    assert float(run.log_joint) == pytest.approx(float(expected), abs=1e-12)
    assert float(compiled) == pytest.approx(float(expected), abs=1e-5)


def test_the_qiec_ir_carries_a_reflection_and_rechecks_it() -> None:
    first = first_order_module(Compiler(parse(PROGRAM)).qiec_module)
    assert any(isinstance(node, StaticElement) for node in nodes(first))
    lowered = lower_qiec_ir(first)
    assert IRQiecCheckedModule.from_data(lowered.to_data()).module == lowered.module


def test_the_tensor_machine_meets_a_reflection_as_the_written_constructor() -> None:
    source = (
        PICK
        + "define via() : Int !{} =\n    let a <- pick[Up]()\n    return int(a)\n\n"
        "define written() : Int !{} =\n    let a = Up\n    return int(a)\n"
    )
    program = loads(source)
    lines = source.splitlines()
    reasons = []
    for entry in ("via", "written"):
        with pytest.raises(TensorCompileError) as refused:
            program.compile_tensor(entry)
        line = lines.index(f"define {entry}() : Int !{{}} =") + 1
        located, reason = str(refused.value).split(f"{entry}: ", 1)
        assert located == f"<source>:{line}: "
        reasons.append(reason)
    assert reasons == ["unsupported tensor term ConstructorValue"] * 2


def test_a_reflection_serializes_and_hashes_by_its_term() -> None:
    module = Compiler(parse(PICK)).qiec_module
    assert serialization.loads(serialization.dumps(module)) == module
    written = Compiler(parse(PICK.replace("return d", "return Fwd"))).qiec_module
    assert alpha_hash(module) == alpha_hash(Compiler(parse(PICK)).qiec_module)
    assert alpha_hash(module) != alpha_hash(written)


def _registry() -> KernelRegistry:
    registry = KernelRegistry()
    family = index_sort_family(DIR)
    registry.register_family(family.family)
    for constructor in family.constructors:
        registry.register_constructor(constructor)
    return registry


def test_the_kernel_types_a_reflection_as_its_sort_s_type() -> None:
    reflected = static_element(IndexVariable(name="d", sort=DIR))
    assert infer_value(reflected, _registry(), CheckContext()) == index_sort_type(DIR)


def test_the_kernel_refuses_a_reflection_of_a_size() -> None:
    term = StaticElement(
        index=IndexVariable(name="n", sort=NAT), result_type=index_sort_type(DIR)
    )
    with pytest.raises(KernelError, match="is of a finite index sort"):
        infer_value(term, _registry(), CheckContext())


def test_the_kernel_refuses_a_reflection_stating_another_type() -> None:
    term = StaticElement(index=IndexVariable(name="d", sort=DIR), result_type=BOOL)
    with pytest.raises(KernelError) as refused:
        infer_value(term, _registry(), CheckContext())
    assert refused.value.expected == index_sort_type(DIR)
    assert refused.value.actual == BOOL


def test_a_term_of_a_size_has_no_element() -> None:
    with pytest.raises(ValueError, match="is not of an index sort"):
        static_element(IndexVariable(name="n", sort=NAT))


def test_a_static_of_a_recursive_sort_read_as_a_value_is_refused() -> None:
    source = (
        "index Peano = Z | S(Peano)\n\n"
        "define f[n : Peano]() : Int !{} =\n    let k = n\n    return 0\n"
    )
    with pytest.raises(QiecDiagnosticError) as refused:
        Compiler(parse(source)).qiec_module
    assert refused.value.code == "qiec-kind"
    assert "the static 'n' is read as a value" in str(refused.value)
    assert "Peano is recursive" in str(refused.value)
