"""The position of a value of every finite type, and order statistics over it.

``int(v)`` is the position of ``v`` in its type's order and ``t[v]`` reads
the entry at that position, for a value of every finite type: a closed
family, a product, a record, an abstract alphabet once a module realizes
it. Axis erasure holds a run-time value of a closed family as its position,
so the QIEC IR and the transpile targets read it as an integer. ``argmax``, ``argmin``,
``argsort`` and the ``indices`` of ``topk`` return elements of the axis
they reduce, held as their positions whatever the axis's kind, so
``int(argmax(x))`` is the position as before on every machine.
"""

from __future__ import annotations

from fractions import Fraction

import pytest
import torch

from quivers._values import HeldValue
from quivers.dsl import Compiler, loads, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.core.exact import rational
from quivers.qiec import Ordinal, erase_axes, run_named
from quivers.qiec._tensor_compile import TensorCompileError
from quivers.qiec.discharge import discharge_module
from quivers.qiec.elimination import first_order_module, nodes
from quivers.qiec.entries import HostValue
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.index_sort_types import index_sort_family
from quivers.qiec.kinds import UserIndexSort
from quivers.qiec.numbers import NumberDomain
from quivers.transpile import UnsupportedConstruct, transpile
from quivers.transpile.qiec_ir import project_for_target

SHADES = """\
family Shade : Type
    constructor Light : Bool -> Shade
    constructor Dark : Shade

"""

COLORS = """\
family Color : Type
    constructor Red : Color
    constructor Green : Color
    constructor Blue : Color

"""


def _run(source: str, entry: str, *arguments: HostValue) -> HeldValue:
    return loads(source).run(entry, *arguments).value


def _named_run(source: str, entry: str, *arguments: torch.Tensor) -> HeldValue:
    return run_named(Compiler(parse(source)).qiec_module, entry, arguments).value


def _int(value: HeldValue) -> int:
    assert isinstance(value, torch.Tensor)
    return int(value.item())


def test_a_run_time_element_of_a_family_has_its_position() -> None:
    source = (
        SHADES + "define f(k : Int) : Int !{} =\n"
        "    let s = from_int[Shade](k)\n"
        "    return int(s)\n"
    )
    assert [_int(_run(source, "f", k)) for k in range(3)] == [0, 1, 2]


def test_a_run_time_element_of_a_family_selects_its_entry() -> None:
    source = (
        COLORS + "define f(t : Real[Color], k : Int) : Real !{} =\n"
        "    let c = from_int[Color](k)\n"
        "    return t[c]\n"
    )
    table = torch.tensor([0.5, 1.5, 2.5], dtype=torch.float64)
    assert [
        float(_named_run(source, "f", table, torch.tensor(k)))  # type: ignore[arg-type]
        for k in range(3)
    ] == [0.5, 1.5, 2.5]


def test_a_pair_with_a_family_component_has_the_mixed_radix_position() -> None:
    source = (
        COLORS + "define f(k : Int, b : Bool) : Int !{} =\n"
        "    return int((from_int[Color](k), b))\n"
    )
    assert _int(_run(source, "f", 2, True)) == 5
    assert _int(_run(source, "f", 1, False)) == 2


def test_a_position_outside_a_family_fails_the_run() -> None:
    source = SHADES + "define f(k : Int) : Shade !{} =\n    return from_int[Shade](k)\n"
    with pytest.raises(ExecutionFailure, match="outside"):
        _run(source, "f", 3)


ALPHABET = """\
object Word : {w0, w1, w2}

signature Vocabulary
    family Words : FinSet

module Small : Vocabulary
    export family Words : Type = Word

module Read(S : Vocabulary)
    export define position(k : Int) : Int !{} =
        let w = from_int[S.Words](k)
        return int(w)

module Run = Read(Small)

define main(k : Int) : Int !{} =
    Run.position(k)
"""


def test_a_run_time_symbol_of_an_abstract_alphabet_has_its_realized_position() -> None:
    assert [_int(_run(ALPHABET, "main", k)) for k in range(3)] == [0, 1, 2]


def test_the_compiled_runtime_refuses_the_position_of_a_named_type() -> None:
    program = loads(
        SHADES + "define f(ks : Int[Fin 2]) : Int[Fin 2] !{} =\n"
        "    return for j : Fin 2. int(from_int[Shade](ks[0]))\n"
    )
    with pytest.raises(
        TensorCompileError, match="the position of an element of a named type"
    ):
        program.compile_tensor("f")


def test_the_position_of_an_element_decoded_at_each_entry_is_refused() -> None:
    # the element at ``ks[j]`` differs in structure from entry to entry (Light
    # holds a Bool, Dark nothing), which no tabulation holds at every entry
    # at once
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(
            SHADES + "define f(ks : Int[Fin 2]) : Int[Fin 2] !{} =\n"
            "    return for j : Fin 2. int(from_int[Shade](ks[j]))\n"
        )
    assert raised.value.code == "qiec-axis"
    assert raised.value.line == 6
    assert "int(j)" in raised.value.message


def test_axis_erasure_reads_the_position_of_a_named_type_as_a_number() -> None:
    module = Compiler(
        parse(
            SHADES + "define f(k : Int) : Int !{} =\n"
            "    let s = from_int[Shade](k)\n"
            "    return int(s)\n"
        )
    ).qiec_module
    assert any(isinstance(node, Ordinal) for node in nodes(module))
    erased = erase_axes(module)
    assert not any(isinstance(node, Ordinal) for node in nodes(erased))
    for position in range(3):
        value = run_named(erased, "f", (torch.tensor(position),)).value
        assert _int(value) == position


PROGRAM = (
    COLORS
    + """\
object Row : FinSet 1
object Out : Real 1
object H : FinSet 3
program p : Row -> Out
    let draws : H <- sample Normal(loc=0.0, scale=1.0)
    let h = for c : Color. draws[int(c)]
    let total = {use}
    observe y <- Normal(loc=total, scale=1.0)
    return total
export p
"""
)


def test_the_position_of_an_order_statistic_over_a_named_axis_is_first_order() -> None:
    source = PROGRAM.replace("{use}", "real(int(argmax(h)))")
    first = first_order_module(Compiler(parse(source)).qiec_module)
    assert not any(isinstance(node, Ordinal) for node in nodes(first))
    rendered = transpile(parse(source), target="pyro")
    assert "argmax" in str(getattr(rendered, "source", rendered))


def test_a_run_time_element_of_a_family_is_a_position_in_a_target() -> None:
    source = PROGRAM.replace(
        "{use}", "h[from_int[Color](int(argmax(h)))] + real(int(argmax(h)))"
    )
    rendered = transpile(parse(source), target="pyro")
    text = str(getattr(rendered, "source", rendered))
    assert "argmax" in text
    assert "Color" not in text


def test_the_qiec_ir_carries_the_position_of_a_named_type() -> None:
    module = Compiler(
        parse(
            SHADES + "define f(k : Int) : Int !{} =\n"
            "    let s = from_int[Shade](k)\n"
            "    return int(s)\n"
        )
    ).qiec_module
    first = first_order_module(module)
    assert project_for_target(first, discharge_module(first), "pyro")


NAMED = (
    COLORS + "define f(x : Real[Color, Fin 2]) : {result} !{} =\n    return {body}\n"
)


def _named(result: str, body: str) -> str:
    return NAMED.replace("{result}", result).replace("{body}", body)


X = torch.tensor([[0.1, 0.9], [0.7, 0.2], [0.4, 0.5]], dtype=torch.float64)


def test_argmax_over_a_named_axis_is_an_element_of_its_type() -> None:
    source = _named("Int[Fin 2]", "int(argmax(x, axis=0))")
    assert _named_run(source, "f", X).tolist() == [1, 0]  # type: ignore[union-attr]
    elements = _named("Color[Fin 2]", "argmax(x, axis=0)")
    held = _named_run(elements, "f", X)
    assert isinstance(held, tuple)
    module = Compiler(parse(elements)).qiec_module
    names = {declaration.id: declaration.name for declaration in module.constructors}
    assert [names[item.constructor] for item in held] == ["Green", "Red"]  # type: ignore[union-attr]


def test_argmax_over_a_named_axis_is_not_an_int() -> None:
    with pytest.raises(
        QiecDiagnosticError,
        match=r"returns Color\[Fin 2\], expected Int\[Fin 2\]",
    ):
        Compiler(parse(_named("Int[Fin 2]", "argmax(x, axis=0)"))).qiec_module


def test_argmax_over_a_positional_axis_is_an_element_of_fin() -> None:
    positional = (
        "define f(x : Real[Fin 3, Fin 2]) : Fin 3 !{} =\n"
        "    let at = argmax(x, axis=0)\n"
        "    return at[1]\n"
    )
    assert _int(_named_run(positional, "f", X)) == 0


def test_argsort_and_topk_indices_over_a_named_axis_are_elements() -> None:
    order = _named("Int[Color, Fin 2]", "int(argsort(x, axis=0))")
    assert _named_run(order, "f", X).tolist() == [[0, 1], [2, 2], [1, 0]]  # type: ignore[union-attr]
    kept = _named("Int[Fin 2, Fin 2]", "int(topk(x, k=2, axis=0).indices)")
    assert _named_run(kept, "f", X).tolist() == [[1, 0], [2, 2]]  # type: ignore[union-attr]
    values = _named("Real[Fin 2, Fin 2]", "topk(x, k=2, axis=0).values")
    assert _named_run(values, "f", X).tolist() == [[0.7, 0.9], [0.4, 0.5]]  # type: ignore[union-attr]


def test_the_positions_of_topk_indices_need_no_projection() -> None:
    module = Compiler(
        parse(_named("Int[Fin 2, Fin 2]", "int(topk(x, k=2, axis=0).indices)"))
    ).qiec_module
    first = first_order_module(module)
    assert not any(isinstance(node, Ordinal) for node in nodes(first))


def test_argmax_over_an_index_sort_axis_is_an_element_of_the_sort() -> None:
    source = (
        "index Side = Left | Middle | Right\n\n"
        "define greatest(x : Real[Side]) : Side !{} =\n"
        "    return argmax(x)\n\n"
        "define position(x : Real[Side]) : Int !{} =\n"
        "    return int(argmax(x))\n"
    )
    for table, position in (([0.1, 0.4, 0.9], 2), ([0.1, 0.7, 0.4], 1)):
        x = torch.tensor(table, dtype=torch.float64)
        element = _named_run(source, "greatest", x)
        assert isinstance(element, RuntimeConstructor)
        family = index_sort_family(
            UserIndexSort(
                name="Side", constructors=("Left", "Middle", "Right"), arities=(0, 0, 0)
            )
        )
        assert element.constructor == family.constructors[position].id
        assert _int(_named_run(source, "position", x)) == position


def test_argmax_over_a_recursive_index_sort_is_refused_where_the_axis_is_written() -> (
    None
):
    source = (
        "index Peano = Zero | Succ(Peano)\n\n"
        "define f(x : Real[Peano]) : Int !{} =\n"
        "    return int(argmax(x))\n"
    )
    with pytest.raises(QiecDiagnosticError) as refused:
        Compiler(parse(source)).qiec_module
    assert refused.value.code == "qiec-kind"
    assert (refused.value.line, refused.value.column) == (3, 18)
    assert "the index sort Peano is recursive" in refused.value.message


ORDER_STATISTICS = """\
object Color : {red, green, blue}

define named(x : Real[Color]) : Color !{} =
    return argmax(x)

define named_greatest(x : Real[Color]) : Int !{} =
    return int(argmax(x))

define named_least(x : Real[Color]) : Int !{} =
    return int(argmin(x))

define positional(x : Real[Fin 3]) : Fin 3 !{} =
    return argmax(x)

define order(x : Real[Fin 3]) : Int[Fin 3] !{} =
    return int(argsort(x))

define best(x : Real[Fin 3]) : Int[Fin 2] !{} =
    return int(topk(x, k=2).indices)
"""

TIED = (Fraction(1, 3), Fraction(2, 3), Fraction(2, 3))
"""Entries with a tie for the greatest, which every order statistic breaks
by the first position."""


def _both_machines(entry: str) -> tuple[HeldValue, HeldValue]:
    module = Compiler(parse(ORDER_STATISTICS), module_name="m").qiec_module
    floating = run_named(
        module, entry, (torch.tensor([float(v) for v in TIED], dtype=torch.float64),)
    ).value
    exact = run_named(
        module, entry, (rational(list(TIED)),), numbers=NumberDomain.exact()
    ).value
    return exact, floating


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ("named_greatest", 1),
        ("named_least", 0),
        ("positional", 1),
        ("order", [0, 1, 2]),
        ("best", [1, 2]),
    ],
)
def test_the_exact_and_reference_machines_agree_on_order_statistics(
    entry: str, expected: int | list[int]
) -> None:
    exact, floating = _both_machines(entry)
    assert isinstance(exact, torch.Tensor) and isinstance(floating, torch.Tensor)
    assert exact.tolist() == floating.tolist() == expected


def test_the_exact_machine_returns_the_element_of_a_named_axis() -> None:
    exact, floating = _both_machines("named")
    assert isinstance(exact, RuntimeConstructor)
    assert exact == floating


STATISTIC = (
    COLORS
    + """\
object Row : FinSet 1
object Out : Real 1
object H : FinSet 3
program p : Row -> Out
    let draws : H <- sample Normal(loc=0.0, scale=1.0)
    let h = for c : Color. draws[int(c)]
    {use}
    observe y <- Normal(loc=total, scale=1.0)
    return total
export p
"""
)

STATISTIC_DRAWS = (0.1, 0.7, 0.4)


def _statistic_machines(use: str) -> tuple[float, float, float]:
    source = STATISTIC.replace("{use}", use)
    run = loads(source).run(
        "p", data={"y": 0.5}, sites={"draws": torch.tensor(STATISTIC_DRAWS)}, seed=0
    )
    compiled = loads(source).morphism.log_joint(
        torch.zeros(1, 1),
        {"draws": torch.tensor([STATISTIC_DRAWS]), "y": torch.tensor([0.5])},
    )
    return float(run.value), float(run.log_joint), float(compiled)


@pytest.mark.parametrize(
    ("bound", "inline", "value"),
    [
        (
            "let t = topk(h, k=2)\n    let total = sum(t.values)",
            "let total = sum(topk(h, k=2).values)",
            1.1,
        ),
        (
            "let t = topk(h, k=2)\n"
            "    let total = sum(t.values) + real(int(t.indices[0]))",
            "let total = sum(topk(h, k=2).values) + real(int(argmax(h)))",
            2.1,
        ),
        (
            "let best = argmax(h)\n    let total = real(int(best)) + h[best]",
            "let total = real(int(argmax(h))) + h[argmax(h)]",
            1.7,
        ),
    ],
)
def test_an_order_statistic_bound_by_a_let_runs_as_written_in_place(
    bound: str, inline: str, value: float
) -> None:
    bound_value, bound_reference, bound_compiled = _statistic_machines(bound)
    inline_value, inline_reference, inline_compiled = _statistic_machines(inline)
    assert bound_value == pytest.approx(value) == inline_value
    assert bound_reference == pytest.approx(inline_reference)
    assert bound_compiled == pytest.approx(bound_reference, abs=1e-5)
    assert inline_compiled == pytest.approx(inline_reference, abs=1e-5)


def test_a_let_bound_argmax_over_a_named_axis_is_first_order() -> None:
    source = STATISTIC.replace(
        "{use}", "let best = argmax(h)\n    let total = real(int(best))"
    )
    first = first_order_module(Compiler(parse(source)).qiec_module)
    assert not any(isinstance(node, Ordinal) for node in nodes(first))
    transpile(parse(source), target="pyro")


CLASS_DRAW = """\
object Row : FinSet 1
object Out : Real 1
object K : FinSet 4
morphism kernel : Row -> K ~ Categorical
program p : Row -> Out
    let v = [0.5, -1.0, 2.0, 3.5]
    let x <- sample kernel
    {use}
    return y
export p
"""


def test_a_class_draw_indexes_a_draw_argument_as_it_indexes_a_let() -> None:
    joints = []
    for use in (
        "let y <- sample Normal(loc=v[x], scale=1.0)",
        "let m = v[x]\n    let y <- sample Normal(loc=m, scale=1.0)",
    ):
        torch.manual_seed(0)
        model = loads(CLASS_DRAW.replace("{use}", use)).morphism
        joints.append(
            float(
                model.log_joint(
                    torch.zeros(1, 1),
                    {"x": torch.tensor([2]), "y": torch.tensor([1.0])},
                )
            )
        )
    assert joints[0] == pytest.approx(joints[1])


def test_a_class_draw_reads_a_draw_argument_at_the_axis_of_its_class() -> None:
    source = (
        "object Row : FinSet 1\nobject Out : Real 1\nobject K : FinSet 4\n"
        "object Three : FinSet 3\nmorphism kernel : Row -> K ~ Categorical\n"
        "program p(w : Real[Fin Three, Fin K]) : Row -> Out\n"
        "    let x <- sample kernel\n"
        "    let y <- sample Normal(loc=w[x], scale=1.0)\n"
        "    return y\nexport p\n"
    )
    with pytest.raises(QiecDiagnosticError, match="has extent 3"):
        loads(source)


def test_a_field_of_a_record_written_in_place_is_that_fields_value() -> None:
    source = "define f(k : Int) : Int !{} =\n    return {a = k, b = k + 1}.b\n"
    assert _int(_run(source, "f", 4)) == 5


KERNEL_DRAW = """\
object Row : Real 2
object Out : Real 1
object K : FinSet 4
morphism kernel : Row -> K ~ Categorical
program p(v : Real[Fin K]) : Row -> Out
    {draw}
    let m = v[{index}]
    observe y <- Normal(loc=m, scale=1.0)
    return y
export p
"""


def _kernel_draw(draw: str, index: str) -> str:
    return KERNEL_DRAW.replace("{draw}", draw).replace("{index}", index)


def _rendered(source: str, target: str) -> str | list[str]:
    try:
        rendered = transpile(parse(source), target=target)
    except UnsupportedConstruct as refused:
        return refused.kinds
    return str(getattr(rendered, "source", rendered))


@pytest.mark.parametrize("draw", ["let x <- sample kernel", "observe x <- kernel"])
@pytest.mark.parametrize("target", ["pyro", "stan"])
def test_a_kernel_draw_of_fin_k_erases_to_its_position_on_every_target(
    draw: str, target: str
) -> None:
    element = _rendered(_kernel_draw(draw, "x"), target)
    position = _rendered(_kernel_draw(draw, "int(x)"), target)
    assert element == position
    if target == "pyro":
        assert isinstance(element, str) and "Categorical" in element


def test_a_kernel_draw_of_fin_k_compiles_as_its_position() -> None:
    joints = []
    for index in ("x", "int(x)"):
        torch.manual_seed(0)
        model = loads(_kernel_draw("let x <- sample kernel", index)).morphism
        joints.append(
            float(
                model.log_joint(
                    torch.zeros(1, 2),
                    {
                        "v": torch.tensor([[0.5, -1.0, 2.0, 3.5]]),
                        "x": torch.tensor([2]),
                        "y": torch.tensor([1.0]),
                    },
                )
            )
        )
    assert joints[0] == pytest.approx(joints[1])


FAMILY_PARAMETER = """\
family Color : Type
    constructor Red : Color
    constructor Green : Color
    constructor Blue : Color

object Row : Real 1
object Out : Real 1
program p(c : Color) : Row -> Out
    let y <- sample Normal(loc=real(int(c)), scale=1.0)
    return y
export p
"""


FAMILY_PARAMETER_LET = FAMILY_PARAMETER.replace(
    "    let y <- sample Normal(loc=real(int(c)), scale=1.0)\n",
    "    let k = int(c)\n    let y <- sample Normal(loc=real(k), scale=1.0)\n",
)


@pytest.mark.parametrize(
    "source", [FAMILY_PARAMETER, FAMILY_PARAMETER_LET], ids=["argument", "let"]
)
@pytest.mark.parametrize(("constructor", "position"), [("Red", 0), ("Blue", 2)])
def test_a_compiled_program_takes_the_position_of_a_family_parameter_as_a_run_does(
    source: str, constructor: str, position: int
) -> None:
    program = loads(source)
    compiled = program.morphism
    assert compiled is not None
    joint = compiled.log_joint(  # type: ignore[operator]
        torch.zeros(1, 1), {"c": {constructor: []}, "y": torch.tensor([0.5])}
    )
    run = program.run(
        "p",
        data={"c": {constructor: []}, "row": torch.zeros(1)},
        sites={"y": torch.tensor(0.5)},
    )
    expected = torch.distributions.Normal(float(position), 1.0).log_prob(
        torch.tensor(0.5)
    )
    assert float(joint) == pytest.approx(float(expected))
    assert float(run.log_joint) == pytest.approx(float(expected))  # type: ignore[arg-type]


NESTED_HEAD = """\
object Flow : {s, f}

define main() : Int !{} =
    let all = for k : Flow. k
    let boxed = for k : Flow. {x = k}
"""


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("sum over j : Flow. int(all[j])", 2),
        ("sum over j : Flow. int(boxed[j].x)", 2),
        ("sum(map(all, r -> int(r)))", 2),
        ("sum(map(boxed, r -> int(r.x)))", 2),
    ],
    ids=["reduction", "reduction-field", "map", "map-field"],
)
def test_a_position_selected_by_a_nested_index_inside_a_tabulation_runs(
    body: str, expected: int
) -> None:
    # the nested comprehension is taken as further axes of the table, so the
    # selection of an element by its index is a selection by the table's
    source = (
        NESTED_HEAD
        + f"    let e = for k : Flow. {body}\n"
        + "    return sum over k : Flow. e[k]\n"
    )
    assert _int(_run(source, "main")) == expected


def test_a_host_entry_selected_by_a_nested_index_inside_a_tabulation_runs() -> None:
    source = (
        "define main(names : String[Fin 2]) : Int !{} =\n"
        "    let e = for k : Fin 3. sum over j : Fin 2. "
        'select(names[j] == "b", 1, 0)\n'
        "    return sum over k : Fin 3. e[k]\n"
    )
    assert _int(_run(source, "main", ["a", "b"])) == 3
