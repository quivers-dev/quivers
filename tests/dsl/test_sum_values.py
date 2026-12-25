"""Run-time elements of a positional sum ``A + B``.

``inj[k](x)`` is the element ``x`` of the summand at position ``k``, read
at the sum the position it stands in calls for. Its position in the sum is
the sizes of the summands before it plus the position of ``x``, so
``argmax`` over an axis ``Real[A + B]`` returns one. A case analysis takes
one branch per summand, written ``inj[k](a) =>``. The reference machine
runs these values, the exact machine agrees with it, and a compiled
runtime refuses them by name. The QIEC IR and the transpile targets hold
an element of a finite sum as its position.
"""

from __future__ import annotations

import re

import pytest
import torch

from quivers._values import HeldValue
from quivers.core.exact import rational
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import Compiler, loads, parse
from quivers.effects.checked_program import CheckedProgram
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import run_named
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec._tensor_compile import TensorCompileError
from quivers.qiec.discharge import discharge_module
from quivers.qiec.elimination import first_order_module, nodes
from quivers.qiec.evaluator import RuntimeInjection
from quivers.qiec.execution import _json_value
from quivers.qiec.host_values import stored_host_value
from quivers.qiec.module import declaration_registry
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.checking import (
    CheckContext,
    KernelError,
    KernelRegistry,
    infer_computation,
    infer_value,
)
from quivers.qiec.terms import (
    LiteralValue,
    Local,
    Return,
    SumBranch,
    SumCase,
    SumInjection,
    Var,
)
from quivers.qiec.types import BOOL, INT, fin_type, sum_type
from quivers.qiec.types import IndexLiteral, TypeExpr
from quivers.qiec.kinds import NAT
from quivers.transpile import transpile
from quivers.transpile.qiec_ir import project_for_target
from tests.dsl._checked_runtime import checked_program

COLORS = """\
family Color : Type
    constructor Red : Color
    constructor Green : Color
    constructor Blue : Color

"""

SUMS = (
    COLORS
    + """\
define position_of_color(k : Int) : Int !{} =
    let x = from_int[Color](k)
    let c : Color + Bool = inj[0](x)
    return int(c)

define position_of_truth(b : Bool) : Int !{} =
    let c : Color + Bool = inj[1](b)
    return int(c)

define element_at(k : Int) : Color + Bool !{} =
    return from_int[Color + Bool](k)

define classify(c : Color + Bool) : Int !{} =
    case c
        inj[0](x) =>
            return int(x)
        inj[1](b) =>
            return 10 + int(b)

define classify_by_function(c : Color + Bool) : Int !{} =
    let g : Color + Bool -> Int = case { inj[1](b) => 10 + int(b), inj[0](x) => int(x) }
    return g(c)

define best(t : Real[Color + Bool]) : Color + Bool !{} =
    return argmax(t)

define read_best(t : Real[Color + Bool]) : Real !{} =
    let c = argmax(t)
    return t[c]

define tensor_injection(t : Real[Fin 3]) : Real[Fin 3] !{} =
    let c : Color + Bool = inj[1](true)
    return for j : Fin 3. t[j] + real(int(c))
"""
)


def _run(entry: str, *arguments: torch.Tensor | HeldValue) -> HeldValue:
    return run_named(Compiler(parse(SUMS)).qiec_module, entry, arguments).value


def _int(value: HeldValue) -> int:
    assert isinstance(value, torch.Tensor)
    return int(value.item())


def test_an_injection_is_at_the_offset_of_its_summand() -> None:
    colors = [_int(_run("position_of_color", torch.tensor(k))) for k in range(3)]
    truths = [
        _int(_run("position_of_truth", torch.tensor(flag))) for flag in (False, True)
    ]
    assert colors == [0, 1, 2]
    assert truths == [3, 4]


def test_the_element_at_a_position_round_trips() -> None:
    module = Compiler(parse(SUMS)).qiec_module
    elements = [
        run_named(module, "element_at", (torch.tensor(k),)).value for k in range(5)
    ]
    assert [
        element.position
        for element in elements
        if isinstance(element, RuntimeInjection)
    ] == [0, 0, 0, 1, 1]
    assert [
        _int(run_named(module, "classify", (element,)).value) for element in elements
    ] == [
        0,
        1,
        2,
        10,
        11,
    ]


def test_a_case_function_agrees_with_a_case_whatever_the_branch_order() -> None:
    module = Compiler(parse(SUMS)).qiec_module
    for k in range(5):
        element = run_named(module, "element_at", (torch.tensor(k),)).value
        assert _int(
            run_named(module, "classify_by_function", (element,)).value
        ) == _int(run_named(module, "classify", (element,)).value)


@pytest.mark.parametrize(
    ("weights", "position", "payload"),
    [((0.1, 0.3, 0.2, 0.9, 0.05), 1, False), ((0.1, 0.3, 0.95, 0.9, 0.05), 0, None)],
)
def test_argmax_over_a_sum_axis_returns_an_injection(
    weights: tuple[float, ...], position: int, payload: bool | None
) -> None:
    best = _run("best", torch.tensor(weights))
    assert isinstance(best, RuntimeInjection)
    assert best.position == position
    if payload is not None:
        assert bool(best.payload) is payload
    assert _int(_run("classify", best)) == (10 if position else 2)


def test_the_exact_machine_returns_the_same_injection() -> None:
    module = Compiler(parse(SUMS)).qiec_module
    weights = [1, 3, 2, 9, 0]
    exact = run_named(
        module, "best", (rational(weights),), numbers=NumberDomain.exact()
    ).value
    floating = run_named(
        module, "best", (torch.tensor([float(w) for w in weights]),)
    ).value
    assert isinstance(exact, RuntimeInjection) and isinstance(
        floating, RuntimeInjection
    )
    assert exact.position == floating.position == 1
    assert bool(exact.payload) is bool(floating.payload) is False


def test_an_entry_is_read_at_an_injection() -> None:
    weights = torch.tensor([0.1, 0.3, 0.2, 0.9, 0.05])
    assert float(_run("read_best", weights)) == pytest.approx(0.9)


@pytest.mark.parametrize(
    ("body", "code", "location", "needle"),
    [
        (
            "define f(x : Color) : Int !{} =\n    let c = inj[0](x)\n    return 0\n",
            "qiec-type",
            (7, 12),
            "state the sum",
        ),
        (
            "define f(x : Color) : Color + Bool !{} =\n    return inj[2](x)\n",
            "qiec-type",
            (7, 15),
            "positions 0 to 1, not 2",
        ),
        (
            "define f(x : Color) : Color + Bool !{} =\n    return inj[1](x)\n",
            "qiec-type",
            (7, 18),
            "summand 1 of (Color + Bool) is Bool, not Color",
        ),
        (
            "define f(x : Color) : Color + Bool !{} =\n"
            "    let y <- inj[0](x)\n    return y\n",
            "qiec-route",
            (7, 13),
            "`<-` does not bind",
        ),
        (
            "define f(c : Color + Bool) : Int !{} =\n    case c\n"
            "        inj[0](x) =>\n            return int(x)\n",
            "qiec-coverage",
            (7, 4),
            "inj[1](_)",
        ),
        (
            "define f(c : Color + Bool) : Int !{} =\n    case c\n"
            "        inj[n](x) =>\n            return 0\n"
            "        inj[1](b) =>\n            return 1\n",
            "qiec-coverage",
            (8, 8),
            "a name in the brackets is not a position",
        ),
        (
            "define f(c : Color + Bool) : Int !{} =\n"
            "    let g : Color + Bool -> Int = case { inj[0](x) => 0 }\n"
            "    return g(c)\n",
            "qiec-coverage",
            None,
            "misses inj[1]",
        ),
    ],
)
def test_an_ill_formed_injection_or_case_is_refused_where_it_is_written(
    body: str, code: str, location: tuple[int, int] | None, needle: str
) -> None:
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(COLORS + body)
    assert refused.value.code == code
    assert needle in str(refused.value)
    if location is not None:
        assert (refused.value.line, refused.value.column) == location


def test_axis_erasure_holds_a_finite_sum_value_as_its_position() -> None:
    module = Compiler(parse(SUMS)).qiec_module
    first = first_order_module(module)
    kinds = {type(node) for node in nodes(first)}
    assert SumInjection not in kinds and SumCase not in kinds
    for name, size in (("position_of_color", 3), ("position_of_truth", 2)):
        for position in range(size):
            argument = (
                torch.tensor(position)
                if name == "position_of_color"
                else torch.tensor(bool(position))
            )
            before, after = (
                run_named(held, name, (argument,)).value for held in (module, first)
            )
            assert isinstance(before, torch.Tensor)
            assert isinstance(after, torch.Tensor)
            offset = 0 if name == "position_of_color" else 3
            assert int(before) == int(after) == offset + position


def test_the_compiled_runtime_refuses_an_element_of_a_sum() -> None:
    with pytest.raises(TensorCompileError, match="an element of a positional sum"):
        loads(SUMS).compile_tensor("tensor_injection")


def test_the_qiec_ir_carries_an_element_of_a_sum() -> None:
    first = first_order_module(Compiler(parse(SUMS)).qiec_module)
    assert project_for_target(first, discharge_module(first), "pyro")


PROGRAM = (
    COLORS
    + """\
object Row : FinSet 1
object Out : Real 1
object H : FinSet 5
program p : Row -> Out
    let draws : H <- sample Normal(loc=0.0, scale=1.0)
    let h = for c : Color + Bool. draws[int(c)]
    let best = argmax(h)
    let total = {use}
    observe y <- Normal(loc=total, scale=1.0)
    return total
export p
"""
)

DRAWS = (0.1, 0.7, 0.4, 0.9, 0.2)


@pytest.mark.parametrize(("use", "value"), [("real(int(best))", 3.0), ("h[best]", 0.9)])
def test_a_let_bound_argmax_over_a_sum_runs_compiles_and_transpiles(
    use: str, value: float
) -> None:
    source = PROGRAM.replace("{use}", use)
    run = loads(source).run(
        "p", data={"y": 0.5}, sites={"draws": torch.tensor(DRAWS)}, seed=0
    )
    compiled = loads(source).morphism.log_joint(
        torch.zeros(1, 1), {"draws": torch.tensor([DRAWS]), "y": torch.tensor([0.5])}
    )
    assert float(run.value) == pytest.approx(value)
    assert float(compiled) == pytest.approx(float(run.log_joint), abs=1e-5)
    transpile(parse(source), target="pyro")


def test_a_transpile_target_reads_an_element_of_a_sum_as_its_position() -> None:
    source = PROGRAM.replace(
        "    let total = {use}\n",
        "    let c = (inj[1](true) : Color + Bool)\n"
        "    let total = real(int(c)) + h[best]\n",
    )
    rendered = transpile(parse(source), target="pyro")
    # inj[1](true) follows the three colors and false
    assert re.search(r"\bc = 4\b", str(rendered))


SUM = sum_type(fin_type(IndexLiteral(value=2, sort=NAT)), BOOL)


def _branch(name: str, type_: TypeExpr) -> SumBranch:
    binder = Local(name=name, type=type_)
    return SumBranch(binder=binder, body=Return(value=LiteralValue(value=0, type=INT)))


@pytest.mark.parametrize(
    ("branches", "needle"),
    [
        (
            lambda: (_branch("a", fin_type(IndexLiteral(value=2, sort=NAT))),),
            "one branch per summand",
        ),
        (
            lambda: (
                _branch("a", fin_type(IndexLiteral(value=2, sort=NAT))),
                _branch("b", INT),
            ),
            "summand 1",
        ),
    ],
    ids=["missing-branch", "wrong-binder"],
)
def test_the_checker_holds_a_sum_case_to_one_branch_per_summand(
    branches: object, needle: str
) -> None:
    element = Local(name="element", type=SUM)
    case = SumCase(
        scrutinee=Var(local=element),
        branches=branches(),  # type: ignore[operator]
        result_type=INT,
    )
    with pytest.raises(KernelError, match=needle):
        infer_computation(case, KernelRegistry(), CheckContext().extend(element))


@pytest.mark.parametrize(
    ("position", "payload", "needle"),
    [
        (2, LiteralValue(value=True, type=BOOL), "positions 0 to 1, not 2"),
        (1, LiteralValue(value=1, type=INT), "summand 1"),
    ],
    ids=["no-summand", "wrong-payload"],
)
def test_the_checker_holds_an_injection_to_its_summand(
    position: int, payload: LiteralValue, needle: str
) -> None:
    with pytest.raises(KernelError, match=needle):
        infer_value(
            SumInjection(position=position, payload=payload, result_type=SUM),
            KernelRegistry(),
            CheckContext(),
        )


HOST = (
    COLORS
    + """\
define position(c : Color + Bool) : Int !{} =
    return int(c)

define held(t : Real[Fin 2], r : {a : Real, b : Color + Bool}) : Real[Fin 2] !{} =
    return t

object Row : Real 1
object Out : Real 1
program drawn(c : Color + Bool) : Row -> Out
    let y <- sample Normal(loc=real(int(c)), scale=1.0)
    return y

program ignored(c : Color + Bool) : Row -> Out
    let y <- sample Normal(loc=0.0, scale=1.0)
    return y
export drawn
"""
)
"""Computations and programs taking an element of a sum from the host.

``drawn`` takes the position of its parameter, so it runs as its checked
computation; ``ignored`` does not, so it compiles to native steps.
"""


def _refusal(raised: pytest.ExceptionInfo[ExecutionFailure]) -> tuple[str, int | None]:
    """The code and line of a host-boundary refusal.

    Parameters
    ----------
    raised : pytest.ExceptionInfo[ExecutionFailure]
        The refusal.

    Returns
    -------
    tuple[str, int | None]
        Its code and the line of the entry it is located at.
    """
    diagnostic = raised.value.diagnostic
    assert diagnostic.origin is not None
    return diagnostic.code, diagnostic.origin.line


SAME = """
define same(c : Color + Bool) : Color + Bool !{} =
    return c
"""

ELEMENTS = [
    {"inj[0]": {"Red": []}},
    {"inj[0]": {"Green": []}},
    {"inj[0]": {"Blue": []}},
    {"inj[1]": False},
    {"inj[1]": True},
]
"""The JSON form of each element of ``Color + Bool``, in the sum's order."""


@pytest.mark.parametrize("position", range(5))
def test_a_host_element_of_a_sum_is_written_as_its_injection(position: int) -> None:
    program = loads(HOST)
    assert _int(program.run("position", ELEMENTS[position]).value) == position


@pytest.mark.parametrize("position", range(5))
def test_a_stored_element_of_a_sum_reads_back_as_the_element(position: int) -> None:
    program = loads(HOST + SAME)
    stored = _json_value(program.run("same", position).value)
    module = Compiler(parse(HOST + SAME)).qiec_module
    same = next(c for c in module.computations if c.name == "same")
    read = stored_host_value(
        declaration_registry(module), same.parameters[0].type, stored
    )
    assert read == ELEMENTS[position]
    assert _int(program.run("position", read).value) == position


@pytest.mark.parametrize(
    ("value", "path", "detail"),
    [
        ([{"Red": []}], "$c", "a JSON object with one key, inj[0] or inj[1]"),
        ({"inj[0]": 0, "inj[1]": 0}, "$c", "a JSON object with one key"),
        ({"inj[2]": 0}, "$c", "'inj[2]' names no summand; they are inj[0], inj[1]"),
        ({"inj[1]": 2}, "$c.inj[1]", "2 is not a position of Bool"),
        ({"inj[0]": {"Teal": []}}, "$c.inj[0]", "Teal"),
    ],
    ids=["array", "two-keys", "no-summand", "payload-position", "payload-family"],
)
def test_a_host_value_that_is_no_element_of_a_sum_is_refused_where_it_fails(
    value: object, path: str, detail: str
) -> None:
    with pytest.raises(ExecutionFailure) as raised:
        loads(HOST).run("position", value)  # type: ignore[arg-type]
    assert _refusal(raised) == ("qiec-run-argument", 6)
    assert f": {path} does not read as" in str(raised.value)
    assert detail in str(raised.value)


@pytest.mark.parametrize("position", range(5))
def test_a_host_position_of_a_sum_reads_as_from_int_reads_it(position: int) -> None:
    program = loads(HOST)
    assert _int(program.run("position", position).value) == position
    assert _int(program.run("position", torch.tensor(position)).value) == position
    run = program.run(
        "drawn",
        data={"c": position, "row": torch.zeros(1)},
        sites={"y": torch.tensor(0.5)},
    )
    expected = torch.distributions.Normal(float(position), 1.0).log_prob(
        torch.tensor(0.5)
    )
    assert float(run.log_joint) == pytest.approx(float(expected))  # type: ignore[arg-type]


def test_a_host_position_outside_a_sum_is_refused_with_its_size() -> None:
    with pytest.raises(ExecutionFailure) as raised:
        loads(HOST).run("position", 5)
    assert _refusal(raised) == ("qiec-run-argument", 6)
    assert str(raised.value).endswith(
        "$c does not read as (Color + Bool): 5 is not a position of (Color + Bool), "
        "whose 5 elements are at the integer positions 0 to 4"
    )


def test_a_run_passes_an_element_of_a_sum_another_run_returned() -> None:
    axis = "(Color + Bool)"
    weights = {
        "dims": [axis],
        "coords": {
            axis: [
                "inj[0](Red)",
                "inj[0](Green)",
                "inj[0](Blue)",
                "inj[1](false)",
                "inj[1](true)",
            ]
        },
        "data": [0.1, 0.3, 0.2, 0.9, 0.05],
    }
    program = loads(SUMS)
    best = program.run("best", weights).value
    assert isinstance(best, RuntimeInjection)
    assert _int(program.run("classify", best).value) == 10


@pytest.mark.parametrize(
    ("entry", "line", "named"),
    [
        ("position", 6, "is at (Color + Bool):"),
        ("held", 9, "holds elements of the sum (Color + Bool):"),
    ],
)
def test_a_compiled_computation_refuses_a_parameter_of_a_sum_at_its_entry(
    entry: str, line: int, named: str
) -> None:
    with pytest.raises(ExecutionFailure, match="has no tensor form") as raised:
        loads(HOST).compile_tensor(entry)
    assert _refusal(raised) == ("qiec-run-argument", line)
    assert named in str(raised.value)


@pytest.mark.parametrize("position", range(5))
def test_a_checked_program_reads_a_host_position_of_a_sum(position: int) -> None:
    morphism = checked_program(HOST)
    joint = morphism.log_joint(
        torch.zeros(1, 1), {"c": torch.tensor([position]), "y": torch.tensor([0.5])}
    )
    expected = torch.distributions.Normal(float(position), 1.0).log_prob(
        torch.tensor(0.5)
    )
    assert float(joint) == pytest.approx(float(expected))


@pytest.mark.parametrize("compiled", ["checked", "native"])
@pytest.mark.parametrize("entry", ["drawn", "ignored"])
@pytest.mark.parametrize("position", range(5))
def test_both_runtimes_read_an_element_of_a_sum_by_position_or_injection(
    entry: str, position: int, compiled: str
) -> None:
    source = HOST.replace("export drawn", f"export {entry}")
    morphism = (
        checked_program(source) if compiled == "checked" else loads(source).morphism
    )
    assert isinstance(morphism, MonadicProgram)
    assert isinstance(morphism, CheckedProgram) is (compiled == "checked")
    loc = float(position) if entry == "drawn" else 0.0
    expected = torch.distributions.Normal(loc, 1.0).log_prob(torch.tensor(0.5))
    for given in (position, torch.tensor([position]), ELEMENTS[position]):
        joint = morphism.log_joint(
            torch.zeros(1, 1),
            {"c": given, "y": torch.tensor([0.5])},  # type: ignore[dict-item]
        )
        assert float(joint) == pytest.approx(float(expected))
