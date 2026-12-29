"""A program let holds an element of a positional sum or a variant.

``(inj[k](x) : A + B)`` is the element ``x`` of the summand at position
``k``, at the sum the annotation names, and ``<l = x>`` is the variant
with alternative ``l`` carrying ``x``. Such a let is lowered from its
checked, erased form: a variant is the constructor of its generated
family, and a sum element stays one, which the compiled runtime holds as
the checked machine does, the summand's element computed as the model
body's value at its position. So the module loads through every entry
point and a host run returns the program's value.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.check import check_file
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import load, loads, parse
from quivers.dsl.compiler._call_lowering import _checked_bindings
from quivers.dsl.compiler.programs import _ProgramsMixin
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.inference.trace import trace
from quivers.qiec.evaluator import RuntimeInjection
from quivers.qiec.terms import Return
from quivers.testing import run_module
from quivers.transpile._builtin_spellings import RUNTIME_TARGET
from quivers.transpile._pure_calls import _expression

#: Each bound value.
VALUES = {
    "real summand": "(inj[0](2.0 + a) : Real + Int)",
    "integer summand": "(inj[1](3) : Real + Int)",
    "variant": "<slider = a>",
}

#: Each sum element, with its position and its summand's element at
#: ``a = 0.5``.
SUMMANDS = {
    "real summand": (VALUES["real summand"], 0, 2.5),
    "integer summand": (VALUES["integer summand"], 1, 3.0),
}


def _source(value: str) -> str:
    return f"""\
object Row : FinSet 1
object Out : Real 1

program out(a : Real) : Row -> Out
    let s = {value}
    let t = a + 1.0
    return t

define drawn(a : Real) : Real !{{}} =
    let x <- out(a)
    return x

test "the checked machine runs the program" =
    expect drawn(0.5) == 1.5 within 1e-12

define applied = out(a)
export applied
"""


@pytest.mark.parametrize("form", sorted(VALUES))
def test_every_entry_point_accepts_the_let(form: str, tmp_path: Path) -> None:
    source = _source(VALUES[form])
    path = tmp_path / "held.qvr"
    path.write_text(source, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"], [
        result.message for result in report.results
    ]
    assert [d for d in check_file(path) if d.severity == "error"] == []
    load(path)
    loads(source)


@pytest.mark.parametrize("form", sorted(VALUES))
def test_a_host_run_returns_the_programs_value(form: str) -> None:
    morphism = loads(_source(VALUES[form])).morphism
    assert isinstance(morphism, MonadicProgram)
    output = trace(
        morphism, torch.zeros(1, 1), observations={"a": torch.tensor(0.5)}
    ).output
    assert isinstance(output, torch.Tensor)
    torch.testing.assert_close(output.flatten().double(), torch.tensor([1.5]).double())


@pytest.mark.parametrize("form", sorted(SUMMANDS))
def test_the_compiled_runtime_holds_the_sum_element_as_the_checked_machine(
    form: str,
) -> None:
    value, position, payload = SUMMANDS[form]
    module = lower_qvr_to_qiec(parse(_source(value)), module_name="held")
    entry = next(item for item in module.entries if item.name == "out")
    body = next(
        item.body for item in module.computations if item.id == entry.computation
    )
    _, bound = _checked_bindings(body)["s"]
    assert isinstance(bound, Return)
    held = _ProgramsMixin._compile_let_expr(
        _expression(bound.value, {}, RUNTIME_TARGET, "out")
    )({"a": torch.tensor(0.5, dtype=torch.float64)})
    assert isinstance(held, RuntimeInjection), held
    assert held.position == position
    assert float(torch.as_tensor(held.payload)) == pytest.approx(payload, rel=1e-12)


def test_a_name_made_for_a_field_is_not_one_the_scope_binds() -> None:
    """The field of ``s`` is bound to a new name, and ``s_0`` stays the let's."""
    program = loads(
        "family Held : Type\n"
        "    constructor Kept : Real -> Held\n"
        "    constructor Gone : Held\n\n"
        "object One : FinSet 1\n\n"
        "define pick(x : Real) : Real !{} =\n"
        "    let s = Kept(x + 1.0)\n"
        "    let s_0 = 5.0 * x\n"
        "    case s\n"
        "        Gone =>\n"
        "            return s_0\n"
        "        Kept(y) =>\n"
        "            return y + s_0\n\n"
        "program scored(x : Real) : One -> Int\n"
        "    let v <- pick(x)\n"
        "    score t = v\n"
        "    let point = 0\n"
        "    return point\n\n"
        "export scored\n"
    ).morphism
    assert isinstance(program, MonadicProgram)
    joint = program.log_joint(torch.zeros(1, 1), {"x": torch.tensor(2.0)})
    assert joint.item() == pytest.approx((2.0 + 1.0) + 5.0 * 2.0)
