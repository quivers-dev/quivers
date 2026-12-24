"""A program let holds an element of a positional sum or a variant.

``(inj[k](x) : A + B)`` is the element ``x`` of the summand at position
``k``, at the sum the annotation names, and ``<l = x>`` is the variant
with alternative ``l`` carrying ``x``. Such a let is lowered from its
checked, erased form: a variant is the constructor of its generated
family, and a sum element stays one, which the compiled runtime holds as
the checked machine does, the summand's element computed as the model
body's value at its position. So the module loads through every entry
point and a host run returns the program's value. A case on the sum in a
callee has no step on the compiled runtime, which refuses the program at
the call, located, and the reference machine returns the summand's branch.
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
from quivers.effects.checked_program import CheckedProgram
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


#: Each summand, and the value ``out(0.5)`` returns through its branch.
CASED = {
    "real summand": ("inj[0](2.0 + a)", 3.0),
    "integer summand": ("inj[1](3)", 3.5),
}


def _cased(injection: str) -> str:
    return f"""\
object Row : FinSet 1
object Out : Real 1

define pick(s : Real + Int) : Real !{{}} =
    case s
        inj[0](r) =>
            return r
        inj[1](n) =>
            return real(n)

program out(a : Real) : Row -> Out
    let s = ({injection} : Real + Int)
    let r <- pick(s)
    let t = r + a
    return t

export out
"""


@pytest.mark.parametrize("form", sorted(CASED))
def test_a_case_on_the_sum_runs_on_the_reference_machine(form: str) -> None:
    injection, expected = CASED[form]
    module = loads(_cased(injection))
    morphism = module.morphism
    assert isinstance(morphism, CheckedProgram)
    assert str(morphism.refusal) == (
        "line 13, col 4: program 'out' cannot be fit on the compiled runtime: "
        "`let r <- pick(...)` runs a SumCase in `pick`, which the compiled "
        "runtime has no step for. The program still runs on the reference machine"
    )
    torch.testing.assert_close(
        torch.as_tensor(module.run("out", 0.5).value).double(),
        torch.tensor(expected).double(),
    )
