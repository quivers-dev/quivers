"""``let s : T = v`` in a program binds ``v`` checked against ``T``.

The annotated binder means the annotated value, ``let s = (v : T)``: both
spellings load through every entry point, run to the same value on the
host and on the checked machine, and refuse the same mismatched value. A
draw's ``:`` still names the plate the draw is indexed by.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.check import check_file
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import QiecDiagnosticError, load, loads, parse
from quivers.dsl.ast_nodes import LetExprVar, LetStep, ProgramDecl, ReportStep
from quivers.dsl.emit import EmitError, module_to_source
from quivers.inference.trace import trace
from quivers.testing import run_module

HEAD = """\
object Row : FinSet 1
object Out : Real 1

family Holder : Type
    constructor Empty : Holder
    constructor Full : Real -> Holder

define weight(h : Holder) : Real !{} =
    case h
        Empty =>
            return 0.0
        Full(x) =>
            return x

define pick(s : Real + Int) : Real !{} =
    case s
        inj[0](r) =>
            return r
        inj[1](n) =>
            return real(n)

"""

#: Each binding's name, type and value, the step reading it as ``c``, and
#: ``c + a`` at ``a = 0.5``.
BINDINGS = {
    "real": ("s", "Real", "2", "let c = s * 1.5", 3.5),
    "tensor": ("s", "Real[Fin 2]", "[1, 3]", "let c = s[1]", 3.5),
    "sum": ("s", "Real + Int", "inj[1](3)", "let c <- pick(s)", 3.5),
    "family": ("s", "Holder", "Holder.Full(a + 1.0)", "let c <- weight(s)", 2.0),
}


def _source(form: str, *, annotated: bool) -> str:
    """The module binding a value at a stated type, in either spelling.

    Parameters
    ----------
    form : str
        The key of the binding in ``BINDINGS``.
    annotated : bool
        Whether the binder states the type, or the value carries it.

    Returns
    -------
    str
        The module.
    """
    name, type_, value, read, expected = BINDINGS[form]
    binding = (
        f"let {name} : {type_} = {value}"
        if annotated
        else f"let {name} = ({value} : {type_})"
    )
    return (
        HEAD
        + f"""program out(a : Real) : Row -> Out
    {binding}
    {read}
    let t = c + a
    return t

define drawn(a : Real) : Real !{{}} =
    let x <- out(a)
    return x

test "the checked machine runs the program" =
    expect drawn(0.5) == {expected} within 1e-12

define applied = out(a)
export applied
"""
    )


def _host(source: str) -> torch.Tensor:
    """The output of one host run at ``a = 0.5``.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    torch.Tensor
        The program's output.
    """
    morphism = loads(source).morphism
    assert isinstance(morphism, MonadicProgram)
    output = trace(
        morphism,
        torch.zeros(1, 1),
        observations={"a": torch.tensor(0.5, dtype=torch.float64)},
    ).output
    assert isinstance(output, torch.Tensor)
    return output.flatten().double()


@pytest.mark.parametrize("form", sorted(BINDINGS))
def test_every_entry_point_reads_the_annotated_binder(
    form: str, tmp_path: Path
) -> None:
    source = _source(form, annotated=True)
    path = tmp_path / "annotated.qvr"
    path.write_text(source, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"], [
        result.message for result in report.results
    ]
    assert [d for d in check_file(path) if d.severity == "error"] == []
    load(path)


@pytest.mark.parametrize("form", sorted(BINDINGS))
def test_a_host_run_agrees_with_the_annotated_value(form: str) -> None:
    expected = torch.tensor([BINDINGS[form][-1]], dtype=torch.float64)
    torch.testing.assert_close(_host(_source(form, annotated=True)), expected)
    torch.testing.assert_close(_host(_source(form, annotated=False)), expected)


@pytest.mark.parametrize("annotated", [True, False])
def test_the_spelling_survives_emission(annotated: bool) -> None:
    emitted = module_to_source(parse(_source("sum", annotated=annotated)))
    assert ("let s : Real + Int = inj[1](3)" in emitted) is annotated
    program = next(
        statement
        for statement in parse(emitted).statements
        if isinstance(statement, ProgramDecl)
    )
    step = program.draws[0]
    assert isinstance(step, LetStep)
    assert step.annotated is annotated


@pytest.mark.parametrize("step_type", [LetStep, ReportStep])
def test_a_stated_type_needs_a_let_of_an_annotated_value(
    step_type: type[LetStep],
) -> None:
    module = parse(_source("sum", annotated=True))
    step = step_type(name="s", value=LetExprVar(name="a"), annotated=True)
    statements = tuple(
        statement.with_(draws=(step,))
        if isinstance(statement, ProgramDecl)
        else statement
        for statement in module.statements
    )
    with pytest.raises(EmitError, match="'s' states its type"):
        module_to_source(module.with_(statements=statements))


@pytest.mark.parametrize("annotated", [True, False])
def test_a_value_not_of_the_stated_type_is_refused(annotated: bool) -> None:
    binding = (
        "let s : Real = Holder.Empty" if annotated else "let s = (Holder.Empty : Real)"
    )
    source = (
        HEAD
        + f"program out(a : Real) : Row -> Out\n    {binding}\n    return s\n\n"
        + "define applied = out(a)\nexport applied\n"
    )
    with pytest.raises(QiecDiagnosticError, match="Holder"):
        loads(source)


def test_a_draws_colon_names_its_plate() -> None:
    source = """\
object Row : FinSet 1
object Item : FinSet 3
object Out : Real 1
program p : Row -> Out
    let m : Real = 2
    let y : Item <- sample Normal(loc=m, scale=1.0)
    let t = sum(y)
    return t
export p
"""
    morphism = loads(source).morphism
    assert isinstance(morphism, MonadicProgram)
    values = torch.tensor([[0.5, 1.0, 1.5]])
    recorded = trace(morphism, torch.zeros(1, 1), observations={"y": values})
    assert recorded.log_joint is not None
    expected = torch.distributions.Normal(2.0, 1.0).log_prob(values).sum()
    torch.testing.assert_close(recorded.log_joint.sum(), expected)


def test_the_stated_type_is_a_name_of_the_modules_scope() -> None:
    source = """\
import shapes.holder as F

object Row : FinSet 1
object Out : Real 1

program out(a : Real) : Row -> Out
    let s : F.Holder = F.Full(a + 1.0)
    let c <- F.weight(s)
    let t = c + a
    return t

export out
"""
    holder = """\
export family Holder : Type
    constructor Full : Real -> Holder

export define weight(h : Holder) : Real !{} =
    case h
        Full(x) =>
            return x
"""
    morphism = loads(source, modules={"shapes.holder": holder}).morphism
    assert isinstance(morphism, MonadicProgram)
    output = trace(
        morphism,
        torch.zeros(1, 1),
        observations={"a": torch.tensor(0.5, dtype=torch.float64)},
    ).output
    assert isinstance(output, torch.Tensor)
    torch.testing.assert_close(
        output.flatten().double(), torch.tensor([2.0], dtype=torch.float64)
    )
