"""A program takes no module parameter; a functor over the signature takes the module.

A module parameter belongs to a computation, which static interpretation
specializes at each module argument. A program written over a module is
declared in a functor body and applied to each module, so the refusal at a
program's module parameter names that form, and the form runs.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.check import check_file
from quivers.dsl import load, loads, parse
from quivers.dsl.ast_nodes import ProgramDecl
from quivers.dsl.parser import ParseError
from quivers.testing import run_module

_LAW = """object Trial : FinSet 1
object Values : Real 1

signature DurationLaw
    family Params : Type
    define law(p : Params) : Real !{}
"""

_PROGRAM = """
program timed({parameter}, p : L.Params, duration : Real) : Trial -> Values
    let scale <- L.law(p)
    observe duration <- Normal(loc=scale, scale=1.0)
    return duration
"""

_REFUSAL = "line 8, col 14: a program takes no module parameter"


@pytest.mark.parametrize(
    "parameter", ["module L : DurationLaw", "{module L : DurationLaw}"]
)
def test_a_module_parameter_of_a_program_is_refused_where_it_is_written(
    parameter: str, tmp_path: Path
) -> None:
    source = _LAW + _PROGRAM.format(parameter=parameter)
    with pytest.raises(ParseError, match=_REFUSAL) as refused:
        loads(source)
    assert "declare the program in a functor over the signature" in str(refused.value)
    path = tmp_path / "timed.qvr"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ParseError, match=_REFUSAL):
        load(path)
    errors = [d for d in check_file(path) if d.severity == "error"]
    assert len(errors) == 1
    assert "a program takes no module parameter" in errors[0].message
    report = run_module(path)
    assert report.error is not None
    assert "a program takes no module parameter" in report.error
    assert "malformed parse" not in report.error


_FUNCTOR = (
    _LAW
    + """
module Fixed : DurationLaw
    export family Params : Type = Real
    export define law(p : Params) : Real !{} =
        return p * 2.0

module Halved : DurationLaw
    export family Params : Type = Real
    export define law(p : Params) : Real !{} =
        return p * 0.5

module Timed(L : DurationLaw)
    export program timed(p : L.Params, duration : Real) : Trial -> Values
        let scale <- L.law(p)
        observe duration <- Normal(loc=scale, scale=1.0)
        return duration

module Applied = Timed(Fixed)

module Other = Timed(Halved)
"""
)


def test_a_functor_over_the_signature_runs_the_program_at_each_module(
    tmp_path: Path,
) -> None:
    path = tmp_path / "functor.qvr"
    path.write_text(_FUNCTOR, encoding="utf-8")
    assert [d for d in check_file(path) if d.severity == "error"] == []
    for program, prefix in ((load(path), "functor"), (loads(_FUNCTOR), "main")):
        for module, law, scale in (("Fixed", "Applied", 4.0), ("Halved", "Other", 1.0)):
            name = f"{prefix}.Timed({prefix}.{module})#{prefix}.{law}:timed"
            run = program.run(name, 2.0, 3.0)
            assert run.log_joint is not None
            expected = torch.distributions.Normal(scale, 1.0).log_prob(
                torch.tensor(3.0)
            )
            torch.testing.assert_close(
                torch.as_tensor(run.log_joint, dtype=expected.dtype), expected
            )


def test_a_program_parses_with_every_other_parameter_kind() -> None:
    module = parse(
        """object Row : FinSet 3
object Out : Real 1

program named(x, y) : Row -> Out
    return x

program typed[n : Nat](scale : Real, values : Real[Fin n]) : Row -> Out
    return scale
"""
    )
    programs = {s.name: s for s in module.statements if isinstance(s, ProgramDecl)}
    assert programs["named"].params == ("x", "y")
    assert [p.name for p in programs["typed"].value_parameters] == ["scale", "values"]
    assert [b.name for b in programs["typed"].binders] == ["n"]
