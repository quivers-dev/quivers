"""``declared_payloads`` over a computation a functor body declares.

A splice in a functor body selects a computation of that body; each
application's members are the body's text, so the selector names a
computation the file declares and the projection runs per application. A
computation of a dependency's functor applied here is not the file's text
and stays refused.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.check import check_file
from quivers.dsl import load, loads
from quivers.dsl.modules import ModuleError
from quivers.testing import run_module

_BODY = """\
    effect Reader[A : Type]
        ask : Unit -> A

    meta define expose(fields : Seq[SynLabeled]) : SynDecl !{} =
        let env = TypeRecord(TypeRowClosed(fields))
        let args = SeqCons(Param("env", env), SeqNil)
        return DeclComputation("identity", SeqNil, args, env, RowClosed(SeqNil), CompReturn(ValueVar("env")))

    instance slot : Reader[Real]

    export define touch(xs : Real[S.Width]) : Real[S.Width] !{slot} =
        let value <- perform slot.ask()
        return xs * value

    $expose(declared_payloads(touch, Reader))

    export define use(x : Real) : Real !{} =
        let r <- identity({slot = x})
        return r.slot
"""

_SHAPES = """\
signature Shape
    family Width : Type

module Small : Shape
    export family Width : Type = Fin 2
"""

_FUNCTOR = (
    _SHAPES
    + "\nmodule Owners(S : Shape)\n"
    + _BODY
    + """
module Applied = Owners(Small)

define check() : Real !{} =
    Applied.use(2.5)

test "the payload record of a functor body's computation" =
    expect check() == 2.5 exactly
"""
)


def test_a_functor_body_projects_its_own_computation(tmp_path: Path) -> None:
    path = tmp_path / "owners.qvr"
    path.write_text(_FUNCTOR, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"]
    assert check_file(path) == []
    load(path)
    value = loads(_FUNCTOR).run("check").value
    assert isinstance(value, torch.Tensor)
    assert float(value) == 2.5


def test_a_dependency_functor_applied_here_stays_refused() -> None:
    provider = (
        _SHAPES.replace("signature", "export signature").replace(
            "module Small", "export module Small"
        )
        + "\nexport module Owners(S : Shape)\n"
        + _BODY.replace("    effect", "    export effect").replace(
            "    $expose(declared_payloads(touch, Reader))\n\n"
            "    export define use(x : Real) : Real !{} =\n"
            "        let r <- identity({slot = x})\n"
            "        return r.slot\n",
            "",
        )
    )
    source = """\
import provider as P

meta define expose(fields : Seq[SynLabeled]) : SynDecl !{} =
    let env = TypeRecord(TypeRowClosed(fields))
    let args = SeqCons(Param("env", env), SeqNil)
    return DeclComputation("identity", SeqNil, args, env, RowClosed(SeqNil), CompReturn(ValueVar("env")))

module Applied = P.Owners(P.Small)

$expose(declared_payloads(Applied.touch, Applied.Reader))
"""
    with pytest.raises(ModuleError, match="declared in this file"):
        loads(source, modules={"provider": provider})
