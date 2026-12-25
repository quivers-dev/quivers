"""A checked value passed to a call aliases only the locals it reads free.

A transpiled model body binds a checked value argument after aliasing each
program local the value reads under the runtime's local naming. A name a
comprehension, let or fold inside the value binds is no program local, so
it is not aliased: the body would read a name it never defines. A binder
that shadows a program local leaves the local aliased once, for the reads
outside the binder.
"""

from __future__ import annotations

from pathlib import Path

import pyro
import pytest
import torch

from quivers.cli.check import check_file
from quivers.dsl import load, loads
from quivers.dsl.parser import parse
from quivers.qiec.kinds import NAT
from quivers.qiec.types import REAL, IndexLiteral
from quivers.testing import run_module
from quivers.transpile import transpile
from quivers.transpile.qiec_ir import (
    IRQiecComprehension,
    IRQiecIndexFold,
    IRQiecLetBinding,
    IRQiecLetValue,
    IRQiecLocal,
    IRQiecStatic,
    IRQiecTupleValue,
    IRQiecValue,
    IRQiecVar,
    _convert,
)
from quivers.transpile.renderers._qiec import value_argument_source

_HEAD = """\
object Row : FinSet 1
object Out : Real 1

family Holder : Type
    constructor Full : Real -> Holder

define keep(h : Holder) : Real !{} =
    return 1.0

"""

#: Each argument holds a comprehension, the second over a binder that
#: shadows the program's ``a``; ``keep`` ignores it, so ``out`` returns
#: ``1.0 + b``.
_ARGUMENTS = {
    "comprehension": "sum(for i : Fin 3. a * real(int(i)))",
    "shadowing": "sum(for a : Fin 3. real(int(a))) + a",
}


def _source(argument: str) -> str:
    return (
        _HEAD
        + "program out(a : Real, b : Real) : Row -> Out\n"
        + f"    let r <- keep(Holder.Full({argument}))\n"
        + "    let s = r + b\n    return s\n\n"
        + "define drawn(a : Real, b : Real) : Real !{} =\n"
        + "    let x <- out(a, b)\n    return x\n\n"
        + 'test "the checked machine runs the program" =\n'
        + "    expect drawn(1.5, -2.0) == -1.0 within 1e-12\n\n"
        + "export out\n"
    )


@pytest.mark.parametrize("form", sorted(_ARGUMENTS))
def test_every_entry_point_accepts_the_argument(form: str, tmp_path: Path) -> None:
    source = _source(_ARGUMENTS[form])
    path = tmp_path / "argument.qvr"
    path.write_text(source, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"], [
        result.message for result in report.results
    ]
    assert [d for d in check_file(path) if d.severity == "error"] == []
    load(path)
    loads(source)


@pytest.mark.parametrize("form", sorted(_ARGUMENTS))
def test_the_emitted_pyro_model_runs(form: str) -> None:
    text = transpile(parse(_source(_ARGUMENTS[form])), target="pyro").decode()
    aliases = sorted(
        line.strip() for line in text.splitlines() if line.startswith("  qv_")
    )
    assert aliases == ["qv_a = a"]
    namespace: dict[str, object] = {"pyro": pyro, "torch": torch}
    exec(text, namespace)  # noqa: S102 - emitted source under test
    model = namespace["model"]
    assert callable(model)
    with pyro.poutine.trace():
        output = model(a=torch.tensor(1.5), b=torch.tensor(-2.0))
    torch.testing.assert_close(torch.as_tensor(output), torch.tensor(-1.0))


def _static(value: int | None = None) -> IRQiecStatic:
    converted = _convert(REAL if value is None else IndexLiteral(value=value, sort=NAT))
    assert isinstance(converted, IRQiecStatic)
    return converted


def _local(name: str) -> IRQiecLocal:
    return IRQiecLocal(name=name, type=_static())


def _var(name: str) -> IRQiecVar:
    return IRQiecVar(local=_local(name))


def _pair(*items: IRQiecValue) -> IRQiecTupleValue:
    return IRQiecTupleValue(items=items, result_type=_static())


#: A value whose comprehension, let and fold each bind a name that is also
#: a program local, ``a``, ``b`` or ``c``; ``a`` and ``b`` are read outside
#: their binders too, and ``c`` is not.
_SHADOWED = _pair(
    _var("a"),
    IRQiecComprehension(
        binder=_local("a"), extent=_static(3), body=_var("a"), result_type=_static()
    ),
    IRQiecLetValue(
        bindings=(IRQiecLetBinding(binder=_local("b"), value=_var("a")),),
        body=_var("b"),
        result_type=_static(),
    ),
    _var("b"),
    IRQiecIndexFold(
        state=_local("c"),
        index=_local("k"),
        extent=_static(3),
        initial=_var("a"),
        body=_pair(_var("c"), _var("k")),
        collect=False,
        result_type=_static(),
    ),
)


@pytest.mark.parametrize(
    ("host", "target"),
    [
        ("python", "pyro"),
        ("julia", "gen"),
        ("javascript", "webppl"),
        ("scheme", "church"),
    ],
)
def test_a_shadowing_binder_leaves_only_the_free_locals_aliased(
    host: str, target: str
) -> None:
    aliased: list[str] = []

    def model_name(local: str) -> str:
        aliased.append(local)
        return local

    value_argument_source(
        host,
        target,
        "v",
        _SHADOWED,
        model_name,
        body="model",
        defined=set(),
    )
    assert aliased == ["a", "b"]
