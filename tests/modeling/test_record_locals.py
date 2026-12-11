"""A program reads the fields of a record it binds, as a define does.

A name ``p.copy`` whose head ``p`` a program binds (by a call, a let, a
draw, or a parameter) is a path of fields of that record, not an
external input spelled with a dot. The checked program reads it by field
projection, and the compiled runtime, which holds a record as the
product of its fields in label order, reads the same field, in a call's
argument, a let, a score, a record literal, a draw's argument, and a
report. A function a program traverses with reads the fields of each item
and of the program's records the same way.
"""

from __future__ import annotations

import json

import pytest
import torch
import torch.distributions as D

from quivers.cli import main
from quivers.continuous.programs import MonadicProgram
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.modeling import Model

DECLARATIONS = """record W {copy : Real, stop : Real}
record Outer {inner : W, scale : Real}
object Row : FinSet 3
object Out : Real 1

define made(a : Real) : W !{} =
    return {copy = a, stop = 1.0 - a}

define wrapped(a : Real) : Outer !{} =
    let w <- made(a)
    return {inner = w, scale = 2.0}

define total(w : W) : Real !{} =
    return w.copy + 2.0 * w.stop

define pair(c : Real, s : Real) : Real !{} =
    return c + 2.0 * s

"""

PROGRAM = """program fit(y : Real[Fin Row]) : Row -> Out
    let a <- sample Normal(loc=0.0, scale=1.0)
    let p <- made(a)
{body}
    observe y : Row <- Normal(loc=t, scale=1.0)
    return a
export fit
"""

# each body binds t = copy + 2 stop = a + 2 (1 - a) = 2 - a by another route
FORMS = {
    "call arguments": "    let t <- pair(p.copy, p.stop)",
    "let": "    let c = p.copy\n    let t <- pair(c, p.stop)",
    "expression": "    let t = p.copy + 2.0 * p.stop",
    "record literal": "    let w = {copy = p.copy, stop = p.stop}\n    let t <- total(w)",
    "record argument": "    let t <- total({stop = p.stop, copy = p.copy})",
    "whole record": "    let t <- total(p)",
    "report": "    let t <- pair(p.copy, p.stop)\n    report c = p.copy",
    "nested path": (
        "    let o <- wrapped(a)\n"
        "    let t <- pair(o.inner.copy, o.scale * o.inner.stop / 2.0)"
    ),
}

Y = torch.tensor([0.5, 1.0, 1.5])


def _joint(a: torch.Tensor, loc: torch.Tensor) -> torch.Tensor:
    return D.Normal(0.0, 1.0).log_prob(a) + D.Normal(loc, 1.0).log_prob(Y).sum()


@pytest.mark.parametrize("form", sorted(FORMS))
def test_a_field_of_a_bound_record_is_read_not_required_as_data(form) -> None:
    model = Model(DECLARATIONS + PROGRAM.format(body=FORMS[form]))
    assert model.schema.describe() == {
        "y": {"role": "observation", "type": "Real[Fin 3]"}
    }
    bound = model.bind({"y": Y})
    # the compiled runtime runs the program, so it can be fit
    assert isinstance(bound.program, MonadicProgram)
    a = torch.tensor([0.25], requires_grad=True)
    actual = bound.trace({"a": a}).log_joint
    # a trace of a program that scores its observation has a joint
    assert actual is not None
    expected = _joint(a, 2.0 - a)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), a)[0],
        torch.autograd.grad(expected.sum(), a)[0],
    )


def test_a_draw_and_a_score_read_fields_of_a_bound_record() -> None:
    body = (
        "    let t = p.stop - p.stop\n"
        "    let z <- sample Normal(loc=p.copy, scale=p.stop)\n"
        "    score bonus = 3.0 * p.copy"
    )
    bound = Model(DECLARATIONS + PROGRAM.format(body=body)).bind({"y": Y})
    assert isinstance(bound.program, MonadicProgram)
    a, z = torch.tensor([0.25]), torch.tensor([0.1])
    # z ~ Normal(copy, stop) = Normal(a, 1 - a); the score adds 3 copy = 3 a
    expected = _joint(a, torch.zeros(1)) + D.Normal(a, 1.0 - a).log_prob(z) + 3.0 * a
    torch.testing.assert_close(bound.trace({"a": a, "z": z}).log_joint, expected)


def test_a_path_through_a_bound_record_must_name_its_fields() -> None:
    for body, label in (
        ("    let t <- pair(p.copy, p.length)", "length"),
        ("    let t = p.copy.stop", "stop"),
    ):
        with pytest.raises(QiecDiagnosticError) as refusal:
            Model(DECLARATIONS + PROGRAM.format(body=body)).bind({"y": Y})
        assert label in str(refusal.value)


def test_a_fit_reads_fields_of_a_record_passed_to_a_call_with_an_extent(
    tmp_path, capsys
) -> None:
    # the framework's form: a record from a define, its fields passed to a
    # define whose argument has a static extent
    source = DECLARATIONS + (
        "define sized[s : Nat](v : Real[Fin s]) : Real !{} =\n"
        "    return v[0] + 2.0 * v[1]\n\n"
        + PROGRAM.format(body="    let t <- sized[2]([p.copy, p.stop])")
        + "\nexperiment fitted\n"
        "    program fit\n"
        '    data y <- "y.json"\n'
        "    infer svi(steps = 20, draws = 20)\n"
        "    seed 1\n"
    )
    (tmp_path / ".qvr").mkdir()
    (tmp_path / "y.json").write_text(json.dumps(Y.tolist()))
    module = tmp_path / "model.qvr"
    module.write_text(source, encoding="utf-8")
    assert main(["experiment", "run", f"{module}:fitted", "--json"]) == 0
    record = json.loads(capsys.readouterr().out)["points"][0]["record"]
    assert "a" in json.dumps(record["outputs"])


# a tensor of records traversed by a function that reads the fields of each
# item, nested ones included, and a field of a record the program binds;
# `Rich` is declared out of label order, so its fields are read by label
TRAVERSAL_DECLARATIONS = (
    DECLARATIONS + "record Rich {stop : Real, inner : W, copy : Real}\n"
)
TRAVERSAL = """program fit(ws : Rich[Fin Row], y : Real[Fin Row]) : Row -> Out
    let a <- sample Normal(loc=0.0, scale=1.0)
    let p <- made(a)
    let t <- traverse(ws, w -> pair(w.inner.stop + w.stop, w.copy * p.stop))
    observe y : Row <- Normal(loc=t, scale=1.0)
    return a
export fit
"""
RICH = [
    {"stop": 0.1, "inner": {"copy": 9.0, "stop": 0.2}, "copy": 0.3},
    {"stop": 0.4, "inner": {"copy": 9.0, "stop": 0.5}, "copy": 0.6},
    {"stop": 0.7, "inner": {"copy": 9.0, "stop": 0.8}, "copy": 0.9},
]


def test_a_traversal_reads_the_fields_of_each_item_and_of_a_bound_record() -> None:
    model = Model(TRAVERSAL_DECLARATIONS + TRAVERSAL)
    assert set(model.schema.describe()) == {"ws", "y"}
    bound = model.bind({"ws": RICH, "y": Y})
    assert isinstance(bound.program, MonadicProgram)
    a = torch.tensor([0.25], requires_grad=True)
    actual = bound.trace({"a": a}).log_joint
    assert actual is not None
    inner_stop = torch.tensor([0.2, 0.5, 0.8])
    stop = torch.tensor([0.1, 0.4, 0.7])
    copy = torch.tensor([0.3, 0.6, 0.9])
    # pair(c, s) = c + 2 s, with p.stop = 1 - a
    expected = _joint(a, inner_stop + stop + 2.0 * copy * (1.0 - a))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), a)[0],
        torch.autograd.grad(expected.sum(), a)[0],
    )


def test_a_traversal_of_a_field_of_a_record_reads_its_items() -> None:
    source = DECLARATIONS + (
        "record Bag {items : W[Fin Row], scale : Real}\n\n"
        "program fit(bag : Bag, y : Real[Fin Row]) : Row -> Out\n"
        "    let a <- sample Normal(loc=0.0, scale=1.0)\n"
        "    let t <- traverse(bag.items, w -> pair(w.copy + a, w.stop * bag.scale))\n"
        "    observe y : Row <- Normal(loc=t, scale=1.0)\n"
        "    return a\n"
        "export fit\n"
    )
    items = [
        {"copy": 0.1, "stop": 0.2},
        {"copy": 0.3, "stop": 0.4},
        {"copy": 0.5, "stop": 0.6},
    ]
    bound = Model(source).bind({"bag": {"items": items, "scale": 3.0}, "y": Y})
    assert isinstance(bound.program, MonadicProgram)
    a = torch.tensor([0.25])
    copy = torch.tensor([0.1, 0.3, 0.5])
    stop = torch.tensor([0.2, 0.4, 0.6])
    torch.testing.assert_close(
        bound.trace({"a": a}).log_joint, _joint(a, copy + a + 2.0 * 3.0 * stop)
    )
