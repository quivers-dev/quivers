"""A declared object is an extent wherever ``Fin 3`` is.

``Fin Row`` reads the size of the object ``Row``: in a define's signature
and body, and in a record's field. An object declared ``FinSet _`` has no
size of its own, so a define whose signature names it is generic in it:
the object's name is a ``Nat`` binder of the define, which a call infers
from its operands and a run reads off its arguments.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributions as D

from quivers.dsl import parse
from quivers.dsl.compiler import Compiler
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.effects.joint_plan import JointPlan, compiled_joint
from quivers.modeling import Model
from quivers.qiec.entries import HostValue, invoke_entry

SOURCE = """object Row : FinSet 3
object Color : {red, green}
object Message : FinSet _

record Bag {items : Real[Fin Row], scale : Real}

define ones(messages : String[Fin Row]) : Real[Fin Row] !{} =
    return map(messages, m -> 1.0)

define painted(weights : Real[Fin Color]) : Real[Fin Color] !{} =
    return map(weights, w -> 2.0 * w)

define scaled(bag : Bag) : Real[Fin Row] !{} =
    return map(bag.items, x -> bag.scale * x)

define counted(messages : String[Fin Message]) : Real[Fin Message] !{} =
    return map(messages, m -> 1.0)

define total(xs : Real[Fin Message]) : Real !{} =
    return sum(xs)

define doubled_total(xs : Real[Fin Message]) : Real !{} =
    let t <- total(xs)
    return 2.0 * t
"""


def _module():
    module = Compiler(parse(SOURCE)).qiec_module
    assert module is not None
    return module


def _tensor(
    name: str, *arguments: HostValue, statics: tuple[str, ...] = ()
) -> list[float]:
    value = invoke_entry(_module(), name, arguments, static_arguments=statics).value
    assert isinstance(value, torch.Tensor)
    return value.tolist()


def test_a_closed_object_is_an_extent_of_its_size() -> None:
    assert _tensor("ones", ("a", "b", "c")) == [1.0, 1.0, 1.0]
    assert _tensor("painted", torch.tensor([0.5, 1.5])) == [1.0, 3.0]


def test_a_record_field_takes_an_object_as_its_extent() -> None:
    bag = {"items": torch.tensor([1.0, 2.0, 3.0]), "scale": 2.0}
    assert _tensor("scaled", bag) == [2.0, 4.0, 6.0]


def test_a_define_is_generic_in_the_open_object_its_signature_names() -> None:
    assert _tensor("counted", ("a", "b")) == [1.0, 1.0]
    assert _tensor("counted", ("a", "b", "c", "d")) == [1.0] * 4
    assert _tensor("counted", ("a",), statics=("Message=1",)) == [1.0]
    run = invoke_entry(_module(), "doubled_total", (torch.tensor([1.0, 2.0, 4.0]),))
    assert run.value == pytest.approx(14.0)


def test_a_program_calls_a_define_over_its_open_object() -> None:
    source = SOURCE + (
        "\nobject Out : Real 1\n\n"
        "program fit(y : Real[Fin Message]) : Message -> Out\n"
        "    let a <- sample Normal(loc=0.0, scale=1.0)\n"
        "    let t <- total(y)\n"
        "    score bonus = a * t\n"
        "    observe y : Message <- Normal(loc=a, scale=1.0)\n"
        "    return a\n"
        "export fit\n"
    )
    y = torch.tensor([0.5, 1.0, 1.5, 2.0])
    a = torch.tensor([0.25])
    bound = Model(source).bind({"y": y})
    trace = bound.trace({"a": a})
    assert trace.sites["y"].is_observed
    expected = (
        D.Normal(0.0, 1.0).log_prob(a)
        + a * y.sum()
        + D.Normal(a, 1.0).log_prob(y).sum()
    )
    torch.testing.assert_close(trace.log_joint, expected)
    program = bound.require_tensor_program()
    given = {"a": a, "y": y}
    assert isinstance(compiled_joint(program, bound.input, given), JointPlan)
    torch.testing.assert_close(program.log_joint(bound.input, given), expected)

    responses = torch.stack((y, -y))
    latents = torch.stack((a, -a))
    inputs = bound.input.expand(2, -1)
    mapped = program.log_joint(inputs, {"a": latents, "y": responses})
    expected_mapped = (
        D.Normal(0.0, 1.0).log_prob(latents[:, 0])
        + latents[:, 0] * responses.sum(-1)
        + D.Normal(latents, 1.0).log_prob(responses).sum(-1)
    )
    torch.testing.assert_close(mapped, expected_mapped)


@pytest.mark.parametrize(
    "declaration",
    [
        "record Sized {items : Real[Fin Message]}\n",
        "define inner(x : Real) : Real !{} =\n"
        "    let xs : Real[Fin Message] = [x]\n"
        "    return x\n",
    ],
)
def test_an_open_object_is_refused_where_nothing_binds_its_size(declaration) -> None:
    with pytest.raises(QiecDiagnosticError) as refusal:
        Compiler(parse(SOURCE + "\n" + declaration)).qiec_module
    assert "'Message'" in str(refusal.value)
    assert "FinSet _" in str(refusal.value)
