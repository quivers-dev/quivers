"""Check that a program's call keeps the stable identities of its instances.

A program that calls an effectful computation hands the target its own draw
and score primitives keyed by the stable identities of the program's
``random`` and ``score`` instances. Target identifiers spell names for
identifier-restricted languages; an identity is not a name, so the table the
target builds must hold the identity exactly as the requests carry it.
"""

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.transpile import transpile
from quivers.transpile.ir import IRCall, IRProgram
from quivers.transpile.plan import Lower, target_name
from quivers.transpile.qiec_ir import IRQiecId
from quivers.transpile.renderers._qiec import (
    computation_function_names,
    needed_computations,
    python_call_source,
)

_SOURCE = """\
object UnitInput : FinSet 1
object Output : Real 1

instance random : Random

define coin(prob : Real) : Real !{random} =
    let heads <- perform random.sample[Bool](site("coin"), Bernoulli(probs=prob))
    if heads then
        return 1.0
    else
        return 0.0

program flipped(p : Real) : UnitInput -> Output
    let value <- coin(p)
    return value

export flipped
"""


def _random_instance() -> str:
    module = Compiler(parse(_SOURCE)).qiec_module
    assert module is not None
    (instance,) = (item for item in module.instances if item.name == "random")
    return str(instance.entry.instance)


@pytest.mark.parametrize("target", ["pyro", "numpyro", "turing", "webppl"])
def test_native_operation_table_keys_the_program_instances_by_identity(target):
    artifact = transpile(parse(_SOURCE), target=target)
    text = artifact.decode() if isinstance(artifact, bytes) else artifact
    instance = _random_instance()
    (table,) = (
        line
        for line in text.splitlines()
        if "_qvr_qiec_native_operations(" in line
        and "function" not in line
        and "def " not in line
    )
    assert instance in table
    assert instance in text.split(table, 1)[1]


def test_emitted_pyro_model_runs_a_call_under_the_program_instances():
    pyro = pytest.importorskip("pyro")
    artifact = transpile(parse(_SOURCE), target="pyro")
    namespace: dict[str, object] = {}
    exec(artifact, namespace)
    model = namespace["model"]
    for heads in (False, True):
        conditioned = pyro.poutine.condition(
            model, data={"coin": torch.tensor(float(heads))}
        )
        trace = pyro.poutine.trace(conditioned).get_trace(torch.tensor(0.25))
        assert float(trace.nodes["_RETURN"]["value"]) == float(heads)
        assert trace.nodes["coin"]["value"].item() == float(heads)


def _plan() -> IRProgram:
    """The Pyro plan of the source's program, which calls ``coin``.

    Returns
    -------
    IRProgram
        The plan.
    """
    plan = Lower().forward(parse(_SOURCE), target="pyro")
    assert isinstance(plan, IRProgram)
    return plan


def _with_callee_named(plan: IRProgram, name: str) -> tuple[IRProgram, IRCall]:
    """The plan with its callee renamed, the call spelling the new name.

    Parameters
    ----------
    plan : IRProgram
        The plan.
    name : str
        The callee's new name.

    Returns
    -------
    tuple of IRProgram and IRCall
        The renamed plan and its call.
    """
    module = plan.module
    assert module is not None
    (call,) = (node for node in plan.body if isinstance(node, IRCall))
    renamed = call.with_(callee=target_name(name))
    computations = tuple(
        item.with_(name=name) if item.id == call.computation else item
        for item in module.computations
    )
    body = tuple(renamed if node == call else node for node in plan.body)
    return plan.with_(
        module=module.with_(computations=computations), body=body
    ), renamed


@pytest.mark.parametrize("name", ["coin", "Coins.$coin", "Coins::coin", "target"])
def test_a_call_finds_its_callee_by_identity_whatever_spelling_its_name_takes(
    name: str,
) -> None:
    plan, call = _with_callee_named(_plan(), name)
    module = plan.module
    assert module is not None
    (planned,) = (node for node in plan.body if isinstance(node, IRCall))
    assert planned.callee == target_name(name)
    (needed,) = needed_computations(plan)
    assert needed.id == call.computation
    assert needed.name == name
    function = computation_function_names(module)[call.computation.text]
    assert f" = {function}(" in python_call_source(call, module, ("p",), "operations")


def test_a_call_whose_identity_names_no_carried_computation_is_refused() -> None:
    plan = _plan()
    (call,) = (node for node in plan.body if isinstance(node, IRCall))
    stray = call.with_(computation=IRQiecId(namespace="computation", digest="0" * 64))
    body = tuple(stray if node == call else node for node in plan.body)
    with pytest.raises(ValueError, match="no computation the target carries"):
        needed_computations(plan.with_(body=body))
