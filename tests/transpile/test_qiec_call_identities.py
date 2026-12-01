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
