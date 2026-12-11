"""Constant weights held by the relation specification, not by the weights record.

A numeric literal weight is a slot whose value the specification carries
(`RationalRelationSpec.constants`), so the weights record, the counts and
every handler signature list the live fields only. Every answer equals the
answer of the same relation with the constants written as live fields.
"""

from __future__ import annotations

import pytest

from quivers.core.algebras import MARKOV
from quivers.dsl import loads
from quivers.qiec._text_relation_contract import slot_constants, weight_fields
from quivers.qiec.entries import invoke_entry
from quivers.qiec.contracts import ParameterId
from quivers.qiec.relations import RationalRelationSpec

_HEAD = """import std.strings as S

object Sigma : {a, b}
"""

_CONSTANT = """
relation edit [algebra=ALGEBRA, states=1]
    input Sigma
    output Sigma
    initial 0 [weight=ONE]
    arc 0 -> 0 [labels=(0, 0), weight=copy]
    arc 0 -> 0 [labels=(1, 1), weight=copy]
    arc 0 -> 0 [labels=(0, 1), weight=SUB]
    arc 0 -> 0 [labels=(1, 0), weight=SUB]
    arc 0 -> 0 [labels=(0, eps), weight=del]
    arc 0 -> 0 [labels=(eps, 1), weight=INS]
    final 0 [weight=STOP]

relation twice = compose(edit, edit)
"""


def _source(algebra: str, live: bool) -> str:
    constants = (
        {"ONE": "1.0", "SUB": "0.125", "INS": "0.0625", "STOP": "0.5"}
        if algebra == "markov"
        else {"ONE": "0.0", "SUB": "-2.0", "INS": "-2.75", "STOP": "-0.75"}
    )
    body = _CONSTANT.replace("ALGEBRA", algebra)
    names = {"ONE": "one", "SUB": "sub", "INS": "ins", "STOP": "stop"}
    for key, value in constants.items():
        body = body.replace(key, names[key] if live else value)
    lift = "" if algebra == "markov" else "weight"
    record = {"copy": "copy", "del": "0.0625" if algebra == "markov" else "-2.5"}
    if live:
        record.update({names[key]: value for key, value in constants.items()})
    fields = ", ".join(f"{label} = {lift}({value})" for label, value in record.items())
    limits = "{states = 10000, work = 100000, closure = 64}"
    queries = f"""
export define answers(x : String, y : String, copy : Real) : Real * Real * Real * Real !{{}} =
    let w = {{{fields}}}
    let p <- edit.log_prob(edit.tape0(x), edit.tape1(y), w, {limits})
    let c <- twice.expected_counts(twice.tape0(x), twice.any1, w, {limits})
    let e <- twice.entropy(twice.tape0(x), twice.tape1(y), w, {limits})
    let b <- edit.best(edit.tape0(x), edit.tape1(y), w, {limits})
    return (weight_value(p), c.copy + c.del, e, weight_value(b.weight))
"""
    if algebra == "markov":
        queries = queries.replace("weight_value(b.weight)", "b.weight")
    return _HEAD + body + queries


@pytest.mark.parametrize("algebra", ["markov", "logprob"])
def test_constants_answer_as_live_fields(algebra):
    held = loads(_source(algebra, live=False)).qiec
    live = loads(_source(algebra, live=True)).qiec
    copy = 0.75 if algebra == "markov" else -0.25
    for x, y in (("ab", "ab"), ("aab", "ba"), ("", "b")):
        one = invoke_entry(held, "answers", (x, y, copy)).value
        two = invoke_entry(live, "answers", (x, y, copy)).value
        assert [float(v) for v in one] == pytest.approx(
            [float(v) for v in two], rel=1e-12, abs=1e-15
        )


def test_constants_are_not_fields_of_the_weights_record():
    from quivers.dsl._relation_specs import authored_relation_specs
    from quivers.dsl import parse

    specs = authored_relation_specs(parse(_source("markov", live=False)), "m", "<m>")
    edit = specs["edit"]
    assert sum(value is not None for value in edit.slot_constants) == 4
    assert [label for label, _ in weight_fields(edit)] == ["copy", "del"]
    assert set(slot_constants(edit).values()) == {1.0, 0.125, 0.0625, 0.5}
    every = weight_fields(edit, constants=True)
    assert len(every) == 6


def _spec(constants):
    from quivers.core.objects import FinSet, StringSet
    from quivers.core.relations import Arc, Boundary, RelationTopology

    topology = RelationTopology(
        tapes=(StringSet(alphabet=FinSet(name="Sigma", cardinality=2)),),
        input_tapes=1,
        n_states=1,
        arcs=(Arc(source=0, target=0, labels=(0,), weight=0),),
        initial=(Boundary(state=0, weight=1),),
        final=(Boundary(state=0, weight=1),),
        weight_names=("w", "=1.0"),
    )
    identities = (
        ParameterId.derive("m", "relation_weights", "w"),
        ParameterId.derive("m", "relation_constant", "=1.0"),
    )
    return RationalRelationSpec.of(topology, MARKOV, identities, constants)


def test_the_specification_refuses_bad_constants():
    assert _spec((None, 1.0)).constants == (None, 1.0)
    assert _spec((None, None)).constants == ()
    for bad in ((None, float("nan")), (None, float("inf")), (None, -1.0)):
        with pytest.raises(Exception, match="constant"):
            _spec(bad)
