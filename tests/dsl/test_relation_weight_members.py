"""An arc weight that names a module member is that member's value.

A one-segment arc weight is a field of the relation's weights record. A path
through a module, `weight=Q.hit` in a functor over `Q`, names the module's
member: a pure computation of no arguments returning the relation's carrier,
whose value the relation's queries compute by calling it. The member is no
field of the weights record, so a query does not ask its caller for it.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import invoke_entry

_SOURCE = """\
import std.strings as S

signature Session
    alphabet Input
    alphabet Response
    relation answer [algebra=markov]
        input Input
        output Response
    relation task [algebra=markov]
        input Response
        output Input

module Run(P : Session)
    export relation run = join(P.answer, P.task, 0, 1, keep_shared=true)

    export define probability(record : String) : Real !{} =
        let lim <- S.limits()
        run.weight(run.any0, run.tape1_split(record), run.tape2_split(record), {}, lim)

signature AttemptParameters
    define hit() : Real !{}
    define miss() : Real !{}

module Attempts(Q : AttemptParameters) : Session
    export object Input : {offer, idle}
    export object Response : {failure, success, nothing}
    export relation answer [algebra=markov]
        input Input
        output Response
        state ready
        initial ready [weight=1.0]
        arc ready -> ready [labels=(offer, failure), weight=Q.miss]
        arc ready -> ready [labels=(offer, success), weight=Q.hit]
        arc ready -> ready [labels=(idle, nothing), weight=1.0]
        final ready [weight=1.0]
    export relation task [algebra=markov]
        input Response
        output Input
        state open, closed
        initial open [weight=1.0]
        arc open -> open [labels=(failure, offer), weight=1.0]
        arc open -> closed [labels=(success, offer), weight=1.0]
        arc closed -> closed [labels=(nothing, idle), weight=1.0]
        final open [weight=1.0]
        final closed [weight=1.0]

module Quarter : AttemptParameters
    export define hit() : Real !{} =
        return 0.25
    export define miss() : Real !{} =
        return exp(log(0.75))

module Half : AttemptParameters
    export define hit() : Real !{} =
        return 0.5
    export define miss() : Real !{} =
        return 0.5

module PlayedQuarter = Run(Attempts(Quarter))
module PlayedHalf = Run(Attempts(Half))

export define quarter(record : String) : Real !{} =
    PlayedQuarter.probability(record)

export define half(record : String) : Real !{} =
    PlayedHalf.probability(record)
"""


def _value(source: str, name: str, record: str) -> float:
    """Run a computation of a source on a record.

    Parameters
    ----------
    source : str
        The source.
    name : str
        The computation.
    record : str
        Its argument.

    Returns
    -------
    float
        Its value.
    """
    module = loads(source).qiec
    assert module is not None
    value = invoke_entry(module, name, (record,)).value
    assert isinstance(value, torch.Tensor)
    return float(value.item())


@pytest.mark.parametrize(
    ("name", "record", "expected"),
    [
        ("quarter", "failure success nothing", 0.75 * 0.25),
        ("quarter", "success failure nothing", 0.0),
        ("half", "failure success nothing", 0.5 * 0.5),
        ("half", "failure failure success nothing", 0.5**3),
    ],
)
def test_a_module_member_weight_is_the_members_value(
    name: str, record: str, expected: float
) -> None:
    value = _value(_SOURCE, name, record)
    assert math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-12)


def test_a_one_segment_weight_is_still_a_field() -> None:
    source = (
        _SOURCE.replace("weight=Q.hit", "weight=hit")
        .replace(
            "        output Response\n    relation task",
            "        output Response\n        weights : {hit : Real}\n    relation task",
        )
        .replace("{}, lim)", "{hit = 0.5}, lim)")
    )
    value = _value(source, "quarter", "failure success nothing")
    assert math.isclose(value, 0.75 * 0.5, rel_tol=1e-9)


@pytest.mark.parametrize(
    ("member", "fragment"),
    [
        ("    define hit(x : Real) : Real !{}", "pure computation of no arguments"),
        ("    define hit() : Int !{}", "pure computation of no arguments"),
    ],
    ids=["argument", "result"],
)
def test_a_member_weight_of_another_type_is_refused(member: str, fragment: str) -> None:
    body = {
        "    define hit(x : Real) : Real !{}": (
            "    export define hit(x : Real) : Real !{} =\n        return x"
        ),
        "    define hit() : Int !{}": "    export define hit() : Int !{} =\n        return 1",
    }[member]
    source = (
        _SOURCE.replace("    define hit() : Real !{}", member)
        .replace(
            "    export define hit() : Real !{} =\n        return 0.25",
            body,
        )
        .replace(
            "    export define hit() : Real !{} =\n        return 0.5",
            body,
        )
    )
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(source)
    message = str(refused.value)
    assert "qiec-relation-declaration" in message
    assert fragment in message


def test_an_indexed_member_weight_is_refused_at_the_arc() -> None:
    source = _SOURCE.replace(
        "        arc ready -> ready [labels=(offer, success), weight=Q.hit]",
        "        for y in Response\n"
        "            arc ready -> ready [labels=(offer, y), weight=Q.hit[y]]",
    ).replace(
        "        arc ready -> ready [labels=(offer, failure), weight=Q.miss]\n", ""
    )
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(source)
    assert "names a module member is that member's value, a scalar" in str(
        refused.value
    )
