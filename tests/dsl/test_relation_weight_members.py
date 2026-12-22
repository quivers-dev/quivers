"""An arc weight that names a module member is refused where it is written.

An arc weight is a constant or a field of the relation's weights record. A
weight written as a module member, `weight=Q.hit` in a functor over `Q`,
reaches the relation as that member's path, which is no field label; it is
refused at the arc rather than read as a weights-record field of that name,
which a query would then ask its caller for.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_SOURCE = """\
signature Session
    alphabet Input
    alphabet Response
    relation answer [algebra=markov]
        input Input
        output Response

signature AttemptParameters
    define hit() : Real !{}

module Attempts(Q : AttemptParameters) : Session
    export object Input : {offer}
    export object Response : {success}
    export relation answer [algebra=markov]
        input Input
        output Response
        state ready
        initial ready [weight=1.0]
        arc ready -> ready [labels=(offer, success), weight=Q.hit]
        final ready [weight=1.0]

module Quarter : AttemptParameters
    export define hit() : Real !{} =
        return 0.25

module Played = Attempts(Quarter)
"""


def test_a_module_member_as_an_arc_weight_is_refused_at_the_arc() -> None:
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(_SOURCE)
    message = str(refused.value)
    assert "<source>:19:8:" in message
    assert "this weight names a member of a module" in message


def test_a_field_weight_is_still_a_field() -> None:
    source = _SOURCE.replace("weight=Q.hit", "weight=hit").replace(
        "        output Response\n\nsignature",
        "        output Response\n        weights : {hit : Real}\n\nsignature",
    )
    assert loads(source).qiec is not None
