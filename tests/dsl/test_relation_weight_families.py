"""A relation signature names its weights by a record family of the signature.

`weights : Parameters` in a signature's relation names the weights record by
a family the signature declares. Generic code over the signature holds the
family whole: a query takes the weights as a `P.Parameters`, and the expected
counts of a Markov relation are one too. Each realization defines the family
as the record its relation's arcs use.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.modules import ModuleError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import invoke_entry

_SOURCE = """\
import std.strings as S

signature Session
    alphabet Input
    alphabet Response
    family Parameters : Type
    relation answer [algebra=markov]
        input Input
        output Response
        weights : Parameters
    relation task [algebra=markov]
        input Response
        output Input

module Run(P : Session)
    relation run = join(P.answer, P.task, 0, 1, keep_shared=true)

    export define probability(record : String, w : P.Parameters) : Real !{} =
        let lim <- S.limits()
        run.weight(run.any0, run.tape1_split(record), run.tape2_split(record), w, lim)

    export define counts(record : String, w : P.Parameters) : P.Parameters !{} =
        let lim <- S.limits()
        run.expected_counts(run.any0, run.tape1_split(record), run.tape2_split(record), w, lim)

module Attempts : Session
    export family Parameters : Type = {miss : Real, hit : Real}
    export object Input : {offer, idle}
    export object Response : {failure, success, nothing}
    export relation answer [algebra=markov]
        input Input
        output Response
        state ready
        initial ready [weight=1.0]
        arc ready -> ready [labels=(offer, failure), weight=miss]
        arc ready -> ready [labels=(offer, success), weight=hit]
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

module Coins : Session
    export family Parameters : Type = {heads : Real}
    export object Input : {toss}
    export object Response : {up, down}
    export relation answer [algebra=markov]
        input Input
        output Response
        state s
        initial s [weight=1.0]
        arc s -> s [labels=(toss, up), weight=heads]
        arc s -> s [labels=(toss, down), weight=1.0]
        final s [weight=1.0]
    export relation task [algebra=markov]
        input Response
        output Input
        state s
        initial s [weight=1.0]
        arc s -> s [labels=(up, toss), weight=1.0]
        arc s -> s [labels=(down, toss), weight=1.0]
        final s [weight=1.0]

module PlayedAttempts = Run(Attempts)
module PlayedCoins = Run(Coins)

export define attempts(record : String) : Real !{} =
    PlayedAttempts.probability(record, {miss = 0.75, hit = 0.25})

export define coins(record : String) : Real !{} =
    PlayedCoins.probability(record, {heads = 0.5})

export define hits(record : String) : Real !{} =
    let counts <- PlayedAttempts.counts(record, {miss = 0.75, hit = 0.25})
    return counts.hit
"""


def _value(source: str, name: str, record: str) -> float:
    """Run an entry of a source on a record.

    Parameters
    ----------
    source : str
        The source.
    name : str
        The entry.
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
        ("attempts", "failure success nothing", 0.75 * 0.25),
        ("attempts", "success failure nothing", 0.0),
        ("coins", "up down up", 0.5 * 0.5),
        ("hits", "failure success nothing", 1.0),
    ],
)
def test_generic_code_takes_the_weights_as_the_family(
    name: str, record: str, expected: float
) -> None:
    value = _value(_SOURCE, name, record)
    assert math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-12)


@pytest.mark.parametrize(
    ("definition", "fragment"),
    [
        ("Real", "a closed weights record, or a family of its signature"),
        ("{miss : Real}", "expected weights {miss : Real}"),
    ],
    ids=["not-a-record", "missing-field"],
)
def test_a_realization_defines_the_family_as_the_arcs_record(
    definition: str, fragment: str
) -> None:
    source = _SOURCE.replace(
        "export family Parameters : Type = {miss : Real, hit : Real}",
        f"export family Parameters : Type = {definition}",
    )
    with pytest.raises((ModuleError, QiecDiagnosticError)) as refused:
        loads(source)
    assert fragment in str(refused.value)


_GENERIC = _SOURCE[: _SOURCE.index("module Attempts")]
"""The signature and the generic runner alone, checked over abstract weights."""


def test_abstract_weights_combined_with_a_field_are_refused() -> None:
    source = _GENERIC.replace(
        "        input Response\n        output Input\n",
        "        input Response\n        output Input\n        weights : {close : Real}\n",
        1,
    )
    with pytest.raises((ModuleError, QiecDiagnosticError)) as refused:
        loads(source)
    message = str(refused.value)
    assert "combines the abstract weights" in message
    assert "'close'" in message


def test_abstract_weights_of_a_logprob_relation_are_refused() -> None:
    source = _GENERIC.replace("[algebra=markov]", "[algebra=logprob]").replace(
        "    export define counts", "    define unused_counts"
    )
    with pytest.raises((ModuleError, QiecDiagnosticError)) as refused:
        loads(source)
    assert "need the markov algebra" in str(refused.value)
