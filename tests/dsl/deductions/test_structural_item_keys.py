"""A chart keys its items by structural equality, never by rendering them.

Two items are one exactly when they are built by the same constructor from
equal fields: positions and strings by value, data by their type's own
structural equality. These tests count derivations where items that differ
in one field of each kind, a position, a string, and a value of a declared
family, must stay apart, so an equality that ignored the field would merge
them and change the count; and they pin that a chart parse renders no item,
by counting the rendering calls a run makes, an exact zero.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec.case_default import expanded_module
from quivers.qiec.entries import invoke_entry
from quivers.qiec.execution import ExecutionTraceEvent
from quivers.qiec.module import QiecModule
from quivers.qiec.terms import Case

HEADER = """import std.semiring

object Token : FinSet 1
object Score : Real 1
"""

BRACKETED = (
    HEADER
    + """
deduction Keyed[W = std.semiring.Counting] : Token -> Token [start=S]
    atoms S, np, w
    constructor cat : Nat, Nat -> Item
    rule lift : span(I, J, np) |- cat(I, J)
    rule join : cat(I, J), cat(J, K) |- cat(I, K)
    rule finish : cat(I, J) |- span(I, J, S)
    lexicon
        "Kim" : np = w

program count : Token -> Score
    let chart = parse(Keyed, sentence)
    score total = chart.goal_weight()
    return total
"""
)


def _labelled(declarations: str, slot: str, nominal: str, verbal: str) -> str:
    """A deduction whose two auxiliary items differ only in their label.

    Parameters
    ----------
    declarations : str
        Declarations the label's type needs.
    slot : str
        The label's type.
    nominal : str
        The label the noun phrase's item carries.
    verbal : str
        The label the verb's item carries.

    Returns
    -------
    str
        The module's source.
    """
    return (
        HEADER
        + declarations
        + f"""
deduction Keyed[W = std.semiring.Counting] : Token -> Token [start=S]
    atoms S, np, vp, w
    constructor cat : Nat, Nat, {slot} -> Item
    rule enter_np : span(I, J, np) |- cat(I, J, {nominal})
    rule enter_vp : span(I, J, vp) |- cat(I, J, {verbal})
    rule finish : cat(I, J, {nominal}) |- span(I, J, S)
    lexicon
        "Kim" : np = w
        "Kim" : vp = w

program count : Token -> Score
    let chart = parse(Keyed, sentence)
    score total = chart.goal_weight()
    return total
"""
    )


STRING_LABELS = _labelled("", "String", '"NP"', '"VP"')

FAMILY_LABELS = _labelled(
    """
family Label : Type deriving (Eq, Show)
    constructor Nominal : Label
    constructor Verbal : Label
""",
    "Label",
    "Nominal",
    "Verbal",
)


def _module(source: str) -> QiecModule:
    """The checked module a loaded source runs its entries in.

    Parameters
    ----------
    source : str
        The module's source.

    Returns
    -------
    QiecModule
        The module.
    """
    module = loads(source).qiec
    assert module is not None
    return module


def _count(source: str, words: tuple[str, ...]) -> tuple[float, int]:
    """The goal weight of a sentence and the number of renderings the run makes.

    Parameters
    ----------
    source : str
        The module's source.
    words : tuple[str, ...]
        The sentence.

    Returns
    -------
    tuple[float, int]
        The count, and how many times the run entered a rendering
        computation of the deduction.
    """
    renderings = [0]

    def observe(event: ExecutionTraceEvent) -> None:
        if event.event == "call.entered" and str(
            event.detail.get("computation", "")
        ).endswith("show"):
            renderings[0] += 1

    run = invoke_entry(
        _module(source),
        "count",
        data={"sentence": words},
        fuel=2_000_000,
        observer=observe,
        record_trace=False,
    )
    value = run.value
    assert isinstance(value, torch.Tensor)
    return value.item(), renderings[0]


def test_items_that_differ_in_a_position_stay_apart() -> None:
    """Four words have five bracketings, and the parse renders no item."""
    count, renderings = _count(BRACKETED, ("Kim", "Kim", "Kim", "Kim"))
    assert count == 5.0
    assert renderings == 0


@pytest.mark.parametrize(
    "source", [STRING_LABELS, FAMILY_LABELS], ids=["string", "family"]
)
def test_items_that_differ_in_a_label_stay_apart(source: str) -> None:
    """The verb's item never reaches the goal, so one derivation remains."""
    count, renderings = _count(source, ("Kim",))
    assert count == 1.0
    assert renderings == 0


def test_the_equality_grows_with_the_constructors_and_not_with_their_pairs() -> None:
    """Each distinct field type list is compared by one case analysis over the
    family: here none, two positions, and two positions beside an item. A
    comparison names the constructors with its field types and states the rest
    once, so its expansion has one branch per constructor."""
    names = ", ".join(f"unused{index}" for index in range(20))
    module = _module(BRACKETED.replace("atoms S, np, w", f"atoms S, np, w, {names}"))

    def branches(core: QiecModule) -> list[int]:
        return [
            len(computation.body.branches)
            for computation in core.computations
            if computation.name.startswith("Keyed.$eq")
            and isinstance(computation.body, Case)
        ]

    constructors = 20 + 5
    assert branches(module) == [constructors, constructors - 2, 1, 1]
    assert branches(expanded_module(module)) == [constructors] * 4
