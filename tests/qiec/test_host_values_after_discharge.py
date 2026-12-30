"""A discharged module's entries take and give the host values its source does."""

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import discharge_module, run_named
from quivers.qiec.elimination import first_order_module
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.module import QiecModule, validate_module
from quivers.qiec.structured_sampleables import FiniteSampleable
from quivers.qiec.types import TypeApplication

SOURCE = """
family Tone : Type
    constructor low : Tone
    constructor high : Tone

effect Ask
    ask : Int -> Real

instance ask : Ask

handler twice for Ask : Real -> Real [coverage=total, forwards=none, implementation=authored]
    ask(k : Int) resumes omega =>
        let first <- resume(1.0)
        let second <- resume(10.0)
        return first + second

define scale(t : Tone) : Real !{} =
    case t
        low =>
            return 2.0
        high =>
            return 3.0

define scored(t : Tone) : Real !{} =
    handle ask with twice in
        let x <- perform ask.ask(0)
        let s <- scale(t)
        return x * s

define flipped(t : Tone) : Tone !{} =
    case t
        low =>
            return high()
        high =>
            return low()
"""

LAW = """
define weighed(law : Sampleable[Tone], t : Tone) : Real !{} =
    return weight_value(log_prob(law, t))
"""


@pytest.fixture(scope="module", params=["", LAW], ids=["no-law", "law"])
def checked(request: pytest.FixtureRequest) -> QiecModule:
    """The checked module.

    Whether some other entry takes a law over the family does not change what
    an entry takes.

    Returns
    -------
    QiecModule
        The module of `SOURCE`, without and with `LAW`.
    """
    return Compiler(parse(SOURCE + request.param)).qiec_module


def _tones(module: QiecModule) -> tuple[RuntimeConstructor, ...]:
    """The two elements of the family, as a host holds them.

    Parameters
    ----------
    module : QiecModule
        The checked module.

    Returns
    -------
    tuple[RuntimeConstructor, ...]
        ``low`` and ``high``.
    """
    family = next(item for item in module.families if item.name == "Tone")
    tone = TypeApplication(constructor=family.type_constructor, arguments=())
    return tuple(
        RuntimeConstructor(
            constructor=identity, static_arguments=(), fields=(), result_type=tone
        )
        for identity in family.constructors
    )


def test_a_discharged_entry_reads_an_element_the_host_built(
    checked: QiecModule,
) -> None:
    discharged = discharge_module(checked)
    assert discharged.obstacle("scored") is None
    for tone, expected in zip(_tones(checked), (22.0, 33.0), strict=True):
        for module in (checked, discharged.module):
            assert float(run_named(module, "scored", (tone,)).value) == expected


def test_a_discharged_entry_answers_with_the_source_types_element(
    checked: QiecModule,
) -> None:
    low, high = _tones(checked)
    for module in (checked, discharge_module(checked).module):
        assert run_named(module, "flipped", (low,)).value == high
        assert run_named(module, "flipped", (high,)).value == low


def test_a_discharged_entry_scores_with_a_law_over_the_family() -> None:
    checked = Compiler(parse(SOURCE + LAW)).qiec_module
    tones = _tones(checked)
    law = FiniteSampleable(
        element=tones[0].result_type,
        values=tones,
        log_weights=torch.tensor([0.25, 0.75], dtype=torch.float64).log(),
        registry=validate_module(checked),
    )
    for module in (checked, discharge_module(checked).module):
        for tone, mass in zip(tones, (0.25, 0.75), strict=True):
            scored = run_named(module, "weighed", (law, tone)).value
            assert float(torch.as_tensor(scored).exp()) == pytest.approx(mass)


def test_the_form_exported_readers_take_has_no_entry_for_a_host_element(
    checked: QiecModule,
) -> None:
    exported = first_order_module(checked)
    low, _ = _tones(checked)
    with pytest.raises(ExecutionFailure, match="does not inhabit Int"):
        run_named(exported, "scale", (low,))
    assert float(run_named(exported, "scale", (torch.tensor(1),)).value) == 3.0


POSITIONS = """
object Shade : {red, green, blue}

family Mark : Type
    constructor blank : Mark
    constructor drawn : Shade, Bool -> Mark
    constructor flagged : Bool -> Mark

define at(k : Int) : Mark !{} =
    return from_int[Mark](k)

define position(m : Mark) : Int !{} =
    return int(m)
"""


def test_terms_and_host_values_count_the_same_positions() -> None:
    """The conversions on terms and on values are one bijection."""
    module = Compiler(parse(POSITIONS)).qiec_module
    exported = first_order_module(module)
    for index in range(9):
        element = run_named(module, "at", (torch.tensor(index),)).value
        assert isinstance(element, RuntimeConstructor)
        assert int(run_named(module, "position", (element,)).value) == index
        assert int(run_named(exported, "at", (torch.tensor(index),)).value) == index
        assert (
            int(run_named(exported, "position", (torch.tensor(index),)).value) == index
        )
