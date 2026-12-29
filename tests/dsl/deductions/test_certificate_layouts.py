"""The generated certificate families of a deduction are derived once.

Attaching a deduction's handlers needs the layout of its certificates, whose
identities digest the whole presentation. The layout depends on the module and
on the parts of the adapter it is derived from, so it is held for them and no
part may change without another layout.
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from unittest import mock

import pytest

from quivers._values import HeldValue
from quivers.dsl import loads
from quivers.qiec import RuntimeConstructor, _deduction_witness, run_named
from quivers.qiec._deduction_witness import (
    WitnessLayout,
    module_witness_layout,
    witness_layout,
)
from quivers.qiec.checking import KernelError
from quivers.qiec.execution import RuntimeConfiguration, RuntimeSelection
from quivers.qiec.foreign import DeductionWitness
from quivers.qiec.module import QiecModule, reached_handlers
from quivers.qiec.program_runtime import foreign_handler_configuration
from quivers.qiec.rules import RulePresentation
from quivers.qiec.serialization import dumps
from quivers.qiec.serialization import loads as load_core
from quivers.qiec.types import BOOL

SOURCE = """\
import std.semiring

object Token : FinSet 2

deduction Words[W = std.semiring.Boolean] : Token -> Token [start=S]
    atoms span, A, B, S, word
    rule join : span(I, K, A), span(K, J, B) |- span(I, J, S)
    lexicon
        "left" : A = word #[entry=left]
        "right" : B = word #[entry=right]

define checked(tokens : String[Fin 2]) : Words.WitnessResult !{} =
    let goal = Words.span(0, 2, Words.S)
    let result <- Words.Certificate.search(tokens, Words.weighted_nil, goal, 10, 100, Words.SearchOrder.Earliest)
    case result
        Words.WitnessResult.Proved(proof) =>
            Words.Certificate.check(tokens, Words.weighted_nil, goal, proof)
        _ =>
            return result
"""


def compiled(source: str = SOURCE) -> QiecModule:
    """The checked module of a source.

    Parameters
    ----------
    source : str
        The source.

    Returns
    -------
    QiecModule
        The module.
    """
    module = loads(source).qiec
    assert module is not None
    return module


def decoded() -> QiecModule:
    """The checked module, written to its wire form and read back.

    Returns
    -------
    QiecModule
        The module read.
    """
    module = load_core(dumps(compiled()))
    assert isinstance(module, QiecModule)
    return module


@pytest.fixture(scope="module")
def module() -> QiecModule:
    """One checked module.

    Returns
    -------
    QiecModule
        The module.
    """
    return compiled()


def adapter_of(module: QiecModule) -> DeductionWitness:
    """The search adapter of the module's deduction.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    DeductionWitness
        The adapter.
    """
    (found,) = (
        handler.foreign
        for handler in module.handlers
        if isinstance(handler.foreign, DeductionWitness)
        and handler.foreign.mode == "witness"
    )
    return found


def derived(module: QiecModule, adapter: DeductionWitness) -> WitnessLayout:
    """The layout derived from its definition.

    Parameters
    ----------
    module : QiecModule
        The module.
    adapter : DeductionWitness
        The adapter.

    Returns
    -------
    WitnessLayout
        The layout.
    """
    return witness_layout(
        adapter,
        module.module,
        {declaration.id: declaration for declaration in module.constructors},
        {family.id: family for family in module.families},
    )


def answer(module: QiecModule, *tokens: str) -> str:
    """Search for a sentence, check what is found, and name the verdict.

    Parameters
    ----------
    module : QiecModule
        The module.
    *tokens : str
        The sentence.

    Returns
    -------
    str
        The verdict's constructor.
    """
    root = next(item for item in module.computations if item.name == "checked")
    handlers = foreign_handler_configuration(
        module, reached=reached_handlers(module, root.id)
    )
    value: HeldValue = run_named(
        module,
        "checked",
        (tokens,),
        runtime=RuntimeConfiguration(
            selections=(
                RuntimeSelection(provider="core", options={"handlers": handlers}),
            )
        ),
        record_trace=False,
    ).value
    assert isinstance(value, RuntimeConstructor)
    return next(
        item.name for item in module.constructors if item.id == value.constructor
    )


@pytest.mark.parametrize(("make", "copies"), [(compiled, 1), (decoded, 2)])
def test_the_runs_of_a_deduction_take_one_fingerprint(
    make: Callable[[], QiecModule], copies: int
) -> None:
    """Each run attaches the search and the check, and four runs digest once.

    A module read from its wire form has a copy of the deduction for each
    query, and each of the two copies that the runs attach is digested once.
    """
    module = make()
    answer(module, "left", "right")
    _deduction_witness._MODULE_LAYOUTS.clear()
    with mock.patch.object(
        _deduction_witness, "fingerprint", wraps=_deduction_witness.fingerprint
    ) as digest:
        verdicts = [
            answer(module, *tokens)
            for tokens in (("left", "right"), ("right", "left")) * 2
        ]
    assert verdicts == ["Words.WitnessResult.Valid", "Words.WitnessResult.Refuted"] * 2
    assert digest.call_count == copies


def other_presentation(adapter: DeductionWitness) -> DeductionWitness:
    """The adapter with its one rule renamed.

    Parameters
    ----------
    adapter : DeductionWitness
        The adapter.

    Returns
    -------
    DeductionWitness
        The changed adapter.
    """
    presentation = adapter.presentation
    assert isinstance(presentation, RulePresentation)
    (rule,) = presentation.rules
    return adapter.with_(
        presentation=presentation.with_(rules=(rule.with_(name="other"),))
    )


CHANGES: dict[str, Callable[[DeductionWitness], DeductionWitness]] = {
    "presentation": other_presentation,
    "lexicon": lambda adapter: adapter.with_(lexicon=adapter.lexicon[:1]),
    "item constructors": lambda adapter: adapter.with_(
        item_constructors=adapter.item_constructors[::-1]
    ),
    "item type": lambda adapter: adapter.with_(item_type=BOOL),
    "data types": lambda adapter: adapter.with_(
        data_types=((adapter.item_constructors[0][0], adapter.item_type),)
    ),
}


@pytest.mark.parametrize("part", CHANGES)
def test_a_changed_part_has_another_layout(module: QiecModule, part: str) -> None:
    """The layout held for a deduction answers for no other."""
    adapter = adapter_of(module)
    changed = CHANGES[part](adapter)
    first = module_witness_layout(module, adapter)
    second = module_witness_layout(module, changed)
    assert first == derived(module, adapter)
    assert second == derived(module, changed)
    assert second != first
    assert module_witness_layout(module, adapter) is first
    assert module_witness_layout(module, changed) is second


def test_a_layout_is_of_the_declarations_it_was_derived_from(
    module: QiecModule,
) -> None:
    """A module without the item constructors refuses the same adapter."""
    other = compiled(SOURCE.replace("Words", "Others"))
    adapter = adapter_of(module)
    module_witness_layout(module, adapter)
    with pytest.raises(KernelError, match="names no checked constructor"):
        module_witness_layout(other, adapter)


def test_the_queries_of_a_deduction_share_a_layout(module: QiecModule) -> None:
    """A layout does not depend on which query it is asked for."""
    adapter = adapter_of(module)
    first = module_witness_layout(module, adapter)
    for mode in ("check_certificate", "check_step"):
        assert module_witness_layout(module, adapter.with_(mode=mode)) is first


def test_a_collected_module_leaves_no_layout(module: QiecModule) -> None:
    """An identity is never read for a module that took another's place."""
    copy = module.with_(constructors=module.constructors)
    assert copy is not module
    identity = id(copy)
    module_witness_layout(copy, adapter_of(copy))
    assert identity in _deduction_witness._MODULE_LAYOUTS
    del copy
    gc.collect()
    assert identity not in _deduction_witness._MODULE_LAYOUTS
