"""Each extension of a deduction signature is classified, with its reason.

Composition is not conservative over an application core: on ``Mary saw``
it derives ``S/NP``, an item of the core's language that application
alone does not. A lexicon adds symbols and no rules, so it is
conservative; an extension that adds nothing is definitional; a rule
concluding only items with a symbol of its own, over variable-keeping
rules, is conservative; and an extension the checker can neither establish
nor refute is undetermined, never classified by trust.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.check import check_file
from quivers.dsl import parse
from quivers.dsl.ast_nodes import DeductionDecl
from quivers.dsl.deduction_composition import compose_deductions
from quivers.dsl.emit import module_to_source
from quivers.dsl.deduction_conservativity import (
    ExtensionVerdict,
    classify_extensions,
)

from tests.dsl.deductions._ccg import PARTS
from tests.dsl.deductions._generic import EXTENSIONS
from tests.dsl.deductions._support import deduction_system


def _verdicts(source: str) -> dict[tuple[str, str], ExtensionVerdict]:
    """Each extension's verdict, by deduction and signature."""
    return {
        (verdict.deduction, verdict.signature): verdict
        for verdict in classify_extensions(parse(source))
    }


def test_composition_is_refuted_over_the_application_core() -> None:
    verdict = _verdicts(PARTS)[("CCG", "CCGCore")]
    assert verdict.classification == "neither"
    assert verdict.sentence and verdict.item
    # The witness is real: the full rules derive the item, application
    # alone does not.
    module = compose_deductions(parse(PARTS))
    (deduction,) = [s for s in module.statements if isinstance(s, DeductionDecl)]
    core = deduction.with_(
        rules=tuple(rule for rule in deduction.rules if rule.name.endswith("_app")),
        origins=(),
        rule_origins=(),
        cores=(),
    )
    objects = tuple(s for s in module.statements if not isinstance(s, DeductionDecl))
    applied = deduction_system(
        module_to_source(module.with_(statements=(*objects, core)))
    )
    full = deduction_system(PARTS)
    sentence = list(verdict.sentence)
    assert verdict.item in {repr(item) for item, _ in full(sentence).chart.items()}
    assert verdict.item not in {
        repr(item) for item, _ in applied(sentence).chart.items()
    }


def test_a_lexicon_adds_symbols_and_no_rules() -> None:
    verdicts = _verdicts(PARTS)
    assert verdicts[("CCG", "Composition")].classification == "conservative"
    assert _verdicts(EXTENSIONS)[("Small", "CCGCore")].classification == (
        "conservative"
    )


def test_an_extension_adding_nothing_is_definitional() -> None:
    bare = EXTENSIONS + (
        "\ndeduction Bare : Word -> Word [start=S]\n    extends CCGCore\n"
    )
    verdict = _verdicts(bare)[("Bare", "CCGCore")]
    assert verdict.classification == "definitional"


MARKING = """\
object Word : FinSet 8

deduction signature Pairs
    atoms S, A, Both, span
    rule pair : span(I, K, X), span(K, J, Y) |- span(I, J, Both(X, Y))

lexicon Letters for Pairs
    atoms a
    "a" : A = a

deduction Marking : Word -> Word [start=S, depth=4]
    extends Pairs
    atoms Marked
    lexicon Letters
    rule mark : span(I, J, X) |- span(I, J, Marked(X))
"""


def test_a_rule_concluding_only_its_own_symbol_is_conservative() -> None:
    verdict = _verdicts(MARKING)[("Marking", "Pairs")]
    assert verdict.classification == "conservative"
    assert "concludes an item applying a symbol Pairs lacks" in verdict.reason


def test_a_rule_forgetting_a_variable_leaves_it_undetermined_unless_refuted() -> None:
    forgetting = MARKING.replace(
        "rule pair : span(I, K, X), span(K, J, Y) |- span(I, J, Both(X, Y))",
        "rule pair : span(I, K, X), span(K, J, Y) |- span(I, J, Both(X, X))",
    )
    verdict = _verdicts(forgetting)[("Marking", "Pairs")]
    assert verdict.classification == "undetermined"
    assert _verdicts(EXTENSIONS)[("Large", "CCGCore")].classification == (
        "undetermined"
    )


@pytest.mark.parametrize("instance", (None, "LogProb", "Boolean"))
def test_qvr_check_notes_an_extension_whose_core_results_do_not_carry_over(
    tmp_path: Path,
    instance: str | None,
) -> None:
    source = PARTS
    if instance is not None:
        source = "import std.semiring as SR\n\n" + PARTS.replace(
            "deduction CCG :", f"deduction CCG[W = SR.{instance}] :"
        )
    if instance == "Boolean":
        source = source.replace(" #[learnable]", "")
    path = tmp_path / "ccg.qvr"
    path.write_text(source)
    (note,) = check_file(path)
    assert note.code == "deduction-extension"
    assert note.severity == "note"
    assert "deduction CCG extends CCGCore: neither" in note.message
    assert "hold for CCGCore only" in note.message


GUARDED = """\
object Word : FinSet 4

deduction signature Core
    atoms span, A, B, S, Box, word
    rule keep : span(I, K, X), span(K, J, Y) |- span(I, J, X) #[guard=agree]

deduction Guarded : Word -> Word [start=S]
    extends Core
    rule wrap : span(I, J, B) |- span(I, J, Box(B))
    rule join : span(I, K, A), span(K, J, A) |- span(I, J, S) #[guard=permit]
    lexicon
        "x" : A = word

define agree(i : Int, k : Int, x : Guarded.Item, j : Int, y : Guarded.Item) : Bool !{} =
    case x motive => Bool
        Guarded.Box(item) =>
            return false
        _ =>
            return x == y

define permit(i : Int, k : Int, j : Int) : Bool !{} =
    return i < j
"""


@pytest.mark.parametrize("admit", (False, True))
def test_guarded_extension_witness_preserves_the_full_checked_item_type(
    tmp_path: Path, admit: bool
) -> None:
    # The `wrap` extension establishes the arity of Box. The inherited
    # guard still inspects that constructor when the core runs alone.
    source = GUARDED if admit else GUARDED.replace("return i < j", "return false")
    classification = "neither" if admit else "undetermined"
    verdict = _verdicts(source)[("Guarded", "Core")]
    assert verdict.classification == classification
    assert verdict.sentence == (("x", "x") if admit else ())

    path = tmp_path / "guarded.qvr"
    path.write_text(source)
    (note,) = check_file(path)
    assert note.code == "deduction-extension"
    assert note.severity == "note"
    assert f"Guarded extends Core: {classification}" in note.message
