"""A deduction composed from a core, an extension, and two lexicons.

`_ccg.PARTS` declares the gallery CCG as an application core, a composition
signature extending it, and two lexicon modules typed against the core.
The composed deduction is exactly the monolithic one of `_ccg.MONOLITHIC`,
so its charts on the compiled agenda and its weights on the reference
machine equal the golden charts pinned in ``golden/ccg_charts.json``. The
checks of composition refuse what does not compose, by origin.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from quivers.dsl import Compiler, CompileError, loads, parse
from quivers.dsl.ast_nodes import DeductionDecl, DeductionSignatureDecl, LexiconDecl
from quivers.dsl.deduction_composition import CompositionError, compose_deductions
from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import ParseError
from quivers.dsl.qiec_lowering import QiecDiagnosticError, lower_qvr_to_qiec

from tests.dsl.deductions._ccg import MONOLITHIC, PARTS, SENTENCES
from tests.dsl.deductions._support import deduction_system, reference_weight

GOLDEN = json.loads((Path(__file__).parent / "golden" / "ccg_charts.json").read_text())


def _deduction(source: str) -> DeductionDecl:
    """The one composed deduction of a source."""
    (deduction,) = [
        statement
        for statement in compose_deductions(parse(source)).statements
        if isinstance(statement, DeductionDecl)
    ]
    return deduction


def _located(value: object) -> object:
    """A JSON form of a node without source locations."""
    if isinstance(value, dict):
        return {
            key: _located(item)
            for key, item in value.items()
            if key not in ("line", "col")
        }
    if isinstance(value, list):
        return [_located(item) for item in value]
    return value


def test_the_composed_deduction_is_the_monolithic_deduction() -> None:
    composed = _deduction(PARTS)
    monolithic = _deduction(MONOLITHIC)
    assert monolithic.origins == () and monolithic.cores == ()
    plain = composed.with_(origins=(), rule_origins=(), cores=())
    assert _located(json.loads(plain.model_dump_json())) == _located(
        json.loads(monolithic.model_dump_json())
    )


def test_composition_records_origins_and_cores() -> None:
    composed = _deduction(PARTS)
    origins = {origin.symbol: origin.origin for origin in composed.origins}
    assert origins["Fwd"] == "CCGCore"
    assert origins["dog"] == "Nominals"
    assert origins["yesterday"] == "Verbals"
    assert [core.name for core in composed.cores] == ["CCGCore", "Composition"]
    assert composed.cores[1].symbols == ("NP", "S", "N", "Fwd", "Bwd", "span")


def test_signatures_and_lexicons_denote_no_code_of_their_own() -> None:
    statements = compose_deductions(parse(PARTS)).statements
    assert not any(
        isinstance(statement, DeductionSignatureDecl | LexiconDecl)
        for statement in statements
    )


def test_a_module_with_nothing_to_compose_is_returned_unchanged() -> None:
    module = parse(MONOLITHIC)
    assert compose_deductions(module) is module


def _chart(view: object) -> list[list[object]]:
    """A chart's items and weights, as the golden file spells them."""
    return [
        [key, value]
        for key, value in sorted(
            (repr(item), float(weight.detach()))
            for item, weight in view.chart.items()  # type: ignore[attr-defined]
        )
    ]


@pytest.mark.parametrize("source", [MONOLITHIC, PARTS], ids=["monolithic", "composed"])
def test_the_charts_are_the_golden_charts(source: str) -> None:
    system = deduction_system(source)
    assert set(GOLDEN) == {" ".join(sentence) for sentence in SENTENCES}
    for sentence in SENTENCES:
        golden = GOLDEN[" ".join(sentence)]
        view = system(list(sentence))
        assert _chart(view) == golden["chart"]
        assert float(view.goal_weight().detach()) == golden["goal"]


@pytest.mark.parametrize("source", [MONOLITHIC, PARTS], ids=["monolithic", "composed"])
def test_the_reference_machine_gives_the_golden_goal_weights(source: str) -> None:
    module = lower_qvr_to_qiec(parse(source), file_path="ccg.qvr")
    for sentence in SENTENCES[:4]:
        weight = reference_weight(module, sentence)
        assert weight == pytest.approx(GOLDEN[" ".join(sentence)]["goal"], abs=1e-6)


def test_the_golden_charts_cover_every_combinator() -> None:
    goals = [GOLDEN[" ".join(sentence)]["goal"] for sentence in SENTENCES]
    assert all(math.isfinite(goal) for goal in goals[:5])
    assert goals[5] == -math.inf


def test_a_composed_module_round_trips_through_its_source() -> None:
    module = parse(PARTS)
    again = parse(module_to_source(module))
    assert _located(json.loads(again.model_dump_json())) == _located(
        json.loads(module.model_dump_json())
    )


def test_loads_compiles_a_composed_deduction() -> None:
    deductions = getattr(loads(PARTS), "deductions")
    assert isinstance(deductions, dict) and "CCG" in deductions


def _refused(source: str) -> CompositionError:
    """The refusal composing a source raises."""
    with pytest.raises(CompositionError) as caught:
        compose_deductions(parse(source))
    return caught.value


def test_a_lexicon_entry_using_an_atom_absent_from_its_signature_is_refused() -> None:
    error = _refused(PARTS.replace('"cat" : N = cat', '"cat" : VP = cat'))
    assert "lexicon Nominals: the entry for 'cat' uses 'VP' in its category" in str(
        error
    )
    assert "no atom of deduction signature CCGCore" in str(error)
    assert (
        error.line == PARTS.splitlines().index('    "cat" : N = cat #[learnable]') + 1
    )


def test_a_lexicon_entry_using_another_lexicons_atom_is_refused() -> None:
    error = _refused(PARTS.replace('"cat" : N = cat', '"cat" : Fwd(N, dog) = cat'))
    assert "uses 'dog' in its category" in str(error)


def test_two_lexicons_declaring_one_atom_are_refused() -> None:
    clash = PARTS.replace(
        "    atoms saw, sleeps, purrs, whom",
        "    atoms dog, saw, sleeps, purrs, whom",
    )
    error = _refused(clash)
    assert "atom 'dog' is declared by lexicon module Nominals" in str(error)
    assert "and by lexicon module Verbals" in str(error)
    assert "two atoms with one name" in str(error)


def test_a_lexicon_redeclaring_a_signature_atom_is_refused() -> None:
    error = _refused(
        PARTS.replace(
            "    atoms the, cat, dog, mary", "    atoms the, cat, dog, mary, S"
        )
    )
    assert "atom 'S' is declared by deduction signature CCGCore" in str(error)


def test_a_deduction_redeclaring_a_signature_atom_is_refused() -> None:
    error = _refused(
        PARTS.replace(
            "    lexicon Nominals, Verbals",
            "    atoms NP\n    lexicon Nominals, Verbals",
        )
    )
    assert "atom 'NP' is declared by deduction signature CCGCore" in str(error)
    assert "and by deduction CCG" in str(error)


def test_a_signature_reached_twice_contributes_once() -> None:
    diamond = PARTS.replace(
        "    extends CCGCore, Composition\n", "    extends Composition, CCGCore\n"
    )
    assert [rule.name for rule in _deduction(diamond).rules] == [
        "fwd_app",
        "bwd_app",
        "fwd_comp",
        "bwd_comp",
        "fwd_xcomp",
        "bwd_xcomp",
    ]


def test_a_lexicon_for_a_signature_the_deduction_does_not_extend_is_refused() -> None:
    error = _refused(
        PARTS.replace(
            "lexicon Verbals for CCGCore", "lexicon Verbals for Composition"
        ).replace("    extends CCGCore, Composition\n", "    extends CCGCore\n")
    )
    assert "lexicon Verbals is typed against deduction signature Composition" in str(
        error
    )
    assert "add `extends Composition`" in str(error)


def test_extending_an_unknown_name_is_refused() -> None:
    error = _refused(
        PARTS.replace("extends CCGCore, Composition", "extends CCGCore, Compose")
    )
    assert "`extends Compose` names no deduction signature in scope" in str(error)


def test_extending_a_deduction_is_refused() -> None:
    source = PARTS + (
        "\ndeduction Other : Term -> Term [start=S]\n    extends CCG\n    atoms S\n"
    )
    error = _refused(source)
    assert "`extends CCG` is a deduction" in str(error)


def test_signatures_extending_each_other_in_a_cycle_are_refused() -> None:
    error = _refused(
        PARTS.replace(
            "    atoms NP, S, N, Fwd, Bwd, span\n",
            "    extends Composition\n    atoms NP, S, N, Fwd, Bwd, span\n",
            1,
        )
    )
    assert "in a cycle: " in str(error)
    assert "CCGCore -> Composition -> CCGCore" in str(error) or (
        "Composition -> CCGCore -> Composition" in str(error)
    )


def test_a_signature_rule_applying_an_undeclared_symbol_is_refused() -> None:
    error = _refused(
        PARTS.replace(
            "span(K, J, Fwd(Y, Z)) |- span(I, J, Fwd(X, Z))",
            "span(K, J, Comp(Y, Z)) |- span(I, J, Fwd(X, Z))",
        )
    )
    assert "rule 'fwd_comp' applies 'Comp', which is no atom of Composition" in str(
        error
    )


def test_one_rule_name_from_two_origins_is_refused() -> None:
    error = _refused(PARTS.replace("    rule fwd_comp :", "    rule fwd_app :"))
    assert "rule 'fwd_app' is declared by deduction signature CCGCore" in str(error)
    assert "and by deduction signature Composition" in str(error)


def test_a_signature_with_a_lexicon_block_does_not_parse() -> None:
    with pytest.raises(ParseError, match="declares no lexicon"):
        parse(
            PARTS.replace(
                "    extends CCGCore\n",
                '    extends CCGCore\n    lexicon\n        "x" : S = x\n',
                1,
            )
        )


def test_an_unknown_lexicon_module_is_refused() -> None:
    error = _refused(
        PARTS.replace("lexicon Nominals, Verbals", "lexicon Nominals, Adverbs")
    )
    assert "`lexicon Adverbs` names no lexicon module in scope" in str(error)


def test_both_compilers_locate_a_composition_refusal() -> None:
    bad = PARTS.replace('"cat" : N = cat', '"cat" : VP = cat')
    with pytest.raises(CompileError, match="uses 'VP'"):
        Compiler(parse(bad))
    with pytest.raises(QiecDiagnosticError) as caught:
        lower_qvr_to_qiec(parse(bad), file_path="ccg.qvr")
    assert caught.value.code == "qiec-deduction"
