"""Golden outputs: programs split into modules compute what they computed whole.

Two corpus programs are restructured into one module per layer:

* the lexical-uncertainty RSA model (``tests/fixtures/modules/rsa``): the
  literal listener, the pragmatic speaker, the marginalization over
  lexica, and the program that fits ``alpha``, each a module importing the
  one below it;
* the root module of the gallery's CCG package
  (``docs/examples/source/ccg/ccg.qvr``): the grammar (a deduction) in one
  module, the program that scores a sentence in another, so the generated
  declarations (``CCG.run``, ``CCG.Item``) cross a module boundary.

Each split program is checked against the single-file program and against
pinned values, on the reference machine, so a change to static
interpretation that alters a result fails here.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl import load
from quivers.dsl.modules import interpret_file, source_module
from quivers.qiec import invoke_entry
from tests._gallery import gallery_root

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "modules"
CCG = gallery_root("ccg")

#: L1(all | "some") at alpha = 1 with false cells relaxed to 1e-6, the value
#: the RSA model's commentary reports.
L1_ALL_GIVEN_SOME = 0.295864


def _value(program, name: str, *arguments: float):
    return invoke_entry(program.qiec, name, arguments).value


def test_rsa_layers_compute_the_single_file_listener() -> None:
    single = load(FIXTURES / "rsa" / "single.qvr")
    split = load(FIXTURES / "rsa" / "model.qvr", roots=(FIXTURES,))
    whole = _value(single, "lexical_listener", 1.0, 0.000001)
    layered = _value(split, "rsa.lexical:lexical_listener", 1.0, 0.000001)
    assert layered.tolist() == whole.tolist()
    assert float(layered[0]) == pytest.approx(L1_ALL_GIVEN_SOME, abs=5e-7)
    for alpha in (0.5, 2.0, 4.0):
        assert (
            _value(split, "rsa.lexical:lexical_listener", alpha, 0.000001).tolist()
            == _value(single, "lexical_listener", alpha, 0.000001).tolist()
        )


def test_rsa_program_log_joint_is_unchanged_by_the_split() -> None:
    single = load(FIXTURES / "rsa" / "single.qvr")
    split = load(FIXTURES / "rsa" / "model.qvr", roots=(FIXTURES,))
    data = {"listener_choice": 0, "heard_some": [True]}
    sites = {"raw_alpha": 0.0}
    whole = invoke_entry(single.qiec, "lexical_uncertainty_rsa", data=data, sites=sites)
    layered = invoke_entry(
        split.qiec, "lexical_uncertainty_rsa", data=data, sites=sites
    )
    assert whole.log_joint is not None and layered.log_joint is not None
    assert float(layered.log_joint) == float(whole.log_joint)
    assert layered.value.tolist() == whole.value.tolist()
    assert float(layered.value[0]) == pytest.approx(L1_ALL_GIVEN_SOME, abs=5e-7)


def test_rsa_modules_export_only_their_layers() -> None:
    flat = interpret_file(FIXTURES / "rsa" / "model.qvr", roots=(FIXTURES,))
    assert flat.interface(source_module("rsa.literal")).names() == ("literal_listener",)
    assert flat.interface(source_module("rsa.speaker")).names() == (
        "pragmatic_speaker",
        "speaker_at_world",
        "utterance_utility",
    )
    assert flat.root_interface.names() == ("lexical_uncertainty_rsa",)


def _split_ccg(root: Path) -> Path:
    body = "\n".join(
        line
        for line in CCG.read_text(encoding="utf-8").splitlines()
        if not line.startswith("#")
    )
    grammar, program = body.split("program score_sentence", 1)
    (root / "grammars").mkdir()
    (root / "grammars" / "ccg.qvr").write_text(
        grammar.replace("object LogWeight : Real 1\n", "")
        .replace("deduction CCG", "export deduction CCG")
        .replace("object Term", "export object Term"),
        encoding="utf-8",
    )
    model = root / "score.qvr"
    model.write_text(
        "import grammars.ccg as G\n\nobject LogWeight : Real 1\n\n"
        "program score_sentence"
        + program.replace(" : Term -> LogWeight", " : G.Term -> LogWeight").replace(
            "parse(CCG,", "parse(G.CCG,"
        ),
        encoding="utf-8",
    )
    return model


@pytest.mark.parametrize(
    "sentence",
    [("the", "cat", "sleeps"), ("Mary", "saw", "the", "dog"), ("the", "dog", "purrs")],
)
def test_ccg_grammar_module_scores_what_the_single_file_scores(
    tmp_path: Path, sentence: tuple[str, ...]
) -> None:
    single = load(CCG)
    split = load(_split_ccg(tmp_path), roots=(tmp_path, CCG.parent))
    data = {"sentence": list(sentence)}
    whole = invoke_entry(single.qiec, "score_sentence", data=data)
    layered = invoke_entry(split.qiec, "score_sentence", data=data)
    assert float(layered.value) == float(whole.value)
    assert whole.log_joint is not None and layered.log_joint is not None
    assert float(layered.log_joint) == float(whole.log_joint)
    called = {
        event.detail.get("computation")
        for event in layered.result.trace
        if event.event == "call.entered"
    }
    assert "grammars.ccg:CCG.run" in called
