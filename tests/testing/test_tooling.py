"""Editors and highlighters read the test keywords only where they are keywords."""

from __future__ import annotations

import json
from pathlib import Path
import re

from pygments.token import Keyword

from quivers.dsl.pygments_lexer import QvrLexer

FIXTURES = Path(__file__).resolve().parent / "fixtures"
REPOSITORY = Path(__file__).resolve().parents[2]
WORDS = ("test", "property", "example", "expect", "exactly", "within", "forall")


def test_the_lexer_reads_each_test_word_as_a_keyword_in_a_test() -> None:
    source = (FIXTURES / "exact_models.qvr").read_text()
    kinds = {
        value: token for token, value in QvrLexer().get_tokens(source) if value in WORDS
    }
    assert set(kinds) == set(WORDS)
    assert all(token in Keyword for token in kinds.values())


def test_the_lexer_reads_the_same_words_as_names_elsewhere() -> None:
    source = (
        "define test(expect : Real, exactly : Real) : Real !{} =\n"
        "    let within = expect * exactly\n"
        "    return within\n"
    )
    tokens = [
        (token, value)
        for token, value in QvrLexer().get_tokens(source)
        if value in WORDS
    ]
    assert tokens
    assert not any(token in Keyword for token, _ in tokens)


def _patterns() -> dict[str, re.Pattern[str]]:
    grammar = json.loads(
        (
            REPOSITORY / "editors" / "vscode-qvr" / "syntaxes" / "qvr.tmLanguage.json"
        ).read_text()
    )
    return {
        name: re.compile(grammar["repository"][name]["match"])
        for name in ("test-declaration", "test-step", "test-modifier")
    }


def test_the_textmate_grammar_marks_test_words_in_context() -> None:
    patterns = _patterns()
    assert patterns["test-declaration"].search('property "p" forall (x : Bool) =')
    assert patterns["test-declaration"].search('test "t" =')
    assert patterns["test-step"].search("    expect f(1) == 1")
    assert patterns["test-modifier"].search("    expect f(1) == 1/2 exactly")
    assert patterns["test-modifier"].search("    expect f(1) == 0.5 within 1e-9")
    assert patterns["test-modifier"].search('property "p" forall (x : Bool) =')


def test_the_textmate_grammar_leaves_names_alone() -> None:
    patterns = _patterns()
    assert not patterns["test-declaration"].search("define test(x : Real) : Real !{} =")
    assert not patterns["test-step"].search("    expect(x)")
    assert not patterns["test-step"].search("    let expect = 1.0")
    assert not patterns["test-modifier"].search("    let exactly = within + 1.0")
