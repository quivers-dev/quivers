"""Mutation runs: which mutants a suite kills, and which survive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import pytest

import quivers.cli.test as cli_test
from quivers.dsl import parse
from quivers.testing.mutation import mutants_of, mutate_module

FIXTURES = Path(__file__).resolve().parent / "fixtures"
REPOSITORY = Path(__file__).resolve().parents[2]


def test_constants_are_mutated_and_survivors_listed() -> None:
    report = mutate_module(FIXTURES / "weak_suite.qvr")
    assert not report.error, report.error
    described = {(item.description, item.status) for item in report.mutants}
    assert ("1.0 -> 0.0", "killed") in described
    assert ("1.0 -> 2.0", "killed") in described
    assert ("7 -> 8", "survived") in described
    assert ("9 -> 10", "survived") in described
    assert {item.description for item in report.survivors} == {
        "7 -> 8",
        "7 -> 6",
        "9 -> 10",
        "9 -> 8",
    }
    assert not report.ok
    data = report.to_data()
    assert data["counts"] == {"killed": 2, "survived": 4, "invalid": 0}
    assert data["score"] == "2/6"


def test_mutants_never_touch_the_tests() -> None:
    module = parse((FIXTURES / "weak_suite.qvr").read_text())
    mutants = list(mutants_of(module))
    assert len(mutants) == 6
    assert all(mutant[4].tests == module.tests for mutant in mutants)
    assert all(mutant[4].statements != module.statements for mutant in mutants)


def test_a_failing_baseline_is_refused(tmp_path: Path) -> None:
    module = tmp_path / "broken.qvr"
    module.write_text(
        'define one() : Int !{} =\n    return 1\n\ntest "wrong" =\n    expect one() == 2\n'
    )
    report = mutate_module(module)
    assert (
        report.error
        == "the module's tests do not pass as written, so no mutant can be judged"
    )
    assert report.mutants == ()


def test_a_module_without_tests_is_refused(tmp_path: Path) -> None:
    module = tmp_path / "untested.qvr"
    module.write_text("define one() : Int !{} =\n    return 1\n")
    assert mutate_module(module).error == "the module declares no tests"


def test_the_command_line_fails_on_a_survivor(
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = argparse.Namespace(
        paths=[str(FIXTURES / "weak_suite.qvr")],
        json=True,
        no_cache=True,
        match=None,
        mutate=True,
        operators=None,
    )
    assert cli_test.main(arguments) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is False
    assert len(data["modules"][0]["survivors"]) == 4


@pytest.mark.slow
def test_a_real_grammar_kills_every_rule_and_entry_removal() -> None:
    """The gallery CCG's showcase sentences reject the removal of every
    combinator and of every lexical entry: no mutant of its rule set or its
    lexicon survives."""
    report = mutate_module(FIXTURES / "ccg_suite.qvr", ("drop-rule", "drop-entry"))
    assert not report.error, report.error
    rules = [item for item in report.mutants if item.operator == "drop-rule"]
    entries = [item for item in report.mutants if item.operator == "drop-entry"]
    assert len(rules) == 6 and len(entries) == 13
    assert report.survivors == ()
    assert all(item.status == "killed" for item in report.mutants)


def test_the_reference_page_prints_the_mutation_report_it_shows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    page = (REPOSITORY / "docs" / "reference" / "qvr" / "testing.md").read_text()
    source = next(
        block
        for block in re.findall(r"^```qvr\n(.*?)^```", page, re.M | re.S)
        if "unchecked(flag" in block
    )
    shown = next(
        block
        for block in re.findall(r"^```text\n(.*?)^```", page, re.M | re.S)
        if "mutants killed" in block
    )
    (tmp_path / "suite.qvr").write_text(source)
    monkeypatch.chdir(tmp_path)
    arguments = argparse.Namespace(
        paths=["suite.qvr"],
        json=False,
        no_cache=True,
        match=None,
        mutate=True,
        operators=None,
    )
    assert cli_test.main(arguments) == 1
    assert capsys.readouterr().out == shown
