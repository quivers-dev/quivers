"""``qvr test`` runs the properties a module's meta phase generates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

import quivers.cli.test as cli_test
from quivers.testing import run_module

SOURCE = """define double(x : Int) : Int !{} =
    return x + x

define triple(x : Int) : Int !{} =
    return x + x + x

meta define law(title : String, subject : String, scale : Int) : Seq[SynDecl] !{} =
    let input = ValueVar("x")
    let call = ValueCall(subject, SeqCons(input, SeqNil))
    let product = ValueBinary("*", ValueInt(scale), input)
    let holds = ValueBinary("==", call, product)
    let parameters = SeqCons(Param("x", TypeName("Int")), SeqNil)
    return SeqCons(DeclProperty(title, parameters, holds), SeqNil)

$law("double scales its input", "double", 2)
$law("triple scales its input", "triple", 2)
"""


def _arguments(path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        paths=[str(path)],
        json=True,
        no_cache=True,
        match=None,
        mutate=False,
        operators=None,
    )


def test_qvr_test_reports_a_failing_generated_property(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = tmp_path / "scaling.qvr"
    module.write_text(SOURCE)
    assert cli_test.main(_arguments(module)) == 1
    data = json.loads(capsys.readouterr().out)
    (report,) = data["modules"]
    statuses = {result["name"]: result["status"] for result in report["results"]}
    assert statuses == {
        "double scales its input": "passed",
        "triple scales its input": "failed",
    }


def test_generated_properties_pass_through_qvr_test(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = tmp_path / "scaling.qvr"
    module.write_text(SOURCE.replace('"triple", 2)', '"triple", 3)'))
    assert cli_test.main(_arguments(module)) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is True
    assert len(data["modules"][0]["results"]) == 2


def test_a_meta_phase_refusal_is_a_module_error(tmp_path: Path) -> None:
    module = tmp_path / "refused.qvr"
    module.write_text(SOURCE + "\nstatic assert 1 + 1 == 3\n")
    report = run_module(module)
    assert report.error is not None
    assert "[qiec-static-assert] static assertion failed" in report.error
