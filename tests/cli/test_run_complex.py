"""``qvr run`` reads and writes complex values as ``{"re", "im"}`` objects."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quivers.cli import main

_SOURCE = """define scale(z : Complex, xs : Complex[Fin 2]) : Complex[Fin 2] !{} =
    return xs * z
"""


def _run(tmp_path: Path, *arguments: str) -> list[str]:
    path = tmp_path / "scale.qvr"
    path.write_text(_SOURCE)
    return ["run", "--json", str(path), "scale", *arguments]


def test_complex_arguments_and_results_round_trip_through_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        _run(tmp_path, '{"re": 1.0, "im": 2.0}', '[1.0, {"re": 0.0, "im": 1.0}]')
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["value"] == [{"re": 1.0, "im": 2.0}, {"re": -2.0, "im": 1.0}]
    assert payload["result_type"] == "Complex[Fin 2]"


def test_an_object_with_other_keys_is_not_a_complex_number(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(_run(tmp_path, '{"real": 1.0, "im": 2.0}', "[1.0, 2.0]"))
    assert code != 0
    payload = json.loads(capsys.readouterr().out)
    assert "an object is not a complex number" in payload["diagnostics"][0]["message"]
