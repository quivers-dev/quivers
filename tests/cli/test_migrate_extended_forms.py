"""Forms the target accepts beside released ones, which the hop leaves as written.

Each feature here extends a construct. The released package refused the new
form, so no released file holds one, and the released form beside it keeps its
bytes and its results. The fixture holds what v0.97.0 answered for both.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

import pytest

from quivers.cli import main
from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.dsl import loads
from tests.cli._migration_support import from_v0_98


class ExtendedForm(TypedDict):
    """A form v0.97.0 refused, as that release and the target spell it."""

    row: str
    written: str
    refusal: str
    target: str


class KeptForm(TypedDict):
    """A form v0.97.0 checked, with the number of its tests that passed."""

    row: str
    source: str
    tests: int


RECORDED = json.loads(
    (
        Path(__file__).resolve().parent
        / "fixtures/released-v0.97.0/extended-forms.json"
    ).read_text(encoding="utf-8")
)
EXTENDED: list[ExtendedForm] = RECORDED["extended"]
KEPT: list[KeptForm] = RECORDED["kept"]


def _declared_name(source: str) -> str:
    """The name of the family a file starts with."""
    return source.split()[1]


@pytest.mark.parametrize("form", EXTENDED, ids=lambda form: form["row"])
def test_the_target_accepts_a_form_the_release_refused(form: ExtendedForm) -> None:
    assert RECORDED["package"] == "quivers 0.97.0"
    assert form["row"] in [feature.name for feature in hop.FEATURES]
    assert "error[" in form["refusal"]
    loads(from_v0_98("main.qvr", form["target"].encode()).decode())


@pytest.mark.parametrize("form", KEPT, ids=lambda form: form["row"])
def test_the_released_form_keeps_its_bytes_and_its_results(
    form: KeptForm, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = form["source"].encode("utf-8")
    feature = next(item for item in hop.FEATURES if item.name == form["row"])
    assert source in [probe.source for probe in feature.probes]
    assert hop.migrate(source) == source
    path = tmp_path / "form.qvr"
    path.write_bytes(from_v0_98(str(path), source))
    assert main(["check", str(path)]) == 0
    if form["tests"]:
        capsys.readouterr()
        assert main(["test", str(path)]) == 0
        assert f"{form['tests']} passed" in capsys.readouterr().out


@pytest.mark.parametrize("source", RECORDED["freely_named"], ids=_declared_name)
def test_a_name_the_meta_library_has_since_taken_is_refused(source: str) -> None:
    """v0.97.0 checked each file, whose first family has a name taken since."""
    with pytest.raises(MigrationError, match=f"'{_declared_name(source)}'"):
        hop.migrate(source.encode("utf-8"))
