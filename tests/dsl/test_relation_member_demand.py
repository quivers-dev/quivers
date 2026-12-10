"""Generated relation members are declared and checked when they are used.

A text relation or string graph lists every member it generates, but the
checked module declares a member only when the module writes its name or a
caller asks for it, such as the entry of ``qvr run``. The members a module
uses, and everything else it declares, are the same as when every member is
declared.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import quivers.dsl.qiec_lowering as lowering
from quivers.cli import main
from quivers.cli.repl_session import ReplSession
from quivers.dsl import Compiler, loads, parse
from quivers.dsl.modules import interpret_file
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import written_names
from quivers.dsl.qiec_tooling import qiec_binding_map
from quivers.literate.references import declared_names
from quivers.modeling.source import ProgramSource

from tests.dsl._text_relation_sources import RELATIONS

_RELATION_NAMES = ("edit", "twice", "heard", "said")

_CONDITIONAL = """
export define conditional(x : String, y : String) : LogWeight !{} =
    let w <- weights(0.7, 0.1, 0.05, 0.05)
    let limits <- S.limits()
    edit.log_prob(edit.tape0(x), edit.tape1(y), w, limits)
"""


def _generated(computations: tuple[str, ...]) -> list[str]:
    """The generated relation members among computation names.

    Parameters
    ----------
    computations : tuple of str
        Computation names.

    Returns
    -------
    list of str
        The names below a relation of `RELATIONS`, sorted.
    """
    return sorted(
        name for name in computations if name.split(".")[0] in _RELATION_NAMES
    )


def test_a_module_declares_only_the_members_it_names() -> None:
    module = loads(RELATIONS + _CONDITIONAL).qiec
    assert module is not None
    assert _generated(tuple(item.name for item in module.computations)) == [
        "edit.log_prob"
    ]


def test_without_the_written_names_the_member_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lowering, "written_names", lambda _syntax: frozenset())
    with pytest.raises(
        QiecDiagnosticError, match="unknown computation 'edit.log_prob'"
    ):
        _ = loads(RELATIONS + _CONDITIONAL).qiec


def test_a_member_asked_for_is_declared_and_the_rest_is_unchanged() -> None:
    flat = ProgramSource.of_text(RELATIONS + _CONDITIONAL).program().module
    plain = Compiler(flat).qiec_module
    asked = Compiler(flat, members=("edit.best", "heard.entropy")).qiec_module
    assert plain is not None and asked is not None
    assert _generated(tuple(item.name for item in asked.computations)) == [
        "edit.best",
        "edit.log_prob",
        "heard.entropy",
    ]
    kept = {item.name: item for item in asked.computations}
    for item in plain.computations:
        assert kept[item.name] == item
    assert plain.families == asked.families
    assert plain.constructors == asked.constructors


def test_qvr_run_declares_the_member_it_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "m.qvr"
    path.write_text(RELATIONS + _CONDITIONAL, encoding="utf-8")
    assert main(["run", str(path), "edit.best", "--json"]) == 1
    # the member is found and asks for its arguments; it is not unknown
    report = json.loads(capsys.readouterr().out)
    codes = {item["code"] for item in report["diagnostics"]}
    assert codes == {"qiec-run-static"}
    assert main(["run", str(path), "edit.nonesuch", "--json"]) != 0
    unknown = json.loads(capsys.readouterr().out)
    assert {item["code"] for item in unknown["diagnostics"]} != codes


def test_the_repl_declares_the_member_it_runs(tmp_path: Path) -> None:
    path = tmp_path / "m.qvr"
    path.write_text(RELATIONS + _CONDITIONAL, encoding="utf-8")
    session = ReplSession()
    assert session.load_file(path).ok
    run = session.run_computation("edit.best")
    assert {item.code for item in run.diagnostics} == {"qiec-run-static"}
    unknown = session.run_computation("edit.nonesuch")
    assert {item.code for item in unknown.diagnostics} != {"qiec-run-static"}
    # a member the session asked for stays declared after a reload
    assert session.reload().ok
    again = session.run_computation("edit.best")
    assert {item.code for item in again.diagnostics} == {"qiec-run-static"}


def test_loads_declares_the_members_it_is_given() -> None:
    module = loads(RELATIONS + _CONDITIONAL, members=("edit.best",)).qiec
    assert module is not None
    assert _generated(tuple(item.name for item in module.computations)) == [
        "edit.best",
        "edit.log_prob",
    ]


def test_a_member_named_through_an_import_is_declared(tmp_path: Path) -> None:
    (tmp_path / "lib.qvr").write_text(
        RELATIONS.replace("relation edit", "export relation edit").replace(
            "define weights", "export define weights"
        ),
        encoding="utf-8",
    )
    (tmp_path / "root.qvr").write_text(
        """import lib as L
import std.strings as S

export define c(x : String, y : String) : LogWeight !{} =
    let w <- L.weights(0.7, 0.1, 0.05, 0.05)
    let limits <- S.limits()
    L.edit.log_prob(L.edit.tape0(x), L.edit.tape1(y), w, limits)
""",
        encoding="utf-8",
    )
    module = Compiler(interpret_file(tmp_path / "root.qvr").module).qiec_module
    assert module is not None
    assert sorted(
        item.name for item in module.computations if "edit." in item.name
    ) == ["lib:edit.log_prob"]


def test_every_member_stays_listed_and_referable() -> None:
    flat = ProgramSource.of_text(RELATIONS + _CONDITIONAL).program()
    bindings = qiec_binding_map(flat.module)
    names = declared_names(flat, Compiler(flat.module).qiec_module)
    for member in ("edit.best", "edit.text1", "twice.entropy", "heard.sample"):
        assert bindings[member].kind == "computation"
        assert member in names


def test_the_written_names_are_every_dotted_string() -> None:
    names = written_names(parse(RELATIONS + _CONDITIONAL))
    assert {"edit.log_prob", "edit.tape0", "edit.tape1", "S.limits"} <= names
    assert all("." in name for name in names)
