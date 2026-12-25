"""`qvr check` and `qvr test` show every effect law and interchange taken on trust.

A law or an interchange marked ``assumed`` that its method cannot decide is
accepted without a check, so both commands report it where it is declared,
with the reason. The records ride with the checked lowering and with the
kept verdict, so a command that reads either from the project cache reports
them as a fresh one does, and a record declared in an imported module names
that module's file.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

import quivers.dsl.compiler.core as compiler_core
import quivers.dsl.loading as loading
from quivers.cli import main
from quivers.cli._module_cache import StoredCheckedLowerings
from quivers.dsl import parse
from quivers.dsl.compiler._checked_lowerings import decode_lowering, encode_lowering
from quivers.dsl.qiec_lowering import CheckedQvrQiec
from quivers.incremental import ArtifactStore

_DOC = Path(__file__).resolve().parents[2] / "docs/api/qiec/effects.md"

_LAW = """
effect Scale
    transform : Real -> Real

instance scaling : Scale

handler halving for Scale : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    transform(v : Real) resumes 1 =>
        resume(v / 2.0)

define once(a : Real) : Real !{scaling} =
    perform scaling.transform(a)

define same(a : Real) : Real !{scaling} =
    perform scaling.transform(a)

effect_law reflexive [instance=scaling, operations=[transform], left=once, right=same, assumed]

define run(a : Real) : Real !{} =
    handle scaling with halving in
        once(a)
"""
_INTERCHANGE = (
    "effect_law independent_cells [interchange=[cells_lr, cells_rl], assumed]\n"
)
_LAW_TEXT = (
    "effect law 'reflexive' of instance 'scaling' is assumed for handler "
    "'halving': the finite method cannot decide it: unsupported finite law "
    "type Real"
)
_INTERCHANGE_TEXT = (
    "effect law interchange 'independent_cells' of 'cells_lr' and 'cells_rl' "
    "is assumed: the finite method cannot decide it: interchange sides change "
    "a handler installation"
)


def _handlers() -> str:
    """The documented interchange example, with ``cells_rl`` installing
    ``left_cell`` at another state, so no finite check decides the pair.

    Returns
    -------
    str
        The source.
    """
    section = _DOC.read_text().split("## Finite handler interchange", 1)[1]
    source = section.split("\n```qvr\n", 1)[1].split("\n```", 1)[0] + "\n"
    prefix, suffix = source.split("define cells_rl", 1)
    return (
        prefix
        + "define cells_rl"
        + suffix.replace(
            "handle left_cell with state(a)", "handle left_cell with state(b)", 1
        )
    )


def _source() -> str:
    """A module that assumes one law and one interchange.

    Returns
    -------
    str
        The source.
    """
    return _handlers() + _LAW + _INTERCHANGE


def _line(source: str, start: str) -> int:
    """The 1-based line of the first line of ``source`` that starts with ``start``.

    Parameters
    ----------
    source : str
        The source.
    start : str
        The line's beginning.

    Returns
    -------
    int
        The line number.
    """
    return next(
        number
        for number, line in enumerate(source.splitlines(), start=1)
        if line.startswith(start)
    )


def _project(tmp_path: Path, source: str) -> Path:
    """Write a project with a cache and one module.

    Parameters
    ----------
    tmp_path : Path
        The project directory.
    source : str
        The module's source.

    Returns
    -------
    Path
        The module.
    """
    (tmp_path / ".qvr").mkdir()
    module = tmp_path / "model.qvr"
    module.write_text(source, encoding="utf-8")
    return module


def _expected_notes(module: Path) -> list[str]:
    """The two notes `qvr check` prints for the module of `_source`.

    Parameters
    ----------
    module : Path
        The module.

    Returns
    -------
    list[str]
        The note lines, in source order.
    """
    source = _source()
    law = _line(source, "effect_law reflexive")
    interchange = _line(source, "effect_law independent_cells")
    return [
        f"{module}:{law}:0: note[assumed-effect-law]: {_LAW_TEXT}",
        f"{module}:{interchange}:0: note[assumed-effect-interchange]: "
        f"{_INTERCHANGE_TEXT}",
    ]


def _expected_lines(module: Path) -> list[str]:
    """The two lines `qvr test` prints for the module of `_source`.

    Parameters
    ----------
    module : Path
        The module.

    Returns
    -------
    list[str]
        The lines, in source order.
    """
    source = _source()
    law = _line(source, "effect_law reflexive")
    interchange = _line(source, "effect_law independent_cells")
    return [
        f"assumed {module}:{law}:0 {_LAW_TEXT}",
        f"assumed {module}:{interchange}:0 {_INTERCHANGE_TEXT}",
    ]


def _counted[**P, R](function: Callable[P, R], counted: list[str]) -> Callable[P, R]:
    """Wrap a function so each call is recorded before it runs.

    Parameters
    ----------
    function : Callable[P, R]
        The function to count.
    counted : list[str]
        The record each call appends to.

    Returns
    -------
    Callable[P, R]
        The function with the same signature, counting its calls.
    """

    def counting(*args: P.args, **kwargs: P.kwargs) -> R:
        counted.append(function.__name__)
        return function(*args, **kwargs)

    return counting


@pytest.fixture
def made(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Count the lowerings compilers make and the checks of flat programs.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        The patcher.

    Returns
    -------
    list[str]
        One entry per lowering or check made.
    """
    counted: list[str] = []
    monkeypatch.setattr(
        compiler_core,
        "_lower_qvr_with_companions",
        _counted(compiler_core._lower_qvr_with_companions, counted),
    )
    monkeypatch.setattr(loading, "_checked", _counted(loading._checked, counted))
    return counted


def test_qvr_check_notes_each_assumption_fresh_and_from_the_cache(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], made: list[str]
) -> None:
    module = _project(tmp_path, _source())
    assert main(["check", str(module), "--root", str(tmp_path)]) == 0
    assert capsys.readouterr().err.splitlines() == _expected_notes(module)
    assert "_lower_qvr_with_companions" in made
    made.clear()
    # The second check reads the lowering the first kept, records included.
    assert main(["check", str(module), "--root", str(tmp_path)]) == 0
    assert capsys.readouterr().err.splitlines() == _expected_notes(module)
    assert "_lower_qvr_with_companions" not in made


def test_qvr_test_prints_each_assumption_fresh_and_from_the_cache(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], made: list[str]
) -> None:
    module = _project(tmp_path, _source())
    assert main(["test", str(module), "--root", str(tmp_path)]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[:2] == _expected_lines(module)
    assert "_checked" in made
    made.clear()
    # The second run reads the kept verdict, records included.
    assert main(["test", str(module), "--root", str(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines() == printed
    assert "_checked" not in made


def test_a_module_without_assumptions_reports_none(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    decided = _handlers() + "\n".join(
        line for line in _LAW.splitlines() if not line.startswith("effect_law")
    )
    module = _project(tmp_path, decided)
    assert main(["check", str(module), "--root", str(tmp_path)]) == 0
    captured = capsys.readouterr()
    assert "assumed" not in captured.err
    assert captured.out == f"OK {module}\n"
    assert main(["test", str(module), "--root", str(tmp_path)]) == 0
    assert not any(
        line.startswith("assumed") for line in capsys.readouterr().out.splitlines()
    )


def test_an_assumption_in_an_imported_module_names_that_module(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "lib").mkdir()
    library = tmp_path / "lib" / "scale.qvr"
    library_source = _LAW.replace("define run(", "export define run(")
    library.write_text(library_source, encoding="utf-8")
    module = _project(
        tmp_path,
        "import lib.scale as S\n\ndefine main(a : Real) : Real !{} =\n    S.run(a)\n",
    )
    law = _line(library_source, "effect_law reflexive")
    assert main(["check", str(module), "--root", str(tmp_path)]) == 0
    assert capsys.readouterr().err.splitlines() == [
        f"{library}:{law}:0: note[assumed-effect-law]: {_LAW_TEXT}"
    ]
    assert main(["test", str(module), "--root", str(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines()[0] == (
        f"assumed {library}:{law}:0 {_LAW_TEXT}"
    )


def _lowering() -> CheckedQvrQiec:
    """The checked lowering of `_source`, with its records.

    Returns
    -------
    CheckedQvrQiec
        The lowering.
    """
    return compiler_core._lower_qvr_with_companions(
        parse(_source()), module_name="assumptions", file_path="assumptions.qvr"
    )


def test_a_lowering_keeps_its_assumptions_through_the_project_cache(
    tmp_path: Path,
) -> None:
    lowering = _lowering()
    assert [record.law for record in lowering.assumed_effect_laws] == ["reflexive"]
    assert [record.name for record in lowering.assumed_effect_interchanges] == [
        "independent_cells"
    ]
    assert decode_lowering(encode_lowering(lowering)) == lowering
    store = ArtifactStore(tmp_path / "cache")
    kept = StoredCheckedLowerings(store, "engine").lowered("key", lambda: lowering)
    assert kept == lowering

    def refused() -> CheckedQvrQiec:
        """Fail: a second command must read the stored lowering.

        Returns
        -------
        CheckedQvrQiec
            Never.

        Raises
        ------
        AssertionError
            Always.
        """
        raise AssertionError("the stored lowering was not read")

    read = StoredCheckedLowerings(store, "engine").lowered("key", refused)
    assert read == lowering
    assert read.assumed_effect_laws == lowering.assumed_effect_laws
    assert read.assumed_effect_interchanges == lowering.assumed_effect_interchanges
