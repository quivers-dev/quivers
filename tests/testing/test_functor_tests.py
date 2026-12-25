"""A test in a functor's body runs at each application of the functor.

A law is stated once, over the functor's parameters, and every application
the tested file declares gives it an independent result, named by the
application and located where the test is written.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli import main
from quivers.dsl import load
from quivers.dsl.modules import ModuleError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing import run_module
from quivers.testing.runner import ModuleReport

_LAWS = """\
signature Entails
    family Formula : Type
    define entails(g : Formula, a : Formula) : Bool !{}

module Laws(E : Entails)
    property "reflexivity" [cases=20, seed=1, size=3] forall (a : E.Formula) =
        expect E.entails(a, a)

    test "one is one" =
        expect 1 == 1
"""

_MODELS = """
family Letter : Type
    constructor P : Letter
    constructor Q : Letter

module Equal : Entails
    export family Formula : Type = Letter
    export define entails(g : Formula, a : Formula) : Bool !{} =
        return g == a

module Never : Entails
    export family Formula : Type = Letter
    export define entails(g : Formula, a : Formula) : Bool !{} =
        return false
"""


def _run(tmp_path: Path, source: str, **modules: str) -> ModuleReport:
    """Run a file's tests beside the modules it imports.

    Parameters
    ----------
    tmp_path : Path
        A directory for the files.
    source : str
        The tested file.
    **modules : str
        The source of each other file, by its stem.

    Returns
    -------
    ModuleReport
        The outcome of each test.
    """
    for name, text in {**modules, "main": source}.items():
        (tmp_path / f"{name}.qvr").write_text(text)
    return run_module(tmp_path / "main.qvr", roots=(tmp_path,))


def _outcomes(report: ModuleReport) -> dict[str, str]:
    """The status of each test of a report, by name.

    Parameters
    ----------
    report : ModuleReport
        A report of a file that loaded.

    Returns
    -------
    dict[str, str]
        One status per test, no two of one name.
    """
    assert report.error == ""
    assert len({item.name for item in report.results}) == len(report.results)
    return {item.name: item.status for item in report.results}


def test_each_application_gives_an_independent_result(tmp_path: Path) -> None:
    report = _run(
        tmp_path,
        _LAWS
        + _MODELS
        + "\nmodule EqualLaws = Laws(Equal)\nmodule NeverLaws = Laws(Never)\n",
    )
    assert _outcomes(report) == {
        "EqualLaws: reflexivity": "passed",
        "EqualLaws: one is one": "passed",
        "NeverLaws: reflexivity": "failed",
        "NeverLaws: one is one": "passed",
    }
    passed, failed = report.results[0], report.results[2]
    assert passed.exhaustive and passed.cases == 2
    assert (failed.line, failed.counterexample) == (6, {"a": "P"})


def test_a_functor_no_module_applies_runs_no_test(tmp_path: Path) -> None:
    assert _outcomes(_run(tmp_path, _LAWS + _MODELS)) == {}


def test_a_second_name_of_an_application_runs_nothing_again(tmp_path: Path) -> None:
    source = (
        _LAWS
        + _MODELS
        + "\nmodule First = Laws(Equal)\nmodule Again = First\n"
        + "module Same = Laws(Equal)\n"
    )
    assert _outcomes(_run(tmp_path, source)) == {
        "First: reflexivity": "passed",
        "First: one is one": "passed",
    }


def test_an_application_inside_a_functor_runs_once_per_outermost_application(
    tmp_path: Path,
) -> None:
    source = (
        _LAWS
        + _MODELS
        + "\nmodule Suite(E : Entails)\n    module Inner = Laws(E)\n"
        + '\n    property "closed" forall (a : E.Formula) =\n'
        + "        expect E.entails(a, a) || true\n"
        + "\nmodule EqualSuite = Suite(Equal)\nmodule NeverSuite = Suite(Never)\n"
    )
    assert _outcomes(_run(tmp_path, source)) == {
        "EqualSuite: closed": "passed",
        "EqualSuite.Inner: reflexivity": "passed",
        "EqualSuite.Inner: one is one": "passed",
        "NeverSuite: closed": "passed",
        "NeverSuite.Inner: reflexivity": "failed",
        "NeverSuite.Inner: one is one": "passed",
    }


def test_an_application_inside_a_module_is_named_by_its_path(tmp_path: Path) -> None:
    source = _LAWS + _MODELS + "\nmodule Checks\n    module EqualLaws = Laws(Equal)\n"
    assert set(_outcomes(_run(tmp_path, source))) == {
        "Checks.EqualLaws: reflexivity",
        "Checks.EqualLaws: one is one",
    }


@pytest.mark.parametrize(
    "ascription", [" : Named = Laws(Never)", " = Laws(Never) :> Named"]
)
def test_a_sealed_application_runs_its_tests(tmp_path: Path, ascription: str) -> None:
    source = (
        _LAWS.replace(
            "module Laws(E : Entails)\n",
            "signature Named\n    define size : Int !{}\n\n"
            "module Laws(E : Entails)\n"
            "    export define size : Int !{} =\n        return 1\n\n",
        )
        + _MODELS
        + f"\nmodule Sealed{ascription}\n"
    )
    assert _outcomes(_run(tmp_path, source))["Sealed: reflexivity"] == "failed"


def test_an_imported_functor_is_tested_where_it_is_applied(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The result names the file of the test; a dependency's own applications
    are its own tests."""
    library = _LAWS.replace("signature", "export signature").replace(
        "module Laws", "export module Laws"
    )
    report = _run(
        tmp_path,
        "import lib\n"
        + _MODELS.replace(": Entails", ": lib.Entails")
        + "\nmodule NeverLaws = lib.Laws(Never)\n",
        lib=library + _MODELS + "\nmodule Own = Laws(Equal)\n",
    )
    assert _outcomes(report) == {
        "NeverLaws: reflexivity": "failed",
        "NeverLaws: one is one": "passed",
    }
    (result, _) = report.results
    assert Path(result.file).name == "lib.qvr"
    assert result.line == 6
    arguments = ["test", "--no-cache", "--root", str(tmp_path)]
    assert main([*arguments, str(tmp_path / "main.qvr")]) == 1
    printed = capsys.readouterr().out
    assert f"FAIL  {result.file}:6 property 'NeverLaws: reflexivity'" in printed


def test_an_application_without_generated_values_is_refused_at_it(
    tmp_path: Path,
) -> None:
    source = (
        _LAWS
        + "\nmodule Functions : Entails\n"
        + "    export family Formula : Type = Int -> Int\n"
        + "    export define entails(g : Formula, a : Formula) : Bool !{} =\n"
        + "        return true\n"
        + "\nmodule FunctionLaws = Laws(Functions)\n"
    )
    report = _run(tmp_path, source)
    line = source[: source.index("module FunctionLaws")].count("\n") + 1
    assert f"main.qvr:{line}:0: error[module-application]" in report.error
    assert "ranges over 'a' of type Int -> Int" in report.error
    assert "FunctionLaws gives no values to test" in report.error


def test_an_inner_application_is_refused_at_the_outermost(tmp_path: Path) -> None:
    source = (
        _LAWS
        + "\nmodule Suite(E : Entails)\n    module Inner = Laws(E)\n"
        + "\nmodule Functions : Entails\n"
        + "    export family Formula : Type = Int -> Int\n"
        + "    export define entails(g : Formula, a : Formula) : Bool !{} =\n"
        + "        return true\n"
        + "\nmodule FunctionSuite = Suite(Functions)\n"
    )
    line = source[: source.index("module FunctionSuite")].count("\n") + 1
    error = _run(tmp_path, source).error
    assert f"main.qvr:{line}:0: error[module-application]" in error
    assert "FunctionSuite.Inner gives no values to test" in error


@pytest.mark.parametrize(
    ("written", "unknown", "message"),
    [
        ("(a : E.Formula)", "(a : E.Missing)", "exports no 'Missing'"),
        ("(a : E.Formula)", "(a : E.entails)", "unknown or unsaturated type"),
        ("E.entails(a, a)", "E.missing(a, a)", "exports no 'missing'"),
    ],
)
def test_a_functors_test_is_checked_against_its_parameters_signatures(
    tmp_path: Path, written: str, unknown: str, message: str
) -> None:
    """The refusal needs no application."""
    path = tmp_path / "main.qvr"
    path.write_text(_LAWS)
    load(path)
    path.write_text(_LAWS.replace(written, unknown))
    with pytest.raises((ModuleError, QiecDiagnosticError)) as refused:
        load(path)
    assert message in str(refused.value)
    line = 7 if "missing" in unknown else 6
    assert f":{line}:" in str(refused.value)


def test_a_functors_test_calls_a_computation_with_module_parameters(
    tmp_path: Path,
) -> None:
    """Each application's test runs the computation's instance at its own
    argument."""
    source = (
        _LAWS.replace(
            "module Laws(E : Entails)\n",
            "define related(module F : Entails, a : F.Formula) : Bool !{} =\n"
            "    F.entails(a, a)\n\nmodule Laws(E : Entails)\n",
        ).replace("expect E.entails(a, a)", "expect related(E, a)")
        + _MODELS
        + "\nmodule EqualLaws = Laws(Equal)\nmodule NeverLaws = Laws(Never)\n"
    )
    outcomes = _outcomes(_run(tmp_path, source))
    assert outcomes["EqualLaws: reflexivity"] == "passed"
    assert outcomes["NeverLaws: reflexivity"] == "failed"


def test_an_importer_of_a_tested_file_gains_no_computation(tmp_path: Path) -> None:
    """Only the tested file's own applications are tested, so importing a
    file that states laws adds nothing to the importer's program."""
    library = _LAWS.replace("signature", "export signature") + _MODELS
    applied = library + "\nmodule Own = Laws(Equal)\n"
    names: list[set[str]] = []
    for text in (applied, applied.replace("expect E.entails(a, a)", "expect true")):
        (tmp_path / "lib.qvr").write_text(text)
        (tmp_path / "main.qvr").write_text(
            "import lib\ndefine one() : Int !{} =\n    return 1\n"
        )
        module = load(tmp_path / "main.qvr").qiec
        assert module is not None
        names.append({item.name for item in module.computations})
    assert names[0] == names[1]
