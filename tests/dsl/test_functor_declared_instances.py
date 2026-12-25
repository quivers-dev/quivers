"""A module's declared instance is its functors' programs' own, in every importer.

A module that declares `instance score : Score` makes that instance the one
its programs perform: those written at its top level, and those of the
functors, nested modules and functor applications written inside it. A
functor body that handles `score` handles that declaration, and so do its
programs, wherever the module is imported. Each entry point (`load`,
`loads`, `qvr check` and `qvr test`) accepts an importer of such a module,
and an application in the importer weighs the program's observations.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from quivers.cli import main
from quivers.dsl import loads
from quivers.dsl.loading import load
from quivers.testing import run_module

_PLATE = """import std.weights as weights

instance score : Score

object Trial : FinSet 1

object Values : Real 1

export signature LawSig
    define law(rate : Real) : Sampleable[Real] !{}

export module Plate(Law : LawSig)
    program draws[Clock : Nat](rate : Real, time : Real[Fin Clock]) : Clock -> Values
        let law <- Law.law(rate)
        observe time : Clock <- law
        return time
    export draws
    export define run[Clock : Nat](rate : Real, time : Real[Fin Clock]) : Real[Fin Clock] * LogWeight !{} =
        handle score with weights.weigh in
            draws[Clock](rate, time)

export module Rate : LawSig
    export define law(rate : Real) : Sampleable[Real] !{} =
        return Exponential(rate=rate)

export define one() : Real !{} =
    return 1.0
"""

# The log density of Exponential(2) at 0.5 and at 1.0.
_EXPECTED = 2.0 * math.log(2.0) - 3.0

_USE = f"""import lexi.plate as P

module Mine = P.Plate(P.Rate)

define weighed() : Bool !{{}} =
    let run <- Mine.run[2](2.0, [0.5, 1.0])
    return abs(weight_value(run[1]) - ({_EXPECTED!r})) <= 1e-12

test "an importer applies the functor and weighs its draws" [numbers=float64] =
    expect weighed()

test "an importer calls an unrelated computation" =
    expect P.one() == 1.0 exactly
"""


def _project(tmp_path: Path, plate: str = _PLATE, use: str = _USE) -> Path:
    package = tmp_path / "lexi"
    package.mkdir()
    (package / "plate.qvr").write_text(plate)
    (package / "use.qvr").write_text(use)
    return package / "use.qvr"


def test_an_importer_loads_from_files(tmp_path: Path) -> None:
    load(_project(tmp_path), roots=(tmp_path,))


def test_an_importer_loads_from_text() -> None:
    loads(_USE, modules={"lexi.plate": _PLATE})


def test_qvr_check_accepts_the_importer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _project(tmp_path)
    assert main(["check", str(module), "--root", str(tmp_path)]) == 0
    assert capsys.readouterr().out == f"OK {module}\n"


def test_the_importer_weighs_the_declared_instance(tmp_path: Path) -> None:
    """The functor's handler and its program address one instance."""
    report = run_module(_project(tmp_path), roots=(tmp_path,))
    assert not report.error, report.error
    assert {result.name: result.status for result in report.results} == {
        "an importer applies the functor and weighs its draws": "passed",
        "an importer calls an unrelated computation": "passed",
    }


def test_an_importer_declaring_its_own_score_keeps_both(tmp_path: Path) -> None:
    """The importer's instance is its own; the functor's programs keep theirs."""
    use = _USE.replace(
        "import lexi.plate as P\n", "import lexi.plate as P\n\ninstance score : Score\n"
    )
    report = run_module(_project(tmp_path, use=use), roots=(tmp_path,))
    assert not report.error, report.error
    assert all(result.status == "passed" for result in report.results)


def test_a_functor_never_applied_in_its_module_is_importable(tmp_path: Path) -> None:
    """The functor is checked generically in the importer as in its module."""
    use = 'import lexi.plate as P\n\ntest "one" =\n    expect P.one() == 1.0 exactly\n'
    module = _project(tmp_path, use=use)
    load(module, roots=(tmp_path,))
    assert main(["check", str(module), "--root", str(tmp_path)]) == 0


def test_a_module_without_a_declaration_shares_the_builtin(tmp_path: Path) -> None:
    """Control: with no declared instance the functor handles the built-in one."""
    plate = _PLATE.replace("instance score : Score\n\n", "")
    report = run_module(_project(tmp_path, plate=plate), roots=(tmp_path,))
    assert not report.error, report.error
    assert all(result.status == "passed" for result in report.results)


def test_a_parent_package_module_does_not_lend_its_instance(tmp_path: Path) -> None:
    """`lexi` encloses `lexi.plate` by path only, so its `score` is not read.

    The functor of `lexi.plate`, which declares no instance, handles the
    built-in `score`; its program performs the built-in one too, though a
    module `lexi` the importer also imports declares its own.
    """
    plate = _PLATE.replace("instance score : Score\n\n", "")
    module = _project(tmp_path, plate=plate)
    (tmp_path / "lexi.qvr").write_text(
        "instance score : Score\n\nexport define two() : Real !{} =\n    return 2.0\n"
    )
    use = _USE.replace(
        "import lexi.plate as P\n", "import lexi.plate as P\nimport lexi as L\n"
    )
    module.write_text(use)
    report = run_module(module, roots=(tmp_path,))
    assert not report.error, report.error
    assert all(result.status == "passed" for result in report.results)


def test_a_functor_declaring_its_own_instance_keeps_it_when_applied(
    tmp_path: Path,
) -> None:
    """An application's program reads the functor's own declaration.

    The instance is declared in the functor's body and nowhere else, so the
    application's program finds it only by reading the functor it is an
    application of.
    """
    plate = _PLATE.replace("instance score : Score\n\n", "").replace(
        "export module Plate(Law : LawSig)\n",
        "export module Plate(Law : LawSig)\n    instance score : Score\n",
    )
    report = run_module(_project(tmp_path, plate=plate), roots=(tmp_path,))
    assert not report.error, report.error
    assert all(result.status == "passed" for result in report.results)


_SEALED = """instance score : Score

object Row : FinSet 4

object Values : Real 1

signature Drawing
    program draw(scale : Real) : Row -> Values [effects = [Sample]] returns Real

export module Model : Drawing
    export program draw(scale : Real) : Row -> Values
        let z <- sample Normal(loc=0.0, scale=scale)
        return z
"""


def test_a_program_of_a_sealed_module_reads_its_instance() -> None:
    """A sealing's display writes `:>`, which separates no local name."""
    loads(_SEALED)


def test_an_importer_of_a_sealed_module_reads_its_instance() -> None:
    use = 'import lexi.sealed as S\n\ntest "one" =\n    expect 1.0 == 1.0 exactly\n'
    loads(use, modules={"lexi.sealed": _SEALED})
