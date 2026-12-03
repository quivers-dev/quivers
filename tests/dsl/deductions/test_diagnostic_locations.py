"""Where diagnostics and laws of composed deductions are reported.

A deduction composed across modules is elaborated in the flat program that
holds every module of the graph, so its generated declarations sit at flat
lines. Every diagnostic names the file and line of the declaration it
concerns: a refusal of an imported signature's own fold names the
signature's file and line, and a refusal of the extending deduction's fold
names the deduction's. A generated law is a test of the module declaring
the extension, titled with the names people write (``grammar.Categorial``,
never a flat ``grammar:Categorial`` or the family's sort instantiation).
"""

from __future__ import annotations

from pathlib import Path

from quivers.cli.check import CheckDiagnostic, check_file
from quivers.testing.runner import ModuleReport, run_module

LIBRARY = """\
export family Category : Type deriving (Eq)
    constructor Atom : String -> Category
    constructor Over : Category * Category -> Category

meta define core_quote : Morph !{} =
    let s = MorphClause("Categorial.S", ValueCall("Atom", SeqCons(ValueString("S"), SeqNil)))
    let fwd = MorphClause("Categorial.Fwd", ValueCall("Over", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil))))
    let span = MorphClause("Categorial.span", ValueVar("arg2"))
    return Morph(SeqCons(s, SeqCons(fwd, SeqCons(span, SeqNil))))

export deduction signature Categorial deriving (Quote[Category via core_quote])
    atoms S, Fwd, span
    rule forward : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)

object Token : FinSet 4

meta define library_quote : Morph !{} =
    let it = MorphClause("Library.it", ValueCall("Atom", SeqCons(ValueString("it"), SeqNil)))
    return Morph(SeqCons(it, SeqNil))

deduction Library : Token -> Token [start=S, depth=2] deriving (Quote[Category via library_quote])
    extends Categorial
    atoms it
    lexicon
        "it" : S = it
"""

ROOT = """\
import grammar as C

object Word : FinSet 4

deduction G : Word -> Word [start=S, depth=3] deriving (Quote[C.Category via words_quote])
    extends C.Categorial
    atoms NP, kim
    lexicon
        "Kim" : NP = kim
        "sees" : Fwd(S, NP) = kim

meta define words_quote : Morph !{} =
    let np = MorphClause("G.NP", ValueCall("grammar:Atom", SeqCons(ValueString("NP"), SeqNil)))
    let kim = MorphClause("G.kim", ValueCall("grammar:Atom", SeqCons(ValueString("kim"), SeqNil)))
    return Morph(SeqCons(np, SeqCons(kim, SeqNil)))

test "trivial" =
    expect 1 == 1
"""

LAW = "quote of grammar.Categorial.Item is natural along its inclusion into G.Item"
LIBRARY_LAW = (
    "quote of Categorial.Item is natural along its inclusion into Library.Item"
)


def _line(source: str, text: str) -> int:
    """The one-based line of the first line of ``source`` starting with ``text``."""
    return next(
        index
        for index, line in enumerate(source.splitlines(), start=1)
        if line.startswith(text)
    )


def _write(directory: Path, library: str, root: str) -> tuple[Path, Path]:
    """The library and the root module, as files of one directory."""
    library_path = directory / "grammar.qvr"
    root_path = directory / "root.qvr"
    library_path.write_text(library)
    root_path.write_text(root)
    return library_path, root_path


def _deriving(diagnostics: list[CheckDiagnostic]) -> list[CheckDiagnostic]:
    """The diagnostics refusing a derived class."""
    return [item for item in diagnostics if item.code == "qiec-deriving"]


def _failed(report: ModuleReport) -> str:
    """The failure of a module that did not load."""
    assert report.error is not None
    return report.error


def test_a_refusal_of_the_extension_names_its_file_and_line(tmp_path: Path) -> None:
    root = ROOT.replace(" deriving (Quote[C.Category via words_quote])", "")
    _, root_path = _write(tmp_path, LIBRARY, root)
    line = _line(root, "deduction G")
    error = _failed(run_module(root_path))
    assert f"{root_path}:{line}:" in error
    assert "has no algebra for constructor G.NP, which deduction G introduces" in error
    (diagnostic,) = _deriving(check_file(root_path))
    assert (diagnostic.file, diagnostic.line) == (str(root_path), line)


def test_a_refusal_of_an_imported_core_names_its_file_and_line(
    tmp_path: Path,
) -> None:
    # The core's morphism lacks its clause for Fwd; the extension gives one,
    # so only the core's own fold is refused.
    library = LIBRARY.replace(
        "SeqCons(s, SeqCons(fwd, SeqCons(span, SeqNil)))",
        "SeqCons(s, SeqCons(span, SeqNil))",
    ).replace(
        "    return Morph(SeqCons(it, SeqNil))",
        '    let fwd = MorphClause("Library.Fwd", ValueCall("Atom", SeqCons(ValueString("Fwd"), SeqNil)))\n'
        "    return Morph(SeqCons(it, SeqCons(fwd, SeqNil)))",
    )
    root = ROOT.replace(
        "    return Morph(SeqCons(np, SeqCons(kim, SeqNil)))",
        '    let fwd = MorphClause("G.Fwd", ValueCall("grammar:Atom", SeqCons(ValueString("Fwd"), SeqNil)))\n'
        "    return Morph(SeqCons(np, SeqCons(kim, SeqCons(fwd, SeqNil))))",
    )
    library_path, root_path = _write(tmp_path, library, root)
    line = _line(library, "export deduction signature Categorial")
    error = _failed(run_module(root_path))
    assert f"{library_path}:{line}:" in error
    assert (
        "the fold Quote[grammar.Category] over grammar.Categorial.Item has no "
        "algebra for constructor grammar.Categorial.Fwd, which deduction "
        "signature grammar.Categorial introduces"
    ) in error
    assert "at_" not in error
    (diagnostic,) = _deriving(check_file(root_path))
    assert (diagnostic.file, diagnostic.line) == (str(library_path), line)


def test_a_composed_program_checks_without_a_cascade(tmp_path: Path) -> None:
    root = ROOT.replace(" deriving (Quote[C.Category via words_quote])", "")
    _, root_path = _write(tmp_path, LIBRARY, root)
    diagnostics = [item for item in check_file(root_path) if item.severity == "error"]
    assert [item.code for item in diagnostics] == ["qiec-deriving"]


def test_laws_are_titled_by_the_names_people_write(tmp_path: Path) -> None:
    library_path, root_path = _write(tmp_path, LIBRARY, ROOT)
    report = run_module(root_path)
    assert not report.error
    outcomes = {result.name: result.status for result in report.results}
    # The library's own deduction's law is a test of the library.
    assert outcomes == {"trivial": "passed", LAW: "passed"}
    library = run_module(library_path)
    assert {result.name: result.status for result in library.results} == {
        LIBRARY_LAW: "passed"
    }
