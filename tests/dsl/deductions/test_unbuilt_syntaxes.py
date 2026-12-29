"""A syntax that does not build is refused as its own declaration is.

A deduction whose items hold data reads every syntax of its module, before
the syntaxes are elaborated. The refusal of a sort's unknown option has one
error type, code, place and text, whether the syntax has equations
that rewrite and whether a deduction reads it first. So does each other
refusal of a syntax's sorts and constructors, which keeps the code that
names its condition.
"""

from pathlib import Path

import pytest

from quivers.cli.check import check_file
from quivers.dsl import loads, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_tooling import analyze_module

PLAIN = """syntax Trees
    sorts
        Tree : object
    constructors
        Empty : Tree
        Join : Tree, Tree -> Tree
"""

SYNTAXES = {
    "no-equations": PLAIN,
    "rewriting": PLAIN
    + """    equations [strategy=nodewise]
        left : Join(Empty, A) ~> A
""",
}

DEDUCTION = """
object Domain : FinSet 1

deduction G : Domain -> Domain [start=done]
    atoms need, done
    rule finish : need |- done
"""

SURROUNDINGS = {
    "alone": "",
    "described-deduction": DEDUCTION,
    "composed-deduction": """
object Domain : FinSet 1

deduction signature Core
    atoms need, done
    rule finish : need |- done

deduction G : Domain -> Domain [start=done]
    extends Core
""",
}

MESSAGE = (
    "syntax 'Trees': sort 'Tree': unknown option 'color' valid options: "
    "['dim', 'type', 'vocab']"
)

REFUSED = {
    "duplicate-sort": (
        "        Tree : object\n",
        "        Tree : object\n        Tree : object\n",
        ("qiec-duplicate", 4, 8),
        "syntax 'Trees': duplicate sort 'Tree'",
    ),
    "unknown-codomain": (
        "Empty : Tree\n",
        "Empty : Shrub\n",
        ("qiec-unbound", 5, 8),
        "syntax 'Trees': constructor 'Empty' has unknown codomain sort 'Shrub'",
    ),
    "vocabulary-of-an-object-sort": (
        "Tree : object\n",
        'Tree : object [vocab=["a"]]\n',
        ("qiec-kind", 3, 8),
        "syntax 'Trees': vocab clause is only valid on `data` sorts; sort 'Tree' "
        "has kind 'object'",
    ),
    "vocabulary-of-another-type": (
        "Tree : object\n",
        'Tree : object\n        Name : data [type=Int, vocab=["a"]]\n',
        ("qiec-value", 4, 31),
        "syntax 'Trees': sort 'Name' states type=Int, but its vocabulary entry "
        "'a' is no Int",
    ),
}
"""Text of a syntax, what replaces it, and the refusal's code, place and message."""


def _colored(syntax: str) -> str:
    """A syntax whose sort states an option no sort has.

    Parameters
    ----------
    syntax : str
        The syntax.

    Returns
    -------
    str
        The syntax with the option.
    """
    return syntax.replace("Tree : object\n", 'Tree : object [color="red"]\n')


@pytest.fixture(params=list(SYNTAXES.values()), ids=list(SYNTAXES))
def syntax(request: pytest.FixtureRequest) -> str:
    """A syntax without equations, and one with an equation that rewrites.

    Parameters
    ----------
    request : pytest.FixtureRequest
        The request, whose parameter is the syntax.

    Returns
    -------
    str
        The syntax.
    """
    return request.param


@pytest.fixture(params=list(SURROUNDINGS.values()), ids=list(SURROUNDINGS))
def surroundings(request: pytest.FixtureRequest) -> str:
    """What the module declares after the syntax.

    Parameters
    ----------
    request : pytest.FixtureRequest
        The request, whose parameter is the text.

    Returns
    -------
    str
        The declarations.
    """
    return request.param


def test_an_unknown_sort_option_has_one_refusal(syntax: str, surroundings: str) -> None:
    """Refuse the option alike whatever reads the syntax first.

    Parameters
    ----------
    syntax : str
        The syntax.
    surroundings : str
        The declarations after it.
    """
    assert loads(syntax + surroundings).qiec is not None
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(_colored(syntax) + surroundings)
    refusal = caught.value
    assert (refusal.code, refusal.file, refusal.line, refusal.column) == (
        "compile",
        "<source>",
        3,
        23,
    )
    assert refusal.message == MESSAGE


@pytest.mark.parametrize(
    ("text", "replacement", "place", "message"),
    list(REFUSED.values()),
    ids=list(REFUSED),
)
def test_each_refusal_of_a_syntax_keeps_its_code(
    text: str,
    replacement: str,
    place: tuple[str, int, int],
    message: str,
    syntax: str,
    surroundings: str,
) -> None:
    """Refuse a sort or a constructor alike whatever reads the syntax first.

    Parameters
    ----------
    text : str
        The text of the syntax that is replaced.
    replacement : str
        What replaces it.
    place : tuple[str, int, int]
        The refusal's code, line and column.
    message : str
        The refusal's message.
    syntax : str
        The syntax.
    surroundings : str
        The declarations after it.
    """
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(syntax.replace(text, replacement) + surroundings)
    refusal = caught.value
    assert (refusal.code, refusal.line, refusal.column) == place
    assert refusal.message == message


def test_a_check_reports_the_refusal_under_its_code(
    syntax: str, surroundings: str, tmp_path: Path
) -> None:
    """Report the refusal once, at the sort, from ``qvr check``.

    Parameters
    ----------
    syntax : str
        The syntax.
    surroundings : str
        The declarations after it.
    tmp_path : Path
        A directory for the module.
    """
    path = tmp_path / "trees.qvr"
    path.write_text(_colored(syntax) + surroundings)
    errors = [item for item in check_file(path) if item.severity == "error"]
    assert [(item.code, item.line, item.col, item.message) for item in errors] == [
        ("compile", 3, 23, MESSAGE)
    ]


def test_an_analysis_without_a_deduction_returns_the_refusal(syntax: str) -> None:
    """Return the refusal of a syntax no deduction reads as a diagnostic.

    Parameters
    ----------
    syntax : str
        The syntax.
    """
    analysis = analyze_module(parse(_colored(syntax)), module_name="trees")
    assert [
        (item.code, item.line, item.col, item.message)
        for item in analysis.qiec_diagnostics
    ] == [("compile", 3, 23, MESSAGE)]
    assert analysis.qiec_module is None


def test_an_imported_syntax_is_refused_in_its_file(surroundings: str) -> None:
    """Locate the refusal in the module that declares the syntax.

    Parameters
    ----------
    surroundings : str
        What the importing module declares.
    """
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(
            "import trees as T\n" + surroundings,
            modules={"trees": "export " + _colored(PLAIN)},
        )
    refusal = caught.value
    assert (refusal.code, refusal.line, refusal.column) == ("compile", 3, 23)
    assert "trees" in refusal.file
