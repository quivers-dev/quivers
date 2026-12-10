"""An example's options mean the same in each of its three written forms.

An example is written as an ``example`` declaration, as a doc-comment block
``#! example "title" [options]:``, or as a literate fence
```` ```qvr example [options] ````. The two shorthand forms pass the option
block verbatim into the declaration they spell, so every option the
declaration accepts, and every refusal of one, is the same through each.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from quivers.cli.doc import doc_markdown
from quivers.testing.runner import TestResult, run_module

DEFINE = """define half(x : Real) : Real !{} =
    return x / 2.0
"""

# each case: the option block, the expectation, and the status and number
# domain the runner reports for it
CASES: dict[str, tuple[str, str, str, str]] = {
    "no options": ("", "expect half(1.0) == 0.5 exactly", "passed", "exact"),
    "exact numbers": (
        "[numbers=exact]",
        "expect half(1.0) == 0.5 exactly",
        "passed",
        "exact",
    ),
    "float64 numbers": (
        "[numbers=float64]",
        "expect half(1.0) == 0.5 within 1e-12",
        "passed",
        "float64",
    ),
    "float32 numbers": (
        "[numbers=float32]",
        "expect half(1.0) == 0.5 within 1e-6",
        "passed",
        "float32",
    ),
    "integer options": (
        "[seed=7, fuel=1000, cases=5, size=3, limit=4, shrinks=2]",
        "expect half(1.0) == 0.5 exactly",
        "passed",
        "exact",
    ),
    "a failing expectation": (
        "[numbers=float64]",
        "expect half(1.0) == 0.75 within 1e-12",
        "failed",
        "float64",
    ),
    "exactly under float64": (
        "[numbers=float64]",
        "expect half(1.0) == 0.5 exactly",
        "error",
        "exact",
    ),
    "within under exact numbers": (
        "[numbers=exact]",
        "expect half(1.0) == 0.5 within 1e-12",
        "error",
        "exact",
    ),
    "an unknown number domain": (
        "[numbers=decimal]",
        "expect half(1.0) == 0.5",
        "error",
        "exact",
    ),
    "an unknown option": (
        "[colour=3]",
        "expect half(1.0) == 0.5",
        "error",
        "exact",
    ),
    "a negative seed": (
        "[seed=-1]",
        "expect half(1.0) == 0.5",
        "error",
        "exact",
    ),
}


def _declaration(options: str, step: str) -> str:
    """A module whose example is a declaration.

    Parameters
    ----------
    options : str
        The option block, or empty.
    step : str
        The example's one step.

    Returns
    -------
    str
        The module.
    """
    head = 'example "halving"' + (f" {options}" if options else "")
    return f"{DEFINE}\n{head} =\n    {step}\n"


def _doc_comment(options: str, step: str) -> str:
    """A module whose example is written in a doc comment.

    Parameters
    ----------
    options : str
        The option block, or empty.
    step : str
        The example's one step.

    Returns
    -------
    str
        The module.
    """
    head = '#! example "halving"' + (f" {options}" if options else "") + ":"
    return f"{head}\n#!     {step}\n{DEFINE}"


def _literate(options: str, step: str) -> str:
    """A literate module whose example is a fence.

    Parameters
    ----------
    options : str
        The option block, or empty.
    step : str
        The example's one step.

    Returns
    -------
    str
        The document.
    """
    info = "qvr example" + (f" {options}" if options else "")
    return f"Halving.\n\n```qvr\n{DEFINE}```\n\n```{info}\n{step}\n```\n"


FORMS = {
    "declaration": ("decl.qvr", _declaration),
    "doc comment": ("doc.qvr", _doc_comment),
    "literate fence": ("lit.qvr.md", _literate),
}


def _outcome(result: TestResult) -> tuple[str, str, str]:
    """What a result says, apart from where its example is written.

    Parameters
    ----------
    result : TestResult
        One example's result.

    Returns
    -------
    tuple[str, str, str]
        Its status, its number domain, and its message with line numbers
        removed, since each form writes the example on different lines.
    """
    return (
        result.status,
        result.numbers,
        re.sub(r"\bline \d+(, col(umn)? \d+)?:? ?", "", result.message),
    )


@pytest.mark.parametrize("case", list(CASES))
def test_each_form_of_an_example_reads_its_options_alike(
    case: str, tmp_path: Path
) -> None:
    """The three forms report one status, number domain and message.

    Parameters
    ----------
    case : str
        The key of the option block and expectation in ``CASES``.
    tmp_path : Path
        The directory each form's module is written to.
    """
    options, step, status, numbers = CASES[case]
    outcomes: dict[str, tuple[str, str, str]] = {}
    for form, (name, write) in FORMS.items():
        path = tmp_path / name
        path.write_text(write(options, step), encoding="utf-8")
        report = run_module(path)
        assert report.error == "", (form, report.error)
        examples = [r for r in report.results if r.kind == "example"]
        assert len(examples) == 1, (form, report.results)
        outcomes[form] = _outcome(examples[0])
    assert outcomes["declaration"][:2] == (status, numbers), outcomes
    assert outcomes["doc comment"] == outcomes["declaration"], outcomes
    assert outcomes["literate fence"] == outcomes["declaration"], outcomes


def test_qvr_doc_writes_a_doc_comment_example_as_a_fence_with_its_options() -> None:
    """``qvr doc`` turns a doc-comment example into a fence that keeps its options."""
    lines = doc_markdown(
        (
            "Halves a number.",
            'example "halving" [numbers=float64]:',
            "    expect half(1.0) == 0.5 within 1e-12",
        )
    )
    fence = lines.index("```qvr example [numbers=float64]")
    assert lines[fence + 1 : fence + 3] == [
        "expect half(1.0) == 0.5 within 1e-12",
        "```",
    ]
