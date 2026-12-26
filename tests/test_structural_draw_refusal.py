"""A program step drawing from a decoder or an encoder is a located compile error.

A decoder's values are terms of its signature and an encoder is a
deterministic map from terms to vectors; neither is a kernel over the
tensor values a program's sites hold.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl import loads, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec

_EXAMPLE = (
    Path(__file__).resolve().parent.parent
    / "docs"
    / "examples"
    / "source"
    / "term_autoencoder"
    / "term_autoencoder.qvr"
)


def _source(step: str) -> str:
    """The example's structural declarations and a program with one step.

    Parameters
    ----------
    step : str
        The program step under test.

    Returns
    -------
    str
        QVR source.
    """
    return (
        _EXAMPLE.read_text()
        + f"""
object Code : FinSet 24
object Values : Real 1

program p : Code -> Values
    let h : Code <- sample Normal(loc=0.0, scale=1.0)
    {step}
    return h
export p
"""
    )


@pytest.mark.parametrize("checked", [False, True], ids=["load", "checked"])
@pytest.mark.parametrize(
    ("step", "message"),
    [
        ("let t <- sample Dec(h)", "'Dec' is a decoder"),
        ("observe t <- Dec(h)", "'Dec' is a decoder"),
        ("let t <- sample Enc(h)", "'Enc' is an encoder"),
    ],
)
def test_structural_draw_is_a_located_compile_error(
    step: str, message: str, checked: bool
) -> None:
    """Both paths report the specific diagnostic at the authored step."""
    source = _source(step)
    line = next(
        number
        for number, text in enumerate(source.splitlines(), start=1)
        if text.strip() == step
    )
    with pytest.raises(QiecDiagnosticError, match=message) as caught:
        if checked:
            lower_qvr_to_qiec(parse(source), module_name="m", file_path="m.qvr")
        else:
            loads(source)
    assert caught.value.code == "qiec-program"
    assert (caught.value.line, caught.value.column) == (line, 4)


def test_a_family_draw_in_the_same_program_compiles() -> None:
    """The refusal is specific to the structural kernel: a family draw compiles."""
    loads(_source("let t <- sample Normal(loc=h, scale=1.0)"))
