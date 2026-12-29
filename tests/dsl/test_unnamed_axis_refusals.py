"""A draw whose parameters have axes nothing names is told how to name them."""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_NORMAL = "Normal(loc=u, scale=s)"
_RESTRICT = f"Restrict(base={_NORMAL}, low=-9.0, high=9.0)"


def _source(draw: str, u: str, s: str, objects: str = "") -> str:
    """Write a program with one draw at the inputs ``u`` and ``s``.

    Parameters
    ----------
    draw : str
        The draw step.
    u, s : str
        The types of the inputs.
    objects : str
        Declarations besides those of ``A``, ``B`` and ``C``.

    Returns
    -------
    str
        The source.
    """
    return f"""object A : FinSet 4
object B : FinSet 3
object C : FinSet 2
{objects}
export program m(u : {u}, s : {s}) : A -> Real 1
    {draw}
    return v
"""


def _refusal(source: str) -> str:
    """Read the message a source is refused with.

    Parameters
    ----------
    source : str
        The source.

    Returns
    -------
    str
        The whole message.
    """
    with pytest.raises(QiecDiagnosticError) as failure:
        loads(source)
    return str(failure.value)


@pytest.mark.parametrize(
    ("draw", "u", "s", "message", "clause"),
    [
        (
            f"let v <- sample {_NORMAL}",
            "Real[Fin A, Fin B]",
            "Real[Fin B]",
            "[qiec-program] Normal draw of 'v' reads parameters over axes of 4 x 3 "
            "and 3 entries, and has no clause that names the draw's axes; write "
            "`[over=[A, B]]`",
            "[over=[A, B]]",
        ),
        (
            f"let v : A <- sample {_NORMAL}",
            "Real[Fin B]",
            "Real",
            "[qiec-distribution] parameter 'loc' of 'Normal' has axes of 3 entries, "
            "and the draw is over a plate of 4; name the axes of 3 entries with "
            "`[over=B]`",
            "[over=B]",
        ),
        (
            f"observe v : A <- {_NORMAL}",
            "Real[Fin A, Fin B, Fin C]",
            "Real[Fin C]",
            "[qiec-distribution] parameter 'loc' of 'Normal' has axes of 4 x 3 x 2 "
            "entries, and the draw is over a plate of 4; name the axes of 3 x 2 "
            "entries with `[over=[B, C]]`",
            "[over=[B, C]]",
        ),
    ],
)
def test_a_missing_clause_is_written_out(
    draw: str, u: str, s: str, message: str, clause: str
) -> None:
    """The draw compiles once it has the clause its refusal gives."""
    assert _refusal(_source(draw, u, s)) == f"<source>:6:4: {message}"
    loads(_source(f"{draw} {clause}", u, s))


def test_an_extent_two_objects_have_is_described() -> None:
    """The refusal gives no name where the extent does not fix one."""
    source = _source(
        f"let v : A <- sample {_NORMAL}", "Real[Fin B]", "Real", "object D : FinSet 3"
    )
    assert _refusal(source) == (
        "<source>:6:4: [qiec-distribution] parameter 'loc' of 'Normal' has axes of 3 "
        "entries, and the draw is over a plate of 4; name the axes of 3 entries with "
        "an `over` clause that names axes of 3 entries"
    )


def test_parameters_no_clause_fits_are_refused_without_one() -> None:
    """Two parameters over unrelated axes have no draw to share."""
    source = _source(f"let v <- sample {_NORMAL}", "Real[Fin A]", "Real[Fin B]")
    assert _refusal(source) == (
        "<source>:6:4: [qiec-program] Normal draw of 'v' reads parameters over axes "
        "of 4 and 3 entries, and has no clause that names the draw's axes; no clause "
        "fits both, since a parameter's axes are the last of the draw's"
    )


@pytest.mark.parametrize("clause", ["", " [over=B]"])
def test_an_axis_inside_a_nested_law_needs_independent(clause: str) -> None:
    """The refusal gives the wrapper that lets the law keep its own axes."""
    axes = ("Real[Fin A, Fin B]", "Real[Fin B]")
    assert _refusal(_source(f"let v : A <- sample {_RESTRICT}{clause}", *axes)) == (
        "<source>:6:4: [qiec-distribution] parameter 'loc' of 'Normal' has axes of "
        "4 x 3 entries, and the law it is inside is read at each element of a plate "
        "of 4; to draw the law over axes of its own, write it as the base of "
        "`Independent`"
    )
    wrapped = f"Independent(base={_RESTRICT}, reinterpreted_batch_ndims=1)"
    loads(_source(f"let v : A <- sample {wrapped}{clause}", *axes))
