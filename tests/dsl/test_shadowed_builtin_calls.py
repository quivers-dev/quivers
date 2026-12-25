"""A computation named like a builtin shadows it in its module.

A call written where a value is that names such a computation is refused
with the shadowing named: the computation, where it is declared, and the
two remedies. A computation whose name is no builtin keeps the refusal
that asks for its result to be bound. Both are pinned under ``qvr check``
and ``loads``, at the call's location.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.check import check_file
from quivers.dsl import loads
from quivers.dsl.modules.errors import ModuleError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_SHADOWING = """\
signature Scalars
    family Scalar : Type
    define solve[C : Nat](covariance : Scalar[Fin C, Fin C], lead : Scalar[Fin C]) : Scalar[Fin C] !{}

module RealScalars : Scalars
    export family Scalar : Type = Real
    export define solve[C : Nat](covariance : Real[Fin C, Fin C], lead : Real[Fin C]) : Real[Fin C] !{} =
        return solve(covariance, lead)
"""


def _shadowed(module: str) -> str:
    """The refusal of the shadowing call, in a module of a name.

    Parameters
    ----------
    module : str
        The module's name.

    Returns
    -------
    str
        The message.
    """
    return (
        f"'solve' here names the computation '{module}.RealScalars.solve', "
        "declared at line 7, which shadows the builtin 'solve' in its module; "
        "rename the computation to call the builtin, or, to call the "
        "computation, bind its result with "
        f"`let x <- {module}.RealScalars.solve(...)` before using it as a value"
    )


_PLAIN = """\
define offset(x : Real) : Real !{} =
    return x + 1.0

define twice(x : Real) : Real !{} =
    return 2.0 * offset(x)
"""


def _messages(path: Path) -> list[str]:
    """Each error ``qvr check`` reports, located.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    list[str]
        ``line:col: message`` for each error.
    """
    return [
        f"{item.line}:{item.col}: {item.message}"
        for item in check_file(path)
        if item.severity == "error"
    ]


def test_a_call_of_a_computation_that_shadows_a_builtin_names_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / "shadowing.qvr"
    path.write_text(_SHADOWING, encoding="utf-8")
    (message,) = _messages(path)
    assert message.startswith("8:15: ")
    assert _shadowed("shadowing") in message
    with pytest.raises((ModuleError, QiecDiagnosticError)) as refused:
        loads(_SHADOWING)
    assert "<source>:8:15:" in str(refused.value)
    assert _shadowed("main") in str(refused.value)


def test_a_call_of_a_computation_named_like_no_builtin_keeps_its_refusal(
    tmp_path: Path,
) -> None:
    path = tmp_path / "plain.qvr"
    path.write_text(_PLAIN, encoding="utf-8")
    (message,) = _messages(path)
    assert message.startswith("5:17: ")
    assert message.endswith(
        "'offset' is a computation; bind its result with `let x <- offset(...)` "
        "before using it as a value"
    )
    assert "shadows" not in message
