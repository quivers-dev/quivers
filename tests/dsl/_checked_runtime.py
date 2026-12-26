"""A program compiled to run its checked computation, the native steps' oracle."""

from __future__ import annotations

from unittest.mock import patch

from quivers.dsl import loads
from quivers.dsl.compiler import programs
from quivers.effects.checked_program import CheckedProgram


def checked_program(source: str) -> CheckedProgram:
    """Compile a module's exported program to its checked computation.

    The compiler sends a program there when its body needs a checked tensor
    operation. This states that it does, whatever the body writes, so the
    result can be held against the program's native steps.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    CheckedProgram
        The program, which runs its checked computation.
    """
    with patch.object(programs, "_uses_checked_tensors", return_value=True):
        program = loads(source).morphism
    assert isinstance(program, CheckedProgram)
    return program
