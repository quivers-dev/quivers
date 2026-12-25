"""A grafted runtime's definitions are emitted in the order its file has them.

A parsed schema keeps its vertices in no order of their own. A sequence read
off one changes the emitted text from one process to the next, though the
program it writes is the same.
"""

from __future__ import annotations

import ast

import pytest

from quivers.dsl import parse
from quivers.transpile import transpile
from quivers.transpile._runtime_sources import python_runtime_source
from quivers.transpile.renderers import pymc as pymc_renderer

_SELECTED = """\
object R : Real 1

program p(c : Bool) : R -> R
    let m = select(c, 1.0, 2.0)
    observe y <- Normal(loc=m, scale=1.0)
    return y

export p
"""

_DRAWN = """\
object R : Real 1

program p(l : Real) : R -> Bool
    let z <- sample Bernoulli(logits=l)
    return z

export p
"""


def _defined(source: str | bytes) -> list[str]:
    """The functions a Python source defines at its top level, in order.

    Parameters
    ----------
    source : str | bytes
        The source.

    Returns
    -------
    list[str]
        Their names.
    """
    return [
        item.name
        for item in ast.parse(source).body
        if isinstance(item, ast.FunctionDef)
    ]


@pytest.mark.parametrize("source", [_SELECTED, _DRAWN], ids=["some", "all"])
def test_pymc_defines_its_helpers_in_file_order(source: str) -> None:
    written = _defined(python_runtime_source(pymc_renderer._RUNTIME_PYMC_PATH))
    emitted = [
        name
        for name in _defined(transpile(parse(source), target="pymc"))
        if name in written
    ]
    assert len(emitted) > 5
    assert emitted == [name for name in written if name in emitted]
