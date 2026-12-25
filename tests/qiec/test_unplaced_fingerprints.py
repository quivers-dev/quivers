"""A fingerprint says what a value is, not where its source was written."""

from __future__ import annotations

import re

import pytest

from tests.qiec._encoding_digest import encoding_digest
from quivers.dsl import Compiler, parse
from quivers.qiec import QiecModule, dumps, loads
from quivers.qiec.serialization import fingerprint
from tests.qiec.content_digests import content_digest

SOURCE = """object Item : FinSet 3
morphism mean : Item -> Real 1 ~ Normal

effect Ask
    ask : Real

instance asking : Ask

define plain(x : Real) : Real !{} =
    return x + 1.0

define asks(x : Real) : Real !{asking} =
    let a <- perform asking.ask()
    return a + x
"""


def _module(text: str) -> QiecModule:
    """Check a program.

    Parameters
    ----------
    text : str
        The program.

    Returns
    -------
    QiecModule
        Its checked module.
    """
    module = Compiler(parse(text)).qiec_module
    assert module is not None
    return module


def _moved(text: str) -> str:
    """Write a program three lines lower and indented twice as far.

    Parameters
    ----------
    text : str
        The program.

    Returns
    -------
    str
        The same program at other lines and columns.
    """
    return "# one\n# two\n\n" + re.sub(r"(?m)^( +)", r"\1\1", text)


def test_a_moved_program_keeps_its_fingerprint() -> None:
    first, second = _module(SOURCE), _module(_moved(SOURCE))
    assert dumps(first) != dumps(second)
    assert fingerprint(first) == fingerprint(second) == content_digest(first)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("x + 1.0", "x + 2.0"),
        ("FinSet 3", "FinSet 4"),
        ("a + x", "x + a"),
        ("define plain", "define plainer"),
    ],
)
def test_a_changed_program_changes_its_fingerprint(old: str, new: str) -> None:
    assert SOURCE.count(old) == 1
    changed = _module(SOURCE.replace(old, new))
    assert fingerprint(changed) != fingerprint(_module(SOURCE))


def test_the_wire_form_keeps_positions() -> None:
    module = _module(SOURCE)
    assert loads(dumps(module)) == module
    assert any(item.origin.line for item in module.computations)


def test_a_value_without_positions_is_its_canonical_encoding() -> None:
    value = ("tag", 1, (2.5, None))
    assert fingerprint(value) == encoding_digest(value)
