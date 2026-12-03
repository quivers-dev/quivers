"""Every target renders the string hash and order primitives or refuses them.

Derived ``Hash`` and ``Ord`` instances at ``String`` fields call the
primitives ``string_hash`` (32-bit FNV-1a of the UTF-8 bytes, top bit
cleared) and ``string_compare`` (the order of UTF-8 bytes). Targets with a
QIEC runtime look both up in their runtime's primitive table; the graph
languages and Stan refuse the computation by a declared capability.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import quivers.transpile as transpile_package
from quivers.dsl.parser import parse
from quivers.qiec.primitives import string_hash_value
from quivers.transpile import transpile
from quivers.transpile._api import UnsupportedConstruct

SOURCE = """
object Val : Real 1

define code(x : Real) : Real !{} =
    let s = "ab"
    return x + real(string_hash(s) % 7 + string_compare(s, "b"))

program p : Val -> Val
    let mu <- sample Normal(loc=0.0, scale=1.0)
    let out <- code(mu)
    score s = out
    return mu

export p
"""

RUNTIMES = Path(transpile_package.__file__).resolve().parent

RENDERING = ("pyro", "numpyro", "pymc", "edward2", "turing", "gen", "webppl", "church")

REFUSING = {
    "stan": "Stan has no string literal in expression position",
    "jags": "BUGS / JAGS have no native string literal in the model body",
    "bugs": "BUGS / JAGS have no native string literal in the model body",
}


@pytest.mark.parametrize("target", RENDERING)
def test_targets_with_a_qiec_runtime_render_the_primitives(target: str) -> None:
    rendered = transpile(parse(SOURCE), target=target).decode()
    assert "string_hash" in rendered
    assert "string_compare" in rendered


@pytest.mark.parametrize("target", sorted(REFUSING))
def test_other_targets_refuse_by_capability(target: str) -> None:
    with pytest.raises(UnsupportedConstruct, match=REFUSING[target]):
        transpile(parse(SOURCE), target=target)


@pytest.mark.parametrize(
    ("runtime", "entries"),
    [
        (
            "runtime_qiec.py",
            (
                '"string_hash": _qvr_qiec_string_hash',
                '"string_compare": _qvr_qiec_string_compare',
            ),
        ),
        (
            "runtime_qiec.js",
            ("string_hash: function(a)", "string_compare: function(a, b)"),
        ),
        (
            "runtime_qiec.jl",
            (
                '"string_hash" => _qvr_qiec_string_hash',
                '"string_compare" => _qvr_qiec_string_compare',
            ),
        ),
        (
            "runtime_qiec.scm",
            (
                '(cons "string_hash" _qvr-qiec-string-hash)',
                '(cons "string_compare" _qvr-qiec-string-compare)',
            ),
        ),
    ],
)
def test_each_runtime_tables_both_primitives(
    runtime: str, entries: tuple[str, ...]
) -> None:
    source = (RUNTIMES / runtime).read_text()
    for entry in entries:
        assert entry in source


def test_the_python_runtime_agrees_with_the_reference_machine() -> None:
    source = (RUNTIMES / "runtime_qiec.py").read_text()
    helpers = re.search(
        r"def _qvr_qiec_string_hash\(text\):.*?return \(a > b\) - \(a < b\)\n",
        source,
        re.DOTALL,
    )
    assert helpers is not None
    namespace: dict[str, object] = {}
    exec(helpers.group(0), namespace)
    for text in ("", "a", "ab", "the dog", "héllo", "語"):
        assert namespace["_qvr_qiec_string_hash"](text) == string_hash_value(text)
    assert namespace["_qvr_qiec_string_compare"]("a", "b") == -1
    assert namespace["_qvr_qiec_string_compare"]("é", "z") == 1
    assert string_hash_value("") == 0x811C9DC5 & 0x7FFFFFFF
