"""Transpile targets spell module-qualified and generated names as identifiers.

A program that imports a computation from another module renders on every
target that renders the same program written in one file, with the
imported declaration spelled ``lib__arith___shift`` (``.`` as ``__``,
``:`` as ``___``) and never with its flat-program punctuation; a target
that refuses the one-file program refuses the split one with the same
kinds. The spelling is injective, so an authored name that contains those
underscore runs is escaped and renders as a distinct identifier.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl import parse
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.qiec.names import source_name, target_identifier
from quivers.transpile import UnsupportedConstruct, available_targets, transpile

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "transpile"
    / "fixtures"
    / "steps"
    / "call_step.qvr"
)
SHIFT = "define shift(x : Real, k : Real) : Real !{} =\n    return x + k\n\n"


def _split() -> tuple[object, object]:
    single_source = FIXTURE.read_text(encoding="utf-8")
    assert SHIFT in single_source
    root = single_source.replace(SHIFT, "").replace(
        "object Obs : FinSet 4\n", "import lib.arith (shift)\n\nobject Obs : FinSet 4\n"
    )
    library = "export " + SHIFT
    flat = interpret_source(root, loader=MappingLoader({"lib.arith": library}))
    return parse(single_source), flat.module


def _render(module, target: str) -> tuple[str, tuple[str, ...]]:
    try:
        return transpile(module, target=target).decode("utf-8"), ()
    except UnsupportedConstruct as error:
        return "", tuple(sorted(error.kinds))


@pytest.mark.parametrize("target", available_targets())
def test_an_imported_computation_renders_under_its_spelled_name(target: str) -> None:
    single, split = _split()
    single_text, single_refusal = _render(single, target)
    split_text, split_refusal = _render(split, target)
    assert (
        split_refusal
        == tuple(kind.replace("shift", "lib__arith___shift") for kind in single_refusal)
        or split_refusal == single_refusal
    )
    if single_refusal:
        return
    assert "lib__arith___shift" in split_text
    assert "lib.arith:shift" not in split_text
    assert "lib.arith" not in split_text
    assert "shift" in single_text


def test_names_the_separators_once_conflated_render_as_distinct_identifiers() -> None:
    clash = interpret_source(
        "import lib.arith (shift)\n\n"
        "define lib__arith___shift(x : Real) : Real !{} =\n"
        "    return x\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- shift(x, 1.0)\n"
        "    let z <- lib__arith___shift(y)\n"
        "    return z\n",
        loader=MappingLoader({"lib.arith": "export " + SHIFT}),
    )
    authored = target_identifier("lib__arith___shift")
    assert authored == "lib_____uu_____arith_____uuu_____shift"
    for target in ("numpyro", "pyro", "webppl"):
        text = transpile(clash.module, target=target).decode("utf-8")
        assert "lib__arith___shift" in text
        assert authored in text
        assert source_name(authored) == "lib__arith___shift"
        assert source_name("lib__arith___shift") == "lib.arith:shift"
