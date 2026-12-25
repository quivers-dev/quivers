"""Check source-only effect claims along the public target preparation path."""

import pytest

from quivers.dsl import parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.transpile import _entry, transpile
from tests.qiec.test_handler_interchange import _AUTHORED, _LEGACY_LAW, _source


_PROGRAM = """
object Obs : FinSet 4

object Values : Real 1

program public_model : Obs -> Values
    let x <- sample Normal(loc=0.0, scale=1.0)
    return x

export public_model
"""


def _program_and_claims():
    definitions, law = _LEGACY_LAW.split("effect_law", 1)
    return _source() + definitions + _PROGRAM, "effect_law" + law + _AUTHORED


def test_public_pyro_checks_authored_effect_claims_and_emits_the_same_program():
    program, claims = _program_and_claims()
    plain = transpile(parse(program), target="pyro")
    checked = transpile(parse(program + claims), target="pyro")
    assert checked == plain
    assert b"def model" in checked and b"def qiec_cells_lr" in checked
    assert b"read_after_write" not in checked and b"independent_cells" not in checked


@pytest.mark.parametrize(
    ("old", "new", "code", "diagnostic"),
    [
        (
            "handlers=[state]",
            "handlers=[unowned]",
            "qiec-effect-law",
            "names unknown handler `unowned`",
        ),
        (
            "cells_lr, cells_rl",
            "cells_lr, unowned",
            "qiec-effect-interchange",
            "names unknown wrapper `unowned`",
        ),
    ],
)
def test_public_target_checks_nominal_claim_ownership_before_emitting(
    old, new, code, diagnostic, monkeypatch
):
    program, claims = _program_and_claims()

    def unexpected(*_args, **_kwargs):
        pytest.fail("invalid authored claim reached the renderer")

    monkeypatch.setattr(_entry, "_emit_target", unexpected)
    with pytest.raises(QiecDiagnosticError, match=diagnostic) as caught:
        transpile(parse(program + claims.replace(old, new, 1)), target="pyro")
    assert caught.value.code == code
