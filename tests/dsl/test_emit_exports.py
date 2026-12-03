"""The emitter writes an exported name so that it reparses as a name."""

from __future__ import annotations

from quivers.dsl import parse
from quivers.dsl._grammar_introspection import DECLARATION_KEYWORDS
from quivers.dsl.emit import module_to_source


def test_a_name_spelled_like_a_declaration_keyword_is_parenthesized() -> None:
    assert {"encoder", "decoder", "program", "deduction"} <= DECLARATION_KEYWORDS
    source = "export (encoder)\nexport (decoder)\nexport vae\n"
    emitted = module_to_source(parse(source))
    assert "export (encoder)" in emitted
    assert "export (decoder)" in emitted
    assert "export vae" in emitted
    assert module_to_source(parse(emitted)) == emitted


def test_words_read_as_names_after_export_stay_bare() -> None:
    assert "judgment" not in DECLARATION_KEYWORDS
    emitted = module_to_source(parse("export judgment\n"))
    assert "export judgment" in emitted
    assert "(judgment)" not in emitted
