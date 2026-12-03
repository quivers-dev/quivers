"""The lexical surface emits back to source that parses to the same tree."""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.dsl.emit import EmitError, module_to_source
from quivers.dsl.lexical import expand_lexical

from tests.dsl.lexical._grammars import coordination_grammar
from tests.dsl.lexical._refinement import AGREE, BASE
from tests.dsl.lexical.test_lexical_rules import GRAMMAR as RAISE


@pytest.mark.parametrize(
    "source",
    [
        coordination_grammar(polymorphic=True),
        BASE + AGREE,
        RAISE.replace("MODE", "chart"),
    ],
    ids=["polymorphic", "refinement", "lexical-rule"],
)
def test_emitting_reaches_a_fixed_point(source: str) -> None:
    once = module_to_source(parse(source))
    assert module_to_source(parse(once)) == once
    assert "∀ X in Conj." in once or "refines CCG" in once or "lexical rule" in once


def test_an_expanded_deduction_is_not_emitted() -> None:
    module = expand_lexical(
        parse(coordination_grammar(polymorphic=True)),
        module_name="t",
        file_path="t.qvr",
    ).module
    with pytest.raises(EmitError, match="is an expanded deduction"):
        module_to_source(module)
