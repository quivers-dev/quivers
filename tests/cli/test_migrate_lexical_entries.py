"""The lexical surface's identity hop: old forms keep their trees and bytes."""

from __future__ import annotations

import pytest

from tests.cli._migration_support import assert_identity, parse_at

QUANTIFIER_ATOMS = b"""object Term : FinSet 4

deduction Q : Term -> Term [start=S]
    atoms S, NP, forall, exists, span
    rule app : span(I, K, forall), span(K, J, NP) |- span(I, J, S)
    lexicon
        "every" : forall = forall
        "some" : exists = exists
        "dog" : NP = NP
"""
"""Quantifier atoms named ``forall`` and ``exists``, in category and meaning positions."""

OPTION_BLOCKS = b"""object A : FinSet 2
object B : FinSet 3

morphism f : A -> B [learnable]

program p : A -> B [learnable]
    return f

deduction D : A -> B [start=S, depth=2]
    atoms S, NP, span
    rule r : span(I, K, NP), span(K, J, S) |- span(I, J, S)
"""
"""An option block right after an object, in every header that admits one."""


@pytest.mark.parametrize(
    "source", [QUANTIFIER_ATOMS, OPTION_BLOCKS], ids=["quantifier-atoms", "options"]
)
def test_released_forms_keep_their_trees_and_bytes(source: bytes) -> None:
    assert_identity(source)


def test_the_new_surface_does_not_parse_at_the_released_revision() -> None:
    polymorphic = b"""object Term : FinSet 4

deduction Q : Term -> Term [start=S]
    atoms S, Fwd, Bwd, span
    categories Conj = S
    lexicon
        "and" : \xe2\x88\x80 X in Conj. Fwd(Bwd(X, X), X) = and
"""
    with pytest.raises(Exception, match="(?i)error|recover"):
        parse_at("v0.72.0", polymorphic)
    parse_at("HEAD", polymorphic)
