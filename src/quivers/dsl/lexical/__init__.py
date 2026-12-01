"""Lexicon expansion: category sets, polymorphic entries, lexical rules, refinements.

A deduction may declare regular sets of categories (``categories``), the
semantic type of each category (``semantics``), templates for families of
entries, polymorphic entries whose categories quantify over category sets
(``∀ X in Conj. ...``), lexical rules, atoms with features, and a base it
refines. `expand_lexical` rewrites every such deduction into an ordinary
one before any engine reads it, so the reference machine, the compiled
runtime, and every transpile target see only atoms, rules, and monomorphic
entries; meanings synthesized by meta computations are checked by the
deduction's typing judgment, and a refinement is checked to restrict its
base and given its forgetful map.

* `quivers.dsl.lexical.terms`: categories and meanings as first-order terms.
* `quivers.dsl.lexical.categories`: category sets.
* `quivers.dsl.lexical.universe`: the categories a grammar attests.
* `quivers.dsl.lexical.semantics`: semantic types and the typing check.
* `quivers.dsl.lexical.synthesis`: meanings synthesized by meta computations.
* `quivers.dsl.lexical.entries`: templates and polymorphic entries.
* `quivers.dsl.lexical.lexical_rules`: lexical rules.
* `quivers.dsl.lexical.lazy`: lazy instantiation by rule specialization.
* `quivers.dsl.lexical.features`: atoms with features.
* `quivers.dsl.lexical.refinement`: refinements and their forgetful maps.
* `quivers.dsl.lexical.expand`: the expansion of a module.
"""

from quivers.dsl.lexical.errors import LexicalError
from quivers.dsl.lexical.expand import (
    LexicalExpansion,
    expand_lexical,
    uses_lexical_surface,
)
from quivers.dsl.lexical.refinement import Derivation, Refinement

__all__ = [
    "Derivation",
    "LexicalError",
    "LexicalExpansion",
    "Refinement",
    "expand_lexical",
    "uses_lexical_surface",
]
