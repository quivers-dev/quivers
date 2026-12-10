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
base and given its forgetful map. A deduction with a lazily instantiated
entry or a lexical rule in chart mode also gets an agenda plan
(`quivers.dsl.ast_nodes.plans`), which the agenda engine runs in its place
and reads back as the deduction before its items leave the engine.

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

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers.dsl.lexical.categories import CategorySets, binder_sets, empty_sets
    from quivers.dsl.lexical.entries import (
        ENTRY_OPTIONS,
        Instance,
        Schema,
        family_of_entry,
        family_of_instance,
        instances,
        schemas,
        synthesis_calls,
    )
    from quivers.dsl.lexical.errors import LexicalError
    from quivers.dsl.lexical.expand import (
        LexicalExpansion,
        expand_lexical,
        uses_lexical_surface,
    )
    from quivers.dsl.lexical.features import (
        Features,
        featured_name,
        instantiate_rules,
        read_features,
    )
    from quivers.dsl.lexical.lazy import (
        OPERATION_OPTIONS,
        Specialization,
        placeholder,
        specialize,
    )
    from quivers.dsl.lexical.lexical_rules import (
        LEVEL,
        LIFT,
        MODES,
        ReadRule,
        WRAPPER,
        chart_atoms,
        chart_depth,
        chart_lexicon,
        chart_rules,
        compile_lexical_rules,
        family_of_rule,
        level,
        level_rule,
        share_weights,
        wrap,
        wrapped,
    )
    from quivers.dsl.lexical.refinement import (
        Derivation,
        Refinement,
        check_restriction,
        inherit,
        transport_guard,
        transport_weight,
    )
    from quivers.dsl.lexical.semantics import SemanticTypes, judgment_systems, to_syntax
    from quivers.dsl.lexical.synthesis import SynthesisCall, synthesize
    from quivers.dsl.lexical.terms import (
        Node,
        Term,
        Variable,
        apply,
        atom,
        depth,
        from_meaning,
        from_object,
        match,
        rename,
        render,
        substitute,
        to_meaning,
        to_object,
        unify,
        variables_of,
    )
    from quivers.dsl.lexical.universe import (
        CategoryRule,
        SPAN_HEAD,
        attested_categories,
        category_of,
        category_rule,
        subterms,
    )

__all__ = [
    "CategoryRule",
    "CategorySets",
    "Derivation",
    "ENTRY_OPTIONS",
    "Features",
    "Instance",
    "LEVEL",
    "LIFT",
    "LexicalError",
    "LexicalExpansion",
    "MODES",
    "Node",
    "ReadRule",
    "Refinement",
    "SPAN_HEAD",
    "Schema",
    "SynthesisCall",
    "Term",
    "Variable",
    "WRAPPER",
    "apply",
    "atom",
    "attested_categories",
    "binder_sets",
    "category_of",
    "category_rule",
    "chart_atoms",
    "chart_depth",
    "chart_lexicon",
    "chart_rules",
    "check_restriction",
    "compile_lexical_rules",
    "depth",
    "empty_sets",
    "expand_lexical",
    "family_of_entry",
    "family_of_instance",
    "family_of_rule",
    "featured_name",
    "from_meaning",
    "from_object",
    "inherit",
    "level",
    "level_rule",
    "transport_guard",
    "transport_weight",
    "instances",
    "instantiate_rules",
    "match",
    "OPERATION_OPTIONS",
    "Specialization",
    "placeholder",
    "read_features",
    "rename",
    "render",
    "schemas",
    "specialize",
    "share_weights",
    "substitute",
    "subterms",
    "synthesis_calls",
    "synthesize",
    "to_meaning",
    "to_object",
    "SemanticTypes",
    "judgment_systems",
    "to_syntax",
    "unify",
    "uses_lexical_surface",
    "variables_of",
    "wrap",
    "wrapped",
]

__getattr__, __dir__ = lazy_package(__name__)
