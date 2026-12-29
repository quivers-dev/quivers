"""Parser for the quivers DSL.

The lexer/parser pipeline is delegated to panproto after overriding its `qvr`
protocol with Quivers' packaged current grammar. The public `parse` entry
point consumes `.qvr` source bytes and returns a `Module` of didactic models.

This package's submodules group the walker logic by topic:

* `._registry` for the panproto registry singleton, ``ParseError``,
  and the ``_Tree`` view that every walker reads from.
* `._helpers` for the low-level helpers ``_required_text``,
  ``_required_field`` and ``_field_text``.
* `.options` for the ``[k=v, ...]`` option-block walkers.
* `.expressions` for type / space / morphism-expression / let-arith walkers.
* `.program_steps` for program-block step walkers and ``_walk_draw_arg``.
* `.rule_patterns` for the premises and conclusions of rules.
* `.statements` for the top-level ``_walk_statement`` dispatcher and
  every per-declaration walker (object, morphism, deduction,
  contraction, signature, encoder, decoder, loss, ...).
* `.core` for the public `parse` / `parse_file` entry points, the
  whole-tree syntax validation that rejects ERROR and missing nodes, and
  the refusal of binders spelled as the reserved let words
  ``RESERVED_LET_WORDS``.

Every public name is re-exported here so ``from quivers.dsl.parser
import X`` keeps working unchanged.
"""

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers.dsl.parser.core import (
        RESERVED_LET_WORDS,
        file_names,
        parse,
        parse_file,
        parse_tree,
        walk_tree,
        walk_statements,
    )
    from quivers.dsl.parser._registry import NameUse, NameView, ParseError, ParseTree
    from quivers.dsl.parser.names import (
        VALUE_METHODS,
        local_name_view,
        split_member_path,
        split_request_target,
        value_members,
    )
    from quivers.dsl.parser.scopes import (
        INSTANCE_REFERENCE_POSITIONS,
        BINDER_POSITIONS,
        CALLEE_REFERENCE_POSITIONS,
        CLOSED_KINDS,
        CONSTRUCTOR_KINDS,
        DECLARATION_POSITIONS,
        Declared,
        ExportedName,
        FileNames,
        ImportedName,
        LABEL_POSITIONS,
        MODULE_POSITIONS,
        ModuleHole,
        ModuleImport,
        ModuleLink,
        ModuleOpen,
        OTHER_REFERENCE_POSITIONS,
        Occurrence,
        Position,
        REFERENCE_POSITIONS,
        Role,
        SEQUENTIAL_SCOPES,
        SiteShare,
        TREE_SCOPES,
        TYPE_REFERENCE_POSITIONS,
        VALUE_DECLARATION_KINDS,
        WHOLE_SCOPES,
        WRAPPER_KINDS,
        admits_kinds,
        analyze_names,
        declared_constructors,
        top_level_statements,
        MODULE_PARAMETER_KINDS,
        REGION_BODY_FIELDS,
        REGION_KINDS,
        Region,
        RegionParameter,
    )
    from quivers.dsl.parser.linking import (
        LINKING_WALKERS,
        PREAMBLE_KINDS,
        walk_hole,
        walk_link,
        walk_share,
    )
    from quivers.dsl.parser.module_language import (
        MODULE_LANGUAGE_KINDS,
        BodyWalker,
        walk_module_expr,
        walk_module_language_statement,
        walk_signature_expr,
    )
    from quivers.dsl.parser.axes import (
        walk_fin_type,
        walk_reduction,
        walk_tabulation,
        walk_tensor_type,
    )
    from quivers.dsl.parser.lexical import (
        LexicalBody,
        walk_lexical_body,
        walk_polymorphic_category,
    )
    from quivers.dsl.parser.deduction_modules import (
        DeductionBody,
        walk_deduction_body,
        walk_deduction_signature_decl,
        walk_lexicon_decl,
    )
    from quivers.dsl.parser.rule_patterns import walk_rule_pattern
    from quivers.dsl.parser.notation import (
        NOTATION_STATEMENT_KINDS,
        walk_notation_items,
        walk_notation_statement,
        walk_quotation,
        walk_quotation_pattern,
    )
    from quivers.dsl.parser.object_terms import (
        walk_judgment_decl,
        walk_object_term,
        walk_syntax_equations,
    )
    from quivers.dsl.parser.imports import walk_import, walk_open
    from quivers.dsl.parser.experiments import (
        EXPERIMENT_KIND,
        literal_json,
        string_content,
        walk_experiment_decl,
    )
    from quivers.dsl.parser.semirings import walk_deduction_semiring, walk_semiring_decl
    from quivers.dsl.parser.theories import (
        THEORY_WALKERS,
        walk_model_decl,
        walk_theory_decl,
        walk_theory_expression,
        walk_view_decl,
    )

__all__ = [
    "walk_import",
    "walk_open",
    "BINDER_POSITIONS",
    "CALLEE_REFERENCE_POSITIONS",
    "CLOSED_KINDS",
    "CONSTRUCTOR_KINDS",
    "DECLARATION_POSITIONS",
    "INSTANCE_REFERENCE_POSITIONS",
    "Declared",
    "ExportedName",
    "FileNames",
    "ImportedName",
    "LABEL_POSITIONS",
    "LexicalBody",
    "MODULE_POSITIONS",
    "ModuleImport",
    "ModuleOpen",
    "NameUse",
    "NameView",
    "OTHER_REFERENCE_POSITIONS",
    "Occurrence",
    "ParseError",
    "ParseTree",
    "Position",
    "REFERENCE_POSITIONS",
    "RESERVED_LET_WORDS",
    "Role",
    "SEQUENTIAL_SCOPES",
    "TREE_SCOPES",
    "TYPE_REFERENCE_POSITIONS",
    "VALUE_DECLARATION_KINDS",
    "VALUE_METHODS",
    "WHOLE_SCOPES",
    "WRAPPER_KINDS",
    "admits_kinds",
    "analyze_names",
    "declared_constructors",
    "file_names",
    "local_name_view",
    "parse",
    "parse_file",
    "parse_tree",
    "split_member_path",
    "split_request_target",
    "value_members",
    "top_level_statements",
    "walk_deduction_semiring",
    "walk_lexical_body",
    "walk_polymorphic_category",
    "walk_semiring_decl",
    "walk_tree",
    "walk_statements",
    "MODULE_PARAMETER_KINDS",
    "REGION_BODY_FIELDS",
    "REGION_KINDS",
    "Region",
    "RegionParameter",
    "EXPERIMENT_KIND",
    "literal_json",
    "string_content",
    "walk_experiment_decl",
]
__all__ += [
    "LINKING_WALKERS",
    "ModuleHole",
    "ModuleLink",
    "PREAMBLE_KINDS",
    "SiteShare",
    "walk_hole",
    "walk_link",
    "walk_share",
    "walk_fin_type",
    "walk_reduction",
    "walk_tabulation",
    "walk_tensor_type",
    "MODULE_LANGUAGE_KINDS",
    "BodyWalker",
    "walk_module_expr",
    "walk_module_language_statement",
    "walk_signature_expr",
    "NOTATION_STATEMENT_KINDS",
    "walk_notation_items",
    "walk_notation_statement",
    "walk_quotation",
    "walk_quotation_pattern",
    "walk_judgment_decl",
    "walk_object_term",
    "walk_syntax_equations",
    "THEORY_WALKERS",
    "walk_model_decl",
    "walk_theory_decl",
    "walk_theory_expression",
    "walk_view_decl",
]
__all__ += [
    "DeductionBody",
    "walk_deduction_body",
    "walk_deduction_signature_decl",
    "walk_lexicon_decl",
    "walk_rule_pattern",
]

__getattr__, __dir__ = lazy_package(__name__)
