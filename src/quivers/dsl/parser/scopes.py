"""Name occurrences of a parsed QVR file and the scopes that bind them.

Every identifier token of a parse tree sits in one grammar position, a
pair of its parent's node kind and the field holding it. The position
decides what the token is:

* a **declaration** of a module-level name (``define f``, the constructors
  of a family, the sorts of a signature);
* a **binder** of a local name (a program step's variable, a computation's
  parameter, a pattern variable);
* a **reference** to a name in scope;
* a **label**, which names nothing in any scope (an option key, a named
  argument, an effect operation in a handler clause, the input label a
  binding of an ``apply`` step, a program draw, or a call names);
* a **module** position of an ``import`` or ``open``.

A pun ``[W]`` in the bracket block of an ``apply`` step, a draw from a
program, or a call is both: its token is the input label ``W`` of what
the step runs and a reference to the name ``W`` of the program it is
written in. It is recorded as a reference marked `Occurrence.pun`, so a
rename of the referenced name keeps the label by writing ``W = new``.

A reference resolves to the innermost binder of its first segment in
scope, and otherwise to the module scope: the module's own declarations
and what its imports bring in. `analyze_names` walks a tree once and
records every occurrence with whether a local binder covers it, the
declarations, the imports and opens, and the names exported by name.
Name resolution of the module graph (`quivers.dsl.modules`) and the parse
walkers both read this record. The initial analysis uses the file alone,
and the module graph can refine it with the constructors in scope.

A deduction's body (its atoms, rules, and lexicon) is its own language of
categories and pattern variables, so every token inside it is a label of
the deduction.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Literal

import didactic.api as dx

from quivers.dsl.parser._registry import ParseError, _Tree
from quivers.dsl.parser._test_kinds import TEST_KINDS

type Role = Literal["declaration", "binder", "reference", "label", "module"]
"""What an identifier token is, by its grammar position."""

type Position = Literal["morphism", "value", "request", "module", "pattern", "other"]
"""How trailing segments of a dotted reference are read.

In a ``morphism`` position (a morphism expression) segments after a value
are postfix forms; in a ``value`` position (a pure expression) they are
method calls or projections; in a ``request`` position (``perform``) the
last segment is the operation; in a ``module`` position (a module
expression) the entire name may name a module; a ``pattern`` position is a
label of a deduction's terms outside its patterns; anywhere else a dotted
name is a qualified reference.
"""

# ---------------------------------------------------------------------------
# grammar positions
# ---------------------------------------------------------------------------

DECLARATION_POSITIONS: dict[tuple[str, str], str] = {
    ("notation_decl", "name"): "notation",
    ("category_decl", "names"): "category",
    ("object_decl", "names"): "object",
    ("morphism_decl", "names"): "morphism",
    ("define_decl", "name"): "define",
    ("computation_decl", "name"): "computation",
    ("distribution_decl", "name"): "distribution",
    ("bijector_decl", "name"): "bijector",
    ("typed_hole_decl", "name"): "computation",
    ("score_binding_decl", "name"): "computation",
    ("program_decl", "name"): "program",
    ("deduction_decl", "name"): "deduction",
    ("deduction_signature_decl", "name"): "deduction_signature",
    ("lexicon_decl", "name"): "lexicon",
    ("syntax_decl", "name"): "syntax",
    ("constructor_decl", "name"): "constructor",
    ("encoder_decl", "name"): "encoder",
    ("decoder_decl", "name"): "decoder",
    ("loss_decl", "name"): "loss",
    ("contraction_decl", "name"): "contraction",
    ("bundle_decl", "name"): "bundle",
    ("rule_decl", "name"): "rule",
    ("schema_decl", "name"): "schema",
    ("composition_decl", "name"): "composition",
    ("index_decl", "name"): "index",
    ("index_map_decl", "name"): "index_map",
    ("qiec_index_constructor", "name"): "index_constructor",
    ("indexed_family_decl", "name"): "family",
    ("qiec_constructor_decl", "name"): "constructor",
    ("effect_decl", "name"): "effect",
    ("effect_instance_decl", "name"): "instance",
    ("handler_decl", "name"): "handler",
    ("interpretation_decl", "name"): "computation",
    ("relation_decl", "name"): "relation",
    ("relation_spec", "name"): "relation",
    ("relation_compose_decl", "name"): "relation",
    ("relation_transform_decl", "name"): "relation",
    ("string_graph_decl", "name"): "string_graph",
    ("scoped_operation_decl", "name"): "scoped_operation",
    ("effect_law_decl", "name"): "effect_law",
    ("judgment_decl", "name"): "judgment",
    ("pattern_synonym_decl", "name"): "pattern",
    ("record_decl", "name"): "record",
    ("signature_decl", "name"): "signature",
    ("alphabet_spec", "name"): "object",
    ("family_spec", "name"): "family",
    ("computation_spec", "name"): "computation",
    ("deduction_spec", "name"): "deduction",
    ("program_spec", "name"): "program",
    ("distribution_spec", "name"): "distribution",
    ("module_spec", "name"): "module",
    ("module_decl", "name"): "module",
    ("theory_decl", "name"): "theory",
    ("view_decl", "name"): "view",
    ("model_decl", "name"): "model",
    ("semiring_decl", "name"): "semiring",
}
"""Positions declaring a module-level name, mapped to the declaration kind."""

CONSTRUCTOR_KINDS: frozenset[str] = frozenset({"constructor", "index_constructor"})
"""The kinds of a constructor: of a family or a syntax, whose applications
are values, and of an index sort, whose applications are static terms that
the arguments of a type may hold."""

VALUE_DECLARATION_KINDS: frozenset[str] = frozenset(
    {"morphism", "define", "contraction", "program", "object", "category"}
)
"""Declaration kinds whose values support member access: a morphism takes
postfix forms, so ``f.dagger`` is the dagger of ``f``. Every other
declaration's dotted continuation names something it generates or contains
(``G.Item``, ``Vec.Cons``)."""

BINDER_POSITIONS: frozenset[tuple[str, str]] = frozenset(
    {
        # A production's holes bind the names its template uses.
        ("notation_production", "items"),
        ("qiec_value_parameter", "name"),
        ("qiec_type_binder", "name"),
        ("qiec_index_binder", "name"),
        ("qiec_index_map_clause", "parameters"),
        ("qiec_effect_binder", "name"),
        ("qiec_local_binding", "name"),
        ("qiec_case_static_binder", "name"),
        ("qiec_instance_computation", "name"),
        ("qiec_as_pattern", "name"),
        ("qiec_binder_pattern", "binders"),
        ("let_lambda", "param"),
        ("let_factor_binder", "var"),
        ("let_axis_binder", "name"),
        ("program_decl", "params"),
        ("experiment_null", "element"),
        ("program_spec", "params"),
        ("typed_program_param", "name"),
        ("sample_step", "vars"),
        ("observe_step", "vars"),
        ("call_step", "vars"),
        ("let_step", "name"),
        ("score_step", "name"),
        ("report_step", "name"),
        ("marginalize_step", "var"),
        ("var_tuple", "<child>"),
        ("rule_decl", "variables"),
        ("schema_parameter", "names"),
        ("contraction_input", "name"),
        ("composition_rule_entry", "params"),
        ("syntax_decl", "params"),
        ("argument_variable", "name"),
        ("encoder_op_rule", "args"),
        ("encoder_op_rule", "state"),
        ("encoder_op_rule", "prefix"),
        ("encoder_init_rule", "arg"),
        ("encoder_message_rule", "src"),
        ("encoder_message_rule", "tgt"),
        ("encoder_update_rule", "self"),
        ("encoder_update_rule", "msgs"),
        ("decoder_structure", "arg"),
        ("decoder_primitive", "arg"),
        ("decoder_factor", "arg"),
        ("decoder_binder_select", "arg"),
        ("string_graph_variable", "name"),
        ("object_term_abstraction", "names"),
        ("context_entry", "name"),
        ("judgment_argument", "name"),
        ("judgment_rule", "schematic"),
        ("pattern_synonym_decl", "parameters"),
        ("test_binder", "name"),
        ("test_let", "name"),
        ("let_case_branch", "binder"),
        # A polymorphic lexicon entry's category variables, and a lexicon
        # template's meaning parameter.
        ("category_binder", "name"),
        ("deduction_template", "parameter"),
    }
)
"""Positions binding a local name."""

LABEL_POSITIONS: frozenset[tuple[str, str]] = frozenset(
    {
        # A relation body names its own states, schema variables, and
        # symbols; a bare name in a label, an index, or a guard is a schema
        # variable or a symbol of the tape's alphabet, which no module
        # scope binds.
        ("relation_arc_decl", "source"),
        ("relation_arc_decl", "target"),
        ("relation_boundary_decl", "state"),
        ("relation_guard_compare", "left"),
        ("relation_guard_compare", "right"),
        ("relation_guard_member", "element"),
        ("relation_indexed_weight", "indices"),
        ("relation_label", "<child>"),
        ("relation_offset", "base"),
        ("relation_offset", "offset"),
        ("relation_range", "low"),
        ("relation_range", "high"),
        ("relation_vector_domain", "extent"),
        ("relation_call", "arguments"),
        ("relation_product", "left"),
        ("relation_product", "right"),
        ("relation_component", "index"),
        ("relation_component", "vector"),
        ("relation_vector", "elements"),
        ("relation_term_group", "term"),
        # a string graph's fixed word names symbols of its variable's
        # alphabet, which no module scope binds either
        ("string_graph_observation", "symbols"),
        ("relation_schema_binder", "name"),
        ("relation_state", "name"),
        ("relation_state_binder", "name"),
        ("relation_state_ref", "indices"),
        ("relation_state_ref", "name"),
        # A string graph's fixed word names symbols of its variable's
        # alphabet, read against that variable, not module scope.
        ("string_graph_observation", "symbols"),
        # The mapped source sort resolves this constructor.
        ("qiec_index_map_clause", "constructor"),
        # A quotation's tokens are object-language names, read by the
        # notation front end; production names, precedence relations, and
        # `open notation` targets are resolved by it too.
        ("quotation", "<child>"),
        ("quotation_pattern", "<child>"),
        ("notation_group", "<child>"),
        ("notation_block", "<child>"),
        ("notation_production", "name"),
        ("notation_relation", "tighter"),
        ("notation_relation", "looser"),
        ("notation_relation", "same"),
        ("open_notation_decl", "notation"),
        ("option_entry", "key"),
        # An experiment's name, the parameters and sites its clauses give
        # values to, and its inference method name no declaration in scope:
        # they are read against the entry it runs.
        ("experiment_decl", "name"),
        ("experiment_data", "name"),
        # an upstream data clause names an experiment of the same module,
        # which no declaration in scope is
        ("experiment_data", "experiment"),
        ("experiment_fix", "name"),
        # A fixed value is a literal; `true` and `false` lex as identifiers.
        ("experiment_fix", "value"),
        ("experiment_sweep", "name"),
        ("experiment_infer", "method"),
        ("experiment_evidence", "estimator"),
        ("experiment_null", "name"),
        # A typed hole's name names the hole, not anything in scope.
        ("let_hole", "name"),
        ("qiec_type_hole", "name"),
        # A sharing constraint names an item of the signature it refines.
        ("sharing_constraint", "name"),
        ("pragma_entry", "key"),
        ("pragma_entry", "value"),
        ("constructor_kwarg", "key"),
        ("named_draw_arg", "parameter"),
        ("let_named_argument", "name"),
        ("let_postfix", "member"),
        # A reduction's operator names the reduction, not anything in scope.
        ("let_reduction", "operator"),
        ("return_label_entry", "label"),
        ("qiec_record_field_pattern", "label"),
        ("scan_expr", "outputs"),
        ("sample_step", "operation"),
        ("interpretation_clause", "constructor"),
        ("qiec_handler_operation_clause", "operation"),
        ("qiec_operation_decl", "name"),
        ("effect_site_estimator", "name"),
        ("effect_site_estimator", "method"),
        ("enum_set_literal", "elements"),
        ("free_residuated_arg", "op"),
        ("equation_decl", "name"),
        ("law_decl", "name"),
        ("judgment_rule", "name"),
        ("deduction_rule", "name"),
        # A schema's instantiation, its constraints, and its slash spines
        # speak the deduction's private language of rules and parameters.
        ("rule_instantiation", "schema"),
        ("schema_constraint", "parameter"),
        ("schema_constraint", "domain"),
        ("object_spine", "slash"),
        ("object_spine", "argument"),
        ("object_spine", "length"),
        ("object_sequence", "argument"),
        ("object_sequence", "length"),
        ("let_case_branch", "label"),
        ("let_injection", "label"),
        ("let_record_field", "label"),
        ("qiec_row_field", "label"),
        ("deduction_atoms", "atoms"),
        ("deduction_atoms", "sort"),
        ("deduction_item_constructor", "result"),
        ("deduction_former_clause", "constructor"),
        ("deduction_former_clause", "parameters"),
        ("deduction_item_constructor", "name"),
        ("deduction_binders", "binders"),
        # A deduction's category sets, templates, and featured atoms are
        # its private language, as its atoms are.
        ("atom_features", "name"),
        ("atom_feature", "name"),
        ("atom_feature", "set"),
        ("category_binder", "set"),
        ("deduction_category_set", "name"),
        ("deduction_template", "name"),
        # The names a scope binds in a rule's pattern, and the variable that
        # scopes a schematic binder's sort, are the deduction's private
        # language, as its pattern variables are.
        ("object_scope", "names"),
        ("qiec_user_index_sort", "scope"),
        # A signature's sorts and graph kinds are members of the signature
        # (its sort ``S`` is the family ``Sig.S``), named bare inside the
        # signature and inside an encoder or decoder of it.
        ("sort_decl", "name"),
        ("vertex_kind_decl", "name"),
        ("edge_kind_decl", "name"),
        ("edge_kind_decl", "src"),
        ("edge_kind_decl", "tgt"),
        ("sort_decl", "extends"),
        ("constructor_decl", "codomain"),
        ("constructor_argument", "sort"),
        ("argument_variable", "sort"),
        ("encoder_dim", "sort"),
        ("decoder_dim", "sort"),
        ("encoder_init_rule", "kind"),
        ("encoder_message_rule", "edge_kind"),
        ("encoder_update_rule", "vertex_kind"),
        ("encoder_var_init", "var_sort"),
        ("encoder_var_init", "annot_sort"),
        ("encoder_var_init", "ty"),
        # A theory's sorts, operations, and parameters, a view's mappings,
        # and a model's interpreted symbols are members of the theory,
        # named bare inside it, in the views from it, and in its models.
        ("theory_parameter", "name"),
        ("theory_sort", "name"),
        ("theory_binder", "names"),
        ("theory_binder", "sort"),
        ("theory_operation", "name"),
        ("theory_operation", "inputs"),
        ("theory_operation", "output"),
        ("theory_argument", "parameter"),
        ("theory_rename", "source"),
        ("theory_rename", "target"),
        ("theory_hiding", "names"),
        ("view_mapping", "source"),
        ("view_mapping", "target"),
        ("view_assumption", "equations"),
        ("model_interpretation", "symbol"),
        # A semiring instance names its algebra by the subject of its law
        # claims, and a deduction's semiring parameter is a label of the
        # deduction.
        ("semiring_decl", "algebra"),
        ("deduction_semiring", "name"),
    }
)
"""Positions whose token names nothing in a scope."""

MODULE_POSITIONS: frozenset[tuple[str, str]] = frozenset(
    {
        ("import_decl", "path"),
        ("import_decl", "alias"),
        ("import_list", "names"),
        ("open_decl", "module"),
        # A module parameter is a module name in the scope it opens, like
        # an import alias.
        ("module_parameter", "name"),
        ("qiec_module_parameter", "name"),
        ("qiec_implicit_module_parameter", "name"),
        ("hole_decl", "path"),
        ("link_decl", "hole"),
        ("link_decl", "module"),
    }
)
"""Positions of the module system's own statements."""

REFERENCE_POSITIONS: dict[tuple[str, str], Position] = {
    ("expr_ident", "<child>"): "morphism",
    ("morphism_call", "callee"): "morphism",
    ("let_var", "<child>"): "value",
    ("let_call", "func"): "value",
    ("qiec_effect_request", "target"): "request",
    ("module_path", "name"): "module",
    ("module_application", "functor"): "module",
    # The deduction whose proofs an interpretation folds: a deduction, or a
    # module parameter that stands for one.
    ("interpretation_decl", "deduction"): "module",
}
"""Reference positions whose trailing segments are read as members of a value.
Every reference position not listed is ``other``."""

INSTANCE_REFERENCE_POSITIONS: frozenset[tuple[str, str]] = frozenset(
    {
        ("qiec_handle_computation", "instance"),
        ("experiment_handle", "instance"),
        ("qiec_row_entry", "name"),
        ("qiec_effect_row_literal", "lacks"),
    }
)
"""Reference positions that name an effect instance, as does the head of a
``request`` position. Instances are named apart from the module's other
declarations, so such a position reads a name only as an instance."""

TYPE_REFERENCE_POSITIONS: frozenset[tuple[str, str]] = frozenset(
    {
        ("qiec_type_name", "name"),
        ("qiec_type_application", "constructor"),
        ("constructor_argument", "sort"),
        ("deriving_decl", "family"),
        ("object_atom", "<child>"),
        ("object_effect_apply", "effect"),
        ("object_features", "atom"),
    }
)
"""Reference positions that name a type, or a static term where a type's
argument is written. Types and the constructors of values are named apart, so
such a position reads no value constructor."""

CALLEE_REFERENCE_POSITIONS: frozenset[tuple[str, str]] = frozenset(
    {
        ("family_call_arg", "family"),
        ("let_call", "func"),
        ("morphism_call", "callee"),
        ("morphism_init_family", "family"),
        ("option_call", "func"),
        ("qiec_call_computation", "callee"),
        ("qiec_constructor_pattern", "constructor"),
        ("qiec_constructor_value", "constructor"),
    }
)
"""Reference positions that name what is applied to values. A type is applied
to static arguments alone, so such a position reads no family of types."""

OTHER_REFERENCE_POSITIONS: frozenset[tuple[str, str]] = frozenset(
    {
        ("notation_decl", "syntax"),
        ("notation_production", "template"),
        # An antiquotation refers to a local; in a quotation pattern it
        # binds one (`is_pattern_binder`).
        ("antiquotation", "name"),
        # A bound variable's annotation names an earlier argument's label.
        ("argument_variable", "annotation"),
        ("hole_decl", "signature"),
        ("experiment_program", "entry"),
        ("experiment_handle", "instance"),
        ("share_decl", "site"),
        ("share_decl", "target"),
        ("syntax_decl", "extends"),
        ("bracket_index_arg", "name"),
        ("signature_expr", "base"),
        ("signature_expr", "core"),
        # The alphabet a `with alphabet A = B` constraint names, an ordinary
        # path resolved in module scope.
        ("sharing_constraint", "alphabet"),
        ("deduction_extension", "name"),
        ("deduction_formers", "sort"),
        ("lexicon_reference", "name"),
        ("lexicon_decl", "signature"),
        ("bundle_decl", "rules"),
        ("cap_expr", "object"),
        ("composition_rule_entry", "key"),
        ("constructor_kwarg", "value"),
        ("context_entry", "type"),
        ("context_extension", "context"),
        ("continuous_constructor", "args"),
        ("cup_expr", "object"),
        ("decoder_decl", "sig_args"),
        ("decoder_decl", "signature"),
        ("deriving_class", "morphisms"),
        ("deriving_class", "name"),
        ("deriving_decl", "family"),
        ("discrete_constructor", "cardinality"),
        ("effect_law_owner_decl", "owner"),
        ("encoder_decl", "sig_args"),
        ("encoder_decl", "signature"),
        ("encoder_op_rule", "op"),
        ("equation_decl", "left"),
        ("equation_decl", "right"),
        ("family_call_arg", "args"),
        ("family_call_arg", "family"),
        ("free_monoid_expr", "generators"),
        ("free_residuated_expr", "generators"),
        ("ident_list", "<child>"),
        ("identity_expr", "object"),
        ("interpretation_clause", "operation"),
        ("judgment_rule", "conclusion"),
        ("judgment_rule", "premises"),
        ("judgment_sort", "argument"),
        ("judgment_sort", "name"),
        ("list_arg", "<child>"),
        ("marginalize_step", "morphism"),
        ("method_call", "args"),
        ("morphism_call", "args"),
        ("morphism_init_family", "args"),
        ("morphism_init_family", "family"),
        ("named_draw_arg", "value"),
        ("object_atom", "<child>"),
        ("object_effect_apply", "effect"),
        # In a domain or codomain this is a type at its arguments; in a rule,
        # whose patterns are the deduction's own, an atom at its features.
        ("object_features", "atom"),
        ("object_term_abstraction", "body"),
        ("object_term_application", "arguments"),
        ("object_term_application", "head"),
        ("object_term_instantiation", "arguments"),
        ("object_term_instantiation", "head"),
        ("observe_step", "morphism"),
        ("option_call", "args"),
        ("option_call", "func"),
        ("option_entry", "value"),
        ("option_list", "item"),
        ("option_tuple", "item"),
        ("option_type", "constructor"),
        ("parser_arg", "value"),
        ("qiec_call_computation", "callee"),
        ("qiec_constructor_pattern", "constructor"),
        ("qiec_constructor_value", "constructor"),
        ("qiec_effect_ref", "name"),
        ("qiec_effect_row_literal", "lacks"),
        ("qiec_effect_row_literal", "tail"),
        ("qiec_handle_computation", "instance"),
        ("qiec_handler_application", "name"),
        ("qiec_index_application", "constructor"),
        ("qiec_index_name", "name"),
        ("qiec_index_sort", "signature"),
        ("qiec_name_pattern", "name"),
        ("qiec_record_type", "tail"),
        ("qiec_row_entry", "name"),
        ("qiec_row_predicate", "larger"),
        ("qiec_row_predicate", "left"),
        ("qiec_row_predicate", "result"),
        ("qiec_row_predicate", "right"),
        ("qiec_type_application", "constructor"),
        ("qiec_type_name", "name"),
        ("qiec_user_index_sort", "name"),
        ("qiec_variant_type", "tail"),
        ("qiec_weighted_total", "action"),
        ("qiec_weighted_total", "addition"),
        ("relation_arc_decl", "weight"),
        ("relation_auto_intersection_recipe", "source"),
        ("relation_binary_recipe", "other"),
        ("relation_binary_recipe", "source"),
        ("relation_boundary_decl", "weight"),
        ("relation_compose_decl", "left"),
        ("relation_compose_decl", "right"),
        ("relation_compose_recipe", "left"),
        ("relation_compose_recipe", "right"),
        ("relation_conditioning_recipe", "source"),
        ("relation_instance_recipe", "source"),
        ("relation_join_recipe", "other"),
        ("relation_join_recipe", "source"),
        ("relation_projection_recipe", "source"),
        ("relation_tape_decl", "alphabet"),
        ("relation_decl", "template"),
        ("relation_decl", "actuals"),
        ("relation_vector_domain", "alphabet"),
        ("relation_call", "function"),
        ("relation_guard_member", "set"),
        ("relation_indexed_weight", "name"),
        ("relation_schema_binder", "domain"),
        ("relation_state_binder", "domain"),
        ("relation_unary_recipe", "source"),
        ("return_label_entry", "var"),
        ("sample_step", "morphism"),
        ("scan_expr", "init"),
        ("score_binding_decl", "graph"),
        ("score_binding_decl", "relation"),
        ("splice_decl", "generator"),
        ("string_graph_factor", "relation"),
        ("string_graph_factor", "scope"),
        ("string_graph_variable", "alphabet"),
        ("theory_argument", "theory"),
        ("theory_argument", "view"),
        ("theory_decl", "value"),
        ("theory_hiding", "theory"),
        ("theory_include", "theory"),
        ("theory_instantiation", "theory"),
        ("theory_parameter", "theory"),
        ("theory_renaming", "theory"),
        ("theory_sum", "shared"),
        ("theory_sum", "summands"),
        ("view_decl", "codomain"),
        ("view_decl", "domain"),
        ("model_decl", "source"),
        ("model_decl", "theory"),
        ("model_decl", "view"),
        ("model_interpretation", "value"),
        ("semiring_decl", "theory"),
        ("semiring_decl", "carrier"),
        ("deduction_semiring", "instance"),
        ("deduction_semiring", "theory"),
        # The deduction a refinement refines, and the judgment its
        # semantics are checked by.
        ("deduction_refines", "base"),
        ("deduction_semantics", "judgment"),
    }
)
"""The remaining reference positions: each token names something in scope (a
local, a declaration, an imported name, or a builtin) and trailing segments
of a dotted one are a qualified path. Every identifier position of the
grammar is in exactly one of these tables, which
``tests/dsl/test_name_positions.py`` checks against the grammar."""

CLOSED_KINDS: frozenset[str] = frozenset(
    {
        "deduction_atoms",
        "deduction_former_clause",
        "deduction_binders",
        "deduction_lexicon",
        "deduction_lexicon_from_file",
        "rule_instantiations",
        "schema_constraint",
        "deduction_category_set",
        "semantic_clause",
        "deduction_template",
        "deduction_lexical_rule",
    }
)
"""Node kinds whose whole subtree is the private language of a deduction."""

_CLOSED_FIELDS: dict[str, frozenset[str]] = {
    "deduction_decl": frozenset({"options"}),
    # An item constructor's name and options are the deduction's private
    # language; the data types its slots hold are references, resolved like
    # any type.
    "deduction_item_constructor": frozenset({"name", "options"}),
    # A rule's patterns are the deduction's private language; a schema's
    # telescope binds its parameters and names the index sorts they range
    # over, which resolve like any other reference.
    "deduction_rule": frozenset({"name", "premises", "conclusion", "guard", "pragma"}),
    "lexicon_decl": frozenset({"atoms", "entries"}),
    "theory_decl": frozenset({"sorts", "operations", "equations"}),
    "view_decl": frozenset({"mappings", "assumptions"}),
}
"""Fields of a declaration that belong to its private language: a deduction
header's options, and the members of a theory or a view."""

TREE_SCOPES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "qiec_pure_binding": (frozenset({"binder"}), frozenset({"then"})),
    "qiec_bind_computation": (frozenset({"binder"}), frozenset({"then"})),
    "qiec_case_branch": (
        frozenset({"pattern", "constructor", "binders", "fields"}),
        frozenset({"body", "guard"}),
    ),
    "qiec_handler_return_clause": (frozenset({"binder"}), frozenset({"body"})),
    "qiec_handler_operation_clause": (
        frozenset({"binders", "parameters"}),
        frozenset({"body"}),
    ),
    "qiec_instance_computation": (frozenset({"name"}), frozenset({"body"})),
    "qiec_case_motive": (frozenset({"indices"}), frozenset({"result"})),
    "qiec_index_map_clause": (frozenset({"parameters"}), frozenset({"body"})),
    "interpretation_decl": (frozenset({"options"}), frozenset({"carrier"})),
    "let_lambda": (frozenset({"param"}), frozenset({"body"})),
    "let_factor": (frozenset({"binders"}), frozenset({"body", "cases"})),
    "let_tabulation": (frozenset({"binders"}), frozenset({"body"})),
    "let_reduction": (frozenset({"binders"}), frozenset({"body"})),
    "let_case_branch": (frozenset({"binder"}), frozenset({"body"})),
    "lexicon_polymorphic_category": (frozenset({"binders"}), frozenset({"category"})),
    "object_term_abstraction": (frozenset({"names"}), frozenset({"body"})),
    "qiec_binder_pattern": (frozenset({"binders"}), frozenset({"body"})),
    "marginalize_step": (frozenset({"var"}), frozenset({"scope"})),
    "experiment_null": (frozenset({"element"}), frozenset({"value", "first"})),
}
"""Nodes whose binders (found in the first fields) are visible in the subtrees
of the second fields only."""

WHOLE_SCOPES: dict[str, frozenset[str]] = {
    "notation_production": frozenset({"items"}),
    "computation_decl": frozenset({"binders", "parameters"}),
    "distribution_decl": frozenset({"binders", "parameters"}),
    "distribution_spec": frozenset({"binders", "parameters"}),
    "bijector_decl": frozenset({"binders", "parameters"}),
    "typed_hole_decl": frozenset({"binders", "parameters"}),
    "handler_decl": frozenset({"binders", "parameters"}),
    "indexed_family_decl": frozenset({"parameters", "indices"}),
    "qiec_constructor_decl": frozenset({"binders"}),
    "effect_decl": frozenset({"binders"}),
    "qiec_operation_decl": frozenset({"binders"}),
    "program_decl": frozenset({"binders", "parameters", "params"}),
    "program_spec": frozenset({"binders", "parameters", "params"}),
    "rule_decl": frozenset({"variables"}),
    "schema_decl": frozenset({"parameters"}),
    "contraction_decl": frozenset({"inputs"}),
    "composition_rule_entry": frozenset({"params"}),
    "syntax_decl": frozenset({"params"}),
    # An unbound argument's label is visible to the annotations of the
    # bound variables after it in the same constructor.
    "constructor_decl": frozenset({"arguments"}),
    "constructor_argument": frozenset({"binds"}),
    "encoder_op_rule": frozenset({"args", "state", "prefix"}),
    "encoder_init_rule": frozenset({"arg"}),
    "encoder_message_rule": frozenset({"src", "tgt"}),
    "encoder_update_rule": frozenset({"self", "msgs"}),
    "decoder_structure": frozenset({"arg"}),
    "decoder_primitive": frozenset({"arg"}),
    "decoder_factor": frozenset({"arg"}),
    "decoder_binder_select": frozenset({"arg"}),
    "string_graph_decl": frozenset({"variables"}),
    "judgment_decl": frozenset({"arguments"}),
    "judgment_rule": frozenset({"schematic"}),
    "context_extension": frozenset({"entries"}),
    "pattern_synonym_decl": frozenset({"binders", "parameters"}),
    "property_decl": frozenset({"binders"}),
    "deduction_template": frozenset({"parameter"}),
}
"""Nodes whose binders (found anywhere in the listed fields) are visible in the
whole node."""

SEQUENTIAL_SCOPES: dict[str, str] = {
    "program_decl": "steps",
    "marginalize_step": "scope",
    "test_decl": "steps",
    "example_decl": "steps",
    "property_decl": "steps",
}
"""Nodes whose list field binds sequentially: a step's binders are visible in
the steps after it."""

WRAPPER_KINDS: frozenset[str] = frozenset(
    {"exported_decl", "meta_decl", "implicit_decl"}
)
"""Wrappers around a top-level declaration."""

REGION_KINDS: frozenset[str] = frozenset({"module_decl", "signature_decl"})
"""Nodes that open a scope of module-level names of their own: a module or
signature body, and a computation with module parameters."""

REGION_BODY_FIELDS: frozenset[str] = frozenset({"body", "items"})
"""The fields holding the statements of a region's body."""

MODULE_PARAMETER_KINDS: frozenset[str] = frozenset(
    {"qiec_module_parameter", "qiec_implicit_module_parameter"}
)
"""The parameter kinds that make a computation a region."""

_COMMENT_KINDS = frozenset({"line_comment", "block_comment"})

_PREAMBLE_KINDS = frozenset({"import_decl", "open_decl", "hole_decl", "link_decl"})
"""Statements that come before a module's declarations."""

# ---------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------


class Occurrence(dx.Model):
    """One identifier token and what its position makes it.

    Attributes
    ----------
    start, end : int
        The token's byte span.
    text : str
        The token as written, possibly a dotted path.
    role : Role
        What the token is.
    parent_kind, field : str
        The grammar position: the parent's node kind and the field (or
        ``<child>`` for an unnamed child).
    statement : int
        The index of the enclosing top-level statement.
    local : bool
        Whether a local binder in scope binds the first segment.
    position : Position
        How trailing segments of a dotted reference are read.
    declaration_kind : str
        For a declaration, its kind.
    line, column : int
        The token's 1-based line and 0-based column.
    region : str
        The region node the token belongs to (a module or signature
        body, or a computation with module parameters), ``""`` for the
        file.
    pun : bool
        Whether the token is a pun ``[W]`` of a step's bindings: a
        reference whose spelling is also the label it binds.
    """

    start: int
    end: int
    text: str
    role: Role
    parent_kind: str
    field: str
    statement: int
    local: bool = False
    position: Position = "other"
    declaration_kind: str = ""
    line: int = 0
    column: int = 0
    region: str = ""
    pun: bool = False

    @property
    def segments(self) -> tuple[str, ...]:
        """The dotted segments of the token.

        Returns
        -------
        tuple[str, ...]
            The segments, outermost first.
        """
        return tuple(self.text.split("."))


def admits_kinds(occurrence: Occurrence, kinds: Iterable[str]) -> bool:
    """Whether a token's position can name a declaration of some kinds.

    Effect instances, types, and what is applied to values are named apart, so
    a bare name reads only the declarations of its position's namespace, and a
    declaration of another one hides neither a declaration nor a builtin
    there. A dotted name states where its declaration is, so its head may be
    any declaration.

    Parameters
    ----------
    occurrence : Occurrence
        A reference token.
    kinds : Iterable[str]
        The declaration kinds of the name its head finds, none when they are
        not known.

    Returns
    -------
    bool
        ``False`` when the position names only an effect instance and no kind
        is one, when it names a type and every kind is a value constructor,
        or when it names what is applied to values and every kind is a family.
    """
    found = frozenset(kinds)
    place = (occurrence.parent_kind, occurrence.field)
    requested = occurrence.position == "request"
    if len(occurrence.segments) != 1 + requested:
        return True
    if requested or place in INSTANCE_REFERENCE_POSITIONS:
        return "instance" in found
    if place in TYPE_REFERENCE_POSITIONS:
        return found != {"constructor"}
    if place in CALLEE_REFERENCE_POSITIONS:
        return found != {"family"}
    return True


class Declared(dx.Model):
    """A module-level name and one declaration of it.

    Attributes
    ----------
    name : str
        The declared name.
    kind : str
        The declaration kind (``define``, ``family``, ``constructor``...).
    statement : int
        The index of the declaring top-level statement.
    exported : bool
        Whether ``export`` precedes the declaration.
    start, end : int
        The byte span of the declaring token.
    line, column : int
        Its 1-based line and 0-based column.
    docs : tuple[str, ...]
        The declaration's doc-comment lines.
    region : str
        The region node whose body declares it, ``""`` for the file.
    """

    name: str
    kind: str
    statement: int
    exported: bool = False
    start: int = 0
    end: int = 0
    line: int = 0
    column: int = 0
    docs: tuple[str, ...] = ()
    region: str = ""


class ImportedName(dx.Model):
    """One name in an import or open list.

    Attributes
    ----------
    name : str
        The name as written.
    start, end : int
        Its byte span.
    line, column : int
        Its location.
    """

    name: str
    start: int
    end: int
    line: int = 0
    column: int = 0


class ModuleImport(dx.Model):
    """An ``import`` statement.

    Attributes
    ----------
    path : str
        The dotted module path.
    alias : str | None
        The ``as`` name, when given.
    items : tuple[ImportedName, ...] | None
        The selected names, or ``None`` when there is no selection list.
    hidden : tuple[ImportedName, ...]
        The names after ``hiding``.
    reexport : bool
        Whether ``export`` precedes the import.
    meta : bool
        Whether ``meta`` precedes the import, which makes the module
        available to the importing module's meta phase only.
    statement : int
        The statement index.
    path_start, path_end : int
        The byte span of the path token.
    alias_start, alias_end : int
        The byte span of the alias token (0 when absent).
    line, column : int
        The location of the path token.
    """

    path: str
    alias: str | None = None
    items: tuple[ImportedName, ...] | None = None
    hidden: tuple[ImportedName, ...] = ()
    reexport: bool = False
    meta: bool = False
    statement: int = 0
    path_start: int = 0
    path_end: int = 0
    alias_start: int = 0
    alias_end: int = 0
    line: int = 0
    column: int = 0


class ModuleOpen(dx.Model):
    """An ``open`` statement.

    Attributes
    ----------
    module : str
        The opened alias or module path.
    items : tuple[ImportedName, ...] | None
        The selected names, or ``None`` when there is no selection list.
    hidden : tuple[ImportedName, ...]
        The names after ``hiding``.
    statement : int
        The statement index.
    start, end : int
        The byte span of the module token.
    line, column : int
        Its location.
    """

    module: str
    items: tuple[ImportedName, ...] | None = None
    hidden: tuple[ImportedName, ...] = ()
    statement: int = 0
    start: int = 0
    end: int = 0
    line: int = 0
    column: int = 0
    region: str = ""


class ModuleHole(dx.Model):
    """A ``hole`` statement.

    Attributes
    ----------
    path : str
        The dotted module path the hole occupies.
    signature : str
        The signature reference as written.
    statement : int
        The statement index.
    path_start, path_end : int
        The byte span of the path token.
    signature_start, signature_end : int
        The byte span of the signature token.
    line, column : int
        The location of the path token.
    """

    path: str
    signature: str
    statement: int = 0
    path_start: int = 0
    path_end: int = 0
    signature_start: int = 0
    signature_end: int = 0
    line: int = 0
    column: int = 0


class ModuleLink(dx.Model):
    """A ``link`` statement.

    Attributes
    ----------
    hole : str
        The dotted path of the hole it fills.
    module : str
        The dotted path of the filling module.
    statement : int
        The statement index.
    hole_start, hole_end : int
        The byte span of the hole token.
    module_start, module_end : int
        The byte span of the module token.
    line, column : int
        The location of the hole token.
    """

    hole: str
    module: str
    statement: int = 0
    hole_start: int = 0
    hole_end: int = 0
    module_start: int = 0
    module_end: int = 0
    line: int = 0
    column: int = 0


class SiteShare(dx.Model):
    """A ``share`` statement.

    Attributes
    ----------
    site, target : str
        The two paths as written.
    statement : int
        The statement index.
    site_start, site_end, target_start, target_end : int
        The byte spans of the two path tokens.
    line, column : int
        The location of the statement's first path.
    """

    site: str
    target: str
    statement: int = 0
    site_start: int = 0
    site_end: int = 0
    target_start: int = 0
    target_end: int = 0
    line: int = 0
    column: int = 0


class ExportedName(dx.Model):
    """A name made public by an ``export NAME`` statement.

    Attributes
    ----------
    name : str
        The exported name as written.
    statement : int
        The statement index.
    start, end : int
        The byte span of the name.
    line, column : int
        Its location.
    is_name : bool
        Whether the export names a declaration; ``False`` for an export of
        a compound expression, which `name` then spells.
    """

    name: str
    statement: int
    start: int
    end: int
    line: int = 0
    column: int = 0
    is_name: bool = True
    region: str = ""


class RegionParameter(dx.Model):
    """A module parameter of a region: a functor's, or a computation's.

    Attributes
    ----------
    name : str
        The parameter's name.
    vid : str
        The parameter node.
    signature : str
        Its ``signature_expr`` node.
    implicit : bool
        Whether calls leave the argument to instance resolution.
    start, end : int
        The byte span of the name.
    line, column : int
        Its location.
    """

    name: str
    vid: str
    signature: str
    implicit: bool = False
    start: int = 0
    end: int = 0
    line: int = 0
    column: int = 0


class Region(dx.Model):
    """A node that opens a scope of module-level names of its own.

    A module body, a signature body, and a computation with module
    parameters each declare names, bind module parameters, or both, and
    resolve every other name in the scope around them.

    Attributes
    ----------
    vid : str
        The region node.
    kind : Literal["module", "signature", "template"]
        A module (structure or functor), a signature, or a computation
        with module parameters.
    name : str
        The declared name.
    parent : str
        The enclosing region node, ``""`` for the file.
    statements : tuple[str, ...]
        The statements of its body, in order (the computation itself for
        a template).
    parameters : tuple[RegionParameter, ...]
        Its module parameters, in order.
    implicit : bool
        Whether ``implicit`` precedes the module.
    exported : bool
        Whether ``export`` precedes it.
    statement : int
        The index of the declaring statement in the parent region.
    start, end : int
        The byte span of the name.
    line, column : int
        The location of the name.
    """

    vid: str
    kind: Literal["module", "signature", "template"]
    name: str
    parent: str = ""
    statements: tuple[str, ...] = ()
    parameters: tuple[RegionParameter, ...] = ()
    implicit: bool = False
    exported: bool = False
    statement: int = 0
    start: int = 0
    end: int = 0
    line: int = 0
    column: int = 0


class FileNames(dx.Model):
    """Everything a file says about names, read from its parse tree.

    Attributes
    ----------
    occurrences : tuple[Occurrence, ...]
        Every identifier token, in source order.
    declarations : tuple[Declared, ...]
        Every module-level declaration, in source order.
    imports : tuple[ModuleImport, ...]
        The ``import`` statements.
    opens : tuple[ModuleOpen, ...]
        The ``open`` statements.
    exported_names : tuple[ExportedName, ...]
        The names of ``export NAME`` statements.
    holes : tuple[ModuleHole, ...]
        The ``hole`` statements.
    links : tuple[ModuleLink, ...]
        The ``link`` statements.
    shares : tuple[SiteShare, ...]
        The ``share`` statements.
    regions : tuple[Region, ...]
        Every module, signature, and module-parameterized computation of
        the file, outermost first; the other fields hold the file's own
        names, and `region` gives a region's.
    nested : tuple[Occurrence, ...]
        The occurrences inside regions.
    nested_declarations : tuple[Declared, ...]
        The declarations of region bodies.
    nested_opens : tuple[ModuleOpen, ...]
        The ``open`` statements of region bodies.
    nested_exports : tuple[ExportedName, ...]
        The ``export NAME`` statements of region bodies.
    statement_count : int
        The number of top-level statements.
    first_declaration : int
        The index of the first statement that is not an import, an open, a
        hole, or a link (the statement count when there is none).
    """

    occurrences: tuple[Occurrence, ...] = ()
    declarations: tuple[Declared, ...] = ()
    imports: tuple[ModuleImport, ...] = ()
    opens: tuple[ModuleOpen, ...] = ()
    exported_names: tuple[ExportedName, ...] = ()
    holes: tuple[ModuleHole, ...] = ()
    links: tuple[ModuleLink, ...] = ()
    shares: tuple[SiteShare, ...] = ()
    regions: tuple[Region, ...] = ()
    nested: tuple[Occurrence, ...] = ()
    nested_declarations: tuple[Declared, ...] = ()
    nested_opens: tuple[ModuleOpen, ...] = ()
    nested_exports: tuple[ExportedName, ...] = ()
    statement_count: int = 0
    first_declaration: int = 0

    def region_info(self, vid: str) -> Region:
        """The record of one region.

        Parameters
        ----------
        vid : str
            The region node.

        Returns
        -------
        Region
            Its record.

        Raises
        ------
        KeyError
            If the file has no region at ``vid``.
        """
        for region in self.regions:
            if region.vid == vid:
                return region
        raise KeyError(vid)

    def region(self, vid: str) -> FileNames:
        """The names of one region, as a file's names are.

        Parameters
        ----------
        vid : str
            The region node, ``""`` for the file itself.

        Returns
        -------
        FileNames
            The region's occurrences, declarations, opens, and exports;
            its regions are the whole file's.
        """
        if not vid:
            return self
        info = self.region_info(vid)
        return FileNames(
            occurrences=tuple(item for item in self.nested if item.region == vid),
            declarations=tuple(
                item for item in self.nested_declarations if item.region == vid
            ),
            opens=tuple(item for item in self.nested_opens if item.region == vid),
            exported_names=tuple(
                item for item in self.nested_exports if item.region == vid
            ),
            regions=self.regions,
            nested=self.nested,
            nested_declarations=self.nested_declarations,
            nested_opens=self.nested_opens,
            nested_exports=self.nested_exports,
            statement_count=len(info.statements),
        )

    def children_of(self, vid: str) -> tuple[Region, ...]:
        """The regions directly inside a region.

        Parameters
        ----------
        vid : str
            The region node, ``""`` for the file.

        Returns
        -------
        tuple[Region, ...]
            The regions whose parent it is, in source order.
        """
        return tuple(region for region in self.regions if region.parent == vid)

    def declared_names(self) -> frozenset[str]:
        """The module-level names the file declares.

        Returns
        -------
        frozenset[str]
            Each declared name once.
        """
        return frozenset(item.name for item in self.declarations)

    def kinds_of(self, name: str) -> frozenset[str]:
        """The declaration kinds of a module-level name.

        Parameters
        ----------
        name : str
            A declared name.

        Returns
        -------
        frozenset[str]
            Every kind the name is declared with (empty when undeclared).
        """
        return frozenset(item.kind for item in self.declarations if item.name == name)


# ---------------------------------------------------------------------------
# the walk
# ---------------------------------------------------------------------------


class _Walk:
    """One pass over a tree, collecting `FileNames`."""

    def __init__(
        self, tree: _Tree, constructors: frozenset[str] | Mapping[str, frozenset[str]]
    ) -> None:
        self.tree = tree
        self.constructors = constructors
        self.parents: dict[str, tuple[str, str]] = {}
        for source, edges in tree.children.items():
            for edge in edges:
                previous = self.parents.get(edge.tgt)
                if previous is None or previous[1] == "child_of":
                    self.parents[edge.tgt] = (source, edge.kind)
        self.occurrences: list[Occurrence] = []
        self.declarations: list[Declared] = []
        self.imports: list[ModuleImport] = []
        self.opens: list[ModuleOpen] = []
        self.exported_names: list[ExportedName] = []
        self.holes: list[ModuleHole] = []
        self.links: list[ModuleLink] = []
        self.shares: list[SiteShare] = []
        self.statement = 0
        self.closed_depth = 0
        self.region = ""
        self.regions: list[Region] = []
        self.region_names: set[str] = set()

    # -- helpers ----------------------------------------------------------

    def span(self, vid: str) -> tuple[int, int]:
        consts = self.tree.consts(vid)
        return int(consts.get("start-byte", "0")), int(consts.get("end-byte", "0"))

    def position_of(self, vid: str) -> tuple[str, str]:
        parent, edge = self.parents.get(vid, ("", "child_of"))
        if not parent:
            return "", "<child>"
        field = "<child>" if edge == "child_of" else edge
        return self.tree.kind(parent), field

    def children(self, vid: str) -> list[tuple[str, str]]:
        edges = sorted(
            self.tree.children.get(vid, []),
            key=lambda edge: self.span(edge.tgt)[0],
        )
        return [(edge.kind, edge.tgt) for edge in edges]

    def binder_names(self, vid: str) -> set[str]:
        """Names bound by binder tokens anywhere below ``vid``."""
        names: set[str] = set()
        stack = [vid]
        while stack:
            current = stack.pop()
            if self.tree.kind(current) == "identifier":
                kind, field = self.position_of(current)
                if (
                    (kind, field) in BINDER_POSITIONS
                    or self.is_pattern_binder(current, kind, field)
                    or (
                        (kind, field) == ("option_entry", "value")
                        and self.interpretation_option(current) == "mapped"
                    )
                ):
                    names.add(self.tree.text(current).split(".")[0])
                continue
            stack.extend(child for _, child in self.children(current))
        return names

    def is_pattern_binder(self, vid: str, kind: str, field: str) -> bool:
        """Whether a name pattern binds a variable rather than naming a constructor.

        A bare name in a pattern names a constructor when one of that name
        is in scope and binds a fresh variable otherwise; a qualified name
        always names a constructor.
        """
        if (kind, field) == ("antiquotation", "name"):
            return self.in_quotation_pattern(vid)
        if (kind, field) != ("qiec_name_pattern", "name"):
            return False
        text = self.tree.text(vid)
        constructors = (
            self.constructors
            if isinstance(self.constructors, frozenset)
            else self.constructors.get(self.region, frozenset())
        )
        return "." not in text and text not in constructors

    def in_quotation_pattern(self, vid: str) -> bool:
        """Whether a token lies inside a quotation used as a pattern.

        An antiquotation ``$x`` in a pattern quotation binds ``x``; in a
        quotation used as a value it refers to ``x``.
        """
        current = vid
        while current in self.parents:
            current = self.parents[current][0]
            kind = self.tree.kind(current)
            if kind == "quotation_pattern":
                return True
            if kind == "quotation":
                return False
        return False

    def field_binders(self, vid: str, fields: frozenset[str]) -> set[str]:
        names: set[str] = set()
        for edge, child in self.children(vid):
            if edge in fields:
                names |= self.binder_names(child)
        return names

    def record(self, vid: str, env: frozenset[str], *, wrapper_exported: bool) -> None:
        if vid in self.region_names:
            return
        kind, field = self.position_of(vid)
        start, end = self.span(vid)
        text = self.tree.text(vid)
        line, column = self.tree.line_col_at(start)
        common = {
            "region": self.region,
            "start": start,
            "end": end,
            "text": text,
            "parent_kind": kind,
            "field": field,
            "statement": self.statement,
            "line": line,
            "column": column,
        }
        if not self.closed_depth and self.is_pun(vid, kind, field):
            self.occurrences.append(
                Occurrence(
                    role="reference",
                    local=text.split(".")[0] in env,
                    position="value",
                    pun=True,
                    **common,
                )
            )
            return
        option = (
            self.interpretation_option(vid)
            if (kind, field) == ("option_entry", "value")
            else None
        )
        is_guard = (kind, field) == ("pragma_entry", "value") and self.is_rule_guard(
            vid
        )
        argument = self.argument_reading(vid, kind, field)
        if not is_guard and (
            self.closed_depth
            or (
                (kind, field) in LABEL_POSITIONS
                and option not in {"reindex", "mapped"}
                and argument != "type"
            )
        ):
            # A call in a rule's guard is a label of the deduction's language
            # unless it names a computation of the module, which the
            # resolver decides (`pattern_label`); the value position marks it,
            # as it marks an argument that may be a sort another module's
            # syntax declares.
            # Any other name in a guard, and a name in a constraint on a
            # schema's instances, is a label of the terms the rule's or the
            # schema's patterns are written in.
            in_guard = self.in_rule_guard(vid)
            guard_call = in_guard and (kind, field) == ("let_call", "func")
            self.occurrences.append(
                Occurrence(
                    role="label",
                    position=(
                        "value"
                        if guard_call or argument == "undecided"
                        else "pattern"
                        if in_guard or self.in_schema_condition(vid)
                        else "other"
                    ),
                    **common,
                )
            )
            return
        if (kind, field) in MODULE_POSITIONS:
            self.occurrences.append(Occurrence(role="module", **common))
            return
        declaration_kind = DECLARATION_POSITIONS.get((kind, field))
        if declaration_kind is not None and self.is_top_level_declaration(vid):
            if "." in text:
                raise ParseError(
                    f"qualified name {text!r} at line {line}, col {column}: a "
                    "declaration's name is a single identifier"
                )
            self.occurrences.append(
                Occurrence(
                    role="declaration", declaration_kind=declaration_kind, **common
                )
            )
            self.declarations.append(
                Declared(
                    name=text,
                    kind=declaration_kind,
                    statement=self.statement,
                    exported=wrapper_exported,
                    start=start,
                    end=end,
                    line=line,
                    column=column,
                    region=self.region,
                )
            )
            return
        if (
            (kind, field) in BINDER_POSITIONS
            or declaration_kind is not None
            or option == "mapped"
            or self.is_pattern_binder(vid, kind, field)
        ):
            if "." in text:
                raise ParseError(
                    f"qualified name {text!r} at line {line}, col {column}: a "
                    "bound name is a single identifier"
                )
            self.occurrences.append(Occurrence(role="binder", **common))
            return
        position = REFERENCE_POSITIONS.get((kind, field), "other")
        head = text.split(".")[0]
        self.occurrences.append(
            Occurrence(role="reference", local=head in env, position=position, **common)
        )

    def argument_reading(
        self, vid: str, kind: str, field: str
    ) -> Literal["label", "type", "undecided"]:
        """What a name in a syntax's constructor argument may be.

        A constructor argument names a sort of its syntax, declared in the
        ``sorts`` block or inherited from a syntax it extends, read bare;
        any other name is a type of the module's scope, such as another
        syntax's sort, which the argument holds as a constant of the
        signature.

        Parameters
        ----------
        vid : str
            The token.
        kind, field : str
            Its grammar position.

        Returns
        -------
        Literal["label", "type", "undecided"]
            ``"type"`` for an argument naming no sort of its syntax,
            ``"undecided"`` for one that may be a sort of a syntax this
            file does not declare, and ``"label"`` for any other token.
        """
        if (kind, field) != ("constructor_argument", "sort"):
            return "label"
        current = vid
        while current in self.parents and self.tree.kind(current) != "syntax_decl":
            current = self.parents[current][0]
        if self.tree.kind(current) != "syntax_decl":
            return "label"
        sorts, complete = self.syntax_sorts(current)
        if self.tree.text(vid) in sorts:
            return "label"
        return "type" if complete else "undecided"

    def syntax_sorts(self, declaration: str) -> tuple[set[str], bool]:
        """The sorts of a syntax and of the syntaxes of its scope it extends.

        Parameters
        ----------
        declaration : str
            A ``syntax_decl`` vertex.

        Returns
        -------
        tuple of set of str and bool
            The names its ``sorts`` blocks declare, and whether every
            syntax it extends is one of its scope, so the names are all of
            its sorts.
        """
        sorts: set[str] = set()
        reached: set[str] = set()
        complete = True
        pending = [declaration]
        while pending:
            syntax = pending.pop()
            if syntax in reached:
                continue
            reached.add(syntax)
            extended = {
                self.tree.text(base) for base in self.tree.fields(syntax, "extends")
            }
            for found in self.sibling_syntaxes(syntax) if extended else ():
                name = self.tree.field(found, "name")
                if name is not None and self.tree.text(name) in extended:
                    extended.discard(self.tree.text(name))
                    pending.append(found)
            complete = complete and not extended
            stack = [syntax]
            while stack:
                node = stack.pop()
                if self.tree.kind(node) == "sort_decl":
                    name = self.tree.field(node, "name")
                    if name is not None:
                        sorts.add(self.tree.text(name))
                    continue
                stack.extend(child for _, child in self.children(node))
        return sorts, complete

    def sibling_syntaxes(self, declaration: str) -> list[str]:
        """The syntaxes a syntax's scope declares, the enclosing scopes included.

        Parameters
        ----------
        declaration : str
            A ``syntax_decl`` vertex.

        Returns
        -------
        list of str
            The ``syntax_decl`` vertices, innermost scope first, whether or
            not a wrapper such as ``export`` precedes them.
        """
        found: list[str] = []
        current = declaration
        while current in self.parents:
            current = self.parents[current][0]
            for _, child in self.children(current):
                node: str | None = child
                while node is not None and self.tree.kind(node) != "syntax_decl":
                    node = (
                        next((inner for _, inner in self.children(node)), None)
                        if self.tree.kind(node) in WRAPPER_KINDS
                        else None
                    )
                if node is not None and node not in found:
                    found.append(node)
        return found

    def interpretation_option(self, vid: str) -> str | None:
        """Return the key of an option in an interpretation header."""
        entry, _ = self.parents[vid]
        block, _ = self.parents[entry]
        if self.position_of(block) != ("interpretation_decl", "options"):
            return None
        key = self.tree.field(entry, "key")
        return None if key is None else self.tree.text(key)

    def in_rule_guard(self, vid: str) -> bool:
        """Whether a token lies inside the condition of a deduction rule.

        Parameters
        ----------
        vid : str
            The token.

        Returns
        -------
        bool
            True when an enclosing node fills a rule's ``guard`` field.
        """
        return self.fills(vid, frozenset({("deduction_rule", "guard")}))

    def in_schema_condition(self, vid: str) -> bool:
        """Whether a token lies in a condition on a rule schema's instances.

        Parameters
        ----------
        vid : str
            The token.

        Returns
        -------
        bool
            True when an enclosing node is the ``where`` condition of a
            ``rules`` line or a condition in brackets after a schema or a
            signature.
        """
        return self.fills(
            vid,
            frozenset(
                {
                    ("rule_instantiation", "condition"),
                    ("schema_constraint", "condition"),
                }
            ),
        )

    def fills(self, vid: str, positions: frozenset[tuple[str, str]]) -> bool:
        """Whether a node or one enclosing it is at one of some positions.

        Parameters
        ----------
        vid : str
            The node.
        positions : frozenset[tuple[str, str]]
            Each position, a parent's kind and the field it fills.

        Returns
        -------
        bool
            Whether some ancestor-or-self is at one.
        """
        current = vid
        while current in self.parents:
            if self.position_of(current) in positions:
                return True
            current = self.parents[current][0]
        return False

    def is_rule_guard(self, vid: str) -> bool:
        """Whether a deduction pragma names a computation in the rule's scope."""
        entry, _ = self.parents[vid]
        block, _ = self.parents[entry]
        if self.position_of(block) != ("deduction_rule", "pragma"):
            return False
        key = self.tree.field(entry, "key")
        return key is not None and self.tree.text(key) == "guard"

    def is_pun(self, vid: str, kind: str, field: str) -> bool:
        """Whether a token is a pun of a step's bindings.

        The bracket block of an ``apply`` step, of a draw from a program,
        and of a call binds input labels; an entry without a value binds
        the label to the name spelled like it.

        Parameters
        ----------
        vid : str
            The token.
        kind, field : str
            Its grammar position.

        Returns
        -------
        bool
            ``True`` for the key of a valueless entry of such a block.
        """
        if (kind, field) != ("option_entry", "key"):
            return False
        entry, _ = self.parents.get(vid, ("", ""))
        if self.tree.field(entry, "value") is not None:
            return False
        block, _ = self.parents.get(entry, ("", ""))
        owner, edge = self.parents.get(block, ("", ""))
        owner_kind = self.tree.kind(owner) if owner else ""
        if owner_kind == "qiec_call_computation":
            return edge == "bindings"
        if owner_kind != "sample_step" or edge != "options":
            return False
        operation = self.tree.field(owner, "operation")
        return operation is not None and self.tree.text(operation) in (
            "apply",
            "program",
        )

    def is_top_level_declaration(self, vid: str) -> bool:
        """Whether the declaration owning ``vid`` is a top-level statement."""
        parent, _ = self.parents.get(vid, ("", ""))
        current = parent
        while current:
            above, edge = self.parents.get(current, ("", ""))
            if not above:
                return False
            above_kind = self.tree.kind(above)
            if above_kind == "source_file" or above_kind in WRAPPER_KINDS:
                return True
            if above_kind in REGION_KINDS and edge in REGION_BODY_FIELDS:
                return True
            if (
                self.tree.kind(current) in ("define_decl",)
                and self.tree.kind(above) == "define_decl"
            ):
                return False
            if edge == "locals" and above_kind == "computation_decl":
                return False
            if edge == "members" and above_kind in (
                "distribution_decl",
                "distribution_spec",
                "bijector_decl",
            ):
                return False
            current = above
        return False

    # -- visiting ---------------------------------------------------------

    def visit(self, vid: str, env: frozenset[str], *, exported: bool) -> None:
        kind = self.tree.kind(vid)
        if kind == "identifier":
            self.record(vid, env, wrapper_exported=exported)
            return
        if kind in _COMMENT_KINDS:
            return
        if vid != self.region and self.region_kind(vid) is not None:
            self.enter_region(vid, env, exported=exported)
            return
        if kind in CLOSED_KINDS:
            self.closed_depth += 1
            for _, child in self.children(vid):
                self.visit(child, env, exported=exported)
            self.closed_depth -= 1
            return
        closed_fields = _CLOSED_FIELDS.get(kind, frozenset())
        if kind in WHOLE_SCOPES:
            env = env | self.field_binders(vid, WHOLE_SCOPES[kind])
        if kind == "experiment_decl":
            inputs = frozenset(
                self.tree.text(name)
                for _, clause in self.children(vid)
                if self.tree.kind(clause)
                in {"experiment_data", "experiment_fix", "experiment_sweep"}
                for name in [self.tree.field(clause, "name")]
                if name is not None
            )
            running = inputs | env
            for _, child in self.children(vid):
                if self.tree.kind(child) == "experiment_let":
                    self.visit(child, running, exported=exported)
                    running |= self.field_binders(child, frozenset({"binder"}))
                elif self.tree.kind(child) == "experiment_null":
                    self.visit(child, running, exported=exported)
                else:
                    self.visit(child, env, exported=exported)
            return
        if kind == "define_decl":
            env = env | {
                self.tree.text(name)
                for _, child in self.children(vid)
                if self.tree.kind(child) == "define_decl"
                for name in [self.tree.field(child, "name")]
                if name is not None
            }
        if kind == "computation_decl":
            # A `where` block's definitions are in scope in the body and in
            # one another, so they may call each other recursively.
            env = env | {
                self.tree.text(name)
                for edge, child in self.children(vid)
                if edge == "locals"
                for name in [self.tree.field(child, "name")]
                if name is not None
            }
        sequential = SEQUENTIAL_SCOPES.get(kind)
        tree_scope = TREE_SCOPES.get(kind)
        scoped = (
            env | self.field_binders(vid, tree_scope[0])
            if tree_scope is not None
            else env
        )
        running = (
            scoped if tree_scope is not None and sequential in tree_scope[1] else env
        )
        for edge, child in self.children(vid):
            if edge in closed_fields:
                self.closed_depth += 1
                self.visit(child, env, exported=exported)
                self.closed_depth -= 1
                continue
            if sequential is not None and (
                edge == sequential
                or self.tree.kind(child)
                in ("return_step", "qiec_case_computation", "qiec_pure_binding")
            ):
                self.visit(child, running, exported=exported)
                running = running | self.step_binders(child)
                continue
            if tree_scope is not None and edge in tree_scope[1]:
                self.visit(child, scoped, exported=exported)
                continue
            self.visit(child, env, exported=exported)

    def step_binders(self, step: str) -> set[str]:
        """The names a program or test step binds for the steps after it."""
        names: set[str] = set()
        for edge, child in self.children(step):
            if edge in ("vars", "name", "var") and self.tree.kind(step) != (
                "marginalize_step"
            ):
                names |= self.binder_names(child)
        return names

    # -- regions ------------------------------------------------------------

    def region_kind(
        self, vid: str
    ) -> Literal["module", "signature", "template"] | None:
        """Whether a node opens a region, and which kind."""
        kind = self.tree.kind(vid)
        if kind == "module_decl":
            return "module"
        if kind == "signature_decl":
            return "signature"
        if kind == "computation_decl" and any(
            self.tree.kind(item) in MODULE_PARAMETER_KINDS
            for item in self.tree.fields(vid, "parameters")
        ):
            return "template"
        return None

    def region_parameter(self, vid: str) -> RegionParameter:
        name_vid = self.tree.field(vid, "name")
        signature = self.tree.field(vid, "signature")
        if name_vid is None or signature is None:
            raise ParseError(f"module parameter without a name or signature at {vid}")
        start, end = self.span(name_vid)
        line, column = self.tree.line_col_at(start)
        name = self.tree.text(name_vid)
        if "." in name:
            raise ParseError(
                f"line {line}, col {column}: a module parameter's name is a single "
                f"identifier, not {name!r}"
            )
        return RegionParameter(
            name=name,
            vid=vid,
            signature=signature,
            implicit=self.tree.kind(vid) == "qiec_implicit_module_parameter",
            start=start,
            end=end,
            line=line,
            column=column,
        )

    def enter_region(self, vid: str, env: frozenset[str], *, exported: bool) -> None:
        """Visit a region: its name in the enclosing scope, the rest in its own."""
        kind = self.region_kind(vid)
        if kind is None:
            raise ParseError(f"{self.tree.kind(vid)} at {vid} opens no region")
        name_vid = self.tree.field(vid, "name")
        if name_vid is None:
            raise ParseError(f"{self.tree.kind(vid)} without a name at {vid}")
        self.record(name_vid, env, wrapper_exported=exported)
        self.region_names.add(name_vid)
        start, end = self.span(name_vid)
        line, column = self.tree.line_col_at(start)
        parameters = tuple(
            self.region_parameter(item)
            for item in self.tree.fields(vid, "parameters")
            if self.tree.kind(item) in MODULE_PARAMETER_KINDS
            or self.tree.kind(item) == "module_parameter"
        )
        body = tuple(
            child
            for edge, child in self.children(vid)
            if edge in REGION_BODY_FIELDS
            and self.tree.kind(child) not in _COMMENT_KINDS
        )
        # A functor's tests run at each application of it.
        applied = kind == "module" and bool(parameters)
        for child in body:
            declared = TEST_KINDS.get(self.tree.kind(child))
            if declared is not None and not applied:
                test_line, test_column = self.tree.line_col_at(self.span(child)[0])
                raise ParseError(
                    f"{declared} at line {test_line}, col {test_column}: "
                    f"{'an' if declared == 'example' else 'a'} "
                    f"{declared} is declared at the top level of a file, where "
                    "`qvr test` runs it, or in the body of a module with "
                    f"parameters, where it runs at each application; in the body of {kind} "
                    f"{self.tree.text(name_vid)!r} it would never run"
                )
        wrapper, _ = self.parents.get(vid, ("", ""))
        self.regions.append(
            Region(
                vid=vid,
                kind=kind,
                name=self.tree.text(name_vid),
                parent=self.region,
                statements=(vid,) if kind == "template" else body,
                parameters=parameters,
                implicit=bool(wrapper) and self.tree.kind(wrapper) == "implicit_decl",
                exported=exported,
                statement=self.statement,
                start=start,
                end=end,
                line=line,
                column=column,
            )
        )
        parent, statement, closed = self.region, self.statement, self.closed_depth
        self.region = vid
        self.closed_depth = 0
        try:
            if kind == "template":
                self.statement = 0
                self.visit(vid, env, exported=exported)
                return
            for edge, child in self.children(vid):
                if child == name_vid or edge in REGION_BODY_FIELDS:
                    continue
                self.visit(child, frozenset(), exported=False)
            for index, child in enumerate(body):
                self.statement = index
                self.statement_node(child, exported=False)
        finally:
            self.region, self.statement, self.closed_depth = parent, statement, closed

    # -- statements ---------------------------------------------------------

    def statement_node(self, vid: str, *, exported: bool, meta: bool = False) -> None:
        kind = self.tree.kind(vid)
        if kind in WRAPPER_KINDS:
            inner = self.tree.field(vid, "declaration")
            if inner is None:
                raise ParseError(f"{kind} without a declaration at {vid}")
            self.statement_node(
                inner,
                exported=exported or kind == "exported_decl",
                meta=meta or kind == "meta_decl",
            )
            return
        # A bare pragma has no declared name. A signature's reader
        # considers only named items and would otherwise drop it.
        if kind in {"pragma_inner", "pragma_outer"}:
            line, column = self.tree.line_col(vid)
            raise ParseError(
                f"line {line}, col {column}: a {kind.replace('_', ' ')} is no "
                "declaration of a file or a module body"
            )
        if kind == "import_decl":
            if self.region:
                line, column = self.tree.line_col(vid)
                raise ParseError(
                    f"line {line}, col {column}: `import` belongs at the top of "
                    "a file, before its declarations, not inside a module or "
                    "signature body"
                )
            self.imports.append(self.import_record(vid, reexport=exported, meta=meta))
        elif kind == "experiment_decl" and self.region:
            line, column = self.tree.line_col(vid)
            raise ParseError(
                f"line {line}, col {column}: an experiment is declared at the top "
                "level of a file, where `qvr experiment` runs it, not inside a module "
                "or signature body"
            )
        elif kind == "open_decl":
            if exported:
                line, column = self.tree.line_col(vid)
                raise ParseError(
                    f"line {line}, col {column}: `export open` is not a "
                    "declaration; re-export a module with `export import`"
                )
            self.opens.append(self.open_record(vid).with_(region=self.region))
        elif kind in ("hole_decl", "link_decl", "share_decl"):
            if exported:
                line, column = self.tree.line_col(vid)
                raise ParseError(
                    f"line {line}, col {column}: `export` precedes "
                    f"`{kind.removesuffix('_decl')}`, which declares no name"
                )
            self.linking_record(vid, kind)
        elif kind == "export_decl":
            value = self.tree.field(vid, "value")
            # ``export (name)`` exports a name spelled like a declaration
            # keyword, which ``export name`` would read as a declaration.
            while value is not None and self.tree.kind(value) == "expr_paren":
                inner = self.tree.positional(value)
                value = inner[0] if len(inner) == 1 else None
            if value is not None:
                is_name = self.tree.kind(value) == "expr_ident"
                # A declaration word exported by name is an ``expr_ident``
                # token of its own, with no identifier child.
                children = self.tree.positional(value) if is_name else []
                name_vid = children[0] if children else value
                start, end = self.span(name_vid)
                line, column = self.tree.line_col_at(start)
                self.exported_names.append(
                    ExportedName(
                        name=self.tree.text(name_vid),
                        statement=self.statement,
                        start=start,
                        end=end,
                        line=line,
                        column=column,
                        is_name=is_name,
                        region=self.region,
                    )
                )
        self.visit(vid, frozenset(), exported=exported)

    def import_list(self, vid: str | None) -> tuple[ImportedName, ...]:
        if vid is None:
            return ()
        names: list[ImportedName] = []
        for name_vid in self.tree.fields(vid, "names"):
            start, end = self.span(name_vid)
            line, column = self.tree.line_col_at(start)
            names.append(
                ImportedName(
                    name=self.tree.text(name_vid),
                    start=start,
                    end=end,
                    line=line,
                    column=column,
                )
            )
        return tuple(names)

    def import_record(
        self, vid: str, *, reexport: bool, meta: bool = False
    ) -> ModuleImport:
        path_vid = self.tree.field(vid, "path")
        if path_vid is None:
            raise ParseError(f"import without a module path at {vid}")
        alias_vid = self.tree.field(vid, "alias")
        items_vid = self.tree.field(vid, "items")
        start, end = self.span(path_vid)
        line, column = self.tree.line_col_at(start)
        alias_span = self.span(alias_vid) if alias_vid is not None else (0, 0)
        alias = self.tree.text(alias_vid) if alias_vid is not None else None
        if alias is not None and "." in alias:
            alias_line, alias_column = self.tree.line_col_at(alias_span[0])
            raise ParseError(
                f"line {alias_line}, col {alias_column}: an import alias is a "
                f"single identifier, not {alias!r}"
            )
        return ModuleImport(
            path=self.tree.text(path_vid),
            alias=alias,
            items=self.import_list(items_vid) if items_vid is not None else None,
            hidden=self.import_list(self.tree.field(vid, "hidden")),
            reexport=reexport,
            meta=meta,
            statement=self.statement,
            path_start=start,
            path_end=end,
            alias_start=alias_span[0],
            alias_end=alias_span[1],
            line=line,
            column=column,
        )

    def token(self, vid: str, field: str) -> tuple[str, int, int]:
        child = self.tree.field(vid, field)
        if child is None:
            line, column = self.tree.line_col(vid)
            raise ParseError(
                f"line {line}, col {column}: {self.tree.kind(vid)} without its {field}"
            )
        start, end = self.span(child)
        return self.tree.source[start:end].decode("utf-8"), start, end

    def linking_record(self, vid: str, kind: str) -> None:
        if kind == "hole_decl":
            path, start, end = self.token(vid, "path")
            signature, signature_start, signature_end = self.token(vid, "signature")
            line, column = self.tree.line_col_at(start)
            self.holes.append(
                ModuleHole(
                    path=path,
                    signature=signature,
                    statement=self.statement,
                    path_start=start,
                    path_end=end,
                    signature_start=signature_start,
                    signature_end=signature_end,
                    line=line,
                    column=column,
                )
            )
        elif kind == "link_decl":
            hole, start, end = self.token(vid, "hole")
            module, module_start, module_end = self.token(vid, "module")
            line, column = self.tree.line_col_at(start)
            self.links.append(
                ModuleLink(
                    hole=hole,
                    module=module,
                    statement=self.statement,
                    hole_start=start,
                    hole_end=end,
                    module_start=module_start,
                    module_end=module_end,
                    line=line,
                    column=column,
                )
            )
        else:
            site, start, end = self.token(vid, "site")
            target, target_start, target_end = self.token(vid, "target")
            line, column = self.tree.line_col_at(start)
            self.shares.append(
                SiteShare(
                    site=site,
                    target=target,
                    statement=self.statement,
                    site_start=start,
                    site_end=end,
                    target_start=target_start,
                    target_end=target_end,
                    line=line,
                    column=column,
                )
            )

    def open_record(self, vid: str) -> ModuleOpen:
        module_vid = self.tree.field(vid, "module")
        if module_vid is None:
            raise ParseError(f"open without a module at {vid}")
        items_vid = self.tree.field(vid, "items")
        start, end = self.span(module_vid)
        line, column = self.tree.line_col_at(start)
        return ModuleOpen(
            module=self.tree.text(module_vid),
            items=self.import_list(items_vid) if items_vid is not None else None,
            hidden=self.import_list(self.tree.field(vid, "hidden")),
            statement=self.statement,
            start=start,
            end=end,
            line=line,
            column=column,
        )


def top_level_statements(tree: _Tree) -> list[str]:
    """The top-level statement vertices of a tree, in source order.

    Parameters
    ----------
    tree : _Tree
        The parsed tree.

    Returns
    -------
    list[str]
        The vertex ids, comments excluded.

    Raises
    ------
    ParseError
        If the tree has no ``source_file`` root.
    """
    root = next(
        (vid for vid in tree.vertices if tree.kind(vid) == "source_file"),
        None,
    )
    if root is None:
        raise ParseError("the tree has no source_file root")
    return [
        child
        for child in tree.positional(root)
        if tree.kind(child) not in _COMMENT_KINDS
    ]


def _doc_line(text: str) -> str:
    """One doc-comment line's text, keeping its indentation relative to the
    doc comment, so an indented ``example`` body stays nested under it.

    Parameters
    ----------
    text : str
        The comment as written, ``#!`` included.

    Returns
    -------
    str
        The text after ``#!`` and the one space that conventionally follows
        it, without trailing whitespace.
    """
    if not text.startswith("#!"):
        return text
    return text[2:].removeprefix(" ").rstrip()


def _attach_docs(
    tree: _Tree, statements: list[str], declarations: Iterable[Declared]
) -> tuple[Declared, ...]:
    docs_by_statement: dict[int, tuple[str, ...]] = {}
    for index, vid in enumerate(statements):
        lines: list[str] = []
        seen: set[str] = set()
        current: str | None = vid
        while current is not None:
            group = tree.field(current, "docs")
            if group is not None and group not in seen:
                seen.add(group)
                for line_vid in tree.positional(group):
                    if tree.kind(line_vid) != "doc_comment":
                        continue
                    text = tree.text(line_vid)
                    lines.append(_doc_line(text))
            current = (
                tree.field(current, "declaration")
                if tree.kind(current) in WRAPPER_KINDS
                else None
            )
        docs_by_statement[index] = tuple(lines)
    return tuple(
        item.with_(docs=docs_by_statement.get(item.statement, ()))
        for item in declarations
    )


def declared_constructors(tree: _Tree) -> frozenset[str]:
    """The constructor names a file declares at module level.

    Parameters
    ----------
    tree : _Tree
        The parsed tree.

    Returns
    -------
    frozenset[str]
        The names of every family, index, and signature constructor.
    """
    walk = _Walk(tree, frozenset())
    names: set[str] = set()
    for vid in tree.vertices:
        if tree.kind(vid) != "identifier":
            continue
        kind, field = walk.position_of(vid)
        if DECLARATION_POSITIONS.get((kind, field)) in CONSTRUCTOR_KINDS:
            names.add(tree.text(vid))
    return frozenset(names)


def analyze_names(
    tree: _Tree,
    *,
    constructors: frozenset[str] | Mapping[str, frozenset[str]] | None = None,
) -> FileNames:
    """Collect every name occurrence of a parsed file.

    Parameters
    ----------
    tree : _Tree
        The parsed tree.
    constructors : frozenset[str] | Mapping[str, frozenset[str]] | None
        The constructor names in unqualified scope, either for the whole
        file or by region node (using the empty string for the file).
        Defaults to the constructor names the file declares.

    Returns
    -------
    FileNames
        The occurrences, declarations, imports, opens, and exported names.

    Raises
    ------
    ParseError
        If a declaration or binder is spelled as a qualified path, an
        import alias is qualified, or an ``open`` is exported.
    """
    walk = _Walk(
        tree,
        declared_constructors(tree) if constructors is None else constructors,
    )
    statements = top_level_statements(tree)
    first_declaration = len(statements)
    for index, vid in enumerate(statements):
        walk.statement = index
        kind = tree.kind(vid)
        inner_kind = kind
        if kind == "exported_decl":
            inner = tree.field(vid, "declaration")
            inner_kind = tree.kind(inner) if inner is not None else kind
        if inner_kind not in _PREAMBLE_KINDS and first_declaration == len(statements):
            first_declaration = index
        walk.statement_node(vid, exported=False)
    occurrences = sorted(walk.occurrences, key=lambda item: item.start)
    nested_declarations: list[Declared] = []
    for region in walk.regions:
        nested_declarations.extend(
            _attach_docs(
                tree,
                list(region.statements),
                [item for item in walk.declarations if item.region == region.vid],
            )
        )
    return FileNames(
        occurrences=tuple(item for item in occurrences if not item.region),
        declarations=_attach_docs(
            tree,
            statements,
            [item for item in walk.declarations if not item.region],
        ),
        imports=tuple(walk.imports),
        opens=tuple(item for item in walk.opens if not item.region),
        exported_names=tuple(item for item in walk.exported_names if not item.region),
        regions=tuple(walk.regions),
        nested=tuple(item for item in occurrences if item.region),
        nested_declarations=tuple(
            sorted(nested_declarations, key=lambda item: item.start)
        ),
        nested_opens=tuple(item for item in walk.opens if item.region),
        nested_exports=tuple(item for item in walk.exported_names if item.region),
        holes=tuple(walk.holes),
        links=tuple(walk.links),
        shares=tuple(walk.shares),
        statement_count=len(statements),
        first_declaration=first_declaration,
    )


__all__ = [
    "BINDER_POSITIONS",
    "CALLEE_REFERENCE_POSITIONS",
    "CLOSED_KINDS",
    "CONSTRUCTOR_KINDS",
    "DECLARATION_POSITIONS",
    "Declared",
    "ExportedName",
    "FileNames",
    "ImportedName",
    "LABEL_POSITIONS",
    "MODULE_POSITIONS",
    "INSTANCE_REFERENCE_POSITIONS",
    "OTHER_REFERENCE_POSITIONS",
    "MODULE_PARAMETER_KINDS",
    "REGION_BODY_FIELDS",
    "REGION_KINDS",
    "Region",
    "RegionParameter",
    "ModuleHole",
    "ModuleImport",
    "ModuleLink",
    "ModuleOpen",
    "Occurrence",
    "Position",
    "REFERENCE_POSITIONS",
    "Role",
    "SEQUENTIAL_SCOPES",
    "SiteShare",
    "TREE_SCOPES",
    "TYPE_REFERENCE_POSITIONS",
    "VALUE_DECLARATION_KINDS",
    "WHOLE_SCOPES",
    "WRAPPER_KINDS",
    "admits_kinds",
    "analyze_names",
    "declared_constructors",
    "top_level_statements",
]
