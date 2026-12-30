"""Regenerate :file:`highlights.scm` from the current grammar.

This script reads :file:`grammars/qvr/src/grammar.json`, walks
each rule's terminal strings, and emits a deterministic
:file:`highlights.scm` consumed by every tree-sitter-driven
highlighter.

Run after any edit to :file:`grammars/qvr/grammar.js`:

.. code-block:: shell

    cd grammars/qvr
    tree-sitter generate          # produces src/grammar.json
    python queries/_generate.py   # rewrites queries/highlights.scm

The hand-curated parts (declaration node patterns binding identifier
roles like ``@type`` / ``@function``) live inline below; the literal
keyword / operator / builtin lists at the top are derived.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Set
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from quivers.dsl._grammar_introspection import (  # noqa: E402
    BUILTIN_FUNCTIONS,
    BUILTIN_TYPES,
    KEYWORDS,
    OPERATORS,
    SORT_KINDS,
)
from quivers.dsl.family_schemas import DISTRIBUTION_FAMILIES  # noqa: E402
from quivers.dsl.pure_builtins import PURE_BUILTINS  # noqa: E402
from quivers.qiec.types import SCALAR_TYPES  # noqa: E402


HEADER = """; QVR syntax highlighting queries.
;
; AUTO-GENERATED from grammars/qvr/src/grammar.json by
; grammars/qvr/queries/_generate.py. Do not edit by hand; rerun the
; generator after any grammar change. The literal keyword / builtin
; / operator lists below are derived from the grammar; the structural
; node-pattern rules (binding @type / @function / @variable roles to
; specific decl fields) are emitted from a fixed template inside the
; generator.
;
; Consumed by tree-sitter-driven highlighters: nvim-treesitter, Helix,
; Zed, Emacs treesit, and the in-tree Pygments lexer / REPL highlighter
; (which walk the same grammar through a shared mapping table).
"""

NODE_PATTERNS = """\
; ---------------------------------------------------------------------------
; declarations and identifiers
; ---------------------------------------------------------------------------

(object_decl "object" @keyword)
(alphabet_spec "alphabet" @keyword name: (identifier) @type)
(index_decl "index" @keyword)
(index_map_decl ["index" "map"] @keyword)
(category_decl    names: (identifier) @type)
(object_decl      names: (identifier) @type)
(rule_decl        name: (identifier) @function)
(rule_decl        variables: (identifier) @variable.parameter)
(object_scope     names: (identifier) @variable.parameter)
(schema_decl      name: (identifier) @function)
(schema_parameter names: (identifier) @variable.parameter)
(morphism_decl    names: (identifier) @function)
(define_decl      name: (identifier) @function)
(program_decl     name: (identifier) @function)
((sample_step operation: (identifier) @keyword)
 (#any-of? @keyword "apply" "program" "sample"))
(bundle_decl      name: (identifier) @function)
(contraction_decl name: (identifier) @function)
(contraction_input name: (identifier) @function)
(composition_decl name: (identifier) @function)
(composition_rule_entry key: (identifier) @function)
(composition_rule_entry params: (identifier) @variable.parameter)
(enum_set_literal elements: (identifier) @constant)

; Modules: imports, opens, and qualified paths.
(import_decl path: (identifier) @module)
(import_decl alias: (identifier) @module)
(open_decl module: (identifier) @module)
(import_list names: (identifier) @variable)
(free_residuated_expr generators: (identifier) @type)
(free_monoid_expr generators: (identifier) @type)

; QIEC indexed families and effects.
(index_decl name: (identifier) @type)
(index_map_decl name: (identifier) @function)
(index_map_decl source: (qiec_user_index_sort name: (identifier) @type))
(index_map_decl target: (qiec_user_index_sort name: (identifier) @type))
(qiec_user_index_sort scope: (identifier) @type)
(qiec_index_map_clause constructor: (identifier) @constructor)
(qiec_index_map_clause "(" (identifier) @variable.parameter
  ("," (identifier) @variable.parameter)* ")")
(qiec_index_constructor name: (identifier) @constructor)
(indexed_family_decl name: (identifier) @type)
(qiec_constructor_decl name: (identifier) @constructor)
(effect_decl name: (identifier) @type)
(qiec_operation_decl name: (identifier) @function.method)
(effect_instance_decl name: (identifier) @variable)
(effect_law_decl name: (identifier) @function)
(effect_law_owner_decl owner: (identifier) @function)
(effect_site_estimator name: (identifier) @function)
(effect_site_estimator site: (string) @string)
(effect_site_estimator method: (identifier) @constant)
(scoped_operation_decl name: (identifier) @function)
(handler_decl name: (identifier) @function)
(qiec_handler_operation_clause operation: (identifier) @function.method)
(qiec_handler_operation_clause parameters: (qiec_local_binding name: (identifier) @variable.parameter))
(qiec_handler_return_clause binder: (qiec_local_binding name: (identifier) @variable.parameter))
(computation_decl name: (identifier) @function)
(relation_decl "relation" @keyword)
(relation_decl name: (identifier) @type)
(relation_compose_decl ["relation" "compose"] @keyword)
(relation_compose_decl name: (identifier) @type)
(relation_compose_decl left: (identifier) @type)
(relation_compose_decl right: (identifier) @type)
(relation_transform_decl "relation" @keyword)
(relation_transform_decl name: (identifier) @type)
(relation_unary_operation) @keyword
(relation_binary_operation) @keyword
(relation_unary_recipe source: (identifier) @type)
(relation_projection_recipe "project" @keyword source: (identifier) @type)
(relation_instance_recipe "instantiate" @keyword source: (identifier) @type)
(relation_conditioning_recipe "condition" @keyword source: (identifier) @type)
(relation_auto_intersection_recipe "auto_intersect" @keyword source: (identifier) @type)
(relation_binary_recipe source: (identifier) @type other: (identifier) @type)
(relation_join_recipe ["join" "keep_shared"] @keyword source: (identifier) @type other: (identifier) @type)
(relation_algebra) @type.builtin
(relation_tape_direction) @keyword
(relation_spec name: (identifier) @function)
(relation_tape_decl alphabet: (identifier) @type)
(relation_boundary_kind) @keyword
(relation_boundary_decl weight: (identifier) @variable.parameter)
(relation_arc_decl weight: (identifier) @variable.parameter)
(relation_label "eps" @constant.builtin)
(relation_score_operation) @keyword
(string_graph_decl "string_graph" @keyword)
(string_graph_decl name: (identifier) @type)
(string_graph_variable "variable" @keyword)
(string_graph_variable name: (identifier) @variable)
(string_graph_variable alphabet: (identifier) @type)
(string_graph_factor "factor" @keyword)
(string_graph_factor relation: (identifier) @type)
(string_graph_factor scope: (identifier) @variable)
(string_graph_score_operation) @keyword
(score_binding_decl name: (identifier) @function)
(score_binding_decl relation: (identifier) @type)
(score_binding_decl graph: (identifier) @type)
(interpretation_decl name: (identifier) @function)
(interpretation_decl deduction: (identifier) @function)
((interpretation_decl options: (option_block
   (option_entry key: (identifier) @attribute value: (identifier) @function)))
  (#eq? @attribute "reindex"))
((interpretation_decl options: (option_block
   (option_entry key: (identifier) @attribute value: (identifier) @variable.parameter)))
  (#eq? @attribute "mapped"))
(interpretation_clause constructor: (identifier) @constructor)
(interpretation_clause operation: (identifier) @function.call)
(qiec_call_computation callee: (identifier) @function.call)
(qiec_instance_computation name: (identifier) @variable)

; QIEC telescope, type, row, and term positions.
(qiec_type_binder name: (identifier) @type.parameter)
(qiec_index_binder name: (identifier) @variable.parameter)
(qiec_effect_binder name: (identifier) @type.parameter)
(qiec_type_name name: (identifier) @type)
(qiec_type_application constructor: (identifier) @type)
((qiec_index_application constructor: (identifier) @constructor)
  (#not-eq? @constructor "nat_add"))
((qiec_index_application constructor: (identifier) @function.builtin)
  (#eq? @function.builtin "nat_add"))
(qiec_index_name name: (identifier) @variable)
(qiec_index_map_clause !parameters body: (qiec_index_name name: (identifier) @constructor))
(qiec_effect_ref name: (identifier) @type)
(qiec_row_entry name: (identifier) @variable)
(qiec_effect_row_literal tail: (identifier) @variable)
(qiec_effect_row_literal lacks: (identifier) @variable)
(qiec_value_parameter name: (identifier) @variable.parameter)
(qiec_local_binding name: (identifier) @variable)
(qiec_effect_request target: (identifier) @function.method)
(qiec_handler_application name: (identifier) @function)
(qiec_constructor_pattern constructor: (identifier) @constructor)
(qiec_name_pattern name: (identifier) @variable)
(qiec_binder_pattern binders: (identifier) @variable.parameter)
(qiec_as_pattern name: (identifier) @variable)
(qiec_record_field_pattern label: (identifier) @property)
(qiec_wildcard_pattern) @variable.builtin
(pattern_synonym_decl name: (identifier) @function)
(pattern_synonym_decl parameters: (identifier) @variable.parameter)
(qiec_case_static_binder name: (identifier) @variable.parameter)
(qiec_constructor_value constructor: (identifier) @constructor)

(qiec_weighted_total ["resume" "using"] @keyword)
(qiec_weighted_total
  addition: (identifier) @function
  action: (identifier) @function)
; Handler option openers are lexically fused with ``[`` to keep them
; disjoint from static type applications.
(qiec_handler_coverage_key) @keyword
(qiec_handler_forwards_key) @keyword
(qiec_handler_introduces_key) @keyword
(qiec_type_kind) @type.builtin
(qiec_effect_kind) @type.builtin
(qiec_nat_sort) @type.builtin
(qiec_shape_sort) @type.builtin
(qiec_context_sort) @type.builtin
(qiec_resumption_grade) @constant.builtin

; Constructor heads on object expressions.
(discrete_constructor constructor: _ @type.builtin)
(continuous_constructor constructor: _ @type.builtin)

; Object atoms in expression position.
(object_atom (identifier) @type)
(object_effect_apply effect: (identifier) @type)
(option_type constructor: (identifier) @type)

; Latent / kernel morphism families (initializer).
(morphism_init_family family: (identifier) @type)

; Deduction blocks.
(deduction_decl   name: (identifier) @function)
(deduction_atoms  atoms: (identifier) @constant)
(deduction_rule   name: (identifier) @function)
(deduction_lexicon_from_file path: (string) @string)
(lexicon_entry    words: (string) @string)

; Structural-compression declarations.
(syntax_decl      name: (identifier) @type)
(syntax_decl      params: (identifier) @type.parameter)
(syntax_decl      extends: (identifier) @type)
(sort_decl        name: (identifier) @type)
(constructor_decl name: (identifier) @constructor)
(constructor_decl codomain: (identifier) @type)
(constructor_argument sort: (identifier) @type)
(argument_variable name: (identifier) @variable.parameter)
(argument_variable sort: (identifier) @type)
(argument_variable annotation: (identifier) @variable.parameter)
(equation_decl    name: (identifier) @function)
(law_decl         name: (identifier) @function)
(object_term_application head: (identifier) @constructor)
(object_term_instantiation head: (identifier) @variable)
(object_term_abstraction names: (identifier) @variable.parameter)
(context_entry    name: (identifier) @variable.parameter)
(judgment_decl    name: (identifier) @function)
(judgment_argument name: (identifier) @variable.parameter)
(judgment_sort    name: (identifier) @type)
(judgment_sort    argument: (identifier) @type)
(judgment_rule    name: (identifier) @function)
; Typed holes.
(let_hole         name: (identifier) @variable.special)
(qiec_type_hole   name: (identifier) @type)
(typed_hole_decl  name: (identifier) @function)
; Theories, views, and models.
(theory_decl      name: (identifier) @type)
(theory_parameter name: (identifier) @variable.parameter)
(theory_parameter theory: (identifier) @type)
(theory_sort      name: (identifier) @type)
(theory_binder    names: (identifier) @variable.parameter)
(theory_operation name: (identifier) @function)
(theory_operation inputs: (identifier) @type)
(theory_operation output: (identifier) @type)
(theory_binder    sort: (identifier) @type)
(theory_include   theory: (identifier) @type)
(theory_sum       summands: (identifier) @type)
(theory_sum       shared: (identifier) @type)
(theory_instantiation theory: (identifier) @type)
(theory_argument  parameter: (identifier) @variable.parameter)
(theory_argument  theory: (identifier) @type)
(theory_argument  view: (identifier) @function)
(theory_renaming  theory: (identifier) @type)
(theory_hiding    theory: (identifier) @type)
(view_decl        name: (identifier) @function)
(view_decl        domain: (identifier) @type)
(view_decl        codomain: (identifier) @type)
(view_assumption  equations: (identifier) @function)
(model_decl       name: (identifier) @type)
(model_decl       theory: (identifier) @type)
(model_decl       source: (identifier) @type)
(model_decl       view: (identifier) @function)
(model_construction) @keyword
(model_interpretation symbol: (identifier) @property)
(vertex_kind_decl name: (identifier) @type)
(edge_kind_decl   name: (identifier) @type)
(edge_kind_decl   src: (identifier) @type)
(edge_kind_decl   tgt: (identifier) @type)
(encoder_decl     name: (identifier) @function)
(encoder_decl     signature: (identifier) @type)
(encoder_op_rule  op: (identifier) @function)
(decoder_decl     name: (identifier) @function)
(decoder_decl     signature: (identifier) @type)
(loss_decl        name: (identifier) @function)

; Pragmas.
(pragma_outer) @attribute
(pragma_inner) @attribute
(pragma_entry key: (identifier) @attribute)
((lexicon_pragma (pragma_entry key: (identifier) @_entry value: (identifier) @label))
  (#eq? @_entry "entry"))

; Identifier roles in expressions.
(expr_ident (identifier) @variable)
(let_var    (identifier) @variable)
(let_call   func: (identifier) @function.builtin)
(let_postfix member: (identifier) @property)
(let_postfix member: (identifier) @function.method "(")
(let_named_argument name: (identifier) @variable.parameter)
(let_bool)  @boolean
(let_unit)  @constant.builtin

; Sort-kind tokens highlight as type qualifiers.
(sort_kind) @type.qualifier

; ---------------------------------------------------------------------------
; literals
; ---------------------------------------------------------------------------

(integer)       @number
(float)         @number
(signed_number) @number
(string)        @string
(line_comment)  @comment
(block_comment) @comment.block
(doc_comment)   @comment.documentation
"""


def _quote_list(items: list[str]) -> str:
    """Format a sorted Scheme string-array for a ``@keyword`` capture."""
    rendered = "\n".join(
        '  "{}"'.format(item.replace("\\", "\\\\").replace('"', '\\"'))
        for item in sorted(items)
    )
    return f"[\n{rendered}\n]"


def _identifier_predicate(capture: str, items: set[str]) -> str:
    """Match named identifiers against a generated finite vocabulary."""
    rendered = "\n".join(
        '    "{}"'.format(item.replace("\\", "\\\\").replace('"', '\\"'))
        for item in sorted(items)
    )
    return f"((identifier) @{capture}\n  (#any-of? @{capture}\n{rendered}))"


def _queryable_literals(items: Set[str]) -> list[str]:
    """Keep literals Tree-sitter exposes as anonymous queryable nodes.

    A grammar literal wrapped by a named rule (for instance ``Type`` inside
    ``qiec_type_kind``) is present in grammar.json but intentionally absent
    from node-types.json. Its named wrapper receives a structural capture
    below; emitting the hidden literal in a query would make the query fail
    to compile.
    """
    node_types = json.loads(
        (REPO_ROOT / "grammars/qvr/src/node-types.json").read_text(encoding="utf-8")
    )
    anonymous = {
        node["type"]
        for node in node_types
        if isinstance(node, dict) and node.get("named") is False
    }
    return sorted(items & anonymous)


def render() -> str:
    keyword_lines = [
        "; ---------------------------------------------------------------------------",
        "; keywords (derived from grammar literals)",
        "; ---------------------------------------------------------------------------",
        "",
        _quote_list(_queryable_literals(KEYWORDS - SORT_KINDS)) + " @keyword",
        "",
        "; Sort kinds in structural-compression signatures.",
        _quote_list(_queryable_literals(SORT_KINDS)) + " @type.qualifier",
        "",
        "; ---------------------------------------------------------------------------",
        "; builtin types (constructor / param-kind heads)",
        "; ---------------------------------------------------------------------------",
        "",
        _quote_list(_queryable_literals(BUILTIN_TYPES)) + " @type.builtin",
        "",
        "; Registered distribution-family identifiers.",
        _identifier_predicate("type.builtin", set(DISTRIBUTION_FAMILIES)),
        "",
        "; ---------------------------------------------------------------------------",
        "; builtin functions (combinators, intrinsics)",
        "; ---------------------------------------------------------------------------",
        "",
        _quote_list(_queryable_literals(BUILTIN_FUNCTIONS)) + " @function.builtin",
        "",
        "; Checked pure builtins are identifiers rather than grammar literals.",
        _identifier_predicate("function.builtin", set(PURE_BUILTINS)),
        "",
        "; ---------------------------------------------------------------------------",
        "; operators",
        "; ---------------------------------------------------------------------------",
        "",
        _quote_list(_queryable_literals(OPERATORS)) + " @operator",
    ]
    return "\n".join([HEADER, *keyword_lines, "", NODE_PATTERNS])


def sync_textmate() -> None:
    """Generate checked identifier vocabularies in the existing TextMate template.

    The structural TextMate patterns remain curated. Distribution families,
    checked pure builtins, and the builtin types (the grammar's object-space
    constructors and sort words with the scalar types) use the same
    registries as Tree-sitter, the language server, and the REPL. Legacy combinators keep their existing
    TextMate classification when their grammar rule is not an expression head.
    """
    path = REPO_ROOT / "editors/vscode-qvr/syntaxes/qvr.tmLanguage.json"
    if not path.is_file():
        return
    grammar = json.loads(path.read_text(encoding="utf-8"))
    repository = grammar["repository"]
    combinators = {
        "ccg",
        "change_base",
        "curry_left",
        "curry_right",
        "dagger",
        "freeze",
        "lambek",
        "trace",
        "traverse",
    }
    for name, vocabulary in (
        ("distribution-family", set(DISTRIBUTION_FAMILIES)),
        ("builtin-function", set(BUILTIN_FUNCTIONS) | set(PURE_BUILTINS) | combinators),
        ("builtin-type", set(BUILTIN_TYPES) | set(SCALAR_TYPES)),
    ):
        repository[name]["match"] = (
            r"\b(?:" + "|".join(re.escape(word) for word in sorted(vocabulary)) + r")\b"
        )
    path.write_text(
        json.dumps(grammar, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> int:
    out = THIS_DIR / "highlights.scm"
    out.write_text(render(), encoding="utf-8")
    mirror = (
        REPO_ROOT
        / "editors"
        / "zed-extension-qvr"
        / "languages"
        / "qvr"
        / "highlights.scm"
    )
    if mirror.is_file():
        mirror.write_text(render(), encoding="utf-8")
    sync_textmate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
