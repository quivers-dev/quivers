/**
 * @file Quivers DSL grammar
 * @author Aaron Steven White <aaronstevenwhite@gmail.com>
 * @license MIT
 *
 * Surface invariants:
 *
 *   1. Python-style indented blocks everywhere (INDENT / DEDENT via
 *      external scanner; tree-sitter-python style).
 *   2. Declaration headers start ``KEYWORD NAMES``, followed by any
 *      construct-specific telescopes before ``: SIG``: static,
 *      template, and pattern binders use ``[...]``; value binders
 *      use ``(...)``. NAMES is a comma-separated identifier list
 *      wherever a declaration admits families (category / object /
 *      morphism). Each construct determines which lists it admits.
 *   3. ``[k=v, ...]`` option blocks carry every declaration-level
 *      knob (role, scale, level, semiring, effects, over, iid,
 *      via, ...). Option values admit signed numbers. Named option
 *      entries and their grammar position distinguish options from
 *      static binders and applications, such as ``f[A](x)``.
 *   4. Sized spaces use space application (``FinSet 3``,
 *      ``Real 28 28``); constructor keyword options use braces
 *      (``Real 1 {low=-1.0, high=1.0}``), distinct from declaration
 *      options and static telescopes.
 *   5. ``~`` is the only initializer marker; ``#!`` doc comments
 *      attach to every declaration kind.
 *   6. Every program step carries a leading keyword
 *      (sample / observe / marginalize / let / score / return);
 *      variable patterns are parenthesized tuples or a bare name.
 *   7. ``|-`` (or ``⊢``) is the only premises-to-conclusion
 *      turnstile, for top-level rules and deduction rules alike.
 *   8. Top-level ``define`` binds a morphism expression or a checked
 *      computation. Program-step ``let`` binds pure values, while
 *      ``let ... <-`` calls checked computations.
 */

/// <reference types="tree-sitter-cli/dsl" />
// @ts-check

const PREC = {
  trans_compose: 1,
  compose: 1,
  tensor: 2,
  postfix: 3,
  object_coproduct: 1,
  object_slash: 2,
  object_product: 3,
  object_apply: 4,
  let_or: 1,
  let_and: 2,
  let_compare: 3,
  let_compose: 4,
  let_tensor: 5,
  let_add: 6,
  let_mul: 7,
  let_unary: 8,
  let_postfix: 9,
};

module.exports = grammar({
  name: 'qvr',

  /* Spaces and tabs are extras: ``extras`` are consumed silently
   * everywhere. NEWLINE is NOT an extra; it's a real token managed
   * by the external scanner. Doc comments and line comments are
   * extras so the parser can ignore them between tokens, but the
   * scanner suppresses comment lines from INDENT/DEDENT tracking. */
  extras: $ => [
    /[ \t]+/,
    $.line_comment,
    $.block_comment,
  ],

  externals: $ => [
    $._newline,
    $._indent,
    $._dedent,
    $._eof,
  ],

  word: $ => $.identifier,

  conflicts: $ => [
    // ``morphism f : A -> B ~ g(x[y``: the index of an initializer's
    // argument, or a static argument of a morphism called inside it, as in
    // ``g(x[Real](h))``. The token after ``]`` decides.
    [$.let_var, $.qiec_type_name],
    [$.qiec_type_application, $.qiec_constructor_value],
    [$.qiec_shape_index, $.let_list],
    [$._let_atom, $.let_injection],
    [$.qiec_row_field, $.let_record_field],
    [$.qiec_index_name, $.let_var],
    [$.let_hole, $.qiec_type_hole],
    [$.qiec_row_field, $.let_injection],
    [$.qiec_record_type, $.let_record],
    [$.qiec_index_literal, $._numeric_literal],
    [$.qiec_type_name, $.let_lambda],
    // ``module M : S`` then a newline: a module specification, unless an
    // indented body follows.
    [$.module_spec, $._module_ascription],
    [$._qiec_type_expr, $.qiec_effectful_function_type],
    [$.qiec_constructor_value, $.let_var],
    [$._theory_term, $.theory_instantiation],
    [$.object_atom, $.object_features],
    // ``arc q -> s[x] [labels=...]``: a ``[`` after a state name opens
    // either the state's indices or the entry's option bracket, which the
    // next token decides
    [$._relation_state, $.relation_state_ref],
    [$.relation_decl, $.relation_spec],
    [$._relation_entry, $.relation_spec],
    // ``return (a : x`` opens a labeled return tuple or a value checked
    // against a type; the token after ``x`` decides
    [$.return_label_entry, $.let_var],
    // ``p[n`` in a draw opens a program's static arguments or an option
    // block; the ``(`` that must follow static arguments decides
    [$.qiec_type_name, $.option_entry],
    // ``let x :`` opens a let step stating its type or a draw over a plate
    // index; the ``=`` or ``<-`` after the type or index decides
    [$.let_step, $._var_pattern],
  ],


  rules: {
    // -----------------------------------------------------------------
    // top level
    // -----------------------------------------------------------------

    source_file: $ => seq(repeat($._top), optional($._dedent), $._eof),

    _list_newlines: $ => repeat1($._newline),

    /* Allow blank lines between top-level statements: the scanner
     * emits a NEWLINE for each, and we tolerate them here. */
    _top: $ => choice($._statement, $._newline),

    _relation_positions: $ => parenthesizedList($, field('positions', $.integer)),

    _relation_labels: $ => parenthesizedList($, field('labels', $.relation_label)),

    _string_graph_scope: $ => parenthesizedList($, field('scope', $.identifier)),

    _resume_parameters: $ => bracketedList($, '(', field('parameters', $._qiec_value), ')'),

    _handler_values: $ => bracketedList($, '(', field('values', $._qiec_value), ')'),

    _composition_params: $ => bracketedList($, '(', field('params', $.identifier), ')'),

    _enum_elements: $ => bracketedList($, '{', field('elements', choice($.identifier, $.string)), '}'),

    _contraction_inputs: $ => bracketedList($, '(', field('inputs', $.contraction_input), ')'),

    _rule_variables: $ => bracketedList($, '[', field('variables', $.identifier), ']'),

    _schema_parameters: $ => bracketedList($, '[', field('parameters', $.schema_parameter), ']'),

    _judgment_arguments: $ => bracketedList($, '(', field('arguments', $.judgment_argument), ')'),

    _judgment_schematic: $ => bracketedList($, '[', field('schematic', $.identifier), ']'),

    _syntax_params: $ => bracketedList($, '(', field('params', $.identifier), ')'),

    _constructor_binds: $ => bracketedList($, '(', field('binds', $.argument_variable), ')'),

    _sig_args: $ => bracketedList($, '(', field('sig_args', $.identifier), ')'),

    _effect_apply_args: $ => bracketedList($, '(', field('args', choice($._object_expr, $.object_sequence, $.object_scope, $._object_number)), ')'),

    _method_call_args: $ => parenthesizedList($, field('args', $.identifier)),

    _let_factor_cases: $ => bracketedList($, '{', field('cases', $.let_factor_case), '}'),

    _let_list_items: $ => bracketedList($, '[', $._let_arith, ']'),

    _let_indices: $ => bracketedList($, '[', field('indices', $._let_arith), ']'),

    _let_call_args: $ => parenthesizedList($, field('args', choice($.let_named_argument, $._let_arith))),

    _statement: $ => choice(
      $._declaration,
      $.export_decl,
      $.exported_decl,
      $.import_decl,
      $.open_decl,
      $.open_notation_decl,
      $.hole_decl,
      $.link_decl,
      $.share_decl,
      $.test_decl,
      $.property_decl,
      $.example_decl,
      $.experiment_decl,
      $.static_assert_decl,
      $.splice_decl,
      $.deriving_decl,
      $.pragma_outer,
      $.pragma_inner,
    ),

    /* A declaration introduces module-level names, and ``export`` may
     * precede it. Add every new declaration rule here. */
    _declaration: $ => choice(
      $.index_decl,
      $.index_map_decl,
      $.indexed_family_decl,
      $.effect_decl,
      $.effect_instance_decl,
      $.effect_law_owner_decl,
      $.effect_law_decl,
      $.scoped_operation_decl,
      $.handler_decl,
      $.computation_decl,
      $.distribution_decl,
      $.bijector_decl,
      $.record_decl,
      $.pattern_synonym_decl,
      $.interpretation_decl,
      $.relation_decl,
      $.relation_compose_decl,
      $.relation_transform_decl,
      $.score_binding_decl,
      $.string_graph_decl,
      $.composition_decl,
      $.category_decl,
      $.rule_decl,
      $.schema_decl,
      $.object_decl,
      $.morphism_decl,
      $.bundle_decl,
      $.program_decl,
      $.contraction_decl,
      $.define_decl,
      $.deduction_decl,
      $.deduction_signature_decl,
      $.lexicon_decl,
      $.judgment_decl,
      $.syntax_decl,
      $.encoder_decl,
      $.decoder_decl,
      $.loss_decl,
      $.meta_decl,
      $.notation_decl,
      $.signature_decl,
      $.family_spec,
      $.computation_spec,
      $.deduction_spec,
      $.program_spec,
      $.distribution_spec,
      $.module_spec,
      $.module_decl,
      $.implicit_decl,
      $.theory_decl,
      $.view_decl,
      $.model_decl,
      $.semiring_decl,
      $.typed_hole_decl,
    ),

    // -----------------------------------------------------------------
    // meta phase and deriving
    // -----------------------------------------------------------------

    /* ``meta`` places one declaration in the meta phase: it is checked
     * and evaluated at check time and is absent from the run-time module.
     * The words ``meta``, ``static``, ``assert``, ``deriving``, and ``via``
     * are contextual: each is a keyword only where its rule can start. */
    meta_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'meta',
      field('declaration', choice(
        $.computation_decl,
        $.indexed_family_decl,
        $.index_decl,
        $.import_decl,
      )),
    ),

    /* A Boolean value evaluated at check time; ``false`` fails the check. */
    static_assert_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'static',
      'assert',
      field('condition', $._qiec_value),
      $._newline,
    ),

    /* A top-level splice: the call runs at check time and the declarations
     * it returns are checked in place, like hand-written ones. */
    splice_decl: $ => seq(
      '$',
      field('generator', $.identifier),
      optional(seq(
        '[',
        field('static_arguments', $.qiec_static_argument),
        repeat(seq(',', field('static_arguments', $.qiec_static_argument))),
        ']',
      )),
      '(',
      optional(seq(
        field('arguments', $._qiec_value),
        repeat(seq(',', field('arguments', $._qiec_value))),
      )),
      ')',
      $._newline,
    ),

    deriving_clause: $ => seq(
      'deriving',
      '(',
      field('classes', $.deriving_class),
      repeat(seq(',', field('classes', $.deriving_class))),
      optional(','),
      ')',
    ),

    /* ``Eq``, ``Quote[Term via q]``: a class with its static arguments and
     * the meta computations after ``via`` that its handler receives. */
    deriving_class: $ => seq(
      field('name', $.identifier),
      optional(seq(
        '[',
        choice(
          seq(
            field('arguments', $.qiec_static_argument),
            repeat(seq(',', field('arguments', $.qiec_static_argument))),
            optional(seq(
              'via',
              field('morphisms', $.identifier),
              repeat(seq(',', field('morphisms', $.identifier))),
            )),
          ),
          seq(
            'via',
            field('morphisms', $.identifier),
            repeat(seq(',', field('morphisms', $.identifier))),
          ),
        ),
        ']',
      )),
    ),

    /* Deriving for a family declared elsewhere, including the families a
     * declaration generates, such as a deduction's item family. */
    deriving_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      field('clause', $.deriving_clause),
      'for',
      field('family', $.identifier),
      $._newline,
    ),

    // -----------------------------------------------------------------
    // QIEC declarations
    // -----------------------------------------------------------------

    /* Closed user index sorts. Constructor arguments name their recursive
     * index sorts, e.g. ``index Nat = Z | S(Nat)``. The equals sign
     * preserves ``map`` as an ordinary sort name. */
    index_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'index',
      field('name', choice($.identifier, alias('map', $.identifier))),
      '=',
      field('constructors', $.qiec_index_constructor),
      repeat(seq('|', field('constructors', $.qiec_index_constructor))),
      $._newline,
    ),

    qiec_index_constructor: $ => seq(
      field('name', $.identifier),
      optional(seq(
        '(',
        field('arguments', $.qiec_index_sort),
        repeat(seq(',', field('arguments', $.qiec_index_sort))),
        ')',
      )),
    ),

    index_map_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'index', 'map',
      field('name', $.identifier),
      ':',
      field('source', $.qiec_user_index_sort),
      '->',
      field('target', $.qiec_user_index_sort),
      $._newline,
      $._indent,
      repeat1(choice(field('clauses', $.qiec_index_map_clause), $._newline)),
      $._dedent,
    ),

    qiec_index_map_clause: $ => seq(
      field('constructor', $.identifier),
      optional(seq('(', field('parameters', commaSep1($.identifier)), ')')),
      '=>',
      field('body', $._qiec_index_term),
      $._newline,
    ),

    /* Family parameters and refinable indices deliberately use different
     * delimiters. Static parameters live in ``[...]``; indices live in
     * ``(...)`` and are marked refinable by the lowering boundary. */
    indexed_family_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'family',
      field('name', $.identifier),
      optional(field('parameters', $.qiec_static_telescope)),
      optional(field('indices', $.qiec_index_telescope)),
      ':',
      field('kind', $.qiec_type_kind),
      optional(field('deriving', $.deriving_clause)),
      $._newline,
      $._indent,
      repeat1(choice(field('constructors', $.qiec_constructor_decl), $._newline)),
      $._dedent,
    ),

    qiec_constructor_decl: $ => seq(
      'constructor',
      field('name', $.identifier),
      optional(field('binders', $.qiec_static_telescope)),
      ':',
      $._qiec_signature,
      $._newline,
    ),

    effect_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'effect',
      field('name', $.identifier),
      optional(field('binders', $.qiec_static_telescope)),
      $._newline,
      $._indent,
      repeat1(choice(field('operations', $.qiec_operation_decl), $._newline)),
      $._dedent,
    ),

    qiec_operation_decl: $ => seq(
      field('name', $.identifier),
      optional(field('binders', $.qiec_static_telescope)),
      ':',
      $._qiec_signature,
      $._newline,
    ),

    /* The signature of a family constructor or an effect operation:
     * ``Cons[m : Nat] : A, Vec[A](m) -> Vec[A](S(m))``, ``get : S``. An
     * argument is any type but a function type, which is parenthesized; a
     * function-typed result follows the arrow unparenthesized. */
    _qiec_signature: $ => arity(
      field('arguments', $._qiec_arity_entry),
      field('result', $._qiec_type_expr),
      field('result', $._qiec_arity_entry),
    ),

    _qiec_arity_entry: $ => prec(1, choice(
      $._qiec_value_type,
      $.qiec_product_type,
      $.qiec_sum_type,
    )),

    effect_instance_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'instance',
      field('name', $.identifier),
      ':',
      field('effect', $.qiec_effect_ref),
      $._newline,
    ),

    effect_law_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'effect_law',
      field('name', choice($.identifier, alias('for', $.identifier))),
      field('options', $.option_block),
      $._newline,
    ),

    effect_law_owner_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'effect_law',
      'for',
      field('owner', $.identifier),
      $._newline,
      $._indent,
      repeat1(choice(field('estimators', $.effect_site_estimator), $._newline)),
      $._dedent,
    ),

    effect_site_estimator: $ => seq(
      'estimator',
      field('name', $.identifier),
      'at',
      field('site', $.string),
      '=',
      field('method', $.identifier),
      $._newline,
    ),

    scoped_operation_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'scoped_operation',
      field('name', $.identifier),
      field('options', $.option_block),
      $._newline,
    ),

    /* A handler's parameters follow its answer type: ``with (s : S)`` declares
     * typed binders that every clause reads, that an installation gives values
     * for, and that each ``resume`` may give anew. */
    handler_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'handler',
      field('name', $.identifier),
      optional(field('binders', $.qiec_static_telescope)),
      'for',
      field('effect', $.qiec_effect_ref),
      ':',
      field('input', $._qiec_value_type),
      '->',
      choice(
        prec(10, seq(
          field('output', $._qiec_type_expr),
          optional($._qiec_handler_parameters),
          field('options', $.qiec_handler_options),
        )),
        seq(
          field('output', $._qiec_type_expr),
          optional($._qiec_handler_parameters),
        ),
      ),
      $._newline,
      $._indent,
      repeat1(choice(field('clauses', $._qiec_handler_clause), $._newline)),
      $._dedent,
    ),

    _qiec_handler_parameters: $ => seq(
      'with',
      bracketedList($, '(', field('parameters', $.qiec_value_parameter), ')'),
    ),

    qiec_handler_options: $ => seq(
      field('entries', $.qiec_handler_first_option),
      repeat(seq(',', field('entries', $.qiec_handler_option))),
      optional(','),
      ']',
    ),

    /* The opening bracket and first key form one lexical token. This keeps
     * ``A [coverage=total]`` disjoint from the type application ``A[T]``
     * without imposing whitespace-sensitive parsing. */
    qiec_handler_first_option: $ => choice(
      seq(
        alias(token(/\[[ \t]*coverage/), $.qiec_handler_coverage_key),
        '=',
        field('coverage', choice('total', 'partial')),
      ),
      seq(
        alias(token(/\[[ \t]*forwards/), $.qiec_handler_forwards_key),
        '=',
        field('forwards', choice('unknown', 'none')),
      ),
      seq(
        alias(token(/\[[ \t]*introduces/), $.qiec_handler_introduces_key),
        '=',
        field('introduced', $.qiec_effect_row),
      ),
      seq(
        alias(token(/\[[ \t]*implementation/), $.qiec_handler_implementation_key),
        '=',
        field('implementation', choice('authored', 'foreign')),
      ),
    ),

    qiec_handler_option: $ => choice(
      seq('coverage', '=', field('coverage', choice('total', 'partial'))),
      seq('forwards', '=', field('forwards', choice('unknown', 'none'))),
      seq('introduces', '=', field('introduced', $.qiec_effect_row)),
      seq(
        'implementation',
        '=',
        field('implementation', choice('authored', 'foreign')),
      ),
    ),

    _qiec_handler_clause: $ => choice(
      $.qiec_handler_return_clause,
      $.qiec_handler_operation_clause,
    ),

    /* What the handler does with a value the handled computation returns.
     * At most one per handler; the checker enforces that. */
    qiec_handler_return_clause: $ => seq(
      'return',
      field('binder', $.qiec_local_binding),
      '=>',
      $._newline,
      $._indent,
      field('body', $._qiec_computation),
      $._dedent,
    ),

    /* One operation. The body form binds the operation's static and value
     * arguments and may invoke ``resume``; the bodiless form is a signature
     * for a handler whose implementation is supplied at runtime, which the
     * declaration must mark ``implementation=foreign``. */
    qiec_handler_operation_clause: $ => seq(
      field('operation', $.identifier),
      optional(field('binders', $.qiec_static_telescope)),
      optional(seq(
        '(',
        optional(seq(
          field('parameters', $.qiec_local_binding),
          repeat(seq(',', field('parameters', $.qiec_local_binding))),
          optional(','),
        )),
        ')',
      )),
      'resumes',
      field('grade', choice($.qiec_resumption_grade, $.qiec_resumption_interval)),
      choice(
        $._newline,
        seq(
          '=>',
          $._newline,
          $._indent,
          field('body', choice($._qiec_computation, $.qiec_weighted_total)),
          $._dedent,
        ),
      ),
    ),

    qiec_weighted_total: $ => seq(
      'resume', '[', optional(commaSep1(field('responses', $._qiec_value))), ']',
      'using', '(', field('addition', $.identifier), ',', field('action', $.identifier), ')',
      $._newline,
    ),

    qiec_resumption_grade: _ => choice('0', 'aff', '1', 'omega'),
    qiec_resumption_interval: $ => seq(
      '[', field('lower', $.integer), ',', field('upper', $.integer), ']',
    ),

    /* ``define`` remains the language's binding keyword. The typed
     * computation header makes this alternative disjoint from the existing
     * morphism-expression ``define NAME = EXPR`` form. */
    computation_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'define',
      field('name', $.identifier),
      optional(field('binders', $.qiec_static_telescope)),
      optional($._qiec_value_parameters),
      ':',
      field('result', $._qiec_type_expr),
      field('row', $.qiec_effect_row),
      '=',
      $._newline,
      $._indent,
      field('body', $._qiec_computation),
      $._dedent,
      optional(seq(
        'where',
        $._newline,
        $._indent,
        repeat1(choice(field('locals', $.computation_decl), $._newline)),
        $._dedent,
      )),
    ),

    /* ``distribution AR[n : Nat](phi : Real, sigma : Real) [sigma=positive] : Real[Fin n]``
     * declares a distribution family. The options give the support and
     * each parameter's constraint; the indented ``define`` members give
     * its density, sampler, and optional tails, quantile, and moments, and
     * see the family's parameters. The word ``distribution`` is a keyword
     * only where a declaration can start. */
    distribution_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'distribution',
      field('name', $.identifier),
      optional(field('binders', $.qiec_static_telescope)),
      $._qiec_value_parameters,
      optional(field('options', $.option_block)),
      ':',
      field('result', $._qiec_type_expr),
      $._newline,
      optional($._list_newlines),
      $._indent,
      optional($._list_newlines),
      field('members', $.computation_decl),
      repeat(choice(field('members', $.computation_decl), $._newline)),
      $._dedent,
    ),

    /* ``bijector Shift(loc : Real) [domain=real] : Real -> Real`` declares
     * a bijector; its type is the function type from its domain to its
     * codomain, and its ``define`` members give ``forward``, ``inverse``,
     * and ``log_abs_det_jacobian``. The word ``bijector`` is a keyword
     * only where a declaration can start, so draw arguments named
     * ``bijector`` stay names. */
    bijector_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'bijector',
      field('name', $.identifier),
      optional(field('binders', $.qiec_static_telescope)),
      $._qiec_value_parameters,
      optional(field('options', $.option_block)),
      ':',
      field('type', $.qiec_function_type),
      $._newline,
      $._indent,
      repeat1(choice(field('members', $.computation_decl), $._newline)),
      $._dedent,
    ),

    /* ``record WorldModel {facts : Facts, prior : Real}`` names a record
     * type; the brackets bind the row and type variables it is over. */
    record_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'record',
      field('name', $.identifier),
      optional(field('binders', $.qiec_static_telescope)),
      field('type', $.qiec_record_type),
      $._newline,
    ),

    // A closed interpretation names existing computations for the
    // deduction's rule constructors and lexical axiom slots.
    interpretation_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'interpret',
      field('name', $.identifier),
      optional(field('options', $.option_block)),
      ':',
      field('deduction', $.identifier),
      '->',
      field('carrier', $._qiec_type_expr),
      $._newline,
      $._indent,
      repeat1(choice(field('clauses', $.interpretation_clause), $._newline)),
      $._dedent,
    ),

    interpretation_clause: $ => seq(
      field('constructor_kind', $.interpretation_clause_kind),
      field('constructor', $.identifier),
      '=',
      field('operation', $.identifier),
      $._newline,
    ),

    interpretation_clause_kind: _ => choice('rule', 'axiom'),


    /* A primitive relation. ``states=N`` numbers the states 0..N-1;
     * without it the body declares named states. ``from "PATH"`` reads
     * the arcs from a table that an ``entries`` or ``arcs`` clause
     * describes. The optional parts are hidden rules so that every
     * declaration without them keeps its parse tree. */
    relation_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'relation',
      field('name', $.identifier),
      choice(
        seq(
          optional(bracketedList($, '[', field('parameters', $.qiec_index_binder), ']')),
          '[', 'algebra', '=', field('algebra', $.relation_algebra),
          optional($._relation_state_count), ']',
          optional($._relation_source),
          $._newline,
          $._indent,
          repeat1(choice(field('entries', $._relation_entry), $._newline)),
          $._dedent,
        ),
        seq('=', field('template', $.identifier),
          bracketedList($, '[', field('actuals', choice($.integer, $.identifier)), ']'),
          $._newline),
      ),
    ),

    _relation_state_count: $ => seq(',', 'states', '=', field('states', $.integer)),

    _relation_source: $ => seq(
      'from', field('source', $.string), optional(field('pin', $.content_pin)),
    ),

    relation_compose_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'relation',
      field('name', $.identifier),
      '=', 'compose', '(', field('left', $._relation_operand),
      ',', field('right', $._relation_operand), ')',
      $._newline,
    ),

    /* An operand of a recipe is a relation's name or, nested to any depth,
     * another recipe, which elaborates as a named intermediate would. */
    _relation_operand: $ => choice(
      $.identifier,
      // a relation may be named like a recipe; before `,` or `)` the
      // word names it, before `(` it starts a nested recipe
      alias(choice(
        'invert', 'trim', 'closure', 'project', 'condition', 'auto_intersect',
        'union', 'concatenate', 'intersect', 'join', 'compose', 'instantiate', 'support',
      ), $.identifier),
      $.relation_unary_recipe,
      $.relation_projection_recipe,
      $.relation_instance_recipe,
      $.relation_conditioning_recipe,
      $.relation_auto_intersection_recipe,
      $.relation_binary_recipe,
      $.relation_join_recipe,
      $.relation_compose_recipe,
    ),

    relation_compose_recipe: $ => seq(
      'compose', '(', field('left', $._relation_operand),
      ',', field('right', $._relation_operand), ')',
    ),

    relation_transform_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'relation', field('name', $.identifier), '=',
      field('recipe', choice(
        $.relation_unary_recipe,
        $.relation_projection_recipe,
        $.relation_instance_recipe,
        $.relation_conditioning_recipe,
        $.relation_auto_intersection_recipe,
        $.relation_binary_recipe,
        $.relation_join_recipe,
      )),
      $._newline,
    ),

    relation_unary_recipe: $ => seq(
      field('operation', $.relation_unary_operation),
      '(', field('source', $._relation_operand), ')',
    ),

    relation_unary_operation: _ => choice('invert', 'trim', 'closure', 'support'),

    relation_projection_recipe: $ => seq(
      'project', '(', field('source', $._relation_operand), ',',
      $._relation_positions, ')',
    ),

    relation_instance_recipe: $ => seq(
      'instantiate', '(', field('source', $._relation_operand), ',',
      field('namespace', $.string), ')',
    ),

    relation_conditioning_recipe: $ => seq(
      'condition', '(', field('source', $._relation_operand), ',',
      field('positions', $.integer), ',',
      field('word', $.relation_conditioning_word), ')',
    ),

    relation_conditioning_word: $ => parenthesizedList($, field('symbols', $.integer)),

    relation_auto_intersection_recipe: $ => seq(
      'auto_intersect', '(', field('source', $._relation_operand), ',',
      field('positions', $.integer), ',', field('positions', $.integer), ')',
    ),

    relation_binary_recipe: $ => seq(
      field('operation', $.relation_binary_operation),
      '(', field('source', $._relation_operand), ',',
      field('other', $._relation_operand), ')',
    ),

    relation_binary_operation: _ => choice('union', 'concatenate', 'intersect'),

    relation_join_recipe: $ => seq(
      'join', '(', field('source', $._relation_operand), ',',
      field('other', $._relation_operand), ',',
      field('positions', $.integer), ',', field('positions', $.integer),
      optional(seq(',', 'keep_shared', '=', field('keep_shared', $.let_bool))), ')',
    ),

    relation_algebra: _ => choice('markov', 'logprob'),

    _relation_entry: $ => choice(
      $.relation_tape_decl,
      $.relation_boundary_decl,
      $.relation_arc_decl,
      $.relation_state_decl,
      $.relation_schema,
      $.relation_table_decl,
    ),

    /* ``state q, s[x : Sigma, k : 0..3]`` declares named states and
     * families of states indexed by symbols and integers. */
    relation_state_decl: $ => seq(
      'state', commaSep1(field('states', $.relation_state)), $._newline,
    ),

    relation_state: $ => seq(
      field('name', $.identifier), optional($._relation_state_binders),
    ),

    _relation_state_binders: $ => bracketedList($, '[', field('binders', $.relation_state_binder), ']'),

    relation_state_binder: $ => seq(
      field('name', $.identifier), ':', field('domain', $._relation_domain),
    ),

    _relation_domain: $ => choice($.identifier, $.relation_range, $.relation_vector_domain),

    relation_vector_domain: $ => seq(
      field('alphabet', $.identifier), '[', 'Fin', field('extent', $._relation_extent), ']',
    ),

    _relation_extent: $ => choice($.integer, $.identifier),

    relation_range: $ => seq(
      field('low', $._relation_extent), '..', field('high', $._relation_extent),
    ),

    /* ``for x : A, y : B when GUARD`` repeats its indented entries for
     * every binding the guard accepts, the first binder varying slowest. */
    relation_schema: $ => seq(
      'for', commaSep1(field('binders', $.relation_schema_binder)),
      optional(seq('when', field('guard', $._relation_guard))),
      $._newline,
      $._indent,
      repeat1(choice(field('entries', $._relation_schema_entry), $._newline)),
      $._dedent,
    ),

    _relation_schema_entry: $ => choice(
      $.relation_boundary_decl,
      $.relation_arc_decl,
      $.relation_schema,
    ),

    relation_schema_binder: $ => seq(
      field('name', $.identifier), ':', field('domain', $._relation_domain),
    ),

    _relation_guard: $ => choice(
      $.relation_guard_or,
      $.relation_guard_and,
      $.relation_guard_not,
      $.relation_guard_compare,
      $.relation_guard_member,
      $.relation_guard_group,
    ),

    relation_guard_or: $ => prec.left(1, seq(
      field('left', $._relation_guard), '||', field('right', $._relation_guard),
    )),

    relation_guard_and: $ => prec.left(2, seq(
      field('left', $._relation_guard), '&&', field('right', $._relation_guard),
    )),

    relation_guard_not: $ => prec(3, seq('not', field('operand', $._relation_guard))),

    relation_guard_compare: $ => seq(
      field('left', $._relation_term),
      field('operator', $.relation_compare_operator),
      field('right', $._relation_term),
    ),

    relation_compare_operator: _ => choice('==', '!=', '<', '<=', '>', '>='),

    relation_guard_member: $ => seq(
      field('element', $._relation_term), 'in', field('set', $.identifier),
    ),

    relation_guard_group: $ => seq('(', field('guard', $._relation_guard), ')'),

    /* Keep the original offset node for the additive level. */
    _relation_term: $ => choice(
      $.identifier, $.string, $.integer, $.relation_offset, $.relation_product,
      $.relation_term_group, $.relation_call, $.relation_vector, $.relation_component,
    ),

    relation_offset: $ => prec.left(4, seq(
      field('base', $._relation_term),
      field('operator', $.relation_offset_operator),
      field('offset', $._relation_term),
    )),

    relation_offset_operator: _ => choice('+', '-'),

    relation_product: $ => prec.left(5, seq(
      field('left', $._relation_term),
      field('operator', $.relation_product_operator),
      field('right', $._relation_term),
    )),

    relation_product_operator: _ => choice('*', '/', '%'),

    relation_term_group: $ => seq('(', field('term', $._relation_term), ')'),

    relation_call: $ => seq(
      field('function', $.identifier),
      parenthesizedList($, field('arguments', $._relation_term)),
    ),

    relation_vector: $ => choice(
      seq('[', ']'), bracketedList($, '[', field('elements', $._relation_term), ']'),
    ),

    relation_component: $ => seq(
      field('vector', $.identifier), '[', field('index', $._relation_term), ']',
    ),

    relation_state_ref: $ => seq(field('name', $.identifier), $._relation_indices),

    _relation_indices: $ => bracketedList($, '[', field('indices', $._relation_term), ']'),

    relation_indexed_weight: $ => seq(field('name', $.identifier), $._relation_indices),

    _relation_state: $ => choice($.integer, $.identifier, $.relation_state_ref),

    _relation_weight: $ => choice($.identifier, $.relation_indexed_weight, $.signed_number),

    /* ``entries [...]`` reads one accepting path per row of the file;
     * ``arcs [...]`` reads one arc per row. */
    relation_table_decl: $ => seq(
      field('form', $.relation_table_form),
      field('options', $.option_block),
      $._newline,
    ),

    relation_table_form: _ => choice('entries', 'arcs'),

    relation_tape_decl: $ => seq(
      field('direction', $.relation_tape_direction),
      field('alphabet', $.identifier),
      $._newline,
    ),

    relation_tape_direction: _ => choice('input', 'output'),

    relation_boundary_decl: $ => seq(
      field('boundary', $.relation_boundary_kind),
      field('state', $._relation_state),
      '[', 'weight', '=', field('weight', $._relation_weight), ']',
      $._newline,
    ),

    relation_boundary_kind: _ => choice('initial', 'final'),

    relation_arc_decl: $ => seq(
      'arc', field('source', $._relation_state), '->', field('target', $._relation_state),
      '[', 'labels', '=',
      $._relation_labels,
      ',', 'weight', '=', field('weight', $._relation_weight),
      ']',
      $._newline,
    ),

    relation_label: $ => choice($.integer, 'eps', $.identifier, $.string),

    relation_score_operation: _ => choice(
      'pair_weight', 'conditional_log_prob', 'path_entropy', 'expected_path_cost',
    ),

    string_graph_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'string_graph', field('name', $.identifier),
      $._newline,
      $._indent,
      repeat1(choice(
        field('variables', $.string_graph_variable),
        field('factors', $.string_graph_factor),
        $._newline,
      )),
      $._dedent,
    ),

    string_graph_variable: $ => seq(
      'variable', field('name', $.identifier),
      ':', field('alphabet', $.identifier),
      optional(seq('[', 'observed', '=', field('observed', $.string_graph_observation), ']')),
      $._newline,
    ),

    /* A fixed word's symbols, each an index into the variable's alphabet
     * or, for an enumerated alphabet, a symbol name: ``(0, 1)``, ``(a, b)``,
     * or ``("ʃ", a)``. */
    string_graph_observation: $ => parenthesizedList(
      $,
      field('symbols', choice($.integer, $.identifier, $.string)),
    ),

    string_graph_factor: $ => seq(
      'factor', field('relation', $.identifier),
      $._string_graph_scope,
      $._newline,
    ),

    string_graph_score_operation: _ => choice('tree_partition', 'tree_log_prob'),

    // A typed binding elaborates a fixed query to a checked computation.
    // A morphism binding has no result annotation; an authored computation
    // must declare an effect row before its indented body.
    score_binding_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'define',
      field('name', $.identifier),
      ':',
      field('result', $.qiec_type_name),
      '=',
      choice(
        seq(
          field('relation_operation', $.relation_score_operation),
          '(', optional(field('relation', $.identifier)), ')',
        ),
        seq(
          field('graph_operation', $.string_graph_score_operation),
          '(', optional(field('graph', $.identifier)), ')',
        ),
      ),
      $._newline,
    ),

    _qiec_value_parameters: $ => parenthesizedList($, field('parameters', choice(
      $.qiec_value_parameter,
      $.qiec_module_parameter,
      $.qiec_implicit_module_parameter,
    ))),

    /* ``module`` starts a module parameter, so a value parameter named
     * ``module`` is read as a name when a colon follows it. */
    qiec_value_parameter: $ => seq(
      field('name', choice($.identifier, alias('module', $.identifier))),
      ':',
      field('type', $._qiec_type_expr),
    ),

    // -----------------------------------------------------------------
    // QIEC static language
    // -----------------------------------------------------------------

    qiec_static_telescope: $ => bracketedList($, '[', field('binders', $._qiec_static_binder), ']'),

    _qiec_static_binder: $ => choice(
      $.qiec_type_binder,
      $.qiec_index_binder,
      $.qiec_effect_binder,
      $.qiec_row_predicate,
    ),

    /* ``r ++ s ~ t`` states that the disjoint rows ``r`` and ``s`` make up
     * ``t``; ``{l : T} <= r`` that every entry of the left row is in ``r``. */
    qiec_row_predicate: $ => seq(
      field('left', $._qiec_row_operand),
      choice(
        seq('++', field('right', $._qiec_row_operand), '~', field('result', $._qiec_row_operand)),
        seq('<=', field('larger', $._qiec_row_operand)),
      ),
    ),

    _qiec_row_operand: $ => choice($.identifier, $.qiec_record_type),

    qiec_type_binder: $ => seq(
      field('name', $.identifier),
      ':',
      field('kind', choice($.qiec_type_kind, $.qiec_row_kind)),
    ),

    qiec_effect_binder: $ => seq(
      field('name', $.identifier),
      ':',
      field('kind', $.qiec_effect_kind),
    ),

    qiec_index_binder: $ => seq(
      field('name', $.identifier),
      ':',
      field('sort', $.qiec_index_sort),
    ),

    qiec_index_telescope: $ => bracketedList($, '(', field('binders', $.qiec_index_binder), ')'),

    qiec_type_kind: _ => 'Type',

    /* The kind of the types with finitely many values. */
    qiec_finite_kind: _ => 'FinSet',
    qiec_row_kind: _ => 'Row',
    qiec_effect_kind: _ => 'Effect',

    qiec_index_sort: $ => choice(
      alias('Nat', $.qiec_nat_sort),
      seq(
        alias('Shape', $.qiec_shape_sort),
        optional(seq('[', field('rank', $.integer), ']')),
      ),
      seq(
        alias('Context', $.qiec_context_sort),
        '[',
        field('signature', $.identifier),
        ']',
      ),
      $.qiec_user_index_sort,
    ),

    /* ``S[n]`` restricts a sort of a syntax to the terms whose free
     * variables all lie below ``n``; ``S[n, h]`` gives one bound for each
     * sort of variables such a term can hold. */
    qiec_user_index_sort: $ => seq(
      field('name', $.identifier),
      optional(seq('[', commaSep1(field('scope', $.identifier)), optional(','), ']')),
    ),

    _qiec_type_expr: $ => choice(
      $.qiec_type_hole,
      $.qiec_function_type,
      $.qiec_effectful_function_type,
      $.qiec_product_type,
      $.qiec_sum_type,
      $.qiec_type_application,
      $.qiec_type_name,
      $.qiec_type_paren,
      $.qiec_record_type,
      $.qiec_variant_type,
      $.qiec_fin_type,
      $.qiec_tensor_type,
    ),

    /* Records and variants share one row syntax: entries ``label : T``,
     * where a bare label carries ``Unit``, and an optional tail ``| r``. A
     * field of a ``record`` declaration may give a default, ``label : T =
     * EXPR``, which a record value at that type may omit. */
    qiec_record_type: $ => seq('{', optional($._qiec_row), '}'),
    qiec_variant_type: $ => seq('<', optional($._qiec_row), '>'),

    _qiec_row: $ => choice(
      seq(
        field('fields', $.qiec_row_field),
        repeat(seq(',', field('fields', $.qiec_row_field))),
        optional(seq('|', field('tail', $.identifier))),
      ),
      seq('|', field('tail', $.identifier)),
    ),

    qiec_row_field: $ => seq(
      field('label', $.identifier),
      optional(seq(':', field('type', $._qiec_type_expr))),
      optional(seq('=', field('default', $._let_arith))),
    ),

    /* A type that is not a function, product or sum. In an arity a type
     * before ``->`` is a whole argument, so the arrow ends the arity rather
     * than continuing a function type; a function-typed argument is
     * parenthesized. */
    _qiec_value_type: $ => prec(1, choice(
      $.qiec_type_hole,
      $.qiec_type_application,
      $.qiec_type_name,
      $.qiec_type_paren,
      $.qiec_record_type,
      $.qiec_variant_type,
      $.qiec_fin_type,
      $.qiec_tensor_type,
    )),

    qiec_function_type: $ => prec.right(1, seq(
      field('parameter', $._qiec_type_expr),
      '->',
      field('result', $._qiec_type_expr),
    )),

    /* ``A -> B !{e}``: the row is what applying the function performs. In a
     * computation's result position the row after an arrow may instead be
     * the computation's own; the parser keeps both readings until one
     * fails, so ``: A -> B !{} =`` is a pure function result. */
    qiec_effectful_function_type: $ => seq(
      field('function', $.qiec_function_type),
      field('row', $.qiec_effect_row),
    ),

    /* Products bind tighter than sums, and both tighter than ``->``:
     * ``A * B + C -> D`` is ``((A * B) + C) -> D``. */
    qiec_product_type: $ => prec.left(3, seq(
      field('left', choice($._qiec_type_expr, $.qiec_index_literal)),
      '*',
      field('right', choice($._qiec_type_expr, $.qiec_index_literal)),
    )),

    /* ``A + B``: the positional sum of finite types, its summands in
     * written order. ``A + B + C`` has three summands; a parenthesized sum
     * is one summand, so ``(A + B) + C`` has two. */
    qiec_sum_type: $ => prec.left(2, seq(
      field('left', choice($._qiec_type_expr, $.qiec_index_literal)),
      '+',
      field('right', choice($._qiec_type_expr, $.qiec_index_literal)),
    )),

    qiec_type_application: $ => prec(4, seq(
      field('constructor', $.identifier),
      choice(
        seq(
          '[',
          field('arguments', $.qiec_static_argument),
          repeat(seq(',', field('arguments', $.qiec_static_argument))),
          optional(','),
          ']',
          optional(seq(
            '(',
            field('indices', $._qiec_index_term),
            repeat(seq(',', field('indices', $._qiec_index_term))),
            optional(','),
            ')',
          )),
        ),
        seq(
          '(',
          field('indices', $._qiec_index_term),
          repeat(seq(',', field('indices', $._qiec_index_term))),
          optional(','),
          ')',
        ),
      ),
    )),

    /* A static argument is a type, an effect, or an index. Types and
     * effects share the type syntax and are told apart by the binder they
     * fill; a bare integer is an index literal, so a computation with a
     * ``Nat`` binder can be applied to a literal extent. */
    qiec_static_argument: $ => field('value', choice(
      $._qiec_type_expr,
      $.qiec_index_literal,
    )),
    qiec_type_name: $ => field('name', $.identifier),
    qiec_type_paren: $ => seq('(', field('type', $._qiec_type_expr), ')'),

    /* ``Fin n``: the positions ``0`` to ``n - 1``, a tensor's positional
     * axis. The extent is atomic, so ``Fin (n + 1)`` has ``n + 1``
     * positions and ``Fin n + Fin m`` is a sum of two types. ``Real[Fin 3, Fin 2]`` is a 3-by-2 array read by position;
     * ``Real[World]`` is read by the values of the finite type ``World``,
     * as the type application ``Real[World]`` with a saturated head. */
    qiec_fin_type: $ => seq('Fin', field('extent', $._qiec_index_atom)),

    /* A tensor of a compound element type: ``(Pair[Int])[World]``. */
    qiec_tensor_type: $ => prec.left(seq(
      field('element', choice($.qiec_type_paren, $.qiec_tensor_type)),
      '[',
      field('axes', $._qiec_type_expr),
      repeat(seq(',', field('axes', $._qiec_type_expr))),
      optional(','),
      ']',
    )),

    _qiec_index_term: $ => choice(
      $._qiec_index_atom,
      $.qiec_index_binary,
    ),

    _qiec_index_atom: $ => choice(
      $.qiec_index_application,
      $.qiec_index_name,
      $.qiec_index_literal,
      $.qiec_shape_index,
      $.qiec_index_paren,
    ),

    /* ``n + 1``, ``2 * n * m``: size arithmetic, ``*`` binding tighter
     * than ``+``; the same terms as ``nat_add(n, 1)`` and
     * ``nat_mul(nat_mul(2, n), m)``. */
    qiec_index_binary: $ => choice(
      prec.left(1, seq(
        field('left', $._qiec_index_term),
        field('op', '+'),
        field('right', $._qiec_index_term),
      )),
      prec.left(2, seq(
        field('left', $._qiec_index_term),
        field('op', '*'),
        field('right', $._qiec_index_term),
      )),
    ),

    qiec_index_paren: $ => seq('(', field('term', $._qiec_index_term), ')'),

    qiec_index_application: $ => seq(
      field('constructor', $.identifier),
      '(',
      field('arguments', $._qiec_index_term),
      repeat(seq(',', field('arguments', $._qiec_index_term))),
      optional(','),
      ')',
    ),

    qiec_index_name: $ => field('name', $.identifier),
    qiec_index_literal: $ => field('value', $.integer),
    qiec_shape_index: $ => seq(
      '[',
      optional(seq(
        field('dimensions', $._qiec_index_term),
        repeat(seq(',', field('dimensions', $._qiec_index_term))),
        optional(','),
      )),
      ']',
    ),

    qiec_effect_ref: $ => seq(
      field('name', $.identifier),
      optional(seq(
        '[',
        field('arguments', $.qiec_static_argument),
        repeat(seq(',', field('arguments', $.qiec_static_argument))),
        optional(','),
        ']',
      )),
    ),

    qiec_effect_row: $ => seq('!', field('row', $.qiec_effect_row_literal)),

    qiec_effect_row_literal: $ => seq(
      '{',
      optional(choice(
        seq(
          field('entries', $.qiec_row_entry),
          repeat(seq(',', field('entries', $.qiec_row_entry))),
          optional($._qiec_row_tail),
        ),
        $._qiec_row_tail,
      )),
      '}',
    ),

    _qiec_row_tail: $ => seq(
      '|',
      field('tail', $.identifier),
      optional(seq(
        'lacks',
        field('lacks', $.identifier),
        repeat(seq(',', field('lacks', $.identifier))),
      )),
    ),

    qiec_row_entry: $ => field('name', $.identifier),

    // -----------------------------------------------------------------
    // QIEC value and computation terms
    // -----------------------------------------------------------------

    _qiec_computation: $ => choice(
      $.qiec_bind_computation,
      $.qiec_pure_binding,
      $.qiec_sequence_computation,
      $.qiec_return_computation,
      $.qiec_handle_computation,
      $.qiec_instance_computation,
      $.qiec_case_computation,
      $.qiec_if_computation,
      $.qiec_perform_computation,
      $.qiec_call_computation,
      $.qiec_resume_computation,
    ),

    /* A pure binding names a serializable expression; the monadic form
     * below names a computation's result. They are separate nodes because
     * they have separate typing rules, and one spelling each. */
    qiec_pure_binding: $ => seq(
      'let',
      field('binder', choice($.qiec_local_binding, $._qiec_destructuring_pattern)),
      '=',
      field('value', $._qiec_value),
      $._newline,
      field('then', $._qiec_computation),
    ),

    qiec_bind_computation: $ => seq(
      'let',
      field('binder', choice($.qiec_local_binding, $._qiec_destructuring_pattern)),
      '<-',
      field('first', $._qiec_inline_computation),
      field('then', $._qiec_computation),
    ),

    qiec_sequence_computation: $ => seq(
      field('first', $._qiec_inline_computation),
      field('then', $._qiec_computation),
    ),

    qiec_return_computation: $ => seq(
      'return',
      field('value', $._qiec_value),
      $._newline,
    ),

    _qiec_inline_computation: $ => choice(
      $.qiec_perform_computation,
      $.qiec_call_computation,
      $.qiec_resume_computation,
    ),

    /* Ordinary application is the one call syntax. It is disjoint from an
     * effect request, which is qualified by an instance, and it sits in
     * computation position, where a constructor application (a value)
     * cannot. The value parentheses are required even when empty, so a
     * nullary call is not read as a bare variable. At a program's `let`
     * step, a bracket block after the arguments binds the called program's
     * input labels (``let y <- p(a) [W = w, q]``); a call inside a
     * computation passes every parameter as an argument. */
    qiec_call_computation: $ => seq(
      field('callee', $.identifier),
      optional($._qiec_static_arguments),
      $._qiec_arguments,
      optional(field('bindings', $.option_block)),
      $._newline,
    ),

    _qiec_static_arguments: $ => bracketedList(
      $, '[', field('static_arguments', $.qiec_static_argument), ']',
    ),

    _qiec_arguments: $ => parenthesizedList($, field('arguments', $._qiec_value)),

    /* Invoking the continuation of the enclosing handler clause. The
     * resumption is not a named local, so there is one way to invoke it and
     * no second call syntax to keep in step. ``with`` gives the handler's
     * parameters the values they have while the continuation runs; without
     * it they keep the clause's own. */
    qiec_resume_computation: $ => seq(
      'resume',
      '(',
      optional(field('value', $._qiec_value)),
      ')',
      optional(seq(
        'with',
        $._resume_parameters,
      )),
      $._newline,
    ),

    qiec_perform_computation: $ => seq(
      'perform',
      field('request', $.qiec_effect_request),
      $._newline,
    ),

    /* ``perform I.op(...)``: the dotted target names the instance and,
     * in its last segment, the operation. */
    qiec_effect_request: $ => seq(
      field('target', $.identifier),
      optional($._qiec_static_arguments),
      $._qiec_arguments,
    ),

    qiec_handle_computation: $ => seq(
      'handle',
      field('instance', $.identifier),
      'with',
      field('handler', $.qiec_handler_application),
      'in',
      $._newline,
      $._indent,
      field('body', $._qiec_computation),
      $._dedent,
    ),

    /* Lexically scoped allocation. The binder is live only in the body,
     * which is what keeps the instance and any row mentioning it from
     * escaping. */
    qiec_instance_computation: $ => seq(
      'with',
      'instance',
      field('name', $.identifier),
      ':',
      field('effect', $.qiec_effect_ref),
      'in',
      $._newline,
      $._indent,
      field('body', $._qiec_computation),
      $._dedent,
    ),

    /* A handler at its static arguments and, for a handler with parameters,
     * at the values they start from. */
    qiec_handler_application: $ => seq(
      field('name', $.identifier),
      optional(seq(
        '[',
        field('arguments', $.qiec_static_argument),
        repeat(seq(',', field('arguments', $.qiec_static_argument))),
        optional(','),
        ']',
      )),
      optional($._handler_values),
    ),

    /* Branch on a Boolean value. Both branches are computations, so a
     * recursive computation can stop: the untaken branch is never
     * entered, which a value-level select could not promise. */
    qiec_if_computation: $ => seq(
      'if',
      field('condition', $._let_arith),
      'then',
      $._newline,
      $._indent,
      field('then', $._qiec_computation),
      $._dedent,
      'else',
      $._newline,
      $._indent,
      field('otherwise', $._qiec_computation),
      $._dedent,
    ),

    /* The motive is optional: without it the case is checked against the
     * type its position expects, at every index. */
    qiec_case_computation: $ => seq(
      'case',
      field('scrutinee', $._qiec_value),
      optional(field('motive', $.qiec_case_motive)),
      $._newline,
      $._indent,
      repeat1(choice(field('branches', $.qiec_case_branch), $._newline)),
      $._dedent,
    ),

    qiec_case_motive: $ => seq(
      'motive',
      optional(field('indices', $.qiec_index_telescope)),
      '=>',
      field('result', $._qiec_type_expr),
    ),

    /* A branch is a pattern, an optional pure guard, and a body. */
    qiec_case_branch: $ => seq(
      field('pattern', $._qiec_pattern),
      optional(seq('if', field('guard', $._let_arith))),
      '=>',
      $._newline,
      $._indent,
      field('body', $._qiec_computation),
      $._dedent,
    ),

    // -----------------------------------------------------------------
    // QIEC patterns
    // -----------------------------------------------------------------

    /* ``p | q`` binds the same names at the same types in both
     * alternatives. It is the loosest pattern form; parenthesize an
     * or-pattern to name the whole with ``as``. */
    _qiec_pattern: $ => choice(
      $.qiec_or_pattern,
      $._qiec_single_pattern,
    ),

    _qiec_single_pattern: $ => choice(
      $.qiec_as_pattern,
      $._qiec_pattern_atom,
    ),

    qiec_or_pattern: $ => prec.left(seq(
      field('alternatives', $._qiec_single_pattern),
      repeat1(seq('|', field('alternatives', $._qiec_single_pattern))),
    )),

    qiec_as_pattern: $ => seq(
      field('pattern', $._qiec_pattern_atom),
      'as',
      field('name', $.identifier),
    ),

    _qiec_pattern_atom: $ => choice(
      $.qiec_wildcard_pattern,
      $.qiec_name_pattern,
      $.qiec_symbol_pattern,
      $.qiec_constructor_pattern,
      $.qiec_literal_pattern,
      $.qiec_tuple_pattern,
      $.qiec_record_pattern,
      $.qiec_paren_pattern,
      $.quotation_pattern,
    ),

    /* The heads a ``let`` may destructure with. A bare name is the
     * ordinary local binding, so it is not repeated here. */
    _qiec_destructuring_pattern: $ => choice(
      $.qiec_wildcard_pattern,
      $.qiec_constructor_pattern,
      $.qiec_tuple_pattern,
      $.qiec_record_pattern,
      $.qiec_paren_pattern,
    ),

    qiec_wildcard_pattern: _ => '_',

    /* ``Sigma."tʃ"`` matches the symbol ``tʃ`` of the enumerated object
     * ``Sigma``. */
    qiec_symbol_pattern: $ => field('name', $.symbol_name),

    /* A bare name is a nullary constructor when the scrutinee's type
     * declares one of that name, and a variable otherwise. */
    qiec_name_pattern: $ => seq(
      field('name', $.identifier),
      optional(seq(':', field('type', $._qiec_type_expr))),
    ),

    /* ``Cons[m](x, xs)`` binds the constructor's static telescope;
     * ``inj[1](p)`` names the constructor at static positions instead. */
    qiec_constructor_pattern: $ => seq(
      field('constructor', $.identifier),
      choice(
        seq(
          '[',
          choice(
            seq(
              field('binders', $.qiec_case_static_binder),
              repeat(seq(',', field('binders', $.qiec_case_static_binder))),
            ),
            seq(
              field('positions', $.qiec_index_literal),
              repeat(seq(',', field('positions', $.qiec_index_literal))),
            ),
          ),
          optional(','),
          ']',
          optional($._qiec_pattern_arguments),
        ),
        $._qiec_pattern_arguments,
      ),
    ),

    _qiec_pattern_arguments: $ => seq(
      '(',
      optional(seq(
        field('arguments', $._qiec_pattern_argument),
        repeat(seq(',', field('arguments', $._qiec_pattern_argument))),
        optional(','),
      )),
      ')',
    ),

    _qiec_pattern_argument: $ => choice($._qiec_pattern, $.qiec_binder_pattern),

    /* ``x. body`` opens an argument that binds variables: the names are
     * the bound variables, in binding order, and ``body`` matches the
     * argument under them. */
    qiec_binder_pattern: $ => seq(
      repeat1(field('binders', $.identifier)),
      '.',
      field('body', $._qiec_pattern),
    ),

    qiec_literal_pattern: $ => field('value', choice(
      $.signed_number,
      $.string,
      $.let_bool,
      $.let_unit,
    )),

    qiec_tuple_pattern: $ => seq(
      '(',
      field('items', $._qiec_pattern),
      ',',
      field('items', $._qiec_pattern),
      repeat(seq(',', field('items', $._qiec_pattern))),
      optional(','),
      ')',
    ),

    qiec_paren_pattern: $ => seq('(', field('pattern', $._qiec_pattern), ')'),

    /* ``{l = p, m}`` matches labelled components; ``m`` alone binds the
     * component to its own label, and a trailing ``..`` leaves the other
     * labels unmatched. */
    qiec_record_pattern: $ => seq(
      '{',
      optional(choice(
        seq(
          field('fields', $.qiec_record_field_pattern),
          repeat(seq(',', field('fields', $.qiec_record_field_pattern))),
          optional(seq(',', field('rest', $.qiec_record_rest))),
        ),
        field('rest', $.qiec_record_rest),
      )),
      '}',
    ),

    qiec_record_field_pattern: $ => seq(
      field('label', $.identifier),
      optional(seq('=', field('pattern', $._qiec_pattern))),
    ),

    qiec_record_rest: _ => '..',

    /* Constructor-local variables are patterns, not static applications.
     * The lowerer resolves these authored names to canonical branch skolems. */
    qiec_case_static_binder: $ => field('name', $.identifier),

    qiec_local_binding: $ => seq(
      field('name', $.identifier),
      optional(seq(':', field('type', $._qiec_type_expr))),
    ),

    /* A QIEC value is the shared pure-expression sublanguage. Variables,
     * literals, operators, tuples, builtin and constructor applications,
     * and annotations are the same nodes a ``program`` let step uses, so
     * there is one expression tree for both surfaces. */
    _qiec_value: $ => $._let_arith,

    /* A constructor or a function applied to explicit static arguments.
     * Without them an application is an ordinary call, ``Cons(x, xs)``. A
     * dotted name ``Vec.Cons`` qualifies the constructor by its family. The
     * arguments may be named, as in an ordinary call:
     * ``reindex_axis[Fin 6](x, axis=0)``. */
    qiec_constructor_value: $ => seq(
      field('constructor', $.identifier),
      '[', commaSep1(field('static_arguments', $.qiec_static_argument)), ']',
      '(', commaSep(field('fields', choice($.let_named_argument, $._let_arith))), ')',
    ),

    /* A typed hole ``?name`` stands for a value the author has not written
     * yet; ``?name : T`` states its goal type, which a checking position
     * otherwise supplies. ``?`` begins nothing else in the language. */
    let_hole: $ => prec.right(seq(
      '?',
      field('name', $.identifier),
      optional(seq(':', field('type', $._qiec_type_expr))),
    )),

    /* ``?A`` in a type position is a type hole: an unknown type, distinct
     * from every other type until it is filled. */
    qiec_type_hole: $ => seq('?', field('name', $.identifier)),

    /* ``?f(x : A) : B !{e}`` declares a computation whose body is a hole: a
     * ``define`` header without its body. Calls of ``f`` check against the
     * header. */
    typed_hole_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      '?',
      field('name', $.identifier),
      optional(field('binders', $.qiec_static_telescope)),
      optional($._qiec_value_parameters),
      ':',
      field('result', $._qiec_type_expr),
      optional(field('row', $.qiec_effect_row)),
      $._newline,
    ),

    /* ``(e : T)`` checks ``e`` against ``T``. */
    qiec_annotated_value: $ => seq(
      '(',
      field('value', $._let_arith),
      ':',
      field('type', $._qiec_type_expr),
      ')',
    ),

    /* ``pattern P(x, y) = p`` names a pattern. A use ``P(a, b)`` matches
     * ``p`` with the parameters replaced, and builds the corresponding
     * value when ``p`` is also an expression. */
    pattern_synonym_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'pattern',
      field('name', $.identifier),
      optional(seq(
        '[',
        field('binders', $.qiec_case_static_binder),
        repeat(seq(',', field('binders', $.qiec_case_static_binder))),
        optional(','),
        ']',
      )),
      optional(seq(
        '(',
        optional(seq(
          field('parameters', $.identifier),
          repeat(seq(',', field('parameters', $.identifier))),
          optional(','),
        )),
        ')',
      )),
      '=',
      field('pattern', $._qiec_pattern),
      $._newline,
    ),

    // -----------------------------------------------------------------
    // in-language tests: ``test``, ``property``, ``example``
    // -----------------------------------------------------------------

    /* A test is a body of steps that ``qvr test`` evaluates against the
     * module; it is not part of the module's code. A step's terms are let
     * expressions, in which a call to a computation or program of the
     * module runs it. ``test``, ``property``, ``example``, ``expect``,
     * ``exactly``, ``within`` and ``forall`` are keywords only where these
     * rules expect them, so each word stays an ordinary name elsewhere. */
    test_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'test',
      field('name', $.string),
      optional(field('options', $.option_block)),
      '=',
      $._test_body,
    ),

    example_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'example',
      field('name', $.string),
      optional(field('options', $.option_block)),
      '=',
      $._test_body,
    ),

    property_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'property',
      field('name', $.string),
      optional(field('options', $.option_block)),
      'forall',
      '(',
      field('binders', $.test_binder),
      repeat(seq(',', field('binders', $.test_binder))),
      ')',
      '=',
      $._test_body,
    ),

    _test_body: $ => seq(
      $._newline,
      $._indent,
      repeat1(choice(field('steps', $.test_let), field('steps', $.test_expect), $._newline)),
      $._dedent,
    ),

    /* A quantified variable ranges over its whole type, or over the
     * listed values when ``in [...]`` follows the type. */
    test_binder: $ => seq(
      field('name', $.identifier),
      ':',
      field('type', $._qiec_type_expr),
      optional(seq('in', field('domain', $.let_list))),
    ),

    test_let: $ => seq(
      'let',
      field('name', $.identifier),
      '=',
      field('value', $._let_arith),
      $._newline,
    ),

    /* ``exactly`` states that an equality of reals holds with no
     * rounding; ``within`` pins the tolerance of one in the source. */
    test_expect: $ => seq(
      'expect',
      field('subject', $._let_arith),
      optional(choice(
        field('exact', $.test_exact),
        seq('within', field('tolerance', $._let_arith)),
      )),
      $._newline,
    ),

    test_exact: _ => 'exactly',

    // -----------------------------------------------------------------
    // experiments
    // -----------------------------------------------------------------

    /* An experiment binds a program to its data, the values it holds
     * fixed, its inference configuration, its seed, and its sweeps, so a
     * run is a checked, hashable term rather than a shell command. It is
     * not part of the module's code. Each clause word (``program``,
     * ``data``, ``fix``, ``infer``, ``seed``, ``sweep``, ``reference``,
     * ``tolerance``, ``evidence``, ``null``) is a keyword only at the start
     * of a clause, so ``data``, ``seed``, and ``evidence`` stay ordinary
     * names everywhere else. */
    experiment_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'experiment',
      field('name', $.identifier),
      $._newline,
      $._indent,
      repeat1(choice(field('clauses', $._experiment_clause), $._newline)),
      $._dedent,
    ),

    _experiment_clause: $ => choice(
      $.experiment_program,
      $.experiment_data,
      $.experiment_fix,
      $.experiment_infer,
      $.experiment_seed,
      $.experiment_sweep,
      $.experiment_let,
      $.experiment_reference,
      $.experiment_tolerance,
      $.experiment_handle,
      $.experiment_evidence,
      $.experiment_null,
      $.link_decl,
    ),

    experiment_program: $ => seq('program', field('entry', $.identifier), $._newline),

    /* ``data responses <- "responses.json" @blake3:9f2c...`` reads a
     * parameter's value from a file whose content hash is pinned;
     * ``data pairs <- experiment simulate [select=mean]`` binds the value
     * of another experiment's run, or a projection of its fit;
     * ``data trials <- dependency "trials"`` reads it from the entry of the
     * package's ``[data]`` table that ``qvr.lock`` pins. */
    experiment_data: $ => seq(
      'data',
      field('name', $.identifier),
      '<-',
      choice(
        seq(
          field('path', $.string),
          optional(field('pin', $.content_pin)),
        ),
        seq(
          'experiment',
          field('experiment', $.identifier),
          optional(field('options', $.option_block)),
        ),
        seq('dependency', field('dependency', $.string)),
      ),
      $._newline,
    ),

    experiment_fix: $ => seq(
      'fix',
      field('name', $.identifier),
      '=',
      field('value', $._option_value),
      $._newline,
    ),

    experiment_infer: $ => seq(
      'infer',
      field('method', $.identifier),
      optional($._experiment_options),
      $._newline,
    ),

    _experiment_options: $ => parenthesizedList($, field('options', $.option_entry)),

    experiment_seed: $ => seq('seed', field('value', $.integer), $._newline),

    experiment_sweep: $ => seq(
      'sweep',
      field('name', $.identifier),
      'in',
      field('values', $.option_list),
      $._newline,
    ),

    experiment_let: $ => seq(
      'let',
      field('binder', $.qiec_local_binding),
      choice(
        seq('=', field('value', $._qiec_value), $._newline),
        seq('<-', field('first', $._qiec_inline_computation)),
      ),
    ),

    experiment_reference: $ => seq(
      'reference',
      field('path', $.string),
      optional(field('pin', $.content_pin)),
      $._newline,
    ),

    experiment_tolerance: $ => seq(
      'tolerance',
      field('entries', $.option_entry),
      repeat(seq(',', field('entries', $.option_entry))),
      $._newline,
    ),

    experiment_handle: $ => seq(
      'handle',
      field('instance', $.identifier),
      'with',
      field('handler', $.qiec_handler_application),
      $._newline,
    ),

    /* ``evidence laplace(iterations = 500) [compare = model, units = subject]``
     * estimates each fit's log evidence with a registered estimator; the
     * optional block names the sweep whose arms are the compared models and
     * the sweep whose arms are the units of a random-effects comparison. */
    experiment_evidence: $ => seq(
      'evidence',
      field('estimator', $.identifier),
      optional($._experiment_options),
      optional(field('comparison', $.option_block)),
      $._newline,
    ),

    /* ``null t(draws = 1000, seed = 3) over g in sign_flips[8]() <- tstat(y, g)``
     * is the resampling null distribution of a statistic: its value at
     * every element ``g`` of a group, enumerated exactly or sampled. */
    experiment_null: $ => seq(
      'null',
      field('name', $.identifier),
      optional($._experiment_options),
      'over',
      field('element', $.identifier),
      'in',
      field('group', $._qiec_value),
      choice(
        seq('=', field('value', $._qiec_value), $._newline),
        seq('<-', field('first', $._qiec_inline_computation)),
      ),
    ),

    /* A content hash pinned to a file: ``@blake3:`` and the hex digest. */
    content_pin: _ => token(seq('@', /[a-z][a-z0-9]*/, ':', /[0-9a-f]+/)),

    // -----------------------------------------------------------------
    // pragmas: ``#[ k = v, ... ]`` outer, ``#![ k = v, ... ]`` inner.
    // Top-level statements; the compiler decides attachment (next
    // decl vs. module-level).
    // -----------------------------------------------------------------

    pragma_outer: $ => seq(
      '#[',
      field('entries', commaSep1($.pragma_entry)),
      ']',
      $._newline,
    ),

    pragma_inner: $ => seq(
      '#![',
      field('entries', commaSep1($.pragma_entry)),
      ']',
      $._newline,
    ),

    pragma_entry: $ => seq(
      field('key', $.identifier),
      optional(seq('=', field('value', $._option_value))),
    ),

    // -----------------------------------------------------------------
    // composition
    // -----------------------------------------------------------------

    composition_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'composition',
      field('name', $.identifier),
      optional(field('options', $.option_block)),
      choice(
        seq(
          $._newline,
          $._indent,
          repeat1(choice($.composition_rule_entry, $._newline)),
          $._dedent,
        ),
        $._newline,
      ),
    ),

    composition_rule_entry: $ => seq(
      field('key', $.identifier),
      optional(seq(
        $._composition_params,
      )),
      '=',
      field('body', $._let_arith),
      $._newline,
    ),

    // -----------------------------------------------------------------
    // category
    // -----------------------------------------------------------------

    category_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'category',
      field('names', commaSep1($.identifier)),
      $._newline,
    ),

    // -----------------------------------------------------------------
    // object
    // -----------------------------------------------------------------

    /* ``object A, B : V`` declares one object per name, each with the
     * same value expression. */
    object_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'object',
      field('names', commaSep1($.identifier)),
      ':',
      field('value', $._object_value),
      $._newline,
    ),

    _object_value: $ => choice(
      $.enum_set_literal,
      $.free_residuated_expr,
      $.free_monoid_expr,
      $._object_expr,
    ),

    enum_set_literal: $ => seq(
      $._enum_elements,
    ),

    free_residuated_expr: $ => seq(
      'FreeResiduated',
      '(',
      field('generators', $.identifier),
      optional(seq(',', commaSep1($.free_residuated_arg))),
      ')',
    ),

    free_residuated_arg: $ => choice(
      seq('depth', '=', field('depth', $.integer)),
      seq('ops', '=', '[', commaSep1(field('op', $.identifier)), ']'),
    ),

    free_monoid_expr: $ => seq(
      'FreeMonoid',
      '(',
      field('generators', $.identifier),
      ',',
      'max_length', '=', field('max_length', $.integer),
      ')',
    ),

    // -----------------------------------------------------------------
    // morphism
    // -----------------------------------------------------------------

    /* ``morphism f, g : A -> B`` declares one morphism per name, each
     * with the same signature and options but independent parameters.
     * The option block is optional; ``role`` defaults to kernel. */
    morphism_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'morphism',
      field('names', commaSep1($.identifier)),
      ':',
      field('domain', $._object_expr),
      '->',
      field('codomain', $._object_expr),
      optional(field('options', $.option_block)),
      optional(seq('~', field('init', $._morphism_init))),
      $._newline,
    ),

    _morphism_init: $ => choice(
      $.morphism_init_family,
      $._expr,
    ),

    morphism_init_family: $ => prec(2, seq(
      field('family', $.identifier),
      '(',
      optional(field('args', commaSep1($._initializer_arg))),
      ')',
    )),

    /* An initializer's argument is a name, an indexed name, a number, a
     * list or a family call. It is no general value expression, since
     * ``~ g(x[y](a))`` may call a morphism ``g`` whose argument is a
     * morphism expression. */
    _initializer_arg: $ => choice(
      $.named_draw_arg,
      $._initializer_value,
    ),

    _initializer_value: $ => choice(
      $.bracket_index_arg,
      $.family_call_arg,
      $.list_arg,
      $.identifier,
      $.signed_number,
    ),

    // The parameter an argument is for, e.g. `Categorical(logits=scores)`.
    named_draw_arg: $ => prec(3, seq(
      field('parameter', $.identifier),
      '=',
      field('value', $._initializer_value),
    )),

    // A family called within an argument, e.g. `PointMass(0)`.
    family_call_arg: $ => prec(2, seq(
      field('family', $.identifier),
      '(',
      optional(field('args', commaSep1($._initializer_arg))),
      ')',
    )),

    // A list of arguments, e.g. `[0.3, 0.7]`.
    list_arg: $ => seq(
      '[',
      optional(commaSep1($._initializer_arg)),
      ']',
    ),

    // An entry of a table, at any index a `let` expression takes.
    bracket_index_arg: $ => prec(1, seq(
      field('name', $.identifier),
      $._let_indices,
    )),

    // -----------------------------------------------------------------
    // bundle
    // -----------------------------------------------------------------

    bundle_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'bundle',
      field('name', $.identifier),
      ':',
      '[',
      optional(field('rules', commaSep1($.identifier))),
      ']',
      $._newline,
    ),

    // -----------------------------------------------------------------
    // contraction
    // -----------------------------------------------------------------

    contraction_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'contraction',
      field('name', $.identifier),
      $._contraction_inputs,
      ':',
      field('domain', $._object_expr),
      '->',
      field('codomain', $._object_expr),
      optional(field('options', $.option_block)),
      $._newline,
    ),

    contraction_input: $ => seq(
      field('name', $.identifier),
      ':',
      field('input_domain', $._object_expr),
      '->',
      field('input_codomain', $._object_expr),
    ),

    // -----------------------------------------------------------------
    // rule (top-level CCG/Lambek)
    // -----------------------------------------------------------------

    rule_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'rule',
      field('name', $.identifier),
      $._rule_variables,
      ':',
      field('premises', commaSep1($._object_expr)),
      choice('|-', '⊢'),
      field('conclusion', $._object_expr),
      $._newline,
    ),

    // -----------------------------------------------------------------
    // schema
    // -----------------------------------------------------------------

    schema_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'schema',
      field('name', $.identifier),
      $._schema_parameters,
      ':',
      field('domain', $._object_expr),
      '->',
      field('codomain', $._object_expr),
      $._newline,
    ),

    /* ``X Y : Cat``: names that share one type, as in ``Hom(a b : Ob)``. */
    schema_parameter: $ => seq(
      repeat1(field('names', $.identifier)),
      ':',
      field('type', $._object_expr),
    ),

    // -----------------------------------------------------------------
    // define / export
    // -----------------------------------------------------------------

    /* ``define`` binds a morphism expression at the top level. The
     * program-step ``let`` binds tensor arithmetic inside program
     * bodies; the two binding forms never share a keyword. */
    define_decl: $ => prec.right(seq(
      optional(field('docs', $.doc_comment_group)),
      'define',
      field('name', $.identifier),
      '=',
      field('value', $._expr),
      choice(
        seq(
          'where',        $._newline,
          $._indent,
          repeat1(choice($.define_decl, $._newline)),
          $._dedent,
        ),
        $._newline,
      ),
    )),

    /* A word that starts a declaration (``judgment``, ``syntax``) is a
     * keyword only where that declaration can start; after ``export`` it
     * is still the exported name, an ``expr_ident``, when the line ends
     * there. */
    export_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'export',
      field('value', choice($._expr, alias($._declaration_word, $.expr_ident))),
      $._newline,
    ),

    _declaration_word: $ => alias(choice('judgment', 'notation', 'syntax', 'theory', 'view', 'model', 'signature', 'module', 'implicit', 'semiring'), $.identifier),

    /* ``export`` before a declaration makes it part of the module's public
     * interface; ``export import M`` re-exports what the import brings in.
     * Every other declaration is private to its module. */
    exported_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'export',
      field('declaration', choice($._declaration, $.import_decl)),
    ),

    // -----------------------------------------------------------------
    // notation: scoped mixfix notation and typed quotation
    // -----------------------------------------------------------------

    /* ``notation N for Sig`` declares mixfix productions over the terms of
     * a binding signature. A production names its shape (quoted tokens and
     * holes) and the term it stands for; a hole bound by an abstraction in
     * the template is a binder hole. ``a > b`` makes ``a`` bind tighter
     * than ``b``; ``a = b`` puts them at one precedence level. The words
     * ``notation`` and ``for`` are contextual. */
    notation_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'notation',
      field('name', $.identifier),
      'for',
      field('syntax', $.identifier),
      $._newline,
      $._indent,
      repeat1(choice(
        field('productions', $.notation_production),
        field('relations', $.notation_relation),
        $._newline,
      )),
      $._dedent,
    ),

    notation_production: $ => seq(
      field('name', $.identifier),
      ':',
      repeat1(field('items', choice($.string, $.identifier))),
      optional(field('options', $.option_block)),
      '=>',
      field('template', $._object_term),
      $._newline,
    ),

    notation_relation: $ => seq(
      choice(
        seq(field('tighter', $.identifier), '>', field('looser', $.identifier)),
        seq(field('same', $.identifier), '=', field('same', $.identifier)),
      ),
      $._newline,
    ),

    /* ``open notation N`` makes a notation (or every notation a module
     * exports) active in the rest of the module. */
    open_notation_decl: $ => seq(
      'open',
      'notation',
      field('notation', $.identifier),
      $._newline,
    ),

    /* ``[| ... |]`` quotes a term in the active notations. Its contents are
     * a token tree the front end enforests against the active precedence
     * DAG; ``$x`` and ``$(e)`` antiquote a value (or bind a pattern
     * variable). */
    quotation: $ => seq('[|', repeat($._quotation_item), '|]'),

    quotation_pattern: $ => seq('[|', repeat($._quotation_item), '|]'),

    /* A quotation may span lines. Its line breaks and indentation are
     * kept as structure: an indented run of lines is a notation_block,
     * so a quoted declaration keeps its layout and the indentation
     * around the quotation stays balanced. The closing ``|]`` of a
     * multi-line quotation stands on its own line at the indentation of
     * the line that opens it. */
    _quotation_item: $ => choice($._notation_token, $._newline, $.notation_block),

    notation_block: $ => seq($._indent, repeat($._quotation_item), $._dedent),

    _notation_token: $ => choice(
      $.identifier,
      $.integer,
      $.string,
      $.notation_symbol,
      $.antiquotation,
      $.notation_group,
    ),

    notation_group: $ => choice(
      seq('(', repeat($._notation_token), ')'),
      seq('[', repeat($._notation_token), ']'),
      seq('{', repeat($._notation_token), '}'),
    ),

    antiquotation: $ => seq(
      '$',
      choice(
        field('name', $.identifier),
        seq('(', field('value', $._let_arith), ')'),
      ),
    ),

    notation_symbol: _ => token(prec(-1, choice(
      /[^\sA-Za-z0-9_()\[\]{}"$#|,]+/,
      '|',
      ',',
    ))),

    // -----------------------------------------------------------------
    // modules: import / open
    // -----------------------------------------------------------------

    /* ``import syntax.lambda`` makes the module's public names reachable
     * through its path; ``as L`` names it ``L`` instead. A parenthesized
     * list selects names, ``hiding (...)`` excludes them, and either form
     * also brings the selected names into unqualified scope. */
    import_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'import',
      field('path', $.identifier),
      optional(seq('as', field('alias', $.identifier))),
      optional(choice(
        field('items', $.import_list),
        seq('hiding', field('hidden', $.import_list)),
      )),
      $._newline,
    ),

    import_list: $ => bracketedList($, '(', field('names', $.identifier), ')'),

    /* ``open L`` brings an imported module's public names into unqualified
     * scope for the rest of the module. */
    open_decl: $ => seq(
      'open',
      field('module', $.identifier),
      optional(choice(
        field('items', $.import_list),
        seq('hiding', field('hidden', $.import_list)),
      )),
      $._newline,
    ),

    // -----------------------------------------------------------------
    // mixin linking and site sharing
    // -----------------------------------------------------------------

    /* ``hole P : S`` declares the module path ``P`` a hole of the package
     * with signature ``S``: every module of the package that imports ``P``
     * is checked against ``S`` and is generic in what fills it. ``link P =
     * M`` fills the hole with module ``M``. ``share x with y`` ties the
     * sample sites and learnable parameters at path ``x`` to those at
     * ``y``. The words ``hole``, ``link``, and ``share`` are contextual. */
    hole_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'hole',
      field('path', $.identifier),
      ':',
      field('signature', $.identifier),
      $._newline,
    ),

    link_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'link',
      field('hole', $.identifier),
      '=',
      field('module', $.identifier),
      $._newline,
    ),

    share_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'share',
      field('site', $.identifier),
      'with',
      field('target', $.identifier),
      $._newline,
    ),

    // -----------------------------------------------------------------
    // module language: signatures, structures, functors, instances
    // -----------------------------------------------------------------

    /* ``signature S`` declares a module type: its items are declarations,
     * and a family without constructors, a ``define`` without a body, or a
     * deduction header without rules specifies an item abstractly. An
     * ``equations`` block states laws its computations satisfy.
     * ``signature S = T with family A = B`` names a refined signature. */
    signature_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'signature',
      field('name', $.identifier),
      choice(
        seq('=', field('definition', $.signature_expr), $._newline),
        seq(
          $._newline,
          $._indent,
          repeat1(choice(
            field('items', choice(
              $._statement, $.alphabet_spec, $.relation_spec, $.signature_include,
            )),
            field('laws', $.signature_laws),
            $._newline,
          )),
          choice($._dedent, $._eof),
        ),
      ),
    ),

    /* An enumerated object specified without its sequence of symbols. */
    alphabet_spec: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'alphabet',
      field('name', $.identifier),
      optional(field('decoding', $.alphabet_decoding_spec)),
      $._newline,
    ),

    alphabet_decoding_spec: _ => seq('[', 'decoding', '=', 'unique', ']'),

    /* A relation interface names tapes and live weights without a topology.
     * Its weights are a record type, or a type name that denotes one, such
     * as a family of the signature: ``weights : Parameters``. */
    relation_spec: $ => prec.dynamic(1, seq(
      optional(field('docs', $.doc_comment_group)),
      'relation',
      field('name', $.identifier),
      '[', 'algebra', '=', field('algebra', $.relation_algebra), ']',
      $._newline,
      $._indent,
      repeat1(choice(field('tapes', $.relation_tape_decl), $._newline)),
      optional(seq(
        'weights', ':',
        field('weights', choice($.qiec_record_type, $.qiec_type_name)),
        $._newline,
      )),
      $._dedent,
    )),

    /* A family specified by its kind alone (abstract), or by a type it
     * equals (manifest): ``family T : Type`` / ``family T : Type = Real``.
     * ``family T : FinSet`` specifies one whose values are finitely many. */
    family_spec: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'family',
      field('name', $.identifier),
      optional(field('parameters', $.qiec_static_telescope)),
      optional(field('indices', $.qiec_index_telescope)),
      ':',
      choice(
        field('kind', $.qiec_finite_kind),
        seq(
          field('kind', $.qiec_type_kind),
          optional(seq('=', field('definition', $._qiec_type_expr))),
        ),
      ),
      $._newline,
    ),

    /* A computation specified by its type and effect row alone. */
    computation_spec: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'define',
      field('name', $.identifier),
      optional(field('binders', $.qiec_static_telescope)),
      optional($._qiec_value_parameters),
      ':',
      field('result', $._qiec_type_expr),
      field('row', $.qiec_effect_row),
      $._newline,
    ),

    /* A distribution specified by its header: the law of the name takes
     * these parameters on this support. The headers under it, each a member
     * a ``distribution`` declaration may give, are the members the law must
     * have besides its ``log_density``. */
    distribution_spec: $ => prec.right(seq(
      optional(field('docs', $.doc_comment_group)),
      'distribution',
      field('name', $.identifier),
      optional(field('binders', $.qiec_static_telescope)),
      $._qiec_value_parameters,
      optional(field('options', $.option_block)),
      ':',
      field('result', $._qiec_type_expr),
      $._newline,
      optional($._list_newlines),
      optional(seq(
        $._indent,
        optional($._list_newlines),
        field('members', $.computation_spec),
        repeat(choice(field('members', $.computation_spec), $._newline)),
        $._dedent,
      )),
    )),

    /* A deduction specified by its header alone. */
    deduction_spec: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'deduction',
      field('name', $.identifier),
      ':',
      field('domain', $._object_expr),
      '->',
      field('codomain', $._object_expr),
      $._newline,
    ),

    /* A program specified by its header and the type of its value. */
    program_spec: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'program',
      field('name', $.identifier),
      optional($._program_binders),
      optional(choice($._qiec_value_parameters, $._program_params)),
      ':',
      field('domain', $._object_expr),
      '->',
      field('codomain', $._object_expr),
      optional(field('options', alias($.program_option_block, $.option_block))),
      'returns',
      field('result', $._qiec_type_expr),
      $._newline,
    ),

    /* A nested module specified by the signature it matches. */
    module_spec: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'module',
      field('name', $.identifier),
      ':',
      field('signature', $.signature_expr),
      $._newline,
    ),

    /* ``include S``: every item of ``S`` is an item of the signature. */
    signature_include: $ => seq(
      'include',
      field('signature', $.signature_expr),
      $._newline,
    ),

    /* ``S with family T = U``: a signature, refined by sharing constraints. */
    signature_expr: $ => choice(
      seq(
        field('base', choice($.identifier, alias('Deduction', $.identifier))),
        repeat(field('constraints', $.sharing_constraint)),
      ),
      /* ``Deduction[W = I] extends S``: the header's semiring parameter
       * fixes the weights of every deduction the bound admits. */
      seq(
        'Deduction',
        optional(field('semiring', $.deduction_semiring)),
        'extends',
        field('core', $.identifier),
      ),
    ),

    /* ``with family T = U`` makes a family of the refined signature equal to
     * a type; ``with alphabet A = B`` makes an alphabet of it the alphabet a
     * path names. The right side of an alphabet constraint is a path, never
     * a type expression. */
    sharing_constraint: $ => seq(
      'with',
      choice(
        seq(
          'family',
          field('name', $.identifier),
          '=',
          field('type', $._qiec_type_expr),
        ),
        seq(
          'alphabet',
          field('name', $.identifier),
          '=',
          field('alphabet', $.identifier),
        ),
      ),
    ),

    /* ``module M`` with an indented body declares a structure; parameters
     * make it a functor; ``= E`` binds a module expression. ``: S``
     * ascribes a signature transparently and ``:> S`` seals. */
    /* Over a ``module_spec``, which an indented body cannot follow. */
    module_decl: $ => prec.dynamic(1, seq(
      optional(field('docs', $.doc_comment_group)),
      'module',
      field('name', $.identifier),
      optional($._module_parameters),
      optional($._module_ascription),
      choice($._module_definition, $._module_body),
    )),

    _module_parameters: $ => bracketedList($, '(', field('parameters', $.module_parameter), ')'),

    module_parameter: $ => seq(
      field('name', $.identifier),
      ':',
      field('signature', $.signature_expr),
    ),

    _module_ascription: $ => choice(
      seq(':', field('signature', $.signature_expr)),
      seq(':>', field('sealed', $.signature_expr)),
    ),

    _module_definition: $ => seq('=', field('definition', $._module_expr), $._newline),

    /* A body ends at its dedent; the grammar also lets the end of input
     * close it, and lets a dedent precede the end of the file, so that a
     * statement is followed by the same tokens at the top level and in a
     * body and the two share their parse states. The scanner emits a
     * dedent for every open block before the end of input and none at
     * the top level, so neither alternative is ever taken. */
    _module_body: $ => seq(
      $._newline,
      $._indent,
      repeat1(choice(field('body', $._statement), $._newline)),
      choice($._dedent, $._eof),
    ),

    _module_expr: $ => choice(
      $.module_path,
      $.module_application,
      $.module_seal,
      $.module_paren,
    ),

    module_path: $ => field('name', $.identifier),

    module_application: $ => seq(
      field('functor', $.identifier),
      $._module_arguments,
    ),

    _module_arguments: $ => bracketedList($, '(', field('arguments', $._module_expr), ')'),

    module_seal: $ => prec.left(seq(
      field('module', $._module_expr),
      ':>',
      field('signature', $.signature_expr),
    )),

    module_paren: $ => seq('(', field('module', $._module_expr), ')'),

    /* ``implicit module I : S = E`` makes a module a candidate for the
     * implicit module parameters of signature ``S`` in its scope. */
    implicit_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'implicit',
      field('declaration', $.module_decl),
    ),

    /* ``module D : S`` among a computation's parameters binds a module;
     * ``{module D : S}`` binds one that calls leave to resolution. */
    qiec_module_parameter: $ => seq(
      'module',
      field('name', $.identifier),
      ':',
      field('signature', $.signature_expr),
    ),

    qiec_implicit_module_parameter: $ => seq(
      '{',
      'module',
      field('name', $.identifier),
      ':',
      field('signature', $.signature_expr),
      '}',
    ),

    // -----------------------------------------------------------------
    // deduction
    // -----------------------------------------------------------------

    deduction_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'deduction',
      field('name', choice($.identifier, alias($._signature_word, $.identifier))),
      optional(field('semiring', $.deduction_semiring)),
      ':',
      field('domain', $._object_expr),
      '->',
      field('codomain', $._object_expr),
      optional(field('options', $.option_block)),
      optional(field('deriving', $.deriving_clause)),
      $._newline,
      $._indent,
      repeat1(choice($._deduction_body_entry, $._newline)),
      $._dedent,
    ),

    /* ``[S = std.semiring.Viterbi]`` runs a deduction in one semiring
     * instance; ``[S : std.semiring.Semiring]`` makes it generic over the
     * instances of a theory, computed once in the free instance. */
    deduction_semiring: $ => seq(
      '[',
      field('name', $.identifier),
      choice(
        seq('=', field('instance', $.identifier)),
        seq(':', field('theory', $.identifier)),
      ),
      ']',
    ),

    _deduction_body_entry: $ => choice(
      $.syntax_sorts,
      $.deduction_atoms,
      $.deduction_formers,
      $.deduction_item_constructor,
      $.deduction_binders,
      $.deduction_rule,
      $.deduction_lexicon,
      $.deduction_lexicon_from_file,
      $.deduction_extends,
      $.deduction_lexicon_modules,
      $.rule_instantiations,
      $.deduction_category_set,
      $.deduction_semantics,
      $.deduction_template,
      $.deduction_lexical_rule,
      $.deduction_refines,
      /* An obligation of the rules of the deduction, or of every deduction
       * that extends the signature. */
      $.static_assert_decl,
    ),

    _signature_word: _ => 'signature',

    /* ``deduction signature S`` declares atoms and rules (and schemata)
     * with no lexicon and no header: the core that deductions extend and
     * lexicon modules are typed against. */
    deduction_signature_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'deduction',
      'signature',
      field('name', $.identifier),
      optional(field('deriving', $.deriving_clause)),
      $._newline,
      $._indent,
      repeat1(choice($._deduction_body_entry, $._newline)),
      $._dedent,
    ),

    /* ``extends S, T[n <= 1]``: the signatures a deduction or a signature
     * includes, each optionally restricted to the instances of its schemata
     * whose parameters satisfy the bracketed constraints. */
    deduction_extends: $ => seq(
      'extends',
      field('signatures', $.deduction_extension),
      repeat(seq(',', field('signatures', $.deduction_extension))),
      $._newline,
    ),

    deduction_extension: $ => seq(
      field('name', $.identifier),
      optional($._schema_constraints),
      optional(field('weights', $.weight_mode)),
    ),

    /* ``shared`` / ``per instance``: how an extending deduction weighs the
     * rules, schemata, or entries it takes; unweighted when absent. */
    weight_mode: _ => choice('shared', seq('per', 'instance')),

    /* ``lexicon L, M per instance``: lexicon modules whose entries the
     * deduction takes, each with an optional weight mode. */
    deduction_lexicon_modules: $ => seq(
      'lexicon',
      field('lexicons', $.lexicon_reference),
      repeat(seq(',', field('lexicons', $.lexicon_reference))),
      $._newline,
    ),

    lexicon_reference: $ => seq(
      field('name', $.identifier),
      optional(field('weights', $.weight_mode)),
    ),

    /* ``rules r[n <= 2, d in Dir] where not (d == Fwd)``: instantiate rule
     * schemata at every parameter assignment the constraints admit. */
    rule_instantiations: $ => seq(
      'rules',
      field('instantiations', $.rule_instantiation),
      repeat(seq(',', field('instantiations', $.rule_instantiation))),
      $._newline,
    ),

    rule_instantiation: $ => seq(
      field('schema', $.identifier),
      optional($._schema_constraints),
      optional(seq('where', field('condition', $._let_arith))),
    ),

    _schema_constraints: $ => seq(
      '[',
      field('constraints', $.schema_constraint),
      repeat(seq(',', field('constraints', $.schema_constraint))),
      ']',
    ),

    /* ``d in Dir`` / ``d in {Fwd, Bwd}`` ranges a parameter over a domain;
     * any other expression (``n <= 2``) is a condition on the parameters. */
    schema_constraint: $ => choice(
      seq(
        field('parameter', $.identifier),
        'in',
        field('domain', choice($.identifier, $.enum_set_literal)),
      ),
      field('condition', $._let_arith),
    ),

    /* ``lexicon L for S`` declares lexical entries typed against the
     * deduction signature ``S``; its own ``atoms`` line declares the
     * logical-form constants it introduces. */
    lexicon_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'lexicon',
      field('name', $.identifier),
      'for',
      field('signature', $.identifier),
      $._newline,
      $._indent,
      repeat1(choice(
        field('atoms', $.deduction_atoms),
        field('entries', $.lexicon_entry),
        $._newline,
      )),
      $._dedent,
    ),

    /* ``formers Dir`` and one clause per value: the term each value of an
     * index sort stands for in the patterns of a rule schema. */
    deduction_formers: $ => seq(
      'formers',
      field('sort', $.identifier),
      $._newline,
      $._indent,
      repeat1(choice(field('clauses', $.deduction_former_clause), $._newline)),
      $._dedent,
    ),

    deduction_former_clause: $ => seq(
      field('constructor', $.identifier),
      optional(seq('(', field('parameters', commaSep1($.identifier)), ')')),
      '=>',
      field('body', $._object_expr),
      $._newline,
    ),

    deduction_atoms: $ => seq(
      'atoms',
      field('atoms', commaSep1(choice($.identifier, $.atom_features))),
      optional(seq(':', field('sort', $.identifier))),
      $._newline,
    ),

    /* An item constructor may close with options, such as ``[terms=built]``,
       in the bracketed ``key=value`` form of a deduction header's options. */
    deduction_item_constructor: $ => seq(
      'constructor',
      field('name', $.identifier),
      ':',
      arity(field('slots', $.deduction_item_slot), choice('Item', field('result', $.identifier)), null),
      optional(field('options', $.option_block)),
      $._newline,
    ),

    /* A slot holds an integer (``Int``), a position (``Nat``), an item
     * (``Item``), or a value of a first-order data type such as ``Formula``
     * or ``F.Formula``. */
    deduction_item_slot: $ => choice('Int', 'Item', field('type', $._qiec_arity_entry)),

    /* ``NP[num : Num]``: an atom that carries features, each ranging over a
     * declared category set; a refinement adds them to its base's atoms. */
    atom_features: $ => seq(
      field('name', $.identifier),
      '[',
      field('features', $.atom_feature),
      repeat(seq(',', field('features', $.atom_feature))),
      ']',
    ),

    atom_feature: $ => seq(
      optional(seq(field('name', $.identifier), ':')),
      field('set', $.identifier),
    ),

    /* ``categories Conj = S, N, Bwd(Conj, Arg)``: the least set of
     * categories holding each member, where the name of a declared set
     * stands for any of its members, so a set is a regular set of terms. */
    deduction_category_set: $ => seq(
      'categories',
      field('name', $.identifier),
      '=',
      field('members', $._object_expr),
      repeat(seq(',', field('members', $._object_expr))),
      $._newline,
    ),

    /* ``semantics Ty`` and one ``category => type`` line per clause: the
     * semantic type of each category, a homomorphism the judgment ``Ty``
     * checks every lexical meaning against. */
    deduction_semantics: $ => seq(
      'semantics',
      field('judgment', $.identifier),
      $._newline,
      $._indent,
      repeat1(choice(field('clauses', $.semantic_clause), $._newline)),
      $._dedent,
    ),

    semantic_clause: $ => seq(
      field('category', $._object_expr),
      '=>',
      field('type', $._object_expr),
      $._newline,
    ),

    /* ``template proper(m) : NP = m``: a named family of lexicon entries;
     * an entry ``"Kim" : proper = kim`` takes its category from the
     * template and its meaning from the template's meaning at ``m``. */
    deduction_template: $ => seq(
      'template',
      field('name', $.identifier),
      '(',
      field('parameter', $.identifier),
      ')',
      ':',
      field('category', $._lexicon_category),
      '=',
      field('lf', $._let_arith),
      optional(field('pragma', $.lexicon_pragma)),
      $._newline,
    ),

    /* ``lexical rule r : premise |- conclusion``: a unary rule whose
     * premise is a lexical item, applied when the lexicon is compiled or
     * in the chart. */
    deduction_lexical_rule: $ => seq('lexical', field('rule', $.deduction_rule)),

    /* ``refines Base``: the deduction adds features to the atoms of
     * ``Base`` and restricts its rules and lexicon. */
    deduction_refines: $ => seq('refines', field('base', $.identifier), $._newline),

    // ``binders`` declares constructors whose first argument is
    // a bound variable. The compiler treats binder applications
    // specially: the variable position is alpha-renamed to a
    // fresh canonical symbol per term construction so the chart
    // identifies alpha-equivalent terms, and pattern-matching on
    // a binder's bound variable correctly threads the renaming
    // through the rule's bindings.
    deduction_binders: $ => seq(
      'binders',
      field('binders', commaSep1($.identifier)),
      $._newline,
    ),

    deduction_rule: $ => seq(
      'rule',
      field('name', $.identifier),
      optional(field('parameters', $.qiec_static_telescope)),
      ':',
      optional(field('premises', commaSep1($._object_expr))),
      choice('|-', '⊢'),
      field('conclusion', $._object_expr),
      optional(seq('when', field('guard', $._let_arith))),
      optional(field('pragma', $.lexicon_pragma)),
      $._newline,
    ),

    deduction_lexicon: $ => seq(
      'lexicon',      $._newline,
      $._indent,
      repeat1(choice($.lexicon_entry, $._newline)),
      $._dedent,
    ),

    /* ``"a", "an" : Det = LF`` declares one entry per word, each with
     * the same category and logical form. A named typed entry may omit
     * the logical form and keep its trailing pragma. */
    lexicon_entry: $ => seq(
      field('words', commaSep1($.string)),
      ':',
      field('category', $._lexicon_category),
      choice(
        seq('=', field('lf', $._let_arith), optional(field('pragma', $.lexicon_pragma))),
        field('pragma', $.lexicon_pragma),
      ),
      $._newline,
    ),

    // Inline pragma form used as a trailing attribute on lexicon
    // entries. Distinct from ``pragma_outer`` only in that it does
    // not terminate with a newline (the enclosing lexicon_entry
    // owns the trailing newline). ``#`` opens the comment / pragma
    // family, so no let-arith expression can extend past the lf
    // into this position; the surface is unambiguous.
    lexicon_pragma: $ => seq(
      '#[',
      field('entries', commaSep1($.pragma_entry)),
      ']',
    ),

    _lexicon_category: $ => choice(
      '*',
      $.enum_set_literal,
      $._object_expr,
      $.lexicon_polymorphic_category,
    ),

    /* ``∀ X in Conj. Fwd(Bwd(X, X), X)``: a category schema whose
     * variables range over declared category sets. */
    lexicon_polymorphic_category: $ => seq(
      '∀',
      field('binders', $.category_binder),
      repeat(seq(',', field('binders', $.category_binder))),
      '.',
      field('category', $._object_expr),
    ),

    category_binder: $ => seq(
      field('name', $.identifier),
      'in',
      field('set', $.identifier),
    ),

    deduction_lexicon_from_file: $ => seq(
      'lexicon',
      'from',
      field('path', $.string),
      optional(field('options', $.option_block)),
      $._newline,
    ),

    // -----------------------------------------------------------------
    // judgment
    // -----------------------------------------------------------------

    /* ``judgment Ty(ctx : Context[Type] in, t : Term in, ty : Type out)``
     * declares a moded judgment over signature terms; its rules use the
     * deduction rule form over second-order terms. */
    judgment_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'judgment',
      field('name', $.identifier),
      $._judgment_arguments,
      optional(field('options', $.option_block)),
      $._newline,
      $._indent,
      repeat1(choice(field('rules', $.judgment_rule), $._newline)),
      $._dedent,
    ),

    judgment_argument: $ => seq(
      field('name', $.identifier),
      ':',
      field('sort', $.judgment_sort),
      field('mode', choice('in', 'out')),
    ),

    judgment_sort: $ => seq(
      field('name', $.identifier),
      optional(seq('[', field('argument', $.identifier), ']')),
    ),

    judgment_rule: $ => seq(
      'rule',
      field('name', $.identifier),
      optional($._judgment_schematic),
      ':',
      optional(commaSep1(field('premises', $._object_term))),
      choice('|-', '⊢'),
      field('conclusion', $._object_term),
      optional(field('pragma', $.lexicon_pragma)),
      $._newline,
    ),

    // -----------------------------------------------------------------
    // theories, views, and models
    // -----------------------------------------------------------------

    /* ``theory T`` declares a presentation: the theories it includes, its
     * sorts and operations, and its equations and rules. ``theory T = e``
     * names a theory expression: a sum ``A + B over C`` (the colimit over
     * the declared shared theories), an instantiation ``G[P := X via v]``
     * (a pushout along a fitting view), a renaming, or a hiding; a body
     * after it extends the expression. A bracketed parameter list makes
     * the theory generic. The words ``theory``, ``view``, ``model``,
     * ``include``, ``operations``, ``over``, ``renaming``, ``hiding``,
     * ``of``, ``along``, ``reduct``, and ``free`` are contextual. */
    theory_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'theory',
      field('name', $.identifier),
      optional($._theory_parameters),
      optional($._theory_definition),
      $._newline,
      optional($._theory_body),
    ),

    _theory_parameters: $ => seq(
      '[',
      commaSep1(field('parameters', $.theory_parameter)),
      ']',
    ),

    theory_parameter: $ => seq(
      field('name', $.identifier),
      ':',
      field('theory', $.identifier),
    ),

    _theory_definition: $ => seq('=', field('value', $._theory_expr)),

    _theory_body: $ => seq(
      $._indent,
      repeat1(choice(
        field('includes', $.theory_include),
        field('sorts', $.theory_sorts),
        field('operations', $.theory_operations),
        field('equations', $.syntax_equations),
        $._newline,
      )),
      $._dedent,
    ),

    theory_include: $ => seq(
      'include',
      field('theory', $._theory_expr),
      optional(field('options', $.option_block)),
      $._newline,
    ),

    theory_sorts: $ => seq(
      'sorts',
      commaSep1(field('sorts', $.theory_sort)),
      $._newline,
    ),

    /* ``Ob`` or a dependent sort ``Hom(a b : Ob)``, whose parameters are
     * typed by earlier sorts. */
    theory_sort: $ => seq(
      field('name', $.identifier),
      optional(seq('(', commaSep1(field('parameters', $.theory_binder)), ')')),
    ),

    /* ``a b : Ob``: names and the sort they range over, which may apply a
     * dependent sort to earlier names, ``f : Hom(a, b)``. */
    theory_binder: $ => seq(
      repeat1(field('names', $.identifier)),
      ':',
      field('sort', $._object_term),
    ),

    theory_operations: $ => seq(
      'operations',
      $._newline,
      $._indent,
      repeat1(choice(field('operations', $.theory_operation), $._newline)),
      $._dedent,
    ),

    /* ``mul : M, M -> M``; a constant is ``unit : M``. An input may be
     * named, ``(f : Hom(a, b))``, or implicit, ``{a b : Ob}``, so that later
     * sorts can depend on it; ``comp : {a b c : Ob}, (f : Hom(a, b)),
     * (g : Hom(b, c)) -> Hom(a, c)``. */
    theory_operation: $ => seq(
      field('name', $.identifier),
      ':',
      arity(
        field('inputs', $._theory_input),
        field('output', $._object_term),
        field('output', $._object_term),
      ),
      $._newline,
    ),

    _theory_input: $ => choice(
      $._object_term,
      $.theory_explicit_input,
      $.theory_implicit_input,
    ),

    theory_explicit_input: $ => seq('(', field('binder', $.theory_binder), ')'),

    theory_implicit_input: $ => seq('{', field('binder', $.theory_binder), '}'),

    _theory_expr: $ => choice($._theory_term, $.theory_sum),

    _theory_term: $ => choice(
      $.identifier,
      $.theory_instantiation,
      $.theory_renaming,
      $.theory_hiding,
      seq('(', $._theory_expr, ')'),
    ),

    theory_sum: $ => seq(
      field('summands', $._theory_term),
      repeat1(seq('+', field('summands', $._theory_term))),
      optional(seq('over', commaSep1(field('shared', $.identifier)))),
    ),

    theory_instantiation: $ => seq(
      field('theory', $.identifier),
      '[',
      commaSep1(field('arguments', $.theory_argument)),
      ']',
    ),

    theory_argument: $ => seq(
      field('parameter', $.identifier),
      ':=',
      field('theory', $.identifier),
      optional(seq('via', field('view', $.identifier))),
    ),

    theory_renaming: $ => prec.left(seq(
      field('theory', $._theory_term),
      'renaming',
      '(',
      commaSep1(field('renames', $.theory_rename)),
      ')',
    )),

    theory_rename: $ => seq(
      field('source', $.identifier),
      '=>',
      field('target', $.identifier),
    ),

    theory_hiding: $ => prec.left(seq(
      field('theory', $._theory_term),
      'hiding',
      '(',
      commaSep1(field('names', $.identifier)),
      ')',
    )),

    /* ``view v : S -> T`` sends each sort and operation of ``S`` into
     * ``T``: ``M => S`` renames, ``mul(x, y) => plus(x, y)`` sends an
     * operation to a derived term. Every equation of ``S`` becomes an
     * obligation in ``T``, and ``assume e`` records one the checker does
     * not establish. */
    view_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'view',
      field('name', $.identifier),
      ':',
      field('domain', $.identifier),
      '->',
      field('codomain', $.identifier),
      $._newline,
      optional($._view_body),
    ),

    _view_body: $ => seq(
      $._indent,
      repeat1(choice(
        field('mappings', $.view_mapping),
        field('assumptions', $.view_assumption),
        $._newline,
      )),
      $._dedent,
    ),

    view_mapping: $ => seq(
      field('source', choice($.identifier, $.object_term_application)),
      '=>',
      field('target', $._object_term),
      $._newline,
    ),

    view_assumption: $ => seq(
      'assume',
      commaSep1(field('equations', $.identifier)),
      $._newline,
    ),

    /* ``model M of T`` interprets each sort of ``T`` by a finite QIEC type
     * and each operation by a computation. ``model N = reduct M along v``
     * is the reduct of a model of the codomain of ``v``, and ``model N =
     * free M along v`` the free extension of a model of its domain. */
    model_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'model',
      field('name', $.identifier),
      choice($._model_interpretations, $._model_construction),
    ),

    _model_interpretations: $ => seq(
      'of',
      field('theory', $.identifier),
      $._newline,
      $._indent,
      repeat1(choice(field('interpretations', $.model_interpretation), $._newline)),
      $._dedent,
    ),

    /* ``semiring I : T = algebra A on C`` declares an instance of the theory
     * ``T`` realized by the shipped algebra ``A`` on the kernel carrier
     * ``C``; ``assume`` lines record laws of ``T`` its evidence does not
     * establish. */
    semiring_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'semiring',
      field('name', $.identifier),
      ':',
      field('theory', $.identifier),
      '=',
      'algebra',
      field('algebra', $.identifier),
      'on',
      field('carrier', $.identifier),
      $._newline,
      optional(seq(
        $._indent,
        repeat1(choice(field('assumptions', $.view_assumption), $._newline)),
        $._dedent,
      )),
    ),

    model_interpretation: $ => seq(
      field('symbol', $.identifier),
      '=',
      field('value', $.identifier),
      $._newline,
    ),

    _model_construction: $ => seq(
      '=',
      field('construction', $.model_construction),
      field('source', $.identifier),
      'along',
      field('view', $.identifier),
      $._newline,
    ),

    model_construction: $ => choice('reduct', 'free'),

    // -----------------------------------------------------------------
    // syntax: second-order binding signatures
    // -----------------------------------------------------------------

    syntax_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'syntax',
      field('name', $.identifier),
      optional($._syntax_params),
      optional(seq('extends', commaSep1(field('extends', $.identifier)))),
      $._newline,
      $._indent,
      repeat1(choice($._syntax_body_entry, $._newline)),
      $._dedent,
    ),

    _syntax_body_entry: $ => choice(
      $.syntax_sorts,
      $.syntax_constructors,
      $.syntax_equations,
      $.syntax_vertex_kinds,
      $.syntax_edge_kinds,
    ),

    syntax_sorts: $ => seq(
      'sorts',      $._newline,
      $._indent,
      repeat1(choice($.sort_decl, $._newline)),
      $._dedent,
    ),

    sort_decl: $ => seq(
      field('name', $.identifier),
      ':',
      field('kind', $.sort_kind),
      optional(seq('extends', field('extends', $.identifier))),
      optional(field('options', $.option_block)),
      $._newline,
    ),

    sort_kind: $ => choice('object', 'index', 'data'),

    syntax_constructors: $ => seq(
      'constructors',      $._newline,
      $._indent,
      repeat1(choice($.constructor_decl, $._newline)),
      $._dedent,
    ),

    /* ``Let : Term, (x : Term).Term -> Term``: each argument has a
     * binding arity. ``S`` is an unbound argument, ``(ty : S)`` an
     * unbound argument labeled ``ty``, and ``(x : S, y : S).S`` an
     * argument of sort ``S`` in the scope of ``x`` and ``y``. A bound
     * variable ``x : S : ty`` is annotated by the argument labeled
     * ``ty``. */
    constructor_decl: $ => seq(
      field('name', $.identifier),
      ':',
      arity(
        field('arguments', $.constructor_argument),
        field('codomain', $._sig_sort),
        field('codomain', $._sig_sort),
      ),
      $._newline,
    ),

    constructor_argument: $ => choice(
      field('sort', $._sig_sort),
      seq(
        $._constructor_binds,
        optional(seq('.', field('sort', $._sig_sort))),
      ),
    ),

    argument_variable: $ => seq(
      field('name', $.identifier),
      ':',
      field('sort', $.identifier),
      optional(seq(':', field('annotation', $.identifier))),
    ),

    _sig_sort: $ => prec(1, $.identifier),

    /* ``equations [strategy=innermost]``: second-order equations
     * ``name : lhs = rhs`` and oriented rules ``name : lhs ~> rhs``
     * over the signature's terms, with ``assume terminating`` to
     * record termination as an assumed law. */
    syntax_equations: $ => seq(
      'equations',
      optional(field('options', $.option_block)),
      $._newline,
      $._indent,
      repeat1(choice(
        field('equations', $.equation_decl),
        field('assumptions', $.termination_assumption),
        $._newline,
      )),
      $._dedent,
    ),

    /* ``equations`` of a module signature: laws every module that matches
     * the signature satisfies. */
    signature_laws: $ => seq(
      'equations',
      $._newline,
      $._indent,
      repeat1(choice(field('laws', $.law_decl), $._newline)),
      $._dedent,
    ),

    /* ``name : lhs = rhs when guard within tolerance``: two value
     * expressions equal at every assignment of their free variables that
     * the guard admits, up to the tolerance where one is given. */
    law_decl: $ => seq(
      field('name', $.identifier),
      ':',
      field('left', $._let_arith),
      '=',
      field('right', $._let_arith),
      optional(seq('when', field('guard', $._let_arith))),
      optional(seq('within', field('tolerance', $._let_arith))),
      $._newline,
    ),

    equation_decl: $ => seq(
      field('name', $.identifier),
      ':',
      field('left', $._object_term),
      field('relation', choice('=', '~>')),
      field('right', $._object_term),
      $._newline,
    ),

    termination_assumption: $ => seq('assume', 'terminating', $._newline),

    /* Second-order terms: ``Op(a, x y. body)`` applies a constructor,
     * ``M[a, b]`` instantiates a metavariable of context arity two,
     * and a bare name is a nullary constructor, a metavariable, or a
     * bound variable, resolved against the signature. */
    _object_term: $ => choice(
      $.identifier,
      $.object_term_application,
      $.object_term_instantiation,
      $.string,
      $.integer,
    ),

    _object_term_argument: $ => choice(
      $._object_term,
      $.object_term_abstraction,
      $.context_extension,
    ),

    object_term_application: $ => seq(
      field('head', $.identifier),
      '(',
      commaSep(field('arguments', $._object_term_argument)),
      ')',
    ),

    object_term_instantiation: $ => seq(
      field('head', $.identifier),
      '[',
      commaSep1(field('arguments', $._object_term)),
      ']',
    ),

    object_term_abstraction: $ => seq(
      repeat1(field('names', $.identifier)),
      '.',
      field('body', $._object_term),
    ),

    /* ``(ctx, x : A)`` extends a typing context by named entries. */
    context_extension: $ => seq(
      '(',
      field('context', $._object_term),
      ',',
      commaSep1(field('entries', $.context_entry)),
      ')',
    ),

    context_entry: $ => seq(
      field('name', $.identifier),
      ':',
      field('type', $._object_term),
    ),

    syntax_vertex_kinds: $ => seq(
      'vertex_kinds',      $._newline,
      $._indent,
      repeat1(choice($.vertex_kind_decl, $._newline)),
      $._dedent,
    ),

    vertex_kind_decl: $ => seq(
      field('name', $.identifier),
      ':',
      field('kind', $.sort_kind),
      optional(field('options', $.option_block)),
      $._newline,
    ),

    syntax_edge_kinds: $ => seq(
      'edge_kinds',      $._newline,
      $._indent,
      repeat1(choice($.edge_kind_decl, $._newline)),
      $._dedent,
    ),

    edge_kind_decl: $ => seq(
      field('name', $.identifier),
      ':',
      field('src', $.identifier),
      field('arrow', $.edge_arrow),
      field('tgt', $.identifier),
      $._newline,
    ),

    edge_arrow: $ => choice('->', '--'),

    // -----------------------------------------------------------------
    // encoder / decoder / loss
    // -----------------------------------------------------------------

    encoder_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'encoder',
      field('name', $.identifier),
      ':',
      field('signature', $.identifier),
      optional(seq(
        $._sig_args,
      )),
      optional(field('options', $.option_block)),
      choice(
        seq(
          $._newline,
          $._indent,
          repeat1(choice($._encoder_body_entry, $._newline)),
          $._dedent,
        ),
        $._newline,
      ),
    ),

    _encoder_body_entry: $ => choice(
      $.encoder_dim,
      $.encoder_iterations,
      $.encoder_readout,
      $.encoder_op_rule,
      $.encoder_message_rule,
      $.encoder_update_rule,
      $.encoder_init_rule,
      $.encoder_var_init,
    ),

    encoder_dim: $ => seq(
      'dim',
      field('sort', $.identifier),
      '=',
      field('dim', $.integer),
      $._newline,
    ),

    encoder_iterations: $ => seq(
      'iterations',
      field('iterations', $.integer),
      $._newline,
    ),

    encoder_readout: $ => seq(
      'readout',
      '|->',
      field('body', $._let_arith),
      $._newline,
    ),

    /* Every encoder body entry is keyword-led; ``op`` introduces a
     * constructor rewrite rule, so an operator may carry any name
     * (including ``dim`` or ``init``) without shadowing the sibling
     * entry keywords. */
    encoder_op_rule: $ => seq(
      'op',
      field('op', $.identifier),
      optional(seq('(', commaSep1(field('args', $.identifier)), ')')),
      optional(choice(
        seq('recurrent', field('state', $.identifier)),
        seq('attention', field('prefix', $.identifier)),
      )),
      '|->',
      field('body', $._let_arith),
      $._newline,
    ),

    encoder_init_rule: $ => seq(
      'init',
      field('kind', $.identifier),
      '(',
      field('arg', $.identifier),
      ')',
      '|->',
      field('body', $._let_arith),
      $._newline,
    ),

    encoder_message_rule: $ => seq(
      'message',
      '[',
      field('edge_kind', $.identifier),
      ']',
      '(',
      field('src', $.identifier),
      ',',
      field('tgt', $.identifier),
      ')',
      '|->',
      field('body', $._let_arith),
      $._newline,
    ),

    encoder_update_rule: $ => seq(
      'update',
      '[',
      field('vertex_kind', $.identifier),
      ']',
      '(',
      field('self', $.identifier),
      ',',
      field('msgs', $.identifier),
      ')',
      '|->',
      field('body', $._let_arith),
      $._newline,
    ),

    encoder_var_init: $ => seq(
      'var_init',
      field('var_sort', $.identifier),
      optional(seq(
        'from',
        field('annot_sort', $.identifier),
        optional(seq('as', field('ty', $.identifier))),
      )),
      '|->',
      field('body', $._let_arith),
      $._newline,
    ),

    decoder_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'decoder',
      field('name', $.identifier),
      ':',
      field('signature', $.identifier),
      optional($._sig_args),
      optional(field('options', $.option_block)),      $._newline,
      $._indent,
      repeat1(choice($._decoder_body_entry, $._newline)),
      $._dedent,
    ),

    _decoder_body_entry: $ => choice(
      $.decoder_dim,
      $.decoder_structure,
      $.decoder_primitive,
      $.decoder_factor,
      $.decoder_binder_select,
      $.decoder_body_default,
    ),

    decoder_dim: $ => seq(
      'dim',
      field('sort', $.identifier),
      '=',
      field('dim', $.integer),
      $._newline,
    ),

    decoder_structure: $ => seq(
      'structure',
      '(',
      field('arg', $.identifier),
      ')',
      '|->',
      field('body', $._let_arith),
      $._newline,
    ),

    decoder_primitive: $ => seq(
      'primitive',
      '(',
      field('arg', $.identifier),
      ')',
      '|->',
      field('body', $._let_arith),
      $._newline,
    ),

    decoder_factor: $ => seq(
      'factor',
      '(',
      field('arg', $.identifier),
      ')',
      '|->',
      field('body', $._let_arith),
      $._newline,
    ),

    decoder_binder_select: $ => seq(
      'binder_select',
      '(',
      field('arg', $.identifier),
      ')',
      '|->',
      field('body', $._let_arith),
      $._newline,
    ),

    decoder_body_default: $ => seq(
      'body',
      '|->',
      field('default', 'recursive'),
      $._newline,
    ),

    loss_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'loss',
      field('name', $.identifier),
      optional(field('options', $.option_block)),      $._newline,
      $._indent,
      field('body', $._let_arith),
      $._newline,
      $._dedent,
    ),

    // -----------------------------------------------------------------
    // program (indented body, leading-keyword steps)
    // -----------------------------------------------------------------

    program_decl: $ => seq(
      optional(field('docs', $.doc_comment_group)),
      'program',
      field('name', $.identifier),
      optional($._program_binders),
      optional(choice($._qiec_value_parameters, $._program_params)),
      ':',
      field('domain', $._object_expr),
      '->',
      field('codomain', $._object_expr),
      optional(field('options', alias($.program_option_block, $.option_block))),
      $._newline,
      $._indent,
      repeat(choice(field('steps', choice($._program_step, $.report_step)), $._newline)),
      choice(
        $.return_step,
        $.qiec_case_computation,
        alias($.program_pattern_return, $.qiec_pure_binding),
      ),
      $._dedent,
    ),

    // A constructor or record pattern can start the final computation.
    // Ordinary names and tuples remain program-step binders.
    program_pattern_return: $ => seq(
      'let',
      field('binder', choice($.qiec_constructor_pattern, $.qiec_record_pattern)),
      '=',
      field('value', $._qiec_value),
      $._newline,
      field('then', $._qiec_computation),
    ),

    _program_binders: $ => bracketedList($, '[', field('binders', choice($.typed_program_param, $._qiec_static_binder)), ']'),

    _program_params: $ => bracketedList($, '(', field('params', $.identifier), ')'),

    typed_program_param: $ => seq(
      field('name', $.identifier),
      ':',
      field('kind', $._param_kind),
    ),

    _param_kind: $ => choice(
      $.object_kind,
      $.morphism_kind,
    ),

    object_kind: $ => choice('FinSet', 'Space', 'Object'),
    scalar_kind: $ => choice('Real', 'Nat'),

    morphism_kind: $ => seq(
      'Mor',
      '[',
      field('domain', $._object_expr),
      ',',
      field('codomain', $._object_expr),
      ']',
    ),

    _program_step: $ => choice(
      $.sample_step,
      $.observe_step,
      $.marginalize_step,
      $.let_step,
      $.call_step,
      $.score_step,
    ),

    // Shared argument productions keep the three draw forms in one parser
    // automaton. Static application is distinguished from options by the
    // mandatory following runtime argument list, including an empty ().
    _program_static_arguments: $ => bracketedList($, '[', field('static_args', $.qiec_static_argument), ']'),

    _program_arguments: $ => seq(
      optional($._program_static_arguments),
      $._let_call_args,
    ),

    sample_step: $ => seq(
      'let',
      $._model_draw_binder,
      field('operation', $.identifier),
      $._model_draw_tail,
    ),

    _model_draw_binder: $ => seq(
      field('vars', $._var_pattern),
      optional(seq(':', field('index', $._object_expr))),
      '<-',
    ),

    _model_draw_tail: $ => seq(
      field('morphism', $.identifier),
      optional($._program_arguments),
      optional(field('options', $.option_block)),
      $._newline,
    ),

    observe_step: $ => seq(
      'observe',
      field('vars', $._var_pattern),
      optional(seq(':', field('index', $._object_expr))),
      '<-',
      field('morphism', $.identifier),
      optional($._program_arguments),
      optional(field('options', $.option_block)),
      $._newline,
    ),

    marginalize_step: $ => seq(
      'marginalize',
      field('var', $.identifier),
      optional(seq(':', field('index', $._object_expr))),
      '<-',
      field('morphism', $.identifier),
      optional($._program_arguments),
      optional(field('options', $.option_block)),
      $._newline,
      $._indent,
      repeat1(choice(field('scope', $._program_step), $._newline)),
      $._dedent,
    ),

    let_step: $ => seq(
      'let',
      field('name', $.identifier),
      optional(seq(':', field('type', $._qiec_type_expr))),
      '=',
      field('value', $._let_arith),
      $._newline,
    ),

    // Call step: ``let NAME <- COMPUTATION(args)``. The bound name takes
    // the result of a named computation; the callee's effects join the
    // program's row.
    call_step: $ => seq(
      'let',
      $._model_draw_binder,
      field('call', $.qiec_call_computation),
    ),

    // Score / factor step: ``score NAME = EXPR``. The value of
    // ``EXPR`` is added to the program's ``log_joint`` (the
    // deduction analog of an ``observe`` whose log-density comes
    // from a chart goal weight or any other tensor expression).
    score_step: $ => seq(
      'score',
      field('name', $.identifier),
      '=',
      field('value', $._let_arith),
      $._newline,
    ),

    // Report step: ``report NAME = EXPR``, written only at the top level of
    // a program body. It binds NAME as a ``let`` step does, and a fit of the
    // program evaluates and summarizes the value at each retained draw.
    report_step: $ => seq(
      'report',
      field('name', $.identifier),
      '=',
      field('value', $._let_arith),
      $._newline,
    ),

    return_step: $ => seq(
      'return',
      field('return', choice($.return_labeled_tuple, $._let_arith)),
      $._newline,
    ),

    /* Variable patterns share the parenthesized-tuple shape with
     * return patterns: a bare name or ``(a, b)``. */
    _var_pattern: $ => choice($.identifier, $.var_tuple),

    var_tuple: $ => seq(
      '(',
      commaSep1($.identifier),
      optional(','),
      ')',
    ),

    /* ``(effects: theta, mean: mu)`` names a program's outputs. One labeled
     * output is written with a trailing comma, ``(effects: theta,)``, since
     * ``(x : T)`` is the value ``x`` checked against ``T``. */
    return_labeled_tuple: $ => seq(
      '(',
      $.return_label_entry,
      choice(
        seq(repeat1(seq(',', $.return_label_entry)), optional(',')),
        ',',
      ),
      ')',
    ),

    return_label_entry: $ => seq(
      field('label', $.identifier),
      ':',
      field('var', $.identifier),
    ),

    // -----------------------------------------------------------------
    // type expressions
    // -----------------------------------------------------------------

    _object_expr: $ => choice(
      $.object_coproduct,
      $.object_slash,
      $.object_spine,
      $.object_product,
      $.discrete_constructor,
      $.continuous_constructor,
      $.object_effect_apply,
      $.object_features,
      $.object_atom,
      $.object_paren,
    ),

    object_atom: $ => $.identifier,

    /* ``NP[sg]``, ``NP[n]``: an atom at feature values, in the categories
     * of a refined deduction. ``Pair[Region, 3]``, ``Option[Real]``: a type
     * at its static arguments, in a program's header. Where an option block
     * may follow an object (``B [learnable]``), the option block is the
     * reading; a program's options all have values, so ``Pair[Region]`` is
     * no option block there. */
    object_features: $ => prec.dynamic(-1, seq(
      field('atom', $.identifier),
      '[',
      commaSep1(field('features', $._object_feature)),
      ']',
    )),

    _object_feature: $ => choice(
      $._object_expr,
      $.integer,
      alias($.object_scalar, $.object_atom),
    ),

    object_scalar: _ => choice('Real', 'Complex'),

    object_paren: $ => seq('(', $._object_expr, ')'),

    object_product: $ => prec.left(PREC.object_product, seq(
      field('left', $._object_expr),
      '*',
      field('right', $._object_expr),
    )),

    /* ``N + 1``: a number of a deduction item, a variable plus a numeral,
     * written as an argument of an applied pattern. */
    object_offset: $ => prec.left(PREC.object_coproduct, seq(
      field('base', $._object_expr),
      '+',
      field('offset', $.integer),
    )),

    object_coproduct: $ => prec.left(PREC.object_coproduct, seq(
      field('left', $._object_expr),
      '+',
      field('right', $._object_expr),
    )),

    /* A number or string an item's argument computes, where it is no object
     * expression: ``I - J``, ``I + J - 1``, ``1 + I``, ``S + "s"``, ``-1``.
     * ``I + J`` is an ``object_coproduct`` and ``I + 1`` an ``object_offset``. */
    _object_number: $ => choice(
      $.object_offset,
      $.object_sum,
      $.object_difference,
      $.object_negative,
      $.object_number_paren,
      $.integer,
      $.string,
    ),

    object_sum: $ => prec.left(PREC.object_coproduct, choice(
      seq(
        field('left', $._object_number),
        '+',
        field('right', choice($._object_expr, $._object_number)),
      ),
      seq(
        field('left', $._object_expr),
        '+',
        field('right', choice($.object_negative, $.object_number_paren, $.string)),
      ),
    )),

    object_difference: $ => prec.left(PREC.object_coproduct, seq(
      field('left', choice($._object_expr, $._object_number)),
      '-',
      field('right', choice($._object_expr, $._object_number)),
    )),

    object_negative: $ => seq('-', $.integer),

    object_number_paren: $ => seq('(', $._object_number, ')'),

    object_slash: $ => prec.left(PREC.object_slash, seq(
      field('result', $._object_expr),
      field('direction', choice('/', '\\')),
      field('argument', $._object_expr),
    )),

    /* ``Y |e Z ... n``: the category ``Y`` taking ``n`` arguments
     * ``Z_1 ... Z_n`` through the slash ``e``, a sequence pattern of a rule
     * schema whose length ``n`` is a schema parameter. */
    object_spine: $ => prec.left(PREC.object_slash, seq(
      field('head', $._object_expr),
      '|',
      field('slash', $.identifier),
      field('argument', $.identifier),
      '...',
      field('length', choice($.identifier, $.integer)),
    )),

    /* ``z ... n``: the names ``z_1`` through ``z_n``, the first argument
     * of a two-argument application in a rule schema, whose length ``n``
     * is a schema parameter or a numeral. ``e(z ... n, B)`` is ``B`` at
     * ``n = 0`` and ``e(z_1, e(z_2, ... e(z_n, B)))`` otherwise, the right
     * fold dual to the spine's left one, so ``Lam(z ... n, B)`` binds ``n``
     * names. */
    object_sequence: $ => seq(
      field('argument', $.identifier),
      '...',
      field('length', choice($.identifier, $.integer)),
    ),

    /* ``x y. body`` binds ``x`` and ``y`` in ``body``, an argument of a
     * constructor whose argument binds variables, as in judgment rules:
     * ``All(x. A[x])`` matches a quantified formula and names its body. */
    object_scope: $ => seq(
      repeat1(field('names', $.identifier)),
      '.',
      field('body', $._object_expr),
    ),

    object_effect_apply: $ => prec(PREC.object_apply, seq(
      field('effect', $.identifier),
      $._effect_apply_args,
    )),

    /* Sized-space constructors use space application, matching the
     * mathematical convention that ``FinSet`` names the category and
     * ``FinSet N`` its canonical n-element object. Operators that
     * combine discrete and continuous (``FinSet N * Real D`` is a
     * legitimate mixed product) remain in the unified
     * ``_object_expr`` family; categorical validity is a
     * type-checking concern handled by the compiler, not the
     * grammar. */
    discrete_constructor: $ => prec(PREC.object_apply, seq(
      field('constructor', 'FinSet'),
      field('cardinality', choice($.integer, $.identifier)),
    )),

    /* Continuous-space constructors take space-separated positional
     * args, mirroring ``FinSet N``, with keyword options in a
     * trailing brace block:
     *
     *   Real 64                       -- one-dim real vector space
     *   Real 28 28                    -- 2D tensor space
     *   Real 1 {low=0.0}              -- half-line
     *   Real 1 {low=-1.0, high=1.0}   -- the box [-1, 1]
     *   Simplex 10                    -- the (K-1)-simplex
     *   CholeskyFactor 4              -- lower-triangular w/ positive diagonal
     *
     * Braces keep constructor options disjoint from declaration
     * option blocks: a trailing ``[...]`` always belongs to the
     * enclosing declaration. Product spaces use the ``*`` operator
     * on type expressions (``Real 64 * Real 32``). */
    continuous_constructor: $ => prec(PREC.object_apply, seq(
      field('constructor', choice(
        'Real',
        'Complex',
        'Simplex',
        'Sphere',
        'Ball',
        'CholeskyFactor',
        'Covariance',
        'Correlation',
        'Orthogonal',
        'Stiefel',
        'LowerTriangular',
        'Diagonal',
      )),
      repeat1(field('args', $._object_constructor_arg)),
      optional(field('options', $.constructor_options)),
    )),

    _object_constructor_arg: $ => choice(
      $.integer,
      $.float,
      $.identifier,
    ),

    constructor_options: $ => bracketedList($, '{', $.constructor_kwarg, '}'),

    constructor_kwarg: $ => seq(
      field('key', $.identifier),
      '=',
      field('value', choice($.signed_number, $.identifier)),
    ),

    _numeric_literal: $ => choice($.integer, $.float),

    // -----------------------------------------------------------------
    // option block
    // -----------------------------------------------------------------

    option_block: $ => bracketedList($, '[', $.option_entry, ']'),

    /* A program's options, ``[effects = [Sample], posterior_of = m]``: each
     * has a value. */
    program_option_block: $ => bracketedList(
      $, '[', alias($.program_option_entry, $.option_entry), ']',
    ),

    program_option_entry: $ => seq(
      field('key', $.identifier),
      '=',
      field('value', $._option_value),
    ),

    option_entry: $ => seq(
      field('key', $.identifier),
      optional(seq('=', field('value', $._option_value))),
    ),

    /* Numeric option values are signed, mirroring draw arguments. */
    _option_value: $ => choice(
      $.option_list,
      $.option_tuple,
      $.option_call,
      $.option_type,
      $.identifier,
      $.signed_number,
      $.string,
    ),

    /* An option value that is an applied type, such as a data sort's
     * ``type=D.Option[Int]`` or ``type=D.Vector[Int](3)``: a head applied to
     * bracketed static arguments and, after them, to its indices, as a type
     * expression writes it. A bare type name is an identifier value, and a
     * head applied to indices alone is an option call. */
    option_type: $ => seq(
      field('constructor', $.identifier),
      '[',
      commaSep1(field('arguments', $.qiec_static_argument)),
      optional(','),
      ']',
      optional(seq(
        '(',
        commaSep1(field('indices', $._qiec_index_term)),
        optional(','),
        ')',
      )),
    ),

    option_call: $ => prec(2, seq(
      field('func', $.identifier),
      '(',
      optional(field('args', commaSep1(choice(
        $.string, $.signed_number, $.identifier,
      )))),
      ')',
    )),

    option_tuple: $ => seq(
      '(',
      commaSep1(field('item', choice($.identifier, $.string, $.signed_number))),
      ')',
    ),

    option_list: $ => seq(
      '[',
      optional(commaSep1(field('item', choice(
        $.identifier, $.string, $.signed_number,
      )))),
      ']',
    ),

    // -----------------------------------------------------------------
    // value (morphism) expressions
    // -----------------------------------------------------------------

    _expr: $ => choice(
      $.trans_compose,
      $.compose_expr,
      $.tensor_expr,
      $.postfix_expr,
      $._atom_expr,
    ),

    trans_compose: $ => prec.left(PREC.trans_compose, seq(
      field('left', $._expr),
      '>>>',
      field('right', $._expr),
    )),

    compose_expr: $ => prec.left(PREC.compose, seq(
      field('left', $._expr),
      field('op', choice('>>', '<<')),
      field('right', $._expr),
    )),

    tensor_expr: $ => prec.left(PREC.tensor, seq(
      field('left', $._expr),
      '@',
      field('right', $._expr),
    )),

    postfix_expr: $ => prec.left(PREC.postfix, seq(
      field('inner', $._expr),
      '.',
      field('method', $.method_call),
    )),

    method_call: $ => choice(
      seq(
        field('name', 'marginalize'),
        $._method_call_args,
      ),
      seq(field('name', choice('curry_right', 'curry_left'))),
      seq(
        field('name', 'change_base'),
        '(',
        field('arg', $._expr),
        ')',
      ),
      seq(field('name', 'dagger')),
      seq(
        field('name', 'trace'),
        '(',
        field('args', $.identifier),
        ')',
      ),
      seq(field('name', 'freeze')),
    ),

    _atom_expr: $ => choice(
      $.expr_paren,
      $.identity_expr,
      $.cup_expr,
      $.cap_expr,
      $.from_data_expr,
      $.fan_expr,
      $.repeat_expr,
      $.stack_expr,
      $.scan_expr,
      $.parser_expr,
      $.chart_fold_expr,
      $.morphism_call,
      $.expr_ident,
    ),

    /* A call argument is a name or a compound morphism expression. A
     * postfix form written on a bare name, ``f.change_base(softmax(C))``,
     * parses as a call on the dotted name, so its argument may be any
     * expression; a name stays a bare identifier. */
    _morphism_value_arguments: $ => prec(20, bracketedList($, '(', field('args', choice(
      $.identifier,
      $.trans_compose,
      $.compose_expr,
      $.tensor_expr,
      $.postfix_expr,
      $.expr_paren,
      $.identity_expr,
      $.cup_expr,
      $.cap_expr,
      $.from_data_expr,
      $.fan_expr,
      $.repeat_expr,
      $.stack_expr,
      $.scan_expr,
      $.parser_expr,
      $.chart_fold_expr,
      $.morphism_call,
    )), ')')),

    morphism_call: $ => prec(20, seq(
      field('callee', $.identifier),
      choice(
        seq(optional($._program_static_arguments), $._morphism_value_arguments),
        seq($._program_static_arguments, '(', ')'),
      ),
    )),

    expr_paren: $ => seq('(', $._expr, ')'),
    expr_ident: $ => $.identifier,

    identity_expr: $ => seq('identity', '(', field('object', $.identifier), ')'),
    cup_expr: $ => seq('cup', '(', field('object', $.identifier), ')'),
    cap_expr: $ => seq('cap', '(', field('object', $.identifier), ')'),

    from_data_expr: $ => seq(
      'from_data',
      '(',
      field('key', $._string_literal),
      ')',
    ),

    fan_expr: $ => seq('fan', '(', field('args', commaSep1($._expr)), ')'),

    repeat_expr: $ => seq(
      'repeat', '(',
      field('inner', $._expr),
      optional(seq(',', field('count', $.integer))),
      ')',
    ),

    stack_expr: $ => seq(
      'stack', '(',
      field('inner', $._expr),
      ',',
      field('count', $.integer),
      ')',
    ),

    scan_expr: $ => seq(
      'scan', '(',
      field('inner', $._expr),
      repeat(seq(',', $._scan_option)),
      ')',
    ),

    /* The options of a scan, in any order: where the state starts
     * (`init`), whether the scan's value is its final state or every
     * state (`outputs=last` or `outputs=all`), and whether it visits
     * the positions from the last to the first (`reverse`). The
     * walker refuses a repeated option and an `outputs` value other
     * than `all` or `last`. */
    _scan_option: $ => choice(
      seq('init', '=', field('init', $.identifier)),
      seq('outputs', '=', field('outputs', $.identifier)),
      seq('reverse', '=', field('reverse', $.let_bool)),
    ),

    parser_expr: $ => seq(
      field('keyword', choice('parser', 'ccg', 'lambek')),
      '(',
      optional(field('args', commaSep1($.parser_arg))),
      ')',
    ),

    chart_fold_expr: $ => seq(
      'chart_fold',
      '(',
      optional(field('args', commaSep1($.chart_fold_arg))),
      ')',
    ),

    chart_fold_arg: $ => prec(10, seq(
      field('key', choice('lex', 'binary', 'unary', 'start', 'depth', 'effect_depth')),
      '=',
      field('value', choice($._expr, $.integer)),
    )),

    parser_arg: $ => seq(
      field('key', choice('rules', 'categories', 'terminal', 'start', 'depth', 'constructors')),
      '=',
      field('value', choice($.ident_list, $.identifier, $.integer)),
    ),

    ident_list: $ => seq('[', optional(commaSep1($.identifier)), ']'),

    // -----------------------------------------------------------------
    // let-arithmetic
    // -----------------------------------------------------------------

    _let_arith: $ => choice($.let_binop, $.arrow_compose_expr, $.let_unary, $._let_atom),

    _let_atom: $ => choice(
      $.let_hole,
      $.qiec_annotated_value,
      $.qiec_constructor_value,
      $.let_paren,
      $.let_tuple,
      $.let_call,
      $.let_postfix,
      $.let_index,
      $.let_list,
      $.let_factor,
      $.let_lambda,
      $.let_tabulation,
      $.let_reduction,
      $.let_record,
      $.let_injection,
      $.let_case_value,
      $.let_string,
      $.let_bool,
      $.let_unit,
      $.let_symbol,
      $.let_var,
      $.let_literal,
      $.let_imaginary,
      $.quotation,
    ),

    /* ``Sigma."tʃ"`` names the symbol ``tʃ`` of the enumerated object
     * ``Sigma``, as ``Sigma.a`` names the symbol ``a``; the quoted form
     * names a symbol that is not an identifier. */
    let_symbol: $ => field('name', $.symbol_name),

    /* ``(a, b)`` builds a finite product; a parenthesized single
     * expression is grouping, not a one-tuple. A component is selected
     * by position with the indexing form, ``t[0]``. */
    let_tuple: $ => seq(
      '(',
      field('items', $._let_arith),
      ',',
      commaSep1(field('items', $._let_arith)),
      optional(','),
      ')',
    ),

    /* ``{l = v, m = w}`` builds a record; ``{x with l = v}`` extends ``x``
     * by fields it lacks. */
    let_record: $ => seq(
      '{',
      optional(choice(
        commaSep1(field('fields', $.let_record_field)),
        seq(field('base', $._let_arith), 'with', commaSep1(field('fields', $.let_record_field))),
      )),
      '}',
    ),

    let_record_field: $ => seq(
      field('label', $.identifier),
      '=',
      field('value', $._let_arith),
    ),

    /* ``<l = v>`` injects ``v`` into the alternative ``l``; ``<l>`` injects
     * ``unit``. The payload is a name, a literal, a record, or a
     * parenthesized expression, so ``>`` closes the injection. */
    let_injection: $ => seq(
      '<',
      field('label', $.identifier),
      optional(seq('=', field('payload', choice(
        $.let_var,
        $.let_literal,
        $.let_paren,
        $.let_tuple,
        $.let_string,
        $.let_bool,
        $.let_unit,
        $.let_record,
      )))),
      '>',
    ),

    /* ``case { l(x) => e, m => f }`` is a function on a variant, one branch
     * per alternative; two such functions on disjoint rows combine with
     * ``++``. ``case { inj[0](a) => e, inj[1](b) => f }`` is a function on a
     * sum, a branch naming its summand by position. */
    let_case_value: $ => seq(
      'case',
      '{',
      commaSep1(field('branches', $.let_case_branch)),
      '}',
    ),

    let_case_branch: $ => seq(
      field('label', $.identifier),
      optional(seq(
        '[',
        field('positions', $.qiec_index_literal),
        repeat(seq(',', field('positions', $.qiec_index_literal))),
        optional(','),
        ']',
      )),
      optional(seq('(', field('binder', $.identifier), ')')),
      '=>',
      field('body', $._let_arith),
    ),

    let_bool: _ => choice('true', 'false'),
    let_unit: _ => 'unit',

    let_factor: $ => prec.right(seq(
      'factor',
      commaSep1(field('binders', $.let_factor_binder)),
      'in',
      choice(
        $._let_factor_cases,
        field('body', $._let_arith),
      ),
    )),

    let_factor_binder: $ => seq(
      field('var', $.identifier),
      ':',
      field('index', $._object_expr),
    ),

    let_factor_case: $ => seq(
      field('label', $.integer),
      '=>',
      field('value', $._let_arith),
    ),

    let_list: $ => choice(
      seq('[', ']'),
      $._let_list_items,
    ),

    let_string: $ => $._string_literal,

    let_lambda: $ => prec.right(seq(
      field('param', $.identifier),
      '->',
      field('body', $._let_arith),
    )),

    let_index: $ => prec.left(seq(
      field('array', $.let_var),
      $._let_indices,
    )),

    /* ``for w : World, s : Subject. e`` tabulates ``e`` over finite
     * types into a tensor indexed by them; ``logsumexp over w : World. e``
     * reduces over them. The space after ``.`` is required, since
     * ``World.e`` is one qualified name. */
    let_tabulation: $ => prec.right(seq(
      'for',
      field('binders', $.let_axis_binder),
      repeat(seq(',', field('binders', $.let_axis_binder))),
      '.',
      field('body', $._let_arith),
    )),

    let_reduction: $ => prec.right(seq(
      field('operator', $.identifier),
      'over',
      field('binders', $.let_axis_binder),
      repeat(seq(',', field('binders', $.let_axis_binder))),
      '.',
      field('body', $._let_arith),
    )),

    let_axis_binder: $ => seq(
      field('name', $.identifier),
      ':',
      field('axis', $._qiec_type_expr),
    ),

    let_paren: $ => seq('(', $._let_arith, ')'),
    /* The words that begin a value form are names where the form cannot
     * follow: ``factor`` alone, or ``factor[i]``, reads a value of that name,
     * and ``factor i : K in e`` is the form. ``not`` before a value negates
     * it, a list included. */
    let_var: $ => choice(
      $.identifier,
      alias(choice('case', 'factor', 'for'), $.identifier),
      alias(prec(-1, 'not'), $.identifier),
    ),
    let_literal: $ => $._numeric_literal,
    /* ``2.5i`` is the imaginary number $2.5 i$, of type ``Complex``; the
     * magnitude takes every spelling a float or an integer takes. */
    let_imaginary: _ => token(/([0-9]+\.[0-9]*([eE][+-]?[0-9]+)?|\.[0-9]+([eE][+-]?[0-9]+)?|[0-9]+([eE][+-]?[0-9]+)?)i/),

    /* ``unit`` alone is the value of type ``Unit``; ``unit()`` calls a
     * computation of that name. */
    let_call: $ => prec(1, seq(
      field('func', choice($.identifier, alias($.let_unit, $.identifier))),
      $._let_call_args,
    )),

    // Dots within a name are resolved as qualifications or member accesses.
    // This rule handles a dot after an already parsed expression.
    let_postfix: $ => prec.left(PREC.let_postfix, seq(
      field('receiver', $._let_atom),
      '.',
      field('member', $.identifier),
      optional($._let_call_args),
    )),

    /* A parameter's name may be any word: ``=`` after it says it is one. */
    let_named_argument: $ => seq(
      field('name', choice(
        $.identifier,
        alias(choice('case', 'factor', 'false', 'for', 'not', 'true', 'unit'), $.identifier),
      )),
      '=',
      field('value', $._let_arith),
    ),

    let_unary: $ => prec(PREC.let_unary, seq(
      field('op', choice('-', 'not')),
      field('operand', $._let_atom),
    )),

    arrow_compose_expr: $ => choice(
      prec.left(PREC.let_compose, seq(
        field('left', $._let_arith),
        field('op', choice('>>', '<<')),
        field('right', $._let_arith),
      )),
      prec.left(PREC.let_tensor, seq(
        field('left', $._let_arith),
        field('op', '@'),
        field('right', $._let_arith),
      )),
    ),

    let_binop: $ => choice(
      prec.left(PREC.let_or, seq(
        field('left', $._let_arith),
        field('op', '||'),
        field('right', $._let_arith),
      )),
      prec.left(PREC.let_and, seq(
        field('left', $._let_arith),
        field('op', '&&'),
        field('right', $._let_arith),
      )),
      prec.left(PREC.let_compare, seq(
        field('left', $._let_arith),
        field('op', choice('==', '!=', '<', '<=', '>', '>=')),
        field('right', $._let_arith),
      )),
      prec.left(PREC.let_add, seq(
        field('left', $._let_arith),
        field('op', choice('+', '-', '++')),
        field('right', $._let_arith),
      )),
      prec.left(PREC.let_mul, seq(
        field('left', $._let_arith),
        field('op', choice('*', '/', '%', '\\')),
        field('right', $._let_arith),
      )),
    ),

    // -----------------------------------------------------------------
    // doc-comment groups
    // -----------------------------------------------------------------

    doc_comment_group: $ => repeat1(seq($.doc_comment, $._newline)),

    // -----------------------------------------------------------------
    // tokens
    // -----------------------------------------------------------------

    /* The ``#`` family.
     *
     *   ``# ...``         line comment    -- end-of-line text, no semantics
     *   ``#! ...``        doc comment     -- attaches to next decl as ``docs``
     *   ``#{ ... }#``     block comment   -- multi-line, non-nesting
     *   ``#[ k = v ]``    outer pragma    -- compiler directive on next decl
     *   ``#![ k = v ]``   inner pragma    -- compiler directive on the module
     *
     * The lexer disambiguates by the second character after ``#``:
     * ``!`` opens doc_comment or inner_pragma; ``{`` opens block_comment;
     * ``[`` opens outer_pragma; everything else (including EOL) is a plain
     * line_comment. The pragma forms are STRUCTURAL rules at the parser
     * level, not lexer tokens; the lexer just yields the opening ``#[``
     * or ``#![`` as a literal so the parser can drive the entry list.
     */
    /* Doc comment ``#! ...``. Must NOT match ``#![``, which opens
     * an inner pragma. We require the body to start with a char
     * other than ``[`` (and non-newline); empty-body doc comments
     * (``#!\n``) are intentionally unsupported because they convey
     * nothing and would clash with the pragma opener.
     */
    doc_comment: _ => token(prec(2, seq(
      '#!',
      /[^\[\n][^\n]*/,
    ))),
    block_comment: _ => token(prec(2, seq(
      '#{',
      /[^}]*(?:}[^#][^}]*)*/,
      '}#',
    ))),
    /* Line comments must NOT swallow ``#!``/``#[``/``#![``/``#{``
     * prefixes that introduce one of the richer comment / pragma
     * shapes. The second-character exclusion set is the precise
     * difference. The empty-body case ``#`` followed by EOL is
     * handled via the leading ``choice('', ...)``.
     */
    line_comment: _ => token(seq(
      '#',
      choice('', seq(/[^!\[{\n]/, /[^\n]*/)),
    )),

    /* A name is one or more segments joined by ``.``: ``x``, ``G.Item``,
     * ``syntax.lambda.normalize``. A qualified path is a single token, so
     * every name position accepts one; name resolution decides which
     * prefix names a module or a declaration and which trailing segments
     * select members of a value (methods, projections, postfix forms). */
    identifier: _ => /[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*/,
    /* A name whose last member is a string literal, ``Sigma."tʃ"``. It is
     * one token, as a dotted identifier is, so no space is written
     * around its ``.``. */
    symbol_name: _ => token(seq(
      /[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*/,
      '."',
      repeat(choice(
        /[^"\\\n]/,
        seq('\\', /./),
      )),
      '"',
    )),
    integer: _ => /[0-9]+/,
    /* Floats admit trailing-dot (``1.``), leading-dot (``.5``), and
     * exponent-only (``1e-3``) forms alongside ``1.0`` and
     * ``2.5e-3``. */
    float: _ => /[0-9]+\.[0-9]*([eE][+-]?[0-9]+)?|\.[0-9]+([eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+/,
    signed_number: $ => seq(optional('-'), choice($.integer, $.float)),

    _string_literal: $ => $.string,
    string: _ => token(seq(
      '"',
      repeat(choice(
        /[^"\\\n]/,
        seq('\\', /./),
      )),
      '"',
    )),
  },
});

/**
 * Comma-separated list with at least one element.
 * @param {RuleOrLiteral} rule
 * @returns {SeqRule}
 */
function commaSep1(rule) {
  return seq(rule, repeat(seq(',', rule)));
}

function commaSep(rule) {
  return optional(commaSep1(rule));
}

/**
 * The signature of an operation or constructor: its arity, the argument
 * entries separated by commas, then ``->`` and the result. A constant has
 * no arguments and no arrow, ``c : S``. Every declaration with an arity
 * spells it with this rule; ``*`` inside an entry is the product type, so
 * ``C : A * B -> T`` takes one argument of type ``A * B``.
 * @param {RuleOrLiteral} entry an argument entry
 * @param {RuleOrLiteral} result the result after the arrow
 * @param {RuleOrLiteral | null} constant the sort of a constant, or null
 *   for a declaration form that has no constants
 * @returns {Rule}
 */
function arity(entry, result, constant) {
  const arrow = seq(commaSep1(entry), '->', result);
  return constant === null ? arrow : choice(arrow, constant);
}

/* Bracketed comma-separated list.
 *
 * Parse-table cost: the three layouts below are three productions, and a
 * production written inline in a longer ``seq`` multiplies every
 * combination of the surrounding optional parts. Always give a list its
 * own rule (a hidden ``_name`` rule when the list is not a node of its
 * own) and refer to that rule, never call ``bracketedList`` or
 * ``parenthesizedList`` inside a larger ``seq``.
 *
 * The forms:
 *
 *   Inline:     ``[ a, b, c ]``      -- single line, no newlines.
 *   Multi-line: ``[\n  a,\n  b,\n]`` -- newline immediately after
 *                                       ``open`` opts into the
 *                                       multi-line form, which then
 *                                       allows newlines (and line
 *                                       / doc / block comments,
 *                                       which are extras) between
 *                                       elements and a trailing
 *                                       comma.
 *
 * The first-token-after-``open`` disambiguates the two forms
 * deterministically: NEWLINE picks multi-line, anything else
 * picks inline.
 *
 * @param {GrammarSymbols<any>} $
 * @param {RuleOrLiteral} open
 * @param {RuleOrLiteral} item
 * @param {RuleOrLiteral} close
 * @returns {ChoiceRule}
 */
function bracketedList($, open, item, close) {
  return choice(
    seq(open, commaSep1(item), optional(','), close),
    seq(
      open,
      $._newline,
      $._indent,
      optional($._list_newlines),
      repeat1(seq(item, ',', $._list_newlines)),
      $._dedent,
      close,
    ),
    seq(
      open,
      $._newline,
      optional($._list_newlines),
      item,
      repeat(seq(',', $._list_newlines, item)),
      optional(seq(',', optional($._list_newlines))),
      close,
    ),
  );
}

/* A possibly empty argument list. Non-empty lists inherit the same hanging
 * layout as square- and brace-delimited lists. */
function parenthesizedList($, item) {
  return choice(seq('(', ')'), bracketedList($, '(', item, ')'));
}
