; QVR syntax highlighting queries.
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

; ---------------------------------------------------------------------------
; keywords (derived from grammar literals)
; ---------------------------------------------------------------------------

[
  "Complex"
  "Fin"
  "FinSet"
  "Int"
  "Item"
  "Real"
  "aff"
  "algebra"
  "along"
  "alphabet"
  "arc"
  "arcs"
  "as"
  "assert"
  "assume"
  "at"
  "atoms"
  "attention"
  "authored"
  "auto_intersect"
  "axiom"
  "bijector"
  "binary"
  "binder_select"
  "binders"
  "body"
  "bundle"
  "case"
  "categories"
  "category"
  "ccg"
  "change_base"
  "closure"
  "compose"
  "composition"
  "concatenate"
  "condition"
  "conditional_log_prob"
  "constructor"
  "constructors"
  "contraction"
  "coverage"
  "curry_left"
  "curry_right"
  "dagger"
  "decoder"
  "decoding"
  "deduction"
  "define"
  "dependency"
  "depth"
  "deriving"
  "dim"
  "distribution"
  "edge_kinds"
  "effect"
  "effect_depth"
  "effect_law"
  "else"
  "encoder"
  "entries"
  "eps"
  "equations"
  "estimator"
  "evidence"
  "example"
  "expect"
  "expected_path_cost"
  "experiment"
  "export"
  "extends"
  "factor"
  "false"
  "family"
  "final"
  "fix"
  "for"
  "forall"
  "foreign"
  "formers"
  "forwards"
  "free"
  "freeze"
  "from"
  "handle"
  "handler"
  "hiding"
  "hole"
  "if"
  "implementation"
  "implicit"
  "import"
  "in"
  "include"
  "infer"
  "init"
  "initial"
  "input"
  "instance"
  "instantiate"
  "interpret"
  "intersect"
  "introduces"
  "invert"
  "iterations"
  "join"
  "judgment"
  "keep_shared"
  "labels"
  "lacks"
  "lambek"
  "let"
  "lex"
  "lexical"
  "lexicon"
  "link"
  "logprob"
  "loss"
  "map"
  "marginalize"
  "markov"
  "max_length"
  "message"
  "meta"
  "model"
  "module"
  "morphism"
  "motive"
  "none"
  "not"
  "notation"
  "null"
  "observe"
  "observed"
  "of"
  "omega"
  "on"
  "op"
  "open"
  "operations"
  "ops"
  "out"
  "output"
  "outputs"
  "over"
  "pair_weight"
  "partial"
  "path_entropy"
  "pattern"
  "per"
  "perform"
  "primitive"
  "program"
  "project"
  "property"
  "readout"
  "record"
  "recurrent"
  "recursive"
  "reduct"
  "reference"
  "refines"
  "relation"
  "renaming"
  "report"
  "resume"
  "resumes"
  "return"
  "returns"
  "reverse"
  "rule"
  "rules"
  "schema"
  "scoped_operation"
  "score"
  "seed"
  "semantics"
  "semiring"
  "share"
  "shared"
  "signature"
  "sorts"
  "start"
  "state"
  "states"
  "static"
  "string_graph"
  "structure"
  "support"
  "sweep"
  "syntax"
  "template"
  "terminal"
  "terminating"
  "test"
  "then"
  "theory"
  "tolerance"
  "total"
  "trace"
  "tree_log_prob"
  "tree_partition"
  "trim"
  "true"
  "unary"
  "union"
  "unique"
  "unit"
  "unknown"
  "update"
  "using"
  "var_init"
  "variable"
  "vertex_kinds"
  "via"
  "view"
  "weight"
  "weights"
  "when"
  "where"
  "with"
  "within"
] @keyword

; Sort kinds in structural-compression signatures.
[
  "data"
  "index"
  "object"
] @type.qualifier

; ---------------------------------------------------------------------------
; builtin types (constructor / param-kind heads)
; ---------------------------------------------------------------------------

[
  "Ball"
  "CholeskyFactor"
  "Complex"
  "Correlation"
  "Covariance"
  "Diagonal"
  "FinSet"
  "LowerTriangular"
  "Mor"
  "Object"
  "Orthogonal"
  "Real"
  "Simplex"
  "Space"
  "Sphere"
  "Stiefel"
] @type.builtin

; Registered distribution-family identifiers.
((identifier) @type.builtin
  (#any-of? @type.builtin
    "AdditiveLogRatioNormal"
    "ArmaSeries"
    "AsymmetricLaplace"
    "Bernoulli"
    "BernsteinHazard"
    "Beta"
    "BetaBinomial"
    "Binomial"
    "COMPoisson"
    "Categorical"
    "Cauchy"
    "Chi2"
    "ComplexNormal"
    "ComplexWishart"
    "ContinuousBernoulli"
    "CovarianceSeries"
    "Dirichlet"
    "DirichletMultinomial"
    "DiscreteWeibull"
    "ExGaussian"
    "Exponential"
    "ExtendedBeta"
    "FisherSnedecor"
    "Frechet"
    "GP"
    "Gamma"
    "GaussianMarkov"
    "GeneralizedExtremeValue"
    "GeneralizedPareto"
    "Geometric"
    "GroupLaplace"
    "Gumbel"
    "HalfCauchy"
    "HalfNormal"
    "HalfStudentT"
    "Horseshoe"
    "HurdleGamma"
    "HurdleLogNormal"
    "HurdleNegativeBinomial"
    "HurdlePoisson"
    "Independent"
    "InverseGamma"
    "InverseGaussian"
    "InverseWishart"
    "Kumaraswamy"
    "LKJCholesky"
    "LKJCorrelationFactor"
    "Laplace"
    "LogGamma"
    "LogNormal"
    "Logistic"
    "LogisticNormal"
    "LogitBeta"
    "LogitNormal"
    "LowRankMVN"
    "MatrixNormal"
    "Mixture"
    "MixtureNormal"
    "Multinomial"
    "MultivariateNormal"
    "MultivariateStudentT"
    "NegativeBinomial"
    "Normal"
    "Normalize"
    "OneHotCategorical"
    "OrderedLogistic"
    "OrderedProbit"
    "Pareto"
    "PointMass"
    "Poisson"
    "Pushforward"
    "RelaxedBernoulli"
    "RelaxedOneHotCategorical"
    "Restrict"
    "SarSeries"
    "ShiftedLogNormal"
    "SkewNormal"
    "StudentT"
    "Transformed"
    "Truncate"
    "Truncated"
    "TruncatedNormal"
    "Uniform"
    "VonMises"
    "Weibull"
    "Wiener"
    "Wishart"
    "ZeroInflatedAsymmetricLaplace"
    "ZeroInflatedBetaBinomial"
    "ZeroInflatedBinomial"
    "ZeroInflatedNegativeBinomial"
    "ZeroInflatedPoisson"
    "ZeroOneInflatedBeta"))

; ---------------------------------------------------------------------------
; builtin functions (combinators, intrinsics)
; ---------------------------------------------------------------------------

[
  "Deduction"
  "FreeMonoid"
  "FreeResiduated"
  "cap"
  "chart_fold"
  "cup"
  "fan"
  "from_data"
  "identity"
  "parser"
  "repeat"
  "scan"
  "stack"
] @function.builtin

; Checked pure builtins are identifiers rather than grammar literals.
((identifier) @function.builtin
  (#any-of? @function.builtin
    "abs"
    "acos"
    "acosh"
    "adjoint"
    "amax"
    "amin"
    "analytic"
    "ar_to_pacf"
    "arg"
    "argmax"
    "argmin"
    "argsort"
    "arma_autocovariance"
    "arma_log_density"
    "arma_log_spectral_density"
    "asin"
    "asinh"
    "assoc_legendre"
    "assoc_legendre_normalized"
    "assoc_legendre_table"
    "atan"
    "atanh"
    "bernstein"
    "bernstein_basis"
    "betainc"
    "betaincc"
    "bspline_basis"
    "ceil"
    "chebyshev_t"
    "chebyshev_u"
    "cholesky"
    "cholesky_solve"
    "cis"
    "compact"
    "complex"
    "concat"
    "cond"
    "conj"
    "connected_components"
    "convolve"
    "correlate"
    "cos"
    "cosh"
    "cummax"
    "cummin"
    "cumprod"
    "cumsum"
    "cyclic_bspline_basis"
    "det"
    "dft"
    "dft_frequencies"
    "diag"
    "diagonal"
    "digamma"
    "directed_tree_log_partition"
    "dpp_log_prob"
    "dpss"
    "eigh"
    "eigvalsh"
    "elu"
    "erf"
    "erfc"
    "erfcx"
    "erfinv"
    "exp"
    "expm"
    "expm1"
    "filter"
    "filtfilt"
    "finite"
    "flatten"
    "flip"
    "floor"
    "fold"
    "fourier_basis"
    "gammainc"
    "gammaincc"
    "gather"
    "gauss_hermite"
    "gauss_jacobi"
    "gauss_laguerre"
    "gauss_legendre"
    "gegenbauer"
    "gelu"
    "glu"
    "gmrf_log_density"
    "hermite"
    "hermite_e"
    "i0"
    "i0e"
    "i1"
    "i1e"
    "idft"
    "im"
    "int"
    "interpolate"
    "interval_upper"
    "inverse"
    "irdft"
    "ispline_basis"
    "jacobi"
    "kaiser_taper"
    "kalman_predict"
    "kalman_predict_factor"
    "kalman_update"
    "kalman_update_factor"
    "kron"
    "laguerre"
    "layer_norm"
    "legendre"
    "legendre_table"
    "length"
    "lfilter"
    "lfilter_zi"
    "lgamma"
    "log"
    "log10"
    "log1mexp"
    "log1p"
    "log1pexp"
    "log2"
    "log_add"
    "log_betainc"
    "log_betaincc"
    "log_diff"
    "log_gammainc"
    "log_gammaincc"
    "log_mass"
    "log_ndtr"
    "log_prob"
    "log_probability"
    "log_softmax"
    "logdet_pd"
    "logm_spd"
    "logsigmoid"
    "logsumexp"
    "logsumexp_over"
    "lstsq"
    "map"
    "matmul"
    "matrix_norm"
    "matrix_power"
    "matrix_rank"
    "max"
    "mean"
    "median"
    "min"
    "mish"
    "mspline_basis"
    "natural_spline_basis"
    "ndtr"
    "ndtri"
    "normalize"
    "observation_status"
    "observation_weight"
    "odeint"
    "ordered_window_sum"
    "outer"
    "pacf_to_ar"
    "pacf_to_ma"
    "pairwise_slope_medians"
    "pinv"
    "polar"
    "polygamma"
    "positive_parameter"
    "pow"
    "powm_spd"
    "prod"
    "projective_tree_partition"
    "qr"
    "quantile"
    "rdft"
    "rdft_frequencies"
    "re"
    "real"
    "reciprocal"
    "reindex_axis"
    "relu"
    "relu6"
    "resample_poly"
    "rms_norm"
    "round"
    "rsqrt"
    "rts_step"
    "runs"
    "sar_log_density"
    "scale_weight"
    "scan"
    "scatter_add"
    "sdeint"
    "segment_max"
    "segment_min"
    "segment_sum"
    "segmented_fir"
    "select"
    "selu"
    "series_covariance_log_density"
    "sigmoid"
    "sign"
    "silu"
    "sin"
    "sinc"
    "sinh"
    "slice"
    "slogdet"
    "softmax"
    "softmin"
    "softplus"
    "softsign"
    "solve"
    "sort"
    "sosfilt"
    "sosfiltfilt"
    "sparse_logdet"
    "sparse_matvec"
    "sparse_quadratic_form"
    "sparse_solve"
    "sph_harm_real"
    "sph_harm_real_table"
    "sqrt"
    "sqrtm_spd"
    "square"
    "std"
    "string"
    "string_compare"
    "string_hash"
    "sum"
    "svd"
    "svdvals"
    "tan"
    "tanh"
    "taper"
    "topk"
    "trace"
    "transpose"
    "triangular_solve"
    "trunc"
    "unflatten"
    "var"
    "vector_norm"
    "weight"
    "weight_value"
    "whittle_log_likelihood"
    "xlog1py"
    "xlogy"))

; ---------------------------------------------------------------------------
; operators
; ---------------------------------------------------------------------------

[
  "!"
  "!="
  "%"
  "&&"
  "*"
  "+"
  "++"
  "-"
  "--"
  "->"
  "."
  ".."
  "..."
  "/"
  ":"
  ":="
  ":>"
  "<"
  "<-"
  "<<"
  "<="
  "="
  "=="
  "=>"
  ">"
  ">="
  ">>"
  ">>>"
  "?"
  "@"
  "\\"
  "|"
  "|-"
  "|->"
  "||"
  "~"
  "~>"
  "⊢"
] @operator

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
