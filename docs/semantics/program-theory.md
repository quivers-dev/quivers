# The program-shape protocol

[`quivers.dsl.program_theory`](../api/dsl/program_theory.md) records a compiled QVR
module's shape in a [panproto](https://github.com/panproto/panproto) schema without
executing the module. An object becomes a vertex. A morphism has edges to its
domain and codomain, and a call has an edge between its caller and callee.

The *program-shape protocol* fixes the vertex kinds, edges, and constraints allowed
in that graph. Quivers also uses panproto to version the grammar and migrate its schemas.

The schema records shape, not values. Two transition tables with the same domain and codomain and
different learned weights give the same schema, though they assign different probabilities.

## 1. `QVR_PROGRAM_PROTOCOL`

`QVR_PROGRAM_PROTOCOL` builds on panproto's shape-graph theories `ThBratSchema` and `ThBratInstance`,
with kinds, constraints, and edge rules for QVR. Its vertices fall into these groups:

| Group | Kinds |
|---|---|
| Sets | one kind for each variant of [`SetObject`](../api/core/objects.md), named by its `kind` field: `finset`, `enum_set`, `product_set`, `coproduct_set`, `free_monoid`, `string_set`, `value_set`, `free_residuated`, `empty_set` |
| Spaces | one kind for each variant of [`ContinuousSpace`](../api/continuous/spaces.md), named likewise: `euclidean`, `complex_euclidean`, `simplex`, `covariance`, `product_space`, and the rest |
| Declarations | `object_decl`, `space_decl`, a kind for each morphism role, `output_decl`, `schema_decl` |
| Declarations of the Quivers Indexed Effect Core (QIEC) | `effect_decl`, `operation`, `instance_decl`, `handler_decl`, `handler_clause`, `handler_parameter`, `computation_decl`, `computation_parameter` |
| Entry points | `program_entry`, `program_parameter`, `program_site` |
| Root | `program` |

Edges record membership in the module, the binding of declarations to values, the components of
products, generators, the domains and codomains of morphisms, and the selected output. Constraints
record names, cardinalities, dimensions, families, roles, and bounds. Every field of a set or a space
is recorded, and an edge to a component carries its position, so `A * B` and `B * A` have different
schemas.

The QIEC group mirrors the checked [`QiecModule`](../api/qiec/module.md) that the compiler keeps as
[`Compiler.qiec_module`](../api/dsl/compiler.md), with one vertex for each effect interface and each
of its operations, each effect instance, each handler and each of its parameters and clauses, and each
computation and each of its parameters. Edges record the interface an instance applies (`instance_of`), the
interface a handler handles (`handles`), the instances a computation's row names (`row`), and what a
body does: the computations it calls (`calls`), the instances it sends requests to (`performs`), and
the handlers it installs (`installs`).

A `program` elaborates to a computation and a `program_entry` vertex, whose `body` edge refers to the
computation. Its `parameter` children carry the role of each parameter (`domain`, `scalar`, `data`,
`observation`, `index_map` for an index map from observation rows to groups, `weight`, `bias`, `table`, or `kernel-input`), its
`site` children the kind, family, and plate axes of each probabilistic step, and its `random` and
`score` edges the built-in instances that its draws and scores address. When the elaboration of a
module's programs fails, the root carries the diagnostic as a `gap` constraint.

An explicit runtime header parameter and an inferred external input both
produce checked entry parameters. The source annotation constrains the type;
uses such as `observe` and `via` determine its role. Static specialization precedes runtime value binding, even when a tensor determines
a static extent. The extracted graph records that checked interface. The probabilistic
body has no additional data-declaration step.

A program and a computation that calls it are vertices of one kind, joined by the same `calls` edge,
so a module that mixes them has one call graph.

## 2. Extraction

`extract_program_schema(compiler)` reads a compiled `Compiler` and returns a `panproto.Schema` with the
protocol name `qvr_program_4`.
[`extract_deduction_schema`](../api/dsl/program_theory.md#quivers.dsl.program_theory.extract_deduction_schema)`(compiler)`
returns a schema in the
`qvr_deduction` protocol, with a vertex for each deduction, each of its rules, and each premise and
conclusion pattern. A deduction records its [semiring](https://en.wikipedia.org/wiki/Semiring) and the status of each law the semiring claims,
a rule its identity and learnable weight parameter in the deduction's
[rule presentation](grammar.md#2-rules), and a pattern its judgment.

The extraction caches emitted runtime objects by Python identity, so that two equal components that
occur separately become two vertices. Otherwise panproto, whose edges form a set, would merge their
edges.

Extraction is deterministic: compiling one module twice gives schemas with the same structure, and every
extracted schema validates against `QVR_PROGRAM_PROTOCOL`.

## 3. What a schema records {#3-what-a-schema-records}

The schema records the static shape of the bindings in the [environment](setting.md#5-environments),
selected metadata of the declarations, and the call, request, and handler structure of each checked
body. Learned tensors, observations, optimizer state, distribution objects, and executable bodies are
not in it: they belong to the compiled model and its serialization.

[`diff_program_schemas`](../api/dsl/program_theory.md#quivers.dsl.program_theory.diff_program_schemas)`(a, b)`
finds structural changes between two schemas. A schema carries the name of its protocol, and the name
identifies the form the schema is written in. Two schemas in different protocols are refused, since their
diff would mix changes of form with changes to the program; extract both again from their sources.
`panproto.diff_schemas` compares any two schemas without this check. Changing a Normal site to a
Gamma site changes the family recorded in the schema. Changing only the learned location of a Normal
site leaves the schema the same, while it changes the model's predictions. Equal schemas thus show equal
shape, not equal denotations.

## 4. Migration

A schema change does not say how to change a model. Source files are migrated with the grammar
migration tooling, which updates declarations and their references
([what `qvr migrate` does](../guides/migration.md#what-qvr-migrate-does)). Learned parameters need a
stated map from old tensors to new declarations, including any change of axis order or dimension
([what survives migration](../guides/migration.md#what-survives-migration)).
