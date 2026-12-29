# Quivers Indexed Effect Core

Every executable QVR declaration elaborates to the Quivers Indexed Effect Core
(QIEC). Both the [reference machine](#reference-evaluator) and the transpilers
read QIEC terms. Its type system combines indexed families in the manner of
[generalized algebraic data types](https://en.wikipedia.org/wiki/Generalized_algebraic_data_type)
(GADTs) [@xi2003guarded] with [effect rows](https://en.wikipedia.org/wiki/Row_polymorphism)
and [effect handlers](https://en.wikipedia.org/wiki/Effect_system) [@plotkin2009handlers].

*Elaboration* is the compiler step that rewrites a source declaration into explicit QIEC terms.
Indexed families, effect interfaces, instances, handlers, and typed
computations are written in QIEC directly. A probabilistic `program` is notation for a named
computation over the two *effect instances* `random` and `score` that every module has built in,
where an effect instance is one named occurrence of an effect interface.
The source syntax, typing rules, and diagnostics of each form are specified in the
[QVR language reference](../reference/qvr/index.md).

A module passes through three tools on its way to QIEC. The [tree-sitter](https://tree-sitter.github.io/)
grammar parses the whole surface into one source AST. Quivers then projects the indexed
declarations through the public `GADT` API of [didactic](https://github.com/panproto/didactic),
the library whose `Model` types hold the data values of quivers, and didactic checks that
projection against its compiled first-order theory. The module finally lowers along the route
from the source protocol `QVR_SOURCE_VERSION` (in `quivers.dsl.qiec_lowering`) to
`qiec-core/v1alpha2`, the identifier of the core's
[application binary interface](https://en.wikipedia.org/wiki/Application_binary_interface) (ABI),
and the result is held to the deterministic serialization contract of the Python core.

## Terms

| Term | Meaning |
|---|---|
| Kind | The type of a static argument, such as a type or an index. |
| [Telescope](https://ncatlab.org/nlab/show/telescope) | An ordered list of typed binders in which later types may mention earlier binders [@debruijn1991telescopic]. |
| Parameter and index | The arguments of an [inductive family](https://ncatlab.org/nlab/show/inductive+family) that stay fixed across constructors (parameters) and those a constructor may refine, such as a vector length (indices) [@dybjer1994inductive]. |
| Equality evidence | A checked justification for treating two index expressions as equal within a scope. |
| Effect row | The effect instances a computation may still request [@leijen2014koka]. |
| [Continuation](https://en.wikipedia.org/wiki/Continuation) | The rest of the computation after an operation request. |
| Resumption grade | How many times a handler clause may resume its continuation: never (`0`), at most once (`aff`), exactly once (`1`), or any number of times (`omega`). These are the zero, affine, linear, and unrestricted multiplicities of [substructural typing](https://en.wikipedia.org/wiki/Substructural_type_system) [@atkey2018syntax]. |
| Stable identifier | A persistent identity used for dispatch, independent of the name shown to a user. |
| Typed hole | The value [`HoleValue`][quivers.qiec.terms.HoleValue], well typed at its goal type and at no other. The reference machine holds it as a hole closure and stops a step that inspects it with an indeterminate result; every export path refuses a module that contains one ([Typed holes](../semantics/typed-holes.md)). |

## Serialized data and runtime attachments {#two-boundaries}

### Parameter stages

Program and computation headers share a static telescope and a runtime value
telescope. For programs, object and morphism parameters live in `[...]`, while
typed external tensors and scalar hyperparameters live in `(...)`. Elaboration
places the former in the static context and the latter in the entry's checked
value parameters, using the same core representation as `define`.

An explicit input annotation and an inferred free input thus produce the same
kind of parameter. Observation and index-map roles remain metadata derived from
uses; the annotation does not add an operation to the effectful body. Binding
may solve static extents from the runtime values before specialization, without
making those extents runtime tensor axes or random variables. See the
[formal parameter semantics](../semantics/programs.md#31-static-and-runtime-telescopes)
and the [language-wide syntax reference](../reference/qvr/index.md#parameter-telescopes).

Family parameters and indices retain their separate type-level notation:
`Vec[A](n)` has a uniform parameter `A` and refinable index `n`, both static.
This distinction must survive elaboration even though a family index uses
parentheses at the source boundary.

A program runtime `Nat` annotation lowers to the arithmetic carrier `Int` with
`ProgramParameter.constraint="nonnegative"`. Preserve this field through IR
conversion and serialization: both native and reference `run_program` and
`sample_program` validate integer inputs and their nonnegative restriction. A
static `Nat` remains an index-sort binder rather than a constrained runtime
parameter.

The serialized core contains only typed, deterministic data: kinds, telescopes,
declarations of indexed families, effect interfaces, rows, handler signatures, value and computation
terms, source provenance, and equality evidence. Python callables and mutable resources are
never part of it.

Core records are immutable didactic models with keyword-only construction.
Use `with_` to construct a validated update. Recursive fields retain their
typed child records, and nominal references compare by stable identifier even
when their display names differ. For instance, renaming a
[`TypeConstructorRef`](../api/qiec/types.md#quivers.qiec.types.TypeConstructorRef)
does not change the identity of a type application that uses it. The
[wire codec](../api/qiec/serialization.md) records each declared field in order
and accepts only its explicit set of kernel record types.

The runtime associates stable identifiers with values and handler implementations that live
only in the running Python process. An *attachment* is such a value
or handler, for instance a PyTorch module for a neural component, addressed by a stable QIEC
identifier and never serialized with the module (`RuntimeAttachments` in
[`quivers.qiec.evaluator`](../api/qiec/evaluator.md)). A *provider* is an object that binds
attachments and type validators into a run ([`RuntimeProvider`](../api/qiec/execution.md)).
The closest standard notion is a [foreign function interface](https://en.wikipedia.org/wiki/Foreign_function_interface).

Consider a source program that draws `mu`, computes a Normal density for an observed `y`, and
returns `mu`. Its core term constructs a distribution, asks `Random` for a draw, asks `Score` to
add a log weight, and returns the value. A sampling runtime, a replaying runtime, and a target
language can each interpret those requests in their own way while the checked structure stays
the same. Serializing the term keeps each operation's identity and argument types. A process
that loads the module must obtain the implementations from a matching provider.

## Structure declarations {#structure-declarations}

A module says more than its computations. It declares the objects its programs
map between and their sizes, the domain and codomain of every program and
deduction, the rules of a deduction with their weights and learnability, the
states, arcs, and labels of a weighted relation, losses, encoders, decoders,
contractions, categories, schemas, bundles, syntax declarations, judgments,
semiring instances, and the theories, views, and models of its theory layer. The
compiled runtime and every transpile plan read these declarations, so the
checked module records each of them as a
[`StructureDecl`](../api/qiec/structures.md#quivers.qiec.structures.StructureDecl)
in `QiecModule.structures`, in source order.

A structure declaration has a stable
[`StructureId`](../api/qiec/structures.md#quivers.qiec.structures.StructureId)
derived from the module, its kind, its name, and the number of earlier
declarations of the same kind and name; its kind and name; and a *structure
term* holding its whole content. An export declares no name: it is named by
its position among the module's exports and records that position as content,
since the first export is the module's primary entry. A statement that declares
several independent names (`object A, B : FinSet 3`) declares each separately.

A structure term is a first-order tree over thirteen forms:

| Form | Meaning |
|---|---|
| `TermNode(head, fields, metadata)` | a record of the declaration language: its form, labelled content fields, and labelled source positions and documentation |
| `TermRef(target)` | a reference to another structure declaration, by identity |
| `TermBinder(spelling)` | a name the declaration binds |
| `TermName(spelling)` | an occurrence of a bound name, or a free data name of a program |
| `TermSelf()` | the declaration's own name |
| `TermText`, `TermInt`, `TermReal`, `TermNonFinite`, `TermBool`, `TermNone` | literal content; `TermNonFinite` holds an infinite or not-a-number real, which the wire format admits only as this form |
| `TermSequence(items)`, `TermMapping(entries)` | ordered sequences and key-sorted mappings |

A record omits a field equal to its form's default, so one declaration has one
term. The encoding ([`quivers.dsl.structure_terms`](../api/dsl/structure_terms.md))
is total and exact: every field of every record a statement holds is content or
metadata, and decoding a term gives back the statement it encodes. The ordinary
compiler builds the runtime from the decoded statements, and a transpile plan
reads the decoded statements of the checked module it plans; neither reads the
source a second time. A compiled program refuses a checked module whose
structure declarations differ from the ones it was built from.

The core checks every structure declaration with its module:

- identities are distinct and derive from the declaring module, the kind, the
  name, and the occurrence;
- exports are numbered in order from zero, and only exports carry an order;
- every reference names a structure declaration of the module;
- a record's field labels are distinct, a mapping's keys are distinct and
  sorted, reals are finite, and every name is a single non-blank token.

Computations, families, and constructors are not referenced by identity from
a structure term: a module derived from a checked one, such as a target's
selected scope or its first-order translation, may drop computations a
structure mentions, so a structure names them by content.

How each string of a statement enters its term follows its role. Source
positions and documentation are metadata. A statement's own name is `TermSelf`,
so two declarations with the same content are the same declaration, except for
the *nominal* kinds of
[`NOMINAL_KINDS`][quivers.dsl.structure_terms.NOMINAL_KINDS]: a category is an
atom distinct from every other atom by its name alone; a morphism, encoder,
decoder, or relation owns learned parameters that the compiled runtime and its
fit state key by its name; and a theory's name is its identity of origin. Their
name is content. A deduction is not nominal: the core reads its learned weights
at a [`ParameterName`][quivers.qiec.ParameterName], whose owner and member path
are names like site labels, so renaming a deduction keeps its hash.
A binder (a deduction's atoms and rule names, the schematic variables of its
rules, a rule's variables, a program's parameters and the names its steps bind,
the variables of encoder and decoder rules, a syntax declaration's sorts and
constructors) is a `TermBinder`, and every occurrence of the bound name in the
declaration a `TermName`. Every other identifier is a reference when it names
another structure declaration and content otherwise (a builtin family, a
semiring, an operator), except that a free variable of a program is one of its
data names, a `TermName` like the program parameters of its entry. String
literals, labels, and keyword-argument names are content.

### Deductions in the core

A deduction is a structure declaration and a set of computations. The
computations (`G.run`, the hidden `G.$derive`, the chart operations, and one computation per
rule instance) are how the reference machine searches the deduction; the
structure declaration records the deduction as written: its domain and
codomain, its options, its atoms, and its rules, each with the weighting the
rule declares (`#[learnable]`, `#[weight = e]`, `#[parent = r]`). A rule's
weighting is a field of the rule's record, so a weighting that the computations
do not read (under a semiring with no learned weights) is still part of the
deduction's meaning, and its learned parameters are still allocated by the
runtime built from the declaration.

#### Interpretations of a parameter's certificates

The families the checking program declares for a deduction parameter hold no node for a rule, so
that generic code cannot assume the bound's rules are all there are. An interpretation over the
parameter still has to be checked against those nodes. The module elaborator therefore records each
such bound beside the program, as a
[`DeductionBound`][quivers.dsl.ast_nodes.DeductionBound] in `Module.bounds`, and the elaborator
builds the nodes' types from its composed declaration for the clause check alone. The checked fold
is stated and not defined: its body calls itself, as every computation known by its type alone does.
Each application of the functor contributes the interpretation over its argument to the run-time
program, and the same declaration to the checking program at a line that locates a refusal at the
application. The run-time folds are ordinary computations, named
`main.Sizes(main.Long):size`, with `main.Sizes(main.Long):size.convert` where the argument has laws.

#### Requirements of generic code

Generic code over `module D : Deduction extends S` is checked against an item
family for `D` that the module elaborator declares in the checking program. An
atom `S`'s rules never apply has no slots in `S`, so the family's constructor
for it takes the slots generic code's uses require: `Int`, `D.Item`, or an
abstract type per open class. The requirements fix these declared field types,
and the checker types generic code against them. The checker's typing therefore
cannot supply the requirements. They are read before checking, from the
declarations alone, by
[`infer_requirements`][quivers.dsl.modules.infer_requirements]
(`quivers.dsl.modules.generic_uses`).

That reading keeps a type environment for the locals of each declaration and
follows every binding form of the checking program in scope order: parameters
and annotated binders, `let x <- c` at the result type of `c`, `let x = v`,
destructuring `let`, `case` patterns (a constructor pattern gives each field
its declared type at the scrutinee's type arguments), tuple, `as`, and or
patterns, and the binders of handler clauses. A value passed where a
declaration expects a type is checked against that type. A variable whose type
is `D.Item` or `Int` fixes the sort of each slot it fills, and a variable whose
type the declarations leave open shares the class of each slot it fills. The
value, pattern, computation, and handler clause kinds each have a rule, and
[`handled_kinds`][quivers.dsl.modules.handled_kinds] lists them. A kind without a rule raises `TypeError` rather
than being skipped, and a test checks that every concrete kind of the syntax
tree has a rule. Declared types are matched against actual types, and
instantiated, field by field, so every type and index kind is covered by its
structure.

## The static checker {#static-kernel}

The checker separates family parameters from refinable indices. A `FamilyDecl` fixes both
telescopes, and each `ConstructorDecl` gives its fields and result indices. Case analysis states
an explicit `CaseMotive`, the result type as a function of the scrutinee's indices
[@mcbride2002elimination]. Refining a branch introduces *rigid type variables*, fresh constants
that stand for an unknown index inside that one branch [@peytonjones2006simple], together with
local equality evidence. Neither may escape the branch in which it was introduced.

Each branch establishes index equations
([`IndexEquation`][quivers.qiec.coverage.IndexEquation]): every scrutinee index equals the
constructor's result index at the branch's skolems. The checker keeps them as the branch's givens
and solves them, together with
the givens of every enclosing branch, by first-order unification
([`solve_equations`][quivers.qiec.coverage.solve_equations]), which assumes only that distinct
constructors are distinct and that constructors are injective. A constructor is omitted from the
coverage obligation, and its branch from the inferred effect row, exactly when its equations have
no solution under those givens. So a constructor that an enclosing match rules out is not demanded
at any depth: in a `Cons[k]` branch over `Vec[A](S(S(Z)))`, the tail's type `Vec[A](k)` is read
under `S(S(Z)) = S(k)`, and `Nil` is impossible there. An equation the unifier cannot decide (one
over a sum of index variables) is left open: the branch stays in the obligation and the effect row,
so coverage never erases effects on the basis of an unproved contradiction.

A [`Case`][quivers.qiec.terms.Case] may have a default, `otherwise`: the computation run for every
constructor that no branch names. The checker infers it once, under the case's own givens. It
receives no equation of a constructor's indices, so its type must be the motive at the scrutinee's own
indices, and the same body is well typed at every constructor it stands for. The checker refuses a
default when a branch names each constructor of the family. Whether a constructor is named, and not
whether it is possible, decides this, since a substitution can make a constructor impossible. A
default may thus stand only for constructors that are impossible at some instance. It is then checked
all the same, and its row does not join the case's.
`expanded_module`, in `quivers.qiec.case_default`, writes each default as a branch for
every constructor it stands for. The [target
representation](../semantics/transpile-architecture.md), in which a case has one branch per constructor, is
built from this expansion.

The same givens decide type equality inside a branch. The checker has one type equality,
conversion ([`CheckContext.converts`][quivers.qiec.checking.CheckContext.converts]): two types
convert when they are equal under the most general unifier of the givens in scope
([`equal_under`][quivers.qiec.coverage.equal_under]). Every comparison of the type a term has with
the type its position requires is a conversion: call, request, resume and handler arguments and
results, `let` and bind annotations, the arms of an `if` or a variant case, constructor fields, a
branch's result against the motive, loop states, function bodies, and the entries of record and
effect rows ([`CheckContext.entails_row`][quivers.qiec.checking.CheckContext.entails_row] reads row
predicates under the same unifier). So `Vec[A](n)` and `Vec[A](Z)` are the same type in a branch
whose givens include `n = Z`, and a field `k : Ar(b)` bound by matching `Boxed[b]` on a
`Box(a)` may be passed to `use[a]`, whose parameter is an `Ar(a)`. Outside every branch there are no
givens, and conversion is syntactic equality. Identities are still compared as identities: a local's
recorded type, a branch's canonical skolems, equality evidence, binder kinds and sorts, row labels
and tails. Conversion is sound, since equality under the most general unifier is exactly equality
in every instance the givens admit.
The reference machine is unaffected: it dispatches on the constructor a value carries, and every
branch it can select is one the checker accepted.

Effects are parameterized interfaces, so `State[Int]` and `State[String]` share a declaration and
remain distinct applied interfaces. Each declared instance also receives its own stable
`EffectInstanceId`, which keeps two state cells of the same type apart in an effect row.
Operations may bind further static arguments. Checking a request substitutes both the interface
telescope and the operation telescope before it checks argument and result types.

Handlers state their coverage and resumption contracts as serializable data. The checker records
coverage (`total` or `partial`) separately from forwarding of unknown operations, and records the
resumption grade of each clause. The reference machine enforces the grades at run time. A total
handler removes exactly the matched instance from the row. A partial handler keeps it. A partial
handler that declares forwarding passes operations it does not cover to an outer handler.

## Stable serialization

[`quivers.qiec.dumps`](../api/qiec/serialization.md) and `quivers.qiec.loads` encode the
stable core in the `qiec-json/v4` envelope under the ABI identifier `qiec-core/v1alpha2`. The
codec is an allowlist over QIEC records, identifiers, enums, tuples, bytes, and JSON scalars. It
rejects unknown node tags, malformed records, non-finite floats, runtime attachments, and Python
callables. Encoding is deterministic: the same core graph yields the same JSON text, and thus
the same UTF-8 bytes.

The envelope records the module's compilation-local custom distribution
contracts and its [structure declarations](#structure-declarations). The
contracts reuse the checked family parameter and dependent-shape records;
native factories remain runtime bindings and never enter the wire graph.
Readers require version 4 and every declared field. Other wire versions,
missing or unknown fields, and incompatible ABIs are errors, so checked JSON
is regenerated from its authored source rather than read across versions;
decoding never adds missing contracts or invents a native implementation from
a family name. Every stable identifier mixes in the ABI identifier, so a
module checked against another kernel shares no identity with this one.

The format and ABI identifiers belong to the serialized format. An authored effect
declaration contains only its name, its static telescope, and its operation signatures.

The format does not depend on the internal model of didactic or on the generic carrier of
[panproto](https://github.com/panproto/panproto), the schema and migration toolkit that versions
the QVR grammar. Didactic checks a temporary GADT projection and settles the exact source and
target versions before lowering completes. Panproto can carry the envelope without reading its
nodes. QIEC itself owns stable identities, the distinction between parameters and indices, the
typed allowlist, the rejection of malformed nodes, and the reference semantics.

## Content identity {#content-identity}

Every declaration of a checked module, structure declarations included, has a
*content hash*: a [BLAKE3](https://github.com/BLAKE3-team/BLAKE3) digest of its
*core form*, the stable wire encoding of the declaration after
alpha-normalization. [`quivers.qiec.content_hash`](../api/qiec/content_hash.md)
computes it, `qvr hash` prints it, and fits, query results, test passes,
lockfile pins, site identities, and stored runs are keyed by it.
[Content identity](../semantics/content-identity.md) states what enters the
core form; this section states what a change to the core owes it.

The core form is derived from the same records the wire codec admits, so a new
field of a core record enters every hash as content by default. That default is
sound, since an unlisted field can only make a hash change where it could have
stayed the same. A field that only names, locates, or documents must be listed
as metadata, and a field that binds or references a name must be given its role,
in the field tables of `quivers.qiec.content_hash`; otherwise a rename or a
reformat changes hashes that should not move. Three further rules govern names:

1. a local binder becomes a de Bruijn level, a static binder and every name the
   core resolves by spelling (a site label, a plate axis, a program parameter, a
   [`ParameterName`][quivers.qiec.ParameterName]'s owner and member path) become
   ordinals, and the names free in a declaration form its free-name interface;
2. a reference to another declaration of the module becomes that declaration's
   hash with the substitution of the referrer's ordinals for its free names, and
   mutually recursive declarations are hashed as one canonically ordered
   component, member $n$ of a component with hash $h$ being $h.n$;
3. a structure declaration that the core also elaborates is hashed through its
   elaboration: a program's parameters, steps, and returns are its entry, so they
   are metadata of the program's structure term, which carries a reference to
   the entry instead.

Every digest is domain-separated by the hash format
[`CONTENT_HASH_FORMAT`][quivers.qiec.content_hash.CONTENT_HASH_FORMAT] and the
ABI identifier [`QIEC_ABI`][quivers.qiec.identifiers.QIEC_ABI], never by the
source grammar. A change of surface syntax that elaborates to the same core
thus keeps every hash, which is what lets the migration hash gate require
every syntactic hop to preserve the hash of every declaration it rewrites. A
change to the core's ABI changes every hash at once; it also changes
the ABI identifier. A stored artifact is read only by the core identified
when the artifact was computed.

A change to the core or to the core form is tested in both directions:
`tests/qiec/test_content_hash.py` and `tests/qiec/test_structure_hash.py` show
that renamings, reorderings, and reformattings keep hashes, and that a change to
any constant, constructor, rule, option, or size changes them.

## Reference machine {#reference-evaluator}

The *reference machine* is the library's interpreter for QIEC ([`quivers.qiec.evaluator`](../api/qiec/evaluator.md)).
It is a small-step [CEK machine](https://en.wikipedia.org/wiki/CEK_Machine) for `Return`, `Bind`,
`Perform`, `Handle`, and indexed `Case`, and it fixes what a checked program means operationally,
in the manner of a [definitional interpreter](https://en.wikipedia.org/wiki/Interpreter_(computing))
[@reynolds1972definitional]. Handlers are lexically scoped and deep [@kammar2013handlers]. A deep
handler is reinstalled around the continuation it resumes, while effects that the clause body
itself performs go only to outer handlers. Dispatch checks the exact applied interface as well as the instance and the
operation identifier.

A handler's parameters are values of the machine's handler frame. A resumption pushes the captured
frames with the handler's frame at the values the `resume` names, so no frame is ever updated in
place and the shots of an unrestricted clause never share one.

The machine enforces resumption grades when it runs a handler clause. A grade `0` clause cannot
resume, an affine clause resumes at most once, and a linear clause resumes exactly once. An
unrestricted clause may resume several times only when the captured context is duplicable. A
scalar or a tensor is, since the machine never mutates one; a tuple, a constructor value, a record
or a variant is when its parts are, and so is a law a program constructs from a family, whose parts are its parameters; any other value, a finite law a host supplies among them, is only when a provider marked it duplicable. Each unrestricted shot appends its ordinal to the request address. Linear and affine
resumptions retain the surrounding shot path.

A direct effect in a linear clause also records the site of the request that entered the clause.
When distinct acyclic call paths reach one request site, the clause address includes the captured
call sites in outer-to-inner order, including the lexical sites of tail calls. A retained recurrent
call contributes its reference-machine activation ordinal. The discharger allocates each inlined
call and local instance at its original execution point, and resumption restores the captured
continuation's address scope. A retained call inherits its enclosing relative shot and clause path
until it returns. An observable handler return uses the activation allocated at installation.
An outer clause that captures a return or a local instance includes that activation in its own
clause address. The pass retains reference execution when an open residual row or a possible
interleaved multi-shot resumption prevents it from preserving the trace address.

The built-in prelude declares the following interfaces, each with reference handlers:

- `Random` and `Score`, with drawing, conditioning, intervention and replay, and trace forwarding;
- `State[S]` and `Abort[E]`;
- `Choose`, for nondeterminism that resumes more than once;
- `Weight[K]`, for accumulation with an operation the caller gives;
- `Compute[X, A]`, through which a program reaches a Python computation it depends on, such as a
  morphism or a closure;
- `Param`, through which a computation reads a learned parameter by name.

A foreign handler may state what it computes in its declaration's `foreign` field: a semiring sum
over the shots of a search, a semiring product of a scope's weights, an enumeration of a finite
draw, or the settlement of an iteration's stop
([`quivers.qiec.foreign`](../api/qiec/foreign.md)). The core provider builds such a handler from
that statement, and a semiring handler first requires its semiring to establish the laws it uses.

These handlers state the reference behavior in executable form. A backend may implement the same
behavior with its own optimized routines. Samplers, observation tables, semiring operations,
state cells, and trace recorders remain attachments.

### Numbers are tensors

Every number the machine computes is a tensor ([`quivers.qiec.numbers`](../api/qiec/numbers.md)):
a `Real` or a `LogWeight` is a scalar tensor of the run's real dtype, an `Int` a scalar `int64`
tensor, a `Bool` a scalar `bool` tensor, and a `Tensor` of one of these element types a tensor of
its shape. Strings, constructors, products, and tensors of structured elements keep their host
form. The run's dtype and device are a `NumberDomain`, fixed by its attachment table. A run of host
values is in `float64`, the precision of a Python number; a run of tensors may take their dtype.

Every primitive, reduction, gather, comprehension, and matrix operation is a torch operation, so the
machine keeps the gradient of everything it computes, through calls, recursion, and handlers. A
selection gives its whole gradient to the first of tied operands. A partial primitive refuses an
argument outside its domain rather than answering NaN. A number leaves the tensor form only where
a discrete value is read: the condition of a branch, an index into a tuple of structured values,
the key of an item, and a number a report states. Values from the host are converted where they
enter (a run's arguments, attached values, the sites and parameters a run is given), and
[`host_value`][quivers.qiec.numbers.host_value] converts a result to plain data when it is
serialized. [`invoke_entry`][quivers.qiec.entries.invoke_entry] keeps the tensors in its result.

A distribution construction evaluates to a [`RuntimeDistribution`](../api/qiec/distributions.md),
which samples and scores through the run's `DistributionBackend`. The reference backend
implements every family of the [distribution family registry](../api/qiec/families.md) in plain
Python. It reads its arguments as host numbers, so it has no derivative, and it refuses an argument
that carries a gradient rather than detach it. The
[tensor backend](../api/continuous/tensor_backend.md) builds each family's torch distribution as the
compiled runtime does and keeps every gradient; a run whose log joint is differentiated uses it, and
`invoke_entry(..., distributions=TensorBackend())` runs an entry under it, so the gradient of a
density or of a `marginalize` block's log marginal reaches the entry's arguments. The scalar families sit beside the backend, and the structured and compositional families
are in [`quivers.qiec.reference_families`](../api/qiec/reference_families.md). The small amount of
linear algebra that the matrix families need is written out rather than taken from a library.

Each reference density is held to the PyTorch definition that the transpile probes use, or, where
PyTorch has no class for the family, to the definition in the compiled runtime. The reference
machine is thus a [test oracle](https://en.wikipedia.org/wiki/Test_oracle) against which a host
runtime can be checked. Here and below, the *compiled runtime* is the PyTorch implementation of a
module (`Program`, `MonadicProgram`), used for gradients, stochastic variational inference (SVI), and Markov chain Monte Carlo (MCMC).

The LKJ parameters leave the draw's size open. The reference backend takes it from
the constructed type's event extents. A `Transformed` chain names its transforms in
a comma-separated string over `exp`, `log`,
`sigmoid`, `logit`, `softplus`, `tanh`, and `neg`, applied from left to right.

### Running entry points

A checked module's entry points are its `define` computations and its programs.
[`entry_points`][quivers.qiec.entries.entry_points] lists them and
[`invoke_entry`][quivers.qiec.entries.invoke_entry] runs one. `qvr run FILE ENTRY [JSON ...]`,
the REPL command `:run`, and [`Program.run`][quivers.program.Program.run] all call
`invoke_entry`. An entry thus validates its arguments, selects its providers, records its trace,
and fails with the same `qiec-run-*` codes whichever of these reaches it.

A computation is run in four steps:

1. it is selected as a `NamedComputation`;
2. its static telescope is specialized, with `--static NAME=TERM` giving a closed type, index, or
   effect application for each binder;
3. its value arguments are validated;
4. its body is evaluated with a fresh attachment table under the configured providers.

`--runtime FILE.json` selects the built-in `core` runtime or the installed `quivers.qiec_runtime`
providers, without placing executable objects in the configuration file.

A program is run by [`sample_program`][quivers.qiec.program_runtime.sample_program]. It extends the
module with a wrapper computation, which is checked like any other computation before it runs.
The wrapper handles the program's `random` instance by replaying the sites given with `--site
NAME=JSON` and drawing and scoring every other site. It handles the `score` instance with an
accumulator, and it returns the program's value paired with the accumulated log weight.

The program's parameters are its data inputs (names it reads but does not bind), observations, index maps (role `index_map` in the
API), and scalars, given by position or by name (`--data NAME=JSON`). An *index map* is an integer
array that assigns each observation row to a group. The run infers an open extent from the lengths of the corresponding data axes.
Pass an extent as a static argument when it remains unspecified by the data, as
with a template's object parameter.

Each invocation owns its state:

- observations and conditioned sites are arguments of the run;
- the module's parameter store answers `Param` requests from the values the run is given;
- draws use the reference generator, which `--seed N` reseeds;
- the score accumulator and the trace belong to the wrapper's attachment table;
- no handler stack outlives the call.

[`run_program`][quivers.qiec.program_runtime.run_program] is the replaying form. It requires a
value for every site and scores the log joint density. Both return the value and the log joint as
the machine holds them, as tensors with the gradient of every tensor the run was given.

`--fuel STEPS` bounds the number of evaluation steps, since a recursive computation may never
return. Running out of this fuel raises the `qiec-run-fuel` diagnostic. `--trace` writes stable
events in plain text. `--json` writes one document holding the result, the specialized result
type, the runtime label, the trace, the kind of the entry, and, for a program, its log joint.

The REPL exposes the same boundary through `:runtime`, `:run`, and `:detach`, and the status bar of
the Textual interface shows the active runtime and the latest result. Failures of arguments,
specialization, providers, validators, evaluation, and results keep their `qiec-run-*` codes
across the CLI, the REPL, and the TUI.

### Programs on the reference machine

A compiled `MonadicProgram` runs on the same machine.
[`rsample`][quivers.continuous.programs.MonadicProgram.rsample] and
[`log_joint`][quivers.continuous.programs.MonadicProgram.log_joint] run the program's encoding as a
QIEC computation under the active effect handlers, through the installed
[`ProgramEvaluator`][quivers.continuous.programs.ProgramEvaluator]. A `clamp`, `do`, `trace`, or
reweighting handler in scope thus applies to every draw and every score, and the joint that
`log_joint` reports is the one that `trace` accumulates.

Each Python step is encoded over the values it reads. These are a draw's arguments, the names a
closure declares through [`reading`][quivers.continuous.program_steps.reading], or, when a closure
declares none, every value bound so far. Every handler the run installs resumes in tail position,
so the encoding of a program and its evaluation grow linearly with its length.

A run owns its handlers. A program that a Python step runs in turn, such as a score that closes
over another program's joint or a subprogram drawn as a step, is a separate invocation. The
handlers of the enclosing run neither observe nor condition its sites.

#### Prepared joints

Some consumers score one program at many points: the MCMC
[`PotentialFn`][quivers.inference.mcmc.PotentialFn], the tempered potential that sequential Monte Carlo (SMC) moves under
[@delmoral2006sequential], and [`AutoDAIS`][quivers.inference.dais.AutoDAIS]
[@zhang2021dais; @geffner2021uha]. These score through a prepared joint
(`quivers.effects.joint_plan`) rather than one run of the machine per point.

The program, the layout of its bindings, and the handlers in scope determine the
work of the reference run. The machine builds the handlers, validates their module,
and processes each request. When the entry permits a prepared joint, it can
compile the chain of binds to a straight-line instruction list once per layout.
Subsequent evaluations reuse those instructions with different values.

The instructions use the same Python step functions as `Compute` handlers, score
the site values as observation handlers do, and add the log densities in
`TraceHandler` order with the same operations. Thus the log joint and its gradient
match the reference machine bit for bit. A draw's arguments reach its family as separate
parameters: a morphism that declares
[`PartsDensity`][quivers.continuous.parameter_parts.PartsDensity], as inline families and
plated observations do, is scored at them on both machines, rather than at one packed input
that the family slices apart again.

The following leave a program to the machine:

- an entry computation that is not a straight chain, such as the recursive helper of a scan;
- a site given no value;
- an input with more than one row (one run per row);
- a data input that is not a tensor;
- checked at every call: a handler in scope, an overridden `log_joint`, or another installed
  evaluator.

A prepared joint checks the incoming layout against the one it compiled. A mismatch
raises before scoring starts.

#### Recorded graphs

A prepared joint still runs its steps through Python, so each score pays for every step's own
dispatch: the plate's layout rules, the family's parameter checks, and the packing of a draw's
parts. The private module `quivers._traced` removes that cost without changing what is computed.
Its `GraphCache` records
the torch calls a function makes on its first call for a key, under a
[`TorchFunctionMode`](https://docs.pytorch.org/docs/stable/torch.overrides.html), and emits them as
generated Python: one straight-line function whose lines are the recorded calls. Later calls with
the same key run that function. The prepared joint keys its graphs on the names it scores, the
layout of each value (shape, dtype, device, and whether it carries a gradient), the grad mode, the
default dtype, and the identity of the modules and parameters the plan reads. Thus a change to any
of them records a new graph, and a graph never sees a layout it was not recorded at.

Recording keeps the meaning of the eager run as follows:

- **Reads become guards.** Every time Python reads a tensor's data (a `bool`, an `item`, a
  validator's `all()`), the recorded answer becomes a check of the replay. A key keeps one graph
  per path its runs take through these reads. When a check fails, the run takes another path:
  the generator states and the grad mode are restored, and the graph of that path is replayed, or
  recorded when the key has none. A key keeps at most four paths; a fifth replaces the one run
  least recently, so a recorded run is never run eagerly. A branch on data thus takes the path
  the values choose.
- **Errors are the run's own.** When a replayed call raises, every read the run made before
  that call is compared with the recorded one. If all agree, the run reaches the call with the
  same values, and its error is raised as it is, in the grad mode the call began in. If one
  differs, the run takes another path, as above.
- **Updates of outside memory come last.** The checks run before the first update of memory the
  graph did not make, such as an argument or a module's buffer, so a run on another path stops
  before making it. A function that reads tensor data after such an update is not recorded.
- **Draws stay effects.** A call that consumes random numbers is always replayed, against the
  generator it used when recorded, and is never folded or reused.
- **Constants are held by reference.** A tensor the function reads but does not receive, such as a
  module's buffer, is read at replay time. Calls whose operands are all constants are folded once,
  and an in-place update of a folded constant is replayed rather than kept stale.
- **Unchanged arguments keep their lines.** A line that depends only on arguments that carry no
  gradient and that the function never writes, and on folded constants, is recomputed only when
  such an argument is a different tensor or its version counter has moved. A covariance's Cholesky
  factor, for instance, is computed once while the covariance stays the same tensor. A buffer such
  lines allocate and fill in place, such as a family's packed parameters, is reused with them when
  no other line updates it or reads it before its last update.
- **Exact identities read their operand.** Subtracting a positive zero, and multiplying or
  dividing by one, return the other operand exactly, negative zero and NaN included, so the
  replay reads the operand instead, unless a later update writes either. Adding zero is kept:
  `-0.0 + 0.0` is `+0.0`. A view, reshape, expansion, or permutation to the operand's own shape,
  strides, and offset is an identity too, and graphs of the operations beneath transforms drop
  these identities in the same way.
- **Repeated calls are made once.** A call without effects that the run makes again on the same
  values reads the first result. An update of memory the run did not make, or a change of autograd
  state, ends the sharing for every call; an update of memory the run made ends it for the calls
  that read that memory. Returned results are never shared, so the replay returns distinct
  tensors wherever the run did.
- **Settled checks are not repeated.** A constraint check whose answer the recorded calls already
  imply, such as the lower-triangular check of a Cholesky factor that the factorization produced,
  is recorded as settled rather than replayed.
- **Opaque calls stay whole.** A custom `torch.autograd.Function`, and any call wrapped in
  `opaque_call`, is recorded as one call, so its backward is the one it defines.

The replay performs the same operations as the eager run in the same order, so the log joint and its
gradient agree with the eager run, and thus with the reference machine, bit for bit. A function
that converts tensors to NumPy, holds tensors inside a tuple subclass, or runs under a
`torch.func` transform cannot be recorded faithfully and is run eagerly instead. Under
`physical=True` the recorder works at the level of ATen operators so that a graph can replay under
`torch.func.vmap`; a graph that carries gradients is not recorded this way.

Many positions are scored by replaying the plan once on values that carry a position axis. The axis
is part of a value's type rather than of its shape: the replay runs under `torch.func.vmap`, so every
layout rule of a step, a plate, or a distribution reads one run's shape, and two axes of equal length
are never confused. `quivers._positions` states the three things a computation may do that have no
meaning for many positions at once. A check that refuses a position goes through `reject_unless`, or
`demand` when a failure is a defect, and marks the failing positions. An iteration or a branch over a
whole array asks `everywhere`, `anywhere`, or `largest`. A routine that selects entries by value is
declared `elementwise` and is called with the axis leading, as is a step's callable declared
`batched`.

Torch's own validators and factorizations are read per position through a
[`TorchFunctionMode`](https://docs.pytorch.org/docs/stable/torch.overrides.html), which depends on
how torch asks their questions. Once per process the module checks that on positions of which some
are refused and some are not, and a torch that asks differently raises an `UnreadRefusalError` that
names its version. The same error stops an evaluation that torch refuses as a whole when no value the
positions share accounts for it, so one refused position never decides for another.

#### Calls between programs

A draw from another program, `let theta <- sample school_effects[School](0.6)` or
`let (u, v) <- sample sub`, runs that program's steps in place under names of the caller. The objects
in brackets specialize the callee, and parenthesized values fill its runtime
parameters. The callee's local `z`
becomes the site `theta$z`, and the name it returns becomes `theta` itself. This holds on the
reference machine and on the compiled runtime alike, and a transpile target spells such a site
`theta__z`. A program over object parameters is a computation whose telescope binds one index
variable per object, so `qvr run` invokes it with its static arguments.

A program's calls of computations are lowered to compiled steps before compilation
(`quivers.dsl.compiler._call_lowering`):

- A pure callee becomes `let` steps. The pure computations it calls are inlined in turn, and each
  `if` between pure branches is read as `select`. The analysis is the one the transpile planner
  uses to inline such calls (`quivers.transpile._pure_calls`, `inline_call`).
- A callee whose only requests are the program's `Random` and `Score` runs in place. Its site
  `label` is named `y$label` under the binder `y`, and a log density it scores is evaluated by the
  internal let call `$log_prob`. Density and total-mass queries construct
  raw native distributions through the same `$distribution` adapter,
  reusing the registered family constructors and measure algebra.
  `$log_mass` delegates to the existing measure normalizer and reduces
  only unretained independent axes. Neither query normalizes a raw
  restriction or clamps its parameters. Pure `Sampleable` construction
  locals are substituted before let hoisting, while their numeric
  intermediates remain shared; native tensor sites thus do not carry
  distribution objects.
- `traverse` maps a pure callee as a comprehension and a drawing callee as one
  [plated](https://en.wikipedia.org/wiki/Plate_notation) draw per site.

The callees are those of the [discharged module](#discharging-handlers), so a callee that installs
authored handlers is lowered as any other.

A program that keeps any other call (recursion, an `if` whose branches draw, a handler that is not
discharged, `case`, static arguments) has no step table the compiler can build. It compiles to a
[`CheckedProgram`][quivers.effects.checked_program.CheckedProgram], a `MonadicProgram` with no
host steps whose body is the program's computation in the checked module. A run installs the
handlers on the effect handler stack on the module's `random`, `score` and `Param` instances, as a
run of a compiled program does, and runs the computation on the reference machine with tensor
numbers and the [tensor backend](../api/continuous/tensor_backend.md). The log joint, a
reparameterized draw and the returned value keep the gradient of every tensor the run is given, so
`trace`, `log_joint`, `rsample` and the inference consumers built on them fit such a program; its
`refusal` keeps the located diagnostic of the call the compiler could not lower.

A run of a checked program may reach different sites from one run to the next: a recursion whose
depth a draw decides reaches each site of its body once per level. A trace names a label reached
once by itself and the occurrences of a label reached more than once `"<label>@<n>"`, in the order
the run reaches them, as a replay addresses them; a score the program adds itself is the
deterministic site `"score:<path>"`. A site performed inside a loop is not numbered. An effectful
`fold` or `scan` runs its step as a QIEC `Loop`, and a site the step performs is one stacked site,
whose value has one leading occurrence axis per enclosing loop after the run axis, in the order the
iterations run; a `let` or `score` the step binds is recorded the same way. The latent registry of such a program is read from a run
(`LatentRegistry.from_trace`), and a run given values for a set of sites must reach exactly those:
reaching another raises `MissingSiteValue`, and leaving one unreached is refused by the
conditioning handler, so a sampler never scores a different set of sites without saying so.

The joint of a call with several runs is one pass of the machine over all of them: every value
given once per run is mapped along the run axis by `quivers._positions.map_positions`. A branch,
an index into structured values or an item key that differs between the runs cannot be taken once
for all of them, so the runs are then made one by one; `CheckedProgram.work` counts the passes and
`CheckedProgram.vectorization_obstacle` says why. A forward call is one pass too, each run drawing
its own values (`quivers._positions.draw` makes torch's in-place draws beneath the mapping, over
arguments that lead with the run axis), unless a handler on the stack, a trace for instance, watches
each run's sites: those runs are made one by one.

Each combination of static arguments, program variant, and installed handler declarations
gets one specialized wrapper and validated registry. Later calls with the same key reuse both.
Handlers still receive fresh runtime state and the current data on every call. The evaluator binds
locals in a persistent [`Scope`](../api/qiec/scope.md), so a pending frame keeps its bindings
without copying them.

## Discharging handlers {#discharging-handlers}

[`discharge_module`][quivers.qiec.discharge.discharge_module] rewrites every computation whose authored handlers can be
evaluated statically to an equal one that installs none
([the rules and their proof](../semantics/effects.md#82-static-discharge)). It is the reference
machine with symbolic values: an explicit continuation of frames, a request that finds the innermost
handler frame of its instance, a clause that runs with the frames in between captured, and a `resume`
that puts them back with the parameters it names. A step that computes a value emits a binding, a
request no frame answers is emitted, and a conditional on a value known only at run time is reduced
branch by branch. Its branches carry a join frame. Branches that arrive at one join with the same
frames, up to handler parameters, are brought together there, and any others are followed
separately.

The result holds an element of a finite family or sum as itself unless it is asked for positions
(`elements=True`), so its entries take and give the host values the source's entries do.

The pass runs once per compilation or target request, and every reader takes its result:

| Reader | What it reads |
|---|---|
| the compiled runtime (`quivers.dsl.compiler._call_lowering`) | the bodies of the computations a program calls |
| the transpile planner (`quivers.transpile.plan`) | the bodies it inlines, on every target |
| the projection of a target whose capabilities lack `handle` ([`project_for_target`][quivers.transpile.qiec_ir.project_for_target]) | the whole module, with the obstacles |
| `qvr check --target` and [`analyze_qiec_capabilities`][quivers.transpile.qiec_ir.analyze_qiec_capabilities] | that projection |

A computation that keeps its handlers is left as it is, and a
[`DischargeObstacle`][quivers.qiec.discharge.DischargeObstacle] records the handler, the clause, and the reason. The
compiled runtime's refusal and the target's capability diagnostic quote it. The reference machine,
serialization, and the targets that render handlers read the checked module.

A discharged computation keeps its declared type. Its body may request fewer instances than the
declared row names, when a clause drops a continuation that made the requests.

## How source declarations elaborate {#qvr-surface}

Each source form below elaborates to QIEC terms: helper computations, generated instances,
handler kinds, input names, and site labels. The syntax, typing, and runtime behavior of each
form are specified in the [QVR language reference](../reference/qvr/index.md).

### Indexed families and computations

[Indexed case analysis](../reference/qvr/types-and-indexed-families.md#indexed-case-analysis)
refines the scrutinee's indices in each branch, and the rigid index a branch introduces cannot
escape into the type of the whole case.

[Computations](../reference/qvr/computations.md) call one another by ordinary application,
recursion included, and branch on Booleans with `if`. Pure expressions share the `let` grammar of
`program`. An operator resolves by operand type to a primitive of a closed registry. An integer
operand beside a real one is converted first, and the core term carries the `int_to_real`
conversion. Recursion runs on the reference machine's explicit stack and on a
[trampoline](https://en.wikipedia.org/wiki/Trampoline_(computing)) in every generated host
runtime, so its depth is bounded by memory rather than by the host call stack.

### Tensors indexed by finite types

A tensor's core type is `Tensor` applied to its element type and a shape of extents. A dimension
written `Fin n` is the extent `n`; a dimension named by a finite type is an
[`AxisExtent`][quivers.qiec.types.AxisExtent], the type's cardinality carried with the type, so
every shape computation of the checker (slicing a leading axis, a comprehension's extent, the
broadcast of a primitive, a plate's size) keeps axis names without a rule of its own.
`KernelRegistry.validate_type` checks that a named extent is its type's cardinality
([`check_axes`][quivers.qiec.axes.check_axes]). Tabulations, reductions, and selection by value
elaborate to `Comprehension`, `Reduction`, and `Gather` ([Finite axes](../semantics/finite-axes.md)),
and [`first_order_module`][quivers.qiec.elimination.first_order_module] erases every name before
elimination, so the compiled runtime and the targets read positional shapes. An erased module says
so in its [`erasure`][quivers.qiec.module.QiecModule] record, and a module without a record is a
source module, whose terms are checked by the source rules.

### Effects, instances, and handlers

Two [instances](../reference/qvr/effects-and-handlers.md#scoped-instances) of one applied
interface, such as `left` and `right` of `State[Int]`, have distinct identities, and a total
handler of one removes only that instance from the row. A handler declaration records a stable
signature, its parameters, and its resumption grades. An authored handler carries its clause bodies in
the module, and a foreign handler's executable clauses are attachments keyed by the derived handler
identifier. A `resume` written without `with` elaborates to one that carries the clause's parameters,
so the core has one form, and a handler without parameters is the case of none.

Probabilistic operations are instances of the same effect calculus. A total `replay` handler of
the `random` instance leaves the `score` instance in the residual row, and replay tables,
samplers, and trace recorders never enter the stable module. Distributions are values. Applying a
family of the registry builds a `Sampleable[A]` whose element type the registry fixes. A list
literal is a `Tensor` whose leading dimension is its number of entries, so a nested literal is a
matrix. `site("x")` names a sample site at the `Site[A]` type its position expects, and
`log_prob(d, x)` evaluates a log density as a `LogWeight`.

<!-- compile: qiec -->
```qvr
instance random : Random
instance score : Score

handler draw for Random : Real -> Real [coverage=total, implementation=foreign]
    sample[A : Type] resumes 1

handler accumulate for Score : Real -> (Real * LogWeight) [coverage=total, implementation=foreign]
    add resumes 1

define model(mu : Real) : Real !{random, score} =
    let x <- perform random.sample[Real](site("x"), Normal(loc=mu, scale=1.0))
    perform score.add(log_prob(Categorical(probs=[0.2, 0.8]), 1))
    return x

define run(mu : Real) : Real * LogWeight !{} =
    handle score with accumulate in
        handle random with draw in
            model(mu)
```

The `draw` and `score` handler kinds of the core runtime provider implement `draw` and
`accumulate` above. Each dynamic target spells a distribution construction in its own library
through [`spell_distribution`][quivers.transpile.family_spelling.spell_distribution]. It applies
the target's parameterization conventions (a rate in place of a scale, a complemented probability,
a shifted support, a folded family on the half line) so that `log_prob` agrees with the registry's
density on every host.

### Programs

A `program` elaborates to a named computation. Its data inputs, observations, and index maps
become the computation's typed parameters. The elaborated module records each program as a
[`ProgramEntry`][quivers.qiec.ProgramEntry]: the roles of its parameters, its sites, and its
return names, beside the computation itself. Each step elaborates as follows.

| Step | Elaborates to |
|---|---|
| `sample` | `Random.sample` on the built-in `random` instance |
| `observe` | `log_prob` of the family at the observation, added on the built-in `score` instance |
| `score` | its value added as a weight |
| `let` | a binding of a pure expression |
| `marginalize` | a helper computation, described below |

[`run_program`][quivers.qiec.program_runtime.run_program] wraps the entry point in a scoring
replay of `random` and an accumulating `score`. Given data and a value for every site, the
reference machine thus yields the program's value and its log joint density, and the tests hold
that number to the trace of the compiled runtime on the same models.

A program body binds a call of a computation with `let x <- helper(args)`, and a computation calls
a program by its name.

An observation's `[weights=w]` option elaborates through existing value and
weight operations. The pure primitive `observation_weight : Real -> Real`
checks that each scalar weight is finite and nonnegative. The checked value
and raw `LogDensity` result enter `scale_weight` before `WeightSum` or
`SegmentSum`; a zero weight selects zero without forming an undefined
product of zero and infinity. No new weight AST type or input effect is needed.
Tensor weights follow the observation batch shape, excluding event axes.

Grouped marginalization weights each component's observed log density before
fiber summation and latent aggregation. Subsampling gathers the weights with
the same row selection and applies its sampling factor once. Keep the raw
response density available independently: `ModelFit.log_likelihood` exposes
unweighted terms, and prediction samples the original response distribution
at fixed parameters. Weighting an observation does not alter prior scores.

<!-- compile: qiec -->
```qvr
object Obs : FinSet 4

define noisy(x : Real) : Real !{random} =
    let y <- perform random.sample[Real](site("noise"), Normal(loc=x, scale=0.1))
    return y

object Values : Real 1

program prog : Obs -> Values
    let a <- sample Normal(loc=0.0, scale=1.0)
    let c <- noisy(a)
    observe y <- Normal(loc=c, scale=0.5)
    return c
export prog

define twice(y : Real) : Real !{random, score} =
    let first <- prog(y)
    let second <- prog(y)
    return first + second
```

#### Marginalization

A [`marginalize`](../reference/qvr/probabilistic-programs.md#exact-marginalization) block becomes
a helper computation. The helper allocates a `Random` instance for the latent, handles it with the
enumeration handler, collects the weights of the block's scope under a `Weight` instance, and
returns the log marginal, which the enclosing scope scores. The block's `reduction` selects the
handler:

| `reduction` | Handler | Answer |
|---|---|---|
| `logsumexp` (the default) | `enumerate_marginal` | the [log-sum-exp](https://en.wikipedia.org/wiki/LogSumExp) of the weighted shots |
| `sum` | `enumerate_marginal_sum` | their sum |
| `mean` | `enumerate_marginal_mean` | their average |

Each handler has a grouped counterpart (`enumerate_grouped_marginal`, with the same suffixes)
that returns one aggregate per group position. A block nested inside a grouped block uses it to add to the enclosing group's weights.

Plates are typed. `xs : N <- Normal(loc=0.0, scale=1.0)` samples a `Real[Fin |N|]` from a
construction plated over `N`. In a grouped block, the `via` index map reindexes the latent's
arguments to the observation rows and sums the weights back into the groups. A product group
`[over=[G, H]]` is one flat axis of extent `|G| * |H|`, and the product index map `[via=[g, h]]`
is its [row-major](https://en.wikipedia.org/wiki/Row-_and_column-major_order) flattening, with the
last factor varying fastest.

A nested block's group must be one of two things. It may be the enclosing group's extent,
identified with it position by position. Or it may be a product with the enclosing axis as a
factor. In that case the marginals at each position are summed by segment onto the enclosing
positions, and the arguments shaped by the enclosing group are gathered by that projection.

Three further rules apply inside a block. A `sample` that reads nothing the block binds is drawn
once, before the block, since every shot shares it, and a draw that reads the latent is refused.
A vector family takes its vector in one named parameter, as in
`Dirichlet(concentration=[1.0, 2.0, 3.0])`, and a positional argument is refused. A single literal is the symmetric concentration at the dimension that
the step's plate or the program's codomain fixes.

#### Open extents

An input whose shape nothing in the program fixes, such as the concentration vector of
`let probs <- sample Dirichlet(concentration=alpha)` written without a plate, is typed over an index variable that
the program's computation binds. The computation gains one `Nat` binder per open extent, recorded
on the entry's `telescope`, and its parameter reads `Real[Fin alpha_extent]`. A run reads
each extent from the data. A call step from another program takes the extent as its own, and an
authored computation names it with an index literal, `prog[3](alpha)`.

#### Network kernels

A draw through a declared kernel morphism reads the family's parameters from the morphism's
parameter map. The learned tensors of that map are typed program inputs with the roles `weight`,
`bias`, and `table`.

- A kernel with a real domain applies an affine map to its conditioning row (the step's arguments
  or the program's domain inputs), and each head of the family reads its block of rows.
- A kernel over a finite domain reads the row of a table at the element the step names.
- A morphism with `[param_source=mlp]` adds hidden layers, each an affine map followed by `tanh`,
  with the widths the option gives (`mlp(a, b)`, or `hidden_dim`, or two layers of sixty-four).
  Its inputs `<m>_param_layer<i>_weight` and `<m>_param_layer<i>_bias` match the shapes of the
  compiled runtime's `MLPSource`, layer by layer.
- An embedding morphism, `[role=embed]`, is a Normal kernel over its finite domain whose table
  concatenates the centers and log scales that the compiled runtime learns.

Under a plate, the map applies at every row. An unbound conditioning name of
`observe y : Resp <- net(x)` becomes a `Real[Fin |Resp|, Fin width]` data input, an unbound
index of an embedding becomes a `Int[Fin |Resp|]`, and each head is a comprehension over the
rows.

A composite drawn in one step, `let h <- sample embed >> fan(head) >> out`, expands into one site per
factor before elaboration:

- `fan` over a `[replicate=k]` morphism draws through each replica `head_0` to `head_{k-1}` and
  bundles the draws, and a kernel conditioned on a bundle reads its rows in order;
- `stack(block, n)` composes `n` copies, and each morphism after the first is declared again under
  a `_copy<i>` name with parameters of its own;
- the branches of a tensor product `encoder @ decoder` at the head of a chain each read their own
  factor of the program's domain.

The expanded module declares every replica and copy, so the entry's inputs name each one.

The heads of a kernel come from the family registry. Each family's
[`FamilySpec`](../api/continuous/family_spec.md#quivers.continuous.family_spec.FamilySpec) lists them
([`learned_heads`](../api/continuous/family_spec.md#quivers.continuous.family_spec.FamilySpec.learned_heads)): the parameter each fills, the transform from
its raw rows, and where the kernel reads it. The family's semantic record fixes each parameter's
rank, constraint and shape, and so the rows a head reads
([`kernel_layout`](../api/dsl/kernel_heads.md#quivers.dsl.kernel_heads.kernel_layout)). The compiled runtime's conditional class reads the
same rows in the same order, so the two machines read one parameterization:

- a location is read as it is, and a `Normal` or `LogitNormal` scale is exponentiated and clamped
  at the scale floor;
- a positive parameter passes through a softplus lifted off zero or shifted by a tenth, a
  probability through a sigmoid, and a partial autocorrelation through a `tanh`;
- a scalar parameter of a scalar family takes one row per coordinate of the codomain;
- an axis of a parameter tied to the sample takes the sample's extent, and an axis nothing fixes
  takes the head's declared extent or the morphism option it names, such as `rank` for
  `LowRankMVN`;
- a `lower_cholesky` parameter is read from the packed lower triangle of its square, row by row,
  its diagonal under the head's transform, and a `positive_definite` parameter is that factor
  times its transpose;
- the logits of `Categorical` or `Bernoulli` are one row over the codomain's elements.

A head may also be a learned scalar of its own (a `GP`'s length scale and amplitude, program
inputs `<m>_param_<parameter>` with the role `weight`) or the conditioning value itself (a `GP`'s
locations). A family whose required parameters are integer or boolean structure, such as the
coordinates of `GaussianMarkov` or `SarSeries`, has no learned kernel: a bare `~ GaussianMarkov`
kernel is refused with a diagnostic naming the structure, which the draw supplies as arguments.
A kernel over a product of finite objects reads one table row per tuple of elements, in
row-major order.

A scalar family applied to a vector, `Normal(loc=mu, scale=0.5)` with `mu` a `Real[Fin 3]`,
uses the argument's axes as the plate and draws one coordinate per entry when sampled. A program
that calls a program with its domain arguments alone, `let y <- inner(x) [W = w]`, binds the callee's
remaining data inputs and input labels in the call's bracket block. Each is read from the caller's
name it is bound to, and a label the call leaves unbound is refused. The callee's learned weights
and tables stay inputs of the caller under the callee's name and role.

#### Scans

A [`scan`](../reference/qvr/probabilistic-programs.md#scans) in a chain,
`let h <- sample tok_embed >> scan(cell)`, expands to two things. The first is a step program
`<cell>.scan_step(x_t, h_prev)`, which draws the chain's elements before the scan at one
position's entry and applies the cell to the result and the previous state. The second is
`let h = scan(<step>, xs)` over the chain's input. The scanned input is a sequence with one entry
per position of an open extent the program binds, so a scanned domain factor `Token` reads as
`Int[Fin token_extent]`.

The `let` elaborates to a helper computation `<program>__<h>_scan(xs, h, ...)`. Its QIEC `Loop`
calls the step at each position with the carried state. For `outputs=all`, it collects the states
and returns them in input order. The initial state is zero, under `init=learned` a
`weight` input `<cell>_scan_init`, and otherwise the name the apply step binds the scan's `init=`
label to.

A `data` input of the step, a name the step reads without binding, is one of the scan's input
labels. The apply step binds each to a name, which the expansion records as a named argument of
the scan's `let`, and the input resolves to that name
in the scanning program's scope at the scan: the program's binding of it, else a data input of the
program under that name. The step never reads a binding of the scanning program by its spelling,
so a consistent renaming of the program keeps every hash. A learned parameter of the step is the
scanning program's parameter of the same name. An `observation` input is the exception. The cell observes one value per position, so
the scanning program takes `A[Fin <input>_extent, Fin ...]` and the helper passes the step the
entry `obs[t]`.

The step's sites are reached once per position. `run_program` replays the `n`th occurrence from
entry `n` of the value keyed by the site's label. The labels the expansion creates derive from
the scan's binding:

| Site | Label |
|---|---|
| a morphism cell | the binding itself |
| the chain's prefix | `"<binding>$x_in"` |
| the step's parameters | `"<binding>$x_t"` and `"<binding>$h_prev"` |
| a scan inside a longer chain or a parallel branch | `"<binding>$<intermediate>"` |

A program cell keeps the labels of its source. A label that two sites of one program would share
is refused, since its occurrences would not number the positions.

The compiled runtime compiles the same expansion for every scan, whatever its cell. The scanning
program's `let h = scan(<step>, xs)` becomes a [`Scan`][quivers.continuous.Scan] step over the
compiled step program, whose call of the cell becomes a [`Call`][quivers.continuous.Call] step. The
program's encoding runs a scan as an inline QIEC `Loop` whose `count`, the sequence length, is read
at run time, and a call as the callee's steps in a nested frame of the caller. A cell's input labels
thus read the bindings the apply step names, and its sites are requests of the same run. A site
inside a scan is one stacked site under its bare label, whose value has the shape
`(batch, T, *event)`: the occurrence axis follows the run axis and is laid out in the order the
loop visits the positions, so entry `[:, 0]` of a reversed scan's site is its draw at the last
position. A value keyed `"<site>@<n>"` for such a site is refused. The compiled joint compiles the
loop body once and runs it once per iteration, so one kernel serves every sequence length, and the
reference machine's cost is linear in the trip count. Handlers, traces, and conditioning see the
stacked site, and the encoding and the checked elaboration score one trajectory identically.

No transpile target has a lowering that keeps the measure of a scan, since the sequence axis is not
an object the module declares. The boundary refuses the scan with `scan:no-lowering:<cell>`.

### Search and weighted deduction

Logic programming uses the same handler and resumption rules. In the module below, the `Choose`
clause resumes without restriction because an attachment may explore several alternatives.
Handling `choice` leaves the `weight` instance in the row. A search attachment and a weight
attachment thus compose without a second source calculus.

<!-- compile: qiec -->
```qvr
effect Choose
    choose[A : Type] : A -> A

effect Weight[K : Type]
    add : K -> Unit

instance choice : Choose
instance weight : Weight[Real]

handler depth_first[A : Type] for Choose : A -> A [coverage=total, implementation=foreign]
    choose resumes omega

define searched() : Int !{weight} =
    handle choice with depth_first[Int] in
        let selected <- perform choice.choose[Int](1)
        perform weight.add(0.0)
        return selected
```

A [`deduction`](../reference/qvr/generated-computations.md#deduction-declarations) declaration
elaborates to exactly this arrangement for a
[weighted deduction system](../guides/deduction.md) [@shieber1995principles; @goodman1999semiring].

**Items.** The items become a closed family `<name>.Item`, with one nullary constructor per atom
and one constructor per applied symbol that the rules and lexicon mention. A slot is typed `Int`
where the system uses it as a position and `<name>.Item` otherwise. A lexicon's logical forms
number their bound variables in a fixed order, so
[alpha-equivalent](https://en.wikipedia.org/wiki/Lambda_calculus#%CE%B1-conversion) forms are one
item.

**Generated instances.** The module gains:

- a `Search` effect with the operation `choose[a : Type, n : Nat] : a[Fin n] -> a`, and a
  `<name>.choice` instance of it;
- a `<name>.weight` instance of `Weight[K]`, where `K` is the carrier of the declared semiring
  (`LogWeight` for `LogProb` and `Viterbi`, `Bool` for `Boolean`, `Int` for `Counting`);
- a `Settle` effect with the operation `stop`, and a `<name>.settlement` instance of it, on which an
  iteration stops;
- a `params` instance of `Param`, through which learned weights are read.

Learned weights carry the names under which the agenda algorithm of
[`quivers.stochastic`](../api/stochastic/agenda.md) keys its parameters: `<name>.lex.<index>` for a
lexicon entry and `<name>.rule.<rule>:<bindings>` for a rule. The bindings are those of the rule's
category variables (every variable that is not a chart position), rendered in name order by the
`<name>.show` computation and joined by `|`. Positions never enter a weight's name, so one weight
serves a rule at every position.

**Derivation.** The recursive `<name>.derive` computation proceeds as follows:

1. it chooses an axiom, or a group of rules whose premises have one shape;
2. it derives each premise by recursion;
3. it matches each premise against the rule's pattern by `case` analysis, checking a shared
   pattern variable with the family's `<name>.eq`;
4. it instantiates the conclusion and adds the rule's weight.

A failed match performs an empty choice.

A system whose rules all relate `span` items derives by span: it chooses split positions for the
premises and derives each premise over its own span. A system with a lexicon whose items are not
all spans, such as a multiple context-free grammar [@seki1991mcfg],
derives an item from its head symbol and its frame. The frame is the values of the item's position
slots, read in pairs as the components of its yield. A rule binds its conclusion's positions to the
frame, chooses in order the positions inside each component where its premises' components meet,
and derives each premise from its own frame.

This search bounds every derivation when the following hold:

- every item has a head symbol;
- its rules are linear: each conclusion component is the concatenation of premise components, and
  every nonempty premise component is used once, so premises are derived over fewer tokens than
  their conclusion;
- no rule derives an item with positions from one without them that a rule erasing positions
  derives;
- neither its unary rules nor its rules among items without positions form a cycle.

A span-shaped search likewise needs no premise over its conclusion's whole span beside other
premises. When a search does not bound a lexical system, the system is computed by its chart, which
reads its axioms off the sentence through the lexicon (see the charts below). So is one whose
program names `<name>.goals` or `<name>.closure`, since a listing holds every derived item. Goal spans cover the
whole sentence, as the agenda algorithm's do.

**The lexical run entry.** `<name>.run` handles the weight instance with the collecting handler
`<name>.collect` and the search instance with `<name>.search`, which resumes once per alternative
and combines the shots by the semiring's addition. Both are foreign handlers that declare what they
compute, a semiring product and a semiring sum of the declared semiring, so their behavior never
depends on their names, and the deduction requires its semiring to establish the laws they use. Its answer is the semiring sum, over derivations of the goal, of the product
of the weights along each derivation. This is the
[inside weight](https://en.wikipedia.org/wiki/Inside%E2%80%93outside_algorithm) that the agenda
algorithm tabulates [@goodman1999semiring].

**Unary chains.** In a span system, unary rules extend a derived item in chains through
`<name>.close`. When the unary rules may cycle, a chain carries the items it visited
(`<name>.Chain`, counted by `<name>.count`), and `<name>.inside` bounds how often a chain
revisits an item. `<name>.converge` raises that bound until two successive inside weights agree
within the declared `tolerance`, or exactly when no tolerance is declared. This is the search's
counterpart of the chart's fixed-point iteration, which repeats until weights stop changing. A stop is certified when the counts of derivations stop changing, or when the arithmetic is exact, as it is for `Boolean` and `Counting`, and two successive weights agree. A stop by the declared `tolerance`, or by agreement in rounded arithmetic while derivations still grow, certifies nothing: the iteration performs `stop` on the settlement instance, the `<name>.settle` handler refuses it, and [`run_deduction`](../api/qiec/program_runtime.md#quivers.qiec.program_runtime.run_deduction) raises [`ContractNotMet`](../api/qiec/contracts.md#quivers.qiec.contracts.ContractNotMet), or returns an [`Unestablished`](../api/qiec/contracts.md#quivers.qiec.contracts.Unestablished) value with its report under `on_failure=FailurePolicy.RETURN_UNESTABLISHED`.

**Depth.** The `depth` option bounds the constructor depth of each rule's conclusion category
through `<name>.depth`, the measure the agenda algorithm uses, and never the length of a
derivation.

**Charts.** A system without a lexicon takes an axiom tensor and a weight tensor, and a lexical
system without search bounds takes the sentence. `<name>.run` performs one query, whose handler
is a [`DeductionChart`](../api/qiec/foreign.md#quivers.qiec.foreign.DeductionChart): the rule
presentation, the lexicon, and the semiring as a
[`KernelSemiring`](../api/qiec/foreign.md#quivers.qiec.foreign.KernelSemiring). The weights that
are not the semiring's unit stay computations of the module, which the query calls. The first
round holds the input occurrences and the conclusions of the premise-free rules. Each later round
adds the derivations one higher than the last round's: at each premise position of each rule
instance, it reads that premise from what the last round added, the premises before it from the
chart before that round, and those after it from the chart after it, so each derivation is found
once. A rule instance is found once, by index, when the last of its premises enters the chart, and
a round computes the semiring products and sums of the instances it visits as whole tensors. A
round that adds nothing certifies the value. In exact arithmetic, a round that changes no weight
also certifies the value. In rounded arithmetic, weight agreement, within `tolerance` when one is
declared, stops the iteration only once more rounds have passed than the chart has items, which
shows a cycle. The settlement handler applies the policy described for unary chains. The value is
the sum of the goal items' weights, which for a lexical system are the spans that cover the
sentence and goal items of every other form.

This iteration imposes no proof-height limit. Constructor depth can bound the reachable items,
but convergence also depends on the weights and cycles in the rules. Passing `fuel` to
`run_deduction` bounds execution steps; exhausting that budget raises `ExecutionFailure`.

A program calls the deduction with `let chart = parse(D, sentence)`, which types `sentence` as a
tensor of tokens over one of the program's open extents, and reads `chart.goal_weight()` as a real
to score.

<!-- compile: qiec -->
```qvr
import std.semiring

object Term : FinSet 16
object LogWeight : Real 1

deduction AB[S = std.semiring.LogProb] : Term -> Term [start=S, depth=6]
    atoms S, NP, N, Fwd, Bwd, span, the, dog, runs
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) #[learnable]
    rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) #[learnable]
    lexicon
        "the"  : Fwd(NP, N) = the  #[learnable]
        "dog"  : N          = dog  #[learnable]
        "runs" : Bwd(S, NP) = runs #[learnable]

program fit : Term -> LogWeight
    let chart = parse(AB, sentence)
    score log_Z = chart.goal_weight()
    return log_Z

export fit
```

Two runtime facilities let the search compose with the weights. First, a foreign clause may answer
with `TailResume(value)`. This resumes its continuation on the machine's own stack, as an authored
`resume` in tail position does, rather than in a nested Python call that stays pending. The
collecting `Weight` handler answers this way, so a resumption captured later inside its scope may
run the continuation any number of times. Second, a collecting handler configured `forkable` gives
each shot its own copy of the total so far, which is the context cloning that an unrestricted
resumption needs.

### The fixture corpus

Six source files under `tests/fixtures/qiec/` exercise the surface end to end.
`tests/test_qiec_fixture_corpus.py` tests every statement above about calls, handlers, programs,
marginalization, deductions, and parameter maps against them, and
`tests/transpile/test_qiec_fixture_equivalence.py` does the same on the transpile targets.

| File | Contents |
|---|---|
| `recursive_indexed_traversal.qvr` | `Nat` and `Vec[A](n)`, a recursive fold whose constructor branch refines the tail's length, called from another computation and specialized at a closed length |
| `authored_state_handler.qvr` | `State[S]`, an authored handler with `get`, `put`, and an explicit return clause, nested scoped instances, and a computation called from a clause |
| `effectful_probabilistic_helper.qvr` | an index sort of observation status, a GADT of measurements, a helper that scores a `Present` value and draws an `Absent` one under a site name, and a hierarchical program that calls it with both constructors |
| `grouped_marginalization.qvr` | a class for each item summed out of a Normal mixture whose rows are grouped by item through an index map, checked against an independent `logsumexp` reference |
| `discharged_handlers.qvr` | a program that calls a computation under a state cell, an abort, and a choice, each an authored handler with a parameter, discharged for the compiled runtime and the static targets |
| `ambiguous_deduction.qvr` | a grammar with prepositional attachment ambiguity, whose two derivations are summed under an unrestricted `Choose` handler and added to a program's score |
| `network_decoder.qvr` | a morphism parameterized by a network, observed through the built-in effects, with gradients reaching the attached weights |

## Closed proof interpretations

An `InterpretationDecl` assigns an ordinary computation to every constructor
of a `RulePresentation`. The closed proof fold requires one result carrier
per judgment family. A rule operation takes the folded premise values in
premise order, followed by the constructor's data fields, and returns a value
of the conclusion's carrier. Each operation has an explicit closed effect row.

The generated fold is a QIEC `Case` on the proof. In the branch for a rule,
the constructor's rigid indices specialize the recursive premise calls.
Each `Bind` finishes one premise before the next, and the last `Call` applies
the rule operation. Induction on a finite proof gives the value of this fold.
For a nullary constructor the fold calls its operation directly. For a rule
with premises, the induction hypotheses give the meaning of each premise at
its own indices, and the rule operation combines those values in order.

A fold's declared row is the union of the operations reachable from its
judgment family. A caller can install handlers for those effects through
ordinary QIEC scope. The fold traverses each premise occurrence separately,
and repeated occurrences may make distinct requests. It makes no claim
about sharing requests across derivations or replacing proof observations
with item weights. The closed fold accepts unconditional rules without proof
equations or hypotheses introduced under a premise. It produces the usual
serializable QIEC terms and requires no additional execution provider.
For lexical proof queries, the chart keeps the source guard bodies and runs
them before recording edges. The exported proof constructors describe the
structural derivations of that chart. The fold uses those constructors.

## Integration contract

The integration has five parts.

1. QVR has one typed surface for indexed families, effect interfaces and instances, handler
   signatures, computation terms, and programs.
2. Didactic and panproto check the first-order projection of the indexed families. The QIEC
   checker then checks branch refinement, effect rows, handler coverage, and resumption contracts,
   and lowers the surface, programs included, into a serializable `QiecModule`.
3. The compiler attaches that checked module to its environment and produces a `Program` whose
   execution runs the module's computations.
4. `Lower` derives each program's target plan from its well-typed computation and projects the whole
   module into `IRQiecModule`. Its typed nodes keep declarations, rows, provenance, values,
   evidence, computations, and resumption grades, so a renderer receives one lowered root.
5. The CLI, TUI, REPL, language server, Pygments and tree-sitter highlighters, TextMate grammar,
   panproto migration assets, and transpilers share the surface and the diagnostic vocabulary.

A common IR does not mean that every target accepts every module. A *capability* is a QIEC
feature, such as search or neural attachments, that a transpile target must support to export a
program, and a target that lacks one reports a `qiec:capability:*` diagnostic. Pyro, NumPyro,
PyMC, Edward2, Turing, Gen, WebPPL, and Church lower the whole computation graph through their own
implementations of the QIEC runtime ABI, the
ABI described below. That lowering keeps stable operation and instance identifiers, dynamic addresses,
lexical handler scope, indexed constructors, equality transport, and the four resumption grades.

### Calls on dynamic targets

A program that calls a module computation, `let c <- noisy(b)`, reaches these eight targets as a
call in the model body. The plan inlines a pure callee whose body is a chain of bindings before
any renderer runs, so it costs the target nothing. Every other call is rendered against the
callee's generated entry point. The program's built-in `Random` and `Score` instances are bound to
a *native operation table*, a table of the host's own sampling and scoring primitives that the
model body builds once. A draw inside the helper is thus a site of the model under the label the
helper gives it, and a scored weight is a term of the joint.

Each host builds the table from its own primitives:

| Target | Draw | Score |
|---|---|---|
| Pyro | `pyro.sample` | `pyro.factor` |
| NumPyro | `numpyro.sample` | `numpyro.factor` |
| PyMC | `register_rv` | `pymc.Potential` |
| Edward2 | traced random variables | a factor distribution at one point |
| Turing | `tilde_assume!!`, through closures in the model body | `@addlogprob!`, likewise |
| Gen | `@trace` | a factor distribution traced under the `:qvr_factor` namespace |
| WebPPL | `sample` | `factor` |
| Church | `sample` | `factor` |

A label that the helper draws under more than once in one run is counted, `noise`, `noise@1`, and
so on, as the reference machine replays it. The Python bridges also give the host's own spellings
of the scalar primitives, so a helper's arithmetic on a drawn value stays on the host's arrays and
keeps its gradient.

The runtime of the WebPPL target is written in WebPPL's functional subset. A name is bound once,
loops are recursion, `try` is absent, and the only mutable state is the global store. That store
holds the call and instance serial numbers, the ambient handler stack, and one cell per handler
installation. WebPPL trampolines every call, so a deep recursion uses no host stack. An attachment
written for WebPPL follows the same discipline. A mutable binding holds its value in a cell of the
global store named by its `cell` field, not in a `value` field, and every function the runtime
calls from an object field is reached through `apply`, since WebPPL compiles a member call as a
native one.

### Calls on static targets

Stan, BUGS, and JAGS have no call at run time, so the plan they render is judged by what it needs:
the computations that the program's calls reach, transitively, or every computation when the
module declares no program. Stan defines a needed pure computation as a user-defined function when
it is closed and monomorphic, returns a scalar, and is built from scalar bindings, primitives with
a Stan spelling, conditionals, calls, and recursion. The model body then calls it as a transformed
parameter. BUGS and JAGS refuse a call outright as `call:graph:<callee>`, since a graph language
has no statement that runs a computation.

Every computation that a static target can represent is defined in its output, whether it is
called or not, so a module's entry points stay where the target has a form for them. A computation
that the program never calls and the target cannot represent is left out, since it is no part of
the program the output denotes. A needed computation that the target cannot represent is reported,
feature by feature, as `qiec:capability:<feature>:<computation>` before anything is placed in the
target schema.

### Target runtime ABI

Each renderer for a host language exports a QVR computation named `f` as `qiec_f`. Its source
parameters come first. The entry point also accepts an argument for static specialization and
three mappings local to the invocation: `qiec_attachments`, `qiec_handlers`, and
`qiec_operations`. The specialization argument instantiates the checked type, index, and effect
telescope. A polymorphic entry point rejects an omitted argument, a wrong arity, or a static
argument of the wrong kind. Python and Julia expose this ABI through optional or keyword
arguments, JavaScript through trailing positional arguments, and Church through an optional rest
list. The generated `model` or `build_model` entry point is unchanged.

The renderer tests reparse every target's emitted QIEC source and run external syntax checks when
the target's toolchain is installed. Runtime tests exercise the entry points in Python, Julia,
JavaScript, and Scheme, covering dispatch by stable identifier, indexed cases, attachments,
resumption grades, and handler lifecycles. This evidence covers the tested programs and
operations. Agreement with the reference machine for all well-typed programs would need a separate
proof.

Attachment entries are keyed by their `qiec:attachment:*` identifier and must be typed binding
descriptors. The runtime checks the descriptor's structural type against the checked reference and
calls its validator before exposing its value. A raw host value is not an attachment. A mutable
duplicable binding also declares a `fork` callback, which produces a fresh value from the
untouched capture seed for each unrestricted shot.

Handler entries are keyed by `qiec:handler:*`. The generated manifest, not the host attachment,
fixes the handler's effect, coverage, forwarding policy, clause set, and resumption grades. The
attachment's `operations` table is keyed by `qiec:operation:*`, and each clause receives
`(request, resume, context)`.

- The request holds the stable instance, effect, operation, static arguments, value arguments,
  result type, source origin, and dynamic address.
- The context holds the specialized handler manifest, the static arguments, the current values of
  the handler's parameters, and the number of times the clause has resumed so far.
- `resume(value)` keeps the parameters, and `resume(value, parameters)` gives them new values.
- A return clause receives `(value, context)`.

Result validators check the values passed to `resume`, and the handler's output validator checks
the answer of a clause or return clause.

A stateful handler attachment uses `context_factory` to build one context per installation. The
optional `on_enter`, `on_exit`, and `on_drop` callbacks each run exactly once. An unrestricted
resumption may capture a handler only when the handler declares `duplicable_context`, and a mutable
captured context must also give `fork_context`. Each shot, the first included, forks from an
untouched seed. Partial handlers forward the operations they do not cover to an outer handler
without changing the checked forwarding policy.

Unhandled operations are keyed by the pair of a `qiec:effect-instance:*` and a `qiec:operation:*`
identifier and receive the whole `request`. Neither dispatch path thus gives meaning to display
names such as `Random`, `Score`, or `Choose`. An address contains the stable identifier of the
source site, the dynamic frames, and the resumption path, and each unrestricted shot appends its
branch number before it evaluates the captured continuation. Python stores active handler state in
a context local to the invocation, Julia stores it per task, and Scheme uses a dynamically scoped
parameter. JavaScript evaluation is synchronous, so its scoped stack cannot overlap independent
invocations.

### Which modules a target accepts

This boundary represents modules written only in QIEC, and mixed modules, without a synthetic
probabilistic `program`. A mixed module keeps both its probabilistic nodes and its typed
`IRQiecModule`. Acceptance depends on the target:

- modules that only declare are valid on every target;
- the eight targets that generate code in a host language accept executable modules written only in QIEC;
- the three static targets accept them only when every computation lies in the subset above;
- mixed modules must also satisfy the target's support for ordinary probabilistic programs.

A renderer may omit declarations that have no effect at run time, but it cannot drop a computation
body or erase an unsupported effect to make the module fit.

Recursive calls, scoped instances, and authored handler clauses are represented in the checked
core and exercised by the examples above. Their presence in the core does not imply support on
every target, since the capability checks apply to the reachable computation graph, with its handlers
[discharged](#discharging-handlers) for a target that renders none. Optimized handler implementations
are a possible extension, and each would have to preserve the relevant execution and scoring
behavior.

Panproto validates objects persisted by earlier releases against the grammar they were written
under. The migration gate reads the original QVR history without rewriting its content-addressed
object identifiers, so those fixtures test the compatibility contract itself rather than a
regenerated copy of it.
