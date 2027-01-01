# Generated computation graphs

When elaboration adds a family, an instance, a [handler](effects-and-handlers.md#handler-declarations),
or a helper computation to the [Quivers Indexed Effect Core](index.md) (QIEC), it assigns the
definition a type and records the source range of the declaration that introduced it. Tools
can display the generated definition, and diagnostics in it point to the originating source.

## What each declaration generates

| Source declaration | Principal QIEC graph | Runtime requirement |
| --- | --- | --- |
| `program` | one computation over the built-in `random` and `score` instances, with helpers for [marginalization](probabilistic-programs.md#exact-marginalization) and scans | the core handlers, and any model attachments |
| `deduction` | a family of items, a recursive derivation, `Search`, `Settle`, `Weight[K]`, `Param`, the search, collection, and settlement handlers, and a run entry | the core search, [semiring](semirings.md), and parameter providers |
| `interpret` | a checked case fold over a lexical deduction's indexed proof family | the named effects of the rule and axiom operations |
| `define p = parser(...)` | a finite family of items and a [deduction](../../guides/deduction.md#the-framework) instantiated from rule schemata and bundles, searched from the goal | the search runtime of a deduction |
| `syntax` | a checked family per object sort, its term operations, and, with oriented equations, its normalizer ([Object languages](object-languages.md)) | none: the families and operations are ordinary checked code |
| `judgment J` | [`J.check`, `J.infer` and `J.explain`](object-languages.md#judgments) on terms of the declared syntax, and the family `J.Failure` with `J.Failure.show` | a handled `Compute` request to the structural judgment solver |
| `encoder` | a typed `Compute[Term, Code]` request and a named computation | an attached PyTorch [encoder](../../guides/structural-compression-signatures-and-encoders.md#encoder-blocks) |
| `decoder` | a typed `Compute[Code, Term]` request and computations for the negative log-likelihood | an attached PyTorch [decoder](../../guides/structural-compression-decoders-and-losses.md#decoder-blocks) |
| `loss` | a named computation that calls its encoder and decoder | the attachments the loss reaches |

The compiler names generated members by their parent and member path, as in
`G.Item`, `G.run`, `G.read_goal.Outcomes`, and `p.x_corpus`. Source refers to a member
the same way and can qualify it through imports, as in `L.G.Item`
([qualified names](modules.md#qualified-and-generated-names)). An explicit
[splice](meta-and-deriving.md) can introduce a top-level declaration instead.

`Program.entry_points()` lists the public [entry points](execution-and-tooling.md#list-entry-points)
of a compiled module. The generated helpers are visible in the checked module, but their names are
not part of the interface, and a caller selects a documented entry.

## Judgment declarations

A call to `J.check` takes all the arguments of the judgment in declaration order. It returns
`true` if the solver finds a derivation. A call to `J.infer` leaves out the single `out`
argument and returns the value the solver found for it or a `J.Failure`. A call to
`J.explain` takes the arguments of `J.check` and returns the unit value or a `J.Failure`.
Each call can omit the context when checking a closed term. For instance, given the
[typing judgment](object-languages.md#judgments) `Ty`, we can ask whether a term has
a particular type with `Ty.check(t, ty)`, or ask which type it has with `Ty.infer(t)`.

The compiler generates a member when the module names it: in a declaration, in a
[test](testing.md), in the binding of an [experiment](experiments.md), or anywhere else an
expression stands. A test can thus call `Ty.check` though no definition does. Each member
handles its own `Compute` request, so its effect row is empty. The checked module records the syntax and the rules needed
to run the solver. A transpilation target that lacks the solver reports `judgment-query`
for computations that call any of them.

## Deduction declarations

A *weighted deduction system* is a set of inference rules over items, each derivation carrying a
weight combined in a semiring [@shieber1995principles; @goodman1999semiring; @nederhof2003weighted].
A `deduction` elaborates to a search computation whose weights are interpreted in the declared
semiring. For a span grammar, elaboration creates:

1. a family of items with constructors for atoms, applied symbols, and positions;
2. a recursive derivation that chooses an axiom or an applicable rule and recurs on smaller spans
   (on smaller yields, for items with several spans), with a closure computation for unary rules
   and, when `depth` is declared, a computation that bounds the depth of each conclusion's category;
3. computations for structural equality and display of items;
4. a `Search` instance for the alternatives;
5. a `Weight[K]` instance for the rule and lexical weights;
6. a `Param` instance for learned weights;
7. three handlers, each declaring what it computes in the semiring: `<D>.search` answers the
   semiring sum over the alternatives of a choice, `<D>.collect` the semiring product of the
   weights a derivation adds, and `<D>.settle` the value at which an iteration stops, when the
   stop certifies it ([foreign handler semantics](../../api/qiec/foreign.md)); and
8. a run computation that installs these handlers.

The run computation `<D>.run`, the queries and families a program names, and the instances and
handlers keep the deduction's name and the member's; every other family, constructor and
computation in this list is a helper named with a member that begins with `$`, as in
`<D>.$derive`, which no source spells
([names below a deduction](composable-deductions.md#names-below-a-deduction)).

Pattern variables shared between premises are checked by structural equality after the recursive
premises return, and a failed match performs an empty choice. A learned lexical or rule weight is
read from `Param` under the stable name that the agenda-based chart parser of the
[compiled runtime](../../guides/dsl-overview.md#compilation-pipeline) in `quivers.stochastic` uses [@eisner2005compiling], so the two share one parameter store.

Under `normalize=lhs`, the rules that share a left-hand side are normalized as a group
([production probabilities](../../guides/deduction.md#production-probabilities-per-left-hand-side)).
Each left-hand side with several productions, at least one of them learnable, gains a computation
`<D>.$lhs<i>`. It reads the free weights of those productions from `Param` and returns their
[log-sum-exp](https://en.wikipedia.org/wiki/LogSumExp), computed relative to the largest. Each rule and lexicon entry then adds its own free
weight minus that normalizer, which is its entry of the group's `log_softmax`.

When a program binds the grammar's production probabilities, the deduction is elaborated a second
time. `<D>.$weighted_axiom`, `<D>.$weighted_derive`, and the other computations that read weights
take a table of the productions' log probabilities as their last argument and read each weight from
it, and `<D>.$weighted_run` is the entry the program calls. A program that parses a corpus gains a
helper `<program>.<let>_corpus` that calls the entry on each sentence and multiplies the answers in
the semiring.

The result type follows the semiring: a `LogWeight` for `LogProb` and `Viterbi`, a `Bool` for
`Boolean`, and an `Int` for `Counting`.
[`run_deduction`](../../api/qiec/program_runtime.md#quivers.qiec.program_runtime.run_deduction)
returns the goal's inside weight, the semiring sum over all derivations of the goal of the product
of their rule weights
([inside algorithm](https://en.wikipedia.org/wiki/Inside%E2%80%93outside_algorithm))
[@goodman1999semiring]. Depending on the deduction's shape, it accepts tokens, explicit axioms, axiom
weights, and parameter values. A deduction whose derivations may repeat an item iterates, and its
stop is certified when no further derivation was found, or when the arithmetic is exact and two
iterates agree. A stop at the declared `tolerance`, or in rounded arithmetic while derivations still
grow, raises [`ContractNotMet`](../../api/qiec/contracts.md#quivers.qiec.contracts.ContractNotMet),
and `run_deduction(..., on_failure=FailurePolicy.RETURN_UNESTABLISHED)` returns it as an
[`Unestablished`](../../api/qiec/contracts.md#quivers.qiec.contracts.Unestablished) value instead.
A program that calls the deduction refuses such a stop.

The [proof interpretation declaration](../../guides/deduction.md#interpreting-a-proof)
generates an ordinary checked computation. Its type takes a proof at the
deduction's indices and returns the declared carrier. Its effect row follows
from the operations assigned to the proof constructors.

A [reindexed interpretation](../../guides/deduction.md#reindexed-proof-interpretations)
also generates its own proof rows. If the interpretation is named `meaning`,
the family is `meaning.Proofs` and its constructors are `meaning.proof_end` and
`meaning.proof_entry`. Each entry carries the source proof indices, the mapped
category index, the proof, its weight, and the remaining rows.

With `deriving (Fold) for meaning.Proofs`, we can call
`meaning.Proofs.fold[Real](empty, step, rows)` to sum the masses of proofs with a given
interpretation. The algebra `empty` maps `Unit` to zero. The algebra `step` takes one
`meaning.proof_entry.Fields[Real]`. For a span deduction, the pattern
`meaning.proof_entry.fields[i, j, cat, t](proof, weight, rest)` binds both the category `cat`
and its image `t`, so we can call `meaning[i, j, cat, t](proof)` to decide whether to add
`exp(weight)` to `rest`. Here `rest` is the sum for the remaining rows. For the deduction's own
`D.Proofs`, the corresponding pattern has just the three indices `i, j, cat`.

The [weighted deduction guide](../../guides/deduction.md) and the
[parsing tutorial](../../tutorials/qvr/11-parsing-and-search.md) build deductions step by step.

## Parsers from rule schemata {#schema-backed-parsers}

`parser(rules=[...], terminal=Token, start=S, depth=n)` builds a parser from *rule schemata*, rule
templates with pattern variables [@shieber1995principles]. It instantiates the schemata over the
finite set of syntactic categories built from the atoms of the declared `FreeResiduated` object with
its connectives (by default the slashes `/` and `\`), nested up to depth `n`, as in the
[Lambek calculus](https://ncatlab.org/nlab/show/Lambek+calculus)
[@lambek1958mathematics; @moortgat1997categorial]. It then lowers the resulting rules to the same
graph of search and weights as a deduction.

A schema's category variables are static binders, written in brackets:
`schema apply[X, Y : Cat] : (X / Y) * Y -> X`. A top-level rule uses the
corresponding untyped pattern list, as in `rule apply[X, Y] : X / Y, Y |- X`.
Matching substitutes categories for these variables before applying a rule
instance. These declarations thus share the static-bracket convention of
programs and computations, without introducing runtime value parameters.

The compiled runtime's `ChartParser` and the QIEC entry share their lexical and rule weights and
compute the same inside weight, bounded by `depth`. The `ChartParser` fits by batched PyTorch
optimization, and the well-typed computation gives effect handling, entry point execution, stable
serialization, and target diagnostics.

A target without the search runtime reports `qiec:capability:search:<entry>`. A parser that another
program in the module calls is kept, and the reachable call graph determines whether a target can
emit the model.

## Structural signatures and autoencoders

A checked module can give the type of a neural computation without containing the network. It holds
an *attachment descriptor*, a typed reference to an implementation, and a runtime provider gives the
PyTorch object when the module runs. Saving the checked module thus saves neither the learned
parameters nor a runnable Python module, and both are given at invocation.

A `syntax` declares typed terms: data leaves, recursive constructors whose arguments may bind
variables, and variables written as [de Bruijn indices](https://en.wikipedia.org/wiki/De_Bruijn_index).
Each object sort `S` of a syntax `Σ` lowers to an ordinary checked family `Σ.S` with the variable
constructor `Σ.S.var`, together with the generated term operations (`Σ.S.shift.V`, `Σ.S.subst.V`,
`Σ.S.instantiate.V`, `Σ.S.occurs.V`, `Σ.S.eq`, `Σ.S.ord`, `Σ.S.hash`, `Σ.S.show`) and, when its
equations have oriented rules in the supported fragment, `Σ.S.rewrite`, `Σ.S.normalize`, and
`Σ.S.equal_modulo` ([Object languages](object-languages.md#generated-term-operations)). These are
checked computations like any `define`, so every target that runs the core runs them.

An encoder or a decoder becomes a `Compute` instance and a named computation. For the term
autoencoder:

```text
reconstruct(term)
  -> Enc.apply(term)
  -> Dec.nll.apply((term, code))
  -> LogWeight
```

`Program.run("reconstruct", term)` attaches the compiled `torch.nn.Module` objects, validates the
Python values against the checked input and output types, and keeps the autograd graph. The encoder
and decoder are registered under stable module names derived from the source, so `parameters()`,
`named_parameters()`, and `state_dict()` include them.

A process that deserializes the module attaches compatible providers before it invokes an entry that
needs them. A transpile target without such a provider refuses the entry with
`qiec:capability:neural-attachment:<entry>`.

The [tree autoencoder tutorial](../../tutorials/qvr/12-structural-autoencoders.md) and the
[Term Autoencoder](../../examples/term-autoencoder.md) example build one end to end.

## Programs that call generated entries

Generated entries compose through ordinary calls. A program can call a deduction:

<!-- compile: qiec -->
```qvr
import std.semiring

object Term : FinSet 16
object Weight : Real 1

deduction AB[S = std.semiring.LogProb] : Term -> Term [start=S, depth=6]
    atoms S, NP, N, Fwd, Bwd, span, the, dog, runs
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) #[learnable]
    rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) #[learnable]
    lexicon
        "the" : Fwd(NP, N) = the #[learnable]
        "dog" : N = dog #[learnable]
        "runs" : Bwd(S, NP) = runs #[learnable]

program fit : Term -> Weight
    let chart = parse(AB, sentence)
    score evidence = chart.goal_weight()
    return evidence

export fit
```

Elaboration replaces the `goal_weight()` access with a call to the deduction's run computation and a
request to `score`. The features a target must support for `fit` thus include search, weight
accumulation, parameter lookup when weights are learned, and the probabilistic effects of the
program's other steps.

## Inspect the generated graph

From the least to the most detailed:

```bash
qvr run model.qvr --list
qvr repl model.qvr
# then: :info entry
#       :effects entry
#       :dump entry --json
#       :graph program --mermaid
```

In Python, `program.entry_points()` gives the public entries and `program.qiec` gives the checked
module. The entries are invoked, and the helpers in `program.qiec` show how they were compiled.

## Target requirements

The computation generated by `parser(...)` requires search.
A loss over a decoder generates a dependency on neural attachments. A target diagnostic
reports the reachable computation and points to its source range. `qvr check --target TARGET`, or a target set in the
language server, reports these requirements while the source is edited, and `qvr transpile` then
reports any restriction particular to the target's renderer.


## Typed score bindings

A typed score binding names a zero-argument computation whose operation
selects the request that the runtime provider must implement. The operand
identifies a declared relation or string graph. With empty parentheses,
the runtime provider determines which relation or graph the computation
uses.

The [model](../../examples/qiec/typed-score-bindings.qvr) below declares a
relation `edit` and a graph `chain` whose observed word is `(1)`, and binds
three scores over them:

<!-- compile: qiec -->
```qvr
object Letters : FinSet 2

relation edit [algebra=markov, states=2]
    input Letters
    output Letters
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(0, 0), weight=same]
    arc 0 -> 1 [labels=(0, 1), weight=different]
    arc 0 -> 1 [labels=(1, 1), weight=same]
    final 1 [weight=one]

string_graph chain
    variable source : Letters
    variable observed : Letters [observed=(1)]
    factor edit(source, observed)

define invoke() : Real !{} =
    pair()

#! Pair weight for the fixed channel.
define pair : Real = pair_weight(edit)
define evidence : Real = tree_partition(chain)
define likelihood : LogWeight = conditional_log_prob()
```

The three entries return the pair weight, the graph's partition and
the log conditional probability. The same runtime parameter bindings
serve all three queries.

`qvr migrate --from legacy-score-heads model.qvr` rewrites source in the
`legacy-score-heads` grammar, which declares each score with its own head,
into these bindings, and `--from weighted-total-long` reads the grammar whose
handler clauses spell resumption in full. Each rewrite keeps the score
operation, the result type, and any named relation or graph.

<!-- python: run -->
```python
from math import isclose, log
from pathlib import Path

import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    CoreRuntimeProvider,
    FixedRelationRequest,
    FixedRelationRuntimeProvider,
    ParameterId,
    RuntimeConfiguration,
    TreeStringGraphRequest,
    TreeStringGraphRuntimeProvider,
    host_value,
    run_named,
)

path = Path("docs/examples/qiec/typed-score-bindings.qvr")
compiler = Compiler(parse(path.read_text()), module_name="typed_scores")
module = compiler.qiec_module
assert module is not None
parameters = {
    ParameterId.derive("typed_scores", "relation_weights", name): (
        torch.tensor(value, dtype=torch.float64)
        if name == "one"
        else torch.nn.Parameter(torch.tensor(value, dtype=torch.float64))
    )
    for name, value in {"one": 1.0, "same": 0.5, "different": 0.25}.items()
}
pair = FixedRelationRequest(
    relation=compiler.relation_specs["edit"],
    operation="pair_weight",
    words=((0,), (1,)),
    max_states=60,
    max_work=180,
)
tree = TreeStringGraphRequest(
    graph=compiler.string_graph_specs["chain"],
    variable="source",
    max_states=60,
    max_work=180,
)
runtime = RuntimeConfiguration(selections=(), providers=(
    CoreRuntimeProvider(),
    FixedRelationRuntimeProvider.for_score("pair", pair, parameters),
    TreeStringGraphRuntimeProvider.for_score("evidence", tree, parameters),
    FixedRelationRuntimeProvider.for_score(
        "likelihood", pair.with_(operation="conditional_log_prob"), parameters
    ),
))
for name, expected in (("pair", 0.25), ("evidence", 0.75), ("likelihood", log(1 / 3))):
    assert isclose(host_value(run_named(module, name, runtime=runtime).value), expected)
```

## Fixed-word relation scores

A typed binding for a fixed-word relation score exposes a zero-argument
computation. Pair weights have type `Real` for
Markov or `LogWeight` for LogProb. A conditional log probability has
type `LogWeight`. Path entropy and expected additive costs return
`Real`.

<!-- compile: qiec -->
```qvr
define paired_words : Real = pair_weight()
define output_likelihood : LogWeight = conditional_log_prob()
```

Each declaration elaborates to a checked computation that installs a
foreign `Compute` handler. In the reference machine,
`FixedRelationRuntimeProvider.for_score` serves that handler with a
serialized `FixedRelationRequest` and the original scalar parameters
indexed by identity. The provider checks the operation and result type
against the declaration. The construction uses the topology, observed words,
and limits in the request. The [wire and runtime contract][fixed-relation-wire]
describes the operations and their wire records.

Stan, BUGS, and JAGS report the foreign handler as an obstacle. The
ordinary QIEC provider boundary remains explicit for other hosts.

[fixed-relation-wire]: ../../api/qiec/serialization.md#fixed-word-relation-requests

## Relation queries over text

When every tape of a relation has an enumerated alphabet, the relation
generates queries over text. This holds for a
primitive `relation` and for every relation derived from one by
`compose`, `join`, `intersect`, `project`, `condition`, `union`,
`concatenate`, `closure`, `invert`, or `trim`, including recipes over
other derived relations. The order of the enumeration fixes each
symbol's numeric arc label. A symbol may be several characters long;
[relation declarations](relation-declarations.qvr.md) describes symbols,
schemata, indexed weights, and relations read from tables.

<!-- compile: qiec -->
```qvr
import std.strings as S

object Canonical : {a, b}
object Observed : {a, b}

relation spelling [algebra=markov, states=2]
    input Canonical
    output Observed
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(0, 0), weight=copy]
    arc 0 -> 1 [labels=(0, 1), weight=substitute]
    final 1 [weight=one]

export define score(canonical : String, observed : String, copy : Real) : Real * LogWeight !{} =
    let weights = {one = 1.0, copy = copy, substitute = 1.0 - copy}
    let limits <- S.limits()
    let pair <- spelling.weight(spelling.tape0(canonical), spelling.tape1(observed), weights, limits)
    let conditional <- spelling.log_prob(spelling.tape0(canonical), spelling.tape1(observed), weights, limits)
    return (pair, conditional)

export define spelled(canonical : String, copy : Real) : String !{} =
    let weights = {one = 1.0, copy = copy, substitute = 1.0 - copy}
    let limits <- S.limits()
    let path <- spelling.best(spelling.tape0(canonical), spelling.any1, weights, limits)
    spelling.text1(path.tape1)

experiment spelling_pair
    program score
    fix canonical = "a"
    fix observed = "b"
    fix copy = 0.8
    infer sample
    seed 1
```

For each tape `K`, the family `spelling.TapeK` holds the observations of
that tape, so `spelling.Tape0` and `spelling.Tape1` are distinct types
even when the two alphabets contain the same characters. Its
constructors are:

| Constructor | Observation |
| --- | --- |
| `R.tapeK(text)` | the word whose symbol names spell `text`, refused for an alphabet that is not uniquely decodable |
| `R.tapeK_split(text)` | the word whose symbol names `text` lists, separated by spaces |
| `R.anyK` | no observation: every word on the tape is summed over |

`R.textK(word)` renders an observed word back to text. A query rejects
a character outside the declared alphabet and reports the tape and the
character. Text is compared by code point sequence, with no
normalization.

A module that imports `std.data` also reads and writes a tape's words as
lists of symbol names, which keeps a word whose symbols are themselves
several characters long from being spelled out and read back:

| Member | Result | Value |
| --- | --- | --- |
| `R.tapeK_symbols(xs)` | `R.TapeK` | the word whose symbols are named, in order, by `xs : List[String]`, refusing a name outside the alphabet |
| `R.symbolsK(word)` | `List[String]` | the names of an observed word's symbols, in order, refusing an unobserved word |

`R.symbolsK(R.tapeK_symbols(xs))` is `xs` for every list of names in the
alphabet, and `R.tapeK_symbols(R.symbolsK(word))` is the same word.
Without `std.data`, each is refused where it is called, and the refusal reports the
import. A transpile target refuses an entry that reaches one with
`qiec:capability:text-relation-query:ENTRY`, as for the queries below.

Each relation also generates three records. `R.Weights` has one field
per weight name, of type `Real` for a Markov relation and `LogWeight`
for a LogProb relation, or a tensor of them for an indexed weight; a derived relation has the fields of the
relations it is built from, with a shared name once. `R.Counts` has the
same labels at type `Real`. `R.Path` holds a path's `weight`, its
`counts`, and its word on every tape as `tape0`, `tape1`, and so on.
Every query takes one observation per tape, a weights record, and the
[`Limits`](../stdlib/strings.qvr.md) of `std.strings`:

| Query | Result | Value |
| --- | --- | --- |
| `R.weight(obs..., w, lim)` | `Real` or `LogWeight` | the sum of the weights of the accepting paths that agree with the observations |
| `R.log_prob(obs..., w, lim)` | `LogWeight` | the log of that weight divided by the weight with every output tape unobserved |
| `R.expected_counts(obs..., w, lim)` | `R.Counts` | the expected number of uses of each weight along a path, under the paths' weights normalized |
| `R.expected_arc_counts(obs..., w, lim)` | `Real[Fin A]` | the expected number of traversals of each of the `A` arcs, in the order the declaration lists them |
| `R.best(obs..., w, lim)` | `R.Path` | a path of maximum weight |
| `R.sample(obs..., w, lim)` | `R.Path !{random}` | a path drawn from the normalized path weights |
| `R.entropy(obs..., w, lim)` | `Real` | the entropy of that distribution, in nats |

`log_prob` exists when the relation has an output tape, and
`expected_arc_counts` when the relation is declared by its arcs: a
derived relation's arcs are those of its construction, which source does
not name. Weighting the traversals by a cost per arc, as in
`sum(R.expected_arc_counts(...) * costs)` with `costs : Int[Fin A]`,
gives the expected total cost of a path. The weights
argument may be any record with at least the fields of `R.Weights`, so a
record that also holds other parameters of a model can be passed
whole; a record that lacks a field is refused at the call, naming it.
Every query except a Markov `weight` evaluates in log space, so a
long word does not underflow before the logarithm is taken.

An expected count includes the initial and final weights, so a path's
weight is the product of each field raised to its count, and the counts
are the sufficient statistics of the path law. Derivatives flow from
every query's result to the fields of the weights record, including
through the counts. `best` returns the first path in a total order on
what a path's record shows. A path ranks first when, in turn, (i) its
weight is larger, computed exactly from the numbers the floating-point
weights denote; (ii) it uses fewer weights in all, counting every weight
name, constant weights included; (iii) its words come first, tape by
tape, a shorter word first and words of one length in symbol order; and
(iv) its uses come first weight by weight in name order, fewer uses
first. Paths that tie on all four have equal records, so the order does
not depend on how a derived relation is built or evaluated. A cycle
whose weight exceeds one leaves no path of maximum weight and is
refused. `sample`
draws a uniform seed at the site named by the query, such as
`spelling.sample`, so a seeded run draws the same paths and a fit sees
the draw.

The limits bound one call. `states` bounds the states of a derived
relation's construction and of the observation graph, and `work` bounds
the arcs examined. An unobserved tape can turn an arc that emits only on
that tape into an epsilon cycle, such as an insertion loop of an edit
transducer when its output is unobserved. `closure` bounds the size of
each such cycle that the query closes, and a `closure` of zero refuses a
cycle and reports the limit to raise. `best` closes no cycle, so `closure`
does not bound it. A sampled path through a cycle is bounded by `work`.
A draw and a path entropy leave out every arc, start, and stop whose
weight is the algebra's zero, a weight of `0.0` in a `markov` relation,
since no path of positive weight takes it, so such arcs add nothing to
the cycles `closure` bounds. A path sum and the expected counts keep
them, since their derivatives in a weight at zero run through them.
A cycle larger than `closure` is solved iteratively, to the relative
`tolerance` within `iterations` sweeps; a call that does not converge is
refused, naming both.

The limits argument, like the weights argument, may be any record with
at least `states`, `work`, and `closure`. A record that has `tolerance`
or `iterations` must have it at type `Real` or `Int`, and each one it
omits is the engine's default, `1e-13` and `100000`; the call settles
this when it is checked, so the query always receives all five. A value
written at type `S.Limits` may omit both, since the record declaration
gives them [defaults](../../semantics/rows-and-functions.md#field-defaults).

Each query elaborates to a checked computation that installs a foreign
`Compute` handler, which every way of running checked code attaches:
`qvr run`, `qvr test`, the REPL and kernel, experiments, and fits.

A checked module declares a query or rendering, and checks it, when the module
writes its name, in a define, a program, an experiment, or a test, or when a
caller names it: `qvr run FILE spelling.best ...` and the REPL's
`:run spelling.best` name the member they run, and [`loads`][quivers.dsl.loads]
takes the members to declare as `members=("spelling.best",)`. The language
server lists every member, and a prose reference may name any of them, used
or not; one a module never names adds no work to its check. A string graph's
members follow the same rule.
A transpile target refuses an entry that reaches a query with
`qiec:capability:text-relation-query:ENTRY`.

## Authored relation topologies

Declare the control states, typed tapes, and weighted occurrences of a
sparse relation with `relation`. Each tape
refers to a finite alphabet declared by an `object` statement. Input
tapes precede output tapes, and the label list follows that order.
The label `eps` consumes no symbol. Arcs with the same record are
distinct occurrences. Repeating a weight name shares one live
scalar parameter across the module.

<!-- compile: qiec -->
```qvr
object Letters : FinSet 2

relation deletion [algebra=markov, states=2]
    input Letters
    output Letters
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(0, eps), weight=delete]
    arc 0 -> 1 [labels=(0, 0), weight=keep]
    final 1 [weight=one]

define uncertainty : Real = path_entropy(deletion)
define expected_loss : Real = expected_path_cost(deletion)
```

`Compiler.relation_specs["deletion"]` returns its ordinary
`RationalRelationSpec` for constructing a serialized request.
Pass the words and limits in the request. For an expected-cost query,
include the signed costs in occurrence order. The checked
handler's identity includes the authored specification, so attaching
a request with different arcs, tapes, or weight identities fails
even if the scalar result type agrees.

## String graph scores

A typed binding for a string graph score exposes a zero-argument
computation for a checked tree query. Both bindings below receive
their graph, observations, and resource limits from a serialized
`TreeStringGraphRequest`.

<!-- compile: qiec -->
```qvr
define full_mass : Real = tree_partition()
define word_probability : LogWeight = tree_log_prob()
```

A partition may also use `LogWeight` when its graph uses LogProb.
`tree_log_prob` always uses `LogWeight`. Attach each request using
`TreeStringGraphRuntimeProvider.for_score` and the original graph's
parameter store. The reference machine checks both the operation and its
result type before it runs the request. [String graph serialization](../../api/qiec/serialization.md#string-factor-graphs)

## Authored relation composition

Two primitive declarations can be composed on a shared tape. An
operand may appear later in the module.

<!-- compile: qiec -->
```qvr
object Letters : FinSet 2

relation channel = compose(typo, normalize)
define pair : Real = pair_weight(channel)

relation typo [algebra=markov, states=2]
    input Letters
    output Letters
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(0, 1), weight=error]
    final 1 [weight=one]

relation normalize [algebra=markov, states=2]
    input Letters
    output Letters
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(1, 0), weight=normalize_weight]
    final 1 [weight=one]
```

Each operand must have one input tape and one output tape. The first
operand's output and the second operand's input must have the same
nominal alphabet. The operands must share the Markov or LogProb
algebra. The composed relation sums over the shared word, including
all distinct compatible pairs of accepting paths. It keeps the
original parameters, including weight names shared by both operands.

`Compiler.composed_relation_specs["channel"]` returns the ordered
specification for a `FixedComposedRelationRequest`. Include the two outer
words, original scalar parameter bindings, and product and query limits
when constructing the request. Markov pair scores return
`Real`. LogProb pair scores return `LogWeight`. Pair weights are also
available when an operand is another checked relation operation.

## Authored string factor graphs

A string graph declares variables, their observations, and ordered
factor scopes. A factor refers to a primitive or derived relation. The
variable order within each scope follows that relation's tape order.

<!-- compile: qiec -->
```qvr
object Letters : FinSet 2

string_graph chain
    variable source : Letters
    variable middle : Letters
    variable response : Letters [observed=(1)]
    factor edit(source, middle)
    factor edit(middle, response)

define evidence : Real = tree_partition(chain)

relation edit [algebra=markov, states=2]
    input Letters
    output Letters
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(0, 1), weight=change]
    arc 0 -> 1 [labels=(1, 1), weight=keep]
    final 1 [weight=one]
```

A variable without an observation ranges over the words on its tape.
The expression `[observed=()]` fixes the empty word. Each symbol of a
fixed word is an index into the variable's alphabet or, for an
enumerated alphabet, a symbol name, written bare or quoted:
`[observed=(a, "ʃ")]`. When different
factors name the same relation, they share its weights and still
contribute at separate graph positions.

`Compiler.string_graph_specs["chain"]` gives the checked
`StringFactorGraphSpec`. In `TreeStringGraphRequest`, choose the query variable
and sparse work limits. Include a word if you also want its separate score. An authored score fixes the named graph's variables,
observations, factor order, and relation topology. The runtime binds concrete parameter values
and verifies the forest precondition before running the tree query.

## String graph queries over text

When every variable of a string graph has an enumerated alphabet, the
graph generates queries whose observations are one record over its
variables. The graph below is a message with a prior and two
transcriptions of it through one channel:

<!-- compile: qiec -->
```qvr
import std.strings as S

object Sigma : {a, b}

relation prior [algebra=markov, states=1]
    input Sigma
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0), weight=pa]
    arc 0 -> 0 [labels=(1), weight=pb]
    final 0 [weight=stop]

relation channel [algebra=markov, states=1]
    input Sigma
    output Sigma
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0, 0), weight=keep]
    arc 0 -> 0 [labels=(1, 1), weight=keep]
    arc 0 -> 0 [labels=(0, 1), weight=change]
    arc 0 -> 0 [labels=(1, 0), weight=change]
    final 0 [weight=one]

string_graph recording
    variable message : Sigma
    variable first : Sigma
    variable second : Sigma
    factor prior(message)
    factor channel(message, first)
    factor channel(message, second)

define weights() : recording.Weights !{} =
    return {one = 1.0, pa = 0.3, pb = 0.2, stop = 0.5, keep = 0.8, change = 0.1}

export define evidence(t1 : String, t2 : String) : Real !{} =
    let w <- weights()
    let limits <- S.limits()
    recording.weight({first = recording.first.word(t1), second = recording.second.word(t2)}, w, limits)

export define posterior(m : String, t1 : String) : LogWeight !{} =
    let w <- weights()
    let limits <- S.limits()
    recording.message.log_prob({message = recording.message.word(m), first = recording.first.word(t1)}, w, limits)

export define heard(t1 : String) : String !{random} =
    let w <- weights()
    let limits <- S.limits()
    let path <- recording.sample({first = recording.first.word(t1)}, w, limits)
    recording.message.text(path.words.message)
```

For each variable `v`, the family `G.v.Word` holds its observations,
with the constructors `G.v.word(text)`, `G.v.split(text)`, and `G.v.any`,
which read text as `R.tapeK`, `R.tapeK_split`, and `R.anyK` do for a
relation, and `G.v.text(word)` renders a word. A module that imports
`std.data` also gets `G.v.option(t)`, which reads an optional
transcription `t : Option[String]` as a word: `None` is `G.v.any` and
`Some(text)` is `G.v.word(text)`, so data with missing transcriptions
fills an observations record without a branch per variable.
`G.v.option` is refused where `G.v.word` is, for an alphabet that is not
uniquely decodable, and, without `std.data`, where it is called. The graph generates five
records. `G.Observations` has one field per variable without a fixed
word, each of type `G.v.Word` with the default `G.v.any`, so a variable
the record omits is unobserved. `G.Words` has a field per variable.
`G.Weights` and `G.Counts` have the fields of every factor relation,
with a shared name once, as for a derived relation, and `G.Path` holds a
path's `weight`, its `counts`, and its `words`. Every query takes the
observations, a weights record, and the limits:

| Query | Result | Value |
| --- | --- | --- |
| `G.weight(obs, w, lim)` | `Real` or `LogWeight` | the sum, over every assignment of words to the unobserved variables, of the product of the factors' weights |
| `G.v.log_prob(obs, w, lim)` | `LogWeight` | the log of that weight divided by the weight with `v` unobserved: the conditional law of `v`'s word given the other observations |
| `G.expected_counts(obs, w, lim)` | `G.Counts` | the expected number of uses of each weight under the posterior |
| `G.best(obs, w, lim)` | `G.Path` | a joint path of maximum weight, with a word for every variable |
| `G.sample(obs, w, lim)` | `G.Path !{random}` | a joint path drawn from the posterior; its word of a variable is a draw from that variable's posterior marginal |
| `G.entropy(obs, w, lim)` | `Real` | the entropy of the posterior over joint paths, in nats |

The queries are exact on forests. Each connected component of the graph
is a derived relation over its variables: its factors join in source
order, each on the one variable it shares with the factors before it,
keeping that variable's tape. The components are independent given the
observations, so their weights multiply and their counts and entropies
add, and each component is evaluated as the relation queries above
evaluate a derived relation, under the same limits. A factor that shares
two variables with the factors before it closes a cycle, which no join
on one tape expresses: the graph still declares its variables and
factors, and each query of it is refused where it is called, and the refusal reports the
factor. A variable in no factor contributes weight one to every word, so
the graph has no finite weight unless that variable has a word, and a
query refuses an observation that leaves it unobserved.

### Ranked words and pruned beliefs

A module that imports `std.data` gets two more members per variable,
each returning a `std.data` list of `G.v.Ranked` records, which hold a
word's `log_prob` and its `word`:

| Query | Result | Value |
| --- | --- | --- |
| `G.v.best(k, obs, w, lim)` | `List[G.v.Ranked]` | the `k` most probable words of `v` given the other observations, best first, each with its exact conditional log probability |
| `G.v.beliefs(cand, obs, w, blim)` | `List[G.v.Ranked]` | the candidate words of `v`, in candidate order, with their beliefs under beam-pruned sum-product messages over the candidate words of every variable |

`G.v.best` enumerates the paths of `v`'s component with `v` unobserved,
in decreasing weight, and scores each new word they spell exactly, as
`G.v.log_prob` does. It stops once it holds `k` words and the `k`-th is at
least as probable as all the paths not yet enumerated together, since
those bound every word not yet seen; fewer than `k` words come back only
when the law has fewer. Words of equal probability keep the order of
their first paths. A ranking that is not certain within `work`
enumerated paths is refused, naming `work`. A word's score is the total
weight of all its paths, so `G.v.best` ranks the n-best strings by mass
([Mohri and Riley 2002](https://doi.org/10.21437/ICSLP.2002-401)), as
ArcWeight's `n_best_strings` does, rather than by best path. The paths
are enumerated by the k-best search of the component's machine, which
takes a machine that passes through a cycle under the observations (a
channel that deletes, for instance): a word then has unboundedly many
paths, and the certificate stops the enumeration once the unenumerated
mass cannot change the ranking.

`G.v.beliefs` is the graph's pruned runtime, the schedule
[`PrunedStringBPConfig`](../../api/qiec/serialization.md#quivers.qiec.string_solvers.PrunedStringBPConfig)
runs from Python, and it needs no forest: a graph with a cycle refuses
its exact queries but serves its beliefs and renderings. The record
`G.Candidates` has a list of `G.v.Word` per variable without a fixed
word, empty by default. An unobserved variable's support is its
candidates, and one without candidates is refused; an observed
variable's support is its word, and candidates given for it must include
that word. Each factor's table is its relation's weight at every tuple of
its variables' candidates, so the weights record and the `states`,
`work`, and `closure` limits mean what they mean for `G.weight`. The
limits record `blim` adds the schedule's settings to those of `Limits`:

| Field | Meaning |
| --- | --- |
| `beam` | the words each message keeps, at least one |
| `entries` | the most entries the factor tables may hold together |
| `iterations` | the most synchronous sweeps, default as in `Limits` |
| `tolerance` | the residual at which the messages have converged, default as in `Limits` |
| `damping` | the fraction of the old message mixed into each update, in `[0, 1)`, default `0.0` |

Beliefs that do not converge within `iterations` sweeps, and a beam that
empties a support, are refused, the latter with the schedule's
diagnostic. On a forest whose beam keeps every candidate, the beliefs
are the exact conditional law of `v` restricted to its candidates.
Without `std.data`, each of these members is refused where it is called,
and the refusal reports the import.

Each query elaborates to a checked computation that installs a foreign
`Compute` handler, attached wherever checked code runs. A transpile
target refuses an entry that reaches a query with
`qiec:capability:string-graph-query:ENTRY`.

## Authored sparse relation transformations

A tape transformation keeps the original typed relation specifications
and parameter identities. A [relation instance](relation-declarations.qvr.md#separate-weights-for-reused-relations)
keeps the tapes and changes the names and identities of live weights.
This example projects the
input tape and fixes the input word in a separate relation.

<!-- compile: qiec -->
```qvr
object Letters : FinSet 2

relation visible_inputs = project(channel, (0))
relation fixed_input = condition(channel, 0, (1))
relation response = compose(filtered, channel)
relation filtered = trim(channel)
define visible : Real = pair_weight(visible_inputs)
define fixed : Real = pair_weight(fixed_input)
define weight : Real = pair_weight(response)

relation channel [algebra=markov, states=2]
    input Letters
    output Letters
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(1, 0), weight=replace]
    arc 0 -> 1 [labels=(1, 1), weight=keep]
    final 1 [weight=one]
```

Tape positions are zero-based. `project(source, (0, 2))` retains
the named tapes in increasing order. `condition(source, 0, ())`
fixes the empty word on tape zero. Other unary forms are
`invert(source)`, `trim(source)`, and `closure(source)`. The binary
forms `union(left, right)`, `concatenate(left, right)`, and
`intersect(left, right)` use their typed operand orders.
`join(left, right, 1, 0, keep_shared=true)` synchronizes those
two tape positions and retains their word once. Omitting
`keep_shared` sums over the synchronized word.

`support(source)` takes a one-tape Markov or LogProb relation and
keeps its tape's type and orientation. The result has one accepting
path with weight one for each word with a positive-weight path
through `source`. For LogProb, the accepting log weight is zero.
Parallel paths, distinct analyses of the same word, and epsilon
cycles produce one membership result per word. A path contributes
to membership only when its initial, arc, and final weights are all
nonzero in the relation's algebra. In LogProb, a log weight of
negative infinity excludes a path, and a log weight of zero keeps it.

Here `prefer` accepts the transcriptions that `perceive` can produce,
and `read` maps them back to the message `a`. With both arc weights
positive, `restricted` keeps only the path from `a` to `a` with weight `keep`.

```qvr
object Letters : {a, b}

relation perceive [algebra=markov, states=2]
    input Letters
    output Letters
    initial 0 [weight=1.0]
    arc 0 -> 1 [labels=(a, a), weight=keep]
    arc 0 -> 1 [labels=(a, b), weight=change]
    final 1 [weight=1.0]

relation prefer = project(perceive, (1))
relation read = invert(perceive)
relation expressible = support(join(prefer, read, 0, 0))
relation restricted = join(perceive, expressible, 1, 0, keep_shared=true)
```

The weights record retains the fields from `source`, and each
query uses their current values to decide membership. Setting a
field to the algebra's zero can remove a word. Uses of a field inside
`support` contribute zero to path counts and derivatives. Uses of
the same field outside `support` retain their ordinary meaning.
Computing the deterministic acceptor can increase the number of
states. The query's `states` and `work` limits apply to that
construction.

A relation operand can name a primitive declaration or the result of
another sparse operation, including one declared later. In the example,
`response` composes the trimmed relation `filtered` with `channel`.
An operand can also be a recipe written in place, nested to any depth:
`relation response = compose(trim(channel), channel)` is the same
relation as the two declarations above, step for step over the same
primitive relations, without a name for the trimmed relation. A nested
recipe generates no members of its own; only the declared relation
does.

The compiler rejects cycles between declarations and checks the
nominal tape layout of each step. It exposes longer recipes in
`Compiler.transformed_relation_specs`. A
`FixedTransformedRelationRequest` records the observed result words and
work limits. A checked `pair_weight` score binds the exact named,
ordered recipe. Cycles in a relation's state graph still require the
declared closure capability. Native code targets name the foreign handler
that computes the sparse score.
