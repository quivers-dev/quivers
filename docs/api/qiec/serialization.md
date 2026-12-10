# Serialization

`dumps` writes a stable [Quivers Indexed Effect Core](index.md) (QIEC) graph as JSON, and
`loads` reconstructs the module for checking. Running one of the reconstructed
[entry computations](../../tutorials/qvr/13-release-workflow.md#2-inspect-the-public-boundary)
requires its [runtime providers](../../reference/qvr/execution-and-tooling.md#runtime-providers).
The [QIEC developer note](../../developer/qiec.md#stable-serialization) defines the wire format.

::: quivers.qiec.serialization

## Sparse relations

`RationalRelationSpec.of` records the topology and [semiring](https://en.wikipedia.org/wiki/Semiring) of a sparse relation. The wire
record preserves each tape's alphabet name and cardinality, the domain and codomain split,
and every arc and boundary occurrence in order. Two equal arc records still have different
positions. The slot at each position in `weight_names` refers to the `ParameterId` at the
same position in `weight_parameters`. Repeating an identity shares a weight across slots.

On decoding, `bind` resolves each identity in an explicit runtime mapping.
A trainable value is the caller's original scalar `torch.nn.Parameter`, and a
constant may be a scalar leaf tensor. All values the relation uses must share a
dtype and device and belong to the semiring's carrier.

Both binding and scoring check the current values. The wire record stores the
identities and topology, while the binding holds the tensors and runtime providers.

::: quivers.qiec.relations.RationalRelationSpec

A `RelationWeightComplement` binds a Markov weight slot to one minus its probability
owner, a floating-point scalar leaf in the same runtime mapping. Derived and composed
relations recompute the complement from that owner each time they evaluate their
weights, so the original parameter receives derivatives through both uses.

Decoding restores the weight identities. The complement can also serialize with the
identity of its owner. To attach the checked request in a new process, bind the
leaf tensors there.

::: quivers.qiec.relations.RelationWeightComplement

::: quivers.qiec.relations.RelationWeightBindings


## Fixed-word relation requests

A `FixedRelationRequest` pairs a sparse relation specification with
observed words in tape order, a scoring operation, and
explicit query limits. `pair_weight` returns the scalar weight of
all accepting paths at those words. `conditional_log_prob` uses the
declared input-tape split and returns the log probability of the
output under the closure-checked conditional normalizer.
`path_entropy` returns the conditional entropy of the accepting
paths in nats as a `Real`, under the same finite closure contract.
Existing pair and conditional requests keep the same wire fields.

Before attaching, a `FixedRelationRuntimeProvider` checks the declared foreign
`Compute[Unit, A]` handler. The request fixes its scalar result type. The provider
binds the stable weight identities to the original live tensors, preserving the
score's derivatives. The wire record carries the structural request and the
reference-machine invocation attaches the provider and parameters.

The Stan, BUGS, and JAGS projections report the checked foreign
handler as an obstacle. Hosted targets that preserve the handler
declaration require an implementation in the target runtime.

A `FixedRelationCostRequest` serializes the fixed data for an expected additive
cost. A cost vector follows the original occurrence order of its boundary table
or arc list, and an omitted group contributes zero. The provider returns a signed
`Real` whose derivatives reach the original relation weights.

### Checked best-path weights

A `FixedRelationRequest` with operation `best_path_weight` selects
the highest-weight positive alignment for the observed word on each
tape. The exact ranking compares the rational values represented by
the input tensors. The returned scalar uses the original Markov or
LogProb carrier. Among paths of equal weight, fewer arcs rank first,
then fewer uses of each weight slot in slot order, then the earlier
initial mark and arc occurrence IDs, the order
[`GraphRanking`][quivers.core.relations.ranking.GraphRanking] gives;
the result carries the derivative of the selected path's original
occurrences.
A cyclic productive observation is ranked when the request sets
`max_closure_size`, as for every other operation; a cycle whose weight
exceeds one leaves no path of maximum weight and is refused.

An empty positive support returns the semiring zero. This objective
requires an acyclic productive graph. In the QIEC reference machine
a foreign linear `Compute[Unit, Real]` or
`Compute[Unit, LogWeight]` handler can bind the request. Native score
targets report that handler as an unsupported capability.

### Checked traversal counts

A `FixedRelationArcCountsRequest` returns one real expected traversal
count for each requested original arc ID, in the requested order. An
ID may occur repeatedly in the request. Distinct parallel arcs keep
distinct counts, including arcs with the same weight owner. Visits
at multiple observed offsets or repeated visits within a productive
cycle all contribute to the same original arc's expectation. A
requested arc outside the observation has count zero.

The result is a checked `Real` tensor whose single extent equals the
length of the request's ID tuple. The linear Compute provider reads
the current weights on every invocation. Cyclic observations require
the existing finite closure certificate and an explicit component
bound. The conditional count requires a positive finite observed
path sum.

::: quivers.qiec.relations.FixedRelationArcCountsRequest

### Checked alignment-marginal output ranking

`FixedRelationMarginalMapRequest` maximizes the total alignment
weight across an explicitly ordered set of output candidates. It
holds all input tapes fixed. The `choose` method returns the selected
words, their exact rational mass, and the differentiable log pair
weight. The reference provider exposes that log weight through a
linear `Compute[Unit, LogWeight]` attachment.

Candidates require acyclic productive Markov observations and share
the declared state and arc limits. The first exact maximum wins a tie.
The derivative holds that output fixed. If every candidate has zero
mass, the scalar score is negative infinity. Native targets identify
the foreign handler that would require this capability.

::: quivers.qiec.relation_marginal_map.FixedRelationMarginalMapRequest

### Checked static minimization

A `FixedMinimizedRelationRequest` wraps a `pair_weight` observation of a deterministic
one-tape Markov acceptor. It requires the checked identity of the original named
topology and reads that acceptor's nontrainable weights to compute a detached quotient.
The provider checks whether the quotient is representable in the input dtype and applies
separate minimization and observation limits.

The serialized request keeps the original topology and limits. Each binding takes
the original weights from the caller. An ordinary `FixedRelationRequest` can still
score that same declaration with its live weights.

::: quivers.qiec.relations.FixedRelationRequest

::: quivers.qiec.relations.FixedRelationCostRequest

::: quivers.qiec.relations.FixedMinimizedRelationRequest

::: quivers.qiec.relation_runtime.FixedRelationRuntimeProvider

## Conditioning on typed tape words

A `RelationTapeWord` assigns bounded symbols to a tape and its nominal
alphabet. It can also name the coordinate axis for those symbols, for
instance a tokenization from a pinned Layers snapshot.
`ConditionedRelation` checks the symbols against the relation and the
coordinate axis against the declared axis for that tape. It serializes
the topology, observation, and search limits.

Each evaluation takes a weight vector ordered by `weight_owners`.
Slots that share a parameter identity read the same element and
contribute to its gradient. `path_sum` sums the weights of accepting
paths. For a transducer, `conditional_log_prob` returns the log ratio of
the observed pair's mass to the mass of all outputs at that input.
`expected_edit_count` takes a nonnegative edit count for each original
arc and averages their total over the observed pair's paths.

To call one of these operations from QVR, install a
`ConditionedRelationRuntimeProvider` in the Python
`RuntimeConfiguration`. Bind it to a checked foreign `Compute` handler
that resumes once. For instance, a Markov relation with four weight
identities uses `Compute[Real[Fin 4], Real]` for its path sum. The QVR
program passes the weight tensor when it performs the operation.

QVR relations over enumerated character alphabets, primitive or derived,
generate checked computations with a portable `TextRelationQuery`
handler. The handler records the authored relation or recipe, the symbols
of each tape in label order, and the original identity of each field of
the weights record. At each call it reads the observations, the weights
record, and the limits record. An experiment can pass text read from
pinned data. See the [handler API][quivers.qiec.foreign.TextRelationQuery] and
the [QVR interface](../../reference/qvr/generated-computations.md#relation-queries-over-text).
A module that imports `std.data` reads and writes a tape's words as lists
of symbol names through a [`TapeSymbols`][quivers.qiec.foreign.TapeSymbols]
handler, which records the tape's alphabet, its word constructors, and the
list constructors it reads or builds.

::: quivers.qiec.relations.RelationTapeWord

::: quivers.qiec.relations.ConditionedRelation

::: quivers.qiec.relation_runtime.ConditionedRelationRuntimeProvider

## Compact backoff relation requests

A `FixedBackoffRelationRequest` scores a word against an authored
deterministic one-tape Markov or LogProb topology with explicit failure
links. The checked foreign handler name identifies the original
topology, ordered failure links and their weight identities, and the
observation. State and work limits are invocation settings. An ordinary
pair-weight request cannot bind this handler.

When a symbol has no ordinary transition, follow failure arcs without consuming it
until an ordinary transition matches. The transition weight is the ordered product of
the failure weights and the matching ordinary weight. This gives the weight of a full
deterministic expansion at the same state and symbol. An ordinary transition with
coefficient zero is still present and takes precedence over fallback.

At the end of the word, only the current state's final mark contributes. The compact
plan traverses this sequence for the observed word and keeps the original tensors,
including shared and failure-only identities.

Using the request's `handler_name`, a named QVR computation can install a
`foreign` `Compute[Unit, A]` handler with `apply resumes 1`. The request fixes
`A` as `Real` or `LogWeight`. A native invocation attaches a
`FixedRelationRuntimeProvider` and the original weight tensors.

After sparse graph validation, the budget counts visited state configurations and
ordinary symbol probes. The exhaustive alphabet expansion describes the equivalence
without entering that work.

::: quivers.qiec.relation_backoff.FixedBackoffRelationRequest

## Capped ranked relation requests

A `FixedRankedOTRelationRequest` assigns an ordered violation profile to each original
generator arc and a finite cap to each rank. For each input, the compiler retains all
accepting paths with lexicographically minimal capped profiles. The pair score sums
the retained path weights at the observed output. Parallel tied paths remain distinct,
and their weights may change while their ranked preferences stay fixed.

This score is an unnormalized pair mass. A conditional output distribution additionally
requires an output normalizer and positive finite mass.

A nonnegative cap is a part of the model. For instance, a cap of one
makes a rank binary, and a cap of zero ignores it. The competitor
tracker charges its work separately from the subsequent fixed-word
query. Its intermediate subset count can grow exponentially. Exhausted
limits raise without returning a truncated ranked result. This request
uses the finite capped ranking of the sparse calculus. [Eisner (2002)](https://www.cs.jhu.edu/~jason/papers/eisner.acl02-ot.pdf).

A named QVR computation installs the request's `foreign`
`Compute[Unit, A]` handler as with compact backoff. Its checked handler
identity includes the original typed generator, original occurrence
profiles, caps, and the observed pair. The reference provider validates
that identity and binds the original weight tensors. The Stan, BUGS and
JAGS projections name the foreign handler when refusing this provider.

::: quivers.qiec.relation_ranked.FixedRankedOTRelationRequest

## Packed contextual edit requests

A `FixedContextualEditRequest` records paired observations in batch
order, their nominal alphabets, the consecutive insertion bound,
construction limits, and a stable `AttachmentId` for the channel. Its
result is a `LogWeight` tensor with one entry per observed pair. Each
entry is the conditional log probability of the observed output and
sums over the compatible alignments. The local normalization still
includes every legal edit at each input position and insertion count.

A native `ContextualEditRuntimeProvider` binds the original channel and constructs
the packed plan once. Each score reads the complete fixed input batch, so later
optimizer steps still reach the original parameters. The request can be serialized.
Its execution attaches the original network at run time.

A named QVR computation may install the request's foreign `Compute` handler, as in the
[contextual edit example](../../examples/contextual-edit-channel.md). Stan, BUGS and
JAGS projections identify that handler in their refusal.

To use raw neural path scores, wrap the same observation in a
`FixedGlobalContextualEditRequest`. Its handler identity includes the
global objective as well as the original channel, alphabets and ordered
observation. The result has the same batch shape. The checked provider
evaluates one live binary64 scorer call and uses the all-output suffix
normalizer, with the suffix chart included in the request's limits.
See [the global edit plan](../core/morphisms.md#globally-normalized-contextual-edits)
for the arithmetic and support contract.

::: quivers.qiec.contextual_edit_runtime.FixedContextualEditRequest

::: quivers.qiec.contextual_edit_runtime.FixedGlobalContextualEditRequest

::: quivers.qiec.contextual_edit_runtime.ContextualEditRuntimeProvider

## Sparse relation composition requests

A `ComposedRelationSpec` records the two original operands of a
binary composition. Each has one input and one output tape. The
contract checks the nominal shared tape and the common scalar
algebra. The operands' parameter identities are resolved from one
runtime map, so tied weights retain their original gradient owner.

A `FixedComposedRelationRequest` scores the pair of outer words.
With lazy execution it builds only the reachable fixed-word product.
With materialized execution it builds a reusable sparse product
and can close an explicitly permitted productive component. The
three-state epsilon filter gives each compatible pair of original
paths exactly one product contribution. The selected execution
mode and its limits are part of the wire record.

The existing pair-weight provider serves a composed request for
an unbound source score. A score bound to a specific authored
primitive relation checks that declaration's topology instead.

::: quivers.qiec.relation_composition.ComposedRelationSpec

::: quivers.qiec.relation_composition.FixedComposedRelationRequest

## Checked Markov path certificates

`FixedMarkovPathCertificateRequest` adds exact rational absolute or
relative tolerances to an existing Markov pair-weight request. The
original request keeps its wire fields. The computed foreign handler
name binds the nominal topology, weight owner identities, observed
words, and canonical tolerances. A check against the same numerical
target may use a different resource budget.

The ordinary named Compute returns status, diagnostic, availability,
a detached `Real` score, `String[Fin 4, Fin 2]`, relative-bound
availability, and `Int[Fin 3]` counters. The four string rows
encode the lower endpoint, upper endpoint, absolute error bound, and
optional relative error bound in that order. Each row has the exact
hexadecimal numerator and positive denominator. These strings preserve
ratios beyond the `Int` range. A missing relative bound uses an empty
row and a false availability flag. A verified exact zero has numerator
`0x0`, denominator `0x1`, and true availability.

The counters give exact operations, the maximum charged bit bound,
and closure cells. A resource limit, divergent or undecided closure,
unsupported closure or precision, and unverified accuracy have
separate unavailable statuses. Unavailable reports carry empty rows,
false flags, and zero placeholders. Consumers check availability
before reading the scalar or evidence.

The provider reuses the compiled sparse chart and reads one current
binary64 slot snapshot per evaluation. Its returned interval concerns
that evaluated vector. The checked report carries value assurance and
has no derivative. Targets without this native foreign handler report
that missing capability.

::: quivers.qiec.relation_path_certificate.FixedMarkovPathCertificateRequest

::: quivers.qiec.relation_path_certificate.FixedMarkovPathCertificateRuntimeProvider

## Checked acyclic LogProb path certificates

`FixedLogProbPathCertificateRequest` adds an exact rational absolute
tolerance in log units to an acyclic LogProb pair-weight request. The
foreign handler identity binds the exact nominal relation and its
original parameter owners, the observed words in tape order, and the
canonical tolerance. The declared execution limits can vary while
checking the same objective. A closure limit is outside this request's
domain.

The native Compute returns status, diagnostic, score availability, a
detached `LogWeight`, three exact witness rows in `String[Fin 3, Fin 2]`,
endpoint availability, and three counters in `Int[Fin 3]`. The
witness rows give the lower and upper log endpoints and the absolute
log error bound. Each row encodes the signed numerator and positive
denominator as hexadecimal strings. A verified zero mass has score
`−∞`, absent endpoints, and error `(0x0, 0x1)`.

The counters record Decimal calls and binary64 conversions, exact
rational operations, and the maximum charged integer bit bound. A
resource limit, productive epsilon cycle, unsupported precision, or
failure to prove the requested accuracy yields its own unavailable
status. An unavailable report has false availability flags, empty
witness rows, and zero placeholders.

The provider reuses the compiled topology and evaluates the score and
witness from a single current binary64 weight vector. The certificate
covers that vector and the reported value. Gradient assurance is outside
the contract. [The core arithmetic and limits](../core/morphisms.md#certifying-numerical-accuracy-of-acyclic-logprob-path-weights)

Use the ordinary checked foreign `Compute[Unit, A]` declaration and
bind its request-specific handler to
`FixedLogProbPathCertificateRuntimeProvider` at execution. A target that
lacks the native handler reports the missing capability.

::: quivers.qiec.relation_log_path_certificate.FixedLogProbPathCertificateRequest

::: quivers.qiec.relation_log_path_certificate.FixedLogProbPathCertificateRuntimeProvider

## Checked cyclic LogProb path certificates

`FixedCyclicLogProbPathCertificateRequest` requires a LogProb pair
observation with a local closure order bound. It also declares an
aggregate closure cell limit and the arithmetic limits for exact
endpoint solves. The handler name identifies the cyclic objective,
the relation and original parameter owners, the tape-ordered words,
and the canonical absolute tolerance in log units. Execution limits
can vary for the same handler.

`FixedCyclicLogProbPathCertificateRuntimeProvider` returns the same
typed log score and exact witness fields as the acyclic provider.
The ordinary checked native computation uses a single evaluated
binary64 snapshot for its score and bounds. The value report is
detached. Targets missing the native handler report that capability.

A divergent lower-endpoint star yields `divergent_closure`. This
diagnostic concerns the local structurally productive component.
An upper star that cannot be proved finite gives `unverified_accuracy`
when its lower endpoint provides no divergence witness. The
native star may separately yield `undecided_closure` if its working
precision cannot establish a usable closure. Resource exhaustion and
unsupported dtype have separate unavailable statuses.
[The cyclic arithmetic and limits](../core/morphisms.md#certifying-numerical-accuracy-of-cyclic-logprob-path-weights)

::: quivers.qiec.relation_log_path_certificate.FixedCyclicLogProbPathCertificateRequest

::: quivers.qiec.relation_log_path_certificate.FixedCyclicLogProbPathCertificateRuntimeProvider

## Typed sparse path posteriors

A `FixedRelationPathSampleRequest` binds a fixed word tuple and a
reproducible CPU generator to the original Markov or LogProb weights.
The result is a checked `Sampleable` whose values contain the initial
state, final state, and a fixed-size vector of original arc IDs.
Trailing positions use `-1` padding. Parallel arcs remain distinct
even when their weights share one parameter.

The productive fixed-word graph must be acyclic. Before binding a
law, a reverse topological pass verifies that every structurally
accepting path fits the trace capacity, including paths whose current
weights are zero. This preserves the full support after changes to the
weights. Scoring validates each original trace and subtracts the
observed log partition from its log weight. Draws use the existing
float64 conditional suffix sampler. Multiplying the successive
choice probabilities cancels the intermediate suffix weights and
leaves the same normalized path probability.

Pass the law to a checked `Random.sample` operation or use it in
`log_prob` and `log_mass`. A trace that violates the path topology,
does not match the words, or has zero weight has log probability
negative infinity. The law reads live parameter values and scoring
differentiates on the current positive support. The reference machine
can replay a trace by site name with the same checked result type.

`FixedCyclicRelationPathSampleRequest` adds a closure-component limit
to the original typed request. A productive cyclic observation must
have a certified positive, finite path normalizer. The sampler uses
the same float64 suffix weights. At a configuration $s$, a transition
with weight $w$ to $t$ has conditional probability $w h(t)/h(s)$,
where $h$ is the total suffix weight. The accepting choice uses the
final weight divided by $h(s)$. Along a returned walk the intermediate
suffix weights cancel, giving the trace probability $W_{\pi}/Z$ under
the full posterior.

The fixed trace capacity bounds the number of arcs per attempted draw. An attempt
raises a resource error if the next choice would exceed the bound. A successful
draw records the complete walk with ordinary padding. Its `log_prob` and replay
scores are $\log W_{\pi}-\log Z$ under the full posterior.

Gradients follow the recorded trace and the finite normalizer. The discrete draw
has no pathwise derivative. Since the support of a structurally cyclic law can
contain arbitrarily long walks, finite enumeration and `log_mass` on the bounded
carrier refuse it. The original acyclic request keeps its full-capacity law and
serialized fields.

::: quivers.qiec.relation_path_law.FixedRelationPathSampleRequest

::: quivers.qiec.relation_path_law.FixedCyclicRelationPathSampleRequest

::: quivers.qiec.relation_path_law.RelationPathLaw

### Centered acyclic string log probabilities

`CenteredStringLogProbRequest` wraps either an authored fixed-input
conditional request or an authored tree word query with LogProb
weights. The [centered evaluator](../core/morphisms.md#centered-acyclic-string-likelihoods)
requires binary64 weights and acyclic productive observations. Both
likelihood sums read one evaluated vector of live original weights.
The request sets a combined occurrence limit and an exact-work limit
in addition to the original observation limits.

An ordinary QVR foreign `Compute` declaration uses the checked handler
name from the request. The name records the exact original relation and
ordered words, or the original graph, variable, and word. Execution
returns the differentiable log probability and a four-element Int
tensor of productive states, occurrences, weight slots, and dyadic
work. Other policy bounds can reuse the same declaration. Stan, BUGS,
and JAGS report the named native capability as unavailable.

::: quivers.qiec.centered_string_runtime.CenteredStringLogProbRequest

::: quivers.qiec.centered_string_runtime.CenteredStringLogProbRuntimeProvider

#### Checked centered log-ratio certificates

`CenteredStringLogProbCertificateRequest` wraps the ordinary centered
conditional or tree request with a rational absolute log tolerance
and bounded verification settings. Its separate foreign handler
identity includes the exact original centered objective and the
tolerance. The provider reads one original weight snapshot for both
the nominal packed score and the directed proof.

The value certificate returns a detached score, two rational log endpoints, a rational
absolute error bound, and the Decimal and exact-arithmetic work. For a certified
log-zero numerator it returns a log-zero score with absent endpoints and zero error.
The certificate applies to the original dyadic inputs and accounts for rounding
the reduced factors.

A refusal identifies insufficient accuracy, an undefined denominator, numerical range
failure, unsupported closure or precision, or resource exhaustion. It returns neither
score nor witness. The ordinary centered score and its live derivative remain available
through their own request and handler.

::: quivers.qiec.centered_string_certificate.CenteredStringLogProbCertificateRequest

::: quivers.qiec.centered_string_certificate.CenteredStringLogProbCertificateRuntimeProvider

#### Checked centered cyclic string log ratios

`CenteredCyclicStringLogProbCertificateRequest` wraps a checked
fixed-input LogProb conditional observation with a local closure order
limit. It adds a shared closure-cell cap and the two centered proof
budgets. The distinct handler keeps the original relation, words and
absolute log tolerance. The centered certificate provider returns the
same value-only rational endpoint report shape. Proven divergence,
unverified upper-star finiteness, and an unavailable numerical star
have distinct statuses. The cyclic centered contract is available for
fixed-input conditionals. Tree-centered certificates use the acyclic
request.

::: quivers.qiec.centered_string_certificate.CenteredCyclicStringLogProbCertificateRequest

### A tail outcome for capped cyclic paths

`FixedCappedCyclicRelationPathSampleRequest` specifies a different
checked law on the same original paths. At capacity $K$ it retains
each accepting walk of at most $K$ traversals and maps every longer
walk to one Tail outcome. The tagged element type is
`(Bool * Int * Int * Int[Fin K])`. A false tag carries a complete
original trace with trailing `-1` padding. A true tag carries `-1` in
both state fields and every arc position. This distinguishes a
genuine empty trace at capacity zero. Noncanonical typed records have
zero probability.

Write $\alpha_j(s)$ for the mass of prefixes that start at an
initial mark, take exactly $j$ original arcs, and arrive at observation
state $s$. Write $h(s)$ for its total accepting suffix mass and $Z$
for the original fixed-word normalizer. Each longer accepting walk
has exactly one prefix of length $K+1$. Thus

$$
P(\mathrm{Tail})=\frac{\sum_s \alpha_{K+1}(s)h(s)}{Z}.
$$

The prefix pass ignores stop choices and preserves parallel arc
multiplicity. The suffix includes all accepting stops and longer
continuations, using the same convergence-checked local stars as the
ordinary path law. A retained trace has its original mass divided by
$Z$. These outcomes partition the full posterior, so `log_mass` gives
zero after checking the live $Z$. Evaluation computes Tail from the
positive terms of its own sum. This preserves a finite log tail
even when its probability is below the linear float64 range.

For a draw, the sampler uses float64 suffix conditionals. After $K$
traversals, stopping returns the retained trace and continuing returns
Tail, with no further random choices. The checked Random and replay
handlers use the same tagged value type. Probability and normalization
statements describe the mathematical pushforward. Computed scores,
their gradients, and random choice probabilities use float64
arithmetic. Scores differentiate the fixed outcome through the live
weights, suffix closure, and normalizer on positive support.
The checked law supports `log_prob` and `log_mass` directly, and the
implicit support is unavailable to the finite enumeration handler.

For $V$ active states and $E$ active original arc occurrences, the
packed prefix map has $O(V+E)$ stored entries and reuses its incoming
groups across all $K+1$ layers. The work cap uses the conservative
count $(K+1)(3E+2V)+|I|+2V$, including padded reductions and initial
and final work for $|I|$ initial states. The depth grid has $(K+2)V$
state cells, bounded by `max_prefix_cells`. Without autograd the
prefix sweep needs $O(V+E)$ live tensor entries. Backward through it
may retain $O((K+1)(V+E))$ entries, with the suffix chart and its held
closure tensors accounted for separately. Observation, order,
aggregate closure cells, and prefix limits are checked before a draw.
The existing untagged path request retains its bounded-attempt
execution contract.

::: quivers.qiec.relation_capped_path_law.FixedCappedCyclicRelationPathSampleRequest

::: quivers.qiec.relation_capped_path_law.CappedRelationPathLaw

## Checked deterministic path ranking

`FixedRelationPathRankRequest` ranks up to $k$ positive complete paths
at a fixed word tuple. Choose $k=1$ for the deterministic best path.
The native result contains an `Int` valid-row count, a $k\times2$ matrix
of original boundary states, a $k\times C$ matrix of ordered original
arc occurrence IDs, and $k$ original-algebra path weights. LogProb
uses `LogWeight`, and Markov uses `Real`. Absent rows have both states
set to `-1` and semiring-zero weight. An empty accepting path has
real boundary states and no arc IDs. All unused arc positions use `-1`.

Rows follow the order of
[`FixedStringQuery.k_best_paths`][quivers.core.relations.FixedStringQuery.k_best_paths]: a larger
exact weight first; among equal weights, fewer weight-slot reads, then
fewer reads of lower slots, slot by slot, then fewer arcs, then the
earlier initial mark and arc occurrence IDs. Score derivatives hold
the selected occurrence sequence fixed, including at a tie.

The checked provider constructs the sparse observation once and reads
the original weights for each invocation. `max_states` and `max_work`
bound observation construction. With $Q$ active states, at most $k$
prefixes reach each state, so the retained prefixes have a bound of
$k(Q+1)$, checked against `max_rank_entries`. The `max_rank_work`
allowance adds the number of original weight slots to the
[`ranking_work`][quivers.core.relations.ranking.ranking_work] bound of the ranked graph, whose start state precedes
the initial marks. Let $w$ count a state's ways on: its productive
arcs and its final weight. Finding the best suffixes and sorting the
ways on costs $w(s+\lceil\log_2(w+1)\rceil)$ at a state, where $s$ is
one outside a cycle and $|C|+2$ in a strongly connected component $C$
with an internal arc. The search takes queue entries only for the
first $k$ paths, one per arc and one for the final weight: at most
$k(L+1)$ when no accepting path has more than $L$ arcs, and in any
graph at most the start's $w$ plus $k$ times the other states' $w$.
Rank arithmetic uses exact binary rationals, whose bit costs depend on
the weights and lengths.

The output occupies $1+k(C+3)$ cells. The provider checks `max_result_cells` before
compilation and raises a resource error if a selected path exceeds $C$. A cyclic
observation is ranked like an acyclic one; if a cycle weighs more than one, every
path is outweighed by a longer one, and evaluation fails.

The reserved foreign Compute name fixes the original nominal topology, word tuple, and
result dimensions. A target must implement the native capability to emit the computation.

::: quivers.qiec.relation_path_rank.FixedRelationPathRankRequest

::: quivers.qiec.relation_path_rank.FixedRelationPathRankRuntimeProvider

## Checked sparse relation transformations

A `UnaryRelationTransformSpec` stores the original typed topology,
parameter identities, and one supported operation. Projection sums
over erased tapes. Conditioning fixes one tape word. Inversion
exchanges the input and output groups, trim retains only structurally
productive records, and closure permits all finite repetitions.

The `auto_intersect` recipe constrains two distinct positions with the
same nominal tape type to emit equal words, retaining both tapes in
their original positions. It uses the checked signed-delay construction.
Every accepted source path contributes once with its original weights.
A cascade may project away either or both constrained tapes afterward.
The compiler charges signed-cycle relaxations and residual product arc
visits to `max_work`, after the linear structural trim. Productive paths
with opposite-sign cycles fail the applicability check. The budget
applies to the exact transformation and carries no approximation claim.
In ordinary QVR, write `relation synced = auto_intersect(original, 0, 1)`.
A typed score binding can use that recipe directly or use a
cascade that projects away the synchronized tapes. The score owner
includes the authored tape positions and operand identity.

A `BinaryRelationTransformSpec` keeps both original operands in order.
Union adds their weights. Concatenation sums over the possible splits
of each observed word. A join synchronizes one common typed tape and
can retain it once or sum over it. Intersection is the shared-tape
case for two languages. These products use the bounded epsilon filter
to count each compatible pair of paths once.

A `FixedTransformedRelationRequest` provides the retained word tuple
and explicit query limits. Conditioning also uses those limits for
its intermediate topology. A binary sparse product uses the same
limits for its own construction. The reference provider builds and reuses
the transformed topology and query. Each evaluation reads the
original live parameters. A productive cycle needs a declared
closure bound up to the limit supported by the scalar algebra.

This request supports a linear Compute pair weight, including an
typed QVR binding that calls `pair_weight()`. Native targets identify
the foreign handler as a required runtime capability.

::: quivers.qiec.relation_transforms.UnaryRelationTransformSpec

::: quivers.qiec.relation_transforms.BinaryRelationTransformSpec

A `RelationCascadeSpec` extends this recipe to a dependency-ordered
table of named declarations. A reference to an earlier step can occur
in either operand position or in both. Sharing construction and weight
reads preserves the path multiplicity of each operation. Cycles between
declarations, ill-typed layouts, and unused steps are refused before
binding. The provider evaluates the table in order and keeps a fresh
weight snapshot for each call, so parameter mutations and gradients use
the original owners.

In a cascade, `max_states` limits the state count of each intermediate
topology. `max_work` limits the number of distinct steps, the number of
retained topology records at each step, and the native sparse construction
work at each conditioned or product step. The storage count includes tapes,
arcs, per-tape labels, initial and final marks, and weight slots.
Linear operations that expand the topology check their output size
before allocation. Native sparse products can temporarily produce
labels for up to the allowed arcs at the inferred tape width before
checking the retained record count. The final fixed observation and
any productive component closure have their own query limits.
For $s$ steps and limits $S$ and $W$, the retained intermediate tables
have at most $sS$ states and $sW$ records. Each evaluation reads each
distinct weight source once. Both references to a shared operand still
contribute to the enclosing operation's path sum and gradient.

::: quivers.qiec.relation_cascades.RelationCascadeStep

::: quivers.qiec.relation_cascades.RelationCascadeSpec

::: quivers.qiec.relation_transforms.FixedTransformedRelationRequest

## Checked log feature moments

A `FixedRelationFeatureObservation` records fixed words, the original
typed relation, a positive feature extent $d$, and optional boundary
features. Each table has one row per original occurrence and $d$
columns. Entries contain finite log increments or `None` for log zero.
The codec preserves `None` as JSON null. The provider restores it as
negative infinity on the original weight dtype and device.

The observation's `handler_name` identifies its exact topology, words,
and ordered features. A checked foreign handler at that name declares
`Compute[Unit, LogWeight[Fin d+1]]`. Its result places the log
total first and the unnormalized log moments in feature order. Use
`FixedRelationRuntimeProvider` with the request and its `handler_name`
to attach the evaluator. The provider reads the original parameter
objects each time the handler runs. An observation with no accepting
mass returns log zero in every position.

`FixedRelationFeatureMomentRequest` sets independent state, examined-arc,
and feature-cell limits. The feature-cell count is $(d+1)(N+V+E)$,
where $N$ counts original arc and boundary occurrences, and $V$ and $E$
count productive states and arcs in the observation. Budget changes keep
the observation's handler name. A productive epsilon cycle requires a
different carrier capability. Native targets that require foreign calls
to be discharged report the observation's handler as the obstacle.

::: quivers.qiec.relation_feature_moments.FixedRelationFeatureObservation

::: quivers.qiec.relation_feature_moments.FixedRelationFeatureMomentRequest

`FixedCyclicRelationFeatureMomentRequest` adds an explicit per-component
closure order to the same observation and chart budgets. It uses the
same handler identity and returns the same unnormalized log-space
observable. Its marked-occurrence calculation combines certified scalar
prefix and suffix closures, including repeated visits. The component
order includes auxiliary states needed to preserve parallel occurrences.
Insufficient order, divergence, and an uncertifiable closure are reported
by the scalar evaluator.

::: quivers.qiec.relation_feature_moments.FixedCyclicRelationFeatureMomentRequest

`FixedComposedArcFeatureMomentRequest` works with a materialized composition and one
log feature row per original operand arc. Each product arc preserves its source operand
and occurrence ID even if two arcs share a weight. The epsilon filter contributes one
accepting product path per compatible original path pair.

A matched step includes both primitive factors. Their feature rows therefore enter the
moment even if composition erases the shared word. Boundary marks still contribute
weights, and only operand arcs receive increments.

The feature-cell count is the feature extent plus one, times the sum of
operand arc rows, materialized state, arc and boundary records, and
active observation states and arcs. Limits on the product and any
productive scalar closure also apply. The handler binds the ordered
operands, outer observation, and original feature rows. Its result is
the log total followed by unnormalized log feature moments.

::: quivers.qiec.relation_feature_moments.FixedComposedArcFeatureMomentRequest

## String factor graphs

`StringFactorGraphSpec` records the nominal alphabet and optional
observation of each variable, the sparse relations by name, and the
ordered variable scope of each factor occurrence. A factor's scope must
match the corresponding relation's tape order and types. Bind the record
to a single parameter store to share a relation across repeated factor
occurrences and to share stable weight identities across distinct relations.
An entry can hold a primitive topology or a named `RelationCascadeSpec`.
The graph checks each factor against the resulting cascade tape layout.
It constructs each referenced derived relation once and shares that
machine across all occurrences of its name. Tree, pruned, MAP, and EP
requests use their state and work bounds for each cascade intermediate.
Direct graph binding requires both limits when a used factor is derived.

::: quivers.qiec.string_graphs.StringFactorGraphSpec

`TreeStringGraphRequest` stores a partition or a normalized word
query with explicit construction limits. The checked handler includes
the operation in its stable identity. A runtime provider compiles the
query once and uses the live graph parameters on every invocation.

::: quivers.qiec.string_graphs.TreeStringGraphRequest

::: quivers.qiec.string_graph_runtime.tree_string_graph_handler

::: quivers.qiec.string_graph_runtime.TreeStringGraphRuntimeProvider

QVR can name these queries as ordinary scalar computations.

<!-- compile: qiec -->
```qvr
define log_evidence : LogWeight = tree_partition()
define reading : LogWeight = tree_log_prob()
```

Bind each declaration with `TreeStringGraphRuntimeProvider.for_score`.
A partition uses `Real` for a Markov graph or `LogWeight` for a LogProb
graph. A word query has type `LogWeight` and sums out the other
variables before normalizing. Attachments serve these computations on
the checked reference machine, with foreign-handler diagnostics for
targets that cannot lower them.

### Checked pruned string beliefs

`PrunedStringGraphRequest` uses that same graph with a
`PrunedStringBPConfig` and selects one variable to report. The output
coordinates are the variable's declared candidate words in order. An
observed variable has one coordinate for its fixed word. The checked
`pruned_string_graph_handler` binds the graph, the ordered candidate pools,
and the variable. The same handler can run with a different beam,
damping schedule, or resource limits. The provider retains the compiled
factor queries and reads the original weights on every invocation.

An ordinary QVR computation can declare a foreign `Compute[Unit, A]`
handler using `request.handler_name` and the closed report type `A`,
with `apply resumes 1`. The provider checks the digest of the original
graph, ordered supports, and selected variable, together with the full
typed Compute declaration. Programmatically created checked handlers
continue to use `pruned_string_graph_handler`.

The foreign computation returns a checked product with these fields
in order.

1. Status and diagnostic text. Status is `converged`, `limit` for exhausted
   sweeps, `empty_support` for a support conflict, or `resource_limit` for
   a factor table or observation construction limit.
2. Completed sweep count, message residual, and a Boolean truncation flag.
   The residual is $-1$ when undefined.
3. The selected variable's log belief tensor. An unavailable belief has
   log zero in every coordinate.
4. A Boolean indicating whether a complete proposal table is available,
   and the table's log masses. Each row gives full, retained, and omitted
   mass before renormalization. Rows follow the original factor and tape
   order. Unavailable rows contain log zero.

Convergence concerns the pruned update. The belief remains an approximation
over the declared finite pool. Native targets that require foreign calls
to be discharged report the checked pruned handler as an obstacle.

::: quivers.qiec.pruned_string_graph_runtime.PrunedStringGraphRequest

::: quivers.qiec.pruned_string_graph_runtime.PrunedStringGraphRuntimeProvider

### Checked true marginal error for pruned string beliefs

`CertifiedPrunedStringGraphRequest` takes an existing pruned graph
request and an exact rational total variation goal in $[0,1]$.
The foreign name binds the graph, ordered candidate axes, requested
variable, beam, sweep policy, damping, and accuracy goal. The proof
resource limits can tighten under the same declaration.

The verifier uses the same live binary64 Markov slot snapshot as the
pruned schedule. On an admitted finite model it compares the exact
normalization of the selected returned log row with the true marginal
on that variable's effective finite support. The
[core verifier](../core/morphisms.md#certified-marginal-error-on-a-bounded-markov-restriction)
derives the bound from positive acyclic factor weights and bounded
singleton Gibbs comparison. The derivative of the returned log
row follows its executed pruned updates.

The report starts with the certificate status, diagnostic, and a
Boolean for availability of the original pruned report. The fourth
through eleventh fields give that report in its original order,
including the executed sweep status, truncation flag, log
probabilities, and proposal masses. The last fields are `String[Fin 2, Fin 2]` and
`Int[Fin 5]`. The two witness rows give the selected
marginal's total variation bound and the maximum conditional
influence row sum. Each row contains its hexadecimal numerator
and denominator as strings. The five counters give conditional
cells, compared boundary pairs, exact arithmetic work, the largest
unreduced intermediate bit charge, and directed Decimal work.
Exact arithmetic includes the comparison with the requested goal.

`certified` means the verified bound meets the requested goal.
`tolerance_unmet` still returns the original pruned report and a
valid upper bound, above the requested goal. A schedule can return
`limit` and meet the independent accuracy goal. Graph support or
contraction failure, unavailable schedule beliefs, unsupported
algebra or closure or precision, and resource limits report their
own conditions. Unavailable reports have an absent pruned report,
empty witness strings, and zero counters. A target without the
foreign handler reports the native capability requirement.

::: quivers.qiec.pruned_belief_certificate.CertifiedPrunedStringGraphRequest

::: quivers.qiec.pruned_belief_certificate.CertifiedPrunedStringGraphRuntimeProvider

::: quivers.qiec.pruned_string_graph_runtime.pruned_string_graph_handler

## String solver configurations

Encode a `StringFactorGraphSpec` and its solver settings separately. A
`JointAlignmentMapConfig` reconstructs the exact acyclic local decoder
with the saved iteration, feature, state, and work limits. Its rational
step is stored as two integers. Local maximization adds the original path
scores, including boundary marks. The dual bound applies to the best
joint alignment and words, and a certificate requires agreement on the
complete words. An iteration limit may return a feasible assignment and
bound without a certificate. The solver verifies original trace scores,
local optima, and cancellation of the saved feature multipliers before
returning a certified interval. General joint string MAP can be undecidable
for cyclic multi-tape factors, as the reduction from Post's correspondence
problem shows. See §2.5 of [Peng, Cotterell, and Eisner (2015)](https://aclanthology.org/D15-1108/).

The local `max_work` is a cap per forward decoder and per verification
scan. Each independently verified local witness requires two scans
of the same candidate arc set, at most twice `max_work`, and a separate
check of its original trace. The result reports these counts separately.

The default `step_ratio=(p, q)` uses a harmonic step of $p/(qt)$ at
iteration $t$. An explicit `step_ratio=("constant", p, q)` uses $p/q$
at each update. For each feature, every copy subtracts its count from
the mean count and multiplies by the same rational step. The increments
sum to zero, so both schedules preserve the dual bound. The independent
certificate verifies the local optima and the complete-word agreement
under the actual final multipliers.

`JointAlignmentMapGapConfig` pairs the ordinary solver settings with
one or both rational gap targets. The executor checks them against the
feasible score and dual bound computed from the original live model.
An unsupported relative guarantee or a missing feasible assignment
cannot satisfy the target. A `gap` stop reports that the objective
bound was established. The `optimal` status and agreement certificate
retain their stricter condition. The original settings record keeps
its wire representation.

`JointAlignmentMapFeatureBudgetConfig` wraps the ordinary or gap policy
with limits on cumulative feature work and peak charged feature cells.
The work includes ranked windows, active-prefix probes, direct update
counts, and independent witness counts. The cells measure feature
workspace, including retained symbols. Local graph limits still apply
separately. The two limits use the existing host meter for singleton
and grouped MAP. If that meter refuses an operation, native execution
returns `resource_limit` with absent assignment and certificate evidence.
The optional limits travel under an additive QIEC wire tag. The previous
solver and request records retain their bytes and handler names.

`JointAlignmentMapDecomposition` gives a portable alignment search policy a partition
of the factor occurrences into singletons and pairs. A pair shares exactly one tape
variable and has explicit product limits. Both solvers read the same authored graph.

The grouped certificate follows partition order. When a feasible path expands from
that certificate or a lower-bound witness, it follows original factor order and
preserves the original boundary and arc identities.

A `RegularStringEPConfig` uses the same factor declaration for approximate
sum-product. Its settings record finite regular reference languages,
ordered candidate n-grams, penalty, synchronous scheduling limits, and
projection tolerances. Reference weights enter the model for this run.
A reference that gives unit weight to each supported word only restricts
support. The result distinguishes local projection failure from an outer
sweep limit. Relation resource failures are reported by the underlying
operation. Message stabilization alone does not certify exact marginals.

`RegularStringEPPolicy` wraps the existing configuration with a choice
of fixed-Lipschitz or adaptive-backtracking steps and optional finite
initial sites. Each site identifies its factor occurrence, variable, and
ordered candidate features. A different nominal tape or reordered site
refuses before building the graph. The default initializes unit sites.
The detached gradient policy refuses requests for finite-unrolled and
converged-solution derivatives. A request for a certified global
posterior error also refuses. The existing config and request retain
their wire bytes.

Both solvers bind the original weight identities at invocation. The wire
records carry neither a previous fitted belief nor an optimum certificate.

A `PrunedStringBPConfig` records ordered finite word supports, a
positive beam width, damping, and construction and sweep limits. Bind
it to the same graph specification used for exact tree inference. The
executor derives convergence, support failures, and the pre-normalization
message masses from the live weights. These observations belong to the
returned approximate result.

::: quivers.qiec.string_solvers.JointAlignmentMapConfig

::: quivers.qiec.string_solvers.JointAlignmentMapGapConfig

::: quivers.qiec.string_solvers.JointAlignmentMapFeatureBudgetConfig

::: quivers.qiec.string_solvers.JointAlignmentMapDecomposition

## Checked native joint alignment MAP

`JointAlignmentMapRequest` combines a checked string factor graph
with a portable singleton exact-local solver and optional gap or feature
limits. Compile the ordinary QVR graph to get its specification.
Declare a total foreign `Compute[Unit, A]` handler using the request's
handler name and result carrier, then bind a
`JointAlignmentMapRuntimeProvider` to the original live scalar owners.
The handler identity binds the ordered graph, nominal tapes and
observations, parameter identities, complete solver record, and
word capacity. The solver reads the current weights on each
invocation.

For $V$ declared variables and word capacity $K$, the report follows
this order.

| Field | QVR carrier |
| --- | --- |
| Search status and diagnostic | `String * String` |
| Feasible assignment availability | `Bool` |
| Word tokens in variable declaration order | `Int[Fin V, Fin K]` |
| Word lengths in the same order | `Int[Fin V]` |
| Feasible score, dual upper bound, absolute gap, relative gap | `String[Fin 4, Fin 2]` |
| Agreement certificate and attained gap target | `Bool * Bool` |
| Iterations, peak local states, local arc examinations, peak verification states, verification arc examinations | `Int[Fin 5]` |

Words use `-1` suffix padding. An available empty word has length
zero. An absent assignment uses length `-1` and a false availability
flag. A run without a feasible assignment may still report an exact
dual upper bound.

Each available rational has its signed hexadecimal numerator and
positive denominator. Their exact integers can exceed both the
floating-point mantissa and the QVR `Int` range. An unavailable
ratio has two empty strings. A request admits $V(K+1)$ assignment
cells before any output allocation. Each report checks the actual
word lengths, symbol and count ranges, and total integer bit
count before formatting ratios or packing observed words. A
`report_limit` returns absent evidence when the encoding cannot
represent the result. A solver state or work limit returns
`resource_limit`.

An agreement certificate flag means the solver independently
verified the original local trace scores and the exact local optima
under the cancelling multipliers. The `optimal` status requires
whole-word agreement. A verified absolute or relative gap may yield
`gap` and an attained target with the agreement flag false. The
result concerns the discrete optimization of the evaluated parameter
snapshot, with no optimizer derivative. Native targets requiring
foreign calls to be discharged report the exact missing handler.

::: quivers.qiec.alignment_map_runtime.JointAlignmentMapRequest

::: quivers.qiec.alignment_map_runtime.JointAlignmentMapRuntimeProvider

### Checked paired alignment MAP

`PairedAlignmentMapRequest` binds the same authored graph to its
portable `JointAlignmentMapDecomposition`. The checked foreign
identity includes the ordered factor groups, all exact solver
settings, and both output capacities. Each pair shares exactly one
nominal tape variable. The portable solver verifies its exact
local witnesses and expands its feasible paths into original
occurrences before the runtime formats the evidence.

The first nine fields are the ordinary MAP report. Four more fields
describe the paired run. Let $F$ be the original factor count, $P$
the allocated original arc positions per trace, and $G$ the
number of groups.

| Field | QVR carrier |
| --- | --- |
| Original start state, final state, and length per factor | `Int[Fin F, Fin 3]` |
| Original ordered arc occurrence IDs with `-1` padding | `Int[Fin F, Fin P]` |
| Exact original trace scores as signed hexadecimal rational pairs | `String[Fin F, Fin 2]` |
| Actual product states and arcs per group | `Int[Fin G, Fin 2]` |

Trace rows follow original factor order. Each trace's word tuple is
given by the common assignment at that factor's ordered variable
scope. A feasible limit or gap result can include these traces.
A genuine empty trace retains its two boundaries and length zero.
Absent traces use `-1` integer fields and empty rational pairs.
Group rows follow the declared decomposition order, with
`(-1, -1)` for singleton groups. Product sizes can be available
on a completed solve with no feasible assignment.

The assignment and length arrays preflight $V(K+1)$ cells as above.
The extra integer arrays preflight $F(P+3)+2G$ cells. The runtime
checks ordinal ranges, actual lengths, and the declared score bit
limits before encoding the report. A representational limit
returns absent evidence and the available measured search counts.
The solver's own pair construction and decoder budgets have a
`resource_limit` outcome. The common certification flags retain
their exact local and objective-gap meanings. A checked target
without the paired handler reports that missing capability.

::: quivers.qiec.paired_alignment_map_runtime.PairedAlignmentMapRequest

::: quivers.qiec.paired_alignment_map_runtime.PairedAlignmentMapRuntimeProvider

::: quivers.qiec.string_solvers.RegularStringEPConfig

::: quivers.qiec.string_solvers.RegularStringEPPolicy

::: quivers.qiec.string_solvers.PrunedStringBPConfig

## Checked regular belief queries

`RegularStringEPRequest` selects one variable and an ordered list of words
in a checked graph. The graph, nominal reference tapes, candidate n-grams,
variable, and word order determine the foreign handler name. The same
declaration can run with different schedules, penalties, and resource limits.
An optional `RegularStringEPPolicy` must wrap the request's exact
configuration. The provider derives the immutable handler name and report
type once at construction, then binds live weights on each invocation.

The result carries the solver status and diagnostic, accepted sweeps, a
Boolean and a value for the measured residual, a Boolean and an ordered
tensor of available log probabilities, and the number of local projections
attempted on the last sweep. A failed local projection retains the belief
from the last accepted update. A resource limit records why the query
could not complete and marks the belief unavailable. An observed log-zero
normalizer for a belief, cavity, or tilt produces `zero_mass` and also
marks the belief unavailable. This status describes the evaluated
normalizer at the runtime precision. It carries no global support or
posterior certificate. An available belief assigns log zero to individual
words outside its support.

The solver snapshots the original weights on each invocation. The report
does not differentiate through the projection or certify a global posterior
error. Scoring $k$ probes adds $k$ bounded word queries to the work of the
regular EP schedule. The request does not enumerate the reference language.

<!-- python: run -->
```python
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ParameterId, RegularStringEPConfig, RegularStringEPRequest,
    RegularStringEPRuntimeProvider, RuntimeConfiguration, run_named,
)

source = """
object Letter : FinSet 2

relation alternatives [algebra=logprob, states=2]
    output Letter
    initial 0 [weight=unit_weight]
    arc 0 -> 1 [labels=(0), weight=unit_weight]
    arc 0 -> 1 [labels=(1), weight=unit_weight]
    final 1 [weight=unit_weight]

string_graph vocabulary
    variable word : Letter
    factor alternatives(word)
"""
compiler = Compiler(parse(source), module_name="regular-belief")
request = RegularStringEPRequest(
    graph=compiler.string_graph_specs["vocabulary"],
    config=RegularStringEPConfig(
        bases=(("word", compiler.relation_specs["alternatives"]),),
        features=(("word", ((1,),)),),
        penalty=0.0, max_sweeps=2, max_states=128, max_work=256,
    ),
    variable="word", words=((1,), ()),
)
handler = request.handler_name
report = "(String * String * Int * Bool * Real * Bool * LogWeight[Fin 2] * Int)"
source += f"""
instance estimate : Compute[Unit, {report}]
handler {handler} for Compute[Unit, {report}] : {report} -> {report} [coverage=total, forwards=none, implementation=foreign]
    apply resumes 1

define belief : {report} !{{}} =
    handle estimate with {handler} in
        let result <- perform estimate.apply(unit)
        return result
"""
module = Compiler(parse(source), module_name="regular-belief").qiec_module
assert module is not None
owner = ParameterId.derive(module.module, "relation_weights", "unit_weight")
provider = RegularStringEPRuntimeProvider(request, {owner: torch.zeros((), dtype=torch.float64)})
runtime = RuntimeConfiguration(providers=(provider,))
status, _, _, _, _, available, scores, _ = run_named(module, "belief", runtime=runtime).value
assert status == "converged" and available.item()
torch.testing.assert_close(scores.exp(), torch.tensor([0.5, 0.0], dtype=torch.float64))
```

::: quivers.qiec.regular_ep_runtime.RegularStringEPRequest

::: quivers.qiec.regular_ep_runtime.RegularStringEPRuntimeProvider

The regular report's final integer counts local fit attempts in the
final pass. The Python result separately records moment evaluations
across all attempted sweeps. A `RegularStringEPRuntimeProvider` can set
`max_moment_evaluations` for each invocation and
`max_prefix_group_cells` for each penalized local fit. The first cap
counts target, base and trial moments throughout the schedule. The
second bounds the stored feature memberships in the prefix groups.
Exhaustion yields a `resource_limit` report with unavailable scores and
a reason naming the cap. These runtime settings use the existing
checked handler and portable request format.

For a `RegularStringEPPolicy` with `projection_optimizer="fixed_lipschitz"`,
`projection_frontiers` can select the initial feature subset for each
listed variable. The subsets follow their declared candidate order and
can be empty. Each staged fit checks its residual over the full
dictionary. The native report continues to describe the existing
detached regular EP schedule.

## Checked finite-unrolled string EP

`FiniteStringEPRequest` gives an authored string graph an explicit
finite word support on each variable and a fixed number of accepted
synchronous sweeps. The provider reuses the finite-support EP solver
with an unpenalized unigram family and float64 weights. The full tilt
must have positive probability at every declared support word in the
working precision. Each observed-pair factor query requires an acyclic
productive path graph. Observed variables restrict their support to
the observed word.

`HigherOrderFiniteStringEPRequest` pairs the same finite schedule with
all contiguous n-gram orders through a declared maximum of at least two.
It uses the same report type. Its handler name binds the maximum order
as well as the underlying schedule identity. Warm sites use the exact
affine basis for that order on the effective support.

Each call evaluates the original live factor tables. The provider reuses
the table topology and affine bases. The finite solver
forms normalized cavities, fits an inclusive-KL unigram projection by
Newton steps, and divides the fitted marginal by the cavity to get its
site message. Damping interpolates old and proposed log sites. An
optional warm initialization gives finite coefficients in exact factor,
variable, and affine-basis order. These are initial sites for the
requested computation.

The checked handler identity binds the graph, ordered supports and
probes, warm sites, sweep count, damping, and local optimizer settings.
The graph and feature resource caps can tighten for the same finite
program. A successful report has status `completed`, its accepted
sweep count, the final undamped residual, a score-availability flag,
the ordered log probabilities, and `Int[Fin 3]`. The three
cumulative counts cover local fit attempts, accepted Newton steps,
and line-search trials, including the final diagnostic pass. An
ordered probe off the declared support has log weight negative
infinity. A local fit failure makes the requested report unavailable
and records its accepted sweep count and work through the failure.
Graph and feature exhaustion and unsupported closure have their own
statuses.

Autodiff follows the executed finite program, including the accepted
Newton and damping updates. Stopping and trial selection are discrete
tests in working precision. The derivative applies along the branch
selected by those tests. A branch with zero accepted local iterations
can give a constant score with respect to its factor. Completion
reports the requested number of sweeps. Converged-solution,
fixed-point, and certified global error guarantees are outside this
report's domain. A target that lacks the native handler reports that
capability boundary.

Even an exact zero residual can leave the regular EP [fixed point](https://en.wikipedia.org/wiki/Fixed_point_(mathematics))
underdetermined. Consider two binary variables connected by two equality
factors, with positive reference weights and a unigram feature that
distinguishes the two values. Each unpenalized projection then represents
its tilted marginal exactly. In log odds, each proposed factor message
copies the cavity message across its factor. The simultaneous update
permutes the four site log odds, and any common log odds is a fixed
point with a different belief. Thus removing additive log scales still
leaves an eigenvalue of one in the update Jacobian. An arbitrarily small
log bias on one equality factor's `(0, 0)` entry adds a nonzero increment
around a copy cycle, so that cycle has no finite fixed point. A site
residual cannot certify a differentiable isolated root in this setting.

### Work and storage bounds

Table construction charges cumulative entries, visited states, and
candidate arcs over the explicit factor supports. Derived factor
construction applies the state and work bounds per transform. For a
variable with $N$ supported words, $D$ distinct unigrams and affine
rank $r\leq\min(N-1,D)$, the feature cap charges $ND$ cells after
any observation restriction. Unigram counting scans the word tokens,
the exact affine-basis selection uses $O(DN(1+r))$ rational operations
on the count matrix, and the fit stores $O(Nr+r^2+N)$ tensor entries
per step, apart from the existing factor table and cavity tensors.

For higher orders, $D$ counts distinct n-grams through the declared
order. A separate `max_ngram_work` cap charges twice the total token
length of the contiguous windows, for preflight and family construction.
For a word of length $L$ and effective order $K$, this charge is
$2\sum_{n=1}^{K} n(L-n+1)$. The cap also charges the total token
length of the nonempty prefixes of each distinct feature. Both charges
are summed over effective variable supports. The window charge is
checked before slicing the words for a variable. Feature cells and
prefix charges are checked as distinct features are encountered,
before building the factor tables or affine basis. Sorting the
feature and prefix keys has a separate comparison cost of
$O(K(D\log(D+1)+U\log(U+1)))$, where $U$ is the number of distinct
prefixes. The report's three counters retain their local optimization
meaning.

A fit forms its dense local covariance in $O(Nr^2)$ work and solves
the Newton system in $O(r^3)$ work. Each line-search trial costs
$O(N(r+1))$. Factor-to-variable messages reduce the declared dense
factor table once per outgoing axis. If the graph has $A$ factor-argument
sites, $S$ fixed sweeps admit at most $(S+1)A$ local fits. The final
pass checks updates at the returned state. With $P$ accepted-step
slots and $B$ backtracks allowed per step, there are at most
$(S+1)AP$ accepted updates and $(S+1)AP(B+1)$ trials. Backward retains
the accepted finite trajectory and factor-table evaluation. The
domain and these limits bound tensor sizes and operation counts
separately from backend memory use and rational integer bit cost.

#### Measured finite trajectory

Run `python -m tools.benchmark_finite_ep_trajectory --repeats 5`
from the repository root. The tool calls the checked native EP provider
on a unary factor over all $N=2^n$ binary words of length $n$. Each
position has two parallel arcs for zero and one for one. The two zero
arcs share a live log weight $w$. The arc for one has unit weight.
An observed word with $k$ zeros admits $n+k$ arcs. The labeled index
visits precisely those candidates, giving $N(n+1)$ visited states
and $3nN/2$ candidate and retained arcs across the factor table.

The cavity is uniform in this single-site graph. The exact tilted
probability of zero at any position is $p=2e^w/(1+2e^w)$. The unigram
feature matrix has $2N$ entries and affine rank one, with variance
$n/4$ at the uniform starting point. A full Newton step gives the
coefficient $a=4(p-1/2)$. On $0.57<p<0.61$, the initial residual
exceeds the tolerance $0.002n$. The objective curvature along the step
is $n\log\cosh(a/2)\leq na^2/8$, within the line search's allowance.
The next residual is $n|u-\tanh(u)|/2\leq n|u|^3/6<0.002n$,
where $u=a/2$. Thus each fit accepts one full step throughout this
neighborhood.

With damping $d$ and $S$ accepted sweeps, the returned marginal is the
product distribution with zero probability
$\hat p=\operatorname{logistic}((1-d^S)a)$. The tool checks every
returned word score against this distribution. It checks the gradient
of the all-zero word's log probability against
$4n(1-\hat p)(1-d^S)p(1-p)$. The solver reports $S+1$ fits, including
the diagnostic fit at the returned state. The factor table takes
$O(nN)$ scalar work to evaluate. Each rank-one fit takes $O(N)$
scalar work. Forward, backward, and the accepted trajectory's
saved tensor entries are bounded by $O(N(n+S))$ on this fixture
with one step per fit.

| Words | Sweeps | Fit attempts | Forward scalar ops | Backward scalar ops | Saved bytes | Forward peak bytes | Backward peak bytes | Forward ms | Backward ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 2 | 345 | 76 | 314 | 887 | 88 | 2.87 | 0.27 |
| 2 | 4 | 5 | 855 | 190 | 740 | 1,385 | 112 | 4.26 | 0.58 |
| 8 | 1 | 2 | 1,330 | 456 | 1,739 | 3,620 | 272 | 4.15 | 0.89 |
| 8 | 4 | 5 | 3,244 | 894 | 3,029 | 4,982 | 355 | 5.43 | 1.22 |
| 32 | 1 | 2 | 5,390 | 3,008 | 9,383 | 16,496 | 1,040 | 9.00 | 4.45 |
| 32 | 4 | 5 | 12,920 | 4,742 | 14,129 | 21,314 | 1,552 | 10.16 | 4.69 |

These measurements use CPU float64, one thread, macOS arm64, and PyTorch
2.15. Times are warmed medians of five calls. The tool reports source
setup, checked table construction, and the first forward call separately.
The first forward call includes affine basis construction. The scalar
work counts use the repository's tensor-operation counter. Peak bytes
are increases over each phase's opening CPU tensor allocator balance.
Saved bytes count unique tensor storages still held for backward when
forward returns. The JSON also counts logical elements saved during
forward, including transient diagnostic saves and duplicate saves.
Python allocations and the retained static plan are outside the allocator
columns.

::: quivers.qiec.finite_ep_runtime.FiniteStringEPRequest

::: quivers.qiec.finite_ep_runtime.HigherOrderFiniteStringEPRequest

::: quivers.qiec.finite_ep_runtime.FiniteStringEPRuntimeProvider
