# Relation engine

The relation engine evaluates every query of a weighted relation over strings: the path sum
of an observation, its gradient with respect to the weights, the expected traversals of each
arc, and the entropy of the path distribution. It splits the work into two halves. A
*structural backend* reads the machines and the observation, never the weight values, and
compiles a *structural plan*: the trimmed machine of the observation, the provenance of each
of its arcs and final weights in the leaf machines, and its strongly connected components in
topological order. A [`PlanEvaluator`][quivers.core.relations.engine.PlanEvaluator] then
evaluates the plan at live weights in PyTorch, so one plan serves every weight value and
gradients come from ordinary reverse mode.

## Machines and recipes

A machine crosses the backend interface as
[`MachineArrays`][quivers.core.relations.engine.MachineArrays]: arcs as struct-of-arrays
(source offsets, targets, one label per tape, a weight per arc), sorted by source state. A
label is a symbol index shifted by one, so that
[`EPSILON_LABEL`][quivers.core.relations.engine.EPSILON_LABEL] is epsilon and
[`ABSENT_LABEL`][quivers.core.relations.engine.ABSENT_LABEL] marks a tape an arc does not
carry; [`to_array_label`][quivers.core.relations.engine.to_array_label] and
[`from_array_label`][quivers.core.relations.engine.from_array_label] convert between the two.
[`leaf_arrays`][quivers.core.relations.engine.leaf_arrays] builds the arrays of a
[`RelationTopology`][quivers.core.relations.RelationTopology] together with its
[`LeafTables`][quivers.core.relations.engine.LeafTables], which map each arc and final
weight to the weight slot it reads. Weight values are exported by
[`encode_weights`][quivers.core.relations.engine.encode_weights], which keeps `markov`
weights as probabilities and negates `logprob` weights into the negated-logarithm encoding
of the log semiring, and read back by
[`decode_weights`][quivers.core.relations.engine.decode_weights].

A [`Recipe`][quivers.core.relations.engine.Recipe] is a tree whose leaves
([`Leaf`][quivers.core.relations.engine.Leaf]) index the machines and whose inner nodes
([`Operation`][quivers.core.relations.engine.Operation]) name a relation operation:
composition (n-ary), intersection, join, union, concatenation, closure, projection,
inversion, conditioning, trimming, and auto-intersection. An
[`Observation`][quivers.core.relations.engine.Observation] gives one
[`Word`][quivers.core.relations.engine.Word] or `None` per result tape.

## Backends

A [`StructuralBackend`][quivers.core.relations.engine.StructuralBackend] compiles a
[`StructuralPlan`][quivers.core.relations.engine.StructuralPlan] from leaves, a recipe, an
observation, and [`Limits`][quivers.core.relations.engine.Limits] on the plan states visited
and the leaf arc matches examined. Two implement it:

- [`NumpyBackend`][quivers.core.relations.engine.NumpyBackend], the reference, written with
  array operations over the interchange schema;
- [`ArcWeightBackend`][quivers.core.relations.engine.ArcWeightBackend], which compiles the
  same plan through ArcWeight's multi-tape join and plan compiler.

The tests compare the two on every recipe. Composition is expanded from the observation
outward with the epsilon-sequencing filter, and a chain of compositions is expanded jointly;
[`CompileOptions`][quivers.core.relations.engine.CompileOptions] turns each of these choices
off for the differential tests.

## Evaluation

A [`PlanEvaluator`][quivers.core.relations.engine.PlanEvaluator] computes the path sum of a
plan in a [`Semiring`][quivers.core.relations.engine.Semiring], either
[`REAL`][quivers.core.relations.engine.REAL] or
[`LOG`][quivers.core.relations.engine.LOG], one component at a time in topological order. An
acyclic component is a sparse scatter; a cyclic one is closed by the solver that
[`ClosureOptions`][quivers.core.relations.engine.ClosureOptions] selects: the
Floyd-Warshall-Kleene recursion or a dense solve for a component of order at most
`exact_order`, and otherwise a sparse iteration to a relative tolerance, differentiated by
one adjoint solve rather than by unrolling the iteration.

An [`ObservationQuery`][quivers.core.relations.engine.ObservationQuery] compiles one
observation of a single machine, and a
[`RecipeQuery`][quivers.core.relations.engine.RecipeQuery] one observation of a recipe over
several. Each is compiled once and evaluated at any weights through `log_total`,
`real_total`, `arc_traversals`, and `entropy`. When every observed tape of a single machine
holds a word, the query evaluates the regular lattice of word positions and machine states by
anti-diagonal steps instead of the general plan.
[`batch_totals`][quivers.core.relations.engine.batch_totals] evaluates many compiled
observations of one relation, given as [`BatchItem`][quivers.core.relations.engine.BatchItem]
values, as one autograd node, and serves fully observed items through an
[`ObservedKernel`][quivers.core.relations.engine.ObservedKernel] when ArcWeight is installed.
The kernel has two forms: the shared form expands the relation once, and every observation
shares that expansion; the pushed form compiles each observation into the recipe under the
item's limits, as the single query's plan is compiled.
[`ObservedKernel.form`][quivers.core.relations.engine.ObservedKernel.form] assigns the forms
by one rule. Where the shared form's bound holds, the item shares the expansion: it is compiled
once for every observation and every call. Beyond the bound, the rule reads how often the
caller evaluates the same queries, the `evaluations` switch of
[`EngineOptions`][quivers.core.relations.engine.EngineOptions]. Under `"repeated"`, the item
takes its own plan, which is compiled once per observation and kept. Under `"once"`, it takes
the pushed form, which compiles the observation for the call and keeps nothing. Left
undeclared, the queries are read as repeated, as a fit evaluates them at every step and a
fitted model's quantities at every draw.
[`BoundModel.trace`][quivers.modeling.model.BoundModel.trace], which makes one run, declares
`"once"` unless its caller declared otherwise.

On 64 edit pairs of length 50 beyond the bound, one forward and backward pass takes 95 ms
the first time through the item's own plan and 42 ms through the pushed form. Repeated
passes take 15 ms and 25 ms. So the plan route is cheaper from about the sixth evaluation
on. Both routes give the same values and slot gradients, bit for bit. The `observed` switch
can force one form or neither. An item that ArcWeight refuses is answered by its single
query, so the single query decides every refusal.

## Paths

[`PathRanking`][quivers.core.relations.engine.PathRanking] ranks the accepting paths of a
compiled plan at fixed weights and returns the best path, the `k` best paths, or the best path
of each of the `k` best distinct words of the unobserved tapes, each as a
[`PlanPath`][quivers.core.relations.engine.PlanPath] of plan arcs and a final state. Each slot
is a product of *units*, the declared weights, raised to integer exponents, and paths are
ranked by a total order: (i) larger weight, computed exactly from the rational numbers the
floating-point unit weights denote; (ii) fewer uses of units in all; (iii) earlier words, tape
by tape, a shorter word first and words of one length in symbol order; (iv) fewer uses unit by
unit in unit order; and (v) fewer plan arcs, then plan arcs in order. Only the last criterion
reads the plan, so two plans of one relation, from either backend or from a lazy or a
materialized composition, rank paths that differ in weight, uses, or words alike. The
ranking itself is
[`GraphRanking`][quivers.core.relations.ranking.GraphRanking], which needs no NumPy and also
ranks the fixed-word paths of
[`FixedStringQuery`][quivers.core.relations.FixedStringQuery];
[`ranking_work`][quivers.core.relations.ranking.ranking_work] bounds its work from the graph
alone.

Every criterion is kept when a common prefix or suffix is added to two paths, so the best
suffix from each state is a dynamic program over the components from the sinks, with
Bellman-Ford relaxation inside a cyclic component; a cycle of weight above one leaves no
best path and is refused. The ranking is a best-first search whose priority is a prefix
completed by its best suffix, the `n`-shortest-paths algorithm of
[Mohri and Riley (2002)](https://doi.org/10.21437/ICSLP.2002-401), in which at most `k`
prefixes reach a state. Each state's ways on (its arcs and its final weight) are sorted once
by the best path through them, and taking one queues only the next, so the search takes
entries only for the first `k` paths, one per arc and one for the final weight. For distinct
words, a prefix that reaches a state with the words of an earlier
one is dropped, since every completion of it ranks after the same completion of the earlier
one; Mohri and Riley determinize the automaton to the same end. The `k` best paths are
ArcWeight's `shortest_path(n, paths="all")` and the `k` best distinct words its
`shortest_path(n, unique=True)`; ranking words by their total weight over all their paths
is its `n_best_strings`, which a string graph variable's `best` computes by summing each
word's paths from this search.

[`PathSampler`][quivers.core.relations.engine.PathSampler] draws paths in proportion to their
weights by forward filtering and backward sampling: the evaluator's forward weight of every
state is computed once, and a draw picks a final state, then each arc into the current state
in proportion to its source's forward weight times its own, back to the start.
[`path_slots`][quivers.core.relations.engine.path_slots] and
[`path_words`][quivers.core.relations.engine.path_words] read a path's slots and words.

## Constant leaves

A leaf whose every weight is a constant, such as a lexicon read from a table, denotes a fixed
weighted relation, so any machine with that relation may stand in for it.
[`optimize_constant_leaf`][quivers.core.relations.engine.optimize_constant_leaf] trims such a
leaf to the states that are reachable from the start and reach a final state along arcs of
nonzero weight, and when the trimmed machine is acyclic and the recipe backend
([`recipe_backend`][quivers.core.relations.engine.recipe_backend]) is ArcWeight, it then
determinizes and minimizes it in the log
semiring. Each tuple of tape labels is read as one symbol, so the weighted language over label
tuples is unchanged, and with it the weighted relation
([Mohri 1997](https://aclanthology.org/J97-2003/);
[Mohri 2000](https://doi.org/10.1016/S0304-3975(98)00115-7)). The result is cached by content, so a
lexicon shared by several queries or runs is optimized once.

The optimized leaf keeps the relation but not the paths: paths with one label sequence become
one path. A query whose answer depends on the relation alone (`weight`, `log_prob`, and
`expected_counts`, whose fields belong to the other leaves) reads the optimized leaf, while
`entropy`, `best`, and `sample`, which depend on the path law, read the authored one. A cyclic
constant leaf is only trimmed: weighted determinization of a cyclic machine need not
terminate.

## Switches

Every optimization of the engine has a switch in
[`EngineOptions`][quivers.core.relations.engine.EngineOptions], so the tests run the same
cases with it on and off and require agreement.
[`engine_options`][quivers.core.relations.engine.engine_options] changes switches for a
block, and [`current_options`][quivers.core.relations.engine.current_options] reads the ones
in effect. The switches are defined in `quivers.core.relations.switches`, which needs no
NumPy, so code that reads them before a query runs does not load the engine; the engine
package exports the same objects:

```python
from quivers.core.relations.engine import ClosureOptions, engine_options

with engine_options(backend="numpy", closure=ClosureOptions(solver="iterative")):
    ...
```

::: quivers.core.relations.engine

::: quivers.core.relations.ranking
