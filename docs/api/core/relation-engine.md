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
values, as one autograd node, and serves fully observed items through one
[`ObservedKernel`][quivers.core.relations.engine.ObservedKernel] when ArcWeight is installed.

## Switches

Every optimization of the engine has a switch in
[`EngineOptions`][quivers.core.relations.engine.EngineOptions], so the tests run the same
cases with it on and off and require agreement.
[`engine_options`][quivers.core.relations.engine.engine_options] changes switches for a
block, and [`current_options`][quivers.core.relations.engine.current_options] reads the ones
in effect:

```python
from quivers.core.relations.engine import ClosureOptions, engine_options

with engine_options(backend="numpy", closure=ClosureOptions(solver="iterative")):
    ...
```

::: quivers.core.relations.engine
