# Effect Schema Lifting

Given a rule schema, `class_directed_lifts(base_schema, effect)` emits
`SchemaDecl`s for values carrying the effect. For instance, a base rule may
be applied to a set of alternatives or to a
[continuation](../../guides/effects.md#worked-example-scope-taking-via-continuation).
The applicable [type classes](https://en.wikipedia.org/wiki/Type_class) may
include [functor](https://ncatlab.org/nlab/show/functor), applicative,
[monad](https://ncatlab.org/nlab/show/monad), and alternative
[@mcbride2008applicative; @wadler1992essence]. Which lifts exist depends on
the scope conventions and laws of the instance
([schema lifting](../../guides/effects.md#class-driven-schema-lifting)).
`lift_rule_set(base_schemas, effects)` applies this construction across a rule set.

::: quivers.stochastic.effect_lifts
