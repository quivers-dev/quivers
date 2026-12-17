# Agenda-based Deduction

The DSL compiles a `deduction` to a `DeductionSystem`, which evaluates
[weighted deduction](../../guides/deduction.md#the-framework) by processing items on an
[agenda](https://en.wikipedia.org/wiki/Chart_parser) [@shieber1995principles; @goodman1999semiring].
It validates the axioms, rule system, [semiring](https://en.wikipedia.org/wiki/Semiring),
and schedule. The system starts from the input axioms and the conclusions of rules
without premises. As it applies rules to proved items, it accumulates weight at each
conclusion [@eisner2005compiling]. It returns a `ChartView`
through which the weight of each proved item is differentiable.

A different schedule can reduce the cost. The
[conditions for schedule independence](../../guides/deduction.md#strategy-independence)
are the semiring laws and convergence of the fixed-point iteration for cyclic rules.
The [deduction package](deduction.md) contains fitting, sampling, and the No-U-Turn
Sampler (NUTS) wrapper.

Construct records with keyword arguments and use `with_` to update their fields. Updating a
deduction retains its live parameter modules and attached loss registries. The `modules`
mapping holds learned parameters under their parameter-name prefixes; `item_signature` and
`item_encoder` describe structured items. An agenda result retains its chart and differentiable
weights, and `with_` attaches an encoder or loss without mutating the result record.

## Finding rule instances

A rule with no premises has one possible application. Before the first pop,
the agenda checks its guard with empty bindings. If the guard holds, the
agenda pushes the conclusion with the rule's weight, which defaults to the
semiring unit. The application has an empty tuple of antecedents in
`AgendaResult.applications`. Only input axioms appear in `axiom_occurrences`.

Each premise of each rule is filed under the form its pattern requires, its head and length, or
among the premises any item may fill when its head is a wildcard. An item that arrives is matched
only against the premises of its form, once each, and the bindings of each match become a tuple
of that premise's relation. For each rule and the premise an arriving item fills, every other
premise keeps a trie of its relation keyed in the order that binds the arriving premise's
variables first, and the instances the item completes are found by
[Generic Join](joins.md) over those tries, which shares its intersection step with
[rule-body joins](joins.md) and the [indexed chart](indexed.md). Over a run a rule's
comparisons are within the AGM bound of its body, as on the [indexed chart](indexed.md).

A run reports its work in `AgendaResult.work`: its pops, matches, trie accesses and recorded
applications, and, through [`ReportsWork`][quivers.stochastic.agenda.ReportsWork], the sums,
dictionary accesses and comparisons of its chart and queue. A counter is measured only when every
part that could contribute to it counted it.

## Items, patterns, and bindings

Items, patterns, and bindings are plain tuples and dictionaries, and these
aliases name their roles in the signatures below.

A* parsing uses a heuristic to prioritize unfinished analyses
[@klein2003astar]. Its correctness depends on the heuristic and search
conditions. Program transformations can instead reduce the work required
to evaluate a deduction system [@eisner2007transformations].

Viewing parsing as deduction separates inference rules from the algorithm
that schedules them [@pereira1983parsing; @klein2001parsing]. This supports
analyses of weighted derivations [@knuth1977generalization; @nederhof2003weighted]
and of the time needed to evaluate them [@mcallester2002complexity]. Compiling
the deduction rules into differentiable computations also connects parsing
to parameter estimation [@eisner2005compiling].

::: quivers.stochastic
    options:
      members:
        - Item
        - Pattern
        - Bindings
      show_root_heading: false
      show_root_toc_entry: false

::: quivers.stochastic.agenda
    options:
      filters: ["!^_", "!^(Item|Pattern|Bindings)$"]
