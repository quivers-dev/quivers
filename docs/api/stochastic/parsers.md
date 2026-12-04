# Chart Parsers

A [chart parser](https://en.wikipedia.org/wiki/Chart_parser) stores analyses
by input span and reuses them in larger spans
([the framework](../../guides/deduction.md#the-framework)).
`ChartParser` implements differentiable CKY as a `DeductiveSystem`. Its module
combines `LexicalAxiom`, `BinarySpanDeduction`, `UnarySpanDeduction`, `SpanGoal`,
and `CKYSchedule`.

Choice of [semiring](https://en.wikipedia.org/wiki/Semiring) determines whether
the parser computes log probability,
[inside weight](../../tutorials/qvr/11-parsing-and-search.md#2-compare-inside-scores),
[Viterbi](https://en.wikipedia.org/wiki/Viterbi_algorithm) scores, Boolean
recognition, or counts, with learnable rule weights where applicable
[@goodman1999semiring]. Pass rule schemas to
`ChartParser.from_schema(schema, category_system, ...)` or a `RuleSystem` to
`ChartParser.from_category_system(...)`. The `CCGParser` and `LambekParser`
subclasses configure two common cases.

::: quivers.stochastic.parsers

::: quivers.stochastic.ccg

::: quivers.stochastic.lambek
