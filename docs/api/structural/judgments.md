# Judgments

Given a goal, a [`JudgmentSystem`][quivers.structural.theories.judgments.JudgmentSystem] checks
the modes of its arguments and searches for derivations by pattern matching and unification. The
resulting chart collects inferred outputs, weighted in a chosen
[semiring](https://en.wikipedia.org/wiki/Semiring) as specified in
[Judgments](../../semantics/judgments.md). Look up a declared judgment's system in
`Program.judgments`.

::: quivers.structural.theories.judgments
