# Judgments

A [`JudgmentSystem`][quivers.structural.theories.judgments.JudgmentSystem] runs moded judgments over the
terms of a signature: it checks modes, searches for derivations with pattern matching and
unification, infers outputs, and builds a goal's derivation chart under any [semiring](https://en.wikipedia.org/wiki/Semiring)
([Judgments](../../semantics/judgments.md)). `Program.judgments` maps each declared judgment to its
system.

::: quivers.structural.theories.judgments
