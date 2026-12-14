---
description: Define probabilistic models, grammars, and symbolic computations in QVR and Python.
title: Quivers
hide:
  - navigation
  - toc
  - path
---

<div class="qv-home" markdown="block">

<section class="qv-hero" markdown="block">
<div class="qv-hero__copy" markdown="block">

# Probabilistic models and symbolic computation

<p class="qv-hero__lede">QVR is a typed language for writing Bayesian models, defining grammars, and computing with terms and proofs. Use the Quivers Python library to compose weighted relations and Markov kernels or fit models in PyTorch.</p>

<div class="qv-hero__actions">
  <a href="getting-started/quickstart/" class="md-button md-button--primary">Fit a first model</a>
  <a href="examples/" class="md-button">Browse examples</a>
</div>

</div>

<div class="qv-hero__code" markdown="block">

```qvr title="A weighted categorial grammar"
import std.grammar.ccg as C

object Word : FinSet 2

export deduction Grammar : Word -> Word [start=S]
    extends C.Application
    atoms NP, fish, swim
    lexicon
        "fish" : NP = fish #[learnable]
        "fish" : Bwd(S, NP) = fish #[learnable]
        "swim" : Bwd(S, NP) = swim
```

</div>
</section>

A statistical model can call a grammar to score a sentence. QVR checks the
types and effects of both computations in the same program. The
[package index](packages/index.md) lists the grammar formalisms and language
models that `qvr add` installs.

## Tutorials and guides

<div class="grid cards" markdown="block">

-   [**Fit a Bayesian model**](tutorials/qvr/01-first-model.md)

    Fit a regression and inspect its posterior. For mixed-effects models, see the
    [formula guide](guides/analysis-data-and-formulas.md).

-   [**Write a weighted grammar**](tutorials/qvr/11-parsing-and-search.md)

    Build a parser that sums over possible analyses of a sentence. The
    [object language tutorial](tutorials/qvr/15-object-languages.qvr.md)
    covers syntax with binders and equations.

-   [**Work in Python**](tutorials/python/01-first-quiver.md)

    Build a weighted relation and compose it with another.

-   [**Replay an experiment**](reference/qvr/experiments.md)

    Pin input files and check a run against a saved result.

</div>

## Reference

[QVR language](reference/qvr/index.md) ·
[Python API](api/index.md) ·
[Execution and tooling](reference/qvr/execution-and-tooling.md) ·
[Semantics](semantics/index.md)

</div>
