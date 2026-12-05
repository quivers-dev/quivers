---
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

<p class="qv-hero__lede">QVR is a typed language for writing Bayesian models, defining grammars, and computing with terms and proofs. The Quivers Python library fits models in PyTorch and provides operations for composing weighted relations and Markov kernels.</p>

<div class="qv-hero__actions">
  <a href="getting-started/quickstart/" class="md-button md-button--primary">Fit a first model</a>
  <a href="examples/bayesian-semantics-case-study/" class="md-button">Explore a model with a grammar</a>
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

## Start with a task

<div class="grid cards" markdown="block">

-   [**Fit a statistical model**](getting-started/quickstart.md)

    Estimate the coefficients of a Bayesian regression, or fit a
    [mixed-effects model](guides/analysis-data-and-formulas.md) from a dataframe.

-   [**Build a grammar**](tutorials/qvr/11-parsing-and-search.md)

    Define the rules of a chart parser, or give an
    [object language](tutorials/qvr/15-object-languages.qvr.md) its own
    syntax, binding, and equations.

-   [**Compose in Python**](tutorials/python/01-first-quiver.md)

    Compose weighted relations along a shared axis and choose how to combine
    the weights of alternative paths.

-   [**Replay an experiment**](reference/qvr/experiments.md)

    Pin input files in a lockfile and compare a run with a reference result.

</div>

## From a grammar to a statistical model

The grammar above gives *fish* two categories, a noun phrase (`NP`) and a verb
that takes a noun phrase on its left (`Bwd(S, NP)`). In *fish swim*,
backward application combines the noun phrase with *swim* to derive a sentence.
The two lexical entries for *fish* each have a learnable weight.

The reading-time case study uses a larger grammar. Its parser sums the weights
of a sentence's derivations, and the model adds the log of that sum to its log
joint alongside the log likelihood of the measured reading times.
[Read the full model](examples/bayesian-semantics-case-study.md).

The same package defines the syntax of logical forms and uses a
[term autoencoder](examples/bayesian-semantics-case-study.md#parser-and-structural-heads)
to encode and reconstruct them.
Probabilistic programs, deductions, and computations over terms elaborate to the
[Quivers Indexed Effect Core (QIEC)](reference/qvr/index.md), where types
and effects are checked before execution.

## What composes

A morphism `f : A -> B` between finite sets is stored as a PyTorch tensor of
shape `(|A|, |B|)`. Its entries are weights combined by the two operations of an
[`Algebra`](api/core/algebras.md): $\otimes$ combines the weights along a path,
and $\bigoplus$ combines alternative paths. Composition `f >> g` contracts the
shared axis, so entry $(a, c)$ of the result is $\bigoplus_b f(a, b) \otimes g(b, c)$.
Composition is associative when the two operations form a
[semiring](https://en.wikipedia.org/wiki/Semiring), in which $\otimes$
distributes over $\bigoplus$ [@goodman1999semiring]. The
default `Algebra`, product with [noisy-OR](getting-started/concepts.md#3-an-algebra-chooses-how-weights-combine),
is not distributive, so regrouping a chain of compositions can change its result.

The compiler checks domains and codomains before any tensor is evaluated:
`f >> g` requires the codomain of `f` to equal the domain of `g`. Beyond
sequential composition,
[`f @ g`](guides/morphisms.md#tensor-product-the-operator) runs two morphisms
side by side on a pair of inputs,
[`change_base`](api/core/morphisms.md) applies an entrywise map or a row
normalization to a morphism's weights, and a program's `marginalize` step
[sums a discrete latent variable out](tutorials/qvr/04-marginalize.md#a-two-component-gaussian-mixture)
of the likelihood.

## Fitting and inspecting models

Quivers fits QVR programs and [mixed-effects formulas](guides/analysis-data-and-formulas.md)
with [stochastic variational inference (SVI)](guides/inference-svi.md) or
[Hamiltonian Monte Carlo (HMC)](guides/inference-mcmc.md), including the
No-U-Turn Sampler (NUTS) [@hoffman2014nuts]. The
[diagnostic tools](guides/analysis-fitting-and-diagnostics.md) provide convergence
statistics, posterior predictive checks, and model comparison through ArviZ.
Models use the [discrete and continuous distribution families](api/continuous/families.md)
and can be inspected through [static analyses](api/analysis/index.md), including plate diagrams.

Inspect a checked model with the [interactive tools](guides/repl-and-lsp.md)
or use the [Python API](api/index.md) to assemble morphisms and run inference
directly. The [transpilation support table](transpile-support.md) shows which
constructs the compiler can emit for Stan, PyMC, NumPyro, Pyro, and seven
other targets. The compiler locates unsupported constructs at their source.
The [calibration demo](https://github.com/quivers-dev/quivers/tree/main/demos#calibrate-an-instrument)
compares the same log joint in QVR, PyTorch, and the emitted Stan, Pyro, and NumPyro models.

## Foundations

The [denotational semantics](semantics/index.md) interprets each well-typed QVR
phrase as a weighted relation, a Markov kernel, or a computation with effects. It
draws on enriched category theory [@kelly1982basic], categorical treatments of
probability [@giry1982categorical; @fritz2020synthetic], and the monadic
semantics of effects [@moggi1991notions]. The inference algorithms follow the
standard sources for SVI [@hoffman2013svi], HMC [@neal2011mcmc], and NUTS
[@hoffman2014nuts].
The [architecture guide](getting-started/architecture.md) traces this
interpretation through the compiler and runtime.

</div>
