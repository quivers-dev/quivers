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

# Probabilistic programs and weighted relations

<p class="qv-hero__lede">Quivers is a Python library for probabilistic modeling. In QVR, its modeling language, you can compose weighted relations and Markov kernels, sum over discrete alternatives, and fit Bayesian models in PyTorch.</p>

<div class="qv-hero__actions">
  <a href="getting-started/quickstart/" class="md-button md-button--primary">Fit a first model</a>
  <a href="examples/" class="md-button">Browse the examples</a>
</div>

</div>

<div class="qv-hero__code" markdown="block">

```qvr
object Item : FinSet 100

program regression : Item -> Item [effects=[Sample, Score]]
    let sigma  <- sample HalfNormal(scale=1.0)
    let beta_0 <- sample Normal(loc=0.0, scale=5.0)
    let beta_1 <- sample Normal(loc=0.0, scale=2.0)
    let mu = beta_0 + beta_1 * x
    observe y : Item <- Normal(loc=mu, scale=sigma)
    return y

export regression
```

</div>
</section>

## A regression in QVR

The program above is a [Bayesian linear regression](https://en.wikipedia.org/wiki/Bayesian_linear_regression).
The `let … <- sample` bindings draw the scale and coefficients from their priors.
The pure `let` binding computes the mean, and `observe` scores one response
for each element of the finite set `Item`. The compiler treats `x` as a
[data input](reference/qvr/probabilistic-programs.md#host-data) that the caller
provides at run time. The option
`[effects=[Sample, Score]]` declares the effects the body may perform, and the
compiler rejects a body that performs any other.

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
of the likelihood. Probabilistic programs, weighted deduction systems declared
with `deduction` (for instance a [CKY](https://en.wikipedia.org/wiki/CYK_algorithm)
parser), and tree autoencoders declared with `signature` elaborate to the same
core language.

## Fitting and inspecting models

Quivers fits QVR programs and [mixed-effects formulas](guides/analysis-data-and-formulas.md)
with [stochastic variational inference (SVI)](guides/inference-svi.md) or
[Hamiltonian Monte Carlo (HMC)](guides/inference-mcmc.md), including the
No-U-Turn Sampler (NUTS) [@hoffman2014nuts]. The
[diagnostic tools](guides/analysis-fitting-and-diagnostics.md) provide convergence
statistics, posterior predictive checks, and model comparison through ArviZ.
Models use the [discrete and continuous distribution families](api/continuous/families.md)
and can be inspected through [static analyses](api/analysis/index.md), including plate diagrams.

The compiler elaborates QVR source to the [Quivers Indexed Effect Core (QIEC)](reference/qvr/index.md)
and checks its types and effects.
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
