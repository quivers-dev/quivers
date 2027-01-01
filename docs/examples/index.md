# Examples Gallery

The first examples fit a regression or compare two groups. They establish
what it means to condition a QVR program on a dataset before the later
examples introduce partial pooling, latent variables, and state-path sums.
The last examples combine inference with parsing and semantic interpretation.

## Choose a first example

[Bayesian linear regression](bayesian-regression.md) introduces coefficients, observations, and posterior draws. The [Beta-Binomial A/B test](beta-binomial-ab-test.md) estimates conversion rates in two arms. Try [partial pooling](parametric-pooling.md) when several groups share information, or a [Gaussian mixture](mixture-model.md) when several components can generate a response.

The [conceptual introduction](../getting-started/concepts.md) defines the probability and composition vocabulary used here. The [checked model fitting tutorial](../tutorials/qvr/00-model-interface.md) shows how QVR source determines the inputs, observation roles, and dimensions of a model.

## Regressions and A/B tests { #regressions }

- [Bayesian Linear Regression](bayesian-regression.md): Normal likelihood with Normal-prior coefficients and a HalfCauchy noise scale, recovered by [SVI](../guides/inference-svi.md) (stochastic variational inference) and [NUTS](../guides/inference-mcmc.md) (No-U-Turn Sampler).
- [Beta-Binomial A/B Test](beta-binomial-ab-test.md): per-arm Beta-Binomial conversion counts.
- [Linear Regression with Logistic Noise](logistic-noise-regression.md): Logistic observation noise in place of Normal.
- [Multi-Output Beta Regression](beta-regression.md): Beta response on the unit interval with a logit-link mean and a per-output precision.
- [Gamma Regression](gamma-regression.md): log-link Gamma GLM with a per-category intercept, slope, and shape.
- [Bounded-Outcome Regression via Kumaraswamy](kumaraswamy-bounded-outcome.md): a Kumaraswamy likelihood for a response on the unit interval.
- [Multi-Output Negative Binomial Regression](negbin-regression.md): the NB2 model, with a log-link mean and a per-output dispersion.
- [Weibull Survival Regression](survival-weibull.md): a proportional-hazards Weibull model with right-censored follow-up, censored rows scored by their survival function.

## Grouped and latent-variable models { #latent-variable-models }

- [Parametric Partial Pooling](parametric-pooling.md): Rubin's parallel-experiments model through a program template, with a labeled return tuple and export selection.
- [Hierarchical regression with a HalfStudentT scale prior](half-student-t-hierarchical.md): group intercepts with heavy-tailed priors on both scales.
- [Horseshoe Sparse Regression](horseshoe-regression.md): dense multiple regression whose coefficients carry the horseshoe's global-local shrinkage, recovering a sparse truth.
- [Bayesian Gaussian Mixture Model](mixture-model.md): mixing weights, locations, and scales inferred under a closed-form mixture likelihood.
- [Multi-output zero-inflated Poisson regression](zip-regression.md): a logistic regression for the structural-zero probability and a log-linear one for the rate, with the zero branch marginalized exactly.
- [Correlation-Matrix Prior via LKJCholesky](lkj-cholesky-correlation.md): an LKJ prior over a correlation matrix's Cholesky factor.
- [Probabilistic Principal Component Analysis](ppca.md): the factor model with one isotropic noise scale, checked against its principal-subspace solution.
- [Bayesian Factor Analysis](factor-analysis.md): latent factors and loadings with a free uniqueness per observed coordinate.
- [Two-Parameter Logistic IRT](irt-2pl.md): respondent abilities with item difficulties and positive item discriminations.
- [Probabilistic Matrix Factorization](pmf.md): low-rank Bayesian completion of a sparse rating matrix, evaluated on held-out ratings.
- [Latent Dirichlet Allocation](lda.md): one topic per token, summed out exactly. Checked against a per-token mixture and separated from a document-level one.
- [Vowel Inventories](vowel-inventory.md) fits a determinantal distribution over discrete subsets of vowels.
- [Tree-Structured Categorical Model](tree-categorical.md): class probabilities from a binary tree of splits, with per-verb random effects on each split.
- [Language Modeling Difficulty](language-difficulty.md) estimates language and intent effects from partly aligned sentence surprisals.

## State-space and time-series models

- [AR(1) Time Series](ar1.md): the first-order autoregressive model under its likelihood conditional on the first observation.
- [Bayesian Change-Point Detection](changepoint.md): a Poisson rate switching at a discrete change point that is marginalized exactly.
- [Hidden Markov Model](hmm.md): a discrete chain summed out by the forward algorithm, checked against path enumeration and fitted by maximum likelihood.
- [Linear-Gaussian State-Space Model](linear-gaussian-ssm.md): a scanned state path whose NUTS posterior matches the Rauch-Tung-Striebel smoother.
- [Stochastic Volatility](stochastic-volatility.md): a coupled log-volatility path from a stationary start. The joint is checked, parameter recovery is not demonstrated.
- [Continuous State-Space Model](continuous-hmm.md): a Gaussian Markov chain with state-dependent noise, whose posterior mode matches the smoother at linear-Gaussian weights.
- [Finite-State Dirichlet Allocation](finite-state-dirichlet-allocation.md) fits separate document transition matrices under a shared prior.
- [Deep Markov Model](deep-markov.md): network-parameterized transition and emission kernels threaded by a scan. The joint is checked, inference is not demonstrated.
- [Path-Dependent Particle Smoothing](path-dependent-particle-smoothing.md) samples recurrent alignment paths with an observed-suffix proposal.

## Neural and language models { #language-models }

The [`lm`](https://github.com/quivers-dev/lm) package, installed with `qvr add lm`, provides n-gram, recurrent, and structured language models with estimation and corpus evaluation. The language-model examples below write each network out in QVR.

- [Bayesian Neural Network](bnn.md): a one-hidden-layer tanh regression network whose weights are sample sites.
- [Vanilla RNN Language Model](vanilla-rnn-lm.md): an Elman network with learned weights, scoring the next token at every position.
- [Stacked RNN Language Model](stacked-rnn-lm.md): a second recurrent layer reading the trajectory the first scan returns.
- [GRU Language Model](gru-lm.md): learned reset and update gates with the reset gate inside the candidate.
- [LSTM Language Model](lstm-lm.md): learned input, forget, and output gates with the hidden and cell states threaded together.
- [Bidirectional RNN Language Model](bidirectional-rnn-lm.md): a forward scan that scores each next token and a reversed scan that scores each previous one, with sampled weights.
- [Variational Autoencoder](vae.md): a neural decoder fitted with an amortized encoder guide.
- [Bilinear Tensor Contraction](tensor-contraction.md): neural-tensor-layer scoring of predicate-argument pairs through an operadic three-way contraction.
- [Causal Transformer Language Model](transformer-lm.md): one pre-LN block of two-head causal self-attention, checked by hand and fitted on a task that needs attention.
- [Sequence-to-Sequence Transformer](seq2seq.md): encoder self-attention, causal decoder self-attention, and cross-attention over fixed windows, with Bayesian weights.

## Weighted parsing { #weighted-deductions }

The categorial examples below extend the bundled [`std.grammar`](../reference/stdlib/index.md) modules. The packages [`grammars/categorial`](https://github.com/quivers-dev/grammars), [`grammars/ccg`](https://github.com/quivers-dev/grammars), [`grammars/tlg`](https://github.com/quivers-dev/grammars), and [`grammars/mg`](https://github.com/quivers-dev/grammars) build on [`grammars/grammar`](https://github.com/quivers-dev/grammars) to provide [the full formalisms](../reference/qvr/packages.md#grammar-and-language-model-packages), and each installs with `qvr add`.

- [Probabilistic Context-Free Grammar](pcfg.md): a normalized grammar fitted by maximum likelihood and, with Dirichlet priors, sampled against its conjugate posterior.
- [Custom Sequent Rules](custom-rules.md): an AB grammar with harmonic composition declared as sequents in the DSL.
- [Weighted Combinatory Categorial Grammar](ccg.md): forward and backward application, harmonic and crossed composition, each needed by some sentence of the lexicon.
- [Schema-Bundled Chart Parser](schema-chart-parser.md): pattern-polymorphic rule schemas bundled into a differentiable CKY chart parser.
- [Type-Logical Grammar (Lambek calculus)](type-logical.md): a chart parser whose every rule is a theorem of the associative Lambek calculus.
- [Weighted Multiple Context-Free Grammar](wmcfg.md) derives Swiss German
  cross-serial verb clusters and accepts a weighted lexical fact for an unseen noun.
- [Multimodal Type-Logical Grammar](multimodal-tlg.md): the Lambek calculus with residuated diamond and box modalities and one controlled structural postulate.
- [Variational Information Bottleneck for Parsing](variational-parsing-bottleneck.md) learns noisy token representations with a projective dependency parser and analytic Gaussian KL penalties.

## String models and morphology

- [A Noisy Deletion Channel](noisy-deletion-channel.md) computes the posterior
  probability of a source length given the surviving symbols, with no fixed
  upper bound on the source length.
- [A Contextual Edit Channel](contextual-edit-channel.md) learns edit probabilities from the input context by summing the alignments of observed word pairs.
- [Contrastive Estimation](contrastive-estimation.md) fits a latent string model by comparing an observed word with a finite edit neighborhood.
- [Minimum-Risk Annealing](minimum-risk-annealing.md) fits a latent alignment model under a schedule of tempered expected-loss objectives.
- [Name Phylogeny](name-phylogeny.md) conditions a transducer on pairs of
  names and fits the probability of copying a retained symbol by summing
  over directed trees.
- [Mention Phylogeny](mention-phylogeny.md) estimates entity clusters over mention tokens by sampling latent orders and copying histories.
- [Latent Morphs and Phonology](latent-morph-phonology.md) learns a phonological transducer from words with shared latent stems and suffixes.
- [Collapsed Paradigm Reanalysis](paradigm-reanalysis.md) reassigns tokens to morphological lexeme tables and inflectional slots using finite-state spell-out scores.

## Semantics and integrated examples { #integrated-qiec-case-study }

Each of these examples reproduces part of a published analysis and
states which parts it leaves out. Four of them import packages from the
[Quivers package index](https://quivers.dev/packages/). With Quivers and
its `layers` extra installed, fetch those dependencies from the
repository root before running them.

```sh
python tools/fetch_gallery_packages.py
```

- [Quantifier Scope](quantifier-scope.md): the continuation analysis of
  scope ambiguity in [Barker (2002)](https://doi.org/10.1023/A:1022183511876),
  with the surface and inverse readings of *Every man saw a woman* as
  two weighted chart items.
- [Montague NLI](montague-nli.md): the monotonicity of *every* that
  [MacCartney & Manning (2007)](https://doi.org/10.3115/1654536.1654575)
  describe, derived by a syllogistic prover from the logical forms of a
  Montague-style grammar.
- [Referent Choice and Pronoun Judgments](referent-judgments.md): the
  Bayesian model of pronoun interpretation that
  [Kehler & Rohde (2019)](https://doi.org/10.1016/j.pragma.2018.04.006)
  test, recomputed from their reported next-mention and production
  biases, along with a judgment model built from effect handlers.
- [Term Autoencoder](term-autoencoder.md): the reconstruction error of
  the recursive autoencoder of
  [Socher et al. (2011)](https://aclanthology.org/D11-1014/) on a fixed
  tree, along with an encoder and a decoder for typed lambda terms.
- [Lexical-Uncertainty RSA](lexical-uncertainty-rsa.md): the specificity
  implicature of *some* in the lexical-uncertainty model of
  [Bergen, Levy & Goodman (2016)](https://doi.org/10.3765/sp.9.20).
- [Tenure in Minimalist Parsing](minimalist-parsing-tenure.md): the
  word-by-word Tenure values of
  [De Santo (2025)](https://doi.org/10.18653/v1/2025.cmcl-1.5) for a
  wh-question, computed from a checked Minimalist Grammar derivation and
  passed to a reading-time regression.

## Language feature map

Find an example by the QVR construct it uses.

| Feature | Primary example | What to inspect |
| --- | --- | --- |
| program templates and subprogram calls | [Parametric Partial Pooling](parametric-pooling.md) | static object arguments, prefixed sites, labeled tuple return |
| per-row exact marginalization with gathered weights | [Latent Dirichlet Allocation](lda.md) | `over`, `via`, a gathered prior, and the per-token reduction |
| network [kernel](https://en.wikipedia.org/wiki/Markov_kernel) computation | [Bayesian Neural Network](bnn.md) | MLP parameter source and reference-machine boundary |
| learned deterministic functions threaded by a scan | [Vanilla RNN LM](vanilla-rnn-lm.md) | per-position observation sites and maximum-likelihood training |
| direct deduction, learned rule weights, program-to-deduction call | [PCFG](pcfg.md) and [CCG](ccg.md) | inside weights, parameter store, scored parser call |
| schema and bundle elaboration, generated search and weight effects | [Schema-Bundled Chart Parser](schema-chart-parser.md) | classic chart against `run_deduction` |
| input-specific weighted axioms | [Weighted Multiple Context-Free Grammar](wmcfg.md#adding-a-weighted-lexical-fact) | a weighted noun axiom for a token outside the lexicon |
| conditioned string relations | [Name Phylogeny](name-phylogeny.md) | pairwise conditional log probabilities feed the tree likelihood |
| syntax declaration, encoder, decoder, and loss | [Term Autoencoder](term-autoencoder.md) | `Program.run("reconstruct", term)` against the loss registry, and a gradient step through the encoder and decoder |
| collection traversal, nested computation calls, an indexed family, and a `marginalize` block | [Lexical-Uncertainty RSA](lexical-uncertainty-rsa.md) | `map` and `fold` for normalization, `traverse` over utterances, worlds, and lexica, and the `Chose` and `Unanswered` cases of `interpret` |
| package imports, a parser annotation computed from a proof, and an experiment `let` binding | [Tenure in Minimalist Parsing](minimalist-parsing-tenure.md) | `mg.memory`'s `locate` and `annotate` applied to a Minimalist Grammar proof, the lookup of each word's `Visit` in the located tree, and the Tenure values bound as program data |

Execution by the reference evaluator and translation to a backend require different capabilities. A source can run in the reference evaluator even when a target cannot translate one of its operations.

The [transpilation support matrix](../transpile-support.md) records which backends accept the programs under `docs/examples/source/`. The [reference evaluator](../developer/qiec.md#reference-evaluator) runs the QIEC programs.
