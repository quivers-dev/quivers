# Examples Gallery

QVR programs for probabilistic regression, latent-variable models, state-space models, language models, structured outputs, and [weighted deduction](../guides/deduction.md). Familiarity with Python, PyTorch, and basic Bayesian modeling is useful.

The [transpilation support matrix](../transpile-support.md) records which backends accept each source under `docs/examples/source/`. The [reference evaluator](../developer/qiec.md#reference-evaluator) executes the QIEC programs under `docs/examples/qiec/`.

For reusable binding and fitting, start with [checked model fitting](../tutorials/qvr/00-model-interface.md).
`Model` derives the external names and observation roles from QVR and can infer
finite dimensions. The component-level examples below also expose guides,
objectives, optimizers, and inference loops when these are part of the example.

## Choose a first example

Start with [Bayesian regression](bayesian-regression.md) to connect unknown
[coefficients, observations, and posterior draws](../tutorials/qvr/01-first-model.md#the-model). Then try the
[Beta-Binomial example](beta-binomial-ab-test.md) for variation across batches,
[partial pooling](parametric-pooling.md) for shared group structure, and a
[mixture](mixture-model.md) for alternative explanations of an observation.
The [conceptual introduction](../getting-started/concepts.md) defines the
probability and composition vocabulary along that route.

[PCFG](pcfg.md) introduces chart items and weighted derivations. [Rule schemas](schema-chart-parser.md) instantiate reusable rules over a category inventory, and the [term autoencoder](term-autoencoder.md) learns vector representations of structured terms.

## Language feature map

Use this table when you want an example of a language feature rather than a
particular statistical family.

| Feature | Primary example | What to inspect |
| --- | --- | --- |
| indexed families, authored handlers, computation calls, parser search, structural attachments, grouped marginalization | [Bayesian Semantics Case Study](bayesian-semantics-case-study.md) | mixed entry list, effect trace, target-capability diagnostics |
| schema and bundle elaboration, generated search and weight effects | [Schema-Bundled Chart Parser](schema-chart-parser.md) | classic chart against `run_deduction` |
| direct deduction, learned rule weights, program-to-deduction call | [PCFG](pcfg.md) and [CCG](ccg.md) | inside weights, parameter store, scored parser call |
| structural signature, encoder, decoder, loss, typed PyTorch attachments | [Term Autoencoder](term-autoencoder.md) | `Program.run("reconstruct", term)` and autograd |
| per-row exact marginalization with gathered weights | [Latent Dirichlet Allocation](lda.md) | `over`, `via`, a gathered prior, and the per-token reduction |
| program templates and subprogram calls | [Parametric Partial Pooling](parametric-pooling.md) | static object arguments, prefixed sites, labeled tuple return |
| learned deterministic functions threaded by a scan | [Vanilla RNN LM](vanilla-rnn-lm.md) | per-position observation sites and maximum-likelihood training |
| network [kernel](https://en.wikipedia.org/wiki/Markov_kernel) computation | [Bayesian Neural Network](bnn.md) | MLP parameter source and reference-machine boundary |
| measure-algebra families | [Bayesian Semantics Case Study](bayesian-semantics-case-study.md) | heterogeneous `Mixture` value used for scoring and prediction |
| finite collection traversal, indexed effects, nested computation calls, lexical uncertainty | [Lexical-Uncertainty RSA](qiec/lexical-uncertainty-rsa.qvr) | `map`/`fold` normalization, `traverse` over worlds and lexica, lexical marginalization, observed-or-predicted interpretation |

Execution by the reference evaluator and translation to a backend require different capabilities. A source can run in the reference evaluator even when a target cannot translate one of its operations.

## Integrated QIEC case study

- [Referent Choice and Pronoun Judgments](referent-judgments.md): two weighted
  choices enclose a state handler in a judgment model, with exact posterior
  derivatives for both logits.
- [Bayesian Semantics Case Study](bayesian-semantics-case-study.md): four views
  of one reading experiment in a checked module: a schema-backed categorial
  parser summing over derivations, a structural logical-form autoencoder, an
  indexed family separating observed from missing reading times under a
  contamination measure, and a hierarchical reading-time model with grouped
  exact marginalization.
- [Lexical-Uncertainty RSA](qiec/lexical-uncertainty-rsa.qvr): the specificity
  model of [@bergen2016pragmatic],
  with a literal listener nested inside a pragmatic speaker and a listener
  that traverses and marginalizes over three lexica.

## Regressions

- [Bayesian Linear Regression](bayesian-regression.md): Normal likelihood with Normal-prior coefficients and a HalfCauchy noise scale, recovered by [SVI](../guides/inference-svi.md) (stochastic variational inference) and [NUTS](../guides/inference-mcmc.md) (No-U-Turn Sampler).
- [Multi-Output Beta Regression](beta-regression.md): Beta response on the unit interval with a logit-link mean and a per-output precision.
- [Gamma Regression](gamma-regression.md): log-link Gamma GLM with a per-category intercept, slope, and shape.
- [Horseshoe Sparse Regression](horseshoe-regression.md): dense multiple regression whose coefficients carry the horseshoe's global-local shrinkage, recovering a sparse truth.
- [Linear Regression with Logistic Noise](logistic-noise-regression.md): Logistic observation noise in place of Normal.
- [Hierarchical regression with a HalfStudentT scale prior](half-student-t-hierarchical.md): group intercepts with heavy-tailed priors on both scales.
- [Multi-Output Negative Binomial Regression](negbin-regression.md): the NB2 model, with a log-link mean and a per-output dispersion.
- [Multi-output zero-inflated Poisson regression](zip-regression.md): a logistic regression for the structural-zero probability and a log-linear one for the rate, with the zero branch marginalized exactly.
- [Bounded-Outcome Regression via Kumaraswamy](kumaraswamy-bounded-outcome.md): a Kumaraswamy likelihood for a response on the unit interval.
- [Beta-Binomial A/B Test](beta-binomial-ab-test.md): per-arm Beta-Binomial conversion counts.
- [Correlation-Matrix Prior via LKJCholesky](lkj-cholesky-correlation.md): an LKJ prior over a correlation matrix's Cholesky factor.
- [Two-Parameter Logistic IRT](irt-2pl.md): respondent abilities with item difficulties and positive item discriminations.
- [Weibull Survival Regression](survival-weibull.md): a proportional-hazards Weibull model with right-censored follow-up, censored rows scored by their survival function.

## Latent-variable models

- [Bayesian Factor Analysis](factor-analysis.md): latent factors and loadings with a free uniqueness per observed coordinate.
- [Probabilistic Principal Component Analysis](ppca.md): the factor model with one isotropic noise scale, checked against its principal-subspace solution.
- [Latent Dirichlet Allocation](lda.md): one topic per token, summed out exactly. Checked against a per-token mixture and separated from a document-level one.
- [Bayesian Gaussian Mixture Model](mixture-model.md): mixing weights, locations, and scales inferred under a closed-form mixture likelihood.
- [Variational Autoencoder](vae.md): a neural decoder fitted with an amortized encoder guide.
- [Bayesian Neural Network](bnn.md): a one-hidden-layer tanh regression network whose weights are sample sites.
- [Parametric Partial Pooling](parametric-pooling.md): Rubin's parallel-experiments model through a program template, with a labeled return tuple and export selection.
- [Probabilistic Matrix Factorization](pmf.md): low-rank Bayesian completion of a sparse rating matrix, evaluated on held-out ratings.
- [Bilinear Tensor Contraction](tensor-contraction.md): neural-tensor-layer scoring of predicate-argument pairs through an operadic three-way contraction.
- [Tree-Structured Categorical Model](tree-categorical.md): class probabilities from a binary tree of splits, with per-verb random effects on each split.

## State-space and time-series models

- [AR(1) Time Series](ar1.md): the first-order autoregressive model under its likelihood conditional on the first observation.
- [Bayesian Change-Point Detection](changepoint.md): a Poisson rate switching at a discrete change point that is marginalized exactly.
- [Stochastic Volatility](stochastic-volatility.md): a coupled log-volatility path from a stationary start. The joint is checked, parameter recovery is not demonstrated.
- [Linear-Gaussian State-Space Model](linear-gaussian-ssm.md): a scanned state path whose NUTS posterior matches the Rauch-Tung-Striebel smoother.
- [Hidden Markov Model](hmm.md): a discrete chain summed out by the forward algorithm, checked against path enumeration and fitted by maximum likelihood.
- [Finite-State Dirichlet Allocation](finite-state-dirichlet-allocation.md) fits separate document transition matrices under a shared prior.
- [Continuous State-Space Model](continuous-hmm.md): a Gaussian Markov chain with state-dependent noise, whose posterior mode matches the smoother at linear-Gaussian weights.
- [Deep Markov Model](deep-markov.md): network-parameterized transition and emission kernels threaded by a scan. The joint is checked, inference is not demonstrated.

## Language models

- [Vanilla RNN Language Model](vanilla-rnn-lm.md): an Elman network with learned weights, scoring the next token at every position.
- [Stacked RNN Language Model](stacked-rnn-lm.md): a second recurrent layer reading the trajectory the first scan returns.
- [GRU Language Model](gru-lm.md): learned reset and update gates with the reset gate inside the candidate.
- [LSTM Language Model](lstm-lm.md): learned input, forget, and output gates with the hidden and cell states threaded together.
- [Bidirectional RNN Language Model](bidirectional-rnn-lm.md): a forward scan that scores each next token and a reversed scan that scores each previous one, with sampled weights.
- [Causal Transformer Language Model](transformer-lm.md): one pre-LN block of two-head causal self-attention, checked by hand and fitted on a task that needs attention.

## Encoder-decoder and structured outputs

- [Sequence-to-Sequence Transformer](seq2seq.md): encoder self-attention, causal decoder self-attention, and cross-attention over fixed windows, with Bayesian weights.

## Weighted deductions

- [Probabilistic Context-Free Grammar](pcfg.md): a normalized grammar fitted by maximum likelihood and, with Dirichlet priors, sampled against its conjugate posterior.
- [Weighted Combinatory Categorial Grammar](ccg.md): forward and backward application, harmonic and crossed composition, each needed by some sentence of the lexicon.
- [Type-Logical Grammar (Lambek calculus)](type-logical.md): a chart parser whose every rule is a theorem of the associative Lambek calculus.
- [Weighted Multiple Context-Free Grammar](wmcfg.md): rank-2 nonterminals deriving Swiss German cross-serial verb clusters.
- [Schema-Bundled Chart Parser](schema-chart-parser.md): pattern-polymorphic rule schemas bundled into a differentiable CKY chart parser.
- [A Noisy Deletion Channel](noisy-deletion-channel.md) infers an unbounded source length from the surviving symbols of a deletion channel.
- [Name Phylogeny](name-phylogeny.md) fits a transducer by summing over directed trees of observed name types.
- [Mention Phylogeny](mention-phylogeny.md) estimates entity clusters over mention tokens by sampling latent orders and copying histories.
- [A Contextual Edit Channel](contextual-edit-channel.md) learns edit probabilities from the input context by summing the alignments of observed word pairs.
- [Contrastive Estimation](contrastive-estimation.md) fits a latent string model by comparing an observed word with a finite edit neighborhood.
- [Minimum-Risk Annealing](minimum-risk-annealing.md) fits a latent alignment model under a schedule of tempered expected-loss objectives.
- [Variational Information Bottleneck for Parsing](variational-parsing-bottleneck.md) learns noisy token representations with a projective dependency parser and analytic Gaussian KL penalties.
- [Language Modeling Difficulty](language-difficulty.md) estimates language and intent effects from partly aligned sentence surprisals.
- [Path-Dependent Particle Smoothing](path-dependent-particle-smoothing.md) samples recurrent alignment paths with an observed-suffix proposal.
- [Term Autoencoder](term-autoencoder.md): a signature, encoder, decoder, and loss compressing typed lambda terms.
- [Multimodal Type-Logical Grammar](multimodal-tlg.md): the Lambek calculus with residuated diamond and box modalities and one controlled structural postulate.
- [Custom Sequent Rules](custom-rules.md): an AB grammar with harmonic composition declared as sequents in the DSL.
- [Quantifier Scope](quantifier-scope.md): surface and inverse readings from the continuation monad's two applicative orders.
- [Montague NLI](montague-nli.md): Montague-style lambda-term logical forms plus a syllogistic entailment prover.
- [Latent Morphs and Phonology](latent-morph-phonology.md) learns a phonological transducer from words with shared latent stems and suffixes.
- [Collapsed Paradigm Reanalysis](paradigm-reanalysis.md) reassigns tokens to morphological lexeme tables and inflectional slots using finite-state spell-out scores.
- [Vowel Inventories](vowel-inventory.md) fits a determinantal distribution over discrete subsets of vowels.
