# Probabilistic programming capabilities

This matrix compares Quivers with standalone probabilistic languages, embedded
model languages, and domain-specific systems with public implementations and
user documentation or runnable examples. It includes research and teaching
systems alongside general-purpose statistical tools. The system links lead to
their own documentation or repositories. Interfaces that share a modeling
language and inference engine are grouped where their differences do not affect
the comparison.

Each row describes documented inference paths and their scope. A method may
require particular model structure, an optional package, or a user-written
guide or proposal. Exact finite marginalization sums over specified alternatives
without Monte Carlo error. Symbolic integration can also eliminate continuous
variables in a fragment that supports it. Applying a sampler to a likelihood
with some variables marginalized still gives a Monte Carlo approximation for the
remaining variables.

**HMC** is Hamiltonian Monte Carlo. **NUTS** is the No-U-Turn Sampler.
**MH** is Metropolis–Hastings. **SMC** is sequential Monte Carlo.
**VI** is variational inference.

## Models, inference, and composition

| System | Model surface | Discrete and exact inference | Other inference and composition |
| --- | --- | --- | --- |
| **Quivers / QVR** | Standalone functional language with indexed types, effects, and handlers, plus a Python/PyTorch API | Scoped and grouped finite marginalization, finite collection reductions, weighted deduction over semirings | HMC, NUTS, VI, and tempered SMC for supported models. Typed modules can combine programs, deductions, and computations over terms. |
| [Stan](https://mc-stan.org/docs/reference-manual/) | Statically typed imperative language compiled to C++, with distinct data, parameter, model, and generated-quantity blocks | Marginalize finite discrete parameters in the model density, for instance with [log-sum-exp](https://mc-stan.org/docs/stan-users-guide/latent-discrete.html). Specialized densities include hidden Markov models. | HMC/NUTS, optimization, automatic differentiation VI, and Pathfinder through Stan interfaces. |
| [PyMC](https://www.pymc.io/) | Python model construction on PyTensor | Discrete step methods and exact marginalization of supported graphs through [PyMC Extras](https://www.pymc.io/projects/extras/en/stable/api/marginalization.html) | NUTS, compound step methods, VI, and SMC. PyTensor graph transformations and ArviZ diagnostics. |
| [Pyro](https://docs.pyro.ai/en/stable/inference.html) | Python/PyTorch stochastic functions with Poutine effect handlers | Parallel enumeration for supported discrete sites, with tensor variable elimination | SVI, HMC/NUTS, importance sampling, and SMC filtering. Messengers intercept or replay individual sites. |
| [NumPyro](https://num.pyro.ai/en/stable/) | Python/JAX stochastic functions with Pyro-style primitives and handlers | Finite enumeration and supported mixed discrete/continuous samplers | JIT-compiled NUTS/HMC, SVI, and effect handlers. Inference methods impose their own restrictions on dynamic execution. |
| [TensorFlow Probability](https://www.tensorflow.org/probability) | Python joint distributions, bijectors, and probabilistic layers on TensorFlow or JAX substrates | Structured distributions can eliminate hidden states, for instance with the forward algorithm in a hidden Markov model | Composable MCMC kernels, VI, and particle filters. Joint distributions expose sampling and density evaluation. |
| [Edward2](https://github.com/google/edward2) | Python random-variable constructors with interception | Discrete draws and scoring through the distribution backend. Elimination depends on the model and backend. | Trace/interception utilities, including transformation of a model into a log-joint function. Inference can use TensorFlow Probability. |
| [Edward](https://edwardlib.org/) | TensorFlow graph with random variables | Discrete distributions and sampling or variational estimators | VI, MCMC, and MAP interfaces for the original TensorFlow-based system. |
| [Turing.jl](https://turinglang.org/docs/index.html) | Julia functions transformed with `@model` and DynamicPPL | Gibbs, MH, and particle methods for suitable discrete latents. A model can express its own marginal likelihood. | [HMC/NUTS, SMC and particle Gibbs](https://turinglang.org/docs/usage/sampling-options/), and [VI](https://turinglang.org/docs/tutorials/variational-inference/index.html). Gibbs can combine kernels on different variables. |
| [Gen](https://github.com/probcomp/Gen.jl) | Julia generative functions and addressable execution traces | Discrete choices, model-specific enumeration, and custom proposals | Importance sampling, programmable MCMC, sequential Monte Carlo, and variational optimization. Trace updates and generative-function combinators support custom algorithms. |
| [GenJAX](https://genjax.gen.dev/library/inference.html) | JAX generative functions with explicit choice maps and traces | Discrete choices and finite computations expressed in JAX | Vectorized importance sampling and programmable inference, with trace operations available to inference programs. |
| [Soss.jl](https://github.com/cscherrer/Soss.jl) | Julia model declarations with source rewriting | Discrete distributions and model-specific transformations | Model transformations can produce a prior, predictive distribution, or log density for a chosen set of variables. Sampling can use Julia inference packages. |
| [Omega.jl](https://www.zenna.org/Omega.jl/latest/) | Higher-order random variables in Julia | Discrete random variables and conditioning | Sampling and inference primitives for composed random variables, including causal interventions. |
| [BUGS / WinBUGS / OpenBUGS / MultiBUGS](https://www.multibugs.org/about/) | Declarative BUGS graphs for hierarchical models | Direct sampling of discrete stochastic nodes | Gibbs and related MCMC updates selected for the graph. MultiBUGS parallelizes updates for supported graph structures. |
| [JAGS](https://mcmc-jags.sourceforge.io/) | BUGS-dialect graph with an engine callable from R and other hosts | Direct sampling of discrete stochastic nodes | Gibbs and other graph-selected MCMC updates. Modules can add distributions and samplers. |
| [NIMBLE](https://r-nimble.org/documentation.html) | R with an extended BUGS language and compiled `nimbleFunction` algorithms | Discrete MCMC updates and model-specific marginal likelihoods | [Configurable MCMC](https://r-nimble.org/manual/cha-mcmc.html), compiled algorithms, and particle methods through [nimbleSMC](https://cran.r-project.org/package=nimbleSMC). |
| [Mamba.jl](https://mambajl.readthedocs.io/en/latest/intro.html) | Julia stochastic and deterministic nodes | Discrete nodes with suitable Gibbs or other assigned updates | Composable MCMC samplers, including slice and Hamiltonian methods. |
| [Infer.NET](https://dotnet.github.io/infer/userguide/) | Typed .NET model API with a factor-graph compiler | Finite variables and exact messages where the graph and factors admit them | Expectation propagation, variational message passing, and Gibbs sampling for supported models. |
| [Bean Machine](https://beanmachine.org/) | Python random-variable functions, with an optional compiled graph | Discrete inference through graph or sampling methods appropriate to the model | Compositional model-space MCMC, including NUTS variants, and VI tooling. |
| [Figaro](https://github.com/charles-river-analytics/figaro) | Scala probabilistic elements and object-oriented model composition | Variable elimination for supported finite models | Importance sampling, MH, and message-passing algorithms over probabilistic elements. |
| [Rainier](https://github.com/stripe/rainier) | Scala library that compiles real-valued density expressions | Categorical distributions and model-level mixture likelihoods | HMC and an optimizing compiler for scalar density expressions. |
| [Infergo](https://infergo.org/) | Go functions representing log densities, with source-transformed derivatives | Finite sums or discrete likelihoods expressed in the model | HMC, NUTS, and optimization for differentiable densities. |
| [WebPPL](https://webppl.readthedocs.io/en/master/inference/index.html) | Functional subset of JavaScript with stochastic functions | Exact enumeration for terminating finite search | Rejection, importance sampling, SMC, MCMC, and variational optimization. Inference can return a distribution for further use in the program. |
| [Church](https://v1.probmods.org/) | Scheme-like queries over stochastic computations | Enumeration for finite examples in teaching implementations | Rejection and MH query algorithms, including nested probabilistic models. |
| [Anglican](https://probprog.github.io/anglican/) | Clojure queries with sample and observe checkpoints | Discrete draws through the selected inference algorithm | Importance sampling, SMC, particle MCMC, and lightweight trace MH. |
| [Venture](https://github.com/probcomp/Venturecxx) | Lisp-derived language with a separate inference-programming interface | Discrete trace choices and model-specific inference operators | Programmable trace updates, MH, and particle methods over stochastic procedures. |
| [BLOG](https://bayesianlogic.github.io/) | Typed first-order probability models with unknown numbers of objects | Discrete choices and object identity in sampled possible worlds | Likelihood weighting and MCMC for relational models with open universes. |
| [Monad-Bayes](https://github.com/tweag/monad-bayes) | Haskell monadic interfaces for sampling and weighting | Finite enumeration through a suitable representation of a model | Composable sampling, importance, particle, and MCMC transformations. |
| [LazyPPL](https://lazyppl.org/) | Haskell with lazy random structures and higher-order probability | Models can construct and inspect finite or lazily generated discrete structures | MH-based inference for structures such as random trees and nonparametric models. |
| [pyprob](https://github.com/pyprob/pyprob) | Python/PyTorch with execution traces and instrumented external simulators | Discrete draws in simulator traces | Importance sampling, lightweight MH, and inference compilation for simulator-specific proposals. |
| [CPProb](https://github.com/lezcano/CPProb) | Instrumented C++ simulators | Discrete and continuous choices in simulator traces | Sequential importance sampling and learned proposals trained with its Python components. |
| [Probabilistic Torch](https://github.com/probtorch/probtorch) | PyTorch model and variational-guide traces | Discrete latent-variable estimators for documented model families | Variational objectives and neural stochastic computation graphs. |
| [R2](https://www.microsoft.com/en-us/research/project/r2-a-probabilistic-programming-system/) | C#-based model language | Program analysis rewrites observations into earlier constraints when supported | Program transformation for more efficient MCMC. |
| [Miking CorePPL](https://github.com/miking-lang/miking-dppl) | Functional probabilistic language in the Miking compiler framework | Finite choices and discrete distributions in programs | Compiles models for sampling algorithms, with support for requesting inference from within a model. |
| [AugurV2](https://github.com/danehuang/augurv2) | Statistical modeling language with a separate inference specification | Discrete model variables updated by suitable kernels | Compiles probabilistic models and composed MCMC updates to CPU or GPU code. |

## Symbolic and relational inference

| System | Model surface | Discrete and exact inference | Other inference and composition |
| --- | --- | --- | --- |
| **Quivers / QVR** | Typed weighted-deduction declarations, lexicons, object languages, and proof interpretations | Chart and proof computations combine derivations in a chosen semiring. Programs can consume a goal weight or interpret individual proofs. | Learned weights and structural encoder/decoder attachments. Its [deduction interface](composable-deductions.md) and [object-language interface](object-languages.md) can share a checked module with statistical programs. |
| [Dice](https://github.com/SHoltzen/dice) | Functional discrete probabilistic language | Compiles finite programs to weighted model counting using binary decision diagrams | Exact queries over discrete computations under the compiler's supported fragment. |
| [Genfer](https://github.com/fzaiser/genfer) | Probabilistic programs analyzed through generating functions | Exact posteriors for supported discrete models, including some distributions with infinite support | Differentiates generating functions to compute probabilities and moments. |
| [MultiPPL](https://github.com/stites/multippl) | Paired languages for continuous and discrete subprograms | Exact finite inference via binary decision diagrams in the discrete fragment | Importance sampling in the other fragment, with explicit boundaries between the two. |
| [Hakaru](https://hakaru-dev.github.io/) | Typed functional language for measures | Symbolic disintegration, simplification, and integration for supported expressions | Program transformations construct conditional measures and sampling programs. |
| [PSI](https://psisolver.org/) | Probabilistic programs with symbolic analysis | Computes exact symbolic densities for supported discrete and continuous programs with bounded loops | Supports conditioning and symbolic inference in mixed distributions. |
| [SPPL](https://github.com/probsys/sppl) | Python-embedded probabilistic programs compiled to sum-product expressions | Exact probabilities and conditioning for supported mixed discrete/continuous queries | Sampling from represented distributions and conditional models. |
| [Gamble](https://rmculpepper.github.io/gamble/) | Racket embedding with stochastic procedures | Enumeration for supported discrete computations | Rejection, importance sampling, and MH-based samplers. |
| [HANSEI](https://okmij.org/ftp/kakuritu/Hansei.html) | Embedded OCaml using delimited continuations | Exact exploration of finite discrete choices | Importance sampling and direct access to the tree of probabilistic choices. |
| [ProbLog](https://problog.cs.kuleuven.be/) | Prolog-style rules and probabilistic facts | Weighted model counting over compiled query explanations | Parameter learning from examples and inference across shared logical rules. |
| [DeepProbLog](https://github.com/ML-KULeuven/deepproblog) | ProbLog with neural predicates | ProbLog-style exact inference over grounded explanations in the exact engine | Trains neural predicates through logical queries. Includes an approximate inference engine. |
| [Scallop](https://www.scallop-lang.org/) | Typed Datalog with selectable provenance semantics | Provenance-based reasoning, including exact Boolean semantics and bounded top-proof modes for weighted reasoning | Differentiable reasoning with weights from PyTorch. Provenance and proof bounds determine the meaning of the resulting scores. |
| [PRISM](https://rjida.meijo-u.ac.jp/prism/) | Probabilistic logic programs with named probabilistic switches | Explanation graphs give exact probabilities under the assumptions of the selected inference mode | EM parameter learning and Viterbi queries over explanation graphs. |
| [cplint](https://www.swi-prolog.org/pack/list?p=cplint) | Probabilistic logic programming in Prolog, including logic programs with annotated disjunctions | Exact query inference with decision-diagram-based engines | Sampling and parameter or structure learning in supported fragments. |
| [aspmc](https://github.com/raki123/aspmc) | Algebraic answer set counting over grounded logic programs | Knowledge compilation for probabilistic and other answer-set queries | Selects algebraic operations through semirings, including nested counting problems. |
| [plingo](https://github.com/potassco/plingo) | Probabilistic extensions of clingo and answer-set modeling | Probabilities from weighted answer sets | Approximate queries through sets of selected models, with optimization provided by clingo. |
| [NeurASP](https://github.com/azreasoners/NeurASP) | Answer set programs with neural atoms | Reasoning over answer sets constrained by logical rules | Learns neural outputs from symbolic constraints. |
| [Probabilistic Soft Logic](https://psl.linqs.org/) | Weighted relational rules with continuous truth values | Soft truth values and convex MAP inference in hinge-loss Markov random fields | Weight learning and relational prediction on grounded programs. |
| [Alchemy](https://alchemy.cs.washington.edu/) and [Tuffy](https://github.com/HazyResearch/tuffy) | Markov logic networks with weighted first-order formulas | MAP and approximate marginal inference on grounded networks | Alchemy provides multiple inference and learning algorithms. Tuffy uses a relational database for scalable grounding. |
| [FACTORIE](https://github.com/factorie/factorie) | Scala language for relational factor graphs | Discrete graphical models with model-specific inference algorithms | Factor templates, learning, sampling, and optimization in the host language. |
| [Dimple](https://github.com/analog-garage/dimple) | Java and MATLAB factor-graph models | Sum-product messages on compatible graphs | Belief propagation and Gibbs solvers with factor-graph composition. |
| [Funsor](https://github.com/pyro-ppl/funsor) | Named tensor and measure expressions in Python | Tensor variable elimination and symbolic reductions for supported finite factors | Gaussian algebra and approximate interpretations used in probabilistic inference. |
| [pgmpy](https://pgmpy.org/) | Python declarations for Bayesian networks and other graphical models | Variable elimination and belief propagation in supported graphs | Approximate inference, simulation, and structure or parameter estimation. |
| [pyAgrum](https://pyagrum.readthedocs.io/en/stable/index.html) | Python interface for Bayesian networks, Markov networks, and influence diagrams | Exact discrete inference for supported network families | Sampling, network learning, and decision analysis. |
| [BayesPy](https://bayespy.org/) | Python declarations for conjugate Bayesian graphical models | Discrete nodes and analytic messages for supported factor families | Variational message passing, with factorized approximations determined by the model construction. |
| [RxInfer / GraphPPL](https://docs.rxinfer.com/stable/) | Julia declarative factor-graph models | Conjugate updates and exact message passing where the graph and factors permit it | Reactive variational message passing with constraints on factorization and messages. |
| [ForneyLab](https://github.com/biaslab/ForneyLab.jl) | Julia specification of Forney-style factor graphs | Sum-product on suitable factor graphs | Generates message-passing code, including variational algorithms for chosen factorizations. |

## Formula, simulation, and domain languages

| System | Model surface | Discrete and exact inference | Other inference and composition |
| --- | --- | --- | --- |
| **Quivers / QVR** | [Mixed-effects formulas](../../guides/analysis-data-and-formulas.md) generate editable QVR. A separate [experiment declaration](experiments.md) binds model inputs and inference settings. | Formulas can generate mixture models. A QVR program can explicitly marginalize finite variables. | Python fitting and [ArviZ diagnostics](../../guides/analysis-fitting-and-diagnostics.md). Experiments can pin files, sweep settings, and compare a run with a reference result. |
| [brms](https://paulbuerkner.com/brms/) and [rstanarm](https://mc-stan.org/rstanarm/) | R formulas for Bayesian regression. brms generates Stan code and rstanarm uses precompiled models. | Discrete outcomes and supported families with marginalized mixtures | Stan-based fitting and posterior prediction from R, with each interface covering its documented model families. |
| [Bambi](https://bambinos.github.io/bambi/) | Python formulas for Bayesian regression and group-specific effects | Discrete response families through PyMC | Fits through PyMC and exposes posterior results in ArviZ's data format. |
| [greta](https://cran.r-project.org/package=greta) | R array expressions define a model evaluated by a TensorFlow backend | Discrete likelihoods. Gradient-based fitting applies to continuous free variables. | MCMC and optimization for the authored model graph. |
| [BayesDB](https://github.com/probcomp/bayeslite) | Bayesian Query Language (BQL) over data tables | Predictions, simulations, and probability queries over the variables in a table | Learns table models through interchangeable metamodels and exposes the results through SQL-like queries. |
| [memo](https://github.com/kach/memo) | Python-embedded language for agents reasoning about one another | Compiles finite choices and nested beliefs to tensor calculations | Differentiable model evaluation on JAX for computational cognitive models. |
| [bayesloop](https://docs.bayesloop.com/en/stable/) | Python observation and transition models for time-varying parameters | Grid-based forward/backward inference on a discretized parameter space | Parameter tracking and comparison of competing time-series models. |
| [LibBi](https://libbi.indii.org/) | Compiled state-space modeling language | Discrete and continuous transitions expressible in the simulator | Particle filtering, particle MCMC, and parallel simulation. |
| [Biips](https://biips.github.io/) | BUGS-style dynamic state-space graphs | Discrete state simulation within particle methods | SMC, particle smoothing, and particle MCMC with R and MATLAB interfaces. |
| [Birch](https://github.com/lawmurray/Birch) | Compiled probabilistic language with array operations and simulation | Delayed sampling integrates supported conjugate submodels | Particle algorithms and modular state-space models. |
| [ProbZelus](https://github.com/IBM/probzelus) | Probabilistic streams in the synchronous language Zélus | Delayed sampling exploits conjugacy when the runtime recognizes it | Reactive particle filtering for models that consume streams and emit predictions. |
| [odin, dust, and mcstate](https://mrc-ide.github.io/odin-dust-tutorial/mcstate.html) | R-hosted model declarations compiled to simulators | Integer-valued transitions and discrete stochastic processes | Parallel simulation and particle MCMC for state-space models. |
| [RevBayes](https://revbayes.github.io/) | Rev language for graphical models in phylogenetics | Likelihoods that sum over character states on trees | MCMC moves for tree topologies, branch lengths, and evolutionary parameters. |
| [BEAST 2](https://www.beast2.org/) | XML model specification for Bayesian evolutionary analysis, commonly authored with BEAUti | Phylogenetic likelihoods and discrete character models | MCMC with domain-specific operators and extension packages. |
| [LinguaPhylo](https://linguaphylo.github.io/) | Text language for generative phylogenetic models | Discrete characters and random trees in model descriptions | Simulation and translation of supported models to BEAST 2 for inference. |
| [HyPhy](https://hyphy.org/) | Batch language for evolutionary likelihood calculations and model fitting | Phylogenetic likelihoods sum over ancestral states | Likelihood optimization and model comparisons for sequence evolution. |

## Checking a QVR workflow

The [generated transpilation matrix](../../transpile-support.md) records the
result of checking the same QVR examples against each backend. Target support
depends on the reachable parts of the program. To find out whether a particular
model can run on a backend, use `qvr check --target` on its source.

The [execution reference](execution-and-tooling.md) distinguishes reference
execution, fitting, and target emission. The [experiment reference](experiments.md)
gives the commands for locking inputs and checking saved results. The
[Tenure in Minimalist Parsing](../../examples/minimalist-parsing-tenure.md)
example shows how a measure computed from a checked proof, the memory load of a
top-down parser at each word, enters a statistical model as a predictor.
