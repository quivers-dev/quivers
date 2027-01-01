# Changelog

Release entries follow [Keep a Changelog](https://keepachangelog.com/). Versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.100.0] - 2027-01-01

This release has two themes. First, a package that belongs to a workspace is named with its workspace, as in `timeseries/observation`, and an index grants a name to a workspace: every package that a release of the workspace lists is then official under `workspace/member`. Second, `qvr records` lists the records of an account, checks them against one another, and rewrites them from a reviewed plan. The release also fixes three defects in the computation of a package's public interface, each of which stopped `qvr publish` for some packages.

### Changed

#### Names of packages in workspaces

- **Migrate manifests before using them with 0.100.0.** `qvr migrate --manifests DIR...` rewrites `qvr.toml`, `qvr-workspace.toml`, `.github/qvr-ci.toml`, claim declarations, READMEs and literate prose so that they name packages by their qualified names, and writes each `qvr.lock` again, keeping its versions where the manifest admits them. `--dry-run` lists the files without writing them. A package whose workspace is unknown or ambiguous is refused before anything is written.
- A package in a workspace has the qualified name `workspace/member`: `logics/worlds` from an index and `@alice.example/logics/worlds` from a publisher. Its publisher, its workspace and its member name together identify it, so two workspaces of one account can each have a member of the same name. 0.99.0 named such a package by its member name alone. A package that belongs to no workspace keeps its bare name.
- A manifest states a dependency on a workspace member as `worlds = { version = "0.1.0", package = "logics/worlds" }`. Modules are imported as `worlds`, as before.
- `qvr-workspace.toml` states the workspace's name as `[workspace] name`. `qvr ci` reads the name there and refuses `[release].workspace` in `.github/qvr-ci.toml`. `qvr publish-workspace` takes the version alone.
- A name that names no package is refused, and the message lists the packages it may mean. Two packages with the same member name in one build are refused, and the message gives both qualified names.
- `qvr.lock` has lock-version 6. It records, for each official package, the grant and the workspace release that make it official. A lockfile of an earlier lock-version is refused; `qvr migrate --manifests` writes it again.
- A git index files a workspace member at `<workspace>/<member>/<version>.toml`, and its entry names the workspaces of the package and of its dependencies.

#### Records

- **Records written by 0.99.0 for a workspace member are not read.** Package, metadata, version and yank records of a workspace member are keyed `<workspace>.<member>`, with `:<version>` after it for a version or a yank, and the package record names the workspace's record. `qvr records rename` plans the move of an account's records to these keys.
- A package in a workspace is published, released, claimed and yanked under its qualified name, and every `qvr` command takes and prints that name. Succession, derivation, endorsement and attestation claims name the qualified package.
- A succession between two publications of one account is refused with the code `succession-same-publication` when the workspace and the name are both the same. In 0.99.0 the code was `succession-same-account`, and every succession inside one account was refused.
- `dev.quivers.index.entry` grants names only to packages that belong to no workspace. A workspace member is official through the grant of its workspace.
- A workspace release lists only packages of that workspace, published by the same account.
- `qvr ci` asks an index once for the whole workspace, where 0.99.0 asked once for each member. An empty `[release].index` asks for nothing.

### Added

#### Workspace grants

- An index grants a name to a workspace with a `dev.quivers.index.workspaceEntry` record, and a publisher asks for the grant with a `dev.quivers.workspace.grantRequest` record. `qvr grant --workspace @PUBLISHER/WORKSPACE` writes the first and `qvr request-grant --workspace WORKSPACE` the second. An index refuses to grant one name to both a package and a workspace.
- `qvr search` lists the members of a granted workspace under their qualified names. `qvr add logics/worlds` takes the version that the newest suitable release of the workspace pins.
- `[workspaces]` accepts the name an index grants, as in `logics = { version = "0.1.0", workspace = "logics" }`, and `qvr add --workspace logics` writes it.
- A package can move between workspaces of one account. The move is recorded by the same succession claim as a move between accounts.
- The package index lists official packages by workspace. The page of a workspace gives the command that adds the workspace and the command that adds each member.

#### Records of an account

- `qvr records list ACCOUNT...` prints every Quivers record of an account and the records each one names. It needs no sign-in.
- `qvr records check ACCOUNT...` reports records that are malformed, that name a missing or changed record, or that serve no purpose, such as the grant of a package with no available version. It exits with status 1 on any finding.
- `qvr records rename` and `qvr records delete` write a plan of changes to an account's records as a file to review, and `qvr records apply` makes the changes. `apply` writes nothing unless every record is as the plan found it, keeps a copy of the account's Quivers records first, and can be run again after an interruption.

### Fixed

- `qvr publish` and `qvr ci publish` compute the public interface of a package with a signature that includes a theory, or with a view of a theory into a signature. In 0.99.0 such a package stopped with `flat line N precedes every file`.
- `qvr publish`, `qvr ci publish` and `qvr bump` compute the interface of a package that exports a handler. A handler is compared by the effect it handles, the resumption grades of its clauses, its parameters, its types and the effects it introduces.
- Computing the interface of a package with a functor takes time linear in the number of the functor's declarations. In 0.99.0 a family of a dozen constructors in a functor kept `qvr publish` from finishing.

## [0.99.0] - 2026-12-30

This release has four themes. First, the codomain of a program names the value the program returns, so a finite codomain holds elements of its set. Second, a parameter of a draw is matched to the draw's axes by the objects they range over, which corrects several values that 0.98.0 returned without an error. Third, the chart of a deduction is settled by one indexed query in every semiring, and a certificate search takes a search order. Fourth, QVR computations can call structural judgments. Migrate sources with `qvr migrate` before loading them with 0.99.0.

### Changed

#### Programs and their codomains

- **Migrate sources before loading them with 0.99.0.** A finite codomain of a program holds the elements of its set, as a finite domain does. The codomain names one returned value and leaves the plates out: a program that observes one real number per `Row` is `Row -> Real 1`, where 0.98.0 accepted `Row -> Row`. A program that returns real numbers, Booleans, integers, records or elements of another set at a `FinSet`, a static size or an alphabet is refused. `qvr migrate` rewrites each such codomain to the space of what the program returns, and refuses a file at the place where the file cannot say what that is.
- A vector law given one number, as in `Dirichlet(concentration=1.0)`, takes its length from its annotated axis, from `[over=K]`, or from the row at which the program returns it, such as `Real 3`. 0.98.0 took the length of any codomain. A draw whose length nothing fixes is refused with a message that asks for the axis. A draw whose length only the data give keeps that length in both runtimes.
- `Real 1` and `Complex 1` give a returned vector no length. A multivariate law that a program returns there and whose parameters the program does not declare is refused: `MultivariateNormal`, `MultivariateStudentT`, `GroupLaplace`, `ArmaSeries`, `CovarianceSeries`, `SarSeries`, `GaussianMarkov` and `ComplexNormal`. The program declares them, as in `program p(mu : Real[Fin 1], L : Real[Fin 1, Fin 1]) : Row -> Real 1`. 0.98.0 sized the undeclared parameters to one entry.
- The program a formula compiles to declares the space of its response as its codomain: `Resp -> Real 1`, `Resp -> Int` or the classes of the response. A joint formula declares one factor per response.
- A parameter of a draw is matched to the draw's axes by the objects the axes range over. An elementwise operation on tensors over two different declared objects is refused and names both. An axis of a parameter that ranges over an object the draw does not name is refused. `reindex_axis[Fin A](e)` reads `e` over the axis of `A`.
- `RelaxedBernoulli`, `ContinuousBernoulli` and `RelaxedOneHotCategorical` require probabilities strictly inside the unit interval, or a simplex with every entry positive. These laws have no density at a probability of zero or one, and both runtimes refuse the boundary with one message.
- `MixtureNormal` with nonnegative `weights` whose sum differs from one is an unnormalized measure in a computation: `log_prob` includes the total weight and `log_mass` returns its logarithm. A draw or an observation of a mixture divides by the mass, so its score is unchanged.
- A program input whose finite factor holds a fraction, `nan` or `inf` raises `ExecutionFailure` on both runtimes. The compiled runtime of 0.98.0 raised `ValueError`.
- A marginalized chain two of whose parts have different shapes is refused with one message at the scan, which names both parts and both shapes.
- The log probabilities of a categorical law given by logits are computed by `torch.log_softmax` and can differ in their last digits from those of 0.98.0. They are closer to the exact ones, most of all for logits of large magnitude. Draws from a seed are not expected to change.
- The program schema is `qvr_program_4`. It records the space of a draw whose length only the data give, `open_simplex`, as a kind of its own. To compare a program with an earlier version, extract both schemas with the same compiler.
- A program given `float32` tensors and records of Python numbers returns `float32`. 0.98.0 returned `float64` if a sum inside the program started from a literal such as `0.0`. Give one of the tensors as `float64` for a `float64` result.

#### Deductions, judgments and syntaxes

- **Breaking:** `D.Certificate.search` takes the order of the search as its last argument: after the facts, the goal, the item limit and the work limit, and after the tokens of a lexical deduction and any budgets where there are some. It is a value of `D.SearchOrder`, and `D.SearchOrder.Earliest` is the order every search used in 0.98.0.
- The core hash of a module that holds a deduction computed by a chart changes. A `qvr.lock` made before this release is made again for such a module.
- `run_deduction` finds a deduction by its declaration in the module. For a declared deduction that only its certificate queries run, it raises a `ValueError` that says so, where 0.98.0 raised the `KeyError` of a name the module does not have.
- A target that has no runtime for a deduction refuses the deduction's `run` with the code `qiec:capability:search:D.run`, as 0.98.0 did. The message says that the entry searches for the derivations of its goal.
- The trace that a run records of a weighted deduction, with `record_trace` or an observer, holds fewer events. It holds the events of the one chart query, `call.entered` and `call.returned` for each computed weight once per value of the variables it reads, and `deduction.settlement`. A guard has no event, as in a Boolean chart. 0.98.0 recorded `call.entered` and `call.returned` for every helper computation of a round (such as `D.$chart_step`, `D.$eq` and `D.$derive`), for each guard, and for each computed weight, with the operation and handler events of the search inside each rule.
- A certificate search that stops at its item limit or at a rule-use budget returns `Refuted` when a finite model of the rules contains the facts and excludes the goal. 0.98.0 returned `Incomplete` for every goal without a derivation, so a program that branches on `Incomplete` can take the `Refuted` branch. A derivable goal is never refuted, and a goal that no finite model decides stays `Incomplete`.
- A constraint on a rule schema may not name an index value that a pattern of the schema binds as a variable. In `rules apply[e in Dir] where e == Fwd`, 0.97.0 read `Fwd` as the index value and 0.98.0 read it as the variable.
- A structural judgment whose premises need not make an input smaller states a budget, as in `judgment Eq(a : T in, b : T in) [budget=20]`. The budget is the greatest height of its derivations. A checked lexicon that searches such a judgment without a budget is refused with the cycle of premises that makes no input smaller, and a search that ends at its budget is reported as exhausted. A judgment whose premises make some input smaller on every cycle needs no budget.
- A refused composition of deductions is reported with the code `qiec-deduction`. In 0.98.0 its code was `compile`.
- For arguments that are not in normal form, the generated builders `Σ.S.build.C` of a syntax with `strategy=nodewise` may return a different term than in 0.98.0, equal to it under the syntax's equations. For arguments in normal form, which the builders are meant for, the result is the same normal form. Code that holds other terms calls `Σ.S.normalize`.

#### Names and diagnostics

- A parameter, local binding, tabulation index, case variable, pattern variable or test binder may not be named `true`, `false` or `unit`, since every value expression reads these words as literals.
- Name resolution reports the constructors of an `index` declaration with the kind `index_constructor`. The interface identity of a file that exports an index sort changes with it.
- The refusal of an abstract family used as a concrete type says what to declare instead. The refusal of an ill-typed body found when a module is rechecked names its computation.

#### Python API

- `transpile` and `Compiler` interpret a parsed module on entry, so a source that uses imports, nested modules, signatures or type families is accepted in parsed form.
- `LatentRegistry.from_model` refuses a program that draws as many entries as its data give, since the program alone does not fix the number of coordinates of the latent. Build the registry with `LatentRegistry.from_trace`.
- `discharge_module` holds an element of a finite family or sum as itself, so an entry takes and returns the constructors its declaration names. Pass `elements=True` to work with positions. An erased `QiecModule` records how it was erased, and one written by an earlier release whose erasure computed an axis is refused: erase it again from its source.
- `Program.compile_tensor` accepts more computations: nested record arguments for tensor results, statically known function arguments and local functions; real comparisons and reductions over static vectors, and integer counts over Boolean and integer CPU metadata; tensor literals of any rank with real, integer or Boolean entries; rows that do not vary along a tabulated axis; a literal position in a mapped row, as in `for i : Fin n. x[i, 0]`; and scalar results. A position projected with `from_int[Fin n]` that the axis does not prove is checked on each call and raises the reference machine's `EvaluationError` outside the axis, where 0.98.0 refused to prepare the computation.
- `Program.compile_tensor` accepts a pure computation that handles a program whose sites are all observed, such as `handle score with W.weigh in p(...)`, and scores registered families with their PyTorch densities. A traversal of it scores its rows in one call.

#### Inference and model comparison

- NUTS takes a new subtree with probability `min(1, w_new / w_old)`, as Stan and Pyro do. On the non-centered Eight Schools model this roughly doubles the effective draws per gradient evaluation. Seeded NUTS results differ from those of 0.98.0.
- `loo_model_weights` and `stacking_weights` refuse stacking and bootstrapped pseudo-BMA for a subsampled estimate, since both need the pointwise ELPD of every unit. Pseudo-BMA without the bootstrap is accepted. `loo_compare` of two subsampled estimates whose units overlap, without one set containing the other, compares them as independent estimates.
- PSIS-LOO, WAIC and LOO-PIT refuse a log likelihood of `nan`, `inf` or `-inf` at a posterior draw and name the observations. `reloo` accepts `-inf`, because it refits the model without that observation.

#### Packages, builds and stored results

- Every stored lowering, fit, run and record is keyed by the version and build of every package that Quivers requires, under every extra. A pass reported by `qvr test` is reused only by the build that produced it. Stored results are thus computed once more after upgrading. A migrated copy of a published package is kept under the contents of the package and its dependencies, the two language surfaces, the source of Quivers, the distributions Quivers requires, Python, and the platform, so environments that differ only in the packages of an extra share it.
- `qvr lock` and `qvr build` reuse signed checks of unchanged dependency modules across packages and checkouts that share a cache and its signing key. They still verify sources and pins on each run.
- A change to an imported computation's body preserves the cached lowering of callers that depend only on its declaration.
- `qvr migrate` checks every file of a run with the current compiler, once for each of the file's states in the migration, including a file it left as written because it parses only at the target. It exits with status 1 when the compiler refuses one, reports the place and the compiler's diagnostic, and counts the refused files. For a refusal in an imported file that was not part of the run, it names that file and says to migrate the two together. The note for a file left as written reads "not rewritten".
- The `diagnostics` and `formulas` extras require `arviz>=1.4`, and the `targets` extra requires `pymc>=6.1`. The lock holds torch 2.16.0, PyMC 6.5.1, PyTensor 3.4.1, pyro-ppl 1.9.3, ArviZ 1.4.0, pygls 3.0.0 and formulae 0.12.0. Quivers requires `didactic` 0.18.4.

#### Speed

- The chart of a deduction that no search enumerates is settled by one indexed query in every semiring. A rule instance is found once, by index, and a round computes its products and sums as whole tensors, where 0.98.0 evaluated each round term by term. In a program that scores a counting chart of length 8, the call took 4.2 s and takes 0.03 s; the largest chart measured took 64 s and takes 0.7 s. Weights and gradients are unchanged: exactly in `Boolean` and `Counting`, and up to the rounding of the order of summation elsewhere.
- Calls of an entry do not slow down while an equal module, compiled from the same source, is alive in the process. On a module of fifteen relations with an equal one alive, a repeated query falls from 2.4 s to 0.005 s.
- A density in a compiled tensor computation reads its family's record, its parameters' ranks and its plate once, when the computation is compiled. A call builds only the law and scores the point: it constructs no runtime distribution and no number domain. A parameter or a point that does not vary along an axis is read in place, without a copy for each position. This holds for every registered family.
- A finite `Categorical` or `OneHotCategorical` density given `logits` proves that each row of logits has a finite maximum, so the row is not scanned a second time, in compiled tensor computations and in compiled programs. Compiled tensor computations also read this proof for the `Normal`, `LogNormal`, `Laplace`, `Cauchy`, `HalfNormal`, `HalfCauchy` and `Exponential` parameters that compiled programs prove so. A density that is infinite or NaN, or that covers no position, proves nothing: the parameters are then checked directly, with the same refusal, and before any refusal of the point. A `Categorical` density checks once that its points are categories.
- `Σ.S.normalize` under `strategy=nodewise` normalizes each part of a term once. For the 3,873 terms of up to nine nodes of a syntax with two unit laws and associativity, it takes 14.7 seconds where it took 33.0, and for one left-nested chain of 40 associative links, 0.37 seconds where it took 7.2.
- Checking and lowering a module repeat less work. Pattern compilation reuses each decision tree's decoded nodes and each family's constructor descriptions when checking and lowering matches, a module's first-order forms are derived once per load, and a syntax node decodes each of its fields once. What a module means, the refusals it can meet and its digests are unchanged.
- The check that a rule guard terminates proves each computation once. 0.98.0 interpreted a helper again on every path that called it, and repeated a proof for every guard, module and expansion that reached the same computations. What is accepted and every refusal are unchanged.
- Hashing a checked module encodes each declaration once and enters a term that occurs at several places once. A module with a large deduction hashes in well under half the time. Every hash is unchanged.
- A checking program reads the derived instances it has in common with the program that runs, and derives only the others. An edit that adds one derived instance to a module derives that one.
- The test runner checks pure expressions in the existing module registry when their bindings permit it.
- Record computations reuse guards evaluated at dispatch and avoid normalizing a row twice when applying a gain.

### Fixed

#### Results that 0.98.0 returned without an error

The entries of this group correct values that 0.98.0 returned without an error. So does the first entry under "The migration from 0.97.0" below.

- A parameter of a draw is read along the axes that range over its own objects, whatever their sizes, and the parameters of a law nested in another are read by their objects as well. With two objects of one size, 0.97.0 and 0.98.0 could read a parameter along the wrong axis on either runtime. For instance, with `|N| = |C| = 2`, `observe y : N <- Normal(loc=u, scale=0.5) [over=C]` with `u` drawn over `N` scores -5.12629, where both runtimes of 0.98.0 gave -6.81953. With objects of different sizes those releases refused the program. For `Independent(base=Normal(loc=x, scale=s), reinterpreted_batch_ndims=2)` with `x` over three objects of size two and `s` over the second, the log density is -26.78377, where both runtimes of 0.98.0 gave -9.76940.
- A `score` in the body of an ungrouped `marginalize` with `reduction=sum` is counted once per value of the latent on the compiled runtime. 0.98.0 added it once after the reduction: a score of 2 over a Bernoulli latent gave -2.3128530, where the density is -0.3128530.
- The input of a program over finite factors is held to its positions on the compiled runtime. 0.98.0 read position -1 as the last element, so an observation of 0.5 under unit normals with means 0 to 3 scored -4.0439385 where the reference machine refuses. A position past the end or a fraction is refused before any run, at the program's line, with the parameter and the value.
- A tensor comprehension that reduces a product of rows taken at two different outer positions aligns each row at its own axis. With equal extents, 0.97.0 and 0.98.0 returned a wrong value from `Program.run` and `compile_tensor`: for `mean(for d : Fin 2. q[i, d] * k[j, d])` at `q = [[1, 2], [3, 4]]` and `k = [[1, 1], [0, 1]]` they gave `[[1.0, 1.0], [3.0, 2.0]]`, and the value is `[[1.5, 1.0], [3.5, 2.0]]`.
- `RelaxedBernoulli`, `ContinuousBernoulli` and `RelaxedOneHotCategorical` are computed from exact log-odds. The compiled runtime of 0.98.0 moved a probability into `[eps, 1 - eps]` first: for a probability of 1e-20 and a value of 0.3 at temperature 0.5 it gave -34.75, where the log density is -44.76. `OneHotCategorical` scored a category of probability 1e-20 at -36.04, where the log probability is -46.05, and `Multinomial` with probabilities `[1.0, 1e-20]` gave an observed second category no mass.
- `loo_model_weights` of 0.98.0 returned wrong weights for subsampled estimates. In a two-model example whose pseudo-BMA weights are 0.217 and 0.783, stacking returned 0.5 and 0.5, and bootstrapped pseudo-BMA returned `nan` for both. 0.99.0 refuses both methods for a subsampled estimate.

#### Programs

- An observation reads one weight for each of its entries when `weights=` names a tensor with the axes of its `over` clause, and a truncation bound applies to each entry. 0.98.0 refused these programs with "recorded events require scalar response events".
- `x : Real 3 <- sample Normal(...)` and `observe x : Real 3 <- Normal(...)` draw or score one entry for each coordinate, at a shared parameter or at one for each. The compiled runtime of 0.98.0 refused them.
- A written `Normalize(base=...)` under an annotation is read once at each element of the annotation. 0.98.0 accepted the program and then raised in both runtimes.
- A parameter of a program drawn by another program ranges over the object the draw gives it. A parameter that names no declared axis and is given one value per row of an annotated draw is read along the rows when the draw also has `over` axes.
- A program drawn over a plate (`let r : P <- program one(...)`) reads its parameters along its own axes. 0.98.0 took the plate as a candidate for them, so a program that checks by itself was refused over a plate of an object it also uses. A draw that names no axis, such as `let v <- sample Normal(loc=loc, scale=0.5)` with a vector `loc`, was read along the caller's plate when the sizes agreed, which gave one value for each run where the program has two; such a draw is refused with a diagnostic that asks for an `over` clause. A nested law of such a program, as in `let v : Two <- sample Normalize(base=Normal(loc=loc, scale=0.5))`, is read along the program's own annotation, where 0.98.0 refused it over every plate of another size.
- An observation in a grouped marginalization over an object that is not the grouping object is refused for its plate, before its parameters are matched to the plate's axes.
- A `score` in the body of an ungrouped `marginalize` may read the latent, directly or through a `let`.
- A solved static size, `[n : Nat]` or `[A : FinSet]`, reaches a comprehension's axis, an annotation, arithmetic such as `Fin (n + 1)`, a program called with it, and the final computation when a model is bound. A drawn program passes a `Nat` parameter to a nested draw whose parameter is a `FinSet`, and the nested body can use it as a plate, an axis and a size in a type.
- A field of any expression can be read in a program. `let mu = eigh(a).values`, `diagonal(qr(a).r)` and `{l = v, m = 2.0}.l` read the field in a `let`, a `score`, a draw's argument, a call's argument and a `traverse`. 0.98.0 refused a field of an expression other than a record literal with `unknown let expression node: LetExprProjection`. Three further forms that 0.98.0 refused with `unknown let expression node` are accepted: a `let` that binds a `case { ... }` function, a draw's argument that applies a kernel with bracketed statics, as in `loc=reindex_axis[Fin 3](v, axis=0)`, and, on the compiled runtime, a program with a `traverse` that passes a record built from its item.
- A program over a type may draw another program at its own type parameter, as `outer[B]` drawing `same[B]`. The drawn program's return is compared with its codomain at each instance of the outer program. 0.98.0 refused it in the outer program's body at every codomain.
- A program whose draw has a computed argument, such as `Categorical(probs=normalize(p))`, can be drawn in place more than once in one model. 0.97.0 and 0.98.0 refused the second draw with "variable '__draw_argument_5_4_0' already bound in program".
- A program may return, compute with or score its only domain parameter on the compiled runtime, and a finite factor of a product domain indexes when another factor is real.
- A program that calls a program drawing from a learned kernel binds and is scored through `Model.bind`. The checked computation is given the compiled morphism's own weights, which an optimizer sees and gradients reach.
- A program is compiled from the computations it reaches: those it calls, their handlers, and the members of the declared laws it draws from. In 0.98.0, one computation with no compiled form anywhere in a module, such as a recursive interpreter of typed terms in the fixture of an imported module's test, kept every program of the module off the compiled runtime, and a program with a parameter that was neither numbers nor text, such as a distribution, stopped the module from loading. A program that does reach such a computation runs on the reference machine and says which computation it is. A type that only a declaration mentions is declared in the translation, so a tensor over a sum in the field of a family that no computation uses has its axis.
- A program that draws from a law it was handed runs on the reference machine and says so: the reason names the parameter and stands at the draw. 0.98.0 gave only the general reason that the program has no compiled steps. A law that a call makes inside the program is compiled.
- A program that scores many rows runs. In 0.98.0, tracing a program that calls a handled program for each of its rows, such as a score with a censored law, failed with a `RecursionError` from about eighty rows, and a fit traces its model once before it samples. The work of a trace, and of loading such a program, grows with the rows and not with their square.
- A refusal inside a called computation names the binding of the call. A name missing when a program runs is reported at the `let` that calls the computation, by the name written there: `let 'posterior': undefined variable 'observations'`. In 0.98.0 the message named a binding inside the called computation, beside the line of the call.
- A program step that names an operation of an effect instance, or that writes `perform`, is told so by the diagnostic, and a step that draws from a decoder's name is pointed to `D.law(code)`.
- A module that defines a computation twice, where the first definition has a `where` block, is refused with the `qiec-duplicate` diagnostic at the second definition. In 0.98.0 it raised a Python `KeyError`.

#### Distributions and laws

- A step that names `Truncated` builds the same `Normalize(Restrict(...))` as a value of the family, so its bounds and base parameters may be computed. A law restricted to an interval of mass zero is refused by both runtimes, where the compiled runtime of 0.98.0 gave a density of infinity or `nan`. A `TruncatedNormal` far in a tail is scored and drawn from a logarithm of the mass measured from the nearer tail.
- A distribution parameter such as `probs=normalize(w)` or `probs=softmax(w)` accepts a host datum `w` that the program does not declare. The cell of a marginalized chain accepts a computed draw argument such as `Categorical(probs=softmax(transition[z]))`.
- `ZeroInflatedPoisson` and the other zero-inflated and hurdle families refuse a `zero_prob` outside the unit interval when the program is checked.
- A draw from `MixtureNormal` with weights off the simplex, a kernel with a `OneHotCategorical` initializer, and weights bound by a local function are scored by both runtimes. In 0.98.0 one of the two refused each of them.
- A vector or matrix parameter that repeats one entry is checked whole. Probabilities given as a broadcast view, such as `torch.tensor(0.25).expand(4)`, are the uniform law over four categories, where 0.98.0 refused them as summing to `0.25`. A matrix held as one repeated entry is checked as the matrix it is, where a matrix of ones passed as positive definite. Only an axis along which whole points repeat is read once.
- Declared distributions can take record parameters, including through an abstract module parameter. The same static sizes can be written at a distribution value and at an observation.
- A program can draw from a law whose values are terms, such as the law a decoder with `max_candidates` gives.
    - `let term <- sample law` draws from a law bound by `let`, `let term <- sample D.law(code)` from the decoder's law itself, and `let term <- sample f(code)` from a function that returns it. In 0.98.0 the first and third compiled and then failed to draw with a Python `TypeError`, though the reference backend scored a term given for the site, and the second was refused as an unknown family.
    - The draw scores a given term with its log probability, and `observe term <- law` keeps the gradient of that score, which the reference backend of 0.98.0 dropped.
    - `marginalize term <- law` over a law of terms sums over its support, and `marginalize x <- f(...)` accepts a call that returns a law. In 0.98.0 the first ran only when given a term for the latent and returned the joint at that term, and the second was refused with an unbound local. A term given for a marginalized latent is refused as an unused value.
    - A draw that a law of terms does not have is refused where it is written: one over a plate, or one from a `Mixture`, `Restrict`, or `Truncated` of such a law. 0.98.0 compiled these and failed when they ran.

#### Tensor compilation and numeric precision

- A number with no precision of its own is computed at the precision of the run. In a program given `float64` values, `real` of an integer, and a literal that stands beside no floating value, are `float64`, where 0.98.0 rounded them to `float32`: `log(0.3)`, `real(a) * 0.1`, and an item of a list such as `[0.1, 0.7]`. The floating tensors in host data count among the values given, at any depth of a record or a list. Observation weights alone do not, and a Python number in host data has no precision of its own. A literal in arithmetic beside a floating value takes the dtype of that value, inside a comprehension and outside one: `0.1 * x` is `float32` for a `float32` `x`. Every operand counts towards the precision of an entry: in a comprehension, a scalar that all entries share is one operand among the others, so a 64-bit scalar times a 32-bit item is a 64-bit entry, and a sum with a product rounds the product at the precision of its own factors. In 0.98.0 the value depended on where the expression was written: the same product had 64-bit precision outside a comprehension and 32-bit precision inside it. A program whose values are all `float32` is unchanged.
- `Program.compile_tensor` evaluates a component of a product that the caller drops. In 0.98.0 a gather outside its axis in such a component raised in `Program.run` and passed unnoticed in the compiled call.
- Reindexing the axis of a tensor of records preserves each record.
- The compiler handles a repeated extent in a finite type such as `Fin n + Fin n`. An integer position in `Fin n` has the same representation at every extent, and compiling a guarded call to `argmin` preserves the empty-input branch.

#### Deductions and rules

- A deduction rule may call a computation defined by a derived `fold`, in its conclusion and in its `when` condition; 0.98.0 refused such a rule with "unknown computation" for the fold. A rule may also call a computation whose `where` definitions call others of the module, and a computation that passes another computation of the module as a function, where 0.98.0 refused the name passed as an unbound local. A computation that passes, takes or returns functions is evaluated in a rule in its first-order form, and one whose calls form a cycle with no decrease is still refused, a cycle through a function included.
- The totality check follows the components of a tuple and the fields of a record that a computation takes as one parameter. A deduction rule may therefore call a computation that recurs with such an argument, and one that folds a family into a function to carry an accumulator (`Path.fold[Int -> Int !{}](stop, deeper, p)`, where `deeper` returns `i -> counted(i, rest)`). 0.98.0 refused the call as a recursion not proved total.
- A deduction rule may call the members a declaration generates, by name and through a computation, also in a deduction signature that a functor takes as its bound: the derived members of a family (`Shape.eq`, `Shape.show`), the operations of a `syntax` (`Σ.S.show`, `Σ.S.subst.V`, `Σ.S.embed`), and the builders and the normalizer of a syntax with `strategy=nodewise` when they are proved total, as they are for unit laws and for associativity. 0.98.0 refused the call with "unknown computation".
- A deduction rule may name a data constructor in what it computes, in its conclusion and in its `when` condition, by each name a pattern may give it: without arguments (`got(beside(X, Leaf))`), opened from an import, through an alias, a module or its family, and declared in the same `module`. 0.98.0 refused such a name, or read it as a variable no premise binds.
- A call in a rule of a member that runs under a handler (a judgment's `check`, an encoder, a deduction's queries, a parser, a relation's query, a program) is refused with that reason. In 0.98.0 the refusal said only that the computation is unknown.
- A deduction signature whose rules call computations may bound a functor's parameter, as in `module F(K : Deduction[...] extends S)`. 0.98.0 refused it because the called name was "no atom" of the signature.
- A deduction with a rule that has no premises and whose conclusion computes a value, such as `rule start : |- n(double(3))`, answers its queries. In 0.98.0, `D.Certificate.search` returned `Incomplete` with the reason "index variable '__value0' is unbound" for every goal of such a deduction, also for goals the rule had no part in, so code that looks only for `Proved` took a derivable goal for one without a derivation. The packed forest and the two-pass plan stopped with `MatchError`. No query gave a wrong item, weight or proof.
- A rule variable `T : S[N]` does not take a term with a negative index. A search of 0.98.0 accepted one and could apply a rule outside its scope. `quivers.qiec.rules.scopes_hold` answers false for such a value, and deduction closure rejects negative variable indices in scoped rule inputs, including inputs that do not occur in the conclusion.
- `G.goals` and `G.closure` list what every lexical deduction derives. In 0.98.0 they were unknown computations on a deduction whose derivations a search bounds. Naming one has the chart run the deduction, `G.run` included, with the same values. A unary rule that grows its own premise without end is refused there unless the deduction states a `depth`.
- Checking many sequents against one deduction derives the layout of its certificates once for a checked module. In 0.98.0, `D.Certificate.search`, `check` and `check_step` derived it at every run for every query of the module. On 60 cases of a search property over six deductions, the CPU time per case falls from 1.1 s to 0.2 s.
- An exported definition can call a generic computation at a closed instance of an open deduction signature. The compiler checks the cases against the signature once, including the required final case.
- A deduction signature can derive a quotation when an extension introduces the first constructor of a sort.
- Inlining a computation in a rule conclusion preserves the caller's bindings when the two computations use the same local name.
- A deduction can quote a lexical span even when no rule mentions that span. Quoted constructor names resolve through arguments captured by local functions.
- Weighted lexical proof and outcome queries preserve data sorts in categories and logical forms, including the modes of slashes.
- An interpretation over a deduction parameter is refused for its own fault beside a `deriving` clause. `interpret size [mapped=m] : K -> T` is refused because it takes no options. In a module where a family derives a class, 0.98.0 refused it as reindexing that needs a lexical deduction.
- `Model.from_file` loads a program whose `interpret` declaration writes `reindex` or `mapped` over a deduction.
- Compiling a relation leaves the numerical engine unloaded until execution.

#### Judgments, syntaxes and notations

- The search of a structural judgment has no hidden limit. A judgment whose premises make some input smaller on every cycle is searched to the end of its input, so a term of 10,000 nested applications is checked. 0.98.0 ended a search deeper than 200 premises with an execution error.
- A term matched by a judgment keeps its free variables wherever a rule writes it. An abstraction applied in an output, `M[x]`, is instantiated, and a term written under a binder has its variables moved past the binder.
- A judgment over an extended syntax uses judgments over the syntax it extends. 0.98.0 refused a premise whose sorts all come from the base as a judgment that is not declared. A premise over an unrelated syntax is refused with the sorts that no one syntax has.
- A syntax with `~>` rules has its `eq`, `normalize` and `equal_modulo` when a constant's type is a closed family of exact values that does not derive `Eq`. 0.98.0 accepted the syntax without them, so a call was refused with "unknown computation". The serialized form of such a module changes, since it holds the three computations and those they use.
- A syntax that does not build, such as one whose sort states an unknown option, is refused with one diagnostic, under the code of its own refusal, whether its elaboration, a deduction or an imported notation scope reads it first. Beside a deduction, 0.98.0 refused it under `qiec-deduction`.
- A syntax with `equations [strategy=nodewise]` compiles when its constructors come from another module: declared in an imported module, extending an imported syntax, or copying an imported sort. In 0.98.0 such a program stopped with an unlocated `ValueError`.
- A schema whose `formers` clause gives a term of the wrong sort is refused at the clause, and the message names the rule that reads it. An internal error of the kernel during a run is reported as one.
- When a call to `shift` or `occurs` omits the variable sort, the diagnostic identifies the available sorts.
- A notation nested deep does not exhaust memory. In 0.98.0 the parser's memory grew about fourfold with each level of a notation's template, so one nine calls deep ran out of memory. A pattern of depth 13 took 3.7 seconds and 4.5 GiB, and takes 0.0001 seconds and 1,629 stored characters. Relation operands, equality witnesses and typeclass theories that hold their own kind had the same fault.
- A notation with eight or more infix productions loads. In 0.98.0 the generated printer nested deeper with each production and exceeded the parser's nesting limit. Its nesting does not depend on their number.

#### Types, families and tests

- The static arguments written on a constructor with no fields are read wherever the value can stand. 0.98.0 refused `D.None[Int]` with "cannot infer static argument", in comparisons, `let`, arguments, returned values, fields and tuples alike, and its message advised that same spelling. The message gives the forms that work: `(D.None : D.Option[Int])`, `D.None[...]()` for any arguments, and `D.None[Int]` for arguments that also read as values. `Real[Fin 3]` does not, so `D.None[Real[Fin 3]]` is still a syntax error.
- `==` and `!=` compare values of a family with parameters. A family is read at its arguments, so `Option[Int]` compares and `Option[Real]` is refused for its `Real` field. A family whose recursion applies it at ever new arguments, such as one with a field `Nest[Option[A]]`, is refused with that reason. The same types can be the key of a grouped deduction outcome. A data sort may hold such values too, as in `data [type=Box[Int]]`, whether or not `Eq` is derived, and a constant whose type applies a family to arguments compares by its `eq` instance when it has one.
- An axis may be named by a family applied to itself, as in `Real[Option[Option[Color]]]`, and an axis named by a sum does not depend on declaration order. The compiler finishes on a family that holds ever larger applications of itself, and a guard's check does not depend on which of two mutually recursive families is read first.
- A derived instance at a variant accepts a constructor named `p` or `q`. Property tests generate a family that is met again at a larger argument.
- A type and a constructor of one name do not hide each other. In 0.98.0, in an imported module or through an `open`, a constructor named after a built-in type such as `Unit`, `Real` or `String` made that type unknown, and a family named after a builtin function or distribution, such as `exp` or `Normal`, made the builtin uncallable.
- The compiler accepts records and variants as type arguments to indexed families.
- A discharged entry accepts the values its declaration names. In 0.98.0 an entry over a family refused its constructors with "does not inhabit Int" unless another entry of the module took a law over the family.
- `select` accepts two Boolean alternatives, including in signature equations.
- A test calls any computation the compiler generates. `J.check`, `J.infer`, `J.explain`, `G.closure`, `G.goals`, and every other member generated when a module names it are generated for a call in a `test`, a `property`, or an `experiment`. 0.98.0 generated a member only for a call in a definition, and refused a test's own call as an unknown builtin. A test reads a variant, such as the result of `J.infer`, compares it by its alternative and the value it carries, and prints it as `Ok(x)`.

#### Python API, targets and editor

- `Model.from_file` resolves package links and keeps them for offline replay. A standalone source filename can contain a hyphen.
- `render_effect` and `render_operation` write an effect with an index parameter, such as `effect Cell[n : Nat]`. 0.98.0 raised `TypeError: not a static term`.
- `loo_compare` of subsampled estimates works with ArviZ 1.4. `loo` and `loo_compare` of a model with missing `mi()` responses return a value, where 0.98.0 raised "All tail values are the same".
- Emitted PyMC programs with an LKJ prior build on PyMC 6.5, and they read `floatX` from `pymc.pytensorf`.
- The language server checks a document that uses no other module as it is written.
- A refusal writes an effect row with the instance names the source uses (`!{random : Random}`), for `random`, `score` and `params` as for a declared instance, and also in the row of a function type. An instance the source gives no name is written as its interface alone, and internal identifiers do not appear there. `:effects` in the REPL and the hover of the language server write an inferred row's names as the source at the computation does (`!{L.world : L.World}` under `import worlds as L`).

#### Packages and source checks

- A command whose own files change while it runs neither reads nor writes stored results.
- `qvr ci source` reads a `[bootstrap]` pin at the running language surface, migrated from the surface that its `language` or `quivers` constraint states, as `qvr lock` reads the same package fetched from git or a published record. 0.98.0 read a pin written at an earlier surface as written and refused it. `QVR_CI_PACKAGES` names the directory a source check's build reads each pinned package from, at the running language surface, so a check that passes it to `qvr run --root` reads a pin written at an earlier surface. A pinned package that depends on a package of the repository under test is refused, as are pinned packages that depend on each other in a cycle. A member of a pinned workspace that nothing in the repository depends on is not listed.
- The members of a workspace share the workspace's `.qvr/packages` under every command. In 0.98.0, `qvr test` and `qvr run` looked for a member's fetched dependencies under the member's own directory, so an offline `qvr test` of a member with a git dependency failed.
- Package interface checks follow an inherited item back to the signature that declares it.

#### The migration from 0.97.0

- `qvr migrate` from 0.97.0 keeps the value of a program in the cases below, where the 0.98.0 migration changed it or reported success on source that the compiler refuses.
    - It writes the division that 0.97.0 performed on `probs` in `Categorical`, `Multinomial`, `OneHotCategorical` and `RelaxedOneHotCategorical`, and on the `weights` of `MixtureNormal`, at every such argument, including undeclared data, gathered rows and lists with a computed entry. In a morphism initializer, literal weights whose shares have no finite decimal, such as `probs=[1, 1, 1]`, are migrated to the `logits` of the same law, and a zero weight among such shares is refused at its line, since it has no logarithm. A name bound to a list that sums to one, and a `softmax` that an `experiment` binds, are left as written.
    - It divides the start weights of a scan that sums its state out by their sum, as 0.97.0 did. With the 0.98.0 migration, a program with other start weights migrated without a message and was refused when it ran.
    - It converts the positions of a `topk` record that is used whole, and migrates `m[j, 1]` with `j : Fin 2` to `m[int(j), 1]`.
    - It keeps the value of a composite that ends in another draw. For `define both = e >> h`, with `e` drawing a class and `h` a real number, the 0.98.0 migration converted the value of `h` with `int(...)`: in one run `a / 2.0` was -0.3122 in 0.97.0 and 0.0 after that migration.
    - It reads an exported declaration with documentation above it as the declaration it exports. The 0.98.0 migration did not see a documented exported object and could declare a second one. It also writes `Nat` for a position slot of a deduction with a doc comment, where the 0.98.0 migration left the slot `Int` without a message, or refused the file it had written.
    - It keeps a doc comment, a pragma or a block comment that opened an indented body as an ordinary comment, which is how 0.97.0 read it. It writes a skipped comment that opens the body of a documented declaration as an ordinary comment, where the 0.98.0 migration turned a program with `#{ ... }# let x = ...` there into one that read the `let`. It keeps a block comment that opens a body where 0.98.0 reads one there.
    - It refuses, at its place, an object or symbol named `Complex` where it is used, a rule variable that has the name of a constructor in scope, and a binder named `true`, `false` or `unit`.
- `qvr migrate` from 0.97.0 migrates the sources below, which the 0.98.0 migration refused.
    - A program with a doc comment and a finite domain parameter, and a documented abstract `family` item that an axis ranges over.
    - A program with a static size, such as `pick[n : Nat]`, that another program draws at a written size and whose class it reads by position. The 0.98.0 migration took the class at `Fin n` and at `Fin 3` for one value at two types.
    - A call that runs a program at the elements of its domain or at an observed table, where a table of integers is converted: `law[S, Time, Time](order, ...)` becomes `law[S, Time, Time](from_int[Fin Time](order), ...)`.
    - A program whose `let` binds an observed class to an integer: `let code = codes[t]` becomes `let code = from_int[Fin K](codes[t])`. A scan's cell that cannot name the number of classes takes it as a static parameter `K : Nat`. A draw of a program given that parameter is refused at the draw, which must list the number of classes. The migration notes each observed integer it types as a class: an integer outside the classes had log density `-inf` in 0.97.0 and is refused as the program runs.
- `qvr migrate` from 0.97.0 quotes an undecided effect law with a doc comment in its remedy, where the 0.98.0 migration quoted the doc comment.
- `qvr migrate` migrates each unit of a run once. In 0.98.0 a unit read by several others was migrated again for each, which on a long chain of imports made the run many times longer.

### Added

#### Deductions, judgments and relations

- `D.SearchOrder`, a family beside `D.WitnessResult` with the constructors `Earliest` and `Latest`. A bound of a Boolean deduction provides it too, as `K.SearchOrder`. `Latest` makes a certificate search take the open item that arrived latest first, so it follows one alternative to its end before the next. Under budgets, an item that has spent less is still taken first. For a goal with two alternatives at each of 12 heights, a work limit of 1,000 proves the goal with the latest item first and leaves it unfinished with the earliest first. A refutation by a completed search is the same in either order, and chart queries take no order.
- A QVR computation can call a structural judgment's `infer`, `check` and `explain` operations. `J.infer` returns `Ok` with the first solution in rule order, or `Err(f)` with `f : J.Failure`, a value that holds the rules and premises on the way to one reason and the terms that clash. `J.check` asks whether any derivation proves the stated result, and `J.explain` takes the same arguments and returns `Ok` or the failure. `J.Failure.show(f)` is the failure's text. Rules are constructors of the finite family `J.Rule`, so a misspelled rule is refused and a `case` over them is checked for coverage. A judgment fails on a variable whose index lies outside its context, a negative index included: `J.check` is false and `J.infer` is an error value. Every operation on terms leaves such an index in place, since it names no variable.
- A relation can take static sizes, index states by fixed-length vectors and use arithmetic or pure calls in its guards.
- A fold can consume a constructor with hidden field types or a row of proofs indexed by the deduction's sort.
- An operation of a reindexed interpretation can read the indices of the proof constructor it interprets when its types do not mention them. `define word[i : Nat, j : Nat]() : Reading(Entity)`, assigned by `axiom NAME = word` under `interpret reading [reindex=Sem, mapped=ty] : Pairs -> Reading(ty)`, receives the endpoints of the word's span. The operation's static parameters begin with the constructor's full telescope, in order and at its sorts, and its types determine any parameter after those. A telescope that does not fit is refused at the clause with both telescopes named.

#### Programs, effects and distributions

- A parameter may range over any of its draw's axes, in any order. With `|N| = 2` and `|C| = 4`, `observe y : N <- Normal(loc=u, scale=0.5) [over=C]` accepts `u : Real[Fin N]` and `u : Real[Fin C, Fin N]`. No transpile target writes such a parameter yet, and each refuses the program.
- A program can end in a case analysis or a binding that matches a record or constructor. Another program that draws it, as in `let t <- program part(p)`, and a definition that calls it, as in `define out = part(v)`, receive the result of that final computation, as the body written in place gives it. A draw of such a program over a plate is refused with its reason. An unhandled abort gives a replayed trace zero density.
- An independent program draw can call pure computations and sample a declared scalar distribution. Each run has its own result, including when that result is a record. Repeated axis names preserve the separate run and sample dimensions.
- A distribution value can carry a batch of parameters through a module interface. An observation can score the batch in one operation.
- A declared clock on `extended_positive` can assign probability to never finishing. The generated checks include the atom at infinity.
- `ordered_window_sum` can start with one accumulator per query. A second batch continues the sum of the first in event order.
- The axis reduction `median` computes the middle order statistic or the average of the middle pair exactly on rational inputs.
- An unrestricted handler clause can resume for each element of a list. The checker distinguishes a closure's captured resources from other bindings in scope.

#### Command line and Python API

- `qvr ci provenance-check FILE...` checks provenance declarations before their release exists, with the checks of `qvr ci plan` and without a tag or credentials. It computes the relation and the change that a pair omits, prints the completed declaration, and refuses a stated value that differs. The files need not be listed in `[provenance].claims`.
- `qvr ci source --member NAME --prepare DIR` stages, locks, fetches and builds a member into a directory, and `--prepared DIR --share K/N` runs share K of its tests from that directory, on another machine as well, so one source check can be divided among jobs. The shares hold every module file and the `checks` directory exactly once and are balanced by declared tests. `--prepare` prints the shares and writes them as the `shares` output under GitHub Actions. A directory prepared for another commit, member or Quivers version is refused.
- `$QVR_SURFACE_DIR` names the directory that holds the migrated copies of packages written at another language surface.
- `quivers.qiec.finite_refutation` provides the certificate `FiniteRefutation` and its checker `refutation_defect`.
- `quivers.incremental.engine_parts`, `dependency_identities` and `required_distributions` give the parts of the engine identity.
- `quivers.qiec.render_telescope` and `render_sort` write a static telescope and an index sort as the source does, and `mention_telescope` mentions a telescope in a diagnostic phrase.
- `trace` of a batch of matrices transpiles to PyMC.

### Removed

- **Breaking:** `D.Chart`, `D.chart_nil` and `D.chart_cons`, the family of chart cells below a deduction `D` that a chart computes. A deduction has no generated `Chart` family: no query took or answered one, and all three names are gone from `PROGRAM_MEMBERS`. `D.closure` lists a deduction's items with their weights, as a `D.WeightedItems`. An atom or item constructor of a deduction may have the name `chart_nil` or `chart_cons`.
- **Breaking:** `quivers.qiec.DeductionBooleanChart` and `quivers.qiec.DeductionQuotient` are replaced by `quivers.qiec.DeductionChart`, which describes a chart in any semiring, taken modulo a deduction's structural laws, and whose serialized tag is `deduction-chart`. A stored core module that holds a `deduction-boolean-chart` or `deduction-quotient` handler does not load; compile its source again.

### Migration

- `qvr migrate` reads a package outside the run, which it migrates in memory and never writes, at the surface that package's manifest names. If the manifest names none, it is read at the earliest release its `quivers` range admits, when that is later than `--from`, and otherwise at `--from`. A package that is already at the target's surface or later is read as it stands, and one that does not parse there is refused with its place. A package whose manifest admits only the target's release, but whose text predates a change of that release, is refused at its place as well; migrate that package first.

#### From 0.98.0

- `qvr migrate` rewrites each finite codomain that does not hold what its program returns: to `Real 1`, `Int`, `Bool`, a declared type or a factor of a product. Where only the data fix the number of classes, the program returns `int(z)` at `Int`. A vector draw that took its length from the rewritten codomain gets `[over=X]` or its entries. Every other source keeps its spelling.
- A program over a type is rewritten at its own header when a definition or a draw makes the instance. A program drawn at its caller's type parameter gets the instance's space in both headers. Two instances that return different elements at one factor are refused with both types and lines, since one codomain cannot hold both.
- The migration writes a finite codomain at the declared name of a record inside the returned type, as in `-> Result[Problem, Option[Jump]]`. A returned type that no codomain can hold is refused with the remedy. Where a `family` is defined as the returned type, the refusal lists the families the file defines as a type and asks for the codomain to be written as the type's name at its arguments.
- The migration declares, with the types that 0.98.0 gave them, the parameters of a multivariate law that a program returns at `Real 1` or `Complex 1`. It refuses a program whose header lists its domain parameters without types.
- The migration writes `[budget=201]`, the bound that 0.98.0 searched to, on each judgment that checks a lexicon and needs a budget.
- `qvr migrate` writes `D.SearchOrder.Earliest` at each call of `D.Certificate.search`, so every search finds what it found. It refuses a search used as a function and a quoted search without an order, with the place and what to write instead, and notes a string that names the search in meta code.
- `qvr migrate` refuses a file that names `D.Chart`, `D.chart_nil` or `D.chart_cons` of a deduction it declares, at the reference. No query took or answered such a value, so there is nothing to rewrite it to.
- A program that binds a law of terms by `let`, as in `let law <- D.law(code)`, and samples it is not rewritten, and runs. A draw or an observation of such a law over a plate, and a `Mixture`, `Restrict` or `Truncated` of one, are also left as written: `qvr migrate` reports the compiler's refusal at the step and exits with an error. 0.98.0 compiled these and failed to draw or score any of them. A latent marginalized over such a law is summed; 0.98.0 ran only when given a term for it, and that term is refused.
- The migration refuses a file at a boundary probability written for a relaxed law, at a binder named `true`, `false` or `unit`, and at a constraint whose index value is also a schema variable. A new name or a new constraint would change what callers and data write, so the file is left for its author.
- The migration refuses a file whose meta-phase declaration takes one of eight names the meta library uses as of 0.99.0, such as `FoldCases`, at the declaration.

#### From 0.97.0

- The migration keeps the class of a program that observes one at a parameter and returns it, where its codomain holds the class, and reads the result through `int(...)` in every caller that needs an integer: a call, a `<- program` draw, or a run under a handler, in the same file or another. Where the codomain does not hold the class, `Real 1` included, the program returns the integer. The integer is bound after the observation unless a step before it reads the name, so a composed program still runs its next kernel at the class.
- The migration normalizes the weights of a `MixtureNormal` in a computation, so a migrated program keeps its 0.97.0 value. Migrate 0.97.0 sources with this release: the 0.98.0 migration left several forms of `probs` and `weights` unchanged.
- The migration writes a table over an `alphabet` of a signature and a `Fin` axis with the alphabet's axis first, as in `Real[M.Component, Fin m]`, which is how 0.97.0 stored it for every instance. The 0.98.0 migration refused the functor.

### Known issues

- A learned kernel of `Uniform`, `LogisticNormal`, `Horseshoe`, `RelaxedBernoulli` or `RelaxedOneHotCategorical` reads its network differently on the two runtimes, so the checked module and the compiled class can score differently. The compiled runtime, which inference uses, has the intended reading.
- A tensor indexed by an element of an object, where another object has the same size, can be read along the wrong axis.

## [0.98.0] - 2026-12-25

### Added

- A functor's parameter may be a deduction bound: `module F(K : Deduction[W = I] extends S)` is checked once at `S` and applied to any deduction that extends it, `F(D)`.
- `interpret n : K -> T` over a functor's deduction parameter. It is checked at the functor, with a clause for every rule and structural law of the bound and for `axiom fact`. Each application gives the interpretation of its argument, with the clauses for the rules, laws and lexicon the argument has. An argument with a rule, law or lexicon the clauses leave out is refused where the functor is applied, and the functor's interface lists the rules and laws it covers beyond its bound.
- `D.Item.fold.S[R](cases.., other, x)`, the fold over a deduction's items with a case for each constructor the signature `S` fixes and one for every other item. It has one type at a deduction and at a parameter bounded by `S`, so generic code can call it.
- `D.StructuralPosition` and `D.StructuralSubstitution` are families of every deduction with finite witnesses, with or without structural laws, and a deriving clause may name them.
- A constructor field of a declared family may have the type of a family a deduction generates, such as `D.Item`, for a deduction or a module parameter. A class derived for the holding family derives its instance there.
- A finite type can serve as a tensor axis. Its elements index that axis. For instance, if `w : Real[S]`, a draw from `Categorical(probs=w)` has type `S` and can select an entry of `w`. `int` gives the position of the element in the enumeration of `S`.
- Finite sums have injections `inj[k](x)`. Concatenation forms a sum of the axis types, and flattening forms a product. `reindex_axis[U](x, axis=k)` changes the type of an axis of the same size, keeping its entries in order.
- A signature may require a finite family with `family T : FinSet`. A functor may share an alphabet between its arguments with `S with alphabet A = P`, use the cardinality of an abstract alphabet in a size expression, and pass a functor application as a module argument.
- A program can use a type applied to static arguments as its domain or codomain. An object can be a space of complex vectors, written `Complex n`.
- A law of a signature can state a condition and a tolerance. A module with parameters can declare tests and properties for its instances. `qvr test` reports the laws it checks and identifies assumptions.
- First-order translation specializes generic handlers and translates their return and operation clauses. Operations with a function type that still depends on a declaration binder run on the reference machine. Translation reports `qiec-open-operation` at the request.
- A handler may take static parameters. `declared_payloads` gives the payload types of instances of a unary effect in a closed effect row. An effect law may be marked `assumed`.
- Rules of a deduction can compute the values in their conclusions. A guard can match products, refer to constructors and call a recursive computation whose termination the checker verifies. A deduction can impose a budget on applications of a rule and normalize terms using unit laws.
- A lexical deduction exposes its span proofs. A syntax can inherit declarations by refinement. The constructors, sorts and guards of an inherited rule are interpreted in the extending declaration.
- `invoke_entry`, `sample_program` and `run_program` accept `record_trace`. An observer can inspect events as the program runs without keeping the whole trace.

### Changed

- **Migrate sources before loading them with 0.98.0.** In constructor and operation declarations, `C : A, B -> T` takes two arguments and `C : A * B -> T` takes one pair. The latter spelling took two arguments in 0.97.0. `qvr migrate` reads the old arity with the old parser. It also preserves the grouping of products and updates factor cases, relation binders and schema binders.
- The order of axes in a tensor type specifies the layout, including when a functor abstracts over the axes. `Real[A, B]` and `Real[B, A]` give different orders for distinct axes even if the cardinalities agree. The migration checks selections, tabulations and reshaping operations against the old layout.
- In QVR, `qvr migrate` rewrites `LKJCorrelationFactor` as `LKJCholesky`. Both names denoted the law of a Cholesky factor in the native runtime. In 0.97.0 the Stan, NumPyro, Pyro and PyMC renderers selected a law on correlation matrices for the former name. The Python morphism `LKJCorrelationFactor` remains available.
- A kernel draws a value of its declared codomain. Class draws, observations and marginalization bind elements of the class type. Where a program performed arithmetic on a position, the migration makes the conversion explicit.
- `Categorical(probs=p)` requires probabilities that sum to one. For unnormalized nonnegative weights, use `normalize` to divide each row by its sum. The migration rewrites literal probabilities and some of the computations that used the implicit normalization of 0.97.0. Migrate 0.97.0 sources with 0.99.0, which normalizes every argument that 0.97.0 divided by its sum.
- Each round of chart construction adds new derivations to the previous chart. A program that reads a chart by position can thus observe a different listing order. The migration identifies these reads for review.
- A package can state its language version in `package.language`. Lockfile format 5 records the language version and surface of a dependency. The resolver migrates fetched sources to the compiler's language version, and a publisher records the language of the released sources. A git dependency needs a language version or a lower bound on `quivers`.
- The program schema `qvr_program_3` records whether a declared value type carries counting measure. To compare a program with an earlier version, extract both schemas with the same compiler.
- In Python, `Context.var(sort, index)` and `Context.type_of(sort, index)` count only variables of the indicated sort. For instance, binding a proof leaves the index of a term variable unchanged.
- In Python, `VectorisedObserve` takes the number of batch dimensions as `array_batch_ndims` in place of the flag `array_is_batch`. `quivers.testing.law_at_instance(module, text, *, syntax=None)` takes a `SignatureLawText`. The `quivers.testing.Json` alias has been removed.

### Fixed

- A slot filled by a variable that is itself a premise or conclusion, such as `X` of `X, imp(X, Y) |- Y`, holds an item in generic code over the signature.
- A signature that derives a class and leaves open a slot that an extension fills with data no longer fails with an internal error.
- A refused argument of a call is reported with the name of the parameter it is for, and a refused case of a derived fold with its constructor, as in `argument 2: expected Real, got Int, for the case of constructor 'Node'`.
- A draw through an alias of a learned kernel now uses the same weights and output shape as a draw through the kernel itself.
- A checked program now reads every coordinate of a product input. When a row packs a finite index alongside real coordinates, the program checks that the index is integral and within bounds.
- Conditional distributions over finite product domains now read each row of coordinates as one row-major table index. Previously the compiled runtime read each coordinate as a separate input, so it could score a single draw multiple times.
- The tensor compiler now scores each intermediate draw in a composition of kernels at the value given for that site. In 0.97.0 the compiled `prog` in the scan-binding migration test scored `prior >> likelihood` as one site and missed the given draw from `prior`.
- The tensor compiler now scores every coordinate of a vector observation whose distribution parameter is computed in a `let` binding. In 0.97.0 the compiled `cell` in `scan_cell_reads_matrix_data.qvr` scored a single coordinate.
- A draw or observation over independent axes uses the parameters at each position. A scan over a program cell includes the scores of the observations in the cell. Marginalization accounts for each observation in the scope of the latent variable.
- Scalar and vector pushforwards give observations outside their image zero density. Stick breaking retains a positive final coordinate even when the preceding coordinates sum to one in floating point.
- A categorical logit of negative infinity gives the corresponding class zero probability. Each row must contain at least one finite logit. The reference machine retains finite log probabilities even when exponentiation would underflow.
- In a grouped `marginalize` block, the tensor compiler now normalizes each observation’s distribution before summing over classes. For instance, in 0.97.0 each `HalfNormal` observation contributed the log density of a normal distribution at each class, omitting a term of `log(2)`.
- A conditional `LogitNormal` now scores each draw at its value in the open unit interval. The compiled density previously clipped values within `1e-7` of either endpoint.
- Kumaraswamy log densities retain precision near zero and one in the reference machine and in compiled programs.
- Edward2 uses `CholeskyLKJ` to score the factor. Its previous score omitted the Jacobian of the change of variables. The WebPPL density includes the normalizing term that varies with concentration.
- An index passed to a generated model is checked against its finite type. For shared PyMC data the check runs when the model is evaluated. WebPPL draws from half-normal, half-Cauchy and half-Student distributions have nonnegative support.
- The parser indexes line starts once per source. A build can reuse the checked bodies of imported modules, and the migrator shares the interpretation of a file across rewrites.
- A reused module body retains the meaning of its free names. Generic code is checked at its signature, including in incremental builds. Diagnostics for an imported definition identify its source and, where relevant, the application that caused the error.
- An exact test over `std.semiring.Tropical` can use infinity as the additive identity. The evaluator computes with extended rationals and rejects indeterminate operations such as subtracting an infinity from itself.
- `Program.log_prob` checks that the requested output has a density. In 0.97.0 a deterministic final map could give a score of zero at every output.
- In a formula with `mi()`, the completed column is read at the positions of both observed and missing rows.

## [0.97.0] - 2026-12-22

### Added

- A marginalized chain's cell may take its entries over a static binder of its own, as in `program step_cell[Saccade : Nat, State : Nat](k, z_prev) : Saccade * State -> State`, for a finite or a Gaussian chain: the tables the cell reads by the entry, as `logits[k, z_prev]`, fix the binder from the tables the scanning program passes, as the first state's distribution fixes the number of states. More generally, an axis that a class-valued name reads (a finite domain parameter, a marginalized latent, or a class-valued draw) has that name's object's extent: `levels[z]` with `z : Class` and `object Class : FinSet 2` reads `levels` as `Real[Fin 2]`. The entry's value stays an `Int`, so `int(k)` and arithmetic on it are unchanged.
- An item slot can hold data: `String`, a declared family that is first-order data of one type, or an object sort of a term syntax none of whose terms contain a sort an equation of the syntax acts on, such as `constructor hyp : Formula -> Item`. A term of a syntax with binders is held up to the names of its bound variables: a rule writes a binding argument as a scope, `All(x. M[x])`, matches a body with a higher-order pattern, and instantiates it with `M[t]`. Rules match data as programs write it, with constructor applications, nullary constructors, string literals and pattern variables for the parts, and an atom's slot holds a string wherever a pattern puts a string literal there, and data wherever a pattern applies a constructor of a type some declared slot holds. A constructor the deduction's module declares is written by its name, `Conj`, or through its type, `Formula.Conj`; one imported from another module is written through the import, `need(P.Conj(A, B))`, and an unknown member is refused. Two items are one exactly when they are built alike, with strings compared by value, and every engine keys items this way: the chart, the closure, finite certificates, the weighted goals and the agenda engine. `G.show` renders each data constructor labelled by its family and each string quoted with its quotation marks and backslashes escaped, so two items render alike exactly when they are one. `Real` is refused because its equality is not reflexive, and a real payload belongs in the item's weight; `Bool`, `Nat` and a sort whose terms an equation of its syntax may equate are each refused with the reason. A functor can state its rules once over a parameter's formula family, as `constructor hyp : F.Formula -> Item`. Generic code over `Deduction extends S` reads and builds the items of a signature whose constructors hold data, with each data slot at its type.
- A deduction's weighted fact list has a fold, `D.WeightedItems.fold[R](algebra0, algebra1, xs) : R`, the fold `deriving (Fold)` gives a declared list: `algebra0 : Unit -> R` answers `D.weighted_nil`, and `algebra1 : D.Item * D.W * R -> R` a cell from its item, its weight and the fold of its tail, so a program reads a closure without recursing over the list. Naming the fold provides the list, as naming its constructors does. Generic code over `Deduction extends S` calls `K.WeightedItems.fold[R]` with `K.W` abstract, or the fixed carrier under `Deduction[W = I] extends S`, and an algebra of the wrong type is refused where it is written. Naming the fold of a deduction that provides no fact list, or declaring a computation of its name, is refused at the first use. `qvr migrate` deletes `deriving (Fold) for D.WeightedItems`, or `Fold` from a list of classes, for a deduction the file declares, since the provided fold computes what the derived one did.
- `G.goals(facts)` and `G.closure(facts)` settle a deduction without a lexicon over weighted facts and list its derived start items, or every derived item, with the semiring sum of each item's derivations. A lexical deduction takes the tokens first.
- An `interpret` declaration over a deduction whose proofs are finite certificates folds each certificate with one clause per rule, `axiom fact` for a fact leaf and, for a deduction with a lexicon, `axiom lexical` for a lexical leaf. An operation takes the premise values in rule order, optionally after the rule's bindings. A deduction with structural laws needs a clause per law, which states how a step acts on the value it converts.
- Transpile targets implement the kernel primitive `quote_string`, which renders a string as a quoted literal with its quotation marks and backslashes escaped; deductions use it to render items that hold strings.

- A deduction can be taken modulo the equations of a theory. A `view` whose codomain is a deduction signature sends the theory's sort to `Item` and each operation to a linear item template, and naming the view in an `extends` line beside that signature makes the image of every equation a structural law of the deduction's items. Each law keeps its name and the theory that declares it. The chart keeps one entry per class of items, and a premise matches an item once for each distinct way of matching its class, so a law applied and undone adds no derivation and no weight, while equal-labelled occurrences and distinct rules keep their contributions. Under an operation that is both exchangeable and associative, a premise argument that can only be one element of the class, such as `given(X)` in `with(given(X), R)`, is matched against each distinct element before the rest of the class is built, so a premise whose element a bound variable fixes costs the size of the class. Weights in every semiring are computed on the agenda, with gradients, and on the checked chart. A rule that derives an item equal to its premise up to the laws counts as a cycle, so such a deduction needs a semiring with a guaranteed fixed point. Laws must be permutative: exchange and associativity are accepted, and a unit law, idempotence or absorption is refused with its name and theory. A view goes on a deduction's `extends` line; a deduction signature that names one is refused, since a signature extends deduction signatures only. A class with more than 100,000 top decompositions stops the run with the class and the limit. Finite witnesses record each structural step a rule application uses, with its law, direction, substitution and position, and the checker replays them. A guard may read only natural-number coordinates of such a deduction. An interpretation of its proofs, or an index map over its items, is refused with the unmet law and its theory unless the checker establishes the law. Editor hovers and the REPL's `:info` list the laws of a deduction or a view. Transpilers report a capability diagnostic.
- A rule of a Boolean deduction may conclude with a variable that no premise binds. Such a variable is schematic: the rule stands for its instances at every term of the variable's sort. `D.Certificate.search` runs such rules by unification, admitting items with metavariables up to renaming, and proves a ground goal by the first admitted item it is an instance of; the certificate instantiates every metavariable the goal leaves open at the least closed term of its sort, and `D.Certificate.check` replays it. A refutation is returned only when the closure finishes. Under structural laws a schematic variable is admitted at a sort the laws neither rewrite nor contain, and search unifies modulo the laws. A weighted semiring, a `depth` bound, a schematic `Int`, a guard or arithmetic on a variable that may hold an open term, hypothetical premises, a sort with no closed term, a schematic variable instantiated as a body, and a chart query on such a deduction are each refused with the reason. A variable is open only when every premise occurrence of it lies in an argument some item may leave open.
- A rule binder `T : Sig.S[N]` ranges over the terms of a syntax sort whose free variables all lie below the number `N`, which states the eigenvariable condition of a sequent calculus that counts its eigenvariables: the rules that pick a term, the left rule of a universal and the right rule of an existential, are scoped, and the rules that introduce `Sig.S.var(N)` move to `N + 1`. A premise may bind `T`, and the chart, the closure, certificate search and check, and the agenda engine check the scope; otherwise `T` is schematic, and search carries the scope on its metavariable, lowering the scopes of the metavariables a binding holds. The span and elimination planners and the Boolean chart for foreign queries refuse a scoped rule. The scoped sort may have variables only through another sort, as a formula has those of its terms, and a variable written as the body of a scope, `x. M[x]` or `M[T]`, is scoped as the abstraction, its body's free variables below `N` plus the variables it abstracts. A bound the rule does not use or no premise binds, a bound that is not a number or may stay open, a sort none of whose terms can hold a variable, a scoped variable written with different numbers of values, and a scoped sort outside a rule are each refused with the reason. A premise that writes `S.var(I)` for a sort no constructor of its syntax binds is refused with the reason: such a sort has no variables.
- Work modulo a deduction's structural laws spends the fuel of the run that asks for it: certificate search, certificate check and the elaborated closure charge each class member a decomposition reaches, each law step tried and each match attempted, so a test's fuel bounds a search through a large class and ends it as "did not finish within N steps". An operation whose laws are its associativity, its commutativity or both has canonical members computed by flattening and sorting, decompositions generated as splits of its flattened arguments, and normalizations built by rotations and adjacent exchanges, so a premise that picks one hypothesis out of a context of n takes n splits rather than 2^n - 2; other permutative laws keep the enumeration, bounded by the class limit and the run's fuel.
- In a premise, an instantiation of a rule variable at distinct variable terms abstracts the matched term at those variables, including variables free in the item whose index an earlier premise or position fixes: `has(N + 1, P, M[Logic.Term.var(N)])` binds `M` to the matched formula with every free occurrence of `var(N)` made its parameter, so a conclusion `All(x. M[x])` generalizes exactly that variable. The form means that `M` has no free occurrence of the abstracted variables, the eigenvariable condition of the generalization rule, so from `q(var 0, var 0)` it derives `∀x.q(x, x)` and never `∀x.q(x, var 0)`; at variables the scopes around it bind it is a higher-order pattern. The closure, certificate search and check, and the agenda engine agree, the agenda engine solving an abstraction whose indices another premise binds once the join is complete. Certificate search over schematic items abstracts a term only when no metavariable in it may stand for an abstracted variable; otherwise it keeps the instances that avoid them, and a closure that finishes without the goal is `Incomplete`, not `Refuted`. Before its body is bound, a premise instantiation at a term not written as a variable, at a variable whose index nothing fixes, or at one variable twice is refused with the reason.
- A pattern argument `N + k`, a number variable plus a numeral, matches a number of at least `k` in a premise and binds `N` to the number less `k`, and in a conclusion is `N`'s number plus `k`. In a rule schema, a parameter plus a numeral is the numeral of the sum. Written in a slot that holds no number, it is refused.
- Generic code over `Deduction extends S` can query the deduction it is given. The bound states the members every deduction provides: the weight sort `D.W`, abstract, with `D.W.zero`, `D.W.one`, `D.W.plus` and `D.W.times`, which compute in each deduction's own semiring; the fact list `D.WeightedItems` with `D.weighted_nil` and `D.weighted_cons`; and the queries `D.goals` and `D.closure`. The bound `Deduction[W = I] extends S`, at a computation's module parameter, fixes the semiring: `D.W` is the carrier of the instance `I`, only a deduction running in `I`'s algebra on that carrier matches, and a Boolean instance adds the finite witnesses, `D.Certificate.search` and `D.Certificate.check`, so one proof search runs on every Boolean calculus extending `S`. Naming a witness member under any other bound is refused with the bound to write. An atom of `S` named as a family of the bound, `W` or `Certificate`, is the atom where a value is read and leaves the family and its members stated; one named as a provided value such as `closure` is refused where `S` declares it. A deduction with a lexicon or with learned weights matches the bound's items, and a call of a fact query on it is refused, since its queries take the tokens first or carry its parameters' effect. Both bounds type a computation's module parameter only: a functor takes modules and a deduction is not one, so a functor parameter bounded by a deduction signature is refused where it is declared. This change needs no rewrite of existing sources.

- A syntax whose terms can name a variable other than as a variable of a sort `V` generates `Σ.S.clashes.V(t, index)`, whether the variable `index` occurs free in `t` as a variable of another sort or at an argument of an index sort, where substituting a term of `V` for it would leave an ill-sorted term.
- A signature law over carriers whose values cannot all be listed (`Int`, real numbers, tensors and records of them), over a sort that stands for more than one type, or over computations generic in static binders is tested at each matching module. The law is typed at the module, each free `Nat` binder is instantiated at 1, 2 and 3, and both sides run in exact numbers at the values a `property` variable of each type ranges over: every assignment when all are finite and number at most 10,000, otherwise 100 assignments drawn from seed 0 and divided over the instantiations. A failing law is refused with `signature-mismatch`, naming the instantiation, the shrunk assignment and both sides' values. A law that can be neither checked nor tested is refused with the reason: a variable of two types at the module, a free binder that is not a `Nat`, sides of two types, a variable with no generated values, an effectful operation, or a side with no exact value. `load`, `loads`, `qvr check`, `qvr test` and `check_signature_laws` decide alike.
- `LawReport` has `status` (`checked` for a law decided at every assignment of finite carriers, `tested` otherwise), `cases`, `exhaustive`, `seed` and `instantiations`. `qvr test` prints one line per law before a module's tests, and `ModuleReport.laws` and the `laws` entry of `qvr test --json` carry the reports. `quivers.testing.law_at_instance` tests one law at a module.
- A `property` variable may have a closed record type, generated, enumerated and shrunk field by field (`RecordGenerator`); a record value prints as `{a = x, b = y}` and compares by its fields.
- `int(v)` of an element of a finite type (an enumerated object, an index sort, a closed family, a product, record or variant of finite types) is its position on the type's axis, the position at which `xs[v]` reads a tensor over the type. A binder over an axis has its position, an abstract `alphabet` of a signature included, so a functor reads a tensor over its parameter's alphabet by position with `select(int(c) == k, xs[c], 0.0)`. `int` of an `Int` is the identity, also in exact numbers.
- A `data` sort of a `syntax` may state the type of its values, `Index : data [type=Int]`, with `Int`, `String` or `Real`. Such an argument is plain data: shifting, substitution, instantiation of a binder and both deduction engines leave it as written, where an `index` argument is a reference to a variable that they renumber. With a vocabulary, `[type=Int, vocab=[0, 1, 2]]`, each literal of the vocabulary must be a value of the stated type. Stating `Nat` or another type, stating a type on an `object` or `index` sort, and a vocabulary literal of another type are each refused at the sort.
- A relation of a signature may name its weights by a family of the signature, `weights : Parameters`, which each matching module defines as the record its arcs use. Generic code holds the weights as that family: a query takes them as a `P.Parameters`, and a Markov relation's expected counts are one too. A recipe over such a relation has the family as its weights when its other operands have none; combining the family with weight fields or with another family, `instantiate` over it, and abstract weights of a logprob relation are refused with the reason (`qiec-relation-signature`).
- `quivers.qiec.serialization.to_shared_data` writes a QIEC graph as a table of its distinct tuples and records, each written once and referred to by index, and `from_shared_data` reads the table in one pass, returning the graph with those subterms shared. A program's kept lowering is stored in this form, as data that runs no code when read.

### Changed

- A tensor read by a class-valued name at an axis of another extent than the name's object is refused, where it was read by the index: `levels : Real[Fin 5]` read as `levels[z]` with `z : Class` over two classes is refused with "'levels' is read at axis 0 by 'z', an index of 'Class', whose extent is 2, but that axis of 'levels' has extent 5" at the read, and a scan cell reading a table the scanning program passes at another extent is refused at the apply step with "the scan passes 'logits' with extent 3 at axis 0, but the cell 'step_cell' reads it by 'k', an index of 'Position', whose extent is 1". A data input read by such a name takes the object's extent instead of an extent read off the data, so a datum of another length is refused when it is given: the reference machine reports "argument 1 (levels) does not inhabit Real[Fin 2]" and the compiled runtime "host datum 'levels' has shape (3,), but the checked program reads it at type Real[Fin 2], of shape (2,)", naming the step that reads it.
- SciPy (`scipy>=1.14`) is a runtime dependency, installed with Quivers rather than through the `dev` or `targets` extras, since the Gaussian Markov random field and stationary laws, the sparse kernels, signal filtering and the AGM bound of a join call it when they run.
- `qvr check`, `qvr test` and every command that checks a program keep a program's checked lowering for the command and in the project cache, keyed by the program's text with every module it imports, the names it is lowered under, the relation tables it reads, and the engine identity. A later command on an unchanged program reads the lowering; an edit, another engine, or an entry that does not read lowers again. A module with typed holes is not kept, and `--no-cache`, on `qvr check` as on the other commands, keeps lowerings for the command only.
- The serialization round trip of a QIEC module is confirmed where the module leaves the process, by `quivers.qiec.serialization.exported`, which every writer of a module to a store uses, rather than at every lowering.
- A value outside the vocabulary of a `data` sort is refused: a literal where a program applies a syntax constructor, a `case` branch matches one (a branch that could never match) or a rule pattern writes one, with its location, the sort and the vocabulary, and any other value where it becomes a structural term. An option of a sort other than `dim`, `vocab` and `type` is refused with a did-you-mean diagnostic. `qvr migrate` deletes the options v0.96.0 ignored, and refuses a `type` option, which it also ignored, naming the two readings to choose between.
- The rule presentation of a syntax reads the value type of a `data` sort as programs do: a sort without a stated type or a vocabulary holds `String` values in a scoped interpretation of its terms, which the interpretation inspects as it does a program's strings.
- A deduction that declares an atom, binder or item constructor named `weighted_nil`, or another value a program names below the deduction, is refused where the symbol is declared, with the member and the remedy, rename the symbol. `qvr migrate` refuses such a symbol where a deduction or deduction signature of the file declares or applies it, with the rename to make.
- An instantiation `P[t]` whose body names a parameter other than as a variable of the parameter's sort, as a variable of another sort or at an argument of an index sort, is ill-sorted there and has no instance: the rule does not fire at that binding in the closure, the agenda, goal-directed search, or the certificate checker, and a premise `P[x]` does not match a value that names `x` that way. The closure kept such an occurrence in place and goal-directed search replaced it, so the two engines derived different items from the same facts.
- `deriving (Fold) for D.WeightedItems` on a deduction's fact list is refused at the first use of the fold, since the deduction provides `D.WeightedItems.fold` itself; remove the clause and call `D.WeightedItems.fold`.
- `D.Certificate.lexical` is generated only for a deduction with a lexicon, since a deduction without one has no lexical occurrence to record. `qvr migrate` refuses a reference to it on a deduction the file declares without a lexicon, with the line and column and the replacement, `Certificate.fact` or a lexicon whose entries the certificate records.
- A program that draws from a program whose call has no compiled form (a recursive call, or a call of a template the first-order translation refuses) loads, runs on the reference machine and passes `qvr check` instead of failing to load. It has no compiled steps, so a fit on the compiled runtime refuses it with the reason located at that call. `qvr check` prints the reason as a `note[checked-program]` at the call, for this program and for every other program that runs as its checked computation, and `CheckedProgram.refusal` holds it.

### Fixed

- A marginalized chain's block may read a table of the scanning program at the marginalized state in a `score` or a `let`, as its draws already could: `score after = tails[k, z]`, or `let center = centers[z]` then `observe landing <- Normal(loc=center, scale=1.0)`, in a cell `program step_cell[State : Nat](k, z_prev) : Position * State -> State`. A table the cell first reads after a use has fixed the number of states was refused with "unbound index variable '$enclosing$State'" or "unbound or mistyped local 'centers'"; it is now read at that number, as the tables read before it are.
- A `let` in a `marginalize` block that binds a family's vector or matrix parameter builds the family at its checked extents in the compiled runtime, as an argument written inline does: `let row = emission[z]` then `observe symbol <- Categorical(probs=row)` in a marginalized chain's cell or a program's block, or `let cov = covs[z]` then `MultivariateNormal(loc=mus[z], covariance_matrix=cov)`. The compiled log joint built the family over one category, or refused the matrix as one whose shape the checked program leaves to the data; it now equals the reference machine's to `1e-12`.
- The checks of `quivers.continuous.declared_checks` and the interval mass of a declared family without a `log_cdf` member integrate by `quivers.special.gauss_legendre`, whose nodes are SciPy's and whose weights are correctly rounded to within `1e-16` (SciPy's differ by up to `1.1e-13` at 4096 nodes), so the interval mass of a normal family agrees with its closed form to `1e-16`.
- A test that compares a tuple or tensor with a number, such as `expect scanned(ticks()) == 0.5 within 1e-12` for a scan whose state object is `Real 1`, is an error of the test naming both sides ("`==` compares a tuple or tensor of 1 entry with a number"), and an ordering of one names what it was given ("`<=` applies to numbers, not a tuple or tensor of 1 entry"). A test term may read an entry, `total[0]` or `grid[1, 0]`, so such a value compares as a number.
- A program with a static binder may pass it to a call or a draw from a computation: `let w <- widths[Width](scale)` and `let e <- sample noise[Width](scale)` in `program summed[Width : Nat](...)` read `Width`, as the program's own `let` steps do. A binder that only the callee's result type mentions is given this way.
- A program that calls a computation building a law of a family the module declares, such as `weight_value(log_prob(Flat(width=2.0), x))` with `distribution Flat(...)` declared in the module, loads and passes `qvr check`, as it runs under `qvr test`. A let step cannot build such a law, since the family's member computations build it, so the program runs as its checked computation and keeps the reason, `qiec:declared-family:Flat:<program>`, located at the call, for a fit.
- A syntax error is reported at the first damage the parser finds, the earliest of the innermost damaged spans, rather than at damage that recovery leaves further on: `let a <- one()` in a test body, which binds with `=`, is reported at the `<-` rather than at a missing name in the next declaration.
- `qvr check` checks a program's checking program once, rather than once for the module layer and again for the holes of generic code.
- Every computation body is inferred once, by the kernel recheck of the lowered module: code a deduction generates is not inferred again where it is built, and the goals of typed holes are the holes that recheck meets, with the contexts it checks them in.
- Goal-directed search, the agenda and the certificate checker read an argument of an `index` sort as a de Bruijn reference, as the closure and the generated term operations do: shifting under a binder renumbers it and instantiating a binder renumbers it past the removed variable. They read it as a plain number, so from the same facts search proved `Generalize(Hypothesis(5))` where the closure proved `Generalize(Hypothesis(6))`. A plain number in a term is a `data` argument.
- The closure of a deduction taken modulo structural laws matches a premise that instantiates a body an earlier premise binds, such as `has(N, P[Opened(K)], ...)` after `check(N, Abstract(A, h. P[h]))`: the instantiation is checked once the rule's binding is complete, not against each premise alone.
- A functor parameter bounded by `Deduction extends S` reads into the syntax tree that `parse`, the emitter and the language server use; reading it raised a missing-field error.
- A name below a deduction is read by one rule in every position. The members a program names (`PROGRAM_MEMBERS`) keep their names: the families, the handlers, and the values `closure`, `goals`, `run`, `show`, `weighted_nil`, `weighted_cons`, `chart_nil`, `chart_cons` and the outcome and proof row constructors. Every other declaration a deduction generates, its derivation, goal test, chart helpers and the equality `==` calls among them, is named with a member that begins with `$` (`D.$derive`), which no source spells, so an atom, binder or item constructor named `goal`, `derive`, `eq`, `choice`, `lexical` or `Chain` is only that symbol and the search, the check, the chart and `==` are unaffected; a diagnostic about a helper names it as the generated member of its deduction. A symbol named as a family, such as `W` or `Certificate`, stands beside it: the symbol is the value, the family is read in a type and through its members, and the finite witnesses accept it. A symbol named as a value a program names is refused where it is declared or applied, with the member and the remedy. A value position reads a local binder, then a constructor, then a computation. `qvr migrate` rewrites a call `D.eq(a, b)` to `a == b`, and a bind of it to a binding, and refuses any other reference to a hidden helper of a deduction the file declares, with its line, column and the member to use.
- A view declared in a module that imports its codomain signature writes that module's data constructors in its templates through the import, the imported type, or bare when an `open` brings the constructor into scope: `node(C.Named("k"), x, y)`, `node(Mode.Named("k"), x, y)` under `open C (Mode)`, or `node(Named("k"), x, y)` under `open C`; the image of each equation reads them as the view's module names them. A rule and a signature's rule read an imported constructor the same ways. A bare label is read after the deduction's vocabulary, so an atom of the label's name stays the atom, and one that two opens bring in as different constructors is refused as ambiguous (`name-ambiguous`).
- A lexicon cell that writes a string, a data constructor or a name that is no atom of the deduction or of a deduction it refines is refused where the deduction is declared, with the label and the remedy (a rule states the data an entry's item carries). A cell reads its labels as the deduction's vocabulary, so an atom keeps its name beside a constructor an `open` brings into scope.
- A syntax whose data sorts all hold strings or integers and which declares a sort `Names` is refused at check time, naming the clash with `Σ.Names`, the family of the display names `show` gives bound variables; loading it raised a `KeyError`.
- `Σ.S.subst.V(t, index, value)` weakens `value` only past the binders it crosses, as its reference states. This changes the result of a call at an `index` above `0` whose `value` has free variables: `subst(var(2), 2, var(0))` is `var(0)`, not `var(2)`, with every free variable of `value` placed `index` lower. The result of a call at index `0`, of every `Σ.S.instantiate.V`, and of a call with a closed `value` is unchanged.
- Enumeration under the `logsumexp` and `table` reductions resumes only the support values of positive prior probability. A value of zero prior contributes nothing to the marginal, so its continuation is not run, and a body that is undefined off the support, such as one dividing by a quantity that is zero exactly there, runs. The marginal and its gradients with respect to the prior equal those of resuming every value bitwise, by `probs` or by `logits`, since a skipped value keeps its prior in its place in the reduction, and enumerating a latent whose every support value has zero prior is refused with `InvalidHandlerError`. The `sum` and `mean` reductions, which weight every value equally, resume every value.
- A source checkout caches the QVR parser it compiles under a key of the generated grammar sources, the operating system, the machine architecture and pointer width of the running interpreter, and the compiler and flags in `CC`, `CPPFLAGS`, `CFLAGS`, `ARCHFLAGS`, `LDFLAGS` and `CL`, so an x86_64 interpreter under Rosetta and a native arm64 interpreter, or two machines sharing a cache directory, each load a library built for them.
- A record or a variant whose fields are scalars, tensors, or other values that may be copied may be kept live across a draw whose handler resumes more than once, as a tuple or a constructor value may. This covers a record bound before a `marginalize` block and read inside it, and a record local kept across a `resumes omega` operation. A record or variant holding a value without copy permission, such as a finite law over constructor values that a host supplies, is refused before either shot.
- A law a program constructs from a family and its parameters, such as `Normal(loc=center, scale=1.0)` returned by a computation, may be kept live across a draw whose handler resumes more than once; it is copied when its parameters may be. This covers a tensor of laws built before a `marginalize` block and read inside it (`let law = laws[target]` then `observe y <- law`), and a law parameter of the program read there.
- A `traverse` over a literal extent of a few hundred items or more, such as `traverse(for i : Fin 400. i, i -> draw(i))` in a program body or a computation, loads, checks and runs. Its expansion binds the calls in nested groups of at most 32, so the depth of the checked term grows with the logarithm of the extent; the calls, their order and their sites are those the extent lists.
- A program that draws from another program with `let m <- program inner()`, where `inner` calls a computation, loads and passes `qvr check`, as it runs under `qvr test`. The inlined body's calls are lowered as compiling `inner` lowers them, so the drawing program is fit on the compiled runtime when `inner` is; when one of `inner`'s calls has no compiled form (a recursive call, for instance), the drawing program runs as its checked computation and keeps that reason, located at the call, for a fit.
- A plate or axis annotation on a draw from a program, `let xs : A <- program sub(...)`, is refused at the step with `compile`, naming the program and the `traverse` that draws independent runs. `qvr migrate` refuses the annotation at its position, naming the unannotated draw, which keeps the released single run, and the `traverse`.
- `qvr check` reports a refusal the compiler raises while it is built, such as a model bind that names a program with `sample`, as a located diagnostic in a module with no QIEC declarations. It printed a traceback.
- A program that scans a program cell which runs as its checked computation, such as a cell that draws `let m <- program inner[2](rates)` where `inner` calls a computation with static arguments, loads and passes `qvr check`, and runs as its checked computation with the cell's located reason for a fit. A compiled program whose steps do not fit the programs they call or scan is refused at the program with `compile`.
- A test term or a doc example may give a call's static arguments in brackets, as the module's code does: `conjunction[Int](arguments, c)` runs `conjunction` at `Int`, a program's bracketed arguments instantiate its extents, and `Just[Int](5)` builds a value of `Maybe[Int]`, which then needs no type from its context. In a doc example, a qualified name among the bracketed arguments, such as `R.Entity` in `predict_1[R.Entity, ...](...)`, or a qualified constructor applied to them, resolves through the module's imports as a called name does.
- A test term may build a value with a constructor that has static binders of its own, such as `Read(t)` of `constructor Read[a : Ty] : Term -> Reading(a)`. Its binders are solved as the checker solves them, from the type the value is passed at and from any given in brackets; a binder neither fixes is refused, naming the bracketed form.
- A `map` or `logsumexp_over` applying a function value over a tensor whose leading extent is a static binder or an open object, which is refused because such a map expands one application per item, names the traversal that takes any extent (`let ys <- traverse(xs, f)`, then `logsumexp(ys)` for `logsumexp_over`).
- An axis annotation on a step that draws from or observes a declared family whose value type fixes its event, such as `distribution Evidence(model : Real) : Real[Fin 2]`, is the plate the variate repeats over, as for a built-in family whose arguments fix the event. `observe rows : Participant <- Evidence(model=code)` scores one row per participant and reads `code` one entry per participant, whether `Participant` has as many elements as the event or not, and whether its size is a literal or a static binder. A declared family whose event a binder sizes keeps the annotation as its event axis.
- An arc weight that names a module member, such as `weight=Q.hit` in a functor over a parameter module `Q`, is that member's value: a pure computation of no arguments returning the relation's carrier, which every query computes by calling it. It is no field of `R.Weights` or `R.Counts`; a member of another type, or an indexed member weight, is refused at the relation (`qiec-relation-declaration`). `qvr migrate` refuses a dotted arc or boundary weight at its position, since no rewrite keeps the released reading.
- An exact run compares a rational with an infinity or a NaN exactly, as `torch.isfinite` does when it validates a value, so `positive_parameter` and `int` of a `Real` run in exact numbers and refuse what they refuse in floating ones. A finite float that is not an integer is refused as an operand.
- A program that draws from, or observes under, a law it takes as a value parameter (`program recorded(law : Sampleable[Real], ...)` with `observe time <- law`), directly or through a `let` that rebinds it, compiles as its checked computation.
- A program whose draw calls a law the compiled runtime cannot construct, such as `Transformed(base=..., transforms=Affine(...))` or `Truncated(base=..., ...)` of a law value a module member returns, builds as its checked computation and keeps the located reason for a fit on the compiled runtime. The set of operator families the inline runtime builds is public as `quivers.continuous.inline.OPERATOR_FAMILIES`. A family the module declares with `distribution` is one the compiled runtime constructs, so a program drawing from a law of it, directly or through a computation that returns it, stays on the compiled runtime.
- A `let` in a program with a static binder may size a comprehension by it (`let mean = for i : Fin n. 0.0` in `program law[n : Nat](...)`).
- The cell of a marginalized chain over `Real n` reads and returns one object wherever each `Real n` is written; the state check compared the two by their source positions and refused the cell.
- A define that calls a program the checked elaboration cannot express reports the program's `qiec-program-gap` diagnostic, located in the program. It reported `[qiec-route] unknown computation` at the call.
- An exact run refuses a floating operand with an infinite or NaN entry wherever it does not compare it, as it refuses any floating operand that is not an integer ("a floating tensor with an infinite or NaN entry is not a tensor of rational numbers"). A deduction over `std.semiring.Tropical`, whose zero is an infinity, is thus refused in an exact test on every machine and runs in a test with `[numbers=float64]`. Such an entry was read as the largest or the smallest 64-bit integer, whichever the processor's conversion of an infinity gives, so the outcome of an exact test depended on the machine it ran on.
- A program whose plan calls a helper that elaboration made for it, such as the loop of `parse(D, corpus, Rows, ...)` over a corpus, is refused on every transpile target with `qiec:call:helper:<name>:<program>`: no target defines such a helper as a function, so the call would name nothing in the output.

## [0.96.0] - 2026-12-22

### Added

- `qvr ci` checks a package at a workspace's root alongside the members. List `.` in `[source].packages`: the root package gets its own source check, which a release requires, and is never published. Every source check locks, fetches, and builds with `--package .`, so a package at a workspace root is locked as itself, and tests only the module files whose nearest `qvr.toml` is its own. `qvr ci layout` refuses a module file below a checked package that belongs to a package no source check runs, and parses each further package's manifest as a build does.
- A `[bootstrap]` pin in `.github/qvr-ci.toml` takes `workspace = true` to provide every member of a pinned workspace repository whose own `qvr-ci.toml` releases the workspace of that name. `qvr ci source` links each `[workspaces]` entry, including one a `qvr-workspace.toml` adds to its members, to the pinned members after checking the entry's publisher and minimum against the pinned release, and refuses a workspace dependency without a pin, a `path` on a workspace pin, a non-boolean `workspace`, and a package two pins provide.
- Commands of a source check see `QVR_CI_PACKAGES`, a JSON object from each staged package's name to its directory, and `QVR_CI_SOURCE_ROOT`, the original checkout with the authored manifests.
- `std.weights` provides `weigh`, an authored handler of the prelude `Score` interface: `handle score with weights.weigh in body` answers the value of `body` paired with the sum of the log weights it added (the log densities of its observations, its `score` steps, and the log marginals of its `marginalize` blocks) as a `LogWeight`, which an enclosing computation can add to its own score.
- `invoke_entry` takes `distributions`, the backend its run samples and scores through, so `invoke_entry(..., distributions=TensorBackend())` keeps the gradient of a density or of a `marginalize` block's log marginal with respect to the entry's arguments.

### Changed

- **Breaking:** A signature law is checked only when every carrier it quantifies over is a closed type whose values can be listed, such as `Bool`, `Unit` or a data family of the module, and no operation it applies is generic over static binders. Any other law is refused at the match with `signature-mismatch`, which names the law, the module, and either the sort and the type whose values cannot be listed or the operation and its static binders; such a law is stated as a `property`, which `qvr test` runs on generated values. `load`, `loads`, `qvr check`, `qvr test` and `check_signature_laws` refuse it alike.
- `check_signature_laws` returns one `LawReport` per law of each matching module, naming the law in `law`; every law it reports held at every assignment, so a report has no status or reason. `quivers.dsl.theories.check_instance` takes each sort's carrier type and each operation's computation as two mappings.
- **Breaking:** [`structural_runtime_configuration`][quivers.structural.structural_runtime_configuration] takes the name of the entry it configures, `structural_runtime_configuration(module, program, name)`, and returns that entry's default runtime: a computation's `computation_runtime`, or the core provider alone for a program, with the structural provider appended when the module has structural runtimes.
- A test that calls a computation whose row leaves a `Random` instance open draws from the test's `seed`, as `qvr run --seed` and a program run in a test do, so a module checks its sampler with `test ... [seed=N] = expect draw() ...` and needs no test-only program; [`run_drawing`][quivers.qiec.entries.run_drawing] runs a computation this way from Python. A run of such a computation with no caller is refused with a remedy that names these forms.
- A root `effect` named like a prelude interface (`Random`, `Score`, `State`, `Abort`, `Choose`, `Weight`, `Compute`, `Param`) that an imported module or a `program` uses is refused at its declaration. No module in the package workspaces declares one, and the Quivers tests and documentation blocks that declare one still check.
- A `test`, `property` or `example` declared in the body of a module, a functor or a signature is refused at its location: `qvr test` runs only the tests at the top level of a file, so such a declaration was accepted and never run. No module in the package workspaces or the Quivers sources declares one.
- `qvr test` checks the laws of the signatures a module's modules match, as loading and `qvr check` do, so a module whose finite instance breaks a law reports the `signature-mismatch` at the match and runs none of its tests.

### Fixed

- A custom deriving handler resolves in the module that requests it, also when that module is imported by another, including a handler from a meta-imported module. A bare built-in class such as `Eq` keeps its meta prelude meaning when the module also declares a run-time computation of that name.
- A module reached only through `meta import` contributes its `meta` declarations to the meta phase as well as its computations, families and index sorts, so a `meta define` handler in such a module serves deriving requests, splices and static assertions.
- `qvr check` reports a target as `OK` only when checking it, including the modules it imports, gives no diagnostics.
- A module that builds or exports a Boolean deduction's `D.WeightedItems` facts without issuing a certificate query declares that fact list, so the module checks on its own and another module can pass the facts to `D.Certificate.search`. The declaration is refused when a name it generates is already taken by a declaration of the deduction.
- A field bound by an indexed constructor pattern has the index its branch establishes wherever a type is checked, so it may be passed to an explicit instantiation, bound by an annotated `let`, or returned beside a value of the enclosing index.
- A signature law may apply computations that take arguments of other types than the signature's families, take static binders, or belong to nested modules, and is checked like any other law; `qvr check` runs the same law check as `load`.
- A bare nullary constructor pattern in a nested module or an applied functor keeps its meaning when the file opens an import: pattern resolution follows the enclosing module scopes and the selections and exclusions of imports and opens, so such a pattern matches its constructor rather than binding a variable.
- `qvr build` and every package command report a module the QIEC checker rejects as `qvr: <file>:<line>:<column>: [<code>] <message>` and exit 1, so a call whose argument count differs from the declaration of an imported function is a located diagnostic.
- A module that imports a declared distribution draws from it: the run serves every `Random` instance the sampler's row names, the declaring module's `random` included.
- A plate of draws from a declared distribution draws independently at every position. A declared family's members may take a branch, or give a registered family an argument, by a value that varies with the position, such as the point being scored or one of the sampler's own draws; such a member runs at each position in turn, in programs and in `check_declared_family` alike.
- A request that no handler of a run serves, such as a score of a `define` with the row `!{score}` that a test calls on its own, is refused with `qiec-run-unhandled`, naming the operation, the instance, and the row of the computation the run was given, and saying how to serve it.
- A computation generic over an index is specialized only at the binders its function types and rows need, so it can be called at the indices a pattern on an existential constructor binds and can recurse at the indices of its subterms, and `qvr check` reports such a program by its diagnostics.
- A function value that captures a local typed at a case branch's skolem or at the enclosing computation's static binder translates to first order, with that static variable as an existential argument of its closure constructor.
- When the first-order translation refuses a program, the refusal names the computation and the source location of the call or function, and a program that needs the compiled runtime reports it as a located `error[compile]`; the program still runs on the reference machine.
- Instances are named apart from a module's other declarations: a `handle`, a row entry, or a `perform` reads its instance name only among instances, so a module that also declares a computation called `score` handles its programs' `score` instance, in itself and in every module that imports it.
- A scanning program may pass an input under any name, including one of the locals the helper computations of its marginalized chains and scans bind, and denotes the same model as with the input named apart.
- A marginalized chain's block may observe a declared distribution, on the compiled runtime and on the reference machine. A declared family's or bijector's parameter without a constraint option takes the carrier of its declared type, so an `Int` parameter takes an integer such as a state's index; an option that constrains values of another type than the parameter's is refused.
- A marginalized chain whose state space is a static `Nat` binder of its cell runs on both runtimes, with the number of states taken from the first state's probabilities.
- A `score` step inside a marginalized chain's block weighs each state by its value; a chain with Gaussian messages refuses it with `scan:marginal:score:<cell>`. A chain the checked lowering refuses is reported once, at its step.
- A program `let` may apply a constructor, whether bare, opened, qualified, or declared by a deduction. A step the checked lowering refuses is one `qiec-program-gap` diagnostic, located at the step and naming its program.
- A binder that rebinds a name already in scope, which QVR refuses rather than shadows, is reported as a located `qiec-kind` diagnostic at its step.
- `Program.run` runs a computation under its own default runtime, the one `qvr run` and `qvr test` use, so a `define` that handles a program's score serves the program's marginalization handlers from Python too.
- A `marginalize` block nested in a block without `over` elaborates: its marginal, whether it is ungrouped or grouped over a plate, adds one log weight to the enclosing block's weight, so two nested ungrouped blocks sum over both latents.
- A builtin that an imported module's code names, such as `weight` or `exp`, denotes the builtin even when the root module declares that name, so a root `define weight` no longer captures the `weight(0.0)` inside `std.weights.weigh`; the root's own code still reads its declaration.
- Generic code over `Deduction extends S` reads each local's type from its declarations through every binding form, so items reached through call results, `Option` and `List` patterns, tuple patterns, annotations, and aliases fix the open atoms' slots as items instead of being refused as an abstract class.
- A program that inlines another program with a `marginalize` block more than once elaborates: each inlined latent's marginal helper is named by its binder path, such as `frequencies.first.a_marginal`, instead of failing on a generated name that is not an identifier.
- A module that declares `instance random : Random` (or `score`) and has a `program` calling a computation over it stays importable: its programs draw through the module's own instance in every importer, as they do when it is checked alone, instead of the importer refusing the call.
- A marginalized chain gives a record it cannot produce probability zero wherever the impossible position falls: a position whose evidence is minus infinity ends the forward recursion with that evidence, instead of normalizing the filter by it into NaN.
- A family drawn over a functor parameter's alphabet, in a program or in a marginalized chain's cell, is checked against the alphabet's hidden extent instead of failing with a `TypeError` from extent arithmetic: [`solve_extent`][quivers.qiec.index_arithmetic.solve_extent] binds an open extent equal to it as a whole and applies arithmetic only to `Nat` extents, so what the checker cannot establish is a located diagnostic at the draw.
- A module whose program calls a computation loads when another computation of the module handles a request with a clause that resumes inside a `traverse` or performs inside a `fold`: discharge records an `iteration` obstacle and leaves that computation's handler to the reference machine, instead of failing with `unknown computation term`, so `load` accepts what `qvr test` accepts.
- A comprehension that selects, at its index, entries with no tensor form, such as a `map` over the states a `scan` returns when the state record has a `D.List` field, is evaluated an index at a time instead of failing with `tabulation:host-control`.
- A list of records written entry by entry in a compiled computation, such as an `sdeint` diffusion that returns `[push]` for a record state, is stacked field by field, a field that is itself a record included. A module whose index-generic computation integrates a record state with `sdeint` loads instead of failing with "a compiled loop stacks only tensors of numbers".

## [0.95.0] - 2026-12-21

### Added

- A QVR splice can use `declared_payloads(computation, interface)` to derive a record type from a closed, monomorphic effect row. Repeated requests on one instance contribute one field.
- `Program.compile_tensor` accepts batched traversals with shared projections, selection of a log probability per row and closed records of tensors and scalar metadata. A decoder can return its output and its updated key and value cache in one call.
- `Program.run` accepts a number domain for a computation. Passing `numbers=NumberDomain(fused=True)` permits fused floating point operations in eligible regions, including those inside handlers. The default preserves the written arithmetic.

### Changed

- Repeated calls to a pure tensor computation can reuse the checked argument order and passive trace. Each call gets its own result and gradient graph.
- Batched projections limit the size of the intermediate gradient with respect to a shared input. Equal matrix batches dispatch directly to a batched product, and regularized normalization skips a zero check when the regularizer cannot underflow.

## [0.94.0] - 2026-12-21

### Added

- Package repositories can declare moves, splits, and merges for `qvr ci` to check, include in the approved plan, publish, and verify. `qvr ci provenance-draft` drafts a symbol map from published sources and working-tree members before the targets are released.

## [0.93.0] - 2026-12-20

### Added

- `Program.compile_tensor` specializes a pure tensor computation for repeated PyTorch calls with native gradients. This interface can fuse root mean square normalization and scaled dot product attention. Weights, indices and masks remain arguments to the compiled function.
- The package index follows relative Markdown links to the workspace overview and to another member's README, public modules, and examples at the versions the workspace release pins. `qvr ci layout` accepts these links when the files exist.
- The package index reads optional `title` and `description` fields from YAML front matter in `.qvr.md` files. It lists public modules by import path and numbered examples by title, with a description under each link whose file provides one. **Examples** starts collapsed. Both lists use two columns on wide screens and one on narrow screens.

### Changed

- The evaluator automatically compiles eligible tensor computations, including those within an effectful program. The evaluator still runs the handlers and records the calls in the execution trace. A computation outside the supported fragment continues to run on the reference machine.
- Package and workspace pages show publication moves, splits, and merges in a structured history under **Dependencies and source**. The disclosure also shows release and republication timestamps. Catalog rows omit past publishers. Community install commands use the verified publisher handle when available.

### Fixed

- Mermaid diagrams render in package documentation. A diagram the reader cannot render remains available as source.

## [0.92.0] - 2026-12-18

### Added

- Checked Boolean deductions can find a finite proof of a ground judgment with `D.Certificate.search`, including when the rules admit cycles. Search returns a refutation once the closure under the rules and the declared `depth` is complete without the goal, and reports an incomplete search only when an item or work limit cuts the closure off. `D.Certificate.check` replays an offered proof against the conclusion, rules, guards, depth bound, and input occurrences. `D.Certificate.check_step` checks an individual rule application against its ordered premises. The nominal certificates expose source rules and ground bindings to typed interpretations and can be serialized as checked core values. A deduction provides these members only when the program names one of them, and every member lies below `D.Certificate`, `D.CertificatePath`, or `D.WitnessResult`, so no atom or rule of the deduction shares a name with one.

### Fixed

- The Python deduction agenda applies each rule with no premises once, even on empty input. A rule and an input axiom deriving the same item contribute separately to its weight. Checked deductions retain derivations that use a premise-free rule to produce an empty span. An `InferenceRule` whose conclusion has a variable that no premise binds is refused when it is built, with an error naming the rule and the variable.
- A deduction can carry chart positions inside a recursive item and match them in a later rule or inspect them in a guard. Declare an `Int` field when a nested slot holds both literal coordinates and position variables. The checked core records the natural-number fields of each constructor, and the transpiler IR, package interface shapes, and the checked GADT projection read each field at its own sort. A sort whose fields are all recursive serializes and hashes without the record.

## [0.91.0] - 2026-12-17

### Added

- `qvr.toml` takes `package.description`, a single line of at most 640 bytes, and `package.examples`, the package's literate examples `<source>/<name>/examples/<example>.qvr.md` in reading order. A manifest that sets either must require Quivers 0.91.0 or later in `package.quivers`, since earlier releases refuse the keys. The [package index](https://quivers.dev/packages/) describes a release by its manifest, else by the publisher's metadata record, else by its README, and lists its examples below the public modules with each page's title and first sentence, in the manifest's order, else the record's, else by name from the source host's directory listing. The editor shows a field the release's manifest sets as read-only, orders the record's examples with keyboard-operable controls, checks a typed name against the release's files, and keeps every field it does not change. `dev.quivers.package.metadata` gains an optional `examples` list of at most 64 names. `qvr metadata --example NAME` and `--clear-examples` edit that list, and `qvr metadata` refuses a field the newest available release's manifest sets and an example that release has no file for. `qvr ci layout` parses each member's manifest as a build does and, when it lists `package.examples`, refuses a listed example without a file and an example file the list omits.

### Changed

- The performance target remains 1.05 times the reference runtime. Continuous integration (CI) warns when the lower bound of the 99.9% interval for the runtime ratio exceeds 1.05 but is at most 1.10. A lower bound above 1.10, a correctness failure or a missing required job blocks the release.
- CI assigns tests to jobs using updated hosted timings. The language tests run in four jobs with two workers each, halving the number of workers that share a runner. Each transpilation backend measures its own column of the support matrix. The coverage check assembles those measurements and compares the full page with the published version. A pull request skips the six timing jobs when its changes cannot affect the measured programs or their references. Pushes to `main` still run all six jobs.
- `lower_qiec_ir(module)` returns an `IRQiecCheckedModule`. Read its `module` to inspect or execute the original checked Quivers Indexed Effect Core (QIEC) graph. Use `project_for_target(module, discharged, target)` for the renderer's `IRQiecModule`.
- `Lower.forward(..., optimize=False)` returns a plan with empty inputs and body and with `module=None`. Call `plan.checked_module()` to recover the checked graph, including any recorded gap in program elaboration. With `optimize=True`, `plan.module` holds the renderer's projection and `plan.checked_module()` still recovers the original graph. QVR source requires no changes.

### Fixed

- A stable checked graph retains its structures, handlers, and computation dependencies through a JSON round trip. Decoding checks that each program entry refers to the right computation and effect instances.
- Target planning checks the dependencies of the selected program, including calls in handler clauses. A deduction outside its scope no longer prevents the target from rendering the program. A reachable deduction that the target cannot implement yields a diagnostic before rendering. Targets resolve pure laws before checking which operations they need to render. A batched draw from such a law thus receives the same diagnostic or rendering as the corresponding family draw.
- Forward sampling checks a scalar folded Normal draw for zero directly. Repeated draws over one input row can reuse a shared sample layout when the host data require no value checks. Replaying a draw skips redundant broadcasts and uses the corresponding PyTorch bindings for common tensor operations. A standard Normal draw with an explicit CPU device and dtype keeps both settings even when the defaults change. A single minimum can establish that every scale in a mapped draw is positive. If this check fails, Quivers checks the individual entries to identify the first invalid position. A change in the execution path restores the random stream before replay.
- Stochastic variational inference (SVI) replays the recorded objective and its backward pass in inference mode. The optimizer receives ordinary gradient tensors that it can update in place. With forward-mode automatic differentiation active, Quivers evaluates the objective normally to preserve its tangents.
- A fixed scalar Normal prior keeps each plate row's log density until `PlateDraw` sums the rows for each input. Scoring a batch now returns one density per input, and scoring a single vector avoids a second reduction.
- Recorded PyTorch graphs retain the validity checks on Normal distribution arguments, including those in hidden Markov models. Traced broadcasts can reuse an operand that already has the result shape.
- Repeated calls that score a checked program can reuse its latest recorded graph when the argument names, tensor layouts, precision, gradient and validation settings agree. A validated HalfNormal uses the same closed-form density on the checked tensor backend as on the compiled path.
- When a sampled vector already has one batch row, Quivers can pass it to another family without adding a second row axis. Replay can share the support check while the value stays unchanged.
- For large, contiguous double-precision CPU matrix–vector products that need both gradients, the backward pass finishes reading the matrix for the vector gradient before writing the matrix gradient.
- Dense linear algebra kernels can check small contiguous CPU results for nonfinite values with the same binary64 check used for larger results. Recorded ATen graphs retain the tensor checks.
- `lfilter` can filter a single real CPU vector at rest directly. With fixed coefficients, its adjoint runs the same filter in reverse time. Gradients with respect to the coefficients still use the general recursion.
- Direct convolution of one contiguous real, double-precision CPU signal can use the padding in `conv1d` when gradients are disabled. Differentiation keeps a separate padded copy of the input.
- For a batch of contiguous double-precision CPU signals convolved with one kernel, the fast Fourier transform (FFT) path can pad each row with the same vector of zeros. PyTorch pads the shared kernel when it takes its transform.
- A dense CPU Kalman update can add the observation noise covariance directly to the newly computed matrix product when differentiation is disabled. Replay thus avoids caching the product separately.
- For dense CPU Kalman filters with fixed coefficients, Quivers can omit autograd bookkeeping on intermediate messages when gradients are disabled. Forward-mode differentiation uses the ordinary recursion.
- The classical fourth-order Runge–Kutta (RK4) solver can combine the four stage derivatives in a single reverse-mode update when the step widths are fixed. Small adaptive CPU solves on one- or two-element tensors can call the compiled field directly when neither forward- nor reverse-mode differentiation is active.
- On x86-64 Linux, compatible builds select an AVX2 loop for squared products of real tables when the processor supports it. Both loops round the product before squaring and use PyTorch to compute the mean. The native kernel can reduce two complete planes in one call while keeping the same limit on the input rows.
- For a fully observed second-order autoregressive (AR(2)) series on the CPU, `ArmaSeries` builds the three Yule–Walker equations for the initial covariance without indexed writes. Replay preserves the order in which the coefficient and scale gradients accumulate.
- On the CPU, `segment_sum` can add contiguous real vector entries directly to their destination segments when gradients are disabled. Quivers checks the segment IDs before the additions and preserves input order.
- Sign-flip tests of maximum cluster mass compute the t statistic with the checked program's tensor operations before identifying clusters. This keeps the statistic at each node consistent across the checked and native paths, including when positive and negative values nearly cancel. Forward-mode differentiation retains the checked path.

## [0.90.0] - 2026-12-16

### Added

- The documented numerical kernels, solver types, and provenance models are available from their package namespaces. `quivers.continuous.StiefelConstraint` names the manifold constraint, and `quivers.qiec.KernelRecordValue` names the runtime record protocol.
- `GP(length_scale, amplitude, inputs)` draws a Gaussian process at named input locations on both machines and every transpile target: `inputs` is a `Real[Fin N, Fin D]` tensor of locations over the draw's event axis, or a `Real[Fin N]` vector read as one feature per location, and the law is the zero-mean normal with covariance `amplitude^2 exp(-|x_i - x_j|^2 / (2 length_scale^2))` plus `GAUSSIAN_PROCESS_JITTER` on the diagonal. The length scale and amplitude are any positive values, drawn ones included. A `~ GP` morphism maps locations, one row of its domain's real features each, to the same law with a learned length scale and amplitude, `<m>_param_length_scale` and `<m>_param_amplitude` on the reference machine. `ConditionalGaussianProcess` is that squared-exponential law and takes no `kernel` or `jitter` argument. `qvr migrate` refuses a `~ GP` morphism over a finite domain and names the inline draw to write.
- [`forward_runs`][quivers.inference.forward_runs] runs a program forward `repeats` times over an input of `B` rows, as `repeats * B` independent runs made at once. It returns [`ForwardRuns`][quivers.inference.ForwardRuns]: the output, every sample site's and `let` binding's value, and each given site's log density, with the run axis leading. Values are given one per run or shared, and the runs draw without scoring their draws.
- `qvr ci layout|source|require-main-ci|plan|publish|verify` checks a package repository (one package, or a workspace whose members live under `packages/`) and publishes its releases from `.github/qvr-ci.toml`: member layout and sibling-dependency checks, the workspace version rule, source checks against path-linked siblings and bootstrap pins, the jobs a release requires on its commit, a digest-approved publication plan, resumable writes, grant requests, and a fresh-consumer replay. A bootstrap pin names `repository`, `commit`, and `path` (`.` by default), so a dependency can be checked from a directory of another repository; pins of one repository and commit are fetched once.
- The [package index](https://index.quivers.dev/) reads provenance records. A package moved between accounts by an established succession is one lineage: one catalog row under its newest publication, marked "moved from" its earlier publishers and official when any of its publications holds a grant, found by a search for any of them. Its page lists every version of the lineage with the account that published it and any republication, reads each version's documentation and source from that version's own repository, commit, and directory, and shows where the package is developed. A predecessor's page points to the package where it moved, installs it from there, and lists the releases published after the move apart. A succession its predecessor has not endorsed is noted without joining the packages. A Provenance view draws successions, derivations, and file sources of a release, with each claim's state (established, claimed, or, on request, disputed and revoked), its evidence, coverage of each source's exports, and its pairs grouped by target module; the module graph can show the source modules of a target module, and the dependency graph can show provenance edges. A workspace page shows the workspaces it was factored out of, merged from, or gathered from, with its member map, and draws them as a workspace graph. A claim a trusted index attests with the `continuity` check is marked "history continues" on its lineage edges; the mark is evidence only and does not establish the claim.
- Resolution reads lineages: publications that an established succession joins are one package, so requirements through the predecessor's or the successor's URI, a grant to either, or a version record naming either select one version among the lineage's versions (the carried releases and the head's). A paired version uses the successor's release unless the lockfile being replaced pins the other. A requirement on an orphan release, a version two publications of a lineage publish without a pair (`package-succession-collision`), and two publications no established succession joins are refused. `qvr lock` prints `succeeds <uri> (endorsed by <did>)` under each package whose lineage it crosses, `qvr update` may cross a succession and prints the `succeeds` lines of each succession it newly crosses, `qvr search` lists each lineage once under its head with its newest version and the publications it moved from, `qvr lock --check` warns `succession-revoked-since-lock` when a succession `qvr.lock` records is no longer established, and `qvr info` prints a publication's lineage with `moved from` and `moved to` lines.
- Lockfile format 4 records the successions a build crosses (`[[succession]]` with `[[succession.evidence]]`) and the workspace releases it selects (`[[workspace]]`); it is written only when one is present, and formats 1 to 3 stay readable. A strict replay (`qvr fetch`, `qvr build --offline`) reads lineages from the lockfile alone and refuses a claim whose CID differs from its pin; `qvr fetch` caches the claim records.
- `qvr publish` checks a version against the newest earlier version of its publication's lineage and refuses a version number the lineage already has; `--republish @<publisher>/<name>@<version>` publishes the successor's side of a within-version pair after checking that its content (module pins, data pins, Quivers constraint, and dependencies by lineage) is identical. A version record names a dependency reached through a lineage by its head publication.
- A `[workspaces]` table in `qvr.toml`, or in `qvr-workspace.toml` for every member it lists, depends on every member of a published workspace release: `name = { version = "0.1.0", workspace = "@<publisher>/<name>" }`. Requirements on one workspace select its largest release on one compatibility line, the selected release requires each member at its pinned version as a minimum, and the members are dependencies of each package that uses the workspace. Conflicts explain themselves through the workspace ("uses", "pins"). `qvr add --workspace @<publisher>/<name>[@<version>] [--as LABEL]` and `qvr remove --workspace LABEL` edit the table, and `qvr tree` and `qvr why` mark members "via workspace". A version record lists its workspaces in a `workspaces` field and every pinned member among its dependencies; a record that omits a member is refused when resolved.
- `qvr publish-workspace` computes the workspace version from member changes since the newest earlier release (a member removed, moved to another compatibility line, or moved back is major; added or moved by a minor version is minor; moved by a patch is patch) and refuses a version that understates them, naming each change; its JSON result reports the change and the required version. A member release published from another repository or directory is accepted when its content (module and data pins, Quivers constraint, and dependencies by name, minimum, and lineage) equals what the member directory at the workspace commit would publish, and refused naming each difference otherwise; `qvr ci` reuses member records by the same rule unless `exact_members` is set.
- `qvr provenance move|derive|publish|workspace|endorse|revoke|attest|verify|show` writes and reads provenance claims: a succession from a predecessor with pin-by-pin checks of republished versions, a derivation drafted from built releases (its symbols edited by release and path, with an `unaccounted` section listing what is left to pair or drop), from releases (`--from`), from files at a commit (`--from-file GIT@COMMIT:PATH`, recorded with their git blob ids and checked again by `verify --source`), or both, and published after its source-level checks, a workspace derivation with its computed member relation, endorsements, revocations, and index attestations. `verify` exits with 0 for an established claim, 1 for an inconsistent one, and 3 for a claim that is claimed, disputed, or revoked; `show` prints a package's lineage and derivations, with a component table or a PROV-JSON document. Every command takes `--json`, and `--dry-run` where it writes.
- Continuity evidence across repositories: `quivers.packages.continuity.history_continues` reports whether an earlier release's commit is an ancestor of a later release's commit in the later release's repository (`continues`), is absent from or off its ancestry (`unrelated`), or cannot be checked (`unverifiable`). `qvr provenance verify --source` reports it on lineage edges whose releases name different repositories, and `qvr provenance attest --check-content` lists `continuity` among an attestation's checks when every such edge continues.
- Provenance records on atproto: `dev.quivers.package.succession` (a package or workspace moved to another account, with the releases it carries and the versions it republished), `dev.quivers.package.derivation` (how a release's exports came from other releases' exports or from files at a commit, symbol by symbol, labelled `same`, `renamed`, or `adapted` with a change level, with dropped symbols, their reasons, and the symbols that supersede them), `dev.quivers.workspace.derivation` (a workspace release factored, gathered, or merged from others), and the evidence records `dev.quivers.provenance.endorsement`, `dev.quivers.index.attestation` (attests, standing for a party, or disputes; it can record that it checked the records, the content, and the continuity of the histories), and `dev.quivers.provenance.revocation`. A claim is established when it passes its checks and every other account whose records it uses has endorsed its exact CID, or a trusted index attests in that account's place, and no trusted index disputes it. [`quivers.packages.provenance`][quivers.packages.provenance] checks claims without network access: labels are computed from the symbols' identities, bodies, and names, coverage is computed over the union of established claims, and composition across successive claims is relational, with each label recomputed at the endpoints. [`quivers.packages.atlineage`][quivers.packages.atlineage] and [`quivers.packages.atprovenance`][quivers.packages.atprovenance] read, discover, establish, and write the records, and export the relations as PROV-JSON with SPDX relationship types. [Package provenance](https://quivers.dev/semantics/provenance/) defines lineages, derivation labels, coverage, composition, and the workspace relation as the image of the member relation, and [Moving, splitting, and merging packages](https://quivers.dev/guides/moving-and-splitting-packages/) walks through each case.
- `qvr metadata NAME --source URL` records the repository that publishes the package in its metadata record, which leaves the package record and every pin of it unchanged.

- `qvr bump --against` accepts a published release, `@<handle-or-did>/<name>@<version>`, or a version number published by the signed-in account, read through the version record's repository, commit, and subdirectory. A git revision at which the package lived elsewhere in its repository (a member tag such as `grammar/v0.3.0` from before the package moved into a workspace directory) finds the package by its manifest's name. A reference that names no such version is refused with its own error code.
- Experiments fit a program's posterior with `infer map` (the posterior mode by L-BFGS, with or without the log-Jacobian of the bijectors), `infer laplace` (a Gaussian at the mode of the unconstrained coordinates, with the exact Hessian and its log evidence), and `infer smc` (likelihood-tempered sequential Monte Carlo with NUTS rejuvenation and its log evidence). [`ModeMethod`][quivers.modeling.ModeMethod] and [`LaplaceMethod`][quivers.modeling.LaplaceMethod] fit a model directly, and a mode search that stops above its gradient tolerance, or a curvature that is not positive definite, is refused. Method options can bound a value above, and can take one of a set of strings.
- An experiment's `evidence E(...)` clause reports each fit's log evidence by the estimator `E` (`laplace`, `smc` averaged over independent runs, or `bridge` sampling from `nuts` chains), and `[compare = S, units = U, prior = [...]]` compares the arms of the sweep `S` as models: log Bayes factors and posterior model probabilities, and over the units of the sweep `U` random-effects Bayesian model selection with expected frequencies, exceedance probabilities by quadrature, the Bayesian omnibus risk, and protected exceedance probabilities. `qvr experiment run` prints each comparison and [`compare_evidence`][quivers.experiments.comparison.compare_evidence] computes them; [`register_evidence`][quivers.experiments.evidence.register_evidence] adds an estimator.
- An experiment's `null T(...) over g in G <- E(...)` clause computes the resampling distribution of a statistic over a finite group: exact enumeration when the group has at most `draws` elements, Monte Carlo otherwise, with each entry's p-value and its max-statistic family-wise p-value, evaluated in vectorized passes. `std.resampling` provides the groups (`sign_flips`, `permutations`, `block_permutations`, `cyclic_shifts`) and the actions `permute`, `permute_rows` and `flip_rows`; any `Group[E, m]` value is a group. See [resampling and cluster inference](https://quivers.dev/reference/qvr/resampling-and-cluster-inference/).
- `connected_components(mask, source, target)` labels the connected components of the subgraph a Boolean mask induces on a graph given by its edges, batched over the mask's leading axes. `std.clusters` builds cluster statistics on it: `clusters`, `cluster_mass`, `cluster_extent`, `max_cluster_mass`, `node_cluster_mass` and threshold-free cluster enhancement (`tfce`), so a cluster-based permutation test of sensor-by-time data is one `null` clause.
- `qvr migrate --dependency` migrates dependents across symbols that moved to another module of the dependency. It rewrites import paths and splits an import whose uses span several target modules into one import per module, keeping the alias for the module with the most uses.
- `qvr migrate --derivation URI [--derivation URI]... [--to PACKAGE]...` migrates a package across established derivations of its dependencies: the derivation's relation, restricted to the source releases the package is locked to and the target packages it uses, is a lens for every pair labeled `same`, `renamed`, or `adapted` with at most a minor change. The command rewrites names, import paths, and split imports, migrates the run records given as paths, adds the target packages some use maps to and removes each source no remaining use needs in `qvr.toml`, and reports each use of a dropped, unaccounted, or major-adapted symbol as `unmigratable` with the derivation's reason. Successive derivations compose, with each pair's label recomputed from its endpoints. Refusals: `migration-not-established`, `migration-ambiguous` (a used symbol duplicated into several targets, none of them already a dependency or named with `--to`), `migration-source-unlocked`, `migration-inconsistent` (a record that disagrees with the release's build), `migration-target-unknown`, and `migration-target-version`.
- Sparse matrices and Gaussian Markov random fields: [`SparseMatrix`][quivers.continuous.sparse.SparseMatrix] (a static coordinate pattern with batched values; products, transposes, sums, Kronecker products and sums, principal submatrices, graph Laplacians, random-walk structures and their null spaces), log determinants and solves by a fill-reducing sparse factorization whose derivative is the selected inverse, and [`GaussianMarkov`][quivers.continuous.gmrf.GaussianMarkov] with proper, intrinsic (pseudo-determinant on the complement of a declared null space) and linearly constrained fields, canonical parameterization, and sampling by back-substitution.
- Manifold bijectors: [`CayleyBijector`][quivers.continuous.manifold_bijectors.CayleyBijector] onto the Stiefel manifold and the rotation group with its closed-form volume factor, [`HouseholderBijector`][quivers.continuous.manifold_bijectors.HouseholderBijector], [`SymmetricExpBijector`][quivers.continuous.manifold_bijectors.SymmetricExpBijector] and [`CholeskyBijector`][quivers.continuous.manifold_bijectors.CholeskyBijector] onto positive-definite matrices, the [`Stiefel`][quivers.continuous.manifold_bijectors.Stiefel] constraint that inference samples through the Cayley map, and the Haar law [`StiefelUniform`][quivers.continuous.manifold_bijectors.StiefelUniform].
- Stationary series laws with missing samples and segment restarts: [`ArmaSeries`][quivers.continuous.stationary.ArmaSeries] (exact ARMA likelihood by the Kalman filter, optional white noise, closed form for a fully observed AR), [`CovarianceSeries`][quivers.continuous.stationary.CovarianceSeries] (compound symmetry, unstructured, fixed, Toeplitz and covariance-components covariances), [`SarSeries`][quivers.continuous.stationary.SarSeries], Student innovations for each, the partial-autocorrelation maps onto stationary and invertible coefficients, exact ARMA autocovariances, and the Whittle likelihood. The formula layer's ARMA residual covariance is computed by the same function.
- Builtins for these computations in programs, with sparse matrices passed as coordinate triples: `sparse_matvec`, `sparse_quadratic_form`, `sparse_solve`, `sparse_logdet`, `gmrf_log_density`, `arma_log_density`, `series_covariance_log_density`, `sar_log_density`, `pacf_to_ar`, `ar_to_pacf`, `pacf_to_ma`, `arma_autocovariance`, `arma_log_spectral_density` and `whittle_log_likelihood`. Every transpile target refuses them by name.
- Families `GaussianMarkov`, `ArmaSeries`, `CovarianceSeries` and `SarSeries`, drawn and observed in programs with coordinate-triple precisions and weights and `Bool` masks; missing samples are integrated out, and a `GaussianMarkov` field may be conditioned on linear constraints `constraint_matrix` and `constraint_value`. Each has a learned-parameter kernel, scores and draws through one recorded call so the compiled runtime traces it, and is refused by every transpile target.
- A scalar binding filling a vector parameter of any family under an `over` axis, such as `MultivariateNormal(loc=mu, ...) [over=Dim]`, is that number at every site on the compiled runtime, as on the reference machine.
- Complex numbers in QVR: a `Complex` scalar type and `Complex[...]` tensors, promoted from `Int` and `Real`, built by `complex`, `polar` and `cis` and read by `re`, `im`, `conj`, `abs` and `arg`, with complex arithmetic, `exp`, `log`, `sqrt`, powers, trigonometric and hyperbolic functions, equality, `sum`, `mean`, `prod` and `matmul`. The dense linear-algebra builtins take complex operands (Hermitian `cholesky`, `eigh` and `eigvalsh` with real eigenvalues, `adjoint` as the conjugate transpose), and the compiled runtime differentiates complex computations. See [complex numbers](https://quivers.dev/reference/qvr/complex-numbers/).
- Fourier transforms along an axis (`dft`, `idft`, `rdft`, `irdft`, with `n` and `norm` options), their frequency grids (`dft_frequencies`, `rdft_frequencies`) and the analytic signal (`analytic`), matching `numpy.fft` and SciPy's `hilbert`. See [Fourier transforms](https://quivers.dev/reference/qvr/fourier-transforms/).
- Convolution and filtering along an axis: `convolve` and `correlate` with full, same and valid modes by direct sums or transforms, `lfilter` with an initial state, `lfilter_zi`, `filtfilt`, `sosfilt` and `sosfiltfilt`, `resample_poly`, and the tapers `taper`, `kaiser_taper` and `dpss`, each matching SciPy and differentiable with respect to the signal, the coefficients and the state. [`quivers.core.signal`][quivers.core.signal] holds the batched implementations. See [convolution and filtering](https://quivers.dev/reference/qvr/convolution-and-filtering/).
- `segmented_fir` applies one finite impulse response along a tensor axis, starting at rest within each marked segment. The transpose runs in reverse time on the same segments. Both operations preserve gradients in the signal and taps. See [convolution and filtering](https://quivers.dev/reference/qvr/convolution-and-filtering/).
- [`ComplexNormal`][quivers.continuous.families.ComplexNormal] (circularly symmetric, or general with a pseudo-covariance) and [`ComplexWishart`][quivers.continuous.families.ComplexWishart] (Goodman's density, drawn by the complex Bartlett decomposition), registered as QVR families with Hermitian positive-definite supports, scored by the reference machine and the compiled runtime. Pyro, NumPyro, Stan, Turing and Gen transpile complex values and the Fourier transforms natively (Turing and Gen over FFTW). PyMC, Edward2, WebPPL, Church, BUGS and JAGS compute each complex value as the pair of its real and imaginary parts, and each transform as real matrices, except that BUGS and JAGS refuse the transforms. Every target draws `ComplexNormal` as the multivariate normal of its real coordinates, and refuses `ComplexWishart`, convolution and filtering by name.
- [`DependencyLens.from_relation`][quivers.packages.lenses.DependencyLens.from_relation] builds a dependency lens from a relation between [coproducts](https://ncatlab.org/nlab/show/coproduct) of package interfaces; [`DependencyLens.between`][quivers.packages.lenses.DependencyLens.between] is its special case for two versions of one package. [`DerivationMigrator`][quivers.packages.derivation_migration.DerivationMigrator] migrates a package across composed derivation steps.

- Dense linear algebra in QVR: `transpose`, `adjoint`, `diag`, `diagonal`, `trace`, `outer`, `kron`, `solve`, `triangular_solve`, `cholesky_solve`, `inverse`, `det`, `slogdet` (record `{logabs, sign}`), `logdet_pd`, `eigh` (record `{values, vectors}`), `eigvalsh`, `svd` (record `{s, u, v}`, reduced or `full=true`), `svdvals`, `qr` (record `{q, r}`, `mode="reduced"` or `"complete"`), `pinv` and `lstsq` and `matrix_rank` with a required tolerance, `matrix_power`, `expm`, `logm_spd`, `sqrtm_spd`, `powm_spd`, `vector_norm`, `matrix_norm`, and `cond`. Each is batched over leading axes, checked against the operands' named axes with a `kernel:<name>:<reason>` code, differentiable (the positive-definite matrix functions by the Daleckii-Krein formula, defined at repeated eigenvalues), and run by one batched Torch implementation on the reference machine and in the compiled runtime. A singular or indefinite input fails with the code `linalg:singular-system`, never a NaN, and under evaluation at many positions only the failing positions are refused. Pyro, NumPyro, and Edward2 spell the builtins their libraries compute exactly on batched operands; every other target refuses each by name. See [Dense linear algebra](https://quivers.dev/reference/qvr/linear-algebra/).
- One checked term, [`TensorKernel`][quivers.qiec.terms.TensorKernel], applies every registered tensor kernel ([`TensorKernelSpec`][quivers.qiec.tensor_kernels.TensorKernelSpec]: operands, typed static options, a shape and scalar-field rule, record or product results, one implementation, per-target spellings), so the checker, reference machine, compiled runtime, serialization, substitution, and transpilation read the registry rather than naming kernels.
- Axis arguments and order statistics in QVR (see [axes, order statistics, and compaction](https://quivers.dev/reference/qvr/axes-and-order-statistics/)). `axis=k` is a named static argument of every builtin that acts along an axis: the reductions and rowwise operations, `var`, `std` (`correction`), `amax`, `amin`, `argmax`, `argmin`, `cumprod`, `cummax`, `cummin`, `flip`, `softmin`, `glu`, `concat`, and `slice`. The checked term stores the axis counted from the end, so two spellings of one axis are one term. `slice` takes a start computed at run time, or a tensor of starts, and checks every window before it reads an entry. New builtins: `median`, `quantile` (linear interpolation of order statistics, scalar or vector levels, differentiable in the level), `topk` (record `{indices, values}`), stable `argsort` and `sort(..., descending=true)`, `gather`, `scatter_add`, `segment_sum`, `segment_max`, `segment_min` (ids computed at run time, a static segment count), N-dimensional multilinear and nearest `interpolate` with `border` or `zeros` padding, `compact(mask, values, capacity=c)` (record `{count, valid, values}`), `filter(xs, p, capacity=c)`, and `runs(labels, capacity=c)` (run-length encoding). A failed check of the data aborts the run with a code: `tensor-index:range`, `tensor-slice:range`, `tensor-quantile:level`, `tensor-compact:capacity`, or `tensor-runs:capacity`. Pyro and NumPyro render the builtins their libraries compute with the same rules, with options passed by keyword, and every other target refuses them by name. Reverse-mode gradients reach a likelihood's parameters through `marginalize` enumeration, deduction search, and handlers that runtime providers implement.
- [Ordered window reductions](https://quivers.dev/reference/qvr/axes-and-order-statistics/#ordered-window-reductions) apply a pure basis to supported point-event lags or integrate it over overlapping held intervals. Each query's accumulator adds the contributions in event order.
- `scan(xs, init, acc -> x -> body)` returns the accumulator after every step of a fold, stacked along the leading axis. `fold` and `scan` are loops at every extent, literal or symbolic: the checked step is one [`IndexFold`][quivers.qiec.terms.IndexFold] or [`IndexScan`][quivers.qiec.terms.IndexScan] value, or, when the step applies a function value or is written `let y <- fold(xs, init, acc -> x -> step(acc, x))` with a named computation, one [`Loop`][quivers.qiec.terms.Loop] computation whose effects run in index order. The checked term no longer grows with the number of items, and a 10^4-step program fold compiles in about a second. The host-language targets run a loop in a loop of the host language, Stan renders a scalar loop as a `for` loop, and BUGS and JAGS refuse it with the capability `loop`.
- Proximal MAP estimation: [`ProximalMAP`][quivers.inference.proximal_map.ProximalMAP] finds the posterior mode of a program whose log joint has kinks, with exact zeros, by accelerated proximal gradient with backtracking and adaptive restart, or by proximal alternating linearized minimization when a non-smooth term's parameters are latents. Families declare their proximal operators as they declare their supports: `Laplace` (soft thresholding), `GroupLaplace` (group soft thresholding), `Exponential`, `HalfNormal`, `HalfCauchy`, `Uniform`, `TruncatedNormal`, and `Restrict` to a closed interval. A non-smooth term without an operator, a non-smooth likelihood, or a non-smooth parameter that depends on latents is refused with a `proximal-*` code. [`ProximalMAPMethod`][quivers.modeling.ProximalMAPMethod] fits a model, and experiments use `infer proximal_map`. See [Proximal MAP](https://quivers.dev/api/inference/proximal/).
- `GroupLaplace(loc, scale)`, the multivariate Laplace law with density proportional to `exp(-‖x - loc‖₂ / scale)` over the last axis, whose mode under a Gaussian likelihood is the group lasso (an ℓ2,1 mixed-norm estimate). Every transpile target refuses it by name.
- Simulation-based inference, in [`quivers.inference.simulation`][quivers.inference.simulation]: rejection ABC ([`ABCRejection`][quivers.inference.simulation.ABCRejection]), adaptive sequential Monte Carlo ABC ([`ABCSMC`][quivers.inference.simulation.ABCSMC]), and pseudo-marginal Metropolis on the Gaussian synthetic likelihood ([`SyntheticLikelihood`][quivers.inference.simulation.SyntheticLikelihood]). Data are compared through the program's `report` bindings, named as summaries, under a Euclidean, l1, MAD-scaled, or Mahalanobis distance, and every population is simulated in one batched run of the program. [`SimulationMethod`][quivers.modeling.SimulationMethod] fits a model, and experiments use `infer abc`, `infer abc_smc`, and `infer synthetic_likelihood` with `summary = "name, ..."`. See [Simulation-based inference](https://quivers.dev/api/inference/simulation/).
- A vector-valued family under a plate (`[over=..., iid_over=...]`) draws one vector per plate row for every family whose draws are real vectors over an event axis, read from the family's declared event rank and support.
- [`std.ode`](https://quivers.dev/reference/stdlib/ode.qvr/) integrates ordinary differential equations over requested times with the Euler, explicit midpoint, Heun, Ralston, classical Runge-Kutta and 3/8-rule methods, each an instance of `odeint`, and by local linearization, which is exact on a linear system; each returns the state at every time, row 0 being the initial state. [`std.sde`](https://quivers.dev/reference/stdlib/sde.qvr/) integrates stochastic differential equations whose drift and diffusion are functions of the time and the state, driven by one row of standard normal innovations per step, each method an instance of `sdeint`: Euler-Maruyama (diagonal and general noise), Milstein, a derivative-free Runge-Kutta method of strong order 1, the strong order 3/2 schemes SRIW1 and SRA1 (additive noise), and the Stratonovich Heun method.
- Marginalized chains integrate out the message algebra their transition family declares (see [marginalized chains](https://quivers.dev/reference/qvr/probabilistic-programs/#marginalized-chains)). A [`DistributionFamily`][quivers.qiec.families.DistributionFamily] declares `chain_messages`: `Categorical` declares [`FiniteMessages`][quivers.qiec.chain_messages.FiniteMessages], summed by the forward algorithm, and `Normal` and `MultivariateNormal` declare [`GaussianMessages`][quivers.qiec.chain_messages.GaussianMessages], integrated by the Kalman filter. A scan over a cell that marginalizes a Gaussian state, `marginalize s : State <- MultivariateNormal(loc=..., scale_tril=...)` with `State` a `Real` object, adds the chain's exact log marginal likelihood to the joint on the reference machine and the compiled runtime. The compiler reads the transition and observation matrices from the cell's locations, which must be affine in the state. Spreads may be a scale, a covariance, a precision, or a Cholesky factor, and coefficients that read the entry vary with the position. An observation with weight 0 is missing, and any other weight tempers it exactly. A chain is refused with `scan:marginal:family`, `scan:marginal:affine`, or `scan:marginal:parameters` when its families declare no algebra, its locations are not affine, or its draws give their parameters in another form. A run given no value for an observed sequence of a marginalized chain, finite or Gaussian, draws it: the states are drawn jointly from their posterior given the bound responses by forward filtering and backward sampling ([`quivers.continuous.chain_draws`][quivers.continuous.chain_draws]), then the sequence from its observation, so ancestral runs, `rsample`, and `trace` simulate chains. A per-position law of a sequence is refused with `scan:marginal:law`, and a sequence drawn apart from its chain is refused with `scan:marginal:draw`. Every transpile target refuses a marginalized chain with `scan:marginal:no-lowering`.
- Gaussian message builtins (see [dense linear algebra](https://quivers.dev/reference/qvr/linear-algebra/#gaussian-messages)): `kalman_predict`, `kalman_update`, their square-root forms `kalman_predict_factor` and `kalman_update_factor` (QR array steps on Cholesky factors), and `rts_step`, the Rauch-Tung-Striebel smoothing step. Updates are in Joseph form, take an optional observation weight, and raise `linalg:singular-system` at an innovation covariance that is not positive definite. [`std.statespace`](https://quivers.dev/reference/stdlib/statespace.qvr/) composes them into `log_likelihood`, `kalman_filter`, `filtered_mean`, `rts_smoother`, `smoothed_mean`, the square-root `log_likelihood_sqrt`, and `log_likelihood_varying`, which takes per-position matrices; missing observations are weighted 0. [`quivers.continuous.kalman`][quivers.continuous.kalman] holds the batched torch steps. The builtin names are contextual: a computation, parameter, or local binding of one of these names keeps its meaning, and `qvr migrate` carries released source across unchanged.
- Pushforwards through any registered bijector (see [Pushforwards and bijectors](https://quivers.dev/reference/qvr/pushforwards/)). `Transformed(base=d, transforms=b)` takes a bijector's name, its application to parameters read at run time (`Affine(loc=t0, scale=1.0)`), or a chain `[Exp, Affine(loc=x, scale=2.0)]` applied first to last, in programs and `define` bodies. Links are typed as `Bijection[Real](domain, codomain)` between value shapes, a parameter over the observation's plate is read at its row, and the reference machine and the compiled runtime score, sample, and take recorded events of the pushforward. A subclass of [`Bijector`][quivers.continuous.bijectors.Bijector] that declares a [`BijectorContract`][quivers.qiec.bijectors.BijectorContract] is registered under its name ([`quivers.qiec.bijectors`][quivers.qiec.bijectors]), and every registered bijector is checked against `torch.func.jacrev`. New bijectors: [`LinearBijector`][quivers.continuous.bijectors.LinearBijector], [`LowerTriangularBijector`][quivers.continuous.bijectors.LowerTriangularBijector], [`UpperTriangularBijector`][quivers.continuous.bijectors.UpperTriangularBijector], and [`CholeskyAffineBijector`][quivers.continuous.bijectors.CholeskyAffineBijector].
- Distribution families declared in QVR (see [Declared distributions](https://quivers.dev/reference/qvr/declared-distributions/)). `distribution NAME[binders](parameters) [options] : TYPE` gives a family by its member computations: `log_density`, and optionally `sample` (whose own draws record no site; a family without one is observed but not drawn from), `log_cdf`, `log_ccdf`, `quantile`, `mean` and `variance`. A `define` may return a law of a declared family as a `Sampleable` value. The checker refuses a missing or mistyped member, an effectful pure member, a binder no shape fixes, and an unknown option; the declaration is exported, serialized and content hashed as a module item ([`DeclaredFamily`][quivers.qiec.declared_families.DeclaredFamily]). The reference machine and the compiled runtime ([`DeclaredTorchDistribution`][quivers.continuous.declared_laws.DeclaredTorchDistribution]) score, sample and differentiate a declared law, mapped over its plate at once, and measure a censored or truncated observation of one by its declared tails, or by integrating its density when it declares none. [`check_declared_family`][quivers.continuous.declared_checks.check_declared_family] tests a declaration's members against one another (normalization, a Kolmogorov-Smirnov test of the sampler, tails, quantile and moments) at a fixed seed. A [`FamilyCatalog`][quivers.family_catalog.FamilyCatalog] implementation may be an [`EventShapedFactory`][quivers.family_catalog.EventShapedFactory], built at the extents of one value. A `bijector NAME[binders](parameters) [options] : A -> B` declaration gives a bijection by its `forward`, `inverse` and `log_abs_det_jacobian` members, with `domain` and `codomain` options; a pushforward names it as a registered bijector, alone, applied to parameters, or in a chain, and both runtimes push laws through it with gradients ([`DeclaredTorchBijector`][quivers.continuous.declared_bijections.DeclaredTorchBijector]). A declaration taking a registered bijector's name is refused. [`check_declared_bijector`][quivers.continuous.declared_checks.check_declared_bijector] tests both round trips, the codomain, and the log determinant against automatic differentiation. [`FamilyCatalog.with_bijector`][quivers.family_catalog.FamilyCatalog.with_bijector] holds a compilation-local bijector.
- The [recorded-event options](https://quivers.dev/reference/qvr/probabilistic-programs/#recorded-events) `cens`, `cens_upper`, `trunc_lower`, and `trunc_upper` are documented with the score each row contributes.
- Sizes multiply: `nat_mul(a, b)` is a Nat index beside `nat_add`, and a size is held as a polynomial in its variables, so `Fin nat_mul(n, m)` and `Fin nat_mul(m, n)` are one axis (see [size arithmetic](https://quivers.dev/reference/qvr/types-and-indexed-families/#natural-number-extent-arithmetic)). Binding infers a factor from tensor lengths once the other factors are known. [`IndexProduct`][quivers.qiec.types.IndexProduct], [`multiply_indices`][quivers.qiec.types.multiply_indices], [`divide_indices`][quivers.qiec.types.divide_indices] and [`evaluate_index`][quivers.qiec.types.evaluate_index] state and compute these sizes.
- Product axes (see [product axes](https://quivers.dev/reference/qvr/finite-axes/#product-axes)): `flatten(x)` merges two adjacent axes into their product, `A * B` for axes named by types and `Fin nat_mul(n, m)` for positional ones, and `unflatten(y)` splits a product axis back, reading the factors of a named axis from its type and a positional axis's from `inner` or `outer`. `matmul` contracts product axes and `kron` forms them, positional sizes multiplying.
- Signatures state every kind of declaration (see [signatures](https://quivers.dev/reference/qvr/signatures-and-functors/#programs-morphisms-and-nested-modules)): a `program` by its header, its effect bound and the type of its value; a `morphism` by its type and options; a nested `module M : S`; and `include S` for the items, laws and constraints of another signature. Any other declaration is stated in full.
- An `alphabet` item is matched by an index sort of constructors without arguments as well as by an enumerated object. Generic code builds variants, records, products and families over its parameters' alphabets and uses them as axes (see [abstract alphabets](https://quivers.dev/reference/qvr/finite-axes/#abstract-alphabets)); a `case` function applies to a binder over a variant; a symbol is written bare where a value of its object is expected; and a constructed index such as `r[<venous = v>]` selects by an injection of a binder.
- A package interface lists the exports of every exported module under the module's path, at any depth. A member of a module defined by applying a functor, such as `fmri.vascular.Classic.rates` of `module Classic = Scale(Fast)`, is identified by the content hash of the specialized declaration, so equal applications in two packages have equal identities and a hand-written twin of the declaration is `same` or `renamed` in a derivation (see [interfaces](https://quivers.dev/reference/qvr/packages/#versions-from-interface-diffs)).
- A program's `let` of a lambda, and a computation named in a program step, are function values: applied in the program or passed to a computation that takes a function, as in a define.
- Differential equations (see [differential equations](https://quivers.dev/reference/qvr/differential-equations/)): `odeint(f, x0, ts)` integrates an ordinary differential equation and returns the state at every requested time, and `sdeint(f, g, x0, ts, z)` integrates a stochastic one driven by given standard normal innovations. `odeint` runs any explicit Runge-Kutta tableau (`euler` through `rk4`, `rk38`, `bosh3`, `dopri5`, `tsit5`) with fixed steps or adaptive steps under error control, a bounded step count and dense output, the stiff Rosenbrock methods `ros34pw3` and `rodas5p`, gradients that are direct or by the adjoint method, and conduction delays by their first-order approximation. `sdeint` runs Euler-Maruyama, Milstein, Platen's scheme, stochastic Heun, and Rößler's strong order 3/2 schemes SRIW1 and SRA1, for diagonal or general noise, in the Ito or the Stratonovich calculus. The state may be a record or product of tensors. A tensor kernel's operand may be a function value, whose captured tensors the kernel reads as explicit parameters, or such a structure ([`quivers.qiec.kernel_functions`][quivers.qiec.kernel_functions]); the integrators are [`quivers.ode`][quivers.ode].

### Changed

- The compiler specializes pure imported computations at their checked static arguments. Within those calls it can select a branch from a known finite constructor, retaining tensor operations in the compiled caller.
- [`AffineBijector`][quivers.continuous.bijectors.AffineBijector] takes `loc` and `scale`, the names its QVR application uses. Bijector names resolve through the registry, and `BIJECTORS_BY_NAME` is removed.

- The compiled runtime's log joint records the torch calls of the prepared joint once per layout of the values it scores and replays them as straight-line code, so a later evaluation runs no elaboration, handler, or family code. A replay checks every value the recording read and keeps each draw on its generator; a run whose checks fail takes another path, which is recorded in turn, up to four paths for each layout. Replays read the operand of an exact identity, such as a scale by one or a reshape to the same layout, and make a repeated call on unchanged values once. Computations over unchanged values that carry no gradient, such as a covariance's Cholesky factor, are reused until the value changes. The reference machine and the compiled runtime score a family at its arguments as separate parameters ([`PartsDensity`][quivers.continuous.parameter_parts.PartsDensity]) rather than packing them into one input and slicing it apart again. The log joint and its gradient agree with the reference machine bit for bit.
- A comprehension runs on whole tensors in the reference machine and the compiled runtime (see [tabulation, selection, and reduction](https://quivers.dev/semantics/finite-axes/#3-tabulation-selection-and-reduction)). Its body is evaluated once, mapped over every index, not entry by entry. A selection of a tensor by the indices is a view, so `for k, c, n. x[c, n] * tapers[k, n]` allocates only its entries. A comprehension inside the body is evaluated first as a table of its own. A conditional on the index evaluates each arm only at the indices that take it. Entries that are tuples, records, or distributions are stacked field by field. An entry with no tensor form fails with `tabulation:host-entry`, and a host value that varies with the index fails with `tabulation:host-control`. A run's numbers are the promotion of its input's dtype with the dtypes of its data, so `float64` data give a `float64` log joint.
- The runs of a call, and the draws of a sample shape, are made as one run mapped over positions in a single mapped execution. Every draw is independent across the runs, a check refuses the run whose value fails it with `RefusedRunError`, and a handler on the stack sees each run as a run made alone. A program that compiles to a forward plan replays its mapped run as recorded operations. `prior_draws` and the simulations of `ABCRejection`, `ABCSMC`, and `SyntheticLikelihood` run this way.
- `prior_draws`, `Predictive`, and a sample shape take each site's draws from the seeded stream at once, in site order. The same seed and the same number of draws reproduce the draws exactly, and a run of more draws is not an extension of a run of fewer. Every distribution's sampler draws all runs together, so rejection and masked samplers (`COMPoisson`, the zero-inflated and hurdle families, `Multinomial`, `DirichletMultinomial`) draw in mapped runs.
- `Predictive` draws every posterior draw and row in one call of `forward_runs`. An observation whose response leaves out a one-dimensional codomain's event axis draws at the response's layout.
- A drawn observation holds its values at the layout of the observation's datum, as a given value does: an observation over `Row` of a `Real 1` family draws `(|Row|,)` per run, so a `report` or `let` reads a simulated observation as it reads the data.
- `cholesky` fails with the code `linalg:singular-system` at a matrix that is not numerically positive definite, on the reference machine and in the compiled runtime. Pyro, NumPyro, and Edward2 also render it.
- The record lexicons live in the repository's `lexicons/` directory at the paths their NSIDs name. `tools/lexicons/publish.py` publishes them as `com.atproto.lexicon.schema` records keyed by NSID and prints the `_lexicon` TXT records resolution by NSID needs, and `tools/lexicons/check.py` compares the published records with the files. Every record the package tools write is validated against them in the tests, and CI refuses a lexicon change that breaks atproto's evolution rules. A version record lists its workspace dependencies (`workspaces`), and a package's metadata record may name its current `source`.
- [`SMCMethod`][quivers.modeling.SMCMethod] returns a [`ModelFit`][quivers.modeling.ModelFit] whose posterior is an [`SMCDraws`][quivers.inference.SMCDraws]: the final particles on one draw axis, with the run's [`SMCResult`][quivers.inference.SMCResult] in `posterior.result`.

- A declaration the checked core does not keep (a record, a signature, a nested module, a notation, a pattern synonym, a deduction signature, a `meta` definition) has an interface identity computed from its resolved syntax, in which its name, its module, and the import aliases it is written through do not enter, and references are the identities of what they name. The interface identities of such symbols differ from those computed from their declaring lines, so `qvr bump` across this change can report them as changed or renamed. Semiring declarations are identified by their content hash.

- A fixed distribution's constructor receives the floating dtype of its literal parameters: [`FixedDistribution`][quivers.continuous.inline.FixedDistribution] calls `make_dist(batch, device, dtype)`. Literal parameters are built at the promotion of the floating dtypes of the parameter input and the scored value, at Float64 when a density is scored with no floating input, and at the default dtype when a draw has none.

- The Minimalist Grammar reading-time example, Tenure in Minimalist Parsing, computes its Tenure values with `mg.memory` from the `mg` package. The gallery's package-backed examples require the current releases of `grammar`, `categorial`, `ccg`, and `mg`.

- A bare `~ Family` kernel morphism reads its parameters off the family registry on the reference machine, in the latent-weight expansion and in the transpile plan, as the compiled runtime does: each [`FamilySpec`][quivers.continuous.family_spec.FamilySpec] declares its kernel heads ([`learned_heads`][quivers.continuous.family_spec.FamilySpec.learned_heads]), and [`kernel_layout`][quivers.dsl.kernel_heads.kernel_layout] lays them out from the family's parameter ranks, constraints and shapes. A `lower_cholesky` parameter is read from a packed lower triangle with a softplus diagonal, and a `positive_definite` one is that factor times its transpose, so `GroupLaplace`, `LowRankMVN` (with the `rank` option), `ArmaSeries`, `CovarianceSeries`, `MultivariateStudentT`, `AdditiveLogRatioNormal` and the other vector families draw through a learned kernel on both machines, and `MultivariateNormal` and `MatrixNormal` kernels learn their location and covariance factors on every machine. A kernel over a product of finite objects reads one table row per tuple of elements. A family whose required parameters are integer or boolean structure, such as `GaussianMarkov`, `SarSeries` or `Binomial`, has no learned kernel and is refused with a diagnostic naming the structure to bind as arguments. The transpile plan binds a computed head, such as a Cholesky factor, as one deterministic before the draw.

- A loop records each site it performs as one stacked value. The value carries an occurrence axis per enclosing loop after the run axis, in iteration order. For instance, a scan with batch size `B` and `T` steps records, draws, and scores `h` with shape `(B, T, *event)`. Loop bindings and scores use the same layout. Each occurrence axis must match the number of occurrences reached, and a scanned site's per-position labels such as `h@0` are refused. Sites reached by recursion outside loops keep their `<site>@<n>` labels. The compiled joint executes the loop body once per iteration, and the reference machine also runs in time linear in the trip count.

- On CPU, the incomplete beta and gamma functions evaluate batches in native PyTorch kernels. The kernels also compute the derivative with respect to the integration limit. The tensor implementations handle shape derivatives and higher derivatives.

### Fixed

- Calls through an import alias resolve to the imported computation when a local value shares the module root name.
- A computation defined in the module takes precedence over a builtin of the same name in [computation calls](../reference/qvr/computations.md#calls-and-row-propagation), including direct operands. A pure expression reads its result through a computation binding.
- `MixtureNormal` and `Mixture` share one component index among their weights, locations, scales, and components, so a number for `loc` or `scale` is the constant vector over the components the weights fix, and parameters over different numbers of components are refused when the module is checked.
- The compiled runtime builds literal family parameters at the precision of the scored value when it is Float64. This keeps, for instance, the log normalizer of `HalfNormal(scale=1.0)` at Float64 precision, where casting `log 2` to Float32 would shift it by approximately `1.9e-9`. Other literal priors can differ by up to `1e-7` under that cast. Literal list parameters are read at the same working precision.
- `VonMises` in the compiled runtime takes its log normalizer from the exponentially scaled Bessel function, so it agrees with the reference machine to Float64 rounding. The approximation in `torch.distributions.VonMises` agrees to about `1e-7`.
- The reference machine, QVR programs, and [`ConditionalHorseshoe`][quivers.continuous.families.ConditionalHorseshoe] score `Horseshoe` by its closed-form marginal, `log(exp(u) E1(u)) - log(scale) - log(2 pi^3) / 2`, where `u = x^2 / (2 scale^2)`. A 16-point quadrature can differ from this expression by up to 0.14 near zero.
- The reference machine computes the `COMPoisson` normalizer to Float64 rounding, stopping once the certified tail is below half an ulp of the sum.
- The reference machine and compiled runtime build a `let` bound to a number or to an expression of numbers that reads no floating binding at the run's working precision. [`literal_precision`][quivers.continuous.literal_precision.literal_precision] promotes the floating dtypes of the input and the values given to the run. Building `let c = 0.05` at Float32 in a Float64 run can shift the Float64 log joint by about `1e-9` relative. A draw with no floating input or value keeps the default dtype.
- On the reference machine, globally adaptive Gauss-Kronrod quadrature computes the mass of a `Restrict` of a continuous base with no closed-form distribution function to Float64 rounding. This includes `StudentT`, `Cauchy`, `Laplace`, `LogNormal`, `Gumbel`, and `Logistic`. The quadrature refuses an interval it cannot certify. At absolute tolerance `1e-12`, adaptive Simpson quadrature can differ by up to 300 ulps on these log densities.
- The reference machine scores `Normal`, `HalfNormal`, `Cauchy`, `HalfCauchy`, `StudentT`, `HalfStudentT`, `InverseGaussian`, `Gumbel`, and `Weibull` at points as far out as the largest float. It returns the log density when representable and `-inf` when the log density is below the float range. Quadrature over a truncated `StudentT` can evaluate points near `1e300`.
- `Horseshoe` has a finite log density at every nonzero point on both machines, including subnormal points where `x^2 / (2 scale^2)` underflows.
- The compiled runtime draws and scores `LogisticNormal(loc=..., scale=...)` over its event axis, written `[over=K]` or as an annotation `w : K`, as a point of the `K`-simplex. Each scalar parameter is shared across the `K - 1` stick-breaking coordinates. Over a one-point axis, both machines give the unique point log density 0.
- Gen and Stan score computed observations at the value of the observed binding. For a pushforward, this gives the base density at the preimage plus the log absolute determinant of the inverse Jacobian.
- A target that represents complex numbers by pairs of reals broadcasts both components to the shape of the complex result.

## [0.89.0] - 2026-12-14

### Added

- Publish a version of a Git workspace with `qvr publish-workspace`. The package index discovers community and official publishers' workspaces and links each member to the package release pinned by the workspace.

- The package index shows package descriptions, verified publisher handles, and direct dependent counts. Browse packages as a list or dependency graph, and visit a publisher’s profile to see their packages. Publishers can edit their profiles with their AT Protocol accounts.

- Publishers can set a short package description and searchable tags with `qvr metadata`. Tags can refer to concepts in Wikidata or other knowledge bases. These edits leave published version pins unchanged.
- Publisher profiles support custom links and a Quivers bio. Sign-in suggests handles, and account owners can edit their profiles before publishing a package.

### Changed

- The semantics gallery shows how published grammar packages combine with QVR models of quantifier scope, entailment, reading time, and term reconstruction.

### Fixed

- Literate package documentation renders inline and displayed mathematics. Code blocks and tables share the surrounding text’s reading width. Long lines and wide tables scroll inside their blocks.
- The package index and package pages show declared dependencies between visible packages, including connections between neighbors of the selected package.
- `qvr hash` searches a directory for sources without entering the `.qvr` package cache of each project, whose fetched dependencies are not sources of that project.

## [0.88.0] - 2026-12-11

### Added

- The package index uses the documentation lexer's syntax highlighting for QVR source and tests. Its module and package graphs follow imports, dependencies, and dependents for the selected release.

### Changed

- `qvr lock` reuses the module hashes recorded by package publishers. Use `qvr build` to check those hashes and compile the root, or `qvr lock --check` to perform those checks before writing the lockfile. Independent module checks run in parallel, with an adjustable limit set by `--jobs`.

### Fixed

- Package index navigation preserves scroll position across views and restores it with Back and Forward. Package help stays in the catalogue, and the site header distinguishes the index from the documentation sections.
- Literate module documentation shows a collapsible outline with nested headings and marks the linked section.

## [0.87.0] - 2026-12-11

### Added

- `qvr new --literate` and `qvr init --literate` start a package with a `.qvr.md` module and an executable example. Existing modules keep their original format.
- Projects adopting standalone grammar packages can opt into `qvr migrate --grammar-packages`. Existing imports of the bundled modules continue to work.
- The [package index](https://quivers.dev/packages/) reads public atproto grants and community publications in parallel. It renders literate source at the selected GitHub or Tangled commit.
- `std.math` provides nine real constants through pure computations such as `pi()`, `ln2()` and `euler_gamma()`.
- A package can declare its Quivers runtime requirement with `quivers = ">=0.86"` in `[package]`. Both registries record the constraint, and resolution checks it for each selected release.
- Publishers can request a short name with `qvr request-grant`. Index maintainers can run `qvr notify-grants` to receive pending reviews by email and public Bluesky mention. Each recipient has a separate delivery history.

### Fixed

- `quivers.dsl.load` and `load_deduction` resolve imports in a package’s build for both source formats. An explicit `roots` argument keeps the caller’s search path.
- After `qvr fetch`, module commands such as `qvr test` and `qvr check` can read locked atproto dependencies offline.
- Publishers can export and re-export index constructors. The package interface records each constructor’s position in the sort and its arity.
- Recursive `qvr test` and `qvr migrate` runs skip dependencies in the project’s `.qvr` cache.
- The grammar examples distinguish lexical from phrasal raising and test which derivations require each composition rule. The discontinuous grammar now traces a complete derivation.
- Dependency migrations now preserve the prose, fences and line endings surrounding renamed symbols in literate modules.
- `qvr init` recognizes an existing `.qvr.md` module and reports an ambiguity if both source formats are present.

## [0.86.0] - 2026-12-10

### Added

- **Positive relation support.** `support(R)` on a one-tape Markov or LogProb relation gives weight one to each word spelled by a nonzero accepting path. Zero-weight paths do not contribute, and several positive paths contribute one accepted word. Construction uses the query’s state and work limits.
- **Relation weight instances.** `instantiate(R, "scope")` prefixes each live weight field of a primitive or derived relation so several instances can use independent values in one recipe. Indexed weights keep their axes, constants keep their values, and a repeated namespace and field share one parameter.
- **Abstract alphabet and relation signatures.** A study signature can specify an enumerated alphabet with `alphabet A` and a relation by its algebra, ordered tapes, and live weights record. A generic body checks queries, recipes, and arc schemata with those interfaces. Its relations specialize to the matching module's symbols and arcs. `alphabet A [decoding=unique]` checks that a raw spelling has at most one decoding and permits raw-text tape queries. A schema's weights keep their axes when a guard leaves no arcs.
- **Literate modules in packages.** A `.qvr.md` file in a package namespace is discovered and pinned like a `.qvr` module. `qvr test --root DIR` resolves imports below the declared roots, including in mutation tests.
- **Enumerated objects as finite types.** An enumerated object `object Sigma : {a, i, b}` used as a type is the closed family of its symbols in declared order, so `Real[Sigma]` has one entry per symbol, `Sigma.i` is a symbol, `t[Sigma.i]` selects one, and `case` analyses one; an object declared as another (`object V : Sigma`) is the same type. The family is declared only in a module that uses the object as a type, and an object that repeats a symbol is refused as a type.
- **Relation weights typed by their alphabets.** An indexed weight `w[x, y]` of a relation is a field of `R.Weights` and `R.Counts` with one axis per index: an axis over an enumerated object is that object as a finite type, and an axis over a range of integers is `Fin n`, in the canonical axis order of finite axes (object axes sorted by name, then range axes as written). So `copy[x]` with `x` over `Sigma` is `Real[Sigma]`, and its count for `a` is `counts.copy[Sigma.a]`. A record literal passed for a relation query's weights elaborates each required field against its type, so a list literal there is typed by the alphabet; a positional tensor of the same size is refused for such a field.
- **Quoted symbol names.** `Sigma."tʃ"` names the symbol `tʃ` of the enumerated object `Sigma` as a value, an index, and a `case` pattern, as `Sigma.a` names `a`; it is one token, and `Sigma."a"` is the name `Sigma.a`. A member that is no symbol of the object is refused, listing its symbols. Released source that writes a name, a `.`, and a string literal with no space between, as in a binder pattern `C(x."a")`, is migrated by writing a space after the `.`.
- **Call arguments checked against their parameters.** Each argument of a computation call is checked against its parameter's declared type under the call's static arguments, so an integral literal passed for a `Real` parameter is a `Real`, a list literal passed for a tensor over finite types is typed by those types, and `D.None` passed for an option parameter needs no annotation, as in `G.v.option(D.None)`. An argument of another type is refused as before; a list literal of the wrong length is refused at the literal, naming the expected type.
- **List literals over finite axes.** A list literal checked against a tensor over finite types, as in `let t : Real[Place] = [1.0, 2.0]`, lists one entry per element of the axis's type in its element order and has that type; a literal of another length is refused, naming the type.
- **Words as lists of symbol names, and optional transcriptions.** A module that imports `std.data` gets, for each tape `K` of a relation, `R.tapeK_symbols(xs)`, the word whose symbols `xs : List[String]` names in order, and `R.symbolsK(word)`, the names of an observed word's symbols, so a word of multi-character symbols is never spelled out and read back. Each string graph variable gets `G.v.option(t)`, which reads `t : Option[String]` as `G.v.any` for `None` and as `G.v.word(text)` for `Some(text)`. A name outside the alphabet and an unobserved word are refused at run time by name, `G.v.option` is refused where `G.v.word` is, and without `std.data` each member is refused where it is called, naming the import. The conversions are served by the foreign descriptor `quivers.qiec.TapeSymbols`.
- **Upstream experiments of other modules.** `data x <- experiment Study.recordings` reads the experiment `recordings` of the module the reader imports as `Study`, and an unaliased import's path qualifies the name the same way. The upstream is planned at its own file, as a direct run of it is, so its point hashes, its data and `dependency` clauses, and its pins are its own module's, and `qvr experiment lock` writes its pins to its own module's lockfile. Experiments are identified by module and name (`ExperimentRef`, `upstream_experiment`); a qualifier naming no import, a hole, or a module without the experiment is refused at the clause. `PlannedUpstream` carries the upstream's `module` and `file`, and a record's upstream entries and PROV account name the module.
- **Row match structures.** `RecordStructure` and `VariantStructure`, the matching structures of records and variants over closed rows, are exported from `quivers.dsl.patterns`, and `structure_of` returns them for those types.
- **Experiment module providers.** An experiment plan reads its checked module from the `ExperimentModules` provider installed with `using_experiment_modules`, as a fit reads its lowering from a program-lowerings provider. The default, `DirectExperimentModules`, checks the program on each plan; `qvr` commands install one that keeps the module in the project cache.
- **A batch chooses its evaluation of long observations by how often it is evaluated.** The fully observed items of a batched relation query whose observed plan may exceed the bound of the shared expansion take their own plans, compiled once and kept, when the caller evaluates the same queries repeatedly. When it evaluates them once, they are evaluated together by ArcWeight's pushed evaluator, which compiles each observation into the recipe under the item's limits for the call. The `evaluations` switch of [`EngineOptions`][quivers.core.relations.engine.EngineOptions] declares `"repeated"` or `"once"`; undeclared, the queries are read as repeated, and [`BoundModel.trace`][quivers.modeling.model.BoundModel.trace] declares `"once"`. Both routes give the same values and slot gradients, bit for bit. An item ArcWeight refuses is answered by its single query, which decides the refusal. [`ObservedKernel.form`][quivers.core.relations.engine.ObservedKernel.form] states the rule, and the `observed` switch forces the shared form, the pushed form, or neither (`"shared"`, `"pushed"`, `"plan"`).

- **String graph queries.** A string graph whose variables have enumerated alphabets generates `weight`, `expected_counts`, `best`, `sample`, and `entropy` over one record of observations, `G.Observations`, in which an omitted variable is unobserved, and for each variable `v` a word family `G.v.Word` with `G.v.word`, `G.v.split`, `G.v.any`, `G.v.text`, and the conditional `G.v.log_prob`. Each connected component evaluates as the relation that joins its factors on their shared variables, so the queries are exact on forests; a query of a graph with a cycle is refused where it is called, naming the factor that closes it. A transpile target refuses an entry that reaches one with `qiec:capability:string-graph-query:ENTRY`.
- **Ranked words and pruned beliefs of string graph variables.** A module that imports `std.data` gets, for each string graph variable `v`, `G.v.best(k, obs, w, lim)`, the `k` most probable words of `v` with their exact conditional log probabilities, certified against the mass of the paths not yet enumerated and bounded by `work`, and `G.v.beliefs(cand, obs, w, lim)`, beam-pruned sum-product beliefs over candidate words given in `G.Candidates`, with the limits `beam`, `entries`, `iterations`, `tolerance`, and `damping`. Both return a `std.data` list of `G.v.Ranked` records. A word's score sums all its paths, so `G.v.best` ranks strings by their mass, and it ranks a component whose machine is cyclic under the observations, such as a deleting channel. Beliefs and renderings are served on graphs with cycles.
- **Checked modules kept between runs.** `qvr run FILE` and a fit keep their checked modules in the project cache, keyed by the root file and the engine and checked against the digest of every other file the check read, so a run of an unchanged module does not check it again. Each entry is signed with a key in the user's configuration directory (`$XDG_CONFIG_HOME/quivers/cache-key`); an unsigned entry or one signed with another key, such as a cache inside someone else's project, is never loaded and is rebuilt.
- **Fixed words by symbol name.** A string graph variable's `[observed=(...)]` word may name the symbols of an enumerated alphabet, bare or quoted, as well as give their indices.
- **Relation engine in Python.** `quivers.core.relations.engine` exports the structural backends (`NumpyBackend`, `ArcWeightBackend`), the interchange schema with its label and weight conversions, compiled observation and recipe queries, the batched entry point `batch_totals`, and the engine switches (`EngineOptions`, `engine_options`), documented on the relation engine reference page.
- **Ranked and sampled paths on compiled plans.** `PathRanking` returns the best path, the `k` best paths, or the best path of each of the `k` best distinct words of a compiled plan, under an exact total order on weight, uses, and words; `PathSampler` draws paths in proportion to their weights. A relation's `best` and `sample` queries run on the engine.

### Changed

- **Breaking: the ArcWeight backend reads interchange schema 2.** [`SCHEMA_VERSION`][quivers.core.relations.engine.SCHEMA_VERSION] is 2 and an installed ArcWeight that writes another schema is refused, naming both versions. A [`StructuralPlan`][quivers.core.relations.engine.StructuralPlan] lists the sources of a final weight as it lists an arc's (`final_source_offsets`, `final_source_kinds`, `final_source_indices`), so a final weight a phi composition reaches through failure arcs multiplies their weights too. Every arc and final weight is the left fold of its sources, leaf by leaf and within a leaf in the listed order, the canonical order of ArcWeight's provenance.
- **Breaking: an upstream data clause is a data source.** `data x <- experiment E` is an `ExperimentData` whose source is `ExperimentDataExperiment`, the third alternative of `ExperimentDataSource` beside files and dependencies, so the emitter keeps the authored order of every data clause. `ExperimentUpstream` and `ExperimentDecl.upstreams` are gone; `ExperimentDecl.content_data()` and `ExperimentDecl.upstream_data()` select the clauses by source.
- **`qvr weave --check` reports every problem and what changed.** Each `{experiment}` directive is checked on its own, so a planning failure or stale result in one does not hide another, and every diagnostic names its experiment. A stale result names the hash inputs that changed, from what its body records: its program, a data file, an experiment it reads whose own result is stale, or otherwise its settings. `DocumentProblem` carries `experiment` and `changed`; `stale_inputs` returns them as `StaleInputs`, and `ExperimentDirective.recorded` reads a woven body's fields, each a `WovenField`.
- **A weave computes only stale and missing results.** `qvr weave` leaves a directive whose woven result records the experiment's current hash as it is, without running or reading its experiment, so a weave with an empty store computes only what `--check` reports; `--rerun` rewrites every directive.
- **Each package imports alone.** A package binds the names it re-exports when they are first used, so `import quivers` loads no subpackage, and importing one module of a package loads that module and what it imports rather than the whole package. `quivers.continuous`, `quivers.effects`, `quivers.inference`, `quivers.dsl`, and `quivers.modeling` each import in a fresh interpreter, and no import cycle runs between two of them. Importing a module no longer depends on which module was imported first, and a program built in Python runs on the reference machine without importing `quivers.effects` first.
- **Breaking: the structural runtime is in `quivers.structural`.** The module `quivers.qiec.structural_runtime` is `quivers.structural.runtime`, and `FiniteDecoderSupport`, `PreparedDecoderSupport`, `StructuralRuntimeProvider`, `run_structural`, `structural_handler_definition`, `structural_runtime_configuration`, `structural_runtime_provider`, `host_arguments`, `host_result`, `module_families`, and `prepared_support` are imported from `quivers.structural` instead of `quivers.qiec`.
- **Plated matrix draws.** A plate of a matrix family's draws ([`PlateDraw`][quivers.continuous.plate.PlateDraw] over a Wishart, an inverse Wishart, an LKJ Cholesky factor, or another matrix-valued family) holds each row as a matrix: four `3 x 3` Cholesky factors are a `(4, 3, 3)` tensor, as the checked program types the site, and a body indexes it as `sigma[i, j, k]`. A flat `(4, 9)` value is scored the same way.
- **A draw's batch axes.** A sampled value holds its batch axes in one order, which the checked program and the compiled runtime share: the annotation when it is the plate, then each `iid_over` axis the annotation does not name, then the `over` axes beyond the family's event rank. An annotation beside `iid_over` keeps its own reading: `let x : A <- sample Normal(loc=0.0, scale=1.0) [iid_over=I]` is an `A x I` array, and `let p : K <- sample Dirichlet(concentration=1.0) [iid_over=I]` one point of the `K`-simplex per element of `I`. An argument over the plate's rows is read one entry per row; an argument's own extra axes are the batch only of a draw nothing else plates.
- **An annotation beside arguments that fix the event is the plate.** On a draw of a vector or matrix family that writes no `over`, the annotation is the plate whenever an argument written as a tensor fixes the event, whatever the event's size: `let s : Dim <- sample Wishart(df=4.0, covariance_matrix=[[1.0, 0.5], [0.5, 1.25]])` draws one `2 x 2` matrix per element of `Dim`. A single number spread over the annotated axis and a data input the draw types fix no event. One variate over the annotated axis is written with `over`, which the annotation restates: `[over=[Dim, Dim]]` for a matrix family, `[over=K]` for a vector family. `qvr migrate` adds that `over` to every released draw whose arguments fixed an event of the annotated object's extent, and refuses a draw whose event depends on a binding it cannot read, naming the option to write.
- **The engine identity reads content.** [`engine_identity`][quivers.incremental.engine.engine_identity] digests every file of the installed package by content (its modules and package data, such as the transpiler runtimes, but not hidden entries such as a volume's AppleDouble `._*` files, nor bytecode caches), so touching a file keeps cached fits, modules and experiment records and an edit misses them. It also names the numerical backends the engine can load ([`backend_identities`][quivers.incremental.engine.backend_identities]): torch, NumPy, and ArcWeight by its version and the content of its installed files, or as absent.

- **Breaking: text relation queries take records.** A relation over single-character alphabets generates `R.weight`, `R.log_prob`, and `R.expected_arc_counts`, each taking one observation per tape, a weights record with a field per weight name, and a `std.strings` `Limits` record, in place of `R.pair_weight`, `R.conditional_log_prob`, and `R.expected_edit_count`, which took a weights vector in slot order and two bounds. `qvr migrate` rewrites each call in released source: a weights vector `w` becomes the record of its entries by slot (`{one = w[0], copy = w[1], ...}`, the weights of the initial marks, the arcs, and the final marks in order, each name at its first use), a weights list gives its entries directly, the bounds become `{states = S, work = K, closure = 0}`, and an expected edit count bound by `let x <- R.expected_edit_count(..., E)` becomes the bound arc counts followed by `let x = sum(counts * E)`. It refuses, at the call, a relation declared in another module, a weights list of another length than the relation's weights, and an expected edit count inside an expression.
- **Fit hashes cover what the entry reaches.** A fit's source digest, in its cache key and in an experiment's point hash, covers only the statements its entry reaches, in the root and in imported modules, so removing another program or adding an unrelated declaration keeps a fit's hash. Fit hashes of earlier releases do not match these, so each stored fit is computed again on its next run.
- **Breaking: Relation topologies are typed immutable models.** `Arc`, `Boundary`, and `RelationTopology` are didactic models with keyword-only construction, equality, hashing, and immutable updates through `with_`, which validates the updated record. An arc's states, weight slot, and labels, a boundary's state and weight slot, and a topology's tables, tapes, state count, weight names, and symbols are checked on construction and on every update; an invalid field raises `didactic.ValidationError`. Tables and labels are tuples.
- **Fixed-word path ranking.** `FixedStringQuery.best_path`, `best_path_weight`, and `k_best_paths`, and the fixed path-rank requests of QVR, rank cyclic observations as well as acyclic ones. Among paths of equal weight, fewer arcs rank first, then fewer uses of each weight slot in slot order, then the earlier initial mark and arc occurrence IDs. A cycle whose weight exceeds one leaves no path of maximum weight and is refused. A path-rank request's `max_rank_work` bounds the weight-slot reads plus the `ranking_work` of its graph: the relaxations and comparisons that order each state's ways on, and the queue entries of the first `k` paths, so the search work grows with `k` and the path length rather than with a state's out-degree.
- **`best` tie rule.** Among paths of maximum weight, `best` chooses by fewest weight uses, then words, then uses weight by weight, so the result is the same for every way a derived relation is built. Weights are compared exactly. `best` is not bounded by the `closure` limit, since it closes no cycle.
- **Resuming once per item of a data-sized traversal.** In a handler clause declared `resumes omega`, `traverse(xs, x -> resume(x))` may run over a tensor whose extent is a static binder (`Real[Fin n]`), resuming once per item; it is checked once, whatever the extent. A clause of any other grade is refused with `qiec-resumption`, and the message names the clause and its grade.
- **Relation members are checked when they are used.** A text relation or string graph declares, and checks, the queries and renderings the module writes or a caller names, and no others: `qvr run FILE R.best` and the REPL's `:run R.best` name the member they run, and `loads`, `load`, `Compiler`, and `lower_qvr_to_qiec` take `members`, the generated members to declare beyond those the module writes. The language server still lists every member, and a prose reference may name any of them.
- **A fit checks its program once.** An experiment that fits a program checks it once, under a placeholder module name, and both the experiment plan and the fit give that lowering their own name by re-deriving every identity the name entered, so the hashes in experiment records and lockfiles are those of checking the module under each name. The lowering is kept in the project cache without the module name in its key. Every digest the checked core is built from (identities, value fingerprints, content hashes) is made by `quivers.qiec.digests`, and `quivers.qiec.serialization.fingerprint` is the digest of a value's canonical serialization.

### Fixed

- **Minimal installations.** The CLI and relation queries work without SciPy. The relation engine uses its existing graph traversal to find strongly connected components when SciPy is absent.
- **Signature diagnostics.** A linked module that implements a signature item at the wrong type reports the mismatched item before checking its callers.
- **Fits in linked modules.** An experiment can fit a program imported from a module with a study parameter. The fit resolves the program's source through the link and reads relative relation tables beside the file that declares them.
- **Prose references in generic modules.** `qvr weave --check` resolves references to local and imported declarations even when the chapter leaves a hole for a study to fill.
- **Ranking observed strings.** When a full cascade exceeds the state or work budget, the ranking query conditions the recipe on the observed words before constructing the machine.
- **Batched path sums take memory linear in the batch.** The PyTorch evaluation of a batched relation query over a single machine, which serves every batch without ArcWeight, computed each item's gradient row by a backward pass vectorized over the batch through one graph of every item, so its memory grew as the square of the batch (3.5 GB for 64 pairs of 50-symbol words of an edit transducer). Each item now reads its own row of the weights, so one backward pass gives every row: 256 such pairs take about 1 GB.
- **A batch item ArcWeight refuses is decided by its single query.** A fully observed item of a batched relation query that ArcWeight's observed kernel refused (a cycle whose path sum diverges, or a budget of the pushed form) raised an internal assertion; it is now evaluated by its single query, which answers it or raises the refusal that query raises alone.
- **Checked tensor traces and numeric callees.** The zero-argument `table.trace()` of a rank-two Int or Real tensor sums its main diagonal in QIEC. A call through a numeric program binding is refused at the call, naming its type.
- **A best path weight ranks a cyclic observation.** A [`FixedRelationRequest`][quivers.qiec.relations.FixedRelationRequest] with operation `best_path_weight` takes `max_closure_size`, so a productive cycle is ranked as [`FixedStringQuery.best_path_weight`][quivers.core.relations.FixedStringQuery.best_path_weight] ranks it; without closure permission a cycle is refused as for every other operation, and a cycle whose weight exceeds one leaves no path of maximum weight and is refused.
- **An argument refusal names the argument and its type.** A `qvr run` or `run_named` argument that does not read at its checked type is refused as `argument N (name) does not inhabit T: PATH does not read as U: DETAIL`, with the position, the parameter, and the full checked type before the path into the value, and run diagnostics write record and variant types by their rows rather than as internal values.
- **A fit sizes the open objects its program reaches.** Data bound to a program size exactly the `FinSet _` objects its checked entry reaches, in its own module or an imported one, and a datum sizes objects only through a parameter of that program, so a datum that shares a name with another module's parameter does not size that module's objects, and an open object of an imported module the program never uses is not asked for. An open object the program reaches that no datum sizes is refused at the experiment's `program` clause by name, and `Compiler.bind_data` takes the bound `entry`.

## [0.85.0] - 2026-12-10

### Added

- **Package registry workflows.** Quivers provides a default atproto registry, package scaffolding with `qvr new` and `qvr init`, dependency editing with `qvr add`, and selective updates with `qvr update`. `qvr login` saves a publishing session. `qvr search` discovers grants, `qvr docs` finds documentation for a release, and `qvr yank` changes release availability while preserving locked builds.
- **Package inspections and preflight.** `qvr info` describes a registry release, `qvr tree` and `qvr why` show locked dependencies, and `qvr update --dry-run` previews pin changes. `qvr publish --dry-run` checks a release before publication. `qvr whoami` and `qvr logout` manage the publisher session.
- **Coordinated dependency edits and offline builds.** `qvr add` and `qvr remove` check the edited dependency graph and refresh its lockfile together. `qvr fetch` caches locked source and release records for `qvr build --offline`.
- **Package workspaces and features.** A `qvr-workspace.toml` groups members with a shared source cache. Manifests can declare dependencies and modules behind named features, and the lockfile records feature selections.

### Changed

- **Lockfile format.** Format 3 records feature choices and explicit release selections. Quivers continues to read formats 1 and 2.

## [0.84.0] - 2026-12-09

### Added

- **Experiment data from package data dependencies.** `data x <- dependency "NAME"` binds the content `qvr.lock` pins for the `[data]` entry `NAME` of the experiment's package: a file entry by its suffix's reader, a Layers collection as its portable snapshot. The point hash equals that of a file binding of the same content. `qvr.experiments.lock` records the entry and its pin, and planning refuses an undeclared entry, an entry `qvr.lock` does not pin, or a pin that disagrees with `qvr.lock`. `dependency` is a keyword only after `<-` in a `data` clause.

## [0.83.0] - 2026-12-09

### Added

- **Packages on atproto.** A package published to atproto lives in its publisher's repository: a `dev.quivers.package.package` record keyed by its name is the package, and its identity is the publisher's DID and that name. A dependency may name a package by its publisher, `package = "@alice.example/worlds"`, and `qvr grant at://<index> @<publisher>/<name>` writes an index's `dev.quivers.index.entry` grant, with a status of `active`, `deprecated`, or `transferred`. Two dependencies that resolve to different publishers' packages of one name are refused, naming both.
- **Locked grants, handles, and version records.** `qvr lock` records each grant it reads in `[[grant]]`, the DID of each handle in `[[handle]]`, and the CID of each atproto version record as its package's `record`. A locked build is unaffected by a repointed grant or a moved handle, and refuses a rewritten version record.

### Changed

- **Atproto indexes grant names.** An `at://` index is an account whose `dev.quivers.index.entry` records grant packages their names, and an `at://` URL in `[indexes]` names that account alone. `qvr publish at://...` writes into the signed-in account's repository, names its package by strong reference and each dependency by its package's AT-URI, and refuses a dependency that is not itself published to atproto.

### Removed

- **Repository listings as indexes.** `AnyIndex`, `open_index`, `listing_digest`, and `same_index` are gone; `AtprotoIndex` reads grants and `Publisher` reads a publisher's packages and versions.

## [0.82.0] - 2026-12-09

### Added

- **Published data pins.** A git index entry and an atproto version record carry the pins of the version's `[data]` table, which `qvr publish` computes at the published commit. `qvr lock` refuses a dependency whose data does not pin to what its index publishes, and a locked build refuses an index that publishes other pins than the lockfile records.

## [0.81.0] - 2026-12-09

### Added

- **Package indexes on atproto.** An index can be a publisher's atproto repository, named `at://<did-or-handle>` in `[indexes]`. `qvr publish at://...` writes each version as a `dev.quivers.package.version` record keyed `<name>:<version>`, and resolution lists those records. Git indexes work as before. Needs the `layers` extra.

### Fixed

- **Locked index entries.** A locked build refuses an index entry that no longer names the commit the lockfile pins.

## [0.80.0] - 2026-12-09

### Added

- **Data dependencies.** A package's `qvr.toml` can declare a `[data]` table of files and Layers collections (an AT-URI and a local Lairs dataset directory). `qvr lock` pins each by its BLAKE3 digest in `qvr.lock`, `qvr build` refuses data whose content moved under its pin, and `Workspace.data` reads it verified.

### Changed

- **Layers snapshots.** `LayersSnapshot` and its token views live in the new `quivers.layers` package, which experiments and packages both build on. `quivers.experiments` still exports them; the `quivers.experiments.layers` module is gone.

## [0.79.4] - 2026-12-09

### Fixed

- **Dense tensor evaluation.** The Torch evaluator batches last-axis reductions on higher-rank tensors and arithmetic expressions over bound tensors. Pointwise selection with matching integer index tensors uses one indexing operation and preserves checked bounds diagnostics.

## [0.79.3] - 2026-12-09

### Fixed

- **Batched matrix contractions.** The Torch evaluator uses one batched product for checked matrix-pair comprehensions over matching full batch axes.

## [0.79.2] - 2026-12-08

### Fixed

- **Row-wise tensor indexing.** The Torch evaluator can select one column per row from a bound dense real matrix in a single operation. Checked column bounds and gradients are preserved.

## [0.79.1] - 2026-12-08

### Fixed

- **Dense matrix reductions.** The Torch evaluator reduces the last axis of a bound dense real matrix in one operation. Gradients pass through the reduction with zero contribution from all-negative-infinity `logsumexp` rows and first-entry tie breaking for `min` and `max`.

## [0.79.0] - 2026-12-07

### Added

- **Verified literate results.** Pin a run, sweep point, and observable in a `{qvr-result}` fence. Inspect stored evidence from the CLI, REPL, TUI, or language server, and export it for Quarto to verify and render without the training runtime.
- **Finite structured learning.** QVR and Python use the same checked plan for learning from meaning labels, preferences over marginalized meanings, and rewards over sampled edit and proof actions. Runs retain behavior-policy scores and resumable checkpoints.
- **Reusable experiment fits.** Retain full inference and training products so a new projection can reuse them. An explicit fit refresh creates a new run while earlier pinned results remain addressable.

### Fixed

- **Dense matrix multiplication.** The reference evaluator uses a Torch contraction for matching floating-point finite-axis operations and retains scalar evaluation for exact arithmetic and unsupported cases.

## [0.78.0] - 2026-12-06

### Added

- **Finite-arrow products and feedback.** Compose local finite arrows with tensor `@`, shared-input `fan`, `.dagger`, and `.trace(A)`. Products retain the order and identity of their finite factors. Composition and trace use the active rule's join.
- **Checked Layers alignments.** Resolve an alignment in a pinned snapshot and project token indices to presentation regions or back. A valid index can have zero, one, or many matches. Queries check the snapshot and tokenization identities.
- **Pinned reading-time example.** A QVR experiment and Python's `DatasetSchema` use the same checked projection to fit regressions with and without a Minimalist Grammar predictor.

### Fixed

- **Scalar bounds in emitted Pyro.** Minimum and maximum with a literal bound preserve the table's precision and the gradient at equality.

## [0.77.0] - 2026-12-05

### Added

- **Layers projections for Python fitting.** Run the same checked QVR computation from Python and an experiment. `project_layers` returns typed Didactic rows with source records, alignments, and token coordinates. Call `projected.dataset_schema()` to use the existing model encoders.
- **Local finite-arrow composition.** Use `>>` and `<<` on finite arrow tables within a program. The checker infers endpoints from a real-valued draw's `iid_over` and `over` axes, or reads them from a `Mor[A, B]` annotation. The real and product-fuzzy rules check the middle object by identity.

### Fixed

- **Deduction extension diagnostics.** `qvr check` retains the declared semiring when comparing a deduction with its signature. Zero-weight chart items do not count as witnesses.
- **Structured experiment results.** JSON output retains checked record fields inside lists and other constructed values.
- **Plate indices from numeric columns.** Dataframe-backed dataset schemas use the same category labels to declare a finite object and encode its indices.

## [0.76.0] - 2026-12-05

### Added

- **Experiment let bindings.** Use `let x = EXPR` for a value or `let x <- CALL` for a computation with an empty effect row. Sweep points reuse each binding when its inputs agree.
- **Layers snapshots.** Bind a pinned `.layers.json` file as `std.layers.Snapshot` in an experiment. Lairs validates the records against a versioned lexicon tree, and the input pin and schema contribute to the run identity.
- **Weighted chart goals.** Pass typed extra facts to a lexical deduction and get goal items paired with their semiring weights. Declare item constructors explicitly when they occur only in the input.
- **Conditioned relations.** For a relation over enumerated character alphabets, bind observed words to their named tapes and query pair mass, conditional log probability, or expected edits in QVR. Live weights retain their gradients.
- **Derived Layers records.** Validate and export annotation layers and alignments after a run, with source record identities and the producing run's provenance.

### Fixed

- **Lexical chart compilation.** Large lexicons compile and hash without duplicating continuations or growing a linear stack.
- **Experiment diagnostics.** The CLI reports checked type errors with their source locations.

## [0.75.0] - 2026-12-04

### Added

- **Static argument inference.** Omit static arguments when argument types or an expected result fix them. This applies to named computation and program calls, contextual lifts, effect requests, and parameterized handlers.
- **Inline deduction guards.** Write `when CONDITION` after a rule's conclusion. Guards in deduction signatures carry over to extensions. Reindexed interpretations can select named polymorphic lexical entries and rule schemata.
- **Experiment input locks.** Declare data and reference files by path. Run `qvr experiment lock FILE:NAME` to record their digests and pass `--locked` to require pins.
- **Standalone deduction loading.** Load a named deduction with `quivers.dsl.load_deduction`. Pass input-specific facts as weighted `extra_axioms`.

### Changed

- **Documentation readability.** Reworked explanations across the site to put conditions, mechanisms, and results where readers need them. Shortened repetitive introductions and recaps in guides, references, tutorials, and examples.

### Fixed

- **Indexed type aliases.** Transparent aliases substitute natural-number and other index arguments inside their bodies, including tensor extents.

## [0.74.0] - 2026-12-03

### Added

- **Guarded lexical proofs.** `parse_proofs` checks a rule's guard before adding an edge to the proof forest. An instance contributes weight and proof work only if its guard passes. Reindexed and unindexed proof queries use the same checked search. Rules inherited from another module keep their guards, which `qvr check` considers in its extension advisories.
- **Structural equality.** Compare values of a closed regular algebraic data type with `==` and `!=` when all fields have exact discrete equality. This includes the recursive `Item` values bound by a deduction rule's guard.
- **Stan interval laws.** Emit scalar Normal interval mass and density queries, including normalized restrictions. A truncated Normal observation inside a finite marginalization keeps its interval support and density normalization.

### Fixed

- **Functions in generic fields.** Closure conversion preserves captures and effects when a function flows through a type parameter. A lambda passed at an explicitly instantiated function type receives that type's argument and effect row.
- **Discharged case branches.** A case join retains the scope of values bound in its branches, including results returned by a forwarded effect.
- **Authored operation replay.** An operation clause receives the request's concrete type arguments, including when it forwards a generic random draw to the command-line replay handler.
- **Stan reductions and native truncation.** Stan emits `log_sum_exp` for log-sum-exp reductions. Native tensor replay scores the same support for checked truncated Normal laws.

## [0.73.0] - 2026-12-02

### Added

- **QVR modules and packages.** Split code across files with imports, exports, signatures, functors, and mixins. Package manifests declare dependencies and entry points, and lockfiles record content identities.
- **Object languages and typing judgments.** Declare syntax with binders, notation, and normalization rules. Define typing and other relations as judgments over terms. The standard library includes a lambda calculus with products and monadic types, a separate Curry-style typing judgment, and reusable CCG and Lambek grammars.
- **Intrinsically typed lambda terms.** Import `std.syntax.typed_lambda` for checked variables, abstraction, and application. A single splice takes a local index of primitive types and adds the typed term families and the variable aliases `V0()`, `V1()`, and `V2()`. `define_named` resolves named binders before checking the resulting term.
- **Composable deductions and lexicons.** Import deduction signatures, instantiate rule schemata, and combine lexical modules. A polymorphic entry can have one learned weight across its instantiations or a separate weight for each. Deduction parameters select the semiring. Recover checked term values from chart items for use in other computations.
- **Reindexed proof interpretations.** Declare a static index map and name lexical entries. Fold weighted derivations into a checked indexed family, with a separate meaning and weight for each lexical occurrence. The `mapped` option gives the mapped category a name in the carrier type.
- **Rows, patterns, and finite types.** Write records, variants, row polymorphic computations, first-class cases and functions, and full destructuring patterns. Use finite types as tensor axes and recover the declared axis names and canonical coordinate order from index maps.
- **Metaprogramming and theory composition.** Generate checked declarations in the meta phase, including index declarations and pattern synonyms. Derive type class methods and declare theories, models, and views with explicit law obligations.
- **Editor and terminal support.** Inspect named index maps and generated declarations in the language server and REPL. The VS Code extension highlights module imports and finds the language server in the active file's project environment.
- **Language tests and experiments.** Run QVR tests, properties, and examples through `qvr test`. Evaluate finite models over the exact rationals. Package experiments with checked data references, inference settings, seeds, and provenance.
- **Content identity and reuse.** Hash checked declarations modulo alpha-equivalence, compile module graphs incrementally, and cache fitted models and runs by their checked declarations, inputs, and settings.

### Changed

- **QVR names and bindings.** Constructors are ordinary names, generated declarations use qualified names, and `export` declares the public interface. A scan or program call binds its input labels at the applying, drawing, or calling step.
- **QVR migrations.** `qvr migrate` rewrites released syntax through the current grammar, including supported QVR fences in Markdown. It reports incomplete fragments for review and validates the transformed syntax.

### Fixed

- **Named tensor axes.** Read collection items along named axes in canonical order. Preserve the declared names of record axes in layouts without including display names in content hashes.
- **Lazy lexical weights.** Retain per-instance learned weights during lazy expansion and normalization, with the same weights as bounded expansion.

## [0.72.1] - 2026-11-30

### Added

- **Runnable demos.** Compare Bayesian calibration across QVR, PyTorch, Pyro, NumPyro, and Stan. Check a finite device-fault model against independent PyTorch and Haskell calculations.

### Changed

- **Examples gallery.** Start with smaller models, display the checked QVR source on example pages, and open linked source files in the browser. Add a worked lexical-uncertainty example.
- **Documentation navigation and examples.** Group the QVR reference and examples by topic, simplify the home page, and use the same five sections across the examples gallery.

### Fixed

- **QVR factor cases.** Bind the factor index to its case label when evaluating a branch, including branches that use the index inside a nested factor.
- **Large QVR deductions.** Balance compiler-generated choices among rules and lexical entries so large grammars compile without exceeding the host recursion limit. Each choice retains its original effect address.
- **Native logit-normal distributions.** Map checked parameters to the sigmoid-transformed Normal on the tensor backend. Preserve pathwise gradients and score points outside the open unit interval as zero mass.

## [0.72.0] - 2026-11-30

### Changed

- **Named QVR law constructors.** Value expressions use complete named parameterizations for distribution and measure values. The structural migration from v0.71.0 labels earlier positional family arguments in their original evaluation order.
- **Explicit QVR model bindings.** Use `let ... <- sample` for a law, `let ... <- program` for a named program, and `let ... <- apply` for a morphism. Run `qvr migrate --from v0.71.0` to update earlier models.
- **Grouped QVR site estimators.** Use `effect_law for` to assign estimators to the literal sample sites of one computation. The grammar migration groups consecutive assignments by owner and preserves policy order.

### Fixed

- **Reference measure normalization.** Reject zero or nonfinite base mass when sampling or scoring a normalized measure or querying its mass. Check mass in log space so positive measures that underflow in real space can still be normalized.
- **Migration callback scope.** Resolve callable and scalar uses separately when converting v0.71.0 law arguments, including uses inside collection callbacks and factors.
- **Nested laws in model checks.** Check mixtures of named distribution values through the checked compiler, including components with their own parameters and constraints.
- **Grouped product indices.** Check each coordinate against its factor before gathering or flattening, and reject product extents outside the signed index range.
- **Morphism scope in QVR recipes.** A module-level recipe keeps its morphism bindings when a program applies it. A lexical morphism parameter resolves in the program that declares it.

## [0.71.0] - 2026-11-29

### Added

- **Declared row-parallel operations.** Replay checked lane-local operations with independent row addresses and verify each operation’s value and derivative against scalar execution through portable receipts.
- **Checked export classification.** Inspect the actual stage, law claims, and requested derivative evidence for every registered target.
- **Scored Bernoulli tensor replay.** Check independently addressed Bernoulli draws and additive scores against scalar execution, including fixed-tape derivatives and a verifiable receipt.
- **Finite answer base change.** Check scalar and answer maps on their finite domains and contract in the target answer module.
- **Exact acyclic path costs.** Accumulate dyadic path mass and cost in rational arithmetic, then round the normalized value and directional derivative once.
- **Shared state transitions.** Keep one typed record for the state and share checked tail and abort helpers with direct field access.
- **Ordered lexical binding.** An indexed binary pre-fold can evaluate a left lexical premise and use its value as the handler argument when interpreting the raw right proof.
- **Checked Normal score estimators.** Use a local domination check for scalar Normal score actions, including bounded models that combine them with finite estimators and reparameterized draws.
- **Conditioned finite gradient estimators.** Average an exact finite estimator over unretained script choices and report the covariance reduction while preserving its mean.
- **Exact derivatives of least fixed points.** Certify the least positive solution of a coupled polynomial system and solve its parameter derivative in exact rational arithmetic.
- **Typed QVR score bindings.** Use a typed `define` for fixed relation and string-graph scores. The source migration rewrites the earlier declarations to typed bindings with the same checked requests.
- **Short weighted resumptions.** Write the ordered literal responses and the two combining operations. A structural migration converts the earlier indexed spelling.
- **Fixed-noise Normal checkpoints.** Recompute a checked nominal transition chain with the same addressed Normal base draws and verify the pointwise derivative.
- **Affine finite selection.** Evaluate checked local affine control during finite continuation selection, preserving the effects reached after a zero-shot return.
- **Exact scalar selection derivatives.** Differentiate scalar minima and maxima at regular points and optionally select the first operand’s directional action at ties. Emitted Pyro uses the same first-operand rule as native execution.
- **Disjoint tensor replay.** Replay two checked constructor cohorts with distinct original request addresses through an explicit EffectPlan option.
- **Regular nested nominal guards.** Differentiate the lowered first tangent through a strict rational comparison at regular points.
- **Mixed continuous Normal payoffs.** Check a finite Bernoulli choice with a terminal continuous piecewise Normal payoff and report symbolic Gaussian tail moments and their directional derivative.
- **Byte-bound target evidence.** Verify the artifact presented for execution against fresh canonical emission and the existing target receipt.
- **Affine mixed inference.** Execute local zero-or-one-shot scalar control, retain only reached sample sites, and differentiate the resulting weighted histories.
- **Mixed gradient through authored scalar control.** Replay a finite Bernoulli gate and evaluate the regular Normal pathwise draw through a checked local linear handler.
- **Checked ranked finite-answer export.** Run finite tabulation, then emit its typed result using the original entry identity. Addressed-trace export refuses.
- **Ordered two-shot reverse quotients.** Differentiate strict scalar division within the selected shots and at their join while preserving reached failures and operand order.
- **Ranked stage selection by observation.** A finite-answer query executes checked tabulation, and an addressed-trace query executes the source with dynamic call and resumption addresses.
- **Strict nominal reverse division.** Differentiate scalar quotients in both nominal reverse modes, including shared operands, and check reached divisors and cotangents.
- **Authored implicit derivative checks.** Name a scalar primal and residual, verify their strict rational identity, and check regularity at the requested point.
- **Authored checkpoint derivatives.** Derive the checkpoint schedule from the checked transition call chain and report the measured replay and storage.
- **Authored per-site estimator choices.** Bind a checked estimator to the original nominal identity of a literal Random site in QVR source.
- **Physical Bernoulli replay checks.** Record full tapes, observed values and fixed-tape JVPs, arithmetic dtype, and measured tensor execution.
- **Checked normalized branch completion.** Add a fixed inactive Bernoulli draw and verify the original addressed law and derivative under projection.
- **Authored rational derivative rules.** Name nominal primal, JVP and VJP computations in QVR and use the existing checked derivative evidence request.
- **Checked ranked elimination evidence.** Bind the ordered native address schedule to the executed finite result, verified algebra and work. An optional exhaustive check verifies formal dual coefficients.
- **Shared closed two-shot continuations.** Keep a reusable typed suffix for each checked request and execute every original shot in order.
- **Checked native effect stages.** Effect plans can check an addressed Bernoulli batch or select a compact shared stage for a closed scalar output derivative.
- **Checked lexical prefix handling.** A unary interpretation can pass its original typed proof child to a checked authored handler before folding it.
- **Independent score costs.** A checked single Bernoulli site can omit a pure prefix cost from its score contribution while retaining the direct derivative.
- **Tensor replay of fixed resumptions.** Straight-line discharged Bernoulli programs retain both original call and shot addresses on every row.
- **Authored static scoped operations.** Name a checked handler and its body's effect row, then declare the lexical values captured by each inline use.
- **Checked binary relaxation bias.** Compare the exact expected derivative of a unit-temperature relaxed draw with the hard Bernoulli endpoint law at probability one half.
- **Checked straight-through Bernoulli bias.** Enumerate the original hard draw and report exact signed directional bias using a verified scalar extension.
- **Residual rows for static scopes.** A checked scope removes its selected nominal Reader instance and leaves the other declared effects for enclosing handlers.
- **Portable target derivative receipts.** Independently recheck the selected artifact, exact native directional actions, and any checked rational source rule under an expected request.
- **Exact Real derivatives through finite resumption intervals.** The checked native fragment admits scalar Real values and selected pure arithmetic and comparison primitives.
- **Portable emitted helper manifests.** A target receipt can include the canonical emitted QIEC definitions, their selected stages, and the owners of generated recursive companions.
- **Finite Metropolis acceptance bias.** Audit the per-state directional bias from detaching acceptance in a checked finite-step Metropolis law with live initial and proposal derivatives.
- **Portable effect claim receipts.** Recheck a target receipt against the full ordered set of requested effect laws and interchanges, with their original check limits. A changed claim invalidates the receipt even when it emits the same code.
- **Finite resampling bias.** Audit the exact directional bias from detaching ancestor choices in a checked multinomial resampling plan. Both policies use the original ordered draw law.
- **Checked finite resumption intervals.** An isolated authored QVR handler can declare finite minimum and maximum usage with `resumes [lower, upper]`. The native evaluator checks its token’s usage on retirement and before opening a shot.
- **Bounded authored weighted totals.** QVR operation clauses can write a literal ordered sum of weighted resumptions with checked named addition and left action. Every written occurrence is retained in the lowered handler.
- **Globally normalized neural contextual edit scores.** A checked batch shares one live scorer call between the observed alignments and an all-output suffix chart under explicit resource limits.
- **Authored effect laws.** QVR authors can name a nominal equation and request a finite, exact polynomial, or exact rational returned-value check against each selected handler. An interchange declaration checks two named handler orders and reports the outcome and any counterexample.
- **Portable alignment MAP feature limits.** Native QIEC requests carry checked feature-work and workspace caps through the existing singleton and paired solver policies.
- **Bounded adaptive MAP feature search.** Incremental prefix ranks select exact distinguishing n-grams, with explicit work and storage limits for candidate search and independent word counts.
- **Abortable recursive state handlers.** QIEC specializes a checked state-threading handler with tail resumes and aborts. Reached aborts propagate through pending recursive callers, and Pyro uses the checked stage for the admitted fragment.
- **Variational information bottleneck for parsing.** A runnable QVR example trains a scalar Gaussian encoder, a projective decoder, and both Gaussian KL terms. It checks gradients against enumeration and finite differences.
- **Language modeling difficulty.** A checked heteroscedastic mixed-effects example fits separate intent and language effects to positive observed surprisals in partially aligned text.
- **Mention phylogeny.** A runnable example combines a differentiable edit channel with collapsed sampling of latent mention orders and draws a parent block conditional on each order.
- **Checked directed-tree likelihoods.** QVR computes masked rooted spanning-tree log partitions with live arc marginals. The name-phylogeny example composes its packed edit channel and tree sum in a checked computation.
- **Discrete vowel inventory likelihoods.** QVR scores subsets with a finite Gram determinantal point process, distinguishes exact zero support from numerical refusal, and retains live gradients for positive likelihoods.
- **Sequential particles for path-dependent scores.** Bounded fixed-step sampling retains original action histories, corrects for a lookahead proposal, and estimates unnormalized path mass and its target derivative. A checked example fits an observed-suffix proposal against an enumerated target.
- **Fixed-topology finite-state Dirichlet allocation.** The gallery fits document-specific transition rows linked by a shared prior, using existing epsilon-free marginalized scans and independent value and gradient checks.
- **Collapsed morphological paradigm reanalysis.** A checked example reassigns a token across latent lexeme tables and inflectional slots using bounded transducer likelihoods. It checks native draws, gradients, and the stationary law on a finite corpus.
- **Cached paradigm reanalysis.** The bounded example updates assignment counts by removal and insertion and reuses fixed-word spell-out plans across moves. Each move reads live transducer weights.
- **Finite feature frontiers for regular string EP.** A fixed-step fit can start from a declared subset, check the full proximal residual, and grow its candidate features under the same iteration and moment budgets.
- **Checked normal-form CCG example.** Explicit history tags change proof support on a closed finite category inventory and preserve one derivation per admitted semantic recipe.
- **Checked minimum-risk annealing example.** An authored QVR schedule reuses sparse path masses, entropies, and expected losses on equal-score path classes with the original live weights.
- **Checked projective dependency trees.** A native square score query sums single-root projective trees and differentiates their log partition to obtain arc marginals.
- **Finite factors with local linear handlers.** Opt into checked grade-one discharge before finite tabulation, with original factor ownership and explicit refusal of stochastic or nonlinear motion.
- **Continuous Normal payoffs.** The effect plan checks the two affine payoff arms at their actual boundary and returns exact symbolic means and directional derivatives for one licensed Normal draw.
- **Weighted handler factors.** Opt-in finite tabulation checks the nominal weight algebra and the written order of resumptions. Finite-state chains admit fixed multiway clauses with exact literal responses. Fixed chains share suffix values over checked Boolean, unit, and finite product states with a separate cell budget and work counts. An exact decreasing rank also admits a checked weighted tail call. An optional source check identifies the ranked request site and the ordered resumption sites.
- **Checked finite answer modules.** Ranked tables admit distinct scalar and answer carriers after exhaustive action checks. Finite factor elimination into one answer supports commutative buckets and explicitly ordered intervals.
- **Resumption boundary checks.** Symbolic discharge retains the runtime grade and resource checks for the affected captures and preserves shared shot ordinals. The native evaluator checks live nonduplicable resources in pending binds.
- **Checked binary multi-shot reverse differentiation.** An opt-in compiler keeps one shared numeric prefix, gives each copied shot its own occurrence lanes, and returns adjoints for the admitted pure reverse graph.
- **Disjoint-address Bernoulli tensor replay.** A replay-only two-constructor batch preserves each row’s actual selected address and score derivative.
- **Checked contrastive-estimation example.** An authored QVR objective compares the observed latent-path partition with the partition over a bounded edit neighborhood. Both use the same live model weights.
- **Standalone weighted grouping records.** For each set of input rows, record its nominal reducer, raw or normalized key masses, support, and work.
- **Mixed Gaussian estimator moments.** Check actual finite policy scripts and integrate polynomial outputs over independent addressed Normal draws, with exact variance and cross-covariance.
- **Native linear deduction goal plans.** Report the executed item-mass plan and the separate full-span goal selection, including actual closure work and live weight dependencies.
- **Checked deduction settlement traces.** Record the reached stop, its accuracy report, and the native handler identity for exact and unestablished outcomes.
- **Exact finite Bernoulli estimator moments.** Check finite addressed estimator choices and report exact variances and signed covariance at the checked point and direction.
- **Addressed Bernoulli estimation through authored handlers.** Enumerate draws across checked scalar resumption grades and compare the finite trace law and directional derivative with checked discharge.
- **Guarded named-key plans.** Report the checked pure key computation that groups the weighted items returned by an indexed chart with guards.
- **Packed Boolean outcome plans.** Trace the checked input truth table, raw or normalized Boolean weight lanes, and measured fold work.
- **Certified finite string marginal error.** A bounded positive Markov restriction can verify a rational total variation bound for the beliefs returned by the existing pruned BP schedule. A checked named QVR computation also compares that bound with an exact requested tolerance.
- **Checked higher-order finite EP.** A named QVR computation can differentiate a fixed EP schedule with contiguous n-gram features, exact affine-basis warm sites, and bounded feature construction.
- **Checked proof-key grouping plans.** Raw and normalized weighted proof rows report the nominal proof owner, direct checked key call, and measured grouping work.
- **Checked centered cyclic likelihoods.** Bounded conditional queries preserve internal cycle weights and use directed finite stars to certify a centered native log ratio.
- **Checked effect-stage receipts.** Serialize the selected target stage and verify its emitted artifact or named refusal against the original checked program.
- **Checked lexical projection plans.** Category and form outcomes report their nominal source judgment, projected binder, and normalization contract.
- **Guarded lexical outcome plans.** Packed item, category, and form reports retain ordered guard bindings and count every checked guard decision.
- **Checked centered log-ratio certificates.** A bounded native conditional or tree likelihood can verify the delivered value against the original binary64 weights and return exact rational error bounds.
- **Checked centered string likelihoods.** A named QVR computation can return a centered conditional or tree log probability with live gradients and measured dyadic work.
- **Centered acyclic string likelihoods.** Opt-in binary64 LogProb queries keep fixed-word conditional and tree probabilities usable when rounded absolute log masses erase their difference.
- **Certified acyclic LogProb path accuracy.** A fixed-word query can bound its float64 score's absolute log error using a sparse directed verifier, including for inputs near log weight −1000. The checked native provider returns the log score and exact rational evidence from one live snapshot.
- **Certified cyclic LogProb path accuracy.** Bounded productive epsilon components can use exact rational endpoint stars to certify the ordinary log score, including when a path mass underflows in binary64. The checked native report distinguishes proven local divergence from an unverified upper star.
- **A tail outcome for capped cyclic paths.** Checked QVR can draw or score the normalized law that retains short original traces and groups every longer walk into one tagged tail.
- **Checked finite-unrolled string EP.** A fixed native unigram schedule can return live differentiable word scores with warm sites, local trial counts, and explicit construction limits.
- **Checked joint alignment MAP.** A named QVR computation can return padded words, exact rational primal and dual evidence, and the verified agreement or gap status on its authored string graph.
- **Checked paired alignment MAP.** A named QVR report returns verified paired results, original factor traces with exact scores, and the constructed product sizes in group order.
- **Checked Markov path certificate reports.** Native QVR can request a value-only forward-error certificate with exact rational evidence or a typed unavailable outcome.
- **Certified Markov path accuracy.** A bounded fixed-word query can establish an exact absolute or relative forward-error bound for its float64 score, using rational sparse verification and the existing local closure.
- **Checked deduction guards.** QVR rules can use a pure Boolean guard over matched natural coordinates. Checked search and eligible indexed item outcomes evaluate the guard before accepting a grounded rule.
- **Checked target stage reports.** Named computations and probabilistic programs report their actual selected target stages and named refusals. Native derivative checks and checked rules retain their evidence scope.
- **Checked signed-delay tape equality.** QVR can author unary and cascade recipes that enforce equal words on two nominally identical tapes with live original weights and explicit construction limits.
- **Checked deterministic sparse path ranking.** A native fixed-word query returns complete best or k-best original traces with exact tie order, live selected scores, and an explicit result capacity.
- **Checked source factors for finite elimination.** Contract bounded tables of named QIEC computations after checking nominal axis types and refusing draws even under a closed handler. Report source evaluation and contraction work separately.
- **Nominal forward and reverse differentiation.** Checked forward handlers distinguish two live perturbations and retain reached domain checks for strict comparisons and division. A checked reverse handler resumes once, then adds predecessor cotangents to an immutable result.
- **Checked base change for finite elimination.** A named QIEC map can move factor tables to another finite answer algebra after exhaustive checks of both binary operations and units.
- **Signed logarithmic weight derivatives.** A packed dual carrier preserves an explicit tangent at zero primal weight and evaluates finite sums and products without decoding extreme magnitudes into linear floats.
- **Explicit regular EP policies.** Choose a proved fixed-Lipschitz or adaptive-backtracking proximal step, provide checked initial sites, and inspect actual sparse moment work. Unsupported derivative or global error guarantees refuse.
- **Packed Boolean proof outcomes.** A checked lexical interpretation can sum raw or normalized proof mass into Boolean outcomes by evaluating one finite truth table per cited rule and folding the reachable packed graph.
- **Checked regular EP reports.** A named QVR computation can query normalized word scores, projection outcomes, and sweep diagnostics on its authored graph through the existing regular EP runtime. An evaluated log-zero normalizer reports an unavailable belief.
- **Typed paired alignment-MAP decomposition.** Optional bounded one-tape joins coordinate exact grouped decoders. Feasible solutions retain each original factor's boundary states, arc occurrences, and rational score.
- **Independent local verification for alignment MAP.** Returned bounds and certificates check original traces, exact suffix optima and centered multipliers, with reported verification work.
- **Source-authored pruned graph queries.** A native QVR foreign computation can call a checked graph belief provider with its exact graph and candidate identity.
- **Computed deduction rule weights.** A checked rule can name a pure `LogWeight` computation over its matched fields. Native lexical search and chart execution use the grounded weight with live derivatives.
- **Checked cyclic posterior path draws.** Native Random uses certified suffix closure with a per-draw arc ceiling and full posterior scores for returned original traces.
- **Proved objective gap targets for joint alignment MAP.** Exact feasible and dual scores can establish a serialized absolute or relative tolerance. Gap-based stops retain a status distinct from agreement certification. Configure harmonic or constant rational steps with the same certificate checks.
- **Checked packed contextual edit likelihoods.** Typed native scores reuse one packed alignment plan with the caller's original live contextual network.
- **Checked capped ranked relation scores.** Serialized requests compile finite capped profiles for a typed transducer and sum live weights over the winning original paths at an observed pair.
- **Checked compact backoff relations.** Serialized fixed-word requests keep ordinary transition priority, original scalar weight identities, and a bounded sparse plan. A named QVR computation can call the checked native provider.
- **Checked static minimized relation scores.** An authored Markov acceptor's declared pair weight can use an exact bounded quotient of frozen weights. The snapshot request retains the original topology's checked identity.
- **Cyclic deterministic weighted acceptor minimization.** A static Markov quotient preserves exact weights of finite words and reports sparse smaller-half refinement work, with explicit refinement budgets and coefficient representability checks.
- **Original-arc moments through composition.** Checked materialized compositions can report unnormalized nonnegative moments of each operand's original arc features, including compatible pairs with a hidden middle word and certified epsilon cycles.
- **Certified cyclic feature moments.** Checked fixed-word requests can combine scalar component closures to sum nonnegative features over all visits, with an explicit closure order bound.
- **Derived relations in authored string graphs.** A named sparse relation cascade can serve as a factor with checked output tape types, explicit construction limits, and the original live weights.
- **Checked pruned string beliefs.** The authored factor graph shares its parameter owners with a typed approximate query that reports support conflicts, resource limits, and pre-renormalization proposal masses.
- **Checked log feature moment requests.** A serialized fixed observation declares finite feature tables, a typed log tensor result, and a bounded provider that retains the original live weights.
- **Packed nonnegative path feature moments.** Fixed acyclic string observations can compute log-space first moments using the expectation semiring, with per-occurrence features and live derivatives through shared weights.
- **Authored sparse relation cascades.** Checked relation operations can reuse the results of earlier or forward-declared operations. Each step retains its nominal operands and reads the original live parameters under explicit intermediate limits.
- **Checked expected traversal vectors.** Serialize ordered original arc IDs and retrieve their live conditional traversal counts, including bounded cyclic queries.
- **Checked sparse posterior path laws.** Fixed-word requests bind typed path posteriors for Random draws, replay, and differentiable trace scoring with original arc identities.
- **Checked alignment-marginal ranking requests.** Serialize an explicit candidate set and sparse query limits for the exact alignment-sum objective, with a live selected log score.
- **Serializable string solver configurations.** The same typed graph can be solved with exact acyclic local decoders for alignment MAP or approximate regular expectation propagation. Solver records preserve their distinct objectives, limits, and reference-language settings.
- **Checked binary sparse relation transformations.** Serial recipes cover weighted union, concatenation, intersection, and single-tape joins with original operand identities.
- **Authored sparse relation transformations.** QVR names typed projection, conditioning, inversion, trim, closure, union, concatenation, intersection, and join recipes for checked pair scores.
- **Checked unary sparse relation transformations.** Serialized requests apply projection, conditioning, inversion, trimming, and closure to original typed relations and score the resulting words with live weights.
- **Checked QIEC composition requests.** A wire record preserves both original sparse operand topologies and their shared weight identities, with explicit lazy or materialized execution.
- **Checked best-path weight.** Serialized fixed-relation requests can score the highest-weight alignment of observed words with exact acyclic ranking and a deterministic tie derivative.
- **Authored sparse relation composition.** QVR authors can compose two typed primitive relations and request a checked pair weight over the outer tape words.
- **Authored sparse relation topologies.** QVR declares typed tapes, ordered epsilon and parallel arcs, and shared scalar identities. A checked source score can bind that exact topology and evaluate path entropy or signed expected cost.
- **Authored string factor graphs.** QVR declares nominal variables, observed words, and ordered scopes over named sparse relations. Checked tree scores can bind the exact authored graph.
- **Authored string graph scores.** QVR can name a checked graph partition or normalized word objective and call it from an ordinary computation.
- **Candidate string messages.** A bounded candidate view retains the original unary LogProb message scale, sums omitted mass directly, and reports truncation and beam ties separately.
- **Sampleable deduction outcomes.** A checked QVR program can turn weighted outcome rows into a typed finite law, draw a reading, and replay its score under the original grammar weights.
- **Exact finite log expectations.** A single checked Random handler can sum scalar log scores across several dependent or structured finite draws with live gradients.
- **Checked proof queries and interpretations.** QVR can return weighted proof occurrences under an explicit structural budget, interpret rule and axiom applications with checked computations, and sum proof weights by the resulting discrete meaning.
- **Signed-delay tape equality.** A wider bounded-delay certificate permits productive cycles of a common sign along each accepting path, with exact refusals for mixed cyclic drift and unchanged original path weights.
- **Cyclic fixed-word path posteriors.** Certified component closure represents the finite path distribution without merging original occurrences. It computes arc counts, entropy, and additive risks and supports bounded draws.
- **Expectation propagation with regular string messages.** A typed graph uses sparse cavity joins and compact fitted n-gram sites over declared regular supports. Local projection, outer convergence, and relation limits have separate diagnostics.
- **Sparse penalized n-gram projection.** Forward-KL projection on finite regular support estimates moments through path sums. The structured penalty selects features, and the fitted message compiles only the active ones.
- **Compact regular n-gram messages.** Deterministic suffix states reweight a sparse language by live n-gram coefficients, retaining epsilon alignments, original weight owners, and ordinary closure checks.
- **Alignment-marginal output ranking.** Compare the exact sum of all alignments for each declared candidate output in acyclic Markov observations, with a differentiable log score for the selected pair.
- **Adaptive joint string alignment MAP.** Exact sparse local decoders use bounded n-gram multipliers to coordinate acyclic LogProb factors. Agreement on full words can certify the joint alignment optimum.
- **Compiled capped ranked constraints.** Finite caps make it possible to compile one transducer for every input word. A sparse competitor tracker filters the original paths, retaining ties, parameters, and epsilon alignments.
- **Sparse path entropy and additive risk.** Acyclic fixed-word observations expose log normalization, conditional path entropy, and expected costs on original arcs and boundary marks through packed inside–outside passes.
- **Batched contextual edit channels.** A trainable scorer reads the whole input to compute local edit probabilities. The packed executor uses those probabilities to sum compatible alignments. An insertion bound makes the conditional proper, and separate budgets limit action cells and observation graphs.
- **Fixed-input ranked string constraints.** An exact lexicographic filter retains every derivation with the minimum violation vector, including ties and zero-violation cycles, with the original numerical weights.
- **Exact static weighted acceptor minimization.** Proportional suffix series share one state in epsilon-free deterministic Markov acceptors with acyclic positive support. The quotient preserves each accepted weight exactly when its coefficients fit the input dtype.
- **Sparse relations over strings.** `StringSet` describes an unbounded tape and `RationalRelation` sums the weights of accepting walks for fixed words using a sparse index. Arc occurrences can share weight slots, and reused queries read the live weights on every evaluation. An explicit size-checked restriction provides a `FiniteMorphism` for callers that need a tensor.
- **Serializable sparse relation specifications.** `RationalRelationSpec` stores ordered tapes, arcs, boundary marks, and stable weight identities in the QIEC codec. Runtime binding resolves those identities to the original tensors, preserving shared parameters and derivatives.
- **Checked fixed-word relation requests.** A serializable sparse request can ask for a fixed-pair score or conditional log probability. The reference-machine provider resolves live parameters by identity.
- **Source-declared fixed relation scores.** QVR can declare a named pair weight or conditional log probability and call the checked sparse provider with original parameter identities.
- **Fixed-word composition of sparse relations.** `ComposedRelation` matches two bivariate relations on their shared tape. Its epsilon filter counts each compatible pair of paths once, and reusable queries score the live operand weights with explicit construction limits.
- **Cached sparse composition structure.** Repeated materialization with identical bounds reuses the latest topology and weight-slot mapping with live original parameters.
- **Reusable sparse product topologies.** A bounded materialization can be used in further composition, cyclic closure, projection, inversion, and structural trimming. Original parameter sources remain live through these operations.
- **Tape constraints on sparse relations.** A bounded fixed-word slice preserves joint mass on the remaining tapes. Weighted-language intersection multiplies the mass assigned by two one-tape relations through the epsilon-filtered product.
- **Regular operations on sparse relations.** Weighted union, concatenation, and Kleene closure preserve path multiplicities and original weight sources. Queries use the same bounded closure checks when repetition gives a productive cycle.
- **Single-tape joins and total mass.** Weighted relations can synchronize one typed tape and retain or sum over its word. A total-weight query sums all accepting walks with the existing closure diagnostics.
- **Runnable sparse noisy-channel example.** A geometric source and a deletion channel share a parameter and infer an unbounded source length using the sparse relation calculus.
- **Path inference for fixed strings.** Acyclic Markov and LogProb queries provide exact path ranking, conditional path sampling, and differentiable sparse expected arc counts with the original occurrence identities.
- **Exact inference on forests of string factors.** Typed variables, observations, and sparse relation joins yield exact unary tree marginals, partition weights, and normalized word probabilities. Repeated uses of a weight source share its values within each evaluation.
- **Serializable string factor graphs.** QIEC records nominal tape types, observations, named sparse relations, and ordered factor scopes. Binding restores shared relations and original parameter identities. Checked partition and normalized word queries reuse their plans and read live weights.
- **Globally normalized sparse string conditionals.** Fixed input tapes define a conditional over every output word tuple. The numerator and the closure-checked normalizer share one live weight evaluation.
- **Certified finite string MAP.** Dual decomposition over explicitly listed string supports maintains exact rational bounds and certifies optimality when the adjusted factor maximizers agree on full words.
- **Fixed n-gram projection.** A finite declared n-gram family matches tilted moments by inclusive-KL projection. It reports residuals, local solver status, and differentiable fitted log probabilities.
- **Portable pruned string inference settings.** QIEC serializes finite candidate supports, beam width, and resource limits separately from the graph. Diagnostics are measured when the runtime evaluates the request.
- **Beam-pruned finite string beliefs.** Typed sum-product messages use a declared support limit, preserve raw and omitted masses, and report support conflicts separately from convergence.
- **Loopy belief propagation on finite string supports.** Explicitly listed support words define differentiable synchronous factor messages with optional damping, fixed-point residuals, and visible limits.
- **Fixed-family expectation propagation for finite string graphs.** The finite message plan uses n-gram tilted projections, cavity division, family-preserving damping, and separate diagnostics for site fits and outer sweeps.
- **Tree-group penalized n-gram projection.** Finite EP can penalize prefix groups with an exact ordered proximal map and report composite optimality separately from moment matching and outer convergence.
- **Certified tape equality.** Auto-intersection keeps paths that realize the same word on two tapes when each productive cycle has zero net delay. It preserves path multiplicities and live weights under explicit construction limits.
- **Sparse backoff total weight.** Acyclic deterministic backoff acceptors sum all word weights with shared symbol sums and live gradients. Explicit zero transitions retain precedence over fallbacks.
- **Sparse fixed-word backoff.** Deterministic acceptors follow weighted failure links on structural absence of a symbol while preserving explicit zero transitions and original weight sources.
- **Bounded closure of productive cycles.** A fixed-word `RationalRelation` query can use the algebra's star for strongly connected cyclic components. The plan preserves parallel occurrences and live gradients and reports the order of each local closure matrix.
- Checked lexical deductions can return weighted forms, categories, or full goal items. QVR programs can normalize reading weights and use them in a response likelihood, with gradients reaching lexical and supported production weights. Token tensors computed in QVR can feed the same query.
- Checked outcome queries can group goal weights by a deterministic QVR computation that returns a discrete scalar or a closed constructor value.
- Checked QIEC deduction outcomes accept ordered ground span rules, including empty spans, when an acyclic category rank certifies every potentially equal-width dependency.
- QVR authors can declare ground deduction rules with no premises and literal span endpoints. Checked weighted outcome queries can use these rules for empty spans and literal anchors.
- **Checked handler equations.** QIEC can check finite continuation tables and exact scalar polynomial or partial rational identities. Failed checks can report a concrete counterexample or distinguishing coefficient.

### Fixed

- **Resources captured in data.** Handler discharge retains native copy checks for live nonduplicable values in product and constructor fields.
- Program receipts report the helper projection from the checked preparation that produced their public artifact.
- **Mixed tape orientations in regular string EP.** A site accepts its nominal variable on either side of a factor. An observed word also restricts an input-oriented reference language.
- **Height-bounded forest budgets.** The planner refuses unsupported compute limits while preserving the declared derivation height and explicit proof-list limits.
- **Polynomial deduction budgets.** Newton planning refuses state, element, byte, and wall time limits it cannot enforce. Exhausted iteration limits return the current lower iterate without an extra step, and measured scalar work is checked at settlement.
- **Generic linear cyclic deduction budgets.** The closure planner refuses a requested resource limit before running the solver. Default unbudgeted closure is available under the existing algebraic contract.
- **Released grammar migrations.** Restore v0.65.0 through v0.70.0 as migration endpoints using their original parser snapshots and Panproto schemas.
- **Indexed deduction work limits.** Acyclic scalar real weight plans enforce the requested arithmetic cap across forward evaluation and the explicit reverse sweep. Acyclic planning refuses resource limits it cannot enforce.
- **Owned handler captures.** The native machine releases an exclusively owned abandoned capture and an admitted capture shared by a single multi-shot owner. Emitted Python, Julia, Scheme, and WebPPL keep owned observers live through admitted authored grade-zero clauses and release them innermost first on completion or abandonment. WebPPL covers normally returning cleanup hooks.
- **Regular string EP resource limits.** Bound moment evaluations across all attempted fits and prefix-group index storage per penalized fit. Native reports expose either exhaustion as a resource limit.
- **Singleton directed-tree gradients.** The empty tree now returns a differentiable unit with zero edge sensitivity.
- **Deferred authored resumptions.** The emitted Python, WebPPL, Julia, and Scheme runtimes check a linear clause's required resume at normal completion. An explicit target refusal protects a pending captured observer when forwarding can abandon its cleanup.
- **Standalone Pyro imports.** Emitted stochastic artifacts bind their runtime dependencies. Deterministic wheel artifacts remain executable without Pyro installed.
- **Closed effect rows after discharge.** A checked implementation can drop dead effects while retaining the original calling row and nominal computation identity.
- **Emitted handler addresses.** Python, WebPPL, Julia, and Scheme preserve the native shot path for affine and linear resumptions. Pyro traces carry helper-local addresses on draws and authored scores.
- **Pruned string proposal-scale gradients.** Full, retained, and omitted candidate sums restore the reported raw scale after evaluating the local reduction in centered log space.
- **Pruned string message normalization.** Center candidate weights before damping so a large common log offset preserves the normalized message and its convergence residual.
- **String log-ratio overflow.** Conditional and exact tree queries report a precision error when normalizing a finite log score would overflow. Impossible words retain log zero.
- **Sparse product materialization.** Composition and join remove structurally dead arcs after bounded discovery. Live arc origins and weight owners remain available for gradients and posterior statistics.
- **Scalar parsing of computed tokens.** Ordinary QVR deduction can consume checked rank-one string tensors within lexical scopes, with live grammar weights.
- **Finite n-gram EP near convergence.** Newton backtracking compares the centered objective change, preserving improvements smaller than one ulp of the absolute objective.
- Checked handler addresses preserve unrestricted shot numbers through discharge and distinguish linear clause activations along distinct non-tail call paths. The discharger retains reference execution when it cannot preserve those addresses.
- **Checked handler trace scopes.** Discharge preserves call, local instance, and return activations and the order of shot paths in the supported fragment. Raw dynamic keys can change where earlier executions merged activations.

### Changed

- **Ranked path decoding.** Lazy merging of exact suffix scores avoids multiplying each retained suffix by every incoming arc.
- Fixed-word path sums can recompute path intermediates during backward. The weight source is evaluated once.
- Fixed-word path sums evaluate arcs in batches by topological level. Incoming terms use linear space even when states have very different numbers of incoming arcs.

## [0.70.0] - 2026-11-27

### Added

- **Formulas on named QVR programs.** `fit`, `formula_to_qvr`, `get_prior`, and `bf` accept a program and a formula for each selected parameter. The equations in the program state the observation law, and the formulas state the population and group predictors. The checked program retains its parameter supports and nominal axes, and binds data columns and observations by name. Prediction, likelihood, model comparison, and saved fits use that same program.
- **Missing data in single-response formulas.** Plain formulas can use `mi()` and `me()` through the checked missing-data compiler. Their fits retain the missing-data plan for prediction, recorded-row scoring, and restoration from an artifact.
- **Checked computations under inference.** Effect handlers can trace, score, replay, and fit checked programs through the same inference interfaces as other native programs. Independent runs on a leading tensor axis can be evaluated together.
- **Monotone polynomial systems and lexical judgments.** The planner solves monotone polynomial systems by decomposed Newton iteration. Checked lexical deductions can sum accepted goal items directly from a chart, including analyses whose weights are not queries for a bounded span.
- **Contraction and span plans.** Tensor contractions plan variable elimination from the algebra's laws. Span plans preserve exact zeros, handle empty spans, and report the relevant work counts.

### Changed

- **Breaking change. Checked computation values use Torch tensors.** The QIEC evaluator, reference laws, and foreign computation boundaries use declared tensor types and nominal shapes. Foreign operations must return a carrier that matches their declared result type.
- QIEC handlers run according to their declared semantics and the settled iteration rules. Deductions, rules, and schemata share a rule presentation used by the checked compiler.
- Formula fits share model compilation, posterior draws, prior sampling, and stored checkpoint state. Joint fits use their retained response metadata for diagnostics and compile fresh prediction and scoring requests once, including shared group effects.

### Fixed

- Every variational guide scores each run in a density batch independently.
- Joint formula fits preserve response-specific brms priors at shared group scales and on artifact restoration. Stored information criteria respect the selected responses, ordinal coefficients keep their family-specific sign, and retained predictions honor `incl_autocor=False` for latent residuals.
- Docs navigation remains scrollable above the footer when the external Mermaid script is unavailable. Tabbed examples align with the text and confine horizontal scrolling to the code panel.

## [0.69.0] - 2026-11-26

### Added

- **Unit scores of marginalized observations.** A score under `marginalize` factors over named units when it is a sum of unit weights, each reading only the rows that a row map sends to it. Score steps declare `UnitFactorization` and `UnitRows`, and traces carry `SiteUnits`. `ModelFit.log_likelihood` and `analysis` score the rows of a block when no two rows share a latent, and `ModelFit.unit_log_likelihood` and `analysis(units="factors")` score the units. `UnfactoredObservationError` says why rows do not factor and which program change gives each row its own score.
- **Responses, interventions, and subsampling of marginalized observations.** An unbound marginalized response is drawn from its collapsed law, so ancestral runs, predictive draws, and `posterior_expectations` work, with exact class-weighted means. `do` on a response removes its factor from its unit and keeps the class prior and the other responses. `subsample` keeps whole units, scaled so the score and its gradient are unbiased, and refuses a subset that splits a unit.
- **Formula terms in every predictor.** `mo()`, `gp()`, `s()`, `mm()`, `gr()` options, `car()`, and latent residuals work in every predictor, including categorical, multinomial, Dirichlet, and logistic-normal locations, distributional and nonlinear-parameter formulas, and mixture components, with one set of parameters per category. `center=True`, `decomp="QR"`, and the brms default policy apply to categorical, simplex, ordinal, and mixture models. `cs(s(x))`, `cs(mo(x))`, and `cs(gp(x))` give one effect per ordinal transition. `offset()` combines with smooths, Gaussian processes, and `mo()`, and several `gp()` terms of one covariate are separate processes. Two terms of one factor may declare different `cov`, `by`, `dist`, and `pw`.
- **Residual laws beside the family.** The residual dependence of a response (`ar`, `ma`, `arma`, `cosy`, `unstr`, `sar`, `fcor`) is a `ResidualLaw` on the fit, read as `fit.residual`, and single and joint fits share one pointwise score, one linear predictor, and one `bayes_r2`. Conditional ARMA terms combine with `set_rescor(TRUE)`, and `mi()` responses combine with both, so the joint density of recorded and missing responses is scored exactly. Joint fits accept `incl_autocor`, joint `bayes_r2` takes `method` and `observed`, and joint `unstr` predicts new rows.
- **Closures of algebras.** The `Star` capability (`star`, `star_domain`, `star_with_work`) gives the closure of the Boolean, Gödel, tropical, max-plus, log, Markov, and counting semirings, and of `MatrixSemiring` over any closed base. A closure takes cubic work, keeps gradients at zero entries, and reports its operations in a `ClosureWork` record. A divergent closure raises `DivergentClosureError`, and a closure that rounding cannot place raises `UndecidedClosureError`.
- **Law records and capabilities.** `quivers.core.laws` holds one law record whose claims carry their evidence (proved, decided, tested, or assumed). Algebras declare their laws and capabilities in one hierarchy, and support, traces, closures, and charts accept an algebra by capability, so a forwarding algebra behaves like its base.
- **Contract records and plans.** `quivers.qiec.contracts` records queries, accuracy, retention, recursion, law claims, and work reports. A `WorkReport` lists the counters it measured, and a cost check against a counter it did not measure is refused by name. `quivers.stochastic.planning.plan` selects an executor from declared contracts and returns a `PlanRecord` with the laws used, the algorithm, its assumptions and alternatives, the join of each rule, and the cost claim. `quivers.qiec.rules` gives rule presentations with typed scoped premises, binding, proof substitution, and a Lambek check of each hypothesis.
- **Joins, forests, and cyclic systems.** `quivers.stochastic.joins` evaluates rules by Generic Join and aggregates by variable elimination. `DerivationForest` keeps every input occurrence, folds linear interpretations by dynamic programming, and enumerates nonlinear folds up to a declared limit. `quivers.stochastic.recursion.solve` solves linear cyclic systems through the algebra's closure without commutativity, and refuses a component that mixes sides under a product that does not commute.
- **Carriers and spanning trees.** `ExpectationSemiring`, `SecondOrderExpectationSemiring`, and `ProductSemiring` carry expectations alongside weights, and `directed_tree`, `tree_partition`, and `tree_marginals` compute directed spanning trees by subtraction-free elimination.
- **Agenda declarations and work.** `DeductionSystem.goal_extent` declares which items must cover the input, variables may bind to `None`, and `AgendaResult.work` reports pops, matches, chart and queue work, provenance, and products. DSL deductions read learned weights from `ChartSemiring.log_weights` and goals from a declared `SpanItems` item type.

### Changed

- **Breaking: group-level coefficients of different response categories are independent unless the term carries an identifier**, as in brms. Under `default_priors="brms"` each category's centered intercept has a `student_t(3, 0, 2.5)` prior, and a prior with `dpar="muB"` governs one category.
- **Breaking: variable names of category and joint models follow brms** (`b_muB_x`, `r_g[a,csx[1]]`, `simo_muB_moz1`, `sdgp_gpx__1`), and `fixed_effects()` includes monotonic coefficients. The inputs and axes of `by`, `pw`, and `cov` are named after their variable (`g_by_<var>`). Refit saved models with group options or category predictors.
- **Breaking: `fit.family` of a model with residual dependence is the family given** (`gaussian`, `student_t`), and summaries print it. Read the dependence from `fit.residual`. Joint `bayes_r2(method="auto")` gives the model form for Gaussian responses, as the single fit does.
- **Breaking: the response of a grouped `marginalize` block is a site, not host data.** `LatentRegistry` refuses it as a latent, and a program scored without it raises `KeyError`, even when `_grouped_ll_*` values are given. An inner block's weights bind `_grouped_ll_<outer>_<j>`. Raw row and unit likelihoods leave out likelihood powers.
- **Breaking: `rate()` on a categorical or vector response raises a `ValueError`.** `CustomFamilySpec` has no `bindings`, and a custom family's `observe_args` name the binding of each native parameter.
- **Breaking: `ChartView.derivations` returns `(rule_index, rule_name, antecedents)` and `AgendaResult.applications` entries are 4-tuples.** Equal axioms are separate occurrences, and each application records its rule position.
- **Breaking: `DeductionSystem.chart_factory` must accept `tolerance`, and `Chart.lookup` takes `bindings`.** Custom `Chart` subclasses must accept both. The goal is narrowed to the whole input only when `goal_extent` is declared.
- **Breaking: `semiring_sum` is removed.** Chart sums use the algebra's own `plus` or `join`. `KleeneStarTrace` and `kleene_star` accept an algebra by capability and raise `UndecidedClosureError` when rounding cannot decide a loop.
- **Breaking: the element closure of the expectation carriers is `ElementStar`**, since `Star` names the closure capability. A rule's weight is multiplied after its premises.
- Agenda runs take linear work. `HashChart` keys its lookups on the positions the run's bindings fix, each arriving item is matched only against premises of its own form, and the other premises are found by Generic Join. `quivers.stochastic.tries` holds the trie operations they share. `PriorityQueueAgenda` counts its heap comparisons.
- Records of the reference machine are built once, each module instance is rechecked once, and grafted runtime schemas are indexed once, so a state-space log joint with its gradient runs about three times faster and the renderers import about eight times faster.
- Every formula response is built through one response kernel, and exposure, known error, residual dependence, recorded events, and row weights apply in one fixed order with brms's messages. `thres(gr = ...)` keeps the family's native law and scores thresholds on category log masses.
- Chart parser scores and inside charts keep float64, and MCMC log densities keep the chains' precision.
- CI derives every job from one declaration of what it verifies and checks that every collected test runs once in the job that owns it. Releases are built only from a verified commit. An evidence harness checks deduction, closures, charts, and the inference consumers against independent oracles, with mutation controls and work counters.

### Fixed

- A grouped `marginalize` block with two inner blocks, or with an inner block and an observation of its own, sums the enclosing class out once over all its parts.
- `marginalize z : A <- Bernoulli` reads its latent through `via` whatever the rank of the prior. Checked elaboration indexes an inner class prior by its own group, and renaming a template keeps `inner_groups` and product `via` names.
- Joint `posterior_linpred` includes the conditional ARMA recursion.
- `loo_subsample` scores a row as a new row only where that equals its training score, and otherwise reads the subsampled units from the training scores. It accepts residual structures, latent residuals, exact Gaussian processes, and neural predictors, and an unused `data2` does not refuse a joint fit.
- `nlf()` formulas of distributional parameters may use nonlinear parameters given by `lf()`, alone, beside a linear location, and in joint models.
- A residual correlation of families without one elliptical law raises a `ValueError` when the model is built. A refused model R-squared leaves gradients enabled.
- The `backward` direction of the formula lens reads each formula element from the program binding the module states.
- The log semiring's binary sum has finite first and second derivatives at absent operands.
- The agenda propagates a zero update that carries a derivative unless the sum is idempotent and selective, so a parameter whose current weight is zero keeps its gradient. A given empty chart is used, errors of the chart factory are raised, and zeros and units are made in the run's dtype.

## [0.68.0] - 2026-11-25

### Added

- **Densities at many positions.** `PotentialFn.log_density_batch` and `value_and_grad_batch` evaluate the log density and each row's gradient at `(B, D)` unconstrained positions in one replay of the prepared joint. A row outside the support scores `-inf` and leaves the other rows unaffected. `MonadicProgram.log_joint` over `B` rows scores the runs together when every step declares that it can be evaluated at many positions, with the values of the separate runs.
- **Batchability declarations.** `Let` and `Score` steps take `batched=True` for a callable written over a leading batch axis, `mappable` declares a callable that `torch.func.vmap` can map, and a `ContinuousMorphism` subclass sets `mappable = True`. Compiled steps and library distributions declare themselves. `UnbatchableProgramError` names every step that stands in the way, `batching_obstacles` lists them without raising, and `PositionLayoutError` reports a batched callable that drops the batch axis.
- **Static discharge of authored handlers.** A program that calls a computation installing an authored handler compiles to a `MonadicProgram`, so SVI, HMC, and NUTS apply, and transpiles to Stan, BUGS, and JAGS. Every resumption grade is discharged by one rule, in or out of tail position, through nested handlers, several instances, callees, and conditionals. An undischarged call is refused naming the handler or clause and the reason: a foreign handler, an unanswered request forwarded to outer handlers, a handled request in a recursive call, a runtime `case` reached by several resumptions, or growth past the size bounds. The Python interface is `quivers.qiec.discharge_module`, `discharge_computation`, `DischargedModule`, and `DischargeObstacle`, with `quivers.transpile.project_for_target` and `IRQiecObstacle`.
- **Handler parameters.** `handler h for E : A -> B with (s : S)` declares typed parameters, `handle i with h(v) in ...` gives their starting values, and `resume(v) with (e)` updates them. `resume(v)` keeps them, and the `return` clause may read them. Parameters are part of the serialized module, and every target that renders handlers renders them. `traverse(xs, x -> resume(x))` resumes a clause once per entry of a tensor of known extent.
- **Product-valued calls in programs.** A program may call a computation that returns a product and read its components (`let p <- f(x)`, `p[0]`), in fitting and transpilation.
- **Families declare their properties.** A response family declares its links and their ranges (`Family.location_links`, `AuxParam.links`, `Link.image`), its map to the native constructor (`observe_lets`, `observe_args`), its parameter ranges and response support, exposure, recorded events, known-error scale (`error_scale`), elliptical residual law (`elliptical`), shifts below the response, factor levels, mixture law, R-squared variance, and brms prior defaults. The compiler and the posterior methods read the declarations, so a family built with `Family`, `custom_family`, or `with_` takes part in `se()`, `cens()` and `trunc()`, autocorrelation terms, `set_rescor`, and mixtures by declaring the property. `Link.inverse_expr` and `Link.intermediates` are emitted directly, so a user-built `Link` compiles. `Family.admissible_links()` lists the links of a parameter.
- **Composition of group-level options.** One law describes every block of group-level effects in single-response, joint, and mixture models. `gr()` options `by`, `dist`, and `pw` compose with each other, with known level covariances, with correlated and independent coefficients, with coefficients over response categories and transitions, and with both parameterizations. `mm()` accepts `by = cbind(...)`, coefficients over response components and transitions, and `mo()` slopes. Mixture components accept known level covariances, `mm()`, and `by`.

### Changed

- **Breaking: `Family(extra_observe_args=...)` is replaced by `observe_lets` and `observe_args`**, which lists every native constructor argument.
- **Breaking: `with_links` refuses a link for a parameter that declares no admissible links.** The identity link of `frechet`'s `nu` is refused when the link is selected. The links of the `"mixture"` template are those of its component.
- **Breaking: a Student-t grouping factor has one `df_<g>` and one mixing vector `udf_<g>` per model**, across predictors, mixture components, and responses, as in brms. They replace the sites `dpar_mu<k>_df_<g>` and `response_<r>__df_<g>`. A centered `by` block with a full-rank known covariance samples a flat `group_covariance_*` vector.
- **Breaking: the checker rejects a handler clause that performs an effect its handler does not introduce.**
- Every continuous scalar family checks its response against its support before inference, and errors for fixed parameters state the declared range.
- `mi()` responses accept any continuous scalar law without point masses, including custom laws. Continuous families with a point mass are accepted as mixture components, and a mixture admits `cens()` and `trunc()` when every component does.
- Members of a shared group identifier that declare different options are merged, as in brms. An option declared by one member applies to its block only.
- `gr(cov = M)` is read from auxiliary and joint formulas. New levels of a Student-t factor draw their mixing with a known covariance, and empirical donors come from the same `by` level.
- A known level covariance of deficient rank refuses prior weights and the centered parameterization with `by`, with the reason. Two group blocks that would own one site, axis, or input are refused, naming both.
- The deterministic `alpha_<g>` and `beta_<g>_<slope>` bindings of component-valued coefficients are indexed by level and then component. `ranef()` lists component coefficients, and the posterior names of joint `by` scales and correlations follow brms.
- Zed 0.5.2 parses handler parameters.
- **Breaking: the minimum torch version is 2.11.** The first evaluation at many positions checks that the installed torch reports its validators' refusals position by position, and raises an error naming a torch version that does not.
- **Breaking: `run_deduction` keeps no execution trace by default.** `run_deduction` and `run_named` take `record_trace`, and `run_deduction` takes `observer`, which receives every event either way. A run that records nothing holds only its live state, so the memory of a search does not grow with its number of derivation steps.
- `TemperedPotential` scores a position whose incomplete Beta fraction does not converge, or whose COM-Poisson normalizer exceeds its budget, as `-inf`, as `PotentialFn` does.

### Fixed

- `with_links` keeps a custom family's native law, and the links chosen on the `"mixture"` template reach its components.
- `se(..., sigma = TRUE)` compiles with a nonlinear `sigma`.
- The default `sdgp` prior rounds its scale as R does, and the brms default intercept prior of the `tan_half` link follows the link for every family.
- Correlated category-specific group scales under `gr(by = ...)` are indexed by the `by` level.
- Mixture programs with `mm()` or `gr(by = ...)` declare every input they read.
- `ranef()` reads a factor that mixes scalar and component coefficients.
- Prior weights read the level of a component-valued site.

## [0.67.0] - 2026-11-17

### Added

- **Initial values for Gibbs sites.** `MCMC(initial_values=...)`, in its shared and per-chain forms, may name Gibbs sites. A chain starts at the given natural-scale values, validated against the site's support with the boundary allowed, and the remaining Gibbs sites are drawn from the program conditioned on them. The values take part in checkpoint compatibility.
- **Gibbs blocks over host data.** `GibbsKernel(sites, update=..., host=True)` declares a block over names the program reads but does not sample. `MCMC` requires a starting value for each name in every chain, conditions the potential on them, records them as draws, and saves them in checkpoints. `MCMCKernel.host_sites` reports the names of a kernel or a composite. A host block without `update`, a host name the program binds or observes, and a host block in `SMC` are refused.
- **`KernelState.evaluated`.** `KernelState.evaluated(potential)` returns the state with its log density and gradient evaluated, and `KernelState.has_density` and `KernelState.density()` report and read them.

### Changed

- **Chain densities are evaluated when first read.** A Gibbs sweep that changes a value leaves `KernelState.log_density` and `grad_log_density` unevaluated (`None`), and the first reader (HMC, NUTS, Metropolis, or the driver when it records a draw) evaluates them once. A cycle of several Gibbs components followed by a gradient kernel costs one evaluation for the Gibbs components together. Recorded draws, statistics, random streams and resumed runs are unchanged. `num_evaluations` and `num_gradient_evaluations` are lower for such cycles, so a `max_evaluations` budget stops a chain later. A callback can see an unevaluated state after a warmup or thinned-out transition that ended in a Gibbs sweep. A nonfinite density after a Gibbs update is raised where the density is next read. Checkpoints written by this release may hold an unevaluated density; earlier checkpoints still load.
- **`MCMC.resume` compares run settings before the model.** A changed initial value is reported as different run settings.

## [0.66.0] - 2026-11-17

### Added

- **Multivariate formulas.** `bf`, `mvbf`, `set_rescor`, `ResponseModel`, `MultivariateFormula`, and `MultivariateFit` add brms-style joint models: `bf("mvbind(y1, y2) ~ x")`, `bf(...) + bf(...)`, response-scoped priors, group identifiers shared across responses, and Gaussian or Student residual correlations. `fit`, `get_prior`, and `formula_to_qvr` accept a `MultivariateFormula`. `MultivariateFit` prediction methods take `resp` and `new_data`, keep residual correlations and shared new-level draws jointly, score pointwise log-likelihoods in brms `log_lik` units, and support `update`, `refit_callback`, `save_fit`, and `load_fit`. A single-response `bf("y ~ x", "sigma ~ z")` is accepted wherever a formula is. `fit`, `get_prior`, `formula_to_qvr`, `default_prior`, `validate_prior`, and `fit_multiple` read its family, parameter formulas, response roles, and population-coordinate options as the keywords of the same names.
- **Missing values and measurement error.** `mi()` response and predictor terms, `mi(sdy)` known response errors, `index()` sparse imputation joins, and `me(x, sdx, gr)` measurement-error predictors with `set_mecor` follow brms's latent parameterizations, names, and prior classes `meanme`, `sdme`, and `corme`. `(mi(x) | g)` multiplies the completed values by the group's varying coefficient. Under `set_rescor(True)`, each row's completed response vector is scored under the joint Normal or Student law, `posterior_predict` draws rows jointly, and `log_likelihood` scores the recorded vector or the exact marginal of a response subset.
- **Multiple imputation.** `fit_multiple` and `combine_models` fit one formula to several imputed datasets and pool the recorded draws in a `MultipleFit` with per-dataset R-hat values and the post-processing methods of the pooled fit. `MultipleFit.update` refits every dataset through the first fit's recipe.
- **Autocorrelation terms.** Formula `ar()`, `ma()`, `arma()` (with `cov = TRUE`), `cosy()`, `unstr()`, `sar()`, and `fcor()` terms for Gaussian and Student responses follow brms's ordering, parameter classes, bounds, `data2` matrices, prediction, and pointwise likelihoods. Simultaneous autoregression is scored sparsely with an eigenvalue log determinant. Other families take brms's latent residuals (`sderr`). A conditional `ar`/`ma`/`arma` term fits beside `sar` or `fcor`, `se(..., sigma = TRUE)` adds known standard errors to a time-series covariance, and `cens()`, `trunc()`, and weights apply to the conditional ARMA formulation. Each refused combination carries brms's message.
- **Conditional autoregressive terms.** Formula `car()` terms (`escar`, `esicar`, `icar`, `bym2`) apply to any family with one location predictor, with sparse precision scoring, exact per-component sum-to-zero constraints, and BYM2 scaling factors from the graph Laplacian.
- **`data2` and `incl_autocor`.** `fit`, `formula_to_qvr`, and `get_prior` take `data2`. `posterior_linpred`, `posterior_epred`, `posterior_predict`, and `log_likelihood` take `data2` (brms `newdata2`) for the `sar` and `fcor` matrices of new rows in single and joint fits, and `incl_autocor` on single fits.
- **mgcv smooths.** Formula `s()` reproduces brms's mgcv construction: thin-plate regression splines by default, the `tp`, `ts`, `ds`, `cr`, `cs`, `cc`, `ps`, `bs`, and `re` bases, multivariate thin-plate smooths, numeric and factor `by`, `fx`, and smoothing scales shared through `id`. Unpenalized columns are population coefficients and each penalized block has its own `sds` scale. `t2()` builds tensor-product smooths with a separate penalty and scale per block. `te()` and `ti()` raise brms's error naming `t2`. `s()` and `t2()` accept mgcv's `sp`, which, as in brms, leaves the model unchanged. Fresh rows use the retained basis.
- **Factor, Gaussian process, Markov random field, and spherical bases.** `s(x, g, bs = "fs")` builds mgcv's factor-smooth interaction with one smoothing standard deviation for the penalized range space and one per null-space polynomial, a `by` variable, and a base chosen through `xt = list(bs = ...)` (`cr`, `cc`, `ps`, `bs`, `gp`). `s(x, bs = "gp")` builds mgcv's Gaussian process smooth with the spherical, power exponential, and Matérn correlation functions selected by `m`. `s(region, bs = "mrf", xt = list(penalty = P))` and `xt = list(nb = A)` build the Markov random field smooth from a penalty or neighbourhood matrix in `data2`, with low-rank `k`, `by`, `fx`, and prediction for regions without observations. `s(lat, lon, bs = "sos")` builds the spline on the sphere from latitude and longitude in degrees, with every penalty order `m` from -2 to 4, low-rank `k`, `knots`, `by`, and `fx`. The `ad` and `so` bases are refused, as brms refuses them.
- **Gaussian process terms.** Formula `gp()` terms use brms's Hilbert-space approximation when `k` is given (with `c`) and brms's exact Gaussian process over the distinct inputs otherwise. Both take the `exp_quad`, `matern32`, `matern52`, and `exponential` kernels, isotropic and per-covariate length scales, numeric and factor `by` (with `cmc`), `gr`, and `scale`, with sampled `sdgp` and `lscale` under brms's default priors and coefficient labels. Fresh rows of an approximate term use the retained scaling, centering, and boundary. New inputs of an exact term are drawn from the conditional Gaussian law given the training values, described by `GaussianProcessConditional`.
- **Monotonic effects.** Formula `mo()` follows brms: integer predictors coded from the training minimum, ordered factors by their observed levels, one Dirichlet `simo` simplex per `mo()` factor with a `bsp` coefficient, interactions with numeric and factor columns and other `mo()` factors, shared `id` simplexes, `(mo(x) | g)` slopes, and distributional parameters. Fresh values outside the training categories are refused.
- **Grouping syntax and multi-membership.** Grouping terms accept `gr(g, cor, id, cov)`, interactions `g1:g2`, and nesting `g1/g2`. `gr(g, cov = M)` reads a labeled `data2` covariance between levels, `gr(g, by = f)` gives separate standard deviations and correlations per level of `f`, `gr(g, dist = "student")` gives Student-t group effects with brms's `df` parameter, and `gr(g, pw = w)` applies per-level prior weights. `mm(g1, ..., gK, weights, scale)` and `mmc()` add multi-membership factors and member-specific covariates, with new member levels handled by the shared new-level policies. `re_formula` selects terms written in any of these forms.
- **Finite mixtures.** `mixture(...)` builds brms mixtures of real-support, integer-support, or ordinal families (ordinal families mix only with one another, and the categorical, multinomial, simplex, `hurdle_gamma`, `hurdle_lognormal`, `zero_inflated_beta`, `zero_one_inflated_beta`, `cox`, and `wiener` families are refused as components), with `nmix`, `order`, component formulas (`mu2 ~ z`, `sigma1 ~ x`), Dirichlet, predicted, or fixed mixing proportions, and equated parameters that appear in `draws()` and `variables()`. Ordering is an exact positive-gap reparameterization of the sampled intercepts. Ordinal components (`cumulative`, `sratio`, `cratio`, `acat`, `hurdle_cumulative`) have per-component thresholds under `order="none"` (the default for ordinal mixtures) and one shared threshold vector under `order="mu"`, which requires flexible thresholds and no `hurdle_cumulative` component. `BayesianFit.pp_mixture` returns posterior component-membership probabilities, `posterior_linpred(parameter="mu")` returns every component location, and `Mixture` measures expose `mean` and `variance`.
- **Category-specific formulas.** Categorical, multinomial, Dirichlet, Dirichlet-multinomial, and logistic-normal responses accept `mu<c> ~ ...` with their own coefficients, group effects, and `dpar` priors. These predictors accept `mo()`, `gp()`, `mm()`, and the `gr()` options `by`, `dist`, and `pw`, with one simplex, one set of Gaussian process hyperparameters, and one set of group standard deviations per free category. Logistic-normal `sigma<c> ~ ...` predicts the scale of one component's log ratio through the log link with `dpar="sigma<c>"` priors.
- **Response terms.** `rate(denom)` (for `poisson`, `negative_binomial`, `negbinomial2`, and `geometric`), `thres(n)`, `cat(n)`, numeric 0/1 `subset()`, and `update_adterms` follow brms. `y | thres(n, gr = g)` gives each level of `g` its own unpooled threshold vector, of its own length, for the cumulative, `sratio`, `cratio`, `acat`, and `hurdle_cumulative` families and for mixtures of ordinal families. `posterior_epred` gives probability zero to the categories a group lacks.
- **brms default priors and prior tables.** `default_priors="brms"` on `fit`, `formula_to_qvr`, `get_prior`, and joint formulas reproduces `brms::default_prior`: flat population coefficients, Student-t centered intercepts, half Student-t standard deviations and `sigma` scaled by the linked response, LKJ(1) correlations, flat conditional ARMA coefficients, `meanme`, and `sdme`, and every estimated auxiliary default. The proper quivers defaults remain the default. `default_prior`, `validate_prior`, and `prior_summary` return a `PriorTable` with brms's columns, rule sources, and `PriorSpec(tag=)` labels, and take `knots` and `drop_unused_levels`. Prior rules select sites by brms's class names `rescor`, `Lrescor`, `lncor`, `Llncor`, `delta`, and `L`.
- **Improper flat, constant, and joined shrinkage priors.** `ImproperFlat` is a compilation-local Lebesgue law that fitting scores and that prior draws, `sample_prior`, prior initialization, and SMC evidence refuse with the flat sites named. `ConstantPrior` (brms `constant()`) binds a site deterministically, `draws()` reports it, and on a correlation class it fixes the Cholesky factor of the correlation matrix. `main=True` on `RegularizedHorseshoe` and `R2D2` joins one predictor's classes, and shrinkage on standard deviations makes the deviation the shrinkage scale.
- **Intercept centering and QR coordinates.** `center` samples the intercept on the column-centered design and reports it on the original scale. `decomp="QR"` samples coefficients in Stan's scaled thin QR coordinates with priors on `bQ`. Both are exact linear reparameterizations shared by prediction, refits, artifacts, and joint `bf()` responses. `0 + Intercept`, `cmc=False`, `sparse=True`, and `unused` follow brms.
- **R formula operators and data options.** `I(x^2)`, `(a + b)^k`, `%in%`, and `splines::ns()` (natural cubic splines with linear extrapolation) evaluate as R's `model.matrix` does, `TRUE`, `FALSE`, and `NA` resolve in term options, and `update(formula=". ~ . + z")` reads the formula as R's `update.formula` does. `fit(..., knots={"x": [...]})` passes user knots to the `cr`, `cs`, `cc`, `ps`, `bs`, `tp`, `ts`, `ds`, and `sos` constructors, to multivariate `s()` terms, and to the margins of `t2()`, and `drop_unused_levels=False` retains unused factor levels from the declaration.
- **Fitting controls.** `fit` takes `control` (`adapt_delta`, `max_treedepth`, `stepsize`, `metric`), `thin`, `init` (`"random"` with `init_r`, `0`, per-chain lists, functions of the chain index), `algorithm` (`sampling`, `meanfield`, `fullrank`, `laplace`, `fixed_param`, `pathfinder`), and `file`/`file_refit` caching through the artifact store. `MCMC` gains `thin`, `init_radius`, the `"uniform"` initialization, per-chain initial values, and `chain_start_values`. `control_params` and `inits` on `BayesianFit` and `MultivariateFit` return the sampler settings and each chain's initial values on the constrained scale.
- **Pathfinder variational inference.** `quivers.inference.Pathfinder` runs single-path and multi-path Pathfinder on a program's unconstrained log joint: L-BFGS paths, factored BFGS normal approximations, ELBO selection, and Pareto-smoothed importance resampling across paths. It returns `PathfinderDraws` that prediction, refits, and artifacts read as independent draws. `fit(..., algorithm="pathfinder")` takes `chains` as the path count and further arguments in `pathfinder=`, and `PathfinderMethod` applies it in the model interface.
- **Parallel chains.** `fit(..., cores=k)` and `MCMCMethod(cores=k)` run MCMC chains in up to `k` worker processes that rebuild the fit from its retained arguments, or the model from its QVR source. The result equals the serial run with the same seed, a calling script needs no `if __name__ == "__main__":` block, and a failing worker stops the others and raises its error in the caller. `quivers.inference.mcmc.parallel` exposes the mechanism for any picklable run recipe.
- **Summary methods.** `BayesianFit` and `MultivariateFit` gain brms's summary surface: `summary` (with a `splines` table of smoothing standard deviations), `fixef`, `ranef`, `coef`, `varcorr`, `vcov`, `variables`, `posterior_summary`, `posterior_interval`, `ndraws`, `nchains`, `niterations`, `nobs`, `ngrps`, `rhat`, `neff_ratio`, `nuts_params`, and `log_posterior`. `predict`, `fitted`, `residuals`, `predictive_error`, and `predictive_interval` summarize prediction draws with `summary`, `robust`, `probs`, and `draw_ids`. `MultivariateFit.bayes_r2` returns one estimate per response.
- **Leave-one-out and cross-validation.** Fits expose `loo` with moment matching and exact refits, `loo_moment_match`, `waic`, `psis`, `loo_subsample`, `loo_predict`, `loo_epred`, `loo_linpred`, `loo_predictive_interval`, `loo_r2`, `kfold` with `kfold_predict`, and `add_criterion`, whose stored criteria persist in artifacts and which takes `resp` on a joint fit. `loo_compare`, `loo_model_weights`, `model_weights`, and the functions `loo(fit1, fit2, ...)` and `waic(...)` compare fits.
- **Marginal likelihoods and model averaging.** `bridge_sampler` on `BayesianFit` and `MultivariateFit`, and `quivers.formulas.bridge_sampler`, estimate the log marginal likelihood as the R `bridgesampling` package does: normal and warp-3 proposals, the fixed-point iteration with its restart, `repetitions`, and `error_measures()`. Improper priors, unnormalized score potentials, discrete latent sites, and non-MCMC draws are refused. `bayes_factor`, `post_prob` (with `prior_prob`), and `model_weights(weights="bma")` compare fits or stored `BridgeResult` estimates of the same response data. `posterior_average` and `pp_average` mix draws and predictions of several fits by stacking, pseudo-BMA, information-criterion, BMA, or explicit weights.
- **Automatic conditional effects and smooths.** `conditional_effects()` without a grid computes brms's automatic effects with `effects`, `conditions`, `int_conditions`, `re_formula`, `prob`, `robust`, `method`, `spaghetti`, `surface`, `categorical`, `ordinal`, `resolution`, `select_points`, `too_far`, `resp`, `dpar`, `nlpar`, `ndraws`, `draw_ids`, and `mc_samples`, returning labeled frames with brms's columns. `make_conditions` builds condition grids. `conditional_smooths()` on a fit computes the automatic grids of every `s()` and `t2()` term, for every response of a joint fit or those named by `resp`. `quivers.formulas.conditional_smooths` evaluates the posterior contribution of one smooth or `gp()` term at explicit rows.
- **Posterior predictive and MCMC plots.** `pp_check` returns the data behind every bayesplot `ppc_*` and `ppd_*` type brms forwards, with brms's draw selection, censoring handling, and PSIS weights, and draws the ArviZ counterpart where one exists. `mcmc_plot`, `plot`, and `pairs` draw brms's MCMC plots with ArviZ. `quivers.diagnostics` exports `ppc_data` and the per-type tables (`ppc_stat_data`, `ppc_intervals_data`, `ppc_bars_data`, `ppc_rootogram_data`, `pit_values`, `loo_pit_values`, `km_data`, and related functions).
- **Diagnostics tables.** `quivers.diagnostics` adds `SummaryTable`, `posterior_summary`, `posterior_interval`, `predictive_interval`, `posterior_table`, `ELPDEstimate`, `PSISWeights`, `LooExpectation`, `BridgeResult`, and `bridge_sampler`.
- **QVR `cholesky` builtin.** `cholesky(a)` returns the lower Cholesky factor of the matrices in a real tensor's last two axes. It is checked, differentiable, and evaluated by the reference machine. Transpile targets refuse it.
- **brms formula helpers.** `lf`, `nlf`, `set_nl`, and `+ family` extend a `bf` response, as in `bf("y ~ x") + lf("sigma ~ 0 + z") + brmsfamily("skew_normal")`. `fit(bf("count ~ x", "zi ~ z"), family="zero_inflated_poisson")` gives the family to a single-response `bf` that states none. A joint formula takes each response's family in its own `bf`.
- **brms nonlinear syntax.** Nonlinear formulas are R expressions: `bf("y ~ b1 * inv_logit(b2 * x)^2", "b1 + b2 ~ 1", nl=True)` shares one formula between parameters joined by `+`, reads R's `^` and `**`, and accepts Stan's functions (`inv_logit`, `logit`, `log1m`, `log1p_exp`, `Phi`, `inv_Phi`, `fmin`, `fmax`, `step`, `square`) and brms's (`logm1`, `expp1`, `inv_logit_scaled`). `PriorSpec(nlpar=)` selects a nonlinear parameter's intercept.
- **brms hypothesis strings.** `hypothesis` on `BayesianFit` and `MultivariateFit` reads brms hypothesis strings such as `"x > 0"`, `"x + z = 0"`, and `"sd_g__Intercept^2 / (sd_g__Intercept^2 + sigma^2) = 0"`, singly, in a list, or in a named mapping, with `class_`, `group`, `scope` (`"standard"`, `"ranef"`, `"coef"`), `alpha`, and `robust`. It returns a `HypothesisTable` of `HypothesisRow` entries with `samples`, `prior_samples`, and a `to_frame()` in brms's columns, and computes evidence ratios of point hypotheses from R's kernel density estimate when the fit has `sample_prior` draws.
- **brms family names.** `families` resolves a family by any spelling brms reads (`negbinomial`, `student`, `inverse.gaussian`, `normal`, `zi_poisson`, `hu_gamma`, `Gamma`), and `brmsfamily(family, link, threshold=, refcat=, link_<parameter>=)` builds a family from its brms name, links, threshold structure, and reference category. Auxiliary parameters keep their registered names: the negative-binomial shape is `disp`, with brms's `shape` defaults under `default_priors="brms"`.
- **Comparing fits with `loo` and `waic`.** `quivers.formulas.loo(fit1, fit2, ...)` and `waic(...)` score several fits or stored estimates and return a `CriterionList` with one estimate per model and the comparison table `diffs`, as brms's `loolist`. `MultivariateFit.loo` and `MultivariateFit.waic` take `resp`, which scores selected responses, for instance the responses without missing values of a model with `mi()` terms.
- **Regular-expression variable selection.** `plot`, `pairs`, and `mcmc_plot` take `regex=True` and read `variable` as a pattern, as in `fit.plot(variable="^b_", regex=True)`.
- **Pooled-fit methods on `MultipleFit`.** `MultipleFit` has the summary, prediction, criterion, hypothesis, conditional-effects, and plotting methods of its pooled fit, with their signatures. `fit_multiple(combine=False)` returns the separate fits.
- **`factor()` in formulas.** `factor(x)` and `as.factor(x)` code a column by treatment contrasts against its first level, with sorted levels or `levels = c(...)`, levels retained for new rows, and brms's coefficient names (`b_factork2`). `factor(x, ordered = TRUE)` and `factor()` inside a grouping term are refused.
- **Truncated expectations.** `posterior_epred`, `fitted`, `residuals`, `bayes_r2`, and `conditional_effects` of a `trunc()` response return the mean of the truncated law for bounds on one side or both. Closed forms cover the Gaussian, Student-t, lognormal, shifted lognormal, gamma, exponential, Weibull, Fréchet, inverse Gaussian, beta, positive hurdle, zero-one-inflated beta, Poisson, binomial, negative binomial, and geometric families. Other counts are summed over the truncated range, and other continuous laws are integrated by Gauss-Legendre quadrature that is accepted only when it reproduces the interval probability. `Normalize.mean` exposes the same expectation for a restricted scalar measure, and a `Mixture` of truncated components has a `mean`. `cox` has no deterministic truncated mean.
- **Duchon splines.** `s(x, z, bs = "ds", m = c(m, s))` builds mgcv's Duchon spline with `k`, `by`, `fx`, user `knots`, and use as a `t2()` margin.
- **Knots for thin-plate smooths.** `knots=` reaches the `tp`, `ts`, and `ds` bases, multivariate `s()` terms, and the margins of `t2()`, as mgcv reads them. A thin-plate or Duchon smooth over more than 2000 unique covariate rows fits when knots are given.
- **Multi-membership covariance.** `mm(g1, ..., gK, cov = K)` uses `data2` to set the covariance of multi-membership coefficients across declared levels, including those absent from the training rows.
- **Vector-valued constants.** `ConstantPrior(value=(...), broadcast=False)` on a class of several coefficients fixes each coefficient to its own value, as brms's vector-valued `constant()`. Values follow the term order of the prior table.
- **Logistic-normal scale classes.** A logistic-normal scale `sigma<c>` without a formula is a scalar site with the prior class `sigma<c>`, and `fixed_parameters={"sigma<c>": value}` holds one scale constant. `sigma ~ ...` for every scale cannot be combined with `sigma<c>`.
- **Conditional effects under latent autocorrelation.** `conditional_effects` of a family with latent autocorrelated residuals evaluates the effect without the autocorrelation term, equal to `posterior_epred(incl_autocor=False)` on the grid, and accepts `mo()` terms in per-category predictors.

### Changed

- The package version is prepared as 0.66.0.
- VS Code/Cursor 0.8.1 and Zed 0.5.1 recognize the `cholesky` builtin.
- ArviZ 1.3 or later is required. Retained analyses use its per-estimator ELPD containers.
- `family="mixture"` is brms's `mixture(gaussian, nmix = K)`: per-component coefficients and scales, Dirichlet proportions, and ordered intercepts. The program has no `mixture_logit`, `mixture_offset`, or `mixture_scale` latent sites.
- Formula `scale()` is R's `scale()`: it centers a column and divides by the n - 1 standard deviation.
- The `sd` and `var` statistics of `posterior_predictive_check` divide by n - 1, as R and bayesplot do. Posterior predictive p-values are unaffected.
- `variables()` lists every parameter as one scalar per draw under brms's names: smooths (`bs_`, `sds_`, `s_`, labeled by covariates as in `sds_sx_1`, per level of a factor `by`, and with brms's repair of repeated names), Gaussian processes (`sdgp_`, `lscale_`, `zgp_`), monotonic terms (`bsp_`, `simo_`), category-specific effects (`bcs_`), `gr(by = )` scales and correlations, autocorrelation parameters (`ar[k]`, `ma[k]`, `cortime__a__b`), mixing proportions (`theta<k>`), logistic-normal scales and correlations (`sigma<c>`, `lncor__a__b`), shrinkage priors (`hs_global`, `hs_slab`, `hs_local[k]`, `R2D2_R2`, `R2D2_phi[k]`, `R2D2_tau2`, `sdb_<coef>`), and thresholds (`b_Intercept[<group>,<k>]`, `b_<resp>_Intercept[<k>]`). Joint fits name coefficients as single fits do (`b_y_x`). `variables()` and the `summary()` tables list parameters in brms's order, by class with intercepts first within a class. `draws()` and prior site names keep the program's names.
- `thres(n)` with `hurdle_cumulative` counts the thresholds above the hurdle category, as brms does: `z | thres(3)` declares the codes `0, ..., 4`.
- A `0 + Intercept` column is reported as `Intercept` by `variables`, `fixef`, and `summary`, and is not an effect variable of `conditional_effects`.
- A distribution written with integer literals for real parameters, such as `Normal(0, 1)`, draws floating values, so prior draws and SMC evidence accept it.
- An integer categorical response takes its sorted distinct values as categories, with the smallest as the reference, and labels other than the contiguous codes `0, ..., K-1` are accepted. An integer ordinal response whose smallest value is at least one has the categories `1, ..., max(y)`, as brms codes it, and `thres(gr = g)` takes each group's count from its largest response. `category_labels` reports the labels, and predicted categories are zero-based positions in it. A response that holds a zero keeps the codes `0, ..., K-1`.
- An ordered categorical predictor is coded by R's polynomial contrasts (`contr.poly`) in population and group-level terms, with brms's coefficient names (`b_o.L`, `b_o.Q`, `b_o.C`, `b_oE4`, `sd_g__o.L`).
- An addition-term argument that is not a column name or a number is evaluated as an R expression over data columns on training and new rows, as in `y | se(sqrt(1 / (n - 3))) ~ 1` and `trials(n + 1)`. The evaluated values are checked by the role, so `dec(choice + 1)` raises the decision-coding error when its values are not valid decisions.
- `posterior_linpred(parameter=...)` and `fitted(parameter=...)` return the draws of an auxiliary parameter without a formula, repeated over the rows in shape `(chain, draw, row)` on the parameter's own scale whatever `transform` is, for single and joint fits.
- `posterior_epred` of a `trunc()` response uses the closed forms, sums, and quadrature of the truncated law. `mc_samples` is read only where no rule applies and the range is bounded, and it is ignored elsewhere.
- `update(formula=...)` follows R's `update.formula`: a dot stands for the fitted side, `+ term` adds an absent term, `- term` removes a present one (including `- (1 | g)`), `- 1`, `+ 0`, and `+ 1` set the intercept, and a one-sided `~ . + w` keeps the response. Group-level terms are kept as single terms. `MultipleFit.update` reads formulas the same way.
- `bs()` in a formula is R's `splines::bs` on every supported formulae release: any `degree`, `df` or `knots`, `intercept`, `Boundary.knots`, and R's continuation for rows outside the boundary knots. A `df` below the minimum raises.
- A formula that names a missing column or an unknown function raises a `ValueError` that quotes the formula and lists the data columns. `get_prior`, `default_prior`, and `formula_to_qvr` on a string formula with `me()`, `mi()`, or `mvbind()` raise the located error `fit` raises, which names `bf(...)`. `me()` in a distributional formula raises a located `ValueError`.
- `hypothesis` returns a `HypothesisTable` for brms hypothesis strings and a `HypothesisSummary` for a QVR expression.

### Fixed

- Independent group coefficients (`||`) of a factor with a `GroupCovariance` follow that covariance in the fitted program, in agreement with prediction.
- `conditional_effects` includes the data columns of a custom family and accepts count-vector responses without a trials column.
- `loo` and `psis` raise a located error for fewer than 25 pooled draws and for missing pointwise scores.
- Log tail probabilities of the Weibull, lognormal, and skew-normal laws and interval masses of the positive hurdle laws stay finite far from the bulk of the law, so censored Weibull and lognormal models score and fit at large and small response scales.
- An MCMC chain whose initial position has a non-finite log density draws another position from its own stream, up to 100 attempts, and the first finite draw is the one a chain with a finite start uses. SVI draws a non-finite objective of its first step again, up to 100 times, without a parameter update. `chain_start_values` and `inits` report the accepted positions.
- `conditional_effects(conditions=...)` of a custom family treats the family's data columns as data, not as effect variables.

## [0.65.0] - 2026-11-16

### Added

- Immutable per-compilation `FamilyCatalog` values carry checked custom-law signatures without global registration. Formula `custom_family` maps native parameters to the existing predictor graph, typed data columns, retained response carriers, updates, and posterior replay. Native implementations require explicit named factories in fitted artifacts; external targets refuse unsupported custom laws.
- Durable source and formula fitted artifacts share checked reconstruction, safe tensor storage, and atomic output. Formula restoration retains original design transforms, group coding, predictor states, training snapshots, and live refit ownership without rerunning inference.
- Retained posterior analyses round-trip through the labeled DataTree/NetCDF representation. Exact `reloo` reuses ArviZ and the existing refit callbacks, preserving raw likelihood units and original row identities.
- MatrixNormal covariance and factor constructors share Gaussian event geometry and constructor schemas with the native multivariate Student laws. Passing a factor avoids a repeated Cholesky decomposition. Separate checks compare densities, derivatives, draws, and reference execution for the new parameterizations.
- Retained source fitting recipes support fresh updates and cross-validation adapters through the original checked binding and inference configuration. Clone/reference ownership is explicit; nominal row axes preserve unrelated constants, and fold callbacks reuse one retained snapshot.
- A positive-definite group covariance, or a semidefinite covariance with an explicit rank, can be used with centered or noncentered coefficients, shared auxiliary effects, and identified ordinal cutpoint profiles. Predictions for new levels use that joint covariance and their conditional support.
- Declared intrinsic scalar, singleton, and rectangular event geometry flows through carrier, plate, registry, guide, initialization, and run-axis contracts. Parameter-free source and formula SVI evaluate objectives without empty optimizers or phantom parameters.
- Reusable random, grouped, stratified, and leave-one-out refit partitions with original row identities, explicit omission groups, selected folds, optional retained fits, and joint response/fold/group predictive scores through existing fitting and raw likelihood adapters.

- **Fresh recorded likelihoods and source response moments.** Formula `log_likelihood(new_data=...)` reuses fitted encodings, response transforms, subsets, recorded events, trials, and group policies while excluding fitting weights. Source `posterior_epred` and conditional effects share the existing response-law moment helpers and constrained-draw collectors, including Scan and explicit upstream conditioning.
- **Joint conditional effects.** Bounded prediction grids combine explicit predictor coordinates with conditioning or empirical reference rows. Source and formula effects reuse a single existing posterior prediction request and average reference rows within each draw, retaining group policies and cross-point covariance. Core mapping grids and summaries do not import optional dataframe libraries.
- **Retained point-null density estimates.** Shared Gaussian KDE ordinates retain event labels, explicit bandwidth policy, local kernel-weight concentration, and bounded temporary tiles. Posterior/prior ratios expose a Bayes-factor interpretation only under caller-declared proper continuous priors and compatible null nuisance priors. Functional, retained, and formula hypothesis adapters share `PointNullSpec` and one density calculation. Independent SciPy and analytic oracles cover extreme scales and cancellation.
- **Checked SMC workflows.** `SMCMethod` fits a bound source model through the existing driver and returns its native particle result. Source and formula fits expose `evidence(sampler)` over their retained program and data, preserving score-role, proper-prior, and exact-likelihood checks. Powered likelihoods retain their weighted-target normalizers.
- **Retained contrast summaries and region evidence.** `hypothesis_summary` shares stable empirical summaries and type-7 quantiles with retained posterior analysis. It reports strict-region probabilities and posterior odds, with optional prior-corrected region Bayes factors from jointly aligned prior draws; exact ties remain descriptive frequencies. Source and formula analyses check `ContrastExpression` values through QVR's parser and type checker, preserving nominal event coordinates and protected chain/draw axes.
- **Conditional bounded shrinkage priors.** Ordinary and hierarchical prior plans intersect authored bounds with parameter domains and normalize each conditional law while preserving upstream hyperpriors. Nested distribution constructors share native parameter packing and symbolic batch elaboration, including full, partial, and zero `Independent` reinterpretation through one shared batch/event axis proof.
- **Typed prior selectors and sampled shrinkage.** Existing named overrides normalize into `PriorSpec`/`PriorSet` rules over one retained catalogue of latent roles, coefficients, grouping factors, and parameter coordinates. Regularized horseshoe and R2D2 blocks emit proper shared hierarchies through the existing compiler, group layouts, and prediction machinery.
- **Shared posterior covariance and regression diagnostics.** Retained source and formula analyses compute covariance and correlation from one sample matrix with structural coordinates. `bayesian_r2` and `BayesianFit.bayes_r2` support residual and model-variance definitions, retained response transforms, ordered categories, and unsigned Wiener response times without another inference loop.

- **Dependent program interfaces.** Programs bind static parameters in `[...]` and typed runtime values in `(...)`, as in `program regression[n : Nat](x : Tensor[Real]([n])) : n -> Out`. Annotations constrain every use, and omitted external inputs are inferred when their types are determined. Runtime `Nat` restrictions survive checked serialization and are validated before execution.
- **Data-dependent finite extents.** `object Row : FinSet _` specializes from checked shapes or direct external gather indices. Program-local `Nat` and finite-object binders specialize from consistent shape equations. Missing or conflicting evidence, shape or dtype errors, and out-of-range indices fail before fitting. When indices alone determine an extent, inference chooses the smallest zero-based space that contains them.
- **Reusable model and fitting components.** `quivers.modeling` keeps the checked schema, dataset bindings, inference method, and results as separate values. `ModelFit.predict` checks the fitted latent layout before predicting from new covariates or a different row count. `log_likelihood` reduces event dimensions and keeps chain, draw, and observation axes.
- **Distributional formulas and correlated effects.** Auxiliary predictors, parameter-specific links, correlated single-bar blocks, independent double-bar blocks, and shared correlation IDs compose in the formula interface. Centered and noncentered coordinates retain explicit priors and group coding. The formula registry contains 50 response families and 17 inverse links.
- **Nonlinear predictor graphs.** Additive predictor formulas and explicitly typed nonlinear expressions share one dependency graph across location, auxiliary, and nonlinear parameters. Named component expressions preserve category/reference coordinates; ordinary correlation blocks, priors, and posterior replay remain shared.
- **Quantile and response-time families.** Native Asymmetric Laplace, ExGaussian, inverse Gaussian, hurdle Gamma, and hurdle lognormal distributions include differentiable densities and sampling implementations. Fixed auxiliary parameters support specified quantiles. Formula conversions preserve response means separately from component parameters; unsupported external targets refuse these families explicitly.
- **Posterior formula workflows.** `BayesianFit.draws`, `fixed_effects`, `random_effects`, and `coefficients` retain chain, draw, coefficient, group, and category axes. `posterior_predict`, `posterior_linpred`, and `posterior_epred` reuse compiled bindings and preallocate result arrays. Their `new_data` argument retains fitted scaling, polynomial bases, categorical coding, known group levels, and auxiliary predictors; new-data preparation compiles once per request and validates before posterior sampling. Prediction does not require response or likelihood-weight columns.
- **Offsets and exposure.** Formula predictors retain coefficient-free `offset(value)` terms and positive finite `exposure(value)` terms, interpreted as log offsets. Primary and auxiliary predictors share these terms; posterior predictors replay their native bindings.
- **Observation likelihood weights.** `observe y ... [weights=w]` and formula `weights="column"` accept finite nonnegative powers of each response likelihood, leaving priors unchanged. Zero-weight rows are excluded before unsafe native density derivatives; row weights precede grouped and latent reductions. Subsampling selects matching weights before its correction. Raw pointwise likelihoods and predictive response laws remain unweighted at fixed posterior draws.
- **Count response mixtures.** Native and formula workflows support zero-inflated negative-binomial, binomial, and beta-binomial responses and hurdle negative-binomial responses, with distributional predictors and posterior prediction. Shared trial metadata admits zero trials and validates fitted and new-data counts consistently. Native and checked-reference execution retain the normalized laws; unsupported external targets report explicit capability errors.
- **Shape and extreme-value responses.** Skew-normal, shifted-lognormal, Fréchet, and generalized extreme-value kernels expose density, stable cumulative probabilities, sampling, and moment domains. Formula conversions distinguish response mean and standard deviation from kernel location and scale. Fréchet regression constrains its shape above one and normalizes restricted priors; scalar nondecision-time priors use the minimum observed response. GEV uses an explicit direct shape parameterization. External targets report unsupported families.
- **Additional released parameterizations.** Discrete Weibull counts retain survival probability separately from the response mean; zero-inflated asymmetric Laplace responses distinguish the exact zero atom from the continuous quantile component. `negbinomial2` uses reciprocal dispersion with its own Gamma prior. Squareplus and softit links use stable, shared intermediate expressions.
- **Retained posterior analysis.** Formula and source fits expose `analysis()` results with raw pointwise likelihoods, uncertainty summaries, actual chain diagnostics, ArviZ conversion and PSIS-LOO, and reusable model comparisons. Torch-only WAIC agrees with R loo estimates and standard errors; variational draws retain their approximation provenance.
- **Named initialization.** MCMC, the default Normal variational guide, and formula fitting accept natural-scale `initial_values` keyed by latent site. Scalars broadcast; arrays must match the declared shape. Validation rejects unknown sites and values outside the support interior. MCMC retains seeded partial initialization and checkpoints compare starting values. Regressed log-link nondecision times receive data-aware initial population coefficients.
- **Prior fitting and draws.** Source and formula interfaces share `sample_prior="no"|"yes"|"only"`, independent `PriorDraws`, and reusable prior views. Observation scoring is disabled before likelihood evaluation, while authored score potentials remain active. Prior collection and conditional new-group replay use one lexical dependency projection and the existing registry geometry and posterior collectors.
- **Prior inspection.** `quivers.formulas.get_prior` reports the actual overrideable priors, including autoscaled coefficients, auxiliary predictors, and correlations. Unused overrides fail before fitting.
- **Ordinal transitions and grouped cutpoints.** Cumulative, sequential, adjacent-category, and hurdle-cumulative responses share checked probability primitives and native laws. Category-specific fixed and random effects compose with discrimination predictors and joint correlation blocks. Flexible, sum-to-zero, and equidistant grouped profiles reuse one group location and identified shape coordinates, in centered or noncentered parameterizations. Named shape hyperpriors remain inspectable and overrideable; constrained cumulative profiles preserve ordered thresholds over the training design. Posterior threshold extraction retains the fitted bounds for new-data prediction.
- **Group prediction policies.** Formula predictions can include or exclude selected group terms, retain fitted contrasts, and draw effects for new levels from existing-level donors or a Gaussian population. Joint blocks share draws across coefficients and auxiliary predictors. Constrained profiles expose explicit feasible-draw policies with bounded rejection.
- **Native count vectors.** Multinomial and Dirichlet-multinomial laws keep event dimensions and allow heterogeneous integer trial counts. They reuse the scalar count kernels for arithmetic, validation, and sampling. COM-Poisson also computes normalized scores and samples under a resource bound.
- **Vector response formulas.** Multinomial, Dirichlet-multinomial, Dirichlet, and additive-log-ratio Normal formulas share categorical component coordinates, auxiliary predictors, mixed-width correlations, and posterior replay. Factor responses retain fitted labels. Optional ALR reference components propagate through source checking, native and reference laws, coefficient labels, and prediction; response expectations without a closed form accept an explicit Monte Carlo budget.
- **Joint reaction times and decisions.** Wiener kernels support signed joint densities, sampling, cumulative probabilities, decision probabilities, moments, and parameter derivatives. Formula `rt | dec(choice) ~ x` retains separate typed measurements and encodes the joint response in QVR. Structured `posterior_response` draws decode the existing predictive stream into unsigned times and decisions.
- **Affine Nat shapes and dependent family signatures.** Static `nat_add` represents exact nonnegative affine extents, including shifted simplex dimensions. Distribution parameters and event axes share one local Nat telescope, equation collector, and extent solver. Legacy shape metadata converts once into that contract; structural tables retain their declared ranks, and fresh local indices preserve caller scope.
- **Shared inference execution.** Source and formula fitting reuse SVI execution, posterior allocation, and ArviZ conversion. Variational fits retain optimization losses; nonfinite objectives fail before an optimizer update. Fixed trial counts remain integer buffers when floating model parameters change precision.
- **Recorded response events.** Typed censoring codes, interval upper endpoints, and truncation bounds share one endpoint-aware scorer across source and formula models, weighted and subsampled observations, and finite marginalization. Formula response roles retain subsets, standard errors, trials, and decisions. Prediction samples the underlying possibly truncated response law, while pointwise likelihoods score the recorded event.
- **Grouped survival baselines and extended Beta responses.** Cox formulas retain identified group-specific normalized spline baselines, joint new-group prediction, and a proper positive-hazard tail. Extended Beta responses reuse affine Beta coordinates and endpoint censoring atoms. A constant Cox baseline reuses the one-component Dirichlet law without introducing a free simplex coordinate.
- **Compositional probability operations.** Shared count log tails, fixed atom carriers, weighted raw masses, and batch reconstruction extend restrictions, normalization, mixtures, and pushforwards. Shape-changing bijectors retain their event axes and reduce Jacobian coordinates once. Ordinary and canonical Python renderers share standalone probability source fragments.
- **Penalized spline terms.** Formula `s(x, bs='ps')` adds a P-spline whose unpenalized coefficients are population effects and whose penalized coordinates are standard Normal draws under one smoothing scale with a typed `sds` prior. The fitted knots, centering and coefficient map are retained, so prediction on new data, refits and saved fits reuse the training basis.
- **Interface capability audit.** A developer guide records tested brms features, remaining parity requirements, and interface contracts for every open enhancement issue. Full brms parity and provider-owned structured input binding remain unfinished.

### Changed

- The package version is prepared as 0.65.0. Checked serialization advances to `qiec-json/v2` for compilation-local custom-law contracts; older wire envelopes must be regenerated from authored source, and decoding requires every declared field. The QVR source protocol advances to `qvr-source/v0.22`; schema and rule pattern parameters also use `[...]`. Indexed-family refinable indices retain their distinct `(...)` syntax. The validated `v0.64.2` to `HEAD` migration partitions static and runtime arguments while preserving comments and unaffected source bytes.
- VS Code/Cursor 0.8.0 and Zed 0.5.0 recognize typed headers and current distribution families. REPL, TUI, language-server completion, hover, navigation, renaming, and Jupyter inspection share the checked parameter interface. Zed pins the tested grammar commit; the regenerated parser snapshot and rebuilt VSIX ship together.
- Grammar development appends only the untagged HEAD schema with `build_schemas.py --revision HEAD`, preserving all historical schema identities.
- Formula `se(e)` follows the brms default `sigma = FALSE`: the known standard errors alone scale the likelihood. `se(e, sigma=True)` adds the residual scale. `se()` on a `skew_normal` response uses the mean parameterization with the total scale under both settings.
- `Family.with_links` admits exactly the links brms defines for each family parameter, plus the documented extension links on real-valued locations, and refuses any other link with an error listing the admissible ones.
- A row with a missing value in any model variable is removed once for the whole formula model, with a warning naming the variables. `BayesianFit.included_rows` records the original row identities that remain. A recorded-event bound that does not apply to a row does not make the row incomplete.

### Fixed

- Censored and truncated formula responses are scored with the exact distribution and survival functions of every family that admits them, including interval censoring, two-sided truncation, discrete families, and Gaussian mixtures truncated per component. Families without a tractable distribution function refuse the term with a located error.
- Closed typed headers preserve authored nominal axes even when different finite objects have equal cardinalities. Source grids and serialized contracts retain those identities.
- Static and dynamic constructors use one canonical raw-family builder. Nested latent sampleables share the existing raw-network emitter; Pyro and NumPyro share one indexed runtime graft loader. Empty independent batch/event arrays retain their raw score shapes and zero gradients.
- Renderer adapters share binding classification, event-rank hints, and factor-axis lookup; Stan and WebPPL read canonical morphism and alias indexes instead of maintaining parallel declaration walks.
- Named learned sampleables retain the original module and explicit input context through nested constructors, including actual-head checked-reference evaluation. Vector restrictions reuse declared rectangle axes, and reference point masses preserve exact atoms and carriers.
- Prior overrides use the canonical QVR call parser, preserving named and nested constructor arguments, integer lexemes, and immutable forward-cache entries.
- Explicitly marked Python examples execute across API pages, guides, and the README, sharing each document's namespace. Tutorial blocks retain their default execution policy.
- Nested measure comprehensions retain their existing backend capability diagnoses. PyMC selection regressions execute the assembled shared runtime rather than reading its former definition site.
- Group-effect inspection and formula hypotheses share vectorized reconstruction from retained coefficient slices, scale sites, and correlation sites. Centered and noncentered blocks no longer require a complete model replay for each retained draw.
- Prior and MCMC uncertainty summaries share original-integer capacity validation and stable empirical reductions. Finite extreme values retain their locations and spreads; nonfinite coordinates retain the existing NaN diagnostic policy.
- Static renderers reuse one capability selection per render, and REPL type probes reuse checked source evidence with fresh native compiler state. Target preflight and planning share one request-owned IR projection.
- Direct, nested, and named-morphism distribution constructors share callable argument binding, with located validation errors and lexical precedence for local bindings. Retained contrasts preserve checked Boolean and integer carriers during evaluation before their shared Float64 summary conversion.
- Native real literals retain the floating precision of their execution context, independent of binding order; integer literals retain their distinct carrier.
- Poisson hurdle formulas use the common `hu` role for the entire zero probability, matching other hurdle families. Zero-inflated formulas retain `zi` for structural-zero mass; shared native argument emission follows family metadata.
- PyMC selection preserves symbolic conditions after factor unrolling. Ordinary and checked source emission compose one shared selection helper; the renderer no longer converts symbolic comparisons through NumPy.
- Retained posterior summaries preserve their nested convergence tensors through copying and serialization instead of losing them during model encoding.
- SMC reuses the canonical prior dependency projection and typed score roles, preserving values consumed by conditional priors. It evaluates a prepared joint once per call and refuses unknown prior normalizers, subsampled evidence targets, and opaque joint overrides without typed score roles. Ordinary joint evaluation preserves its existing override behavior.
- CLI, REPL, language server, and notebook checks share one target-preflight diagnostic adapter and reuse checked evidence. Unchanged source-model preparation reuses its checked QIEC source; compiler-pure notebook declaration preludes share one analysis while retaining command boundaries and outputs.
- Edward2 uses constructor argument names for event ranks and broadcast shapes, including scalar or row-specific relaxed-categorical temperatures. Its numerical probe converts floating JSON one-hot indicators to the native integer sample dtype.
- `Independent(base, 0)` preserves base batch/event axes and per-batch raw masses and interval queries instead of rejecting the identity case or reducing unrelated batch axes.

- Checked Boolean and integer intermediates retain their carriers through backend planning. Stan places discrete deterministic bindings and their dependents in legal scopes and replays returned dependency closures in generated quantities.
- All renderer substitutions use the capture-avoiding DSL traversal with explicit affine-index and loop-axis policies. Boolean negation remains distinct from arithmetic negation across all eleven targets.

- ExGaussian and inverse Gaussian density, sampling, and complementary log tails share validated parameters and Gaussian numerical kernels. Endpoint-aware interval integration retains extreme tails and adjacent or subnormal interval widths, with native/reference and every-parameter derivative checks.
- Formula fitting, source generation, and prior inspection share one preparation path for subsets, trials, nonlinear graphs, and retained design evaluators. Response and trial adapters validate original integer arrays through one capacity policy before conversion.
- Complementary probability kernels and 8-, 16-, and 32-point quadrature tables are shared across numerical laws. Interval operations consume paired tails once per endpoint and retain the existing guarded local integrator.
- CI classifies changes from exact local event trees, avoiding GitHub's large-PR diff API limit. Shared constructor capability expectations cover structural and numerical matrices. Docstring checks report the audited scope and reject missing or empty check inputs.
- Canonical telescope metadata drives scope identities, static specialization, CLI diagnostics, and notebook declaration boundaries. Grouped object declarations are read through the parser; export validation reuses compiler assembly without recompiling declarations.
- All Gaussian group coefficients share immutable coordinate layouts. Matching lens complements retain those layouts across interleaved forwards; prediction and coefficient inspection no longer infer them from raw site names.
- Original count observations retain integer carriers and fail before floating conversion above exact arithmetic capacity. Fractional and nonfinite off-support observations are not truncated. Safe restriction scoring masks excluded values before native validation, and conditional truncation delegates to normalized measure restrictions.
- Discrete Weibull density and interval queries share a factored power-difference kernel and exact tails; reference cumulative ordinal scores use stable log probabilities and reject crossed cutpoints. Singleton interval queries retain original integer and floating precision.
- Checked builtin lifting broadcasts interval endpoints consistently. Constructor alternatives retain semantic parameter names in emitted Pyro; NumPyro one-hot helpers share categorical normalization and sampling. Provably total graph conditionals remain exportable while partial branches retain lazy semantics.
- Gallery density checks compare compiled and independent oracle values at a shared floating-point precision. The ZIP example uses a dense mass matrix and longer chains while retaining its convergence, effective-sample-size, divergence, and recovery assertions; CI gives this example a separate slow-test shard.
- Mixed generic and closed declarations remain usable together in the REPL, language server, and notebook kernel. Inferred extents are scoped to each declaration, preserving unrelated authored parameters.
- Core skew-normal scoring uses fixed quadrature constants without optional NumPy imports. Stable inverse links retain first and second derivatives at zero and avoid squareplus overflow and cancellation in extreme finite tails.
- Typed subprogram calls check argument stages and input types, preserve static scope, and evaluate nontrivial actuals once. Binding one entry retains generic callees for other applications.
- Plated conditional families read their per-row input width and sample each row at its own parameters. Matrix events retain their structured shape, and scalar Dirichlet concentrations expand to their checked simplex width without copying.
- Marginalization probes derive observation and index dtypes from the checked input contract. Independent density and derivative oracles exercise native and reference execution.
- Transpiler subtree grafting indexes outgoing edges once, avoiding repeated full-graph scans for large checked programs.
- Checked observations identify the execution axis when scoring independent datasets. Grouped marginals receive one run at a time and agree with separate closed-form mixture scores.
- Grouped likelihood parameters follow their lexical class and group dependencies, including nested mixtures and repeated observation index maps. Distinct class axes remain separate when their extents coincide with observation counts; nested reductions retain dependence on enclosing classes.
- Python scalar partial applications validate real and natural arguments before constructing a program; runtime tensor inputs use the ordinary checked data interface.
- Standalone static program factories retain source observation addresses, including when returning a runtime input. Nested applications retain capture-avoiding names.
- Integer source literals retain exact values through parsing, local bindings, pure calls, program specialization, and external IR. Runtime natural parameters remain distinct from static index extents; stage mismatches produce located checked errors.
- Binomial, beta-binomial, negative-binomial, and Poisson kernels use float64 count arithmetic with stable deviance, Stirling, and gamma-increment forms. Finite trials above `2**53` fail before conversion. Count sampling reports unrepresentable intensities or outputs instead of clipping or silently rounding them.
- Generalized Pareto has a checked family signature and native-only capability record. Its dtype-safe density, zero-shape limit, gradients, and sampling agree with independent oracles.
- Edward2 retains the normalized HalfStudentT law, including its nonnegative support. Stan retains positive, unit-interval, and finite-interval constraints when scalar family outputs become component vectors.
- The family fixture generator accounts for every live registration, preserves curated sources, and records explicit source limitations. REPL and language-server completion derive family names from the live registry.
- Truncated conditional families use deterministic interval normalizers instead of random mass estimates and retain the supported CDF derivatives. Normal tail sampling uses the log-space inverse CDF; independent coordinates preserve sample shapes. Coupled events require an explicit joint rectangle capability. Restriction no longer clips inverse draws or floors zero interval mass.
- Beta interval probabilities use shared stable log tails with concentration and endpoint derivatives. Native and reference short-interval integration share the existing fixed quadrature constants; private censoring kernels retain exact boundary atoms.
- Lexical observations score values from earlier bindings without introducing latent coordinates. Static guide discovery, weighted plates, and scanned execution preserve the same observation values and layouts.
- Zero-step variational fits retain initialization without running the objective or optimizer. Ordinary and canonical WebPPL programs share probability helpers that compile under WebPPL's continuation transformation.
- Hurdle and zero-inflated Poisson scoring reuse stable scalar kernels. Checked-reference integer observations reject fractional counts instead of truncating them. Explicit matrix event axes retain their intrinsic dimensions rather than using the flattened element count as the matrix width.
- Finite-trial mixture metadata separates mathematical integer constraints and parameter-dependent supports from host representation limits. Predictive tests cover every registered discrete family, and gallery density oracles use double precision for count scores.
- The SD-MCSE regression uses an independent NumPy moment calculation and the ESS of squared deviations, retaining the documented estimator across ArviZ versions.

- PyMC refuses a `MatrixNormal` site under a plate with an explained refusal, since its matrix normal scores one matrix. The MatrixNormal factor fixtures carry a sampled latent, so every rendering target is scored at several points, and a dynamic construction that names a row or column factor without its covariance is refused on every target. The Pyro matrix normal scores an observation in the promoted precision of the observation and its parameters.

## [0.64.2] - 2026-11-14

### Fixed

- **Editor adapters use current launch and parser contracts.** Zed includes a compiled language-server adapter and pins the current grammar through its supported manifest fields. CI compares the pinned parser and query bytes and builds the adapter. VS Code discovers project virtual environments by default, honors explicit commands, restarts on launch-setting changes, and attaches to unsaved QVR documents. Its declared minimum editor version matches the language-client dependency.
- **Notebook failures remain errors in silent execution.** Failed responses stop the cell and return structured error details. Blank lines within indented declarations remain intact, meta-commands delimit chunks, and completion and inspection retain command arguments and qualified names. The kernel no longer advertises an unbundled CodeMirror mode.
- **Tooling reports the installed package version.** The LSP and notebook metadata use the package version, and all three command-line entry points accept `--version`. Incremental LSP edits decode UTF-16 columns, outgoing ranges encode them, and closing a document clears its diagnostics.
- **Load-command completion includes its path argument.** The shared REPL completer resolves file prefixes after `:load`.

## [0.64.1] - 2026-11-14

### Fixed

- **Polymorphic calls reuse their instantiated computation graphs.** A bounded cache keys the complete declaration and static arguments, avoiding repeated substitution during recursive parsing and inference. Runtime arguments, environments, observations, and handler state remain fresh.
- **The slow CI tier runs across six shards.** Every slow test remains selected once, with serial execution within each shard and the existing 90-minute job limit.

## [0.64.0] - 2026-11-14

### Changed

- **Breaking: Finite functions and stochastic kernels no longer implement `ArrowLoop`.** `Function.loop_arr` and `Stochastic.loop_arr` are removed because diagonal contraction can leave their morphism classes. `VRel.loop_arr` retains finite diagonal contraction for weighted relations over a commutative semiring.

### Fixed

- **Nonlexical QIEC deduction computes a weighted chart to convergence.** Rule applications are no longer truncated at the number of axioms plus rules. Every item weight participates in convergence; constructor depth remains a side condition, and an exhausted execution budget raises an error. Repeated constructor growth, multiple premises, duplicate proofs, and learned weights agree with the agenda on the regression cases.
- **Repeated inference reuses immutable checked declarations.** Field validators compile annotation checks once, monomorphic handler definitions and prelude signatures are reused, and each program caches its checked run wrappers. Observations, handler state, parameter stores, and autograd graphs remain fresh for every invocation.
- **Empty kernel reductions respect their identities.** Sum, product, and log-sum-exp return zero, one, and negative infinity respectively; mean, minimum, and maximum continue to reject empty tensors.
- **Effect-lift documentation describes the emitted schemas.** Applicative, Monad, and Alternative instances emit fixed pure, forward apply, bind, and alternative shapes. Bare Functor and arrow instances emit no schemas; chart effect prefixes do not execute QIEC handlers.
- **The generated transpilation support page tracks current source locations.** Gallery comment changes no longer leave stale refusal diagnostics in the published page.

## [0.63.0] - 2026-11-14

### Changed

- **Breaking: Declaration options use parameter, posterior, and magmoid terminology.** Morphisms use `role=parameter`, posterior programs use `posterior_of=model`, and compositions use `level=magmoid`. The removed spellings are rejected. `qvr migrate --from v0.62.0` rewrites these header options while preserving comments, strings, user identifiers, latent-weight options, and event-axis options. Earlier migration hops remain pinned to their released parser snapshots.

## [0.62.0] - 2026-11-13

### Changed

- **Breaking: Agenda rules, results, and deduction systems use validated immutable models.** Updates use `with_` and retain live charts, gradients, parameter modules, encoders, and attached losses. Systems expose parameter modules through `modules`, structured-item metadata through `item_signature` and `item_encoder`, and loss registries through `losses` keyed by `name`. Parameter-name prefixes remain stable.
- **Breaking: Evaluated constructor data use validated immutable models.** Constructor metadata, scalars, tuples, and nested models compare structurally without recursion through child models. Live host payloads retain identity and gradients; construction and updates validate declared field types.
- **Breaking: Built-in handler state and trace records use validated models.** State cells and score or weight accumulators take a one-element `contents` list and expose its value through `value` or `total`. Trace collectors retain independent event lists; updates preserve live payload identities and tensor gradients. Constructors use keywords.
- **Breaking: Effect run contexts and installations use validated models.** Constructors use keywords, checked kernels and addresses compare by value, and live tensors, callbacks, and mutable run collections retain identity. Parameter handlers share the run's parameter store throughout execution.
- **Breaking: Runtime handlers use validated immutable models.** Definitions and operation-clause maps compare by value; executable callbacks retain identity. Renaming, installation factories, and continuation forks use validated updates while preserving independent mutable state and exact-once finalization.
- **Breaking: Evaluator attachments and continuations use immutable records.** Attachment tables remain mutable and retain their identities. Checked terms and addresses compare by value, while host values, callbacks, and handler lifecycles retain identity. Delimiters remain distinct for each host invocation, and constructors use keywords.
- **Breaking: QIEC execution and host-program records use immutable models.** Runtime configurations, trace events, collectors, distributions, and host-step records use keyword-only construction and validated `with_` updates. Configuration and distribution maps retain owned snapshots with live host values; collectors keep independent mutable event lists. Checked types, effect instances, and structural compilation metadata remain values.
- **Breaking: QIEC run results and handler manifests use immutable models.** Run results retain returned values and execution records by identity, including tensor gradients. Handler manifests retain an immutable snapshot of the checked definitions. Constructors are keyword-only, and `with_` validates replacement fields.
- **Breaking: QIEC family and primitive registries use immutable models.** Keyword-only constructors and `with_` validate recursive types, family parameter relationships, and target spellings. Target maps are immutable, and registry records compare their metadata by value.
- **Breaking: QIEC graph records use validated immutable models.** Kernel kinds, declarations, rows, terms, provenance, and module containers have keyword-only constructors and validated updates through `with_`. Recursive fields enforce their kernel types, and nominal references retain identifier-based equality inside larger graphs. The closed wire allowlist, field order, canonical bytes, and identifier derivation remain stable for an existing graph.
- **Breaking: Structured records are typed immutable models.** Completion candidates, highlight spans, migration inputs, grammar asset identities, grammar history reports, resolved distributions, QIEC diagnostics, resumption-use intervals, stable QIEC identifiers, structural operation functions, binder contexts, enriched weights, presheaves, deduction wildcards, host sampleables, reparameterization requests, latent-site descriptors, MCMC results, kernel states, loss records, execution traces, and distribution family specifications use didactic models with keyword-only construction, field validation, equality, hashing, and immutable updates through `with_`. Invalid model fields raise `didactic.ValidationError`. Identifiers retain their namespace equality, digest ordering, and wire representation; parsing malformed wire identifiers raises `ValueError`. Structural contexts retain live tensor identities and gradients, and operation records retain callable identities. Enriched weights and presheaves retain their live tensors, object sequences, mappings, and algebras by identity; presheaf mappings remain mutable. Sampleables retain declared and sampling morphisms by identity; site requests default to an empty preceding-site mapping. Kernel transitions return updated state records instead of mutating their input density or counters. Trace finalization uses immutable updates while retaining tensor gradients and mutable site mappings. Loss registries retain independent mutable entry lists. Distribution parameter specifications retain identity equality and live bijector references.

### Fixed

- **Guide registry tracing resolves its module independently of import order.** Constructing a guide from a program execution accepts either inference-first or effects-first imports, excludes observed sites from the latent registry, and preserves the caller's random stream.
- **Empty static substitutions reuse immutable computation graphs.** Monomorphic calls avoid rebuilding unchanged bodies, and identity substitution accepts deep graphs without recursive copying. Nonempty substitutions retain their capture-avoiding rewrites.
- **QVR lowering generates deterministic local names.** Repeated lowering with the same source, module name, and file path produces identical QIEC wire bytes. Generated locals avoid authored names throughout the module, including later bindings.
- **Simulation-based calibration preserves accelerator random states.** Prior simulations and fitting callbacks use locally seeded CPU and available-device generators within scopes that restore every modified state on success or failure. Callback draws remain reproducible from the calibration seed.
- **Seeded formula fits preserve the caller's random stream.** Compilation and inference run within an isolated CPU random state, restored on success or failure. The explicit fit seed also initializes the MCMC driver's chain streams.

## [0.61.0] - 2026-11-13

### Added

- **Coproduct feedback uses finite Kleene closure.** `KleeneStarTrace` sums all paths through Boolean, Counting, Markov, log-probability, or max-plus feedback, with explicit carrier and object validation. Divergent feedback raises `DivergentClosureError`. The trace is partial, including definedness conditions for nested feedback.
- **Support maps preserve the declared algebra operations.** `SupportMap(source)` maps positive entries to Boolean truth for Boolean, ProductFuzzy, Gödel, Probability, Counting, and Markov carriers, with explicit carrier validation and homomorphism tests.

### Fixed

- **Empty semiring joins return their additive identities.** Boolean, Gödel, log-probability, and max-plus reductions and matrix compositions through the empty object preserve shape, dtype, and zero input gradients. Empty Boolean and Gödel meets return the lattice top.
- **Coproduct coherence and closure preserve matrix semantics.** Left and right unitors use the algebra's zero and flatten multidimensional objects. Yanking verification evaluates coproduct traces. Log-probability Kleene closure uses state elimination in log space, retaining tiny nonzero paths and their gradients without exponentiating the input matrix.
- **Bijector checks use reproducible draws and sufficient inverse precision.** Affine–sigmoid round trips use float64 with fixed tail cases and unchanged tolerances. A scalar derivative checks the chain rule, while float32 coverage checks the inverse of the represented probability.
- **CI retains test timings after failures.** Completed tests contribute scheduling durations even when another shard fails or times out. Slow shards have a 90-minute budget for the full sampling and recovery workloads.
- **The IRT gallery allocates more posterior sampling.** Four chains each retain 4,000 draws after 1,000 warmup iterations. Rank-normalized split R-hat, bulk and tail effective sample size, divergence, and parameter-recovery requirements remain fixed.
- **LDA backend comparisons use a double-precision reference.** The reference retains the fixed six-point corpus and comparison tolerance while evaluating its grouped token likelihood and Dirichlet priors in float64. An independent scalar calculation checks the joint and rejects a document-level topic mixture.
- **Stan probe images require a successful compiler installation.** The image build checks the installer result and pins the CmdStan release, so an installation failure cannot produce a tagged image without a compiler.
- **The IRT gallery checks sampling precision before parameter recovery.** Its NUTS example uses four chains and checks rank-normalized split R-hat, bulk and tail effective sample sizes, and divergences before applying the stated ability, difficulty, and response-probability recovery bounds.
- **CI checks the current gallery models and numerical precision.** Probe offsets account for folded densities and scored factors, mutation controls exercise live backend cells, and IRT export permutations retain the response extent. Edward2 log-density reductions use float64 accumulators. The cancellation-sensitive Kumaraswamy reference is evaluated independently at every point with unchanged comparison bounds. HMC moment checks use the effective sample size of the statistic being estimated.
- **The Beta and negative-binomial gallery examples preserve parameter precision.** Beta evaluates its complementary concentration through `sigmoid(-eta)`. NB2 runs in float64 so its documented prior-recording draws retain probabilities below one. Both retain their statistical models, export parameterizations, and recovery tolerances.
- **The ZIP gallery checks posterior sampling precision.** Its NUTS example uses four independently seeded chains, checks rank-normalized split R-hat and bulk and tail effective sample sizes, and retains the stated parameter-recovery and SVI-agreement tolerances.

## [0.60.1] - 2026-11-13

### Fixed

- **The inflated Beta reference family preserves impossible branches.** Zero mixture weights score as negative infinity, invalid mean and precision parameters are refused before either branch is evaluated, and the semantic registry records the mean's open unit interval.
- **The hurdle Poisson includes its zero-rate limit.** Its positive component becomes the point mass at one at rate zero. Tiny positive rates retain their normalized density, mean, and finite limiting gradients. Sampling uses a conditioned first arrival rather than rejection of zero counts, on both the compiled runtime and reference machine.
- **Marginalized priors retain exact atom weights.** Bernoulli and categorical marginalization preserve zero and arbitrarily small probabilities. Grouped and ungrouped categorical priors normalize nonnegative weights, so rescaling those weights does not change the density.
- **Invalid inline parameters raise instead of selecting a boundary distribution.** Negative rates, trial counts, and probabilities outside the unit interval are refused by generic and hand-written family builders. Valid closed endpoints remain available. MCMC rejects invalid proposals while preserving strict initial validation and unrelated errors.

## [0.60.0] - 2026-11-13

### Changed

- **Breaking: Inline parameter domain maps are callables, not bijectors.** `INLINE_CLAMP_TO_BIJECTOR` is `INLINE_CLAMPS` in `continuous.param_transforms`; `resolve_inline_clamp` and `closed_interval_clamp` return tensor callables without an inverse or Jacobian interface. `ParamSpec.inline_clamp` remains callable. The registered raw `exp` transform is the exponential bijector without a floor, so its inverse and Jacobian agree with its forward map.
- **The example gallery implements the models it names.** The regression pages (Bayesian linear, Beta, Gamma with a log link, horseshoe over a dense design, logistic-noise, HalfStudentT hierarchical, NB2 negative binomial, zero-inflated Poisson with a structural-zero regression, Kumaraswamy, Beta-Binomial, LKJ, 2PL IRT, and right-censored Weibull survival) simulate from their own program, check the compiled joint against a hand-written `torch.distributions` density, and assert recovery of the generating parameters by SVI and NUTS within tolerances stated on the page. Factor analysis has free uniquenesses and PPCA is checked against its principal-subspace solution; the mixture infers its weights, locations, and scales; the VAE is fitted with an amortized encoder guide and compared with PPCA and with an exact linear-Gaussian likelihood; the BNN declares its weights as sample sites; PMF is written in source and evaluated on held-out ratings; tensor contraction checks score recovery and its einsum wiring; tree-categorical is a tree-structured Categorical likelihood with per-verb effects; parametric pooling is Rubin's parallel-experiments model; AR(1) scores the exact stationary likelihood; and the change-point model marginalizes a discrete change point exactly.
- **The weighted-deduction pages are sound fragments of their logics and fit real models.** The CCG and custom-rules grammars need each of their combinators; the Lambek, multimodal, and quantifier-scope grammars derive only theorems of their calculi, and the multimodal and scope grammars score the same goal weight on the agenda and the checked search; the weighted multiple context-free grammar derives Swiss German cross-serial clusters with genuinely discontinuous rank-2 items; the pages describe a learnable rule weight as keyed by its category bindings. The Montague NLI page describes its scores as computed, and the lexical-uncertainty RSA example is attributed to and tested against Bergen, Levy, and Goodman's recursion.
- **The sequence and state-space pages state their models exactly and check them against independent oracles.** The vanilla, GRU, and LSTM language models are learned functions threaded by `scan` and fitted by maximum likelihood on a rule checked on held-out runs; the stacked and bidirectional RNNs carry Normal priors on their weights; each is checked against a hand-written float64 recurrence on the compiled runtime and the reference machine. The Transformer page is one pre-LN block of causal self-attention, checked by hand, for causality, and on a task that needs attention. The sequence-to-sequence page is an encoder-decoder Transformer over fixed windows with Bayesian weights. The HMM is a marginalized chain checked against path enumeration and fitted by maximum likelihood; the linear-Gaussian state-space model's posterior is checked against the Rauch-Tung-Striebel smoother, and the continuous state-space model's posterior mode against the same smoother; the deep Markov and stochastic-volatility pages check their joint densities. The PCFG normalizes each left-hand side and is fitted by maximum likelihood against a hand-written CKY oracle. The VAE trains through `AmortizedGuide`, and the BNN page adds the same network declared with latent network weights. Each page states the checks that failed at their fixed tolerances: the GRU and stacked RNN power margins, the first Transformer fit design, the stochastic-volatility recovery, and the deep Markov and continuous state-space variational checks.
- **The 2PL IRT and zero-inflated Poisson pages score on the logit scale, and the LDA page is per-token LDA.** The IRT responses are `Bernoulli(logits=...)` and the ZIP gate is `Bernoulli(logits=...)`, so a saturated predictor keeps its precision; BUGS, which has no Bernoulli given by its logits, refuses the IRT program by name. The LDA page gives every token its own topic through a gathered prior, `theta[doc_idx]`, checks the joint against a per-token mixture on both execution paths, and separates it from a document-level mixture; its maximum-likelihood fit failed its held-out check and the page says so.
- **Renamed gallery pages.** The case study is `examples/bayesian-semantics-case-study.md` (titled Bayesian Semantics Case Study) and the multiple context-free grammar example is `examples/wmcfg.md` with source `docs/examples/source/wmcfg.qvr` and deduction `WMCFG`.

### Fixed

- **The funnel benchmark measures its Gaussian conditional.** With nine observations fixed at zero, the reference mean is -40.5 and variance is 9. The report compares recovery against that conditional at fixed computation budgets, and the generator retains the model definitions, references and interpretation used by the documentation.

- **MCMC rejects proposals with invalid inline parameters.** A positive parameter that underflows to zero at a proposed position gives log density `-inf`, so the trajectory is rejected. Initial validation stays strict, and unrelated scoring errors propagate.

- **Truncated Normal densities and samples preserve tail mass.** Inline and conditional families and restricted Normal measures share log-space interval normalization and inverse-CDF sampling. Tail intervals retain their declared support and per-batch bounds, and tiny valid scales retain finite density and pathwise gradients.

- **Inflated Beta densities preserve exact mixture weights and interior parameters.** Impossible boundary atoms have log probability `-inf`; valid tiny means, precisions and observations are scored without floors. The Beta mean must be strictly between zero and one, observations outside the support are rejected, and sampling broadcasts all parameter batches.

- **Inline family parameters retain valid small values and their gradients.** Hand-written and generic family constructors preserve positive scales, rates, concentrations, and degrees of freedom below `1e-7`, and probabilities arbitrarily close to an admitted boundary. A nonpositive value for a strictly positive parameter raises instead of selecting a different distribution. Closed boundaries declared through `ParamSpec.inline_bounds` remain available. The conditioned Neal funnel has the stated Normal density and derivative below its narrow scale.

## [0.59.0] - 2026-11-12

### Changed

- **An embedding takes no initializer.** `morphism e : Word -> Vec [role=embed] ~ Family(...)` is refused on compile and by every target, since an embedding is a Normal kernel at each element's learned centre; the initializer had been ignored on compile and read as the draw's family by the targets.
- **A `marginalize` head refuses a continuous Bernoulli.** `marginalize z <- ContinuousBernoulli(...)` and `marginalize z <- RelaxedBernoulli(...)` raise a `CompileError` saying the family has no finite support to sum over. Both families are densities on the whole unit interval, so a latent drawn from one has no atoms at 0 and 1, and its marginal is an integral; the block had summed itself over 0 and 1 under a discrete Bernoulli's weights, a different model from the one the program samples. A two-point gate is written `marginalize z <- Bernoulli(probs=p)` (or `logits=`), its value read as a number with `real(z)`.
- **A grouped `marginalize` with a per-group prior scores one class per group.** `marginalize c : K <- Categorical(probs=pi) [over=G]` with observations `[via=idx]` and a prior `pi` with one row per group scores every row `idx` sends to group `g` under one class drawn from `pi[g]`, `sum_g log sum_k pi[g, k] prod_{n: idx(n) = g} p(y_n | k)`, on the compiled runtime, Stan and every Python-family and Julia target, as the reference machine and the semantics of grouped marginalization have it. These had given each row its own class drawn from its group's row, which differs whenever `idx` sends several rows to one group. A per-row class is written as a block over the rows, `marginalize c : K <- Categorical(probs=pi_row) [over=Row]` with `let pi_row = pi[idx]`.

### Fixed

- **Every transpile refusal explains itself.** Refusals raised while resolving a program's steps (a consumed network, latent network weights, a learned function, a duplicate or cyclic morphism, a `chain:` link) render as one explanation each, where five kinds on the support page read "no explanation registered yet". A refusal kind with no registered explanation raises `UnregisteredRefusalKind` instead of reaching a user, and the refusal tests enumerate every kind-carrying raise site in the package.
- **Counting families are scored at the boundaries of their parameters as the point masses they are.** A `Bernoulli`, `Binomial` or `NegativeBinomial` success probability of zero (or one, for the first two), a `Binomial`, `NegativeBinomial` or `BetaBinomial` `total_count` of zero, and a `ZeroInflatedPoisson` or `HurdlePoisson` `zero_prob` of zero or one are scored where they stand on both execution paths: a count those parameters put no mass on has log probability `-inf`, where the compiled runtime had scored it through a clamp near `-16` (or `-710` for the zero-inflated Poisson) and the reference machine had raised for several of them. A mixture with a zero weight drops that component exactly, and a point mass scores in its value's precision. Densities and gradients at interior parameters are unchanged.
- **A per-row gate under a shared prior renders on every target.** Stan indexes each observation's accumulator by the observation's own loop, where it had used the gate's loop out of its scope; WebPPL reads a scope `let` that is one number at each atom as that number, where it had read it per row and scored `NaN`; and every target decides `real(z)` of a Bernoulli latent at each atom, where the Python-family and Julia targets had been handed a numeric condition.
- **A seeded sampler records its latents from its own stream.** `MCMC.run`, `MCMC.resume`, `SMC.run` and a `GibbsKernel` without an update draw the run they read the latent sites from on a stream derived from the seed, so a seeded run no longer fails or succeeds according to the global RNG, and the global RNG is left as it was.
- **An amortized guide scores a subsampled plate at the subset's rows.** Under a `subsample` block `AmortizedGuide` scores a plate site at the subset's rows times the plate's size over the subset's, as the model does, so a minibatched ELBO with an amortized guide is unbiased; it had refused the plate.
- **A draw from a latent morphism follows its declared prior on the compiled runtime.** `sample v <- W` with `morphism W : A -> B [role=latent] ~ Normal(loc=0.5, scale=2.0)` draws and scores `v` under `Normal(0.5, 2)`, as the reference machine and every target do, where the compiled runtime had read the morphism as its learned table and could not score the draw.
- **`DiscreteAsContinuous` samples and scores one distribution.** Both use the wrapped matrix's rows normalized to sum to one, where scoring had read the raw entries; a row with a negative entry or a zero sum is refused.
- **A grouped `marginalize` reads one run's data with its run axis.** An observation given as `(1, N)` for one row of input is scored as the same `(N,)` data, where it had raised a broadcast error; data for several runs are refused, since a grouped block scores one run at a time.
- **A `via` map is bounded by the groups it maps into.** Stan and the other targets declare a grouped `marginalize`'s index map with range `0 .. |G| - 1`, where it had been bounded by the number of observation rows.

## [0.58.0] - 2026-11-12

### Changed

- **Breaking: Only algebras that satisfy the semiring laws claim associative composition.** `Algebra` no longer subclasses `Semigroupoid`. The new `Semiring` class (an `Algebra` and a `Semigroupoid`) holds the algebras whose operations form a commutative semiring, so that composition is associative and unital: `BOOLEAN`, `GODEL`, `TROPICAL`, `MAX_PLUS`, `LOG_PROB`, `REAL`, `COUNTING`, `MARKOV`, `BOOLEAN_DUAL` and `DUAL_GODEL`. `IdempotentSemiring` marks those whose join is idempotent (all but `LOG_PROB`, `REAL`, `COUNTING` and `MARKOV`), and `BOOLEAN.dual()` and `GODEL.dual()` return a `DualIdempotentSemiring`. `PRODUCT_FUZZY`, `LUKASIEWICZ`, `PROBABILITY`, `REICHENBACH` and `DUAL_LUKASIEWICZ` fail distributivity: they remain `Algebra` instances, compose with identities, and are no longer `Semigroupoid` instances, so `composition product_fuzzy [level=semigroupoid]` is a level mismatch. `material_implication()` returns a `CustomMagmoid`, since its composition is not associative; declare it with `[level=bilinear_form]`.
- **Breaking: `BilinearForm` is renamed `Magmoid`.** A rule at this level is declared to satisfy no composition law, which is a magmoid, not a bilinear form. `CustomBilinearForm` is `CustomMagmoid` and `bilinear_form` is `magmoid`. The DSL level keyword `bilinear_form` is unchanged and selects a `Magmoid`.
- **Breaking: `LukasiewiczAlgebra` is renamed `StandardMVAlgebra` and `ProbabilityAlgebra` is renamed `BoundedSumProductAlgebra`.** The first computes the standard MV-algebra on `[0, 1]` (bounded sum, strong negation, Łukasiewicz t-norm), while a Łukasiewicz algebra is Moisil's different structure; the second computes the product t-norm with the bounded sum, which is neither a probability algebra (a measure algebra) nor a semiring. The singletons `LUKASIEWICZ` and `PROBABILITY`, their `name` values, and the DSL algebra names `lukasiewicz` and `probability` are unchanged.
- **Breaking: `FuzzyPowersetMonad` takes an `IdempotentSemiring` and has no default algebra.** Its Kleisli category is the category of `V`-relations, which is a category only when `V` is a semiring; the fuzzy powerset reading further needs an idempotent join. `FuzzyPowersetMonad(BOOLEAN)` is the powerset monad and `FuzzyPowersetMonad(GODEL)` the Gödel fuzzy powerset monad. `PRODUCT_FUZZY`, the old default, is refused with a `TypeError`, since its Kleisli composition depends on bracketing, and `kleisli_compose` refuses a morphism over another algebra.
- **Breaking: `CofreeComonad(store, algebra)` takes a `Semiring` and has no default algebra.** It is documented as the product (environment) comonad `A × S`, the cofree comonad on the constant functor at `S`, and no longer as the store comonad. `Comonad.base_of` recovers `A` from `W(A)` and raises when the object is not of that form.
- **Breaking: Monad algebras use the `Monad` typeclass, and observed algebras check their laws.** `FreeAlgebra`, `Algebra.verify_unit_law`, `Algebra.verify_associativity` and `EilenbergMooreCategory.is_homomorphism` use `fmap_obj`, `fmap`, `pure` and `join`, so they apply to every monad instance. `ObservedAlgebra` and `ObservedCoalgebra` take a required `algebra` and raise `ValueError` when the structure map fails the unit (counit) law or associativity (coassociativity).
- **Breaking: `Alternative_` is the powerset monad over `BOOLEAN`.** Its morphisms are Boolean relations, so its Kleisli composition (the composition of Rel) is associative, where noisy-OR composition under `PRODUCT_FUZZY` was not.
- **Breaking: The function-space monad instances act on functions only.** `State`, `Reader`, `Continuation` and `Writer` raise `ValueError` from `fmap` and `lift_a2` when a morphism is not a function, where a row without a unit entry was silently read as mapping to index 0. `GiryMonad.kleisli_compose` raises `ValueError` for a morphism that is not over `MARKOV`.
- **Breaking: `ArrowMonad` is the monad its arrow determines.** `ArrowMonad(Function())` is the identity monad and `ArrowMonad(Kleisli(m))` is `m` (`a(1, A) ≅ m(A)`), so `fmap_obj`, `pure`, `fmap` and `join` agree in their types; any other arrow raises `TypeError`, since the arrow interface does not expose its hom objects. `FreeMonad.fmap` raises `ValueError` for a morphism that is not a partial function.
- **Breaking: `left_kan` and `right_kan` require an `IdempotentSemiring`.** Along a function between finite sets, the Kan extensions are the pointwise join and meet of a complete lattice, so the functions refuse an algebra whose join is not a lattice join (`PRODUCT_FUZZY`, `LOG_PROB`, ...) with a `TypeError`, use the morphism's own algebra by default, and fill an empty fibre with the top element for `right_kan` (`IdempotentSemiring.top`, `+∞` for `MAX_PLUS`) where it had used the unit. Both satisfy `Lan_p ⊣ p* ⊣ Ran_p`.
- **Breaking: The enriched constructions require a complete lattice.** `coend`, `end`, `Profunctor`, `Presheaf`, `yoneda_lemma`, `yoneda_density`, `representable_profunctor`, `corepresentable_profunctor`, `Weight`, `weighted_limit_morphisms`, `weighted_colimit_morphisms`, `representable_weight`, `terminal_weight`, `day_convolution`, `day_unit` and `day_convolution_profunctors` take a required `IdempotentSemiring` algebra (no `PRODUCT_FUZZY` default) and raise `TypeError` otherwise; `day_convolution` takes `algebra` before `product_table`. Internal homs are `IdempotentSemiring.residuum` (Boolean and Gödel implication, truncated subtraction for `TROPICAL`, subtraction for `MAX_PLUS`), and empty meets are `IdempotentSemiring.top`. `Profunctor.compose` refuses a profunctor over another algebra.
- **Breaking: `verify_yoneda_fully_faithful` is renamed `verify_yoneda_preserves_composition`**, which is the one equation it checks.
- **Breaking: `CartesianMonoidal` is renamed `CartesianProductMonoidal` and `CartesianTrace` is renamed `CompactClosedTrace`; `IterativeTrace` is removed.** On V-matrices the cartesian product of sets is a symmetric tensor product, not a categorical product, and the trace `⋁_u f((a, u), (b, u))` is the canonical trace of a compact closed category. `IterativeTrace` recomputed that same trace on every pass without reading its previous iterate. `CompactClosedTrace`, `TracedMonoidal`, `trace` and `partial_trace` require a `Semiring` algebra (the morphism's own by default for the functions) and raise `TypeError` otherwise; `partial_trace` compares feedback components by equality rather than by shape.
- **Breaking: Entrywise maps between algebras are `CarrierMap`s, and `AlgebraHomomorphism` is the subclass that preserves the operations.** The base class formerly named `AlgebraHomomorphism` is `CarrierMap`, an entrywise map that promises no law; `AlgebraHomomorphism` is now its subclass for maps that preserve the tensor, the join, the unit and the zero, so that change of base along them commutes with composition. `IdentityHom`, `Embedding` and `CountingToReal` are homomorphisms; `Expectation`, `LogProb`, `MaxPlus`, `Threshold`, `MaterialImplication`, `ProbabilityClamp`, `CountingFromReal` and `ProbabilityToReal` are carrier maps only. `HOMOMORPHISM_REGISTRY` is `CARRIER_MAP_REGISTRY`, `lookup_homomorphism` is `lookup_carrier_map`, `LOG_PROB_HOM` is `LOG_PROB_MAP` and `MAX_PLUS_HOM` is `MAX_PLUS_MAP`; `Morphism.change_base` accepts any `CarrierMap` or `MorphismTransformation`, as before.
- **Breaking: `FreeMonoidFunctor.map_morphism` requires a morphism over a `Semiring`.** It is a functor on V-matrices only when composition is associative and distributive; a morphism over `PRODUCT_FUZZY` raises `TypeError`. Its docstring states that it has no monad structure.
- **Breaking: `Lens.put` is the lens update, `Adapter` checks its isomorphism, and `compose_optics` returns a `ComposedOptic`.** `Lens.put()` is the function `S × A → S` that replaces the focus, satisfying GetPut, PutGet and PutPut with `Lens.forward`; `Lens.backward` is documented as the converse of the projection. `Adapter` raises `ValueError` unless its two morphisms are mutually inverse (it takes an `atol`), and the composite of two optics is a `ComposedOptic`, not an `Adapter`.
- **Breaking: A map from observation rows to groups is an index map, not a fibration.** The QIEC parameter role `"fibration"` is `"index_map"`, the program-step fields `fibration_var` and `fibration_axes` are `index_map_var` and `index_map_axes`, the transpile diagnostic codes `qiec:fibration:<name>` and `marginalize:grouped-fibration` are `qiec:index_map:<name>` and `marginalize:grouped-index-map`, and diagnostics, help text and messages say "index map". The QVR `via` syntax is unchanged.
- **Breaking: `Expectation` is renamed `MarkovToProductFuzzy` and `MaterialImplication` is renamed `ProductFuzzyToGodel`** (with `EXPECTATION` as `MARKOV_TO_PRODUCT_FUZZY` and `MATERIAL_IMPLICATION` as `PRODUCT_FUZZY_TO_GODEL`). Each clamps entries to `[0, 1]`; neither computes an expectation or an implication. The DSL names `expectation` and `material_implication` still select these maps.
- **Breaking: Currying is the bijection `Hom(X × Y, Z) ≅ Hom(X, [Y, Z])`.** `CurriedMorphism` (`f.curry_right`, `f.curry_left`) of `f : X × Y → Z` has codomain `Y × Z` (or `X × Z`), the internal hom of V-matrices, and its tensor is re-indexed to match, where it declared codomain `Z` while returning `f`'s tensor unchanged (and, for `curry_left`, with the axes in the wrong order). The new `UncurriedMorphism` inverts it.

### Removed

- **Breaking: `DiagonalComonad` is removed.** `W(A) = A × A` with the first projection and the diagonal fails the right counit law, and no comultiplication that copies `A` is natural for non-deterministic relations. The product comonad, which copies only an environment, is `CofreeComonad`.
- **Breaking: The bounded free-monoid monads, their distributive law and the free-forgetful adjunction are removed.** `FreeMonoidMonad`, `ListMonad`, `FreeMonoidPowersetLaw`, `FreeForgetfulAdjunction` and `ForgetfulFunctor` had no unit or multiplication at `T(A)`, and no bounded multiplication can be associative: a word of `max_length` empty words concatenates to a word longer than the bound. A left adjoint to the identity functor is isomorphic to the identity, so `A ↦ A*` with an identity forgetful functor is not an adjunction. The `FreeMonoidFunctor` endofunctor, the `FreeMonoid` object, and the `Adjunction` and `DistributiveLaw` interfaces remain.
- **Breaking: The monad transformers are removed.** `StateT`, `ReaderT`, `MaybeT`, `ContT` and `WriterT` were registered as `MonadTrans` but took no inner monad, computed the wrong object (`ContT(ρ)` sent every `A` to `ρ`) and raised `NotImplementedError` from `lift`. The `MonadTrans` interface remains.
- **Breaking: `weighted_limit`, `weighted_colimit` and `Diagram` are removed.** They returned tensor products of scaled identity tensors, which are not weighted (co)limits; the weighted (co)limits of parallel morphisms remain as `weighted_limit_morphisms` and `weighted_colimit_morphisms`, characterized by their universal properties.
- **Breaking: `FuzzyToBool` is removed.** Thresholding `[0, 1]` at an interior point is not lax monoidal, so it is not a change of base, and it is not right adjoint to `BoolToFuzzy`; the same entrywise map is the carrier map `Threshold`.

### Fixed

- **Building a semigroupoid leaves the global random stream alone.** `CustomSemigroupoid` and `semigroupoid()` draw their associativity sample from a local generator, where they had reset the global seed to 0.
- **Tracing several feedback wires at once reduces each diagonal.** `partial_trace` and `coend`/`end` over more than one dimension pair re-index the remaining pairs after each reduction (`quivers.core.tensor_ops.diagonal_reduce`), where the later pairs pointed at shifted axes; `partial_trace` over a semiring such as `REAL` no longer routes through the lattice-only `coend`.
- **The residuum is the internal hom of each lattice.** `weighted_limit_morphisms` and `yoneda_lemma` use `IdempotentSemiring.residuum`, where an approximation `¬(w ⊗ ¬x)` gave wrong values for `GODEL` (`[0.5, 0.25]` came out as `1` rather than `0.25`). `day_convolution` matches the monoidal product to an object by equality, not by tensor shape, and raises `ValueError` when the objects are not closed under the product.
- **API docstrings state the mathematics correctly.** `quivers.stochastic.semiring` describes the log semiring on `[-∞, ∞)` as a non-idempotent semiring rather than a lattice or quantale; `quivers.core.objects` lists its six set-object variants and documents `SetObject` as an object type and `FreeResiduated` as a finite set of Lambek-calculus formulas; `quivers.continuous.programs` shows the current `sample x <- f` syntax.
- **`transformer_encoder` is a transformer encoder.** The element embeddings, with sinusoidal position encodings added, pass through multi-head self-attention layers (`torch.nn.TransformerEncoder`, post-norm, GELU feed-forward of width `4 * dim`) and are mean-pooled; the factory takes `heads` (default 4, dividing `dim`) and `layers` (default 1). It had been a head/tail MLP fold with no attention.
- **`Writer.join` exists at every object, and `Writer` checks its monoid.** The multiplication is reshaped to the carrier's shape, so `join` at `Writer(A)` (needed for associativity) no longer raises a shape error, and an operation that is not associative or whose `unit_index` is not a two-sided unit raises `ValueError` when used.
- **The dual algebras compose matrices.** `DualAlgebra.compose`, and so composition under `REICHENBACH`, `BOOLEAN_DUAL`, `DUAL_LUKASIEWICZ` and `DUAL_GODEL`, broadcasts its operands, where it raised a stack-size error for every pair of matrices.
- **The noisy-OR join treats zero as zero.** `ProductFuzzyAlgebra.join`, `ProductFuzzyAlgebra.compose` and `noisy_or_contract` keep terms below `1 - EPS` but no longer raise zeros to `EPS`, so a reduction of zeros is exactly zero and the identity tensor is an identity for composition at every object size, where `n` zero terms had added about `n * 1e-7`.

## [0.57.0] - 2026-11-12

### Changed

- **A finite set declared by its size is a new object.** `object B : FinSet 3` and `object C : FinSet 3` declare two distinct objects, named `B` and `C`, as `FinSet(name=..., cardinality=...)` does in Python, so a morphism into `B` no longer composes with one out of `C`; the compiler had built both as one anonymous `FinSet` of size 3. An alias (`object B2 : B`) is the object it names.
- **`MCMC(init_strategy="prior")` draws from the prior; the old behavior is `"jitter"`, the default.** `"prior"` runs the model forward with its observed sites held at their values and maps each latent's draw into the unconstrained space; `"jitter"` draws `0.1 * N(0, I)` in the unconstrained space, which `"prior"` had done. `LatentRegistry.trace_draw(run)` reads one draw per latent site out of a trace.
- **`quivers.giry` is removed.** Import `GiryMonad` and `FinStoch` from `quivers.stochastic.giry` or `quivers`.
- **`ChartView.derivations(item)` returns the rule applications that derive the item.** Each is a rule name and its antecedent items in premise order, the item's incoming hyperedges in the derivation hypergraph; it had returned every item in the chart. `AgendaResult.applications` lists every rule application of a run.
- **The stdlib `Lambek` system is `AB`.** It has forward and backward application only, which is the AB (Ajdukiewicz-Bar-Hillel) categorial grammar, not the Lambek calculus; `STDLIB_DEDUCTIONS` lists it as `"AB"`.
- **`fit` takes the SVI step count as `num_steps`.** `fit(..., method="svi", num_steps=N)` runs `N` optimization steps (1000 by default) at the Adam rate `learning_rate` (0.01 by default); `num_warmup`, `num_samples`, and `num_chains` count MCMC iterations only (500, 1000, and 4 by default). Passing an MCMC count with `method="svi"`, or `num_steps` with NUTS or HMC, raises a `ValueError`, where `num_samples` had been read as the SVI step count.
- **`UnarySpanDeduction` takes no `iterations` argument.** It closes each chart cell under its unary rules by their Kleene star, which has no round count; `UnarySpanDeduction.closure` returns the star and `UnarySpanDeduction.rule_matrix` the rule matrix.
- **A schema-backed `parser(...)` whose unary rules cycle has no reference-machine entry point.** The reference machine enumerates derivation trees, which a unary cycle makes unbounded; the module records the gap and the compiled parser still scores sentences.

### Fixed

- **Every fix a compile diagnostic suggests parses.** The `identity` diagnostic under a semigroupoid suggests `composition product_fuzzy [level=algebra]` (it had suggested `algebra X`, which does not parse); a sort without a dim suggests `Term : object [dim=64]`; a grouped marginalize suggests complete `marginalize ... [over=G]` and `observe ... [via=idx]` steps; an observed morphism without an initializer suggests a complete declaration written in QVR; a draw from a learned function suggests `let v = f(x)`.
- **`AttentionSource` reads a single feature vector as a sequence of length one.** A `(domain_dim,)` input is scored as one position, as a `(batch, domain_dim)` input is one position per row, where it had been split into `domain_dim` positions of width one and refused by the attention layer. A loss `on=rule(...)` that does not name both the rule and its deduction is refused with the accepted form `on=rule(RULE, DEDUCTION)`.
- **The stdlib `CCG` and `AB` systems recognize sentences.** Their items are spans `("span", i, j, category)` and their rules combine adjacent spans, so `NP (S\NP)/NP NP` derives `S` over the whole input; they had combined bare categories wherever they stood, and their goal tested span items their rules never produced. `CCG` has forward and backward harmonic composition, as documented.
- **A posterior block's parameters have the types of the latents it consumes.** In `program post(z) : Item -> R [effects=[Pure], over=scored]`, `z` has the type of the latent `z` that `scored` samples (a real for a real draw, a real vector for a vector draw), so `exp(z)` or `softmax(raw)` checks without an annotation, where an unannotated parameter had been typed by the block's domain factor (an index for a finite domain). A parameter that names no latent of the consumed model is refused at its declaration.
- **Drawing from a structural decoder or encoder in a program is a located compile error.** `sample t <- Dec(h)`, `observe t <- Dec(h)`, and `sample t <- Enc(h)` raise a `CompileError` at the step, saying that a decoder's values are terms of its signature (score them with `Dec.log_prob` in a loss) and that an encoder is a deterministic map, where they had raised a bare `AttributeError`.
- **Chart parsers count each chain of unary rules once.** `InsideAlgorithm` (`chart_fold(..., unary=...)`) and `ChartParser` (`parser`, `ccg`, `lambek`) close each chart cell under the unary rules by the Kleene star `U* = I ⊕ U ⊕ U² ⊕ ...` of the rule matrix (for probabilities `(I - U)⁻¹`, Stolcke 1995), where they had iterated `cell ⊕ cell·U` a fixed number of times and computed `cell·(I + U)^k`: one rule `A -> B` of probability 1/2 under `A` now gives 1/2 where it gave 4. The star is computed in `LogProb`, `Counting`, `Viterbi`, and `Boolean`. A closure whose series diverges (a unary cycle of probability at least one, or of positive log weight under `Viterbi`) raises a `ValueError` instead of returning a truncated sum. The reference machine's elaboration of a schema-backed parser emits each unary rule once, where it had emitted three copies to match the old chart, and gives each derivation enough fuel to reach every tree.
- **The deduction agenda counts each derivation once when one item fills several premises of a rule.** A rule `NP, NP |- S` over a single `NP` of weight `w` gives `S` the weight `w ⊗ w` (log 1 = 0 under `LogProb` for `w = 0`, one derivation under `Counting`), where every agenda had fired it once per premise position and doubled the weight. A later contribution to such an item reads the item's old weight at an earlier premise position it fills, following the weighted agenda algorithm of Eisner, Goldlust, and Smith (2005), so every item's chart weight is the semiring sum over its derivation trees under every agenda discipline. A rule-attached loss (`on=rule(R, D)`) and the `run_agenda` `rule_callback` fire once per rule application (a rule with one tuple of antecedent items) after the chart reaches its fixed point, with the antecedents' final weights. A rule's `weight_fn` is required to distribute over the semiring sum in each premise weight.

## [0.56.0] - 2026-11-12

### Added

- **`Bernoulli(logits=...)` on Gen, WebPPL, JAGS, and Church.** Each target scores a Bernoulli given by its log-odds `l` from the log-odds themselves, `log p(1) = log sigmoid(l)` and `log p(0) = log sigmoid(-l)` in the form `min(v, 0) - log1p(exp(-|v|))` (JAGS: `x * l - ((l + |l|) / 2 + log(1 + exp(-|l|)))`), which keeps its digits at log-odds of ±30 where the probability is within an ulp of zero or one. Gen draws through a grafted `qvr_bernoulli_logit` distribution, WebPPL through a runtime `BernoulliLogit`, Church through `flip-logit`, and JAGS scores the mass with the zeros trick, a drawn outcome declared by a uniform `dbern(0.5)` carrier. BUGS still refuses the parameterization under `family:Bernoulli:logits`: its `dbern` takes a probability, whose complement loses its digits near ±30, and it has no data block to bind the zeros-trick carrier.

### Fixed

- **PyMC scores `Bernoulli(logits=...)` exactly at saturated log-odds.** The site is a grafted `BernoulliLogit` `CustomDist` whose mass is `value * l - softplus(l)`, where `pymc.Bernoulli(logit_p=...)` had lost about `1e-3` of the log density at log-odds 30.
- **Stan refuses every discrete latent draw.** A `sample` from a family with integer support (a `Bernoulli`, a `Poisson`, ...) is refused under `sample:discrete-latent`, as a class code already was, where Stan had been handed an integer parameter it does not compile.

## [0.55.4] - 2026-11-12

### Fixed

- **A grouped marginalization batched over its observation plate reads the observe's `via` map on every target.** In `marginalize z : Topic <- Categorical(probs=theta_tok) [over=Token]` with `observe w : Token <- Categorical(probs=phi[z]) [via=token_idx]`, the Pyro, NumPyro, PyMC, Edward2, WebPPL, and Church renderings weigh word `n` by `theta_tok[token_idx[n]]`, as Stan, the compiled runtime, and the reference machine do, where they had paired it with row `n`'s weights whenever the map was not the identity. A prior whose leading axis is the grouping plate counts as allocated per group whatever axes follow it, and a prior shared by every group sums the rows a group collects before the reduction over the class, as on a coarser grouping plate.
- **JAGS renders a per-token topic model whose prior gathers each token's document row.** A `let theta_tok = theta[doc_idx]` lowers to `theta_tok[n, k] <- theta[doc_idx[n] + 1, k]`, reading the gathered row one entry per loop iteration, where JAGS had refused the model.

## [0.55.3] - 2026-11-12

### Fixed

- **A gathered row or slice of a table keeps the table's remaining axes on every target.** `let row_probs = table[idx]` with `table` over `(Kind, Class)` has the axes of `idx` followed by `Class`, so BUGS and JAGS compute it as `row_probs[m_Resp,m_Class] <- table[idx[m_Resp]+1,m_Class]`, where JAGS had subscripted the table with the row index alone and refused the model as a dimension mismatch whenever another object shared the class axis's extent. The same holds for a drawn index and for a slice of several axes (`table[idx]` with `table` over `(Group, Part, Class)`), which Church now reads at every axis it shares with the site. Gen and Turing refuse a slice of two or more axes gathered from a factor table under `let-expr:nested-slice-gather`, since they hold the table as a nested tower of vectors.
- **An observe over `over` axes reads a parameter that varies along them one entry at a time on the compiled runtime.** `observe y : Row <- Normal(loc=s, scale=1.0) [over=[Part, Class]]` with `s` one `(Part, Class)` slice per row scores each entry at its own location, as the reference machine does, where every entry had been scored against the whole slice.

## [0.55.2] - 2026-11-12

### Fixed

- **The compiled runtime scores a Poisson rate of zero and a Geometric success probability of one where they stand.** A positive count under `Poisson(rate=0)` and a positive failure count under `Geometric(probs=1)` have log probability `-inf` on the compiled runtime, as on the reference machine and every rendering target, where the inline clamp had floored the rate at `1e-7` and held the probability at `1 - 1e-7`, scoring such counts as finite. Inside a zero-inflated Poisson's `marginalize` block the structural-zero branch, whose gated rate is zero, thus puts no mass on a positive count. A rate below `1e-7` is likewise scored at its own value. Each family parameter's inline clamp may declare the closed interval it projects onto (`ParamSpec.inline_bounds`); every other parameter keeps its floor, and densities at interior values are unchanged.

## [0.55.1] - 2026-11-12

### Fixed

- **The release wheel check expects the dependency versions the package requires.** `tools/release_wheel_smoke.py` checks the installed wheel against `didactic` 0.18.2 and `panproto` and `panproto-grammars-all` 0.77.0, the floors in `pyproject.toml`, and the installation guide states the same floors.

## [0.55.0] - 2026-11-11

### Added

- **Fitting programs whose calls nest, branch, draw, or traverse.** A program's call of a computation is lowered to compiled steps, and the program compiled to a `MonadicProgram` whose log joint and gradients are the reference machine's, in four more cases. A pure callee that calls other pure computations is inlined with each nested call inlined in turn. An `if c then e1 else e2` between pure branches is `select(c, e1, e2)`, both branches evaluated. A callee whose only requests are the program's `Random.sample` and `Score.add` runs in place, as a draw from a program does: the site `label` it draws is the program's site `y$label` under the call's binder `y` (nested calls stack, `y$inner$label`), and each score, a `log_prob` of a family included, is a score step. `let ys <- traverse(xs, x -> f(x, ...))` maps a pure `f` as a comprehension and makes each site an `f` that draws as one plated draw `ys$label` over the object `xs` runs along; each run reads only its own item, so the runs are independent. On the reference machine a callee's site keeps its label (`label`, or `label@n` when reached more than once). The transpile planner shares the analysis of pure calls, so every target states nested pure calls and pure conditionals as deterministic statements (its own spelling of `select`), where the target can spell every expression the inlined body needs; a call whose body it cannot state, and every call of a callee that draws, is still made through the target's host runtime.
- **A located refusal for every call the compiled runtime does not fit.** A program that keeps a call reaching a recursive call, an `if` whose branches draw or score, a callee that handles an effect, a `case`, a call with static arguments, or a call of a program as a computation still runs on the reference machine, but `trace`, MCMC, SVI, and every other fitting entry point raise a `CompileError` located at the call that says why and what to write instead (a reduction, `map`, or `scan` for recursion; drawing outside the conditional and choosing with `select`; `sample y <- sub(...)` for a program). `CheckedProgram` takes the refusal as `refusal=` and exposes it as `CheckedProgram.refusal`; reading its `steps` raises it. A parametric template making such a call is refused with the same error when it is instantiated.

### Changed

- **A scalar parameter is not mapped over a tensor, and the refusal says so.** A plated value passed to a scalar parameter of a computation is a type error at the call that adds "a call does not map a computation over a tensor's entries: declare the parameter as a tensor and `map` over it inside the computation". Both runtimes reject a direct argument with more axes than its parameter has. `MonadicProgram.host_data_notes` identifies the call for each affected datum.

### Fixed

- **BUGS and JAGS print a comparison with a negative number on its right.** `b < -0.5` is printed `b<(-0.5)`; it printed `b<-0.5`, which both languages parse as an assignment.

## [0.54.0] - 2026-11-11

### Added

- **`ContinuousBernoulli` takes its logits.** `ContinuousBernoulli(logits=l)` is a second parameterization beside `probs=`. The compiled runtime and the reference machine score it in log space, `x log sigmoid(l) + (1 - x) log sigmoid(-l) + log C(l)` with the normalizer `C(l) = l / tanh(l / 2)`, so the density stays exact where `sigmoid(l)` rounds to zero or one (the probability form was off by more than half a nat at `|l| = 30` in single precision). `ConditionalContinuousBernoulli` scores its logits the same way. No transpile target spells the family on the logit scale, so a drawn or observed `ContinuousBernoulli(logits=...)` is refused on every target as `family:ContinuousBernoulli:logits`.

### Fixed

- **A marginalized Bernoulli-family latent given by its logits weighs its atoms in log space.** At a `marginalize` head, `ContinuousBernoulli(logits=eta)` or `Bernoulli(logits=eta)` weighs the atoms 0 and 1 by `log sigmoid(-eta)` and `log sigmoid(eta)` on the compiled runtime and the reference machine, so a zero-inflated model's joint agrees with the exact mixture at every predictor; the compiled runtime had read the logits as a probability. A mixture weight written as `sigmoid(eta)` or `1.0 - sigmoid(eta)` is formed in single precision before the block reads it and loses its digits once `|eta|` passes about 10; stating the weight on the logit scale avoids that. Every transpile target that renders the block weighs the atoms from the logits without forming the probability's complement (Stan `bernoulli_logit_lpmf`; the log-sigmoid functions of Pyro, NumPyro, and Edward2; `min(l, 0) - log1p(exp(-|l|))` on Turing, Gen, WebPPL, and Church; the logistic function of `l` and of `-l` for the probability-scale mixture weights of PyMC and JAGS), where each had read the logits as a probability or refused `Bernoulli(logits=...)` at a marginalize head. BUGS refuses the block as before.
- **A literal-argument `Geometric(logits=...)` is scored in log space** like a variable one, where its literal form had been built through `torch.distributions.Geometric`.

## [0.53.5] - 2026-11-11

### Fixed

- **A program step drawing through a `param_source=attention` kernel is refused where it is written.** An attention source pools a sequence of rows into one parameter vector, and a program step hands a kernel one row per draw, so `sample h <- layer` with `layer` reaching such a kernel (directly or through a `define` chain) is refused by `loads` with a `CompileError` at the step's line and column, and by the checked elaboration and `qvr check` with a `qiec-program` diagnostic at the step, where the compiled runtime had failed inside `torch` with an `AssertionError` and `qvr check` had reported an unlocated gap. The message points to a `param_source=self_attention` learned function for attention over a sequence. The kernel outside a program compiles as before.
- **A program over a finite domain checks its input.** `trace`, `log_joint`, and every other run of a program whose domain is a finite set take one element index per run, a `(B,)` or `(B, 1)` tensor of indices in the set; any other input raises a `ValueError` naming the expected and received shapes (or the indices outside the set), where it had failed inside a network with a shape mismatch.

## [0.53.4] - 2026-11-11

### Fixed

- **Transpiling a deeply nested expression is linear in its depth.** quivers requires `didactic>=0.18.2`, whose models keep a nested child as built rather than re-encoding it at every level, so a let that sums twelve builtin calls transpiles in a fraction of a second where it had taken most of a minute. The floor brings `panproto` and `panproto-grammars-all` to `0.77.0`, which that `didactic` requires.

## [0.53.3] - 2026-11-11

### Fixed

- **A `factor` let is planned over the object its binder names.** A let such as `factor t : Step in ...` beside another object of the same cardinality reaches every transpile target over `Step`, so WebPPL scores a plated observation inside a `marginalize` atom at its row (`rate[n]`), where it had read the whole vector and returned no density.
- **Turing reciprocates a per-row rate elementwise.** A `Gamma` or `Exponential` rate that holds one value per row renders as `inv.(rate)` inside the broadcast family call, where `inv(rate)` raised a `MethodError` on the vector.
- **JAGS reads a per-row host datum at the loop's row.** A datum that fills a family parameter of a plated site, such as a known standard error `Normal(loc=mu, scale=se)`, renders as `se[m_School]`, as BUGS renders it, where JAGS rejected the unindexed vector.
- **A datum gathered for a grouped marginalization's prior holds one value per group row.** In `let theta_tok = theta[doc_idx]` read by `marginalize z : Topic <- Categorical(probs=theta_tok) [over=Token]`, `doc_idx` is checked as one integer per `Token`, as a datum feeding a plated observation is, so a per-token topic model runs on both execution paths where the datum had been checked as a single `Int`.
- **The REPL prints a draw's arguments as the source writes them.** A scoped `:info`, `:browse`, and `:graph` show `Dirichlet(concentration=1.0)` where they had printed the argument records or, in `:graph`, dropped a literal argument.

## [0.53.2] - 2026-11-11

### Fixed

- **`MCMC.run` samples a program whose data include a corpus of tokens.** The run fingerprint a checkpoint is checked against renders every observation and host datum by content: tensors, numbers, and arrays by dtype, shape, and bytes (a rectangular list of numbers renders as the tensor the program reads), and strings and every other sequence or mapping item by item, so `{"corpus": [["the", "cat", "runs"], ...]}` runs, and resuming with a corpus that differs in one token, in sentence order, or in sentence boundaries is refused as different data. A datum of any other kind is refused with a `TypeError` naming it, rather than left out of the fingerprint. NUTS thus runs on a Bayesian PCFG whose `parse(...)` reads its corpus as host data, where it had stopped before its first draw with `ValueError: too many dimensions 'str'`.
- **`:quit` in the Jupyter kernel ends the cell and leaves the kernel up.** The chunks after `:quit` are not run, and unless the cell is silent a note on standard error says to shut the kernel down from the front end. The kernel calls no shutdown hook, so under an ipykernel whose `do_shutdown` is a coroutine, `:quit` leaves no unawaited coroutine and raises no `RuntimeWarning`.

## [0.53.1] - 2026-11-11

### Fixed

- **A vector filling a scalar family's parameter is read one entry per draw on every target.** `observe y <- Normal(loc=z, scale=0.5)` with `z` one vector over `Feat` is one Normal per entry of `z`, each at its own entry. Stan, BUGS, JAGS, Gen, WebPPL, and Church read `z` at the position their loop visits (`normal_lpdf(y[m_Feat] | z[m_Feat], 0.5)`), where they had read the whole vector into the scalar slot and scored each entry of `y` against every entry of `z`, or failed to run; Turing broadcasts the family over `z` (`product_distribution(Normal.(z, 0.5))` for an observation, `arraydist(Normal.(z, 0.5))` for a latent). The same holds for a vector in any rank-0 parameter (a scale, a rate) of a sample or an observe, replicated by the vector itself, by `[over=...]`, or by a `: Row` annotation over the vector's axis; a vector filling a parameter that reads a whole event, such as a `Categorical`'s `probs`, stays whole. The plate of such a draw is named after the vector's own axis (`Feat` rather than `z`), so the PyMC coordinate and the loop variables of every target carry that name. Turing refuses, under `sample:partial-axis-parameter`, a draw whose parameter varies along only some of the replicated axes, or a whole-event parameter carrying axes beside a broadcast one.
- **A pointwise let of one vector computes on BUGS, JAGS, Gen, and Turing, and an `over`-axis observe scores per coordinate on WebPPL.** `let s = exp(a)` with `a` drawn over `Feat` is computed one entry at a time on BUGS and JAGS (`s[m_Feat] <- exp(a[m_Feat])`), whose scalar functions reject a vector argument, and with dotted calls on Gen and Turing (`s = exp.(a)`), where `exp(a)` raised a `MethodError`. A scalar family observed over one `over` axis on WebPPL scores each coordinate (`mapIndexed` over the observation), where the whole array reached a scalar distribution.
- **A plated observe reads a vector over its rows one entry per row on the compiled runtime.** `observe y : Row <- Normal(loc=z, scale=0.5)` with `z` one vector over `Row` scores row `i` at `z[i]`, as the reference machine does, where the compiled runtime had scored every row against every entry of `z`.

## [0.53.0] - 2026-11-11

### Added

- **Marginalized chains: the forward algorithm for a scan over a finite state.** A program cell `cell(x_t, z_prev) : X * S -> S`, with `S` a finite set, that binds lets, marginalizes its next state `z` from a `Categorical` reading `z_prev`, observes what `z` emits inside the block, and returns `z` is a step of a discrete Markov chain, and `sample path <- scan(cell, init=p)` sums every path of states out: `z_0 ~ p`, each position's transition and observations are weighed at every pair of states, and the chain's log marginal likelihood, computed in log space in `O(T K^2)`, is added to the joint under `path`. A long chain whose path probabilities underflow keeps a finite marginal. The compiled runtime and the reference machine both compute it, with gradients to every parameter the cell reads; an observation named after the cell's entry scores the scanned value itself, so a hidden Markov model scans its observed symbols, and the cell's lets may read the entry, so transitions can depend on a covariate. `reverse=true` runs the chain right to left. No grammar change: the form parses today. Forms the forward algorithm does not cover are refused where they are written, on both paths, under `scan:marginal:<reason>:<cell>`: another cell type, steps other than lets before the block or lets and single observations inside it, a family other than `Categorical`, a grouped block or another reduction, a chain without `init=`, with `outputs=all`, composed with other elements, observed, or inside a `marginalize` block, a later read of the chain's binding, and a draw or call of the cell outside a scan. Every transpile target refuses a marginalized chain with `scan:marginal:no-lowering:<cell>`.

### Fixed

- **The reference machine enumerates a `Categorical` given by its logits.** `marginalize c <- Categorical(logits=w)` sums over the classes of `w` on the checked path, where it had stopped with "Categorical enumeration needs its probabilities".
- **A class-valued program parameter indexes host data in a draw's arguments.** In `program pick(k, u) : Kind * Val -> Val` the checked elaboration reads the alphabet of `k` off `Kind`, so `Normal(loc=means[k], ...)` types the host table `means` over `Kind` rather than refusing it as indexed by an unknown alphabet.

## [0.52.0] - 2026-11-11

### Added

- **Learned causal self-attention and position tables over open-length sequences.** A `[role=function]` morphism declared `param_source=self_attention, heads=h, causal=true|false` is multi-head scaled dot-product self-attention, and one declared `param_source=positions(N)` adds a learned vector to each of up to `N` positions. A program calls either in a `let` on a table `Tensor[Real]([T, d])` (the every-state binding of a scan with `outputs=all`, a `let` over one, or a host table) and reads back a table of the same length, `T` open, so a residual block is `let h = u + attn(layer_norm(u))`. Under `causal=true` position `i` attends to positions `j <= i` only. The checked elaboration builds the map from comprehensions over the open extent, with the query, key, value, and output projections (`<f>_param_query_weight`, ..., `<f>_param_weight`) and the position table (`<f>_param_positions`) as typed program inputs, so the reference machine and the compiled runtime agree on it. The runtime realization is the new `SequenceFunction` over a `SelfAttentionSource` or a `PositionSource` (`quivers.continuous`). `heads` must divide the codomain's width and `causal` must be stated; `output`, `activation`, and `weights=latent` are refused for both networks, a sequence function composed in a chain or used as a scan's cell is refused (`chain:sequence-function:<f>`), and every transpile target refuses it as `param-source:self_attention` or `param-source:positions`.

## [0.51.0] - 2026-11-11

### Changed

- **An MCMC potential scores its program without running the reference machine at every position.** `PotentialFn`, the tempered potential `SMC` moves under, and `AutoDAIS` prepare the program's scoring run once per layout of the values (the shape, dtype, and device of each latent, datum, and conditioned value): the kernel's bind chain is compiled to a straight-line sequence of the program's host steps and site densities, which every later evaluation at that layout replays with the same tensor operations in the same order. Values, gradients, draws, and evaluation counts are those of `MonadicProgram.log_joint` bit for bit, and a potential `condition` derives shares the preparation, so a Gibbs component's new values reuse it. On a small hierarchical model with plates a gradient evaluation runs two to five times faster, the time saved being the machine's handler construction and dispatch. A program with a scan, and any evaluation made while an effect handler is in scope, under another installed evaluator, or of a program whose `log_joint` is overridden, is scored by `log_joint` at every evaluation, as before.
- **A plated step reads its morphism's argument widths once** rather than decoding the morphism's domain at every run.

## [0.50.0] - 2026-11-11

### Added

- **Stan, NumPyro, Pyro, and PyMC render a multivariate normal or a Wishart whose Cholesky factor is known only at run time,** a host datum or a factor the program builds, such as an LKJ correlation factor scaled by sampled standard deviations. A multivariate normal takes the factor in each library's Cholesky parameterization (Stan `multi_normal_cholesky`, `scale_tril=` in NumPyro and Pyro, `chol=` in PyMC); a Wishart takes it as `scale_tril=` in NumPyro and Pyro and multiplied out where the library takes only the scale (Stan `multiply_lower_tri_self_transpose(L)`, PyMC `V=L @ L.T`). Every other target refuses such a factor by name, as `family:<Family>:scale_tril`.

### Fixed

- **Stan reads an array over a multivariate draw's event axis as the vector it is,** so a sampled mean drawn per event coordinate reaches `multi_normal` as `to_vector(mu)` rather than a broadcast of one entry.
- **A family whose argument constraints exist only on a built instance, such as `Wishart`, is sized from the family registry's parameter ranks** when a target's plan probes its support, so a named matrix argument reaches the plan as a matrix.

## [0.49.0] - 2026-11-11

### Added

- **`OrderedProbit`, `InverseWishart`, and `MatrixNormal` are drawn and observed inline.** `observe y : Row <- OrderedProbit(eta=eta, cutpoints=cuts)`, `sample S : K <- InverseWishart(df=nu, scale_tril=L)`, and `sample B <- MatrixNormal(loc=M, row_covariance=U, col_covariance=V) [over=[Rows, Cols]]` sample and score on the compiled runtime as on the reference machine: an ordered probit scores each category in log space from the normal distribution function, accurate far into either tail; an inverse Wishart is the inverse of a `Wishart(df, scale_tril=L)` draw, the conventional `IW(df, Psi)` with `Psi = (L L^T)^-1`; a matrix normal's row-major entries have covariance `U (x) V`. Stan, NumPyro, Pyro, and PyMC render the ordered probit (Pyro through a grafted class), Stan, NumPyro, Pyro, and Turing render the inverse Wishart from a literal factor, converted to each library's scale, and every target with a matrix normal renders it; every other target refuses by name.
- **MCMC and SVI move a positive-definite latent site through an unconstrained space.** An inverse Wishart's or a Wishart's site is `d (d + 1) / 2` real coordinates filling its Cholesky factor, the diagonal through the exponential, with the log-Jacobian `d log 2 + sum_i (d - i + 2) x_ii` of that map in the latent registry.

### Changed

- **A matrix parameter filled by a free name beside `[over=...]` event axes is a matrix,** a matrix normal's mean as much as a covariance; vector parameters beside event axes stay one broadcast value. `FamilyParameter.event_dims` ties both axes of a `Wishart` or `InverseWishart` scale to the sample's first axis, `(0, 0)`, so a datum filling one is square, and a `Real N` codomain sizes a returned vector or square matrix only.

### Fixed

- **`ConditionalMatrixNormal` scores and draws with covariance `U (x) V` over the matrix's row-major entries,** through the density the inline family uses, where it had read the column-major Kronecker factor against row-major entries; `ConditionalInverseWishart` likewise shares the inline inverse Wishart.
- **A compiled program whose matrix parameter only the data size is refused at the draw** with a located diagnostic, where `qvr check` had stopped on an uncaught error.

## [0.48.0] - 2026-11-11

### Added

- **Alternative parameterizations in source.** `MultivariateNormal` and `Wishart` take `covariance_matrix` or `precision_matrix` in place of `scale_tril`, and `Bernoulli`, `Binomial`, `Geometric`, and `NegativeBinomial` take `logits` in place of `probs`; the keywords a draw writes select the parameterization, and a draw naming two is refused at the draw. Both execution paths score each as `torch.distributions` does with the same keywords, logits in log space so an observation stays finite where its probability rounds to zero or one. Each transpile target receives the parameterization under its own spelling where its library has it (Stan `bernoulli_logit`, `binomial_logit`, `multi_normal_prec`; PyMC `logit_p` and `tau`; Turing `BernoulliLogit` and `BinomialLogit`; the `logits=` and `precision_matrix=` keywords of Pyro, NumPyro, and Edward2), a literal precision matrix inverted into its covariance where it has not, and refuses any other under `family:<Family>:<keyword>`.

## [0.47.0] - 2026-11-11

### Added

- **Checked `matmul`, `layer_norm`, and `rms_norm` in let expressions.** `matmul(a, b)` sums the last axis of `a` against the first axis of a vector or matrix `b` (extents checked to agree), row by row for `a` of any rank; `layer_norm(v)` and `rms_norm(v)` normalize each row along the last axis with an optional real `eps` (`1e-5` and `1e-6` by default). They are checked, run on the reference machine and the compiled runtime, and transpile to every target, where they had been available only to native eager execution (`layer_norm`, `rms_norm`) or not at all (`matmul`).

### Fixed

- **Julia, WebPPL, and Church reduce a vector inside a let.** A Julia binding whose expression reduces a vector (a list literal included) is no longer wrapped in `@.`, which had applied the reduction to each entry; WebPPL and Church define `mean`, which a let reading a vector's mean had called unbound.

## [0.46.0] - 2026-11-11

### Added

- **`select(c, a, b)` and `real` / `int` of a Boolean in let expressions.** `select` takes `a` where the `Bool` condition holds and `b` elsewhere, entry by entry, broadcasting a number among its operands; both branches are of one type and both are evaluated, so the gradient is the taken branch's wherever the untaken branch is finite. `real(c)` and `int(c)` read a `Bool` as one or zero, so a mask such as `factor i : Pos, j : Pos in real(j <= i)` needs no integer clamp. Every transpile target computes them (`torch.where`, `jnp.where`, `pymc.math.switch`, `tf.where`, Stan's `c ? a : b`, Julia's `ifelse.`, JAGS's `ifelse`, and BUGS's `b + c * (a - b)`).

### Fixed

- **Python targets render comparisons and Boolean connectives.** A comparison in a let is Python's comparison operator and `&&` / `||` are the elementwise `&` / `|`, where every comparison had been emitted as `**`.

## [0.45.0] - 2026-11-11

### Added

- **`concat` and `slice` in let expressions.** `concat(a, b, ...)` joins two or more tensors of one element type along their last axis, the leading axes agreeing and the last extents adding; `slice(v, start, length)` keeps `length` entries of the last axis from `start`, both bounds non-negative integer literals. Both are checked (a number where a tensor belongs, disagreeing element types or leading axes, a non-literal or out-of-range bound are refused at the argument), run on the reference machine and the compiled runtime, and transpile to every target, so a scan can carry a state of several parts, such as an LSTM's hidden and cell state, as one vector. BUGS and JAGS refuse a `concat` or `slice` of a table by name.

### Fixed

- **Transpiled list literals and factor tables keep their array shape.** PyMC and Edward2 stack a list-literal let into an array, as Pyro and NumPyro do, so arithmetic between two of them is elementwise; Julia targets count a factor's entry axes when deciding whether a binding spans its plate, and nest a factor whose entry is a list; Church gives each nested map its own variable when two axes of a binding share a name.

## [0.44.0] - 2026-11-11

### Added

- **Latent network weights, `[weights=latent, prior_scale=s]`.** A network kernel (`~ Family` with a `linear` or `mlp` source) or a learned function draws every weight and bias of its network as a latent site with an independent `Normal(0, s)` prior (`s` defaults to 1), once per run, in each program without value parameters that uses it; a scan's cell and a called program read the weights their caller draws. The sites are named `<f>_param_layer<k>_weight`, `<f>_param_layer<k>_bias`, `<f>_param_weight`, and `<f>_param_bias`, enter traces and the latent registry, and the compiled runtime applies the network at the drawn weights, so guides, MCMC, and `Predictive` treat a Bayesian neural network kernel as any other model. A draw through a latent-weight kernel names its inputs; a latent-weight morphism in a `define` without a scan, malformed options, and a network without weights (identity, attention, lookup) are refused. Every transpile target refuses the network as `param-source:<kind>:latent`. `LearnedFunction` takes `latent=<name>`, with `network_weight_sites` and `weight_site_names` in `quivers.continuous`.

### Fixed

- **The checked elaboration reads a kernel with an explicit `[param_source=linear]`** as it reads one with the default linear source, rather than reporting it as a gap.

## [0.43.0] - 2026-11-11

### Added

- **Learned deterministic morphisms, declared `[role=function]`.** `morphism f : X -> Y [role=function]` is a learned map between continuous spaces with no noise: affine by default, `param_source=mlp(...)` for a perceptron with an `activation` between hidden layers, or `param_source=identity`, with an `output` nonlinearity (`tanh`, `sigmoid`, `softplus`, `relu`). A program calls it as a value, `let z = f(a, b)`, with one argument per domain factor; in a chain or as a scan's cell it is applied and contributes no site, so a recurrent cell is deterministic. The compiled runtime fits its weights as point estimates, and the checked elaboration reads them as typed `weight` and `bias` inputs (`f_param_weight`, `f_param_layer<k>_weight`, ...), so the reference machine scores the same model. Every transpile target refuses a function with weights under `param-source:linear` or `param-source:mlp`, and renders an identity function. A `sample` or `observe` from a function, a call inside a `factor` or lambda body, and a call that misses the domain's factors are refused with located diagnostics. Python: `LearnedFunction`, `FunctionOutput`, `FunctionActivation`, and `function_source` in `quivers.continuous`.

## [0.42.0] - 2026-11-11

### Changed

- **Breaking: a kernel's family arguments are literals.** A kernel declared `~ Family(...)` fixes its family with numbers, vectors, or matrices that fill one complete schema, or leaves the list empty and takes every parameter from its learned parameter source. An argument that reads a name, as in `~ Normal(scale=q)` or `~ Categorical(logits=scores)`, is refused at that argument by `loads()`, the checked elaboration, and every transpile target, naming the argument and the program-step form that draws with it.

### Fixed

- **`qvr check` reads a kernel declared with family arguments.** Its family diagnostics name the declaration (every name of a plural one), and a refused argument is a located diagnostic rather than a traceback.
- **A kernel's literal vector and matrix family arguments fix its family on the compiled runtime.** `~ Dirichlet(concentration=[1.0, 2.0, 3.0])`, `~ MultivariateNormal(loc=[...], scale_tril=[[...]])`, and `~ Normal(loc=[...], scale=2.0)` score the declared family with no learned parameters, as the reference machine does.

## [0.41.0] - 2026-11-11

### Added

- **`scan(cell, outputs=all)` returns every state, one per position, and `scan(cell, reverse=true)` runs from the last position to the first.** The QVR grammar's `scan_expr` takes `init`, `outputs`, and `reverse` in any order, each at most once, and refuses an `outputs` other than `all` or `last`; every existing source parses unchanged. A scan with `outputs=all` binds the sequence of its states (`Tensor[H]([<input>_extent])` when checked, `(batch, seq_len, dim H)` on the compiled runtime), which a later scan in the chain runs over, so `scan(lower, outputs=all) >> scan(upper)` stacks two recurrences; `fan` and `@` of such branches pair their sequences position by position. A reversed scan conditions each state on the one after it, numbers its sites in the order it visits them (`h@0` is the last position), reads a whole observation sequence in input order, and lays its every-state sequence out in input order, so a forward and a reversed sequence pair without reindexing. A scan over another scan's final state, a morphism applied to a whole sequence outside a scan, and a `fan` pairing a sequence with one value are refused where the draw is written. `ScanMorphism(cell, outputs=..., reverse=...)`, with `ScanMorphism.outputs` and `ScanMorphism.reverse`, and `Scan(..., outputs=..., reverse=...)` carry the options in Python. Every transpile target refuses these scans with `scan:no-lowering:<cell>`.

### Fixed

- **The stacked-scan example in the declarations guide checks and runs.** It writes `scan(cell_1, outputs=all) >> scan(cell_2)`, since a scan runs over a sequence and the first scan's final state is not one.

## [0.40.0] - 2026-11-11

### Added

- **`scan(cell, init=h0)` starts a scan from a binding of its scanning program.** Any site or `let` the program binds before the scan can be the initial state, with gradients reaching it; a binding of the state's type is read as it is, and a scalar binding is the one entry of a one-wide state. A name the program does not bind before the scan, or a binding of another type, is refused where the scan is written, and `qvr check` reports it as a diagnostic. `Scan` gains `initial_from`, and `ScanMorphism(cell, init=<name>)` names the binding it needs when run on its own.

## [0.39.0] - 2026-11-11

### Added

- **Priors on a grammar's production probabilities.** A program binds a normalized grammar's production probabilities to its own values, `parse(D, sentence, ("Det", p_det), ("N", p_n))`, one probability vector per left-hand side of several productions, so a Dirichlet prior per left-hand side has a posterior that MCMC samples. The binding is checked when the program is lowered (every label a left-hand side of several productions, each bound once, each value a vector of its group's size, a value drawn at a sample site from a family on the simplex, and the grammar declaring `normalize=lhs`); the compiled runtime sends gradients to the bound values and the checked path elaborates the call to a weighted variant of the deduction's computations, `<D>__weighted_run`. Every transpile target refuses such a program by name.
- **Corpora in one run.** `parse(D, corpus, Plate, ...)` parses a table with one sentence per object of `Plate`, all of one length, and `chart.goal_weight()` is the semiring product of the sentences' goal weights (the corpus log-likelihood under `LogProb`). `DeductionSystem.corpus` and `CorpusChart` in `quivers.stochastic` are the Python form, and `DeductionSystem.__call__`, `DeductionSystem.run`, and `DeductionSystem.production_log_probs` take the same production probabilities as a mapping from left-hand side to vector.

### Fixed

- **A program that parses a sentence runs on the compiled runtime.** Host data of strings (a sentence of tokens, or a corpus table) is checked against its checked type without a tensor conversion, and the program binds the deduction's answer as the inside weight of its goal, as the checked path does.

## [0.38.0] - 2026-11-11

### Added

- **Deduction weights normalized per left-hand side (`normalize=lhs`).** Under the deduction option `normalize=lhs`, the rules and lexicon entries that rewrite one left-hand side form a probability distribution: each group's free log-weights (a learned parameter, or zero for a production that is not `#[learnable]`) pass through a `log_softmax`, so the deduction is a probabilistic context-free grammar and maximum likelihood is bounded. The agenda chart, the checked search (`run_deduction` and programs that call `parse`), `adam_fit_deduction`, and `sample_corpus` read the normalized weights. A deduction whose groups are not fixed at compile time (a rule binding a category variable, spans carrying logical forms, a `bounded` or `parent` rule, a non-ground lexicon category, a repeated entry, axioms given as input, or a semiring other than `LogProb` or `Viterbi`) is refused with a located diagnostic on both paths. `normalize=none` is the default.
- **`DeductionSystem.production_groups` and `DeductionSystem.production_log_probs`,** with `Production`, `ProductionGroup`, `ProductionKey`, and `ProductionWeights` in `quivers.stochastic`, report a grammar's productions by left-hand side and their log-probabilities.

## [0.37.0] - 2026-11-11

### Changed

- **Programs and templates that call pure computations are fitted on the compiled runtime.** A call of a computation that performs no effect, takes no static arguments, and binds pure values before returning one is inlined into `let` steps, with the callee's bindings under fresh names and an argument that is not a name bound first, by the analysis the transpile planner uses; the program compiles to a `MonadicProgram`, so `trace`, `log_joint` with gradients, SVI, and MCMC run on it with the reference machine's values, integer division included. A parametric template that calls such a computation instantiates rather than being refused; a template making any other call is still refused at the call, and a program making one still runs as its `CheckedProgram`.
- The `standardize` example in the probabilistic-programs reference takes a column of covariates, declaring the computation's argument a tensor and mapping over it.

## [0.36.0] - 2026-11-11

### Added

- **`AmortizedGuide`** runs declared morphisms as the variational posterior: `AmortizedGuide(model, observed_names, encoders={"z": (encoder, "y")})` applies each encoder to every row of the datum it reads (once per run for a site drawn per run, once per plate row for a plated local latent), passes a real-valued encoder's draw through the site's bijector with the Jacobian in the density, and checks every binding (site, support, event size, datum, rows, and an exact encoder density). It composes with `AutoGuideList`, and every objective and estimator takes it.
- **`Guide.observe`** hands a guide the data of the step about to sample it; every objective calls it, `AutoGuideList`, `AutoMixtureGuide`, and `AutoDAIS` forward it, and guides whose parameters do not depend on the data ignore it.

## [0.35.0] - 2026-11-11

### Added

- **Subsampled plates for minibatch SVI.** `subsample(plate, index)` in `quivers.effects` (a `SubsampleHandler`) scores every site whose plate axes include `plate`, a plate draw or a plated observation, at the rows of `index` and multiplies its contribution by the plate's size over the index's size; sites outside the plate, the global latents among them, are scored in full and unscaled. Handlers for several plates compose per site: a site in two subsampled plates takes the product of their factors, and a site in a sibling plate its own factor alone. An observation may be given at the subset's size, read in the order of the index, or at the plate's extent. A trace records each scaled site's factor as `metadata["subsample_scale"]`. `MonadicProgram.site_plates` records each site's plate axes and extents, filled by the compiler from the checked elaboration.
- **`Guide.scores_subsampled_rows` and `Guide.check_subsampling`.** `AutoNormalGuide` scores a local latent in a subsampled plate at the subset's rows with the same factor, so the minibatch ELBO and its gradient are unbiased for the full-data ones; `AutoDeltaGuide` admits such a latent as well, and every other guide refuses it. `PlateDraw.log_prob_rows` and `VectorisedObserve.log_prob_rows` score a subset of a plate's rows.
- **The ELBO is the one objective that admits a subsampled plate.** `IWAEBound`, `RenyiBound`, `VRIWAEBound`, `DReGsBound`, `ChiVI`, and `RWS` raise inside a `subsample` block, since they are not linear in the log joint; MCMC, `PotentialFn` (at construction and at every `log_density`), `AutoLaplaceApproximation.fit_hessian`, `AutoDAIS`, and `bayesian_lift_parameters` raise as consumers of the exact posterior.

## [0.34.0] - 2026-11-11

### Added

- **`LogitBeta` and `LogGamma` families on the real line.** `LogitBeta(concentration1=a, concentration0=b)` is the law of `logit(p)` for `p ~ Beta(a, b)` and `LogGamma(concentration=a, rate=r)` the law of `log(g)` for `g ~ Gamma(a, r)`, scored by their exact densities `a logsigmoid(x) + b logsigmoid(-x) - log B(a, b)` and `a (log r + y) - r exp(y) - lgamma(a)` at every finite argument, and sampled in log space by the shape augmentation `log G' + log(U) / a` with `G' ~ Gamma(a + 1)`, so draws stay finite and reparameterized for shapes far below where a Beta or Gamma sampler clamps at the smallest normal number. The `torch.distributions` classes `LogitBeta` and `LogGamma` and the sampler `log_standard_gamma` are in `quivers.continuous`; `ConditionalLogitBeta` and `ConditionalLogGamma` learn their shapes through a softplus head; `make_fixed_logit_beta` and `make_fixed_log_gamma` build the fixed steps, and the inline paths pass small literal shapes through unclamped and refuse a shape that is not positive. Both families are in the QVR surface, the semantic registry, and the reference machine, and render for Stan, NumPyro, and Pyro through runtime helpers with the same densities and samplers; every other target refuses them by name.

## [0.33.0] - 2026-11-11

### Added

- **Tempered sequential Monte Carlo.** `SMC(kernel, num_particles=1024, num_mcmc_steps=5, target_ess=0.5, resampling="systematic", num_pilot_steps=50, seed=...)` moves particles drawn exactly from the prior to the posterior through `p(z) L(z)^beta`, choosing each temperature by bisection on the conditional ESS, reweighting, resampling (`resample`, with the `"multinomial"`, `"systematic"`, `"stratified"`, and `"residual"` `ResamplingScheme`s), and rejuvenating with any `MCMCKernel`, tuned to the population (`MCMCKernel.tune`) and on a discarded pilot run, then frozen for the temperature. `SMCResult` holds the equally weighted particles, `log_evidence` (the log of an unbiased evidence estimate), the temperature ladder, and the ESS and acceptance per temperature. `TemperedPotential` evaluates `log p(z) + beta log L(z)`, `L` being the observations and score steps, and returns the two parts separately. `SMC.run` takes a one-row input.

## [0.32.0] - 2026-11-11

### Added

- **MCMC checkpoints and resumption.** `MCMC(..., checkpoint=MCMCCheckpoint(directory, every=100, every_seconds=None))` writes every chain's phase, `KernelState`, kernel adaptation state, generator state, and draws to `mcmc_checkpoint.pt`, atomically (a temporary file replaces the previous checkpoint), as tensors and plain containers read back with `torch.load(..., weights_only=True)`. `MCMC.resume(directory, model, x, observations)` continues the run bit for bit as if uninterrupted, and refuses a checkpoint written for a different model or data, kernel configuration, run settings, seed, or format version (`CHECKPOINT_FORMAT_VERSION`). `MCMCKernel.configuration`, `MCMCKernel.state_dict`, `MCMCKernel.load_state_dict`, `KernelState.state_dict`, `KernelState.from_state_dict`, the `Proposal` counterparts, and `state_dict` / `from_state_dict` on `DualAveraging` and `WelfordCovariance` carry the state, typed by `StateValue`.
- **Run budgets and a progress hook.** `max_seconds` and `max_evaluations` stop a chain at a transition boundary; `MCMCResult.stopped_by` (`StopReason`), `num_draws`, and `truncated` record it, and a budget-stopped run resumes. `callback(chain, iteration, state, phase)` (`MCMCCallback`, `MCMCPhase`) sees every transition. `PotentialFn.num_evaluations` and `num_gradient_evaluations` count evaluations, reported per chain as `MCMCResult.num_evaluations` and `num_gradient_evaluations`.
- **Per-draw sampler statistics.** `MCMCResult.sample_stats` holds each transition's statistics at `(num_chains, num_samples)`; NUTS records `accept_prob`, `accepted`, `diverged`, `step_size`, `tree_depth`, `num_steps`, and `energy` (the Hamiltonian at the draw), and HMC the same without `tree_depth`. `to_datatree` writes them under ArviZ's names (`diverging`, `tree_depth`, `n_steps`, `energy`, `step_size`, `acceptance_rate`).

### Changed

- **Breaking: `to_datatree` writes per-draw sampler statistics** in place of the per-chain `mean_acceptance_per_chain` and `total_divergences_per_chain` arrays broadcast over draws.

## [0.31.0] - 2026-11-11

### Added

- **Composable MCMC kernels.** `CycleKernel` applies its components in turn on every transition and `MixtureKernel` applies one chosen with fixed probabilities (drawing its warmup choices up front, so each component adapts over exactly the transitions that select it); both forward the chain-local generator and warmup to every component, and accept a sequence or a name-to-kernel mapping. `MetropolisKernel` moves the flat vector by a `Proposal` (`propose(position, generator) -> (candidate, log_correction)`, optional `bind(registry)`), scoring candidates by log-density alone and evaluating the gradient only on acceptance; `RandomWalkProposal` and `IndependenceProposal` (with an optional defensive mixture) are provided. `GibbsKernel` updates named latent sites held outside the flat vector, by enumerating a boolean or bounded integer support element by element or by a user `GibbsUpdate`, so discrete latents are sampled alongside HMC and NUTS.
- **`KernelState.stats` and `KernelState.gibbs_values`.** Every transition records its statistics (`"accepted"`, `"accept_prob"`, and kernel-specific entries such as `"tree_depth"` and `"step_size"`; a composite prefixes each component's with its name), and the state holds the Gibbs sites' current trace-side values.
- **`PotentialFn.condition`, `PotentialFn.conditioned_values`, and `PotentialFn.registry`.** A potential conditioned on the values of sites outside its registry scores the flat vector given them.
- **`MCMCResult.component_acceptance`** reports each component's post-warmup acceptance rate per chain, and `MCMCResult.samples` includes the Gibbs sites at their constrained shapes.
- **`LatentRegistry.from_trace(..., exclude=...)`** leaves named latent sites out of the flat vector.

### Changed

- **`MCMC.run` names the discrete latent sites a kernel cannot move** and refuses the run, pointing to `GibbsKernel` or marginalization. For a composite kernel, `MCMCResult.acceptance_rates` counts a transition as accepted when it moved the chain.

## [0.30.0] - 2026-11-11

### Added

- **Windowed warmup for `HMCKernel` and `NUTSKernel`.** `adaptation="windowed"` follows Stan's schedule, given by an `AdaptationSchedule` (`init_buffer`, `base_window`, `term_buffer`, defaults 75 / 25 / 50): an initial fast interval tunes only the step size; doubling slow windows each estimate the metric afresh, install it regularised as `n/(n+5) * cov + 1e-3 * 5/(n+5)` at the window's end, and restart dual averaging from a step size re-initialized under the new metric; a terminal fast interval tunes the step size under the final metric. A warmup too short for the buffers rescales them to 15% / 75% / 10%, and one under 20 iterations estimates no metric. `adaptation_windows(num_warmup)` returns the windows as `AdaptationWindow` records, and `inverse_mass_matrix` reports the metric in use. `adaptation="single"`, the default, adapts as before and reproduces its fixed-seed draws.

### Changed

- **Breaking: `MCMCKernel.start_adaptation` takes the number of warmup transitions,** `start_adaptation(num_warmup)`, so that a kernel can lay out a warmup schedule. `MCMC.run` passes it; a custom kernel overrides the new signature.

## [0.29.0] - 2026-11-11

### Added

- **Simulation-based calibration.** `sbc` draws a prior sample and generates data at a one-row input before calling the fit function. The fit may return an `MCMCResult`, a fitted `Guide`, or chain-by-draw tensors. The procedure thins the draws by effective sample size or a fixed interval and ranks each simulated latent coordinate or named test quantity among its posterior draws. One seed determines the returned `SBCResult` without altering the global random state.

  `sbc_ranks` breaks ties uniformly, and `sbc_uniformity` computes Monte Carlo p-values for the simultaneous ECDF statistic under the exact discrete uniform null. `sbc_coverage` returns an `SBCCoverage` with Bonferroni-adjusted Clopper–Pearson intervals for comparison with the exact null mass of the central rank band. `to_datatree_from_sbc` writes ranks to the `prior_sbc` group read by ArviZ's `plot_ecdf_pit`.

## [0.28.0] - 2026-11-11

### Added

- **Convergence diagnostics for any chain-by-draw tensor: `rhat`, `ess`, `mcse`, and `summary` in `quivers.diagnostics`.** Each takes draws laid out `(num_chains, num_draws, *event_shape)` and returns one float64 value per event coordinate: rank-normalized split R-hat (the larger of the bulk and folded statistics), bulk, tail, mean, sd, and quantile effective sample sizes, and Monte Carlo standard errors of the mean, the standard deviation, and a quantile, following Vehtari et al. (2021). `summary` returns a `ConvergenceSummary` per site with the posterior mean, standard deviation, and quantiles beside every diagnostic. The estimators need only torch and agree with ArviZ's to floating-point rounding; a coordinate with a non-finite draw, fewer than four draws per chain, or a constant value (and, for R-hat, fewer than two chains) gives NaN.
- **`MCMCResult.ess_tail`,** the per-site tail effective sample size.

### Changed

- **Breaking: `MCMCResult` derives its diagnostics from its draws.** `r_hat`, `ess`, and `ess_tail` are computed on first access by `quivers.diagnostics.rhat` and `quivers.diagnostics.ess` and are float64; the constructor no longer takes `r_hat` or `ess`. A constant coordinate's ESS is NaN.
- **`quivers.diagnostics` imports without the `diagnostics` extra.** The convergence estimators load with the package; the ArviZ-backed functions (`to_datatree`, `compare`, `loo`, `posterior_predictive_check`, `loo_pit`, and their siblings) load on first access and need ArviZ installed.

## [0.27.0] - 2026-11-11

### Added

- **`FamilyParameter.event_dims`** records, for each axis of a family parameter, the axis of the family's sample it has the extent of: a `MultivariateNormal`'s `scale_tril` is `(0, 0)`, a `Wishart`'s `(0, 1)`, a `MatrixNormal`'s `col_covariance` `(1, 1)`.

### Fixed

- **A host vector or matrix filling a parameter of an unplated draw is sized by the draw.** A free name filling a tensor parameter of a draw with no batch axes is one tensor over the parameter's own axes, which the family ties to its sample's: the extents come from the plate's event axes or the arguments already sized, and an axis nothing in the draw sizes is one open extent every datum tied to it shares. A later use fixes an open extent: an `[over=...]` event axis of a draw reading the value, another reading of the same datum, or the `Real N` codomain of a program returning it. A tied argument whose extent differs from the sample axis it spans, and a datum read at two sizes, are refused at the draw, naming both extents. A Cholesky factor or covariance filled by a free name beside `[over=...]` event axes is a matrix over them, not a broadcast scalar.
- **The compiled runtime scores `MultivariateNormal`, `LowRankMVN`, and `Wishart` at host and program-valued vector and matrix parameters.** Each parameter is read at its checked shape, a matrix's flat columns restored to its rows, so `MultivariateNormal(loc=m0, scale_tril=L)` and `Wishart(df=4.0, scale_tril=L)` with host `m0` and `L` sample and score as `torch.distributions` does and as the reference machine does; an unplated multivariate draw takes its event size from `[over=...]` or its checked extents, and one whose size nothing in the program fixes is refused when the program is built, naming the draw. A host tensor over its own axes is one value, not plate rows.
- **Every transpile target renders an unplated multivariate draw over the event axes its type states,** so Stan declares an unplated `MultivariateNormal` or `Wishart` site without an `[over=...]` clause.

## [0.26.2] - 2026-11-11

### Fixed

- **Every transpile target scores a subscript of several index vectors one entry per position.** `M[r_idx, c_idx]` on a host table or on a matrix the program builds with `factor` renders as `M[r_idx[n], c_idx[n]]` at each row `n` on every target, matching the checked type, the reference machine, and the compiled runtime.
- **A host name gathered from in an index position holds integers.** `E[tokens[q], k]` inside a `factor` types `tokens` as `Int`, so integer ids are read on both execution paths.
- **`loads` refuses a let or score that calls an unknown name**, located at the call, where it had returned a program that failed at its first trace.
- **Transpiled programs read host tables of open extents and factor tables inside arithmetic.** Stan declares each open extent of a host input (`M_extent0`) as an integer datum, PyMC sizes its coordinates from the input array, Pyro casts an index input read entrywise to integers, and the Python targets stack a `factor` that appears as an operand into an array, where it had been a Python list that `+` concatenated.
- **A list literal or `factor` of per-run numbers has its checked shape on the compiled runtime.** `[h, 1.0]` with `h` a scalar draw is one vector of two entries per run, `(batch, 2)` rather than `(batch, 2, 1)`, and a scan step may return it as its state.

## [0.26.1] - 2026-11-11

### Fixed

- **A scan cell reads vectors and matrices the scanning program binds, and matrix host data.** A program cell that reads a plated (vector) or matrix-valued draw or `let` the scanning program binds before the scan reads it at that binding's type, on the compiled runtime and the reference machine alike, with gradients reaching the binding through every position; a cell that reads a matrix as host data (`M[i, j]`) passes it through the scan with its open extents. Every transpile target still refuses scans with `scan:no-lowering:<cell>`.

## [0.26.0] - 2026-11-11

### Added

- **`Guide.rsample_strata` and `GuideDraw`.** A guide returns its draws with their stratum weights and the guide log-density each objective pairs with them; a mixture guide enumerates its components.
- **`LatentRegistry.from_trace`, `LatentRegistry.trace_values`, and `LatentRegistry.trace_row`** build a registry from a run and convert between one draw and the `(batch, ...)` trace-side values `log_joint` and the guides exchange.
- **`PotentialFn.check_initial`** scores a starting position with validation enabled and raises on a non-finite initial log density, naming the offending terms.
- **`ParticleLogDensities`, `GradientEstimator.check`, `GradientEstimator.surrogate`, and `GradientEstimator.moment_surrogate`** expose the estimator interface, with `power_mean_bound` and `leave_one_out_log_scale` in `quivers.inference`.
- **`PARAMETER_ALIASES`** in `quivers.dsl` lists the surface keywords that fill a differently named family parameter.
- **`broadcast_shared_data`** in `quivers.qiec` spreads a shared host datum across its plate.
- **`LetValue` and `LetBinding`** in `quivers.qiec`, the QIEC form for sequential pure bindings.
- **`map_let_expr` and `free_let_callees`** in `quivers.dsl`, the let-expression traversal's map and callee scan.
- **`RESERVED_LET_WORDS`** in `quivers.dsl.parser`.
- **`ScanMorphism.rsample_trajectory`, `ScanMorphism.trajectory_from_base`, and `ContinuousMorphism.push_base_scored`.** A scan draws its whole trajectory, one state per position, and pushes canonical coordinates to it; a composition scores a scan in its prefix at the trajectory its coordinates select.
- **`x=` and `observations=` keywords on the guides and `Guide.build_registry`,** which build a guide's latent registry from a run at that input and data, as a program that scans a program cell or calls a drawing program needs.
- A concepts primer with worked examples of table composition, Bayesian conditioning, continuous densities, monads, and handlers.
- A shared BibTeX bibliography with author-year citations, references on each page, and checks for unresolved citations.

### Changed

- **Breaking: an input of several rows is several independent runs of the program.** `MonadicProgram.log_joint` returns one joint per run, shape `(B,)` for an input of `B` rows; `rsample`, `trace`, and `run_program` give each run its slice of every value laid out one per run (a leading axis of length `B`) and the whole of every value the runs share, and a trace records each site with the run axis ahead of a plated site's rows and its density per run. Each let and score sees one run's values, so a factor, collection, reduction, or index never reads the run axis, and a gather indexes within the run. A value given for a site carries the run axis exactly when it is one draw led by it; an observation laid out along a plate's rows is read by its plate.
- **Breaking: MCMC, `PotentialFn`, the Laplace approximation, `AutoDAIS`, and the Bayesian lift of a plated program take a one-row input** and refuse more rows, naming the fix: the rows a program observes come from its data and its plates. The ELBO-type objectives and `RWS` sum their per-run terms, so a multi-row input estimates `B` copies of the one-run objective and its optimum is the one-run posterior. The formula fitters pass one row. `Predictive` hands each recorded MCMC draw to the model as one value every run shares.
- **Breaking: MCMC results hold each site at its constrained shape.** `MCMCResult.samples` holds `(num_chains, num_samples, *constrained_shape)` and `r_hat` and `ess` hold `constrained_shape`, with no leading singleton axis on a non-plate site; `LatentSite.constrained_shape` is the bijector's output shape, `(d, d)` for a correlation-Cholesky site. `Predictive` gives guide and MCMC posteriors the same predictive shapes.
- **Breaking: `PotentialFn` raises on program and data errors.** `log_density` scores `-inf` only for a position outside the model's support (a parameter or value validation error raised by `torch.distributions`, or a `torch.linalg.LinAlgError`); every other error propagates, and `value_and_grad` converts nothing. Building a `PotentialFn` (and so `MCMC.run`) checks each observed site's values against its distribution's support and raises naming the site and the offending values. `MCMC.run` checks every chain's starting position before sampling and raises on mismatched rows, a non-finite initial log density (naming the offending terms), or an error in a score function, noting the chain.
- **Breaking: `AutoMixtureGuide` draws from the mixture density it scores.** `rsample` picks a component from the categorical weights and returns that component's draw; `hard_rsample` and the Gumbel-softmax temperature controls are removed. Every objective trains a mixture guide on the stratified bounds of the mixture density (the stratified ELBO and SIWAE), with gradients to the mixture logits through the finite sum over components, including mixtures nested in `AutoGuideList`. `DoublyReparameterized` raises on stratified draws.
- **Breaking: gradient estimators work through surrogates over particle log-densities.** `GradientEstimator` exposes `check` and `surrogate` over `ParticleLogDensities` in place of `negative_objective`; `ELBO`, `IWAEBound`, `RenyiBound`, `VRIWAEBound`, `ChiVI`, and `DReGsBound` hand their draws to the selected estimator, and a pair with no valid estimator raises `ValueError` naming one that is valid (`StickingTheLanding` is refused for multi-draw bounds other than the ELBO). `RWS` takes no `estimator=` argument.
- **Breaking: `AutoDAIS.log_prob` raises.** The endpoint of an annealed trajectory has no density at arbitrary sites; `rsample_strata` pairs each draw with the extended-space density of its own trajectory, and estimators or objectives that need a density at arbitrary sites raise with a message naming `Reparameterized`.
- **Breaking: `ChiVI` minimizes the exponentiated CUBO.** The objective is `exp(n CUBO_n) = E_q[(p/q)^n]`, whose estimate and gradient are unbiased; the reported value is the `K`-sample CUBO estimate. `ChiVI` requires `n > 1` and `num_particles >= 2`, and supports the `Reparameterized` and `ScoreFunction` estimators.
- **Breaking: `ScoreFunction` holds its draws fixed.** The variational gradient is `f * grad log q` with no pathwise term, so guides whose `rsample` is not differentiable train with it.
- **Breaking: `DistributionFamily.event_source` is `event_sources`,** a tuple: a family's event shape may come from any of its alternative parameterizations, so `RelaxedOneHotCategorical(probs=...)` and `OneHotCategorical` take their event extent from `probs` or `logits` without an `[over]` axis.
- **Breaking: a family keyword fills only the parameter it names.** A surface keyword reaches a differently named registry parameter only through `PARAMETER_ALIASES`, never by position, and a keyword the family does not declare is refused. `Wishart` declares `covariance_matrix`, `precision_matrix`, and `scale_tril`, and every path reads the one the source wrote.
- **Breaking: a scan's sites are named after the binding the source wrote.** A scan over a program cell runs the cell's steps as sites of the enclosing program, addressed per position as `<label>@n`; a stochastic morphism cell is drawn at the scan's binding at every position (`<binding>@n`), the chain's prefix at `<binding>$x_in`, and a scan inside a longer chain or a parallel branch at `<binding>$<intermediate>`. Two sites of one program sharing a label are refused, and a program composed other than as a scan's cell is refused.
- **Breaking: learnable deduction weights are keyed by category bindings.** A learnable rule has one weight, and one parameter name, per distinct binding of its non-position variables, on the agenda and the checked search alike.
- **Breaking: reserved let words cannot name a binder.** A sample, observe, or marginalize variable, a let, call, or score name, a factor binder, a lambda parameter, or a program parameter spelled `unit`, `true`, `false`, `not`, or `factor` is refused at its own line and column. The words are listed as `RESERVED_LET_WORDS` in `quivers.dsl.parser`.
- **Breaking: integer division and remainder truncate toward zero** on the compiled runtime and on every transpile target, as on the reference machine, and an integral literal stays an integer on the compiled runtime.
- **Breaking: `round` rounds a tie to even** on every transpile target, in let expressions and in named computations alike.
- **Breaking: one-hot draws are integer-valued.** The reference machine draws `OneHotCategorical` as integers, its checked `Tensor[Int]`, and refuses a float value clamped at a one-hot site.
- **Breaking: every transpile target scores Categorical values as zero-based class codes.** Stan reads an observed code one higher in `categorical_lpmf` and its ordinal relatives; JAGS binds the one-based code in its `data` block; Turing and Gen draw and score through a grafted zero-based categorical; BUGS draws a class as `dcat` read back as `code - 1` and refuses an observed class code, which it cannot score.
- **Breaking: every program is a scope.** A program without typed parameters resolves as a `program`, with its parameters and sites addressed by `program::site` paths in the REPL, the TUI, the plate graph, and the language server.
- **Breaking: a reduction collapses the last axis of its argument on every path.** `sum`, `mean`, `prod`, `max`, `min`, and `logsumexp` of a tensor of rank two or more reduce its last axis on the checked elaboration, the reference machine, the compiled runtime, and every renderer; a target that cannot spell the reduction refuses it. `normalize` divides each row by its sum on the compiled runtime.
- **Breaking: host data must inhabit its checked type.** A free host name's type is inferred from its uses (a gather source takes open extents, a name combined elementwise with plated values takes their plates, a name filling a family parameter of a plated draw holds one value per row), and the compiled runtime refuses host data whose shape or element type contradicts it, naming the datum and both shapes. A datum without the plate axis is one value every row shares.
- **Breaking: a vector family's annotation is its event axis.** A draw annotated `w : K` from a vector family, with no axis-role clause and no argument fixing another event size, is one variate over `K` on every path; a Dirichlet or OneHotCategorical draw whose event size nothing fixes is refused at the draw.
- **Breaking: a site or observation listing more over axes than its family's event rank is an independent array** over the leading axes of one variate on the trailing ones, on every path; a matrix-valued family refuses extra axes, and WebPPL refuses the multi-axis plate.
- **Breaking: the runtime compiler refuses a program whose instantiation calls a named computation,** at the step that calls it, whether the template is called directly or drawn from another program; such a program runs as its checked computation.
- **Term, formula, dataset, and program-step models compare by value.** `Term` equality and hashing cover its arguments; `Formula`, `FormulaData`, `FixedColumn`, `DatasetSchema`, and `ChainShape` compare every data field; program steps, Kleisli and arrow wrappers, handlers, `BayesianFit`, and `ParticleLogDensities` compare their live objects by identity and their other fields by value. An array field is compared and hashed through the buffer protocol by its element type, shape, and bytes in logical order, whatever its strides, and the formula models hold read-only copies of their arrays. Copies and pickles keep every field.
- **Breaking: a formula model refuses an array of Python objects.** `Formula`, `FormulaData`, and `FixedColumn` compare their arrays by content, and the bytes of an object-dtype array are addresses rather than values, so such an array is refused by name; pass numeric codes instead.
- **Breaking: `ScanMorphism.log_prob` scores the trajectory it is given,** one state per position, and refuses a final state alone, whose density is a marginal the scan does not compute. `ScanMorphism.reference_trajectory` is removed.
- **Breaking: `LatentRegistry.from_model` refuses a program whose latent sites depend on its input,** one that scans a program cell or calls a program that draws, naming `LatentRegistry.from_trace` as the replacement.
- **Breaking: a scalar family drawn at vector-valued parameters is a variate over their broadcast extent.** With no plate annotation and no axis-role clause, it draws one independent variate per entry, on the checked program, the compiled runtime, and in a scan cell's per-position layout; parameters of different extents are refused at the draw with one located diagnostic naming the draw and both extents.
- **Breaking: a literal Categorical takes one flat vector of class weights,** and a nested list literal is refused by name at compile time.
- **Gallery programs run once per corpus.** Plated gallery examples take one input row, so SVI and NUTS condition on their data once and fit the whole data set the plate declares; the language-model examples score one context per input row, each an independent run predicting its own next token; and the custom priors on the factor and tensor-contraction pages draw one value per input row.
- Expanded intuition throughout the guides, tutorials, examples, semantics, and API reference while stating the assumptions behind formal claims.
- Integrated links and citations into explanations across the documentation; removed repetitive reading recommendations and unused bibliography entries.
- Corrected mathematical claims, model descriptions, and source attributions in documentation and docstrings; recorded citation verification and its remaining limitations.

### Fixed

#### Runtime and scoring

- **`import quivers` works without numpy installed.** The core import path compares model fields through the buffer protocol rather than numpy.
- **Every discrete family samples and scores at its support's dtype.** An unobserved Bernoulli observe site samples and scores its own draws, zero-inflated and hurdle Poisson sites sample, and `OrderedLogistic` scores a vector of responses against a shared predictor; `rsample`, `trace`, and `Predictive` run over every discrete family.
- **A plated discrete draw holds one class index per row.** A plated `Categorical` or `Bernoulli` scores one family term per row and samples one class per row, with literal or drawn probabilities or logits, read as a number or as a subscript.
- **LKJ Cholesky factors are LKJ-distributed in every row.** Every forward LKJ draw (the family's `rsample`, trace and prior predictive, `make_fixed_lkj_cholesky`, the variable-concentration builder, `PlateDraw`, and `LKJCorrelationFactor.rsample`) uses the onion method, shared with the reference sampler.
- **Restricted families draw inside their support at the law of the conditioned base.** Half-normal, half-Cauchy, half-Student-t, truncated-normal, and zero-truncated sites, plated and unplated, draw by inverting the base's CDF over the interval in double precision, or by redrawing a base without an inverse CDF until each entry falls inside.
- **Inline family parameters have the widths their checked types give.** A sampled scalar added to a plate vector beside per-row host data, a plate-row parameter of an inline family, a per-row vector parameter such as a mixture's weights, and a run's scalar parameter each stack at their own width, so a plated observation with shared parameters draws one value per row and forward sampling draws the value `log_joint` scores.
- **A gathered family argument has the width of the value it selects.** `mu[z]` over an event vector or a matrix drawn `[over=...]` reads one entry or one row; a gather indexing more axes than its value has is refused.
- **A list literal fills a vector or matrix family parameter** beside sampled arguments or alone, for Categorical, Dirichlet, MultivariateNormal, LowRankMVN, MixtureNormal, Mixture, OrderedLogistic, OneHotCategorical, and Wishart; a nested distribution or a non-numeric list element filling a value parameter is refused by kind.
- **A let-bound tuple projects by its static position,** on the compiled runtime and in the checked run.
- **An ungrouped marginal whose observation reads the latent beside a literal scores the mixture,** as in `Normal(loc=mu[z], scale=1.0)`.
- **A plated draw reads its parameters along its rows within one run,** so a plate's per-row parameters are its rows and a run's scalar broadcasts across them, and a plated kernel applied to one run's vector reads that vector for every row.
- **An ungrouped marginal's shared parameters stack as one row of their columns,** so a let over the latent beside a sampled scalar reaches the family as two columns of one row, and a let over the latent is typed from its operands.
- **A lifted deduction is scored at one run's parameter draws.**
- **`map` in a program let returns the tensor its checked type names,** for lambdas that return numbers, vectors, a nested map, or a reduction, and a fold over a map runs on the compiled runtime.

#### Inference

- **HMC and NUTS evaluate the target once per leapfrog step,** reusing each step's value and carrying the selected proposal's gradient to the next transition; `PotentialFn.value_and_grad` differentiates under `torch.no_grad()`. Fixed-seed chains are unchanged.
- **Every objective honors its gradient estimator.** `IWAEBound`, `RenyiBound`, `VRIWAEBound`, and `ChiVI` use the estimator they are given, and `RWS` holds its wake-phase draws fixed, so the model term does not move the guide.
- **`AutoDAIS` pairs each draw with its own trajectory's weight,** with both densities in the unconstrained space including the bijector log-Jacobian, so `ELBO` with `AutoDAIS` is a lower bound on the evidence.
- **SVI and MCMC infer the latent trajectory of a scan over a program cell.** The latent registry is built from a trace that reaches every position of the scanned cell.

#### DSL and checking

- **A scan's program cell reads the enclosing program's bindings and scores its observations** at every position against a sequence of observations, on the compiled and the checked path.
- **A scan inside a program gives the compiled runtime and the reference machine the same sites and density.**
- **A parametric program template substitutes its parameters through every let-expression form,** so an indexed let, a method receiver, a collection item, and a lambda or factor body take the caller's names, and score and computation-call steps instantiate too.
- **A host index read inside a program drawn from another program is typed as integral,** so the caller scores and samples it.
- **A free name filling a family parameter of a plated draw is one value per row,** for scalar and vector-valued parameters alike, so per-row standard errors, trial counts, cutpoints, logits, and probabilities score on the compiled runtime.
- **Nested reductions over a factor tensor bind their own rows,** so `sum(sum(t))` means the two lets `u = sum(t)` and `s = sum(u)` on every path.
- **A rule identifier spelled like a declared atom is the atom** on the agenda and the checked search; in a chart-position slot both raise a diagnostic naming the rule, the identifier, and the slot.
- **A deduction whose items are not all spans derives the same goals on the agenda and in the checked search,** following each item's yield rather than a derivation-depth bound.
- **A pure `fold` and computed `map`, `fold`, and `traverse` sources are bound once,** through the new `LetValue` form, so lowering is linear in the collection's length however often the body reads the accumulator.
- **A declaration reports its own diagnostics before the checked module's.**
- **`logsumexp_over` refuses by name an operand that is not a list, a weight that is not a lambda, and a weight value that is not a number.**
- **`qvr migrate` builds each historical parser for the architecture of the interpreter that loads it,** caching each build by grammar fingerprint and architecture, so a migration run under one architecture does not leave a parser another cannot load.
- **A subscript of several index vectors selects one entry per position.** `M[r_idx, c_idx]` with `r_idx` and `c_idx` index vectors over the same rows is `M[r_idx[n], c_idx[n]]` at each row `n`, on a host table and on a matrix the program builds with `factor`, in the checked type, the reference machine, and the compiled runtime.

#### Reference machine

- **`Wishart(scale_tril=...)` scores the matrix the source wrote.**
- **A clamped site of the wrong element type is refused where it enters,** naming the site, the value, and the checked type.
- **A shared host datum is spread across its plate** with `broadcast_shared_data` before validation.

#### Transpile (shared)

- **Every target spells every pointwise math builtin with the reference's meaning, or refuses it by name.** A target calls its own function where it has one and otherwise a definition in terms of other builtins; BUGS and JAGS refuse `digamma`. The pointwise `pow` is each target's own power function.
- **A pure named computation's arguments are bound once,** so the rendered program grows linearly with the depth of a chain of calls.
- **A marginalized latent is enumerated over its declared index object,** or the width of its probability argument, on every target.
- **Two-argument `max` and `min` are pointwise on every target,** and an unrolled factor binder stays an integer, so `ys[max(t - 1, 0)]` reads the clamped entry.
- **One-based targets translate a zero-based index at the subscript itself,** so index arithmetic and value arithmetic are each right on Stan, Turing, Gen, BUGS, and JAGS.
- **A list-literal operand of a plated let is read at the loop's row** on every loop-indexed target.
- **A MultivariateNormal or Wishart written with a literal Cholesky factor renders on every target,** multiplied out as `L L^T`; a factor known only at run time is refused by name.
- **A refusal of one parameter vector per plate row says what the input denotes,** why the target cannot render it, and what to write instead.
- **A gathered family argument is read by the axes its value carries on every target:** an entry of an event vector or a row of a matrix gathered by a drawn class, on Pyro, NumPyro, Edward2 (through `tf.gather` for a tensor index), Turing, Gen, and Church.

#### Stan

- **A let read by a family argument as an event is declared as a `vector`,** and elementwise arithmetic over one-axis operands is spelled on vectors.
- **Real literals keep their decimal point,** so `/` over reals is real division.
- **The lets of a marginalize body are resolved in order** and read at the observation's row, and a two-axis host input is read one row at a time, also inside a typed computation.
- **A named computation's builtins are spelled by the shared table.**

#### PyMC

- **Integer division takes its sign from `pytensor.tensor.sign`.**

#### Pyro and NumPyro

- **A math builtin applied to a constant or an unrolled factor binder receives a tensor.**
- **A list literal in let arithmetic is an array,** so `[1.0, 2.0] * mu` computes elementwise.
- **A sampled vector-valued family parameter is passed through at its shape.**
- **A site plated over several axes is drawn in its declared axis order,** each plate of the nest given its axis explicitly, outermost leftmost, and an argument that already carries the observation's event axes is not broadcast over them again.

#### Edward2

- **A plated observation carries its data and its plate,** so a let or score that reads the observed name reads the data.

#### Turing and Gen

- **Literals keep the type their source gave them,** so real arithmetic on whole-number reals stays in floating point.
- **Special functions resolve** through the `SpecialFunctions` module Distributions loads.

#### WebPPL

- **A let is built at its own rank, one row at a time,** so a scalar let reads a plated observation at its indices and a plated let or observe reads one row.
- **The QIEC runtime rounds a tie to even.**
- **The runtime helpers are grafted only when an emitted expression calls them.**

#### Church

- **Every math builtin is defined in the runtime,** mapped over nested lists.
- **A factor whose body has several axes renders,** read one row at a time, as in the `tree_categorical` example.

#### BUGS and JAGS

- **A row gathered from a factor-built table is read at the loop's row,** so the model compiles.
- **A clamped integer subscript is rebased to the one-based origin.**

## [0.25.2] - 2026-10-11

### Added

- **Pointwise PSIS-LOO is public.** `quivers.diagnostics.loo` delegates to ArviZ on its canonical log scale, supports `pointwise` and `var_name`, preserves every per-observation `elpd_i` and `pareto_k` value, and reports named errors for missing, ambiguous, or unknown log-likelihood variables.

### Fixed

- **MCMC convergence diagnostics follow the modern cross-chain definitions.** `MCMCResult.r_hat` now reports the conservative maximum of rank-normalized and folded split R-hat per coordinate, detecting both location and scale disagreement. `MCMCResult.ess` is explicitly the rank-normalized bulk ESS, with pooled autocorrelation that includes between-chain variance.
- **Model-comparison precision is caller-controlled.** `quivers.diagnostics.compare` exposes ArviZ's `round_to`; `"none"` preserves full numeric precision, integers retain ArviZ's decimal-place semantics, and the option composes with every supported weighting method, `var_name`, and `reference`.

## [0.25.1] - 2026-10-09

### Added

- **Explicit MCMC random streams.** `MCMC` accepts either a reproducible `seed` or a caller-owned CPU `torch.Generator`, derives an independent local generator for every chain, and routes initialization, momentum, NUTS tree direction, multinomial subtree selection, and HMC acceptance through that stream without mutating Torch's global RNG state.

### Fixed

- **MCMC adaptation is independent across chains and runs.** Every chain now starts with fresh dual-averaging, mass-matrix, and adaptation state instead of inheriting the preceding chain's tuned state; reusing an `MCMC` driver also starts a fresh adaptation lifecycle.
- **NUTS reports every divergent subtree.** U-turn termination and divergence are represented separately, divergence propagates from either child at every tree depth, and an ordinary U-turn is not counted as a divergence.
- **MCMC initialization and diagnostics preserve their contracts.** Generated and guide-provided initial positions must be finite before sampling begins, and `MCMCResult.divergence_counts` is an integer tensor containing one post-warmup count per chain.

## [0.25.0] - 2026-10-07

### Added

- **A written, enforced export policy.** The new *Public API and Exports* page of the developer guide states what Quivers exports and from where: every public module declares `__all__`, a public package re-exports the names of each of its modules as the same objects, public signatures name only public types, every class the DSL compiler places in a compiled program is public, and every public name renders in the API reference. `tests/test_public_api.py` checks the import-time rules over every module, and `tools/check_api_reference.py` checks the built site in a new CI docs job, which also builds the documentation in strict mode on every pull request.
- **A supported Python surface for building programs without the DSL.** `quivers.continuous` exports the typed step records a `MonadicProgram` is built from (`Draw`, `Observe`, `Let`, `Score`, and the `Indexed` argument form for gathers such as `mu[group]`), together with every builder the compiler emits: `FixedDistribution`, `MixedInlineDistribution`, the `make_fixed_*` factories, `PlateDraw`, `VectorisedObserve`, `FanOutMorphism`, `MarginalizedFactor`, `reading`, and the family registry. `MonadicProgram.steps` returns a program's records and `MonadicProgram.step_module` the module a draw applies, so a compiled program can be inspected in the same vocabulary it is built from. The programs guide works through one program built both ways and checks that the two score identically.
- **A literal-parameter inline `LKJCholesky`.** `sample L <- LKJCholesky(concentration=2.0)` compiles through the new `make_fixed_lkj_cholesky` factory, and a `PlateDraw` over either it or `LKJCorrelationFactor` draws one Cholesky factor per group.
- The module-level names newly exported under the policy, among them the bijectors, the measure algebra, the deterministic morphisms, the agenda and category types of `quivers.stochastic`, the structural encoder helpers, the transformation and wiring morphisms of `quivers.core`, the arrow instances, the flow transforms and MCMC adaptation helpers of `quivers.inference`, `loo_pit` in `quivers.diagnostics`, and the effect-handler trace, conjugate-solver, and checked-program types of `quivers.effects`.

### Changed

- **`MonadicProgram` takes step records rather than tuples.** A draw is `Draw(names=("x",), morphism=f, args=("a",))` rather than `(("x",), f, ("a",))`, an observe is `Observe(...)` rather than a four-tuple ending in `True`, a let is `Let(name="w", value=fn)`, and a score step is `Score(name="s", score=fn)`. Two draws or observes that bind the same name are an error rather than a silent replacement of the first morphism.
- **Names that collided under a package's namespace were renamed.** The bijectors carry a `Bijector` suffix (`ExpBijector`, `SoftplusBijector`, ...); the family registry functions are `register_family`, `get_family_spec`, and `family_names`; the deterministic builders are `cumsum_morphism`, `softmax_morphism`, and `cholesky_quad_form_morphism`, built on the public `DeterministicMorphism`; the homomorphism singletons of `quivers.core.algebra_morphisms` are `LOG_PROB_HOM` and `MAX_PLUS_HOM`; `quivers.monadic.instances.List` is `ListMonad`; the CLI check result types are `CheckDiagnostic` and `CheckSeverity`, with `check_file` the per-file entry point; `quivers.kernel.install.install` is `install_kernelspec`; the QIEC execution trace recorder is `ExecutionTraceRecorder`, and the static scope checking functions take is the public `StaticScope`; and the transpile renderer context is the public `RenderContext`; and the ordered-logistic morphism a `~ OrderedLogistic` declaration compiles to, which learns its cutpoints, is `ConditionalLearnedOrderedLogistic`, distinct from the `ConditionalOrderedLogistic` that takes them explicitly.
- **Renderer helpers are private.** Each renderer's `render_list` and `render_matrix` helpers are internal, `PyroRenderer.marginalize` takes no private context keyword, and `format_stan` and `turing.render_module` are no longer exported. Renderer methods annotate only public IR types, and the full `ir` and `qiec_ir` vocabularies are exported for renderer authors.
- **`check_monad_laws` checks the monad laws.** It verifies left unit, right unit, and associativity through `pure`, `join`, and `fmap`, and takes the instance and a carrier.
- **`LKJCorrelationFactor` is the normalized LKJ density.** It scores and samples through `torch.distributions.LKJCholesky`, honours `sample_shape`, and accepts flat or square factors.

### Fixed

- **Stacked parameters keep their dtype.** Multi-argument inline parameters, and the log joint that accumulates their densities, stay in the widest floating dtype of their inputs instead of being cast to float32, so a float64 program agrees with a float64 reference to rounding.
- **`OrderedLogistic` is exact in both tails.** A category's log probability is computed as a sum of log-sigmoids and a `log1mexp` term rather than as the log of a difference of sigmoids floored at the smallest normal float, so log likelihoods below about -708 are no longer clamped.
- **`MixedInlineDistribution` checks its declared widths.** The stacked columns must match the widths the parameter specification declares; at most one vector parameter may leave its width unresolved (`None`) and take the remaining columns. An inline `Categorical` or `Dirichlet` reads its parameter as a vector per row, which corrects categorical formula likelihoods that had scored only the first logit column, and an observe whose logits are a plate of per-category scalars, which had scored a one-category distribution.
- **Inline parameters of unknown width are read off their values.** When a binding lacks a known type, the stacked argument values determine its width. Passing a vector-valued `let` to a scalar family parameter thus gives one parameter per coordinate. Literal parameters broadcast against such a vector, and its per-coordinate densities sum to one per row. The GRU, LSTM, and vanilla-RNN language models had drawn every candidate-state coordinate around the first coordinate of its mean; a gather such as `emission_rows[state]` is now one plate row wide rather than the whole plate.
- **A plate over a matrix-valued family sizes its rows by the matrix's element count**, so a `PlateDraw` over a Cholesky-factor family draws and scores whole factors.
- **`loo_pit` matches ArviZ 1.x**, passing `var_names` and returning a dataset.

### Removed

- `check_applicative_laws` and `check_alternative_laws`, which asserted nothing.
- The unused `DirectBernoulli`, `DirectNormal`, and `DirectTruncatedNormal` classes.
- Exports of internal machinery: parser walkers, compiler mixins and their private re-exports, elaboration and lowering helpers, program-encoding constants, the CLI subcommand `main` functions, and `commit_id_for`.

## [0.24.0] - 2026-10-03

### Changed

- **Distribution-family construction is keyword-only.** Every QVR family application now names one complete parameter schema, such as `Normal(loc=mu, scale=sigma)`, `Dirichlet(concentration=alpha)`, or either `Categorical(probs=weights)` or `Categorical(logits=scores)`. Parameter names are structural syntax-tree nodes, are preserved through parsing, emission, validation, eager execution, QIEC elaboration, and transpilation, and are reordered only at positional target-API boundaries. Ordinary computation and morphism application remains positional. `qvr migrate` names legacy family arguments and gathers formerly splatted categorical and Dirichlet values into their vector parameter.

## [0.23.0] - 2026-09-23

### Added

- **Identified categorical formula models.** `family="categorical"` now infers contiguous response labels, takes category zero as the reference, and emits class-specific fixed and non-centered random effects over the remaining `K - 1` logits. External neural predictors may return either reference logits or a full `K`-logit matrix.
- **Configurable finite-mixture regressions.** `family="mixture"` accepts any integer `mixture_components=K` with `K >= 2`, shifts all Gaussian component locations by the formula predictor, and learns shared softmax weights, sum-zero component offsets, and positive component scales. An orthonormal Helmert basis maps `K - 1` free contrasts into the sum-zero `K`-dimensional subspace without a redundant direction; under the default isotropic Normal priors, the induced distributions are permutation symmetric. The likelihood integrates component assignments rather than adding discrete latent sites.

### Fixed

- **Scalar formula families match their documented parameters.** Gamma converts mean and shape to concentration and rate, Beta converts mean and precision to two concentrations, Student-t uses `(df, loc, scale)`, and zero-inflated and hurdle Poisson use `(zero_probability, rate)`.
- **Derived mixture vectors retain their component width.** The multi-vector inline likelihood reads the width of transformed weights and locations from the indexed component draw. Formula-generated mixtures can thus run under SVI and MCMC.
- **Python transpilers lower softmax on the category axis.** Pyro, NumPyro, PyMC, and Edward2 emit their native softmax with `dim=-1` or `axis=-1`, allowing generated categorical and mixture formulas to cross those target boundaries.
- **Fitted QVR source preserves prior configuration.** `BayesianFit.qvr_source` and `dump_qvr` now re-emit the fixed, random-scale, and named prior overrides used for the fit.

## [0.22.0] - 2026-09-23

### Added

- **Formula-compiled ordinal mixed models.** `family="cumulative"` now learns an identified ordered cutpoint vector from positive spacings. `thresholds_by="group"` gives each level partially pooled spacing deviations, gathers its centered cutpoints per response row, and composes with the formula's fixed and random effects.
- **Differentiable external predictors.** `fit(..., predictor=module, predictor_data=tensor, method="svi")` adds a PyTorch module's per-row output to the formula linear predictor and optimizes its parameters jointly with the QVR program and variational guide. Emitted QVR exposes the attachment as the explicit `neural_eta` host input; frozen predictors also work with HMC and NUTS.
- **True binomial formula likelihoods.** `binomial_trials` accepts either one positive integer or a per-row data-column name and emits `Binomial(total_count, probs)` rather than treating binomial as a Bernoulli alias.

### Fixed

- **Formula-family parameter semantics.** Cumulative formulas pass ordered cutpoints to `OrderedLogistic`. Negative-binomial formulas convert their mean and concentration to QVR's `(total_count, probs)` convention with `probs = mu / (mu + disp)`.
- **Impossible log-probability cells have finite gradients.** `LogProbAlgebra.join` retains `-inf` for an all-`-inf` reduction and defines its gradient as zero instead of inheriting `NaN` from `torch.logsumexp`.
- **The ArviZ dependency matches the DataTree API.** The `diagnostics` and `formulas` extras now require ArviZ 1.0 or newer, the first stable line matching the adapter's `xarray.DataTree` contract.

### Changed

- **Binomial's inline family signature is explicit.** Runtime and generated programs share the two-parameter `Binomial(total_count, probs)` surface; the conditional morphism continues to learn probabilities for its configured trial count.

## [0.21.0] - 2026-09-22

### Fixed

- **Nullary logical-form constants match deduction patterns.** Inline and TSV-backed lexicons now encode a declared nullary constant as `("atom", name)`, the same representation the rule compiler emits. A rule such as `span(I, J, QNP, App(every_q, P))` therefore matches an LF constructed from the lexical constant `every_q`.
- **Complex TSV logical forms parse through the current grammar.** File-backed lexicons use a valid synthetic QVR module before applying the same constant tagging, binder alpha-renaming, and scope validation as inline lexicons.

### Changed

- **Deduction terms use discriminated public leaves.** A bound LF variable is now `("var", canonical_name)` rather than `(canonical_name,)`; a nullary LF constant is `("atom", name)` rather than `(name,)`; and applications remain `(constructor, *arguments)`. Consumers that inspect chart tuples should migrate one-tuple leaf checks to the corresponding tag. `atom` and `var` are reserved in deduction `atoms` declarations.
- **The Montague NLI example factors syntax from quantificational force.** `every` and `some` share one `Det` category and one determiner-composition rule; sentence rules distinguish them by matching their nullary LF constants.

## [0.20.1] - 2026-09-22

### Fixed

- **Finite traversals cross the probabilistic target boundary.** The program-plan walker reassociates the nested QIEC binds produced by a fixed `traverse`, so sequenced collection calls inside `program` bodies transpile to all eight dynamic targets. The lexical-uncertainty RSA example now transpiles completely to Pyro and NumPyro rather than stopping at its state-likelihood traversal.
- **Checked integer values retain their target type.** `int(real_value)` renders as a real-to-integer cast on Pyro, NumPyro, PyMC, and Edward2 instead of failing during Python target emission, and integer-typed QIEC literals render as integer tokens rather than floating-point tokens. Tensor indices produced by finite traversal therefore remain valid target-language indices.
- **Target-aware tooling validates the executable plan.** `qvr check --target`, the REPL, and the LSP now derive the probabilistic plan after QIEC capability analysis and report plan-level refusals such as a non-log-sum-exp marginalization before `qvr transpile` is run.

## [0.20.0] - 2026-09-21

### Added

- **Checked finite collection expressions.** `map`, `fold`, `length`, and `logsumexp_over` now lower from the shared pure-expression surface to typed QIEC terms. `traverse` sequences a named computation across a tensor with a fixed leading extent, preserves source order and call provenance, and joins the callee's effects into the enclosing row. A local pure binding may name a lambda reused by these operations. `filter` remains available to the eager PyTorch evaluator and is rejected under `qiec-collection:filter:dynamic-shape` because its value-dependent result length is not a fixed QIEC tensor shape.
- **Collection documentation and executable examples.** The QVR reference, program guide, formal semantics, and a finite-grid Bayesian tutorial state the pure/effectful distinction, shape rules, diagnostic boundary, and backend support. The tutorial source is checked and runnable through the reference machine.

### Changed

- **Multiline delimiters use a hanging-indent form.** Nonempty parenthesized, square-bracketed, and brace-delimited lists may place one trailing-comma-terminated item per indented line. Calls, QIEC static applications and requests, constructor values, list literals, and indices share this grammar. The source protocol advances to `qvr-source/v0.20`; the QIEC and JSON ABIs remain `qiec-core/v1alpha1` and `qiec-json/v1`.
- **Let-expression analysis is exhaustive and binder-aware.** Free-name collection, recursive walks, and capture-avoiding substitution share one implementation across program elaboration, native compilation, QIEC lowering, and dependency resolution. Newly introduced AST variants therefore fail explicitly instead of disappearing from one of those passes.
- **Incomplete program elaboration is an error.** `qvr check`, the LSP, and entry lookup report `qiec-program-gap` when a source program cannot enter the checked module. Native-only builtins no longer make the checked path appear successful.
- **Builtin capabilities have one registry.** Eager implementations and arities, purity, shape action, checked QIEC form, and execution routes are recorded together. Native-only calls report `qiec-builtin:host-only`; eager execution no longer drops additional call arguments.
- **Collection calls highlight consistently.** Pygments, the REPL/TUI, tree-sitter queries, and the packaged VS Code grammar classify the checked collection operations as builtins.
- **The v0.19 grammar is frozen in the migration chain.** Its released parser and schema identity now sit between v0.18 and `HEAD`; the new hanging-delimiter grammar has its own verified `HEAD` snapshot and a validating, byte-preserving v0.19 migration hop.

## [0.19.0] - 2026-09-19

### Added

- **QVR v0.19 indexed families and algebraic effects.** The typed QIEC surface adds closed index sorts, indexed-family constructors, heterogeneous static telescopes, parameterized effect interfaces, lexical instances, open effect rows with `lacks` constraints, handler contracts with resumption grades, and checked `return`, `perform`, `bind`, `handle`, and indexed-case computations. Type binders shadow same-spelled primitive types, and effect-interface applications instantiate `Effect` binders under the same lexical kinding rules.
- **A stable indexed-effect kernel.** QIEC modules lower through Didactic's exact `qvr-source/v0.19` to `qiec-core/v1alpha1` route, serialize through the deterministic `qiec-json/v1` allowlist, and execute under a reference evaluator with deep lexical handlers. Deserialization validates every allowlisted field recursively, and module validation checks closed effect instances, request provenance, and escaped static variables. Runtime callables and mutable resources remain process-local attachments.
- **QIEC-aware developer tooling.** `qvr run` executes named computations with checked JSON arguments, closed static specializations, explicit runtime-provider configurations, and stable traces. The REPL and TUI expose the same boundary through `:run`, `:runtime`, and `:detach`, and the TUI status bar shows the active runtime and last result. `qvr check --target`, `qvr lsp --target`, `workspace/didChangeConfiguration`, and the VS Code `qvr.transpileTarget` setting provide live target-capability diagnostics. These surfaces also share QIEC symbols, completions, source ranges, and stable diagnostic codes. The Pygments and tree-sitter highlighters recognize the same v0.19 surface. The panproto migration chain gains a validating, byte-preserving `v0.18.0 -> HEAD` hop because the new grammar is additive.
- **A complete v0.19 documentation track.** The QVR reference now covers indexed families, effects and handlers, computations, probabilistic-program elaboration, generated parser and structural graphs, entry execution, runtime providers, LSP behavior, transpilation, and grammar ownership. Five executable tutorials develop the new features from indexed recursion through target-aware release checks. The examples gallery gains a feature map, checked-runtime paths for the schema parser and term autoencoder, and an integrated Amortized Bayesian Semantics case study combining parser search, structural attachments, indexed missingness, the measure algebra, an authored handler, hierarchical effects, and grouped exact marginalization.

- **Programs are computations.** A `program` elaborates to a named computation over the module's canonical `random` and `score` instances: its data, observations, and fibrations are typed parameters, `sample` and `observe` steps perform `Random.sample` and `Score.add`, plates are typed tensor shapes, and a `marginalize` block is a helper computation enumerated under the prelude's enumeration handler. The module records each program as a `ProgramEntry`, `run_program` scores a program's log joint on the reference machine, and a program body binds a named computation's result with `let x <- helper(args)`, draws from another program with `sample x <- sub` or `sample (a, b) <- sub` (each name one component of the pair the program returns), while a computation calls a program by name.
- **Literal family arguments fix a kernel.** A declaration such as `morphism prior : A -> R ~ Normal(0.0, 1.0)` now denotes that same input-independent family on the torch runtime and the QIEC reference machine. It carries no learned lookup table; a bare `~ Normal` continues to request an input-conditional parameter source.
- **Schema chart parsers are computations.** A `parser(...)` definition over declared schemas and bundles elaborates to a finite category item family, lexical and rule weights, a goal-directed recursive derivation, and a `Search`/`Weight` entry computation. `run_deduction` gives the same inside score as the classic `InsideAlgorithm`, including the bounded unary closure, and transpile targets refuse the executable parser under `qiec:capability:search` rather than treating its declarations as inert metadata.
- **Structural autoencoders are typed call graphs.** A structural signature becomes an opaque term family indexed by its declared sorts. Encoders, decoders, and decoder negative log likelihoods become typed `Compute` computations, while a reconstruction loss calls the encoder and decoder computations and returns a `LogWeight`. `Program.run` registers the compiled PyTorch modules with the provider. It validates their results and preserves their autograd graph. The resulting loss agrees exactly with the classic registry. The modules are registered under stable source-derived names so optimizers and checkpoints see every parameter. Targets without those attachments refuse the named computation under `qiec:capability:neural-attachment`.
- **Open input extents are static parameters.** A program input whose shape no plate or annotation fixes, such as the concentration vector of `sample probs <- Dirichlet(alpha)`, is typed over an index variable the program's computation binds, so the entry point records one `Nat` binder per open extent, a run reads each extent off the data, a call step from another program takes the extent as its own, and an authored computation names it with an index literal: `prog[3](alpha)`. Integer literals are admitted wherever a static argument fills a `Nat` binder.
- **The reference machine scores every family.** The reference distribution backend implements all fifty-two families of the semantic registry in plain Python, the matrix and compositional ones included, with each density held to the torch definition the transpile probes use; a program using any registry family runs end to end on the reference machine.
- **The program protocol carries the computation graph.** `QVR_PROGRAM_PROTOCOL` gains vertex kinds for effect interfaces and their operations, lexical instances, handlers and their clauses, named computations and their parameters, and program entry points with their parameters and sites, joined by `instance_of`, `handles`, `row`, `calls`, `performs`, `installs`, `body`, `random`, and `score` edges. `extract_program_schema` writes the checked module beside the object and morphism declarations, so a mixed module diffs as one call graph.
- **Effect handlers are lexical kernel handlers.** A `MonadicProgram` runs on the reference machine as the kernel computation `program_kernel` encodes it to, whose draws are `Random.sample` requests on the program's `random` instance and whose densities are `Score.add` requests on its `score` instance, with torch tensors as host values. Every `EffectHandler` on the stack installs a prelude handler of one of those instances, so `clamp`, `do`, `scale`, `mask`, `block`, `replay`, `lift`, `collapse`, the reparameterizations, and the trace compose by the kernel's own rules: a handler of `random` sees a site before any handler outside it and sees the outer answer flow back, and every handler of `score` transforms every density on its way to the accumulator. A trace reads each site's density from the contributions that reached the accumulator under the site's provenance, and records the morphism the program declares beside the sampleable actually drawn from. The prelude gains the `Compute` and `Param` interfaces and the `draw_scoring`, `intervene`, `reweight`, `block`, `compute`, and `param` handler factories the stack is built from.
- **The measure algebra is a family.** `Restrict` (also spelled `Truncate`), `Normalize`, `PointMass`, `Mixture` over a heterogeneous component list, `Transformed` (also `Pushforward`) over a named bijector chain, and `Independent` are registry families with reference densities and log masses, and the classic operator forms elaborate through them; an integer atom beside an integer family, `Mixture([0.3, 0.7], [PointMass(0), Poisson(rate)])`, samples an `Int`. `ZeroInflatedPoisson`, `HurdlePoisson`, and `ZeroOneInflatedBeta` join the registry.
- **Grouped marginalization in full.** A `marginalize` block elaborates with its `reduction` (`logsumexp`, `sum`, or `mean`), a product group `[over=[G, H]]` with the product fibration `[via=[g, h]]` flattened row-major, and nesting: a grouped block inside a grouped block adds one aggregate per group position to the enclosing group's weights, its group either identified with the enclosing one position by position or a product refining it, whose aggregates and enclosing-group-shaped arguments are carried along the projection. A `sample` inside a block that reads nothing the block binds is drawn once before it. A vector family's spread literals, `Dirichlet(1.0, 2.0, 3.0)`, gather into its one parameter, and a single literal is the symmetric parameter at the dimension the plate or the program's codomain fixes; a `: A` annotation beside an `over` clause is the batch plate. The classic compiler accepts an indexed class prior, `Categorical(theta[z])`, in a grouped block and host-data product fibrations, and reports its own diagnostics before the elaboration's.
- **One lowered root.** `Lower` derives a program's target plan from its checked computation rather than from the source steps: a `Random.sample` request is a draw, a scored density at an observation an observation with its fibration, a pure binding a deterministic node, another scored weight a score, and a marginalization helper's scored call an integration scope, each with the support and plate read off the module's types, and the inputs are the entry point's parameters, named by the axes the elaboration recorded. `IRProgram` carries the checked `IRQiecModule` as its `module` beside the plan, the renderers place the module's other computations with `render_computations_dynamic` and `render_computations_static`, and the transpile boundary is the lowering itself. A program the elaboration has no computation for is refused under the kind its gap names; an unknown call in a `let` is refused (`let:call:unknown:<name>`) rather than emitted as an unresolved name, and a lambda binding leaves no node since the elaboration inlines its uses. Program parameters record their axis names. `sum` and the other reductions of a tensor of rank two or more reduce along the last axis, as the torch runtime does; a `marginalize` over `ContinuousBernoulli` or `RelaxedBernoulli` enumerates the hard atoms under the Bernoulli masses, one latent per element of an annotated axis, as the torch runtime does; `Pareto` binds `scale` before `alpha` and the relaxed families take their `temperature` first, as the torch constructors do; a zero-rate `Poisson` is a point mass at zero.
- **Scans are recurrences.** A draw from a chain with `scan(cell)` expands to a step program that draws the chain's elements before the scan at one position and applies the cell, and to a let `scan(step, xs)` over the chain's input, which elaborates to a recursive helper computation over the positions of an open extent the program binds; the step's sites are reached once per position and `run_program` replays a site's `n`-th occurrence from the value keyed `"<site>@<n>"`, so the reference machine scores the trajectory the torch runtime's `ScanMorphism` scores. A kernel morphism's heads follow the torch runtime's parameterization for every family it supports, a scalar family applied to a vector draws one coordinate per entry, and a program called with its domain arguments alone passes its remaining inputs through the caller. Every gallery model but the program templates elaborates in full; the transpile boundary keeps refusing scans.
- **Network kernels are computations.** A draw through a morphism carrying `[param_source=mlp]` elaborates to the family with its heads read off the last of a chain of affine maps under `tanh`, the hidden widths taken from `mlp(a, b)`, `hidden_dim`, or the default two layers of sixty-four; the layers' weights and biases are typed program inputs whose shapes match the torch runtime's `MLPSource` layer by layer. An embedding morphism, `[role=embed]`, elaborates to a Normal kernel over its finite domain reading a table of centres and log scales. A kernel under a plate applies its map at every row, so an unbound conditioning name becomes a per-row data input. A step drawing from a composite expands into one site per factor: `fan` over a `[replicate=k]` morphism draws through each replica and bundles the draws, a kernel conditioned on a bundle reads its rows in order, `stack` composes copies declared afresh with parameters of their own, and a tensor product's branches at the head of a chain read their own factors of the program's domain, and the chain's head conditions on the row the step wrote. The neural gallery models elaborate and run on the reference machine, whose site densities agree with the torch runtime's morphisms.
- **Deductions are computations.** A `deduction` elaborates to a closed item family, a recursive derivation computation, and an entry that answers the inside weight of the goal in the declared semiring. Rules become branches of the derivation: it chooses an axiom or a group of rules of one premise shape on the module's `Search` effect, derives each premise by recursion, matches it by `case` analysis with the family's structural equality for shared pattern variables, instantiates the conclusion, and adds the rule's weight on a `Weight[K]` instance; a failed match performs an empty choice. Learned weights are read through a `Param` instance under the names the agenda engine keys its parameters by, a span-shaped system derives by span, and any other takes its axioms and their weights as input. The entry handles the weight instance with a collecting handler and the search with a handler that resumes once per alternative and combines the shots by the semiring's addition, so the reference machine gives the number the agenda engine tabulates, in every semiring. A program calls a deduction with `let chart = parse(D, sentence)` and scores `chart.goal_weight()`; `run_deduction` runs one on the reference machine and `deduction_item` builds its items. A foreign clause may resume in tail position with `TailResume`, which the collecting handler does so a search inside its scope may resume any number of times, and a collecting handler configured `forkable` gives each shot its own total. An integer operand beside a real one is converted in a program or computation body, the kernel term carrying the conversion. The agenda engine's non-learnable entries and rules contribute the semiring's one, so its Boolean and counting charts hold.
- **Programs call computations on every target.** A program that binds a computation's result, `let c <- noisy(b)`, transpiles to each of the eight host-language targets as a call in the model body: the plan inlines a pure callee whose body is a chain of bindings, and renders every other call against the callee's generated entry point with the program's `Random` and `Score` instances bound to a native operation table built from the host's own primitives, so a draw inside the helper is a site of the model under the helper's label and a scored weight is a term of the joint. Pyro, NumPyro, PyMC, Edward2, Turing, Gen, WebPPL, and Church score a model calling an effectful helper to the reference machine's joint, the probe images checking each. The Python bridges spell the scalar primitives in the host's own library, so a helper's arithmetic on a drawn value stays on the host's array. Stan defines a needed pure computation as a user-defined function, with scalar primitives, conditionals, calls, and recursion, and calls it as a transformed parameter; BUGS and JAGS refuse a call as `call:graph:<callee>`. A static target is judged by the computations the program's calls reach, and defines every computation it can represent; one the program never calls and the target cannot represent is left out of its output.
- **The WebPPL runtime is WebPPL.** The QIEC runtime a WebPPL program carries is written in WebPPL's functional subset, with recursion for its loops and the global store for its serials, ambient handler stack, and handler cells, so a generated program compiles and runs under the `webppl` command line, inference included, and the runtime tests run it there. A WebPPL host attachment holds a mutable binding in a global-store cell named by its `cell` field.
- **Every target scores a `score` step.** Edward2 and Gen, which have no factor primitive, trace a scored weight as a choice of a one-point distribution whose log density is the weight, Gen under the `:qvr_factor` address namespace, and their probes read it as a term of the joint. Gen also marginalizes: its emission is the Turing renderer's, the per-row draws stacked into matrices and the reduced weight traced as a factor, and `lda` and `zip_regression` score the reference joint on Gen. Church binds a scored weight under its name before adding it.
- **Julia shapes follow the plan.** Turing and Gen read whether a binding is per-element off the plate the plan gives it, which the elaboration reads off the binding's checked type, rather than off the sites that read it, so a scalar binding a plated observation reads, `cell0 = cell_score[0, 0]`, is one value shared across the rows; BUGS and JAGS write a plated list binding, such as a case table over a finite object, one cell per relation.
- **One entry-point invocation.** A checked module's executable entry points are its `define` computations and its programs, listed by `entry_points` and invoked by `invoke_entry`, which `qvr run`, the REPL's `:run`, `Program.run`, and `Compiler.entry` share, so an entry validates its arguments, selects its providers, traces, and fails with the same `qiec-run-*` codes however it is reached. A program runs forward on the reference machine through `sample_program`: the sites given with `--site` are replayed and scored, every other site is drawn and scored under the core provider's `draw-scoring` handler kind, its parameters are given positionally or by name with `--data`, and `--seed` seeds the reference generator the draws use; the run reports the program's value and its log joint. `qvr run FILE` with no entry name, or `:run` alone, lists the entry points with their signatures. Each invocation owns its observations, parameters, generator state, score accumulator, and trace, and no handler stack outlives a call.
- **Programs run on the reference machine.** `MonadicProgram.rsample` and `MonadicProgram.log_joint` run the program's kernel encoding under the active effect handlers, so the joint `log_joint` reports is the one `trace` accumulates; each host step is encoded over the values it reads, a step closure declaring its names through `reading`, and every handler a run installs resumes in tail position, so a program's encoding and its evaluation grow linearly with its length. A program a host step runs in turn is a separate invocation the enclosing run's handlers neither observe nor condition. A program that calls a named computation compiles to a `CheckedProgram`, whose `rsample` and `log_joint` are the module's own `sample_program` and `run_program` on its entry point. A deterministic morphism drawn as a step is contracted against its input as an `apply` step of the encoding.
- **Nested grouped marginalization scores as stated.** An inner grouped block contributes one aggregate per position of its plate to the enclosing block, identified with the enclosing plate position by position or summed along the projection from a product plate onto it, as `programs.md` §2.7 states; `marginalize_grouped` returns the per-group aggregates under `per_group=True`. A nested plate of another extent is refused at compile time.
- **Every target keys a grouped block by group.** A `marginalize` block whose observed rows fibre into its groups through a `via` index sums each atom's per-row log-likelihoods within the group before the reduction over the atoms, as `programs.md` §2.7 states, on Pyro, NumPyro, PyMC, Edward2, Turing, Gen, WebPPL, Church, and JAGS, which selects a group's rows through an identity matrix subscripted by the fibration and adds the per-group density through the zeros trick. BUGS refuses such a block (`marginalize:grouped-fibration`) and every scope that is no categorical mixture (`marginalize:no-collapse`), since the language has no statement that adds a free log-density to the joint and a declared latent would denote a measure on a larger space than the source integrates. Church integrates a marginalized latent out through its runtime's `log-sum-exp`, `group-sums`, and `factor`, binds each observe and factor under a name so a definition may follow it in the body, and binds a call's static environment and local aliases once per body.
- **Static arguments parse in the kernel's form.** `parse_static_arguments` reads `n=S(S(Z))` as the index term a checked type carries, a nullary constructor being the sort's literal, so a specialization at a user index sort validates the values the module's own constructors build; a diagnostic names an escaping local instance by its source name.
- **A program draws from a program.** `sample theta <- school_effects(0.6, School)` and `sample (u, v) <- sub` run the program in place: the objects and scalars the draw names substitute for the program's template parameters, each name the program binds is renamed under the binder (`z` becomes `theta$z`, the returned name becomes `theta`, a pattern's names take the returned names positionally), and every target spells a renamed site with `__` (`theta__z`), since no target admits `$` in an identifier. A program over object parameters is itself a computation whose telescope binds one index variable per object, listed and invocable as an entry point with its statics; `let h <- cell(x, h_prev)` calls a program as the computation it is, which the plan refuses (`qiec:call:program:<name>`) since the callee's sites are its own. A morphism parameter takes a declared morphism at the draw, `with_prior(Subj, my_prior)`, the template's steps drawing through it; such a template is no entry point of its own, a morphism being no static argument. A plate over a finite object drawn through a kernel on that object conditions each row on its own element. A `score` step on JAGS binds its zeros-trick carrier in the emitted `data` block, and the BUGS probe binds the carrier at the host boundary.
- **One check path on every surface.** `qvr check`, a REPL `:load`, the TUI's diagnostics panel, and the language server report call-graph, row, handler-body, recursion, and target-capability errors with the same codes and positions, and a row or type in a diagnostic renders in the surface spelling with the instances' source names (`!{random : Random}`) rather than as a dataclass. The REPL's `:type` resolves an operation through its interface or an instance with the instance's static arguments substituted, `:kind` and `:effects` reach the prelude's interfaces, `:effects` prints a computation's inferred row after call expansion and a program's checked row, completion offers a prelude instance's operations, and the TUI status bar names the last entry point with its kind, value, and log joint, or a failed run's diagnostic code. `:set target=` and `qvr repl --target` report a transpile target's capability diagnostics on load, as `qvr check --target` does.
- **Calls and clauses in the language server.** Hovering a call shows the signature the call instantiates its callee at and the callee's inferred row; hovering a request's operation shows the instance's instantiated signature above the interface's; a computation's hover carries its inferred row. `textDocument/rename` and `prepareRename` rename a declaration at every reference and refuse prelude names; document symbols nest a computation's parameters, locals, scoped instances, branch binders, and call sites, a handler clause's binders and calls, and a program's steps; a clause's binders resolve inside the clause alone. A configuration change re-runs only the capability pass over the already checked module. The REPL and TUI highlighters take their token classes from the Pygments lexer, which marks a clause's operation and a call's callee as functions, a resumption grade as a number, and a handler option key as a keyword; the tree-sitter query and the TextMate grammar agree on the same corpus.
- **Distributions, tensors, and sites are values.** Applying a family of the semantic registry builds a typed `Sampleable`, a list literal is a `Tensor`, `site("x")` names a sample site, and `log_prob(d, x)` is a `LogWeight`; a construction may be plated over batch and event axes with parameters broadcast along them. The pure expression layer gains elementwise math over tensors, whole-tensor reductions, last-axis operations, `factor` comprehensions, gathers, segment sums, kernel matrices, affine parameter maps, and table-indexed parameter maps, which a kernel over a finite domain reads its heads from at the element the program is applied to. Every dynamic transpile target spells a first-class distribution in its own library with that target's parameterization conventions, and probe images check each host's log density against the registry.

### Changed

- **`Horseshoe(scale)` is refused by every transpile target.** The family denotes the marginal of a normal draw over a half-Cauchy local scale, which has no closed form and no library distribution on any target. Each target refuses the family with a diagnostic naming the explicit `tau * lambda * z` decomposition, which every target expresses and the gallery already uses. The torch runtime and the reference machine score the marginal itself.
- **Effect declarations are unversioned source contracts.** An `effect`
  contains only its name, static telescope, and operation signatures. QIEC ABI
  and package compatibility remain external to authored QVR declarations.
- **Indexed declarations use Didactic's GADT API directly.** QVR families and constructors are projected through Didactic's public `GADT` API and compiled by Panproto before the QIEC-specific checker completes the exact lowering route. QIEC retains stable identities, effect rows, and the distinction between uniform family parameters and refinable indices.
- **The current QVR grammar ships with Quivers and loads fail-closed.** Editable checkouts use their generated `grammars/qvr/src`; wheels carry the same generated parser source. `panproto-grammars-all` continues to provide the eleven transpiler-target grammars but is no longer the QVR source of truth. Panproto validates persisted historical objects against the enum payload read from disk, so the migration chain retains its content-addressed fixture identities without rewriting stored hashes. The floors move to `didactic>=0.17.1`, `panproto>=0.74.4`, and `panproto-grammars-all>=0.74.4`.
- **Platform wheels load QVR without a host compiler.** Each Linux, macOS, and Windows wheel contains a native current parser plus native libraries for every packaged migration snapshot. Source-binding manifests cover the generated parser and tree-sitter metadata as well as the library bytes; a missing or inconsistent pair fails closed. Source distributions and editable grammar development still compile during build or into the development cache, but an installed platform wheel does not compile on first parse, highlight, or migration.
- **Probabilistic transpilers execute the QIEC boundary.** Pyro, NumPyro, PyMC, Edward2, Turing, Gen, WebPPL, and Church emit named QIEC functions through corresponding stable-ID ABI implementations, including lexical handlers, effect requests, indexed cases, attachments, and checked resumption grades. Target reparse, external-syntax, and available-runtime execution tests exercise these implementations without claiming an equivalence proof. Stan admits closed, monomorphic, effect-free scalar computations of bindings, primitives, conditionals, calls, and recursion, with named `Bool`, `Int`, and `Real` value parameters; BUGS and JAGS admit parameterless `Return`/`Bind` computations. A computation the target lacks a feature for receives feature-level diagnostics.
- **The transpiler has one renderer path.** The unused PyMC-only AST adapter and the public `SchemaTransform` / `realize` exports are removed; every target enters through the registered Module → IR → renderer boundary.

## [0.18.0] - 2026-09-10

### Added

- **Transpilation to eleven probabilistic programming languages.** `transpile(module, target=...)` emits a parsed QVR module as source for BUGS, Church, Edward2, Gen, JAGS, NumPyro, PyMC, Pyro, Stan, Turing or WebPPL; `available_targets()` lists them. This release adds the per-target renderers to the existing intermediate representation and lowering. `available_targets()` now returns all eleven names. The emitted program denotes the same measure as the QVR module, up to a point-independent additive constant that reflects the target's base measure, and [`docs/transpile-support.md`](https://github.com/quivers-dev/quivers/blob/main/docs/transpile-support.md) records the measured constant for every cell that carries one.
- **A construct the target cannot express is refused rather than approximated.** `UnsupportedConstruct` names the construct, says why the target has no form for it, and gives the ways to write the model that do transpile. The message is prose assembled from the module's own AST; the structured tag that identifies the rule is still carried for programmatic dispatch. Two classes of refusal appear. Some constructs no backend expresses, `scan(...)` among them: a scan denotes one draw per sequence position over intermediate states the program never names, over an axis that arrives with the data, so there is no loop bound to emit and no name to bind the states to. Others are target-specific, and each turns on a measure the target cannot represent rather than on effort: Gen has no way to add a free log-density term to a trace, so it cannot integrate a `marginalize` at all, and BUGS, Church, Edward2, JAGS, PyMC and Turing cannot express the accumulated reduction an ungrouped `marginalize` denotes.
- **`qvr transpile` on the command line and `:transpile` in the REPL.** The subcommand takes a `.qvr` file with `--to <target>` or `--to-all`, and the REPL command completes on the available target names.
- **`ConditionalBetaBinomial` and `ConditionalHalfStudentT`.** Conditional forms of two families whose unconditional versions were already available, for counts with overdispersion and for positive scales with heavy tails.
- **Measured transpilation support for every backend.** [`docs/transpile-support.md`](https://github.com/quivers-dev/quivers/blob/main/docs/transpile-support.md) reports all 46 gallery programs and all 46 construct fixtures across all 11 backends. It distinguishes constructs no backend supports from target-specific refusals and records each raised message. A test regenerates the page and requires the committed copy to match byte for byte, so changes to measured support require a matching page.
- **Per-backend correctness notes and an architecture guide.** [`docs/semantics/transpile-correctness/`](https://github.com/quivers-dev/quivers/blob/main/docs/semantics/transpile-correctness/) states, for each target, the measure its emitted program denotes and the base measure that separates it from the QVR reference. [`docs/semantics/transpile-architecture.md`](https://github.com/quivers-dev/quivers/blob/main/docs/semantics/transpile-architecture.md) describes the lowering and the renderer surface.
- **Five gallery examples.** A beta-binomial A/B test, a half-Student-t hierarchical model, a Kumaraswamy bounded-outcome model, an LKJ-Cholesky correlation model, and a logistic-noise regression.

### Changed

- **An ungrouped `marginalize` reduces over the body, not over each row.** A block that carries no index and no `over =` clause declares one latent, and the rows of a plated `observe` inside it are conditioned on that single draw, so its density accumulates the rows before reducing over the latent ([`programs.md` §2.6](https://github.com/quivers-dev/quivers/blob/main/docs/semantics/programs.md)). The compiler reduced each row on its own and summed, which gives every row a draw the source never declares; on the gallery's `hmm` the two differ by 1.5 nats at the ground-truth point and the difference moves with the data. Log densities of ungrouped marginalize models change accordingly. A block that carries a grouping plate is unaffected.
- **The vanilla-RNN transition is explicit.** `vanilla_rnn_lm` previously hid its transition in a morphism carrying `[param_source=mlp]`; the model-internal weights prevented every backend from transpiling it. The cell is now a program with a declared step. Its update uses one linear parameter map followed by an affine transform of a `LogitNormal` draw; the previous version used a two-hidden-layer network.

## [0.17.0] - 2026-07-22

### Added

- **A zero-one-inflated beta family for proportions that pile up at their endpoints.** Rates, shares, and probabilities are frequently recorded with exact zeros and ones. A beta component has no point mass at either endpoint, so it cannot assign positive probability to these boundary observations. `ZeroOneInflatedBeta(mu, phi, zoi, coi)` mixes point masses at 0 and 1 with a beta on the open interval, taking `zoi` as the probability that an observation is an endpoint and `coi` as the probability that such an endpoint is 1. The continuous part uses the mean-precision parameterisation, so `mu` remains the mean of the beta component and `phi` its precision. The formula frontend names it `zero_one_inflated_beta`, with a logit link on the mean and on both inflation probabilities and a log link on the precision.

## [0.16.0] - 2026-07-15

### Changed

- **A kernel's parameter source defaults to a linear map.** A morphism declared `f : X -> Y ~ Family` over continuous spaces reads its distribution parameters from a single `nn.Linear`, which is how its arrow reads. A model whose parameters depend nonlinearly on the input requests that with `[param_source=mlp]`, so the fact appears in the source instead of in a default: previously every such kernel carried a two-hidden-layer tanh MLP, and a `Real 1 -> Real 1` kernel silently held 4418 weights. The gallery is now what it says it is. `linear_gaussian_ssm` is linear, and an LSTM, GRU or vanilla-RNN gate is one matrix under a cell whose nonlinearity is the sigmoid its program body applies. `deep_markov`, the VAE's encoder and decoder bodies, the transformer and seq2seq feed-forward sublayers, and the recurrent cells that carry their own tanh now name the MLP they rely on.
- **Morphism options are checked against the role that reads them.** Options were checked against the union of every role's keys and then read per role, so an option belonging to another role passed validation and was dropped in silence. `[scale=]` on a family-backed kernel is the case that bit: nothing reads it there, and all 34 uses across the examples configured an init that never existed. Each role now declares the keys its lowering consumes, and a key outside that set is rejected with an error naming the role that does read it.
- **A default coefficient prior is autoscaled to its column.** A column enters a formula's linear predictor as `beta * column`, so a prior on the coefficient alone states the scale of its contribution, and one fixed `Normal(0, 5)` thus means something different for every column. The default's scale is now divided by the column's root-mean-square, which states it in contribution space; an explicit per-name prior is emitted as written. Coefficients stay on their own column's scale, so nothing is transformed back.

### Added

- **Inline distributions take any number of vector-typed parameters.** A family may declare vector parameters in any position, and the stacked input is split at each one's declared dim rather than by a single trailing parameter eating the remaining columns. `MixtureNormal(weights, locations, scales)`, whose three per-component vectors are each shared across the response plate, is expressible.
- **`[param_source=<kind>(...)]` carries its arguments.** The grammar has always parsed the call form and `param_source_from_option` has always read parenthesised hidden widths, but the compiler decoded the option as a bare identifier and raised on anything else, so `[param_source=mlp(16, 8)]` died at compile time and the width parser was unreachable from QVR.
- **`hidden_dim` takes a sequence of widths.** One entry per hidden layer, so `[param_source=mlp, hidden_dim=[64, 32, 16]]` builds those three; a bare `hidden_dim=64` is the one-layer case. A single number could say how wide an MLP's layers are but not how many of them there were.

### Fixed

- **Every family that has a parameter source can select it.** `[param_source=...]` is accepted by the compiler for any family-backed kernel, and exactly one of the 28 conditional families could receive it: `_make_continuous_morphism` passed the keyword into a constructor that only `ConditionalNormal` declared, so the other 27 died on a `TypeError` raised inside `__init__`, with no line or column on it. Every family whose parameters come from a source now takes `param_source` and `param_source_option` and hands them to the one seam that builds it. The four whose parameters do not (`Horseshoe`, `GaussianProcess`, `Independent`, `Transformed`) refuse the option at compile time, naming the family.
- **`hidden_dim` is read or refused, not dropped.** It was ignored whenever `param_source` was given, so `[param_source=mlp, hidden_dim=32]` silently built the default width. It now reaches the source that has layers to apply it to, and a width aimed at a source with none is an error: asking a single matrix how wide its hidden layers should be has no answer, and silence would read as one.
- **A scalar response is scored against its codomain's event axis.** A conditional family's parameters for a `d`-dimensional codomain arrive as `(N, d)`. An `(N,)` response against a `d = 1` codomain, which is the shape the response placeholder implies, broadcast to `(N, N)`, and because the observe step sums its score the result was a finite log-joint wrong by a factor of `N`. The axis is restored, and a response that cannot carry the codomain's event shape is rejected rather than broadcast into one. An inline family keeps the plate layout its parameters already align with.
- **An unsupplied `via` fibration index names itself.** A grouped `marginalize` reads its index from the observations dict like any covariate, so omitting it is a user error; it surfaced as a bare `KeyError`.
- **`quivers.__version__` reads the installed distribution's metadata.** It was a literal, and it had drifted a release behind.

### Documentation

- **Nonlinear Bayesian neural-network example.** The previous model composed four latent morphisms by matrix multiplication, collapsing their chain to one linear map. Its fit drove the learnable inputs with noise and gave larger residuals than predicting zero. The NUTS block used undefined inputs and a composite without a likelihood. The matrix-normal prior declarations did not parse.

  The revised model uses a Bayesian multilayer perceptron whose conditional Normal kernel returns a mean and log scale. It fits a sine wave and compares its score with the least-squares line under a matching Gaussian.
- **The Gaussian mixture is scored per row.** The example grouped a per-row component assignment under a `marginalize` block keyed by a fibration index, which read as an item-grouped mixture and carried a discrete latent no guide could biject. `MixtureNormal` integrates the assignment out in closed form.
- **`ParamSource` is documented.** Its eight sources and the `[param_source=...]` option had no API page, despite being where a kernel's dependence on its input is computed.

## [0.15.0] - 2026-07-02

### Changed

#### Grammar surface

- **Optional option blocks and a default role.** `morphism` and `contraction` declarations no longer require an option block, and a morphism without `role=` is a kernel. The other roles (`latent`, `observed`, `embed`, `discretize`, `let`) remain explicit. `morphism f : A -> B` is now a complete declaration.
- **Brace-delimited constructor options.** Continuous-space constructors take keyword options in braces: `Real 1 {low=-1.0, high=1.0}`. A trailing `[...]` always belongs to the enclosing declaration, so the constructor-versus-declaration attachment of an option block is decided by syntax rather than by parse-order luck, and the grammar is now conflict-free.
- **Signed and scientific numeric literals.** Option values, option-list items, option-call arguments, and constructor keyword values accept signed numbers; floats admit trailing-dot (`1.`), leading-dot (`.5`), and exponent (`1e-3`, `2.5e-3`) forms.
- **One turnstile.** Top-level `rule` declarations state their conclusion with `|-` (or `⊢`), the same marker deduction rules use.
- **Homogenized declaration headers.** `bundle NAME : [...]` and `decoder NAME : SIG` use the same `:` connective as every other declaration; the composition level moves into the option block (`composition NAME [level=algebra]`).
- **`define` binds morphism expressions.** The top-level value binding is `define NAME = EXPR`, with `where` blocks of nested defines scoped to the binding; the program-step `let` binds tensor arithmetic. The two binding forms no longer share a keyword.
- **Plural-name declarations.** `object A, B : V`, `morphism f, g : A -> B`, and lexicon entries `"a", "an" : CAT = LF` declare one item per name with shared shape and independent parameters, matching the existing `category` list form.
- **Parenthesized variable patterns.** `sample (a, b) <- f` and `return (a, b)` share one tuple shape; `observe` accepts the same pattern and reports a clear arity error for tuples, which its runtime does not support.
- **Keyword-led encoder rules.** Encoder constructor rewrites carry a leading `op` (`op App(fun, arg) |-> ...`), so an operator named `dim` or `init` cannot shadow the sibling entry keywords.
- **Composition operators.** Sequential composition is `>>` and `<<` (the same pipeline written right to left), transformation composition is `>>>`, and the tensor product is `@`. The algebra-tagged operator family (`>=>`, `*>`, `~>`, `||>`, `?>`, `&&>`, `+>`, `$>`, `%>`) is gone; algebra-tagged composition is expressed with `.change_base(...)` or a `composition` declaration.
- **Migration.** `qvr migrate --from v0.14.0 --to v0.15.0` rewrites sources across all of the above with byte-preserving span edits; the hop is registered on the migration chain with full coverage of the removed rules, and every repository `.qvr` file and fenced doc block is migrated. When a source cannot be migrated (a removed compose operator has no rewrite), the CLI reports the location and exits non-zero rather than raising.

#### Packaging

- **The QVR grammar ships vendored.** Parsing goes through the `qvr` grammar bundled in `panproto-grammars-all`; the floor moves to `panproto>=0.58.0` and `panproto-grammars-all>=0.58.0`, which vendor the current surface and surface tree-sitter's inserted (MISSING) tokens to the walker.

#### Diagnostics

- **Malformed input is rejected, never reinterpreted.** Parsing fails loudly on any damaged span anywhere in the tree, with the innermost offending token's line, column, and source snippet. Inputs that previously parsed to a silently different model, such as `[low=-1.0]` dropping its sign, `[scale=.5]` reading as `5.0`, a mis-bracketed `sample` step vanishing from the program, or a declaration truncated by an unbalanced `{` or `[`, now raise `ParseError` at the exact position.
- **Closed option-key sets with suggestions.** Every declaration and step kind validates its option keys; an unknown key raises at the entry's own position with a did-you-mean suggestion and the valid set, and a constructor key such as `low` on a declaration adds the hint to attach it with braces on the codomain.
- **Named failure for a missing `return`.** A program body without a return step reports that directly instead of leaking an internal registry message, and a `Program` holding only parametric templates raises a typed error naming the template and its instantiation call when `.domain` is touched.

### Added

- **A complete source emitter.** [`module_to_source`](https://quivers.dev/api/dsl/emit) covers every AST node kind, and a round-trip suite asserts that parsing, emitting, and re-parsing reaches a byte-identical canonical fixed point over every repository `.qvr` file and fenced doc block. LSP formatting uses it directly.
- **Four gallery examples with end-to-end tests.** A schema-bundled categorial chart parser (`schema`, `bundle`, `parser(...)`, `chart_fold(...)`), a bilinear tensor contraction (`contraction` with operadic three-way wiring), a term autoencoder (`signature`, `encoder`, `decoder`, `loss`), and parametric partial pooling (typed program parameters, labeled return tuples, `score` steps, `export` selection). Tests also cover file-loaded and plural-word lexicons, `define ... where`, doc comments, `.curry_left`/`.curry_right`/`.trace`, and `from_data` tensors flowing through inference.
- **A diagnostics regression suite** pinning the rejected-input catalogue and message quality, including line and column accuracy.

- **Editor and highlighting support.** The tree-sitter corpus (fifty cases), the VS Code and Zed extensions, and the Pygments lexer that renders `qvr` blocks in the docs all track the current surface.

### Fixed

- **`parser(...)` and `chart_fold(...)` keyword arguments.** The walkers read argument keywords from anonymous-token field constraints; every argument was previously dropped, so no surface form of either expression could compile.
- **`<<` composition** compiles as the reversed pipeline of `>>`, and reverse chains expand right to left in the transpiler.
- **Cyclic deductions converge in linearly many agenda pops.** The FIFO agenda merges contributions pushed for an item that is already pending via the semiring's plus, so a contractive cycle reaches its `tolerance` fixed point with at most one queue entry per item per wavefront; previously every contribution was enqueued separately and the pending-entry count grew geometrically with derivation depth.
- **`bounded` rule weights carry a joint sub-stochastic cap.** Each bounded rule's per-firing factor is strictly below one over the count of the deduction's bounded rules, so the total mass an item can push through them stays below 1 and interlocking cycles (e.g. an introduction / elimination pair over nested constructors) stay contractive for every parameter value; the previous per-rule cap of 1 left such systems free to diverge under fitting.

## [0.14.1] - 2026-07-01

### Fixed

- **v0.11.0 -> v0.14.0 grammar migration hop.** The `CHAIN` in `src/quivers/cli/migrations/__init__.py` now includes `"v0.14.0"`, with the accompanying hop module `v0_11_0_to_v0_14_0.py` and a matching entry in `MIGRATORS` and `COVERAGE`. `qvr migrate --from v0.11.0 --to v0.14.0` composes cleanly; `qvr migrate --check` reports `added_rules: family_call_arg, list_arg` and `uncovered_removed: []` for the pair. The hop is byte-identity: v0.14.0 adds two productions (`family_call_arg`, `list_arg`) to the `_draw_arg` choice as strict grammar extensions, so every source that parses under v0.11.0 also parses under v0.14.0. The `grammars/qvr/vcs/parsers/v0.14.0/` tree-sitter parser snapshot and the panproto VCS object store under `grammars/qvr/vcs/.panproto/` are rebuilt via `python grammars/qvr/vcs/build_schemas.py --reset` and `python grammars/qvr/vcs/build_parsers.py`.

## [0.14.0] - 2026-06-30

### Added

#### Distribution families

- **`OrderedLogistic` distribution + DSL inline observe surface.** PyTorch ships no `OrderedLogistic`. The hand-rolled [`OrderedLogistic`](https://quivers.dev/api/continuous/_ordered) implements the cumulative-link form $P(Y=k \mid \eta, c) = \sigma(c_k - \eta) - \sigma(c_{k-1} - \eta)$ via sigmoid-difference probabilities gathered at the observed category. Broadcasting handles three cutpoint shapes uniformly: shared `(K-1,)`, per-row `(batch, K-1)`, and arbitrary leading batch dimensions. Wired into the inline path via `_FAMILY_BUILDERS["OrderedLogistic"]` with a `(predictor, cutpoints)` param schema and `_FAMILY_SUPPORTS["OrderedLogistic"] = nonnegative_integer`. The canonical ordinal-mixed-model program (per-participant cutpoints gathered through a participant index) compiles and traces:

      program ord : Resp -> Resp
          sample eta <- Normal(0.0, 1.0)
          let row_cuts = cutpoints[participant_idx]
          observe y : Resp <- OrderedLogistic(eta, row_cuts)
          return y

  Pass `cutpoints` as a `(num_participants, K-1)` tensor and `participant_idx` as a per-row long tensor. The inline log probability gathers the cutpoints for each row and broadcasts them against the predictor.
- **`ZeroInflatedPoisson` and `HurdlePoisson` distributions.** Two count families brms / Stan users routinely reach for, neither shipped by `torch.distributions`. [`ZeroInflatedPoisson(pi, lambda)`](https://quivers.dev/api/continuous/_zip_hurdle) implements the mixture $P(Y=0) = \pi + (1-\pi)\,e^{-\lambda}$, $P(Y=k) = (1-\pi)\,\text{Poisson}(k\mid\lambda)$ for $k > 0$. [`HurdlePoisson(pi, lambda)`](https://quivers.dev/api/continuous/_zip_hurdle) implements the two-stage hurdle $P(Y=0) = \pi$, $P(Y=k\mid Y>0) = \text{Poisson}(k\mid\lambda)/(1 - e^{-\lambda})$ for $k > 0$. Both ship `log_prob`, `sample`, and `mean` over arbitrary batch shapes; both register inline and conditional (`ConditionalZeroInflatedPoisson`, `ConditionalHurdlePoisson` over `MLP(x) -> (sigmoid pi, softplus rate)`).
- **`MixtureNormal` distribution.** Finite Gaussian-mixture with per-row weights, locations, and scales. `log_prob` uses `torch.logsumexp` over `log w_k + log Normal(loc_k, scale_k)`, sample dispatches through a Categorical / Normal pair. Conditional path `ConditionalMixtureNormal(num_components=K, hidden_dim=...)` parameterises all three slots through a single MLP head with softmax / identity / softplus on the appropriate slice.
- **`Poisson`, `NegativeBinomial`, `Binomial` registered as conditional families.** `ConditionalPoisson`, `ConditionalNegativeBinomial`, `ConditionalBinomial` are now wired into [`_FAMILY_REGISTRY`](https://quivers.dev/api/dsl/compiler/_prelude); `morphism f : A -> B [role=kernel] ~ Poisson` and the like compile. The formula frontend's `family="poisson" | "negative_binomial" | "binomial"` paths route through them cleanly, and matching `zero_inflated_poisson`, `hurdle_poisson`, and `mixture` entries land in [`quivers.formulas.family.families`](https://quivers.dev/api/formulas/family).

#### Compositional measure algebra

- **Compositional measure algebra at the DSL and Python surfaces.** Distribution families are built by composing five primitive operators from the (sub-)Giry monad rather than by enumerating a Cartesian product of (operator x base family):
  - `PointMass(x)` — Dirac measure at `x`, the unit $\eta$ of the Giry monad.
  - `Restrict(D, low, high)` — restriction of `D` to `[low, high]`, the sub-Giry monad's natural operation. Does not renormalise.
  - `Pushforward(D, b)` — pushforward through a `Bijector`, the Giry monad's functoriality on measurable isomorphisms.
  - `Mixture(weights, components)` — n-ary convex combination, the unique algebra structure on the Giry monad's Eilenberg-Moore category.
  - `Independent(D, n)` — declare the last `n` batch dims as event dims (strong monoidal product).
  - `Normalize(D)` — collapse a sub-measure to a probability measure; right adjoint to inclusion.

  Lazy normalisation: every operator returns a `Measure` whose symbolic `log_normalizer()` propagates through composition, and `Normalize` (or the implicit observe / sample boundary) collapses it. The discipline is the [partial Markov categories axiomatisation](https://arxiv.org/abs/2502.03477) made operational; the closure-under-composition story is the [Hakaru](https://hakaru-dev.github.io/lang/rand/) / [MeasureTheory.jl](https://arxiv.org/abs/2110.00602) / [Scibior et al. 2018](https://doi.org/10.1145/3236778) insight that unweighted measures provide the universal type.

- **`Bijector` library** at `quivers.continuous.bijectors`. Each bijector exposes `forward` / `inverse` / `forward_log_det_jacobian` / `inverse_log_det_jacobian`, all in log space and stable in tails. `Identity`, `Exp`, `Log`, `Sigmoid`, `Logit`, `Softplus`, `Affine`, `StickBreaking`, `Compose`, `Inverse`. Engineering pattern follows [TensorFlow Probability's `Bijector`](https://www.tensorflow.org/probability/api_docs/python/tfp/bijectors/Bijector).

- **QVR grammar extension** for distribution-valued draw args. The `_draw_arg` rule grows two productions:
  - `family_call_arg` for nested `Family(...)` expressions:

        observe y <- Mixture([0.3, 0.7], [PointMass(0.0), Poisson(2.0)])
        observe y <- Restrict(Normal(0.0, 1.0), 0.0, 1.0)
        observe y <- Pushforward(Normal(0.0, 1.0), Exp)

  - `list_arg` for `[item, item, ...]` literals in mixture weights and component lists.

  The parser walks these to new tagged `DrawArg` AST variants (`DrawArgDist`, `DrawArgList`, `DrawArgName`, `DrawArgScalar`) so the compiler recurses on call-shaped args and builds the inner measure before passing it to the outer family's constructor.

- **Compiler sugar table** at `quivers.dsl.compiler.sugar` that desugars the brms-style named families to the canonical operator form at parse time when every argument is a constant literal:
  - `TruncatedNormal(μ, σ, a, b)` → `Restrict(Normal(μ, σ), a, b)`
  - `HalfNormal(σ)` → `Restrict(Normal(0, σ), 0)`
  - `HalfCauchy(σ)` → `Restrict(Cauchy(0, σ), 0)`
  - `HalfLaplace(σ)` → `Restrict(Laplace(0, σ), 0)`
  - `HalfStudentT(ν, σ)` → `Restrict(StudentT(ν, 0, σ), 0)`

  Sugar calls with free-variable arguments route through their dedicated inline family entries (`ZeroInflatedPoisson`, `HurdlePoisson`, `MixtureNormal`, etc.), which compose the same `Mixture` / `Restrict` / `PointMass` operators internally. Source can be either form; the compiler canonicalises to the operator form when it can and the pretty-printer re-sugars on the way out.

- **Four compiler rewrite rules** on `Mixture`, each backed by a literature result:
  - `Mixture.flatten()` — Giry monad associativity ($\mathrm{Mix}(\alpha, \mathrm{Mix}(\beta, A, B), C) \equiv \mathrm{Mix}(\alpha\beta, \alpha(1-\beta), 1-\alpha; A, B, C)$). Closes the [PyMC nested-mixture gap](https://github.com/pymc-devs/pymc/issues/5533).
  - `Mixture.pushforward_inside(b)` — functoriality of the Giry monad on isos: $g_*(\sum_k \pi_k\,\mu_k) = \sum_k \pi_k\,g_*\mu_k$.
  - `Mixture.restrict_to(low, high)` — the correct Mixture-Restrict non-commutation identity, reweighting by per-component truncation mass and wrapping the per-component restrictions in `Normalize`. Surfaces the modelling distinction [Welsh et al. 1996](https://doi.org/10.1016/0304-3800(95)00113-1) flag at the operator level.
  - `Mixture.lift_point_masses()` — surfaces `PointMass` components as the Bernoulli-style branch the ZIP / hurdle canonical factorisation expects (the [Lambert 1992](https://doi.org/10.2307/1269547) / [Mullahy 1986](https://doi.org/10.1016/0304-4076(86)90002-3) shape derived from the operator combination rather than baked per family).

#### Pluggable parameter sources

- **`ParamSource` ABC** at `quivers.continuous.param_source`. Every `ConditionalX` family accepts a `param_source=` override in place of the default two-layer MLP. Concrete sources: `LinearSource` (matches the transpile backends' single-matmul emit exactly), `MLPSource(hidden_dims, activation)` (the parameterised default), `LookupSource(n_entries, param_dim)` (discrete-domain table), `EmbeddingSource(n_entries, embed_dim, head)` (embedding + downstream head), `AttentionSource(num_heads)` (self-attention over the input dimension), `IdentitySource` (parameter values read from the input data), `FunctionSource(fn, param_dim)` (wraps any `nn.Module` or callable), `ComposeSource(outer, inner)` (categorical composition). The DSL surface reads `[param_source=<kind>[(...)]]` on `morphism` declarations:

      morphism trans : State -> State [role=kernel, param_source=linear] ~ Normal
      morphism trans : State -> State [role=kernel, param_source=mlp(64, 64)] ~ Normal
      morphism attn  : Token -> Hidden [role=kernel, param_source=attention(heads=4)] ~ Normal

- **Parameter transforms unified with the bijector library.** `quivers.continuous.param_transforms` ships `TRANSFORM_TO_BIJECTOR` and `INLINE_CLAMP_TO_BIJECTOR` registries mapping every historical string key (`"id"`, `"sigmoid"`, `"softplus"`, `"softplus_shifted"`, `"exp"`) to a `Bijector` instance. `ParamSpec.transform` accepts a string key or a `Bijector` directly. `_make_family` routes raw parameter tensors through `bijector.forward`, so `inverse`, `forward_log_det_jacobian`, and `inverse_log_det_jacobian` are available on the guide and pushforward paths.

#### Variational objectives

- Three new objectives on the `Objective` ABC. Each is a subclass alongside `ELBO`, `IWAEBound`, `RenyiBound`, `VRIWAEBound`; each accepts the same `GradientEstimator` strategy attribute as the existing objectives.
    - `ChiVI` minimises the chi-squared upper bound on `log p(y)` via the CUBO surrogate ([Dieng et al. 2017](https://doi.org/10.48550/arXiv.1611.00328)). Useful for posterior calibration and for sandwich estimates with the ELBO.
    - `RWS` implements reweighted wake-sleep with a wake-theta phase on the model and a wake-phi phase on the guide ([Bornschein and Bengio 2015](https://doi.org/10.48550/arXiv.1406.2751)). Handles discrete latents where the reparameterization trick does not apply.
    - `DReGsBound` pairs the IWAE bound with the doubly-reparameterised gradient surrogate ([Tucker et al. 2019](https://doi.org/10.48550/arXiv.1810.04152)). Removes the score-function term whose signal-to-noise ratio collapses with `K` in naive reparameterised IWAE. Distinct from the `DoublyReparameterized` gradient-estimator strategy: the estimator is the scalar gradient rule, `DReGsBound` is the (bound + estimator) pair for callers that want to switch both together.

#### Autoguide combinators

- `AutoGuideList` concatenates disjoint per-block guides so a single model can hold, for instance, `AutoNormal` on local variables and `AutoMultivariateNormal` on a small global block.
- `AutoStructured` chooses a delta, Normal, or multivariate Normal conditional per site and visits the sites in ancestral order. Each edge can use a linear affine dependency or a callable passed by the caller.
- Pyro-style short-name aliases (`AutoNormal`, `AutoMultivariateNormal`, `AutoLowRankMVN`, `AutoDelta`, `AutoLaplace`, `AutoIAFNormal`) re-exported from `quivers.inference.guides` as thin aliases for the pre-existing `Auto*Guide` classes.

#### Algebraic effect handlers

- `quivers.effects` package: `EffectHandler` ABC with a thread-local handler stack and three-phase `apply_stack(msg, default=...)` dispatch, plus `run_program` that walks a `MonadicProgram` through the active stack. The design mirrors the Pyro `poutine` / NumPyro `handlers` `Messenger` protocol ([Plotkin and Pretnar 2009](https://doi.org/10.1007/978-3-642-00590-9_7), [Scibior et al. 2018](https://doi.org/10.1145/3236778)).
- Handlers: `TraceHandler`, `clamp(data)` (poutine-style pin of sample sites; the name avoids the collision with the top-level `condition` factory that returns a `Conditioned` model wrapper), `do(data)` (Pearl intervention), `mask(mask_tensor)`, `scale(factor)`, `block(names)`, `replay(trace)`, `lift(prior_scale)`, `collapse()`. The handlers compose: `clamp + scale + mask` is the subsampled-mini-batch likelihood pattern; `do + trace` is intervention-then-record.
- The `EffectHandler` ABC is distinct from `quivers.monadic.algebraic.Handler`. `EffectHandler` is a mutable-message dispatcher for runtime interception of a `MonadicProgram`; `monadic.algebraic.Handler` is a free-monad-over-signature interpreter that folds a bounded-depth signature tree into a target monad. Different territories; both remain.

- **Reparameterisation strategies** at `quivers.effects.reparam` wrap sample sites and rewrite their distributions: `LocScaleReparam` for the centred / non-centred rewrite of Normal(loc, scale) sites, `TransformReparam(bijector)` driving change-of-variables through the bijector library, `NeuTraReparam(autoguide)` warping HMC geometry through a trained `AutoIAFGuide`, `ConjugateReparam` for analytic conjugate collapse. The `reparam({name: strategy})` orchestrator wires per-site strategies into the effect stack:

      with reparam({"theta": LocScaleReparam(), "z": NeuTraReparam(guide)}):
          samples = nuts.run(model, x, observations)

#### Diagnostics for any fit type

- **`to_datatree_from_svi`** and **`to_datatree_any`** at `quivers.diagnostics` dispatch on fit type. Every ArviZ downstream (`loo`, `waic`, `plot_trace`, `compare`) works uniformly on `MCMCResult`, `Guide` / `Predictive` draws, or `(samples, log_densities)` tuples.

#### Extensible transpile IR

- **`quivers.transpile`** ships the target-agnostic scaffold: the `IRNode` tagged-union IR with `ConstraintSpec` taxonomy, `IRArg` variants, `Dim` / `Plate` shape metadata; the `Lower` AST-to-IR mapping; the `RendererBase` shared machinery; the `FAMILY_META` per-family transpile metadata registry; and the `renderer_registry` emit-hook table. Target-specific backend renderers live on their own branches; they register per-`(backend, IRNode)` emits via `@emit_hook(backend_name, node_type)`.

### Changed

- **`SampleStep.args` / `ObserveStep.args` type signatures** widen from `tuple[str | float, ...]` to `tuple[DrawArg, ...]` over the new tagged AST union. The compiler's inline path unwraps `DrawArgName` -> `str` and `DrawArgScalar` -> `float` at entry so the existing arg-shape machinery continues to handle them; `DrawArgDist` and `DrawArgList` are recognised by the operator-family dispatch.

- **`ZeroInflatedPoisson`, `HurdlePoisson`, `MixtureNormal` internals** route through the measure algebra: each user-facing class delegates `log_prob` / `sample` to a `Mixture` of `PointMass` and (for hurdle) `Normalize(Restrict(...))`. The user-facing API is unchanged; the renderer-side IR sees a single Mixture-with-PointMass shape rather than per-family hand-rolled emit logic.

- **`_make_source`** in `quivers.continuous.morphisms` accepts a `param_source=` override; every family that constructs its source through `_make_source` gains the same kwarg plus a `param_source_option=` string form.

- **`quivers.inference.trace.trace`** becomes a thin wrapper that pushes a `TraceHandler` and delegates to `run_program`. The API is unchanged.

### Fixed

- **`Restrict.log_normalizer()` for continuous bases** uses `cdf(low)` for continuous bases and `cdf(low - 1)` (or the survival-sum path for distributions without a `cdf` method) for integer-supported bases, matching the standard truncation-mass formula for each support type.

- **`HurdlePoisson` log-density** handles the survival-sum formula for `Poisson`-restricted-to-`{1, 2, ...}` via `1 - e^{-\lambda}` plus a general pmf-sum for arbitrary integer intervals. Works around `torch.distributions.Poisson`'s absent `cdf`.

- **`OrderedLogistic.sample` accepts any `Sequence[int]` for `sample_shape`.** `torch.distributions.Distribution.sample`'s contract admits tuple, list, or `torch.Size`; `sample_shape` is coerced through `torch.Size` at the top of the method so every shape form works.

- **Inline DSL `observe ... <- OrderedLogistic(predictor, cutpoints)` routes a shared cutpoints vector as a distribution parameter.** `quivers.continuous.inline` ships a `_PARAM_EVENT_RANKS` table declaring each family parameter's event rank (0 = per-row scalar, 1 = shared-or-per-row vector). `_resolve_input` reads the table through the wrapping `VectorisedObserve._param_event_ranks` property and broadcasts rank-1 shared vectors to per-row shape before stacking; `MixedInlineDistribution` takes a `param_event_ranks` argument and lets the trailing vector-typed slot consume the remaining columns of the stacked input. Covers `OrderedLogistic(predictor:(N,), cutpoints:(K-1,) or (N,K-1))` plus `MixtureNormal`, `ZeroInflatedPoisson`, and `HurdlePoisson`.

- **DSL quick-start docstring uses grammar keywords.** [`quivers.dsl`](https://quivers.dev/api/dsl)'s module docstring's `loads(...)` example compiles against the canonical `KIND NAME : SIGNATURE` surface (`program NAME : A -> B` with `sample` / `observe` / `return` steps and a top-level `export NAME`), no `latent` / `output` / `alias` (none of which are grammar keywords).

- **REPL/LSP guide examples use the current morphism surface.** [`docs/guides/repl-and-lsp.md`](https://quivers.dev/guides/repl-and-lsp) shows `morphism NAME : ... [role=latent]` for latent-role morphisms and `object NAME : FinSet N` for finite-set declarations.

## [0.13.0] - 2026-05-22

### Added

- **GHCi-style `:type` and `:kind` commands in the REPL.** `:type` accepts an expression (morphism, program, deduction, scoped sample / observe / let / marginalize / return site, contraction, rule, encoder / decoder / loss, bundle, transformation) and prints the GHCi-shaped one-line signature `name :: A -> B` (or `name :: (Real, Real) => Word -> Word` for parametric programs, with the Π-bound parameter universes in a Haskell-style constraint context). `:kind` accepts a type-level binding (object, space, signature, category) or a bare type expression (`FinSet 3`, `A * B`) and prints the kind. Each command rejects the wrong sort with a redirect: `:type Doc` → "Doc is a type, not an expression; use :kind Doc". The bare-expression fallback tries `:type` first, then `:kind`, so users can keep typing a name on its own. Aliases `:t` and `:k` work as before.
- **User-given type aliases preserved across the REPL.** The compiler internally resolves `object Item : FinSet 200` to `FinSet(name='_FinSet_200', cardinality=200)`. The REPL now builds an `id(obj) → user_name` map per session and renders morphism signatures through it, so `:type X` prints `X :: Item -> H_in` rather than `X :: FinSet 200 -> FinSet 4`. The map recurses into product / coproduct components, so a mixed `Doc * Topic` still surfaces both user names.
- **`render_signature(compiler, name)` shared helper in `quivers.cli.repl_session`.** Single entry point for the GHCi-style signature line, used by both the REPL's `:type` / `:kind` / bare-expression fallback and the LSP's hover panel — so a binding looks the same in the TUI and in an editor.
- **LSP hover leads with a `**Type**` / `**Kind**` block.** Hover now shows the GHCi signature first (same string `:type` / `:kind` would print), then the doc comment, then the verbatim QVR source slice, then the collapsed AST. Editor users get the one-glance signature that REPL users already had.
- **New semantics chapter: [`docs/semantics/typing.md`](https://quivers.dev/semantics/typing).** Chapter 8 in the semantics development, presenting the QVR type system as a proof calculus: syntactic categories (kinds, type expressions, families, term expressions, statements, programs); contexts ($\Gamma$, $\Delta$, $\Phi$); judgments ($\Gamma \vdash \tau : \kappa$, $\Gamma; \Phi \vdash e : A \rightsquigarrow B$, $\Gamma; \Phi \vdash F(\bar a) : \mathsf{Kernel}[\Phi, B]$, $\Gamma; \Phi \vdash s \dashv \Phi'$, $\Gamma \vdash p : (\Delta) \Rightarrow A \rightsquigarrow B$); the full inference-rule set; the four structural lemmas (Weakening, Substitution, Type Uniqueness, Inversion); the Soundness theorem against the denotation with proof sketches for the representative Compose / Bind / Marginalize / Prog cases; the Subject-Reduction theorem for parametric instantiation; a Completeness theorem (every phrase with a defined raw denotation has a derivation) with a Decidable-Type-Membership corollary on the non-residuated fragment; the bidirectional algorithm underlying the compiler's typechecker; and a worked example deriving the LDA program's full judgment.

### Changed

- **Constraint context in parametric programs drops binder names.** A program with typed parameters renders as `lda :: (Real, Real) => Word -> Word`, not `lda :: (alpha : Real, beta : Real) => Word -> Word` — Haskell convention. Parameter names are accessible through `:info lda`.
- **`:type` of a parametric program no longer curries the parameters with the kernel arrow.** Per `docs/semantics/programs.md §3a`, typed parameters denote a dependent family $\prod_{p:P} \mathbf{Kern}(\mathrm{dom}, \mathrm{cod})$ — they live in a $\Pi$, not in the kernel's domain. Rendering them as `Real -> Real -> Word -> Word` (the previous "GHCi-curried" form) conflates the $\Pi$-context with the kernel arrow.
- **Compiler-driven expression typing in `:type`.** The expression-fallback path now drives `Compiler._compile_expr` directly on the already-compiled session state instead of re-running the full module compile for every `:type` query.
- **Auto-generated placeholder names stripped from output.** The compiler assigns synthetic names like `_FinSet_20` and `_Real_8` to anonymous FinSets and Euclidean spaces. They no longer leak into `:type` / `:kind` output as `Doc : _FinSet_20`; the stripper renders them as `Doc : FinSet 20`.
- **Help-text rewrite for `:type` and `:kind`.** Both commands' inline `:help` entries and detailed `:help :type` / `:help :kind` text now match the GHCi-style semantics.

### Documentation

- **`docs/semantics/typing.md`** added as chapter 8; index renumbered.
- **Semantics corpus audit (substantive).**  After threading `typing.md` into the development:
  - Cross-link `setting.md §6`, `morphisms.md`, and `programs.md` into the new typing chapter at their natural touch-points.
  - `morphisms.md §1.1` gets a "Categorical structure" proposition under the strict-quantale hypothesis, proving $\mathcal{V}\text{-}\mathbf{Rel}$ is a symmetric monoidal category using the join's universal colimit property, $\otimes$ associativity, $\bot$ absorption, and the distributivity law; flags the lax cases of $\mathcal{V}_{\mathrm{pf}}$ / $\mathcal{V}_{\mathrm{L}}$ explicitly.
  - `programs.md §5` upgrades the monad-law table to a "Monad laws for QVR programs" theorem with proofs derived from the Giry monad's universal property (Giry 1982, Kock 1972, Fritz 2020). The commutativity equation is now stated with an explicit double-strength pair $\mathrm{dst}_1$ / $\mathrm{dst}_2$ rather than the previous ambiguous one-line formula, identifying Fubini–Tonelli as its substance.
  - `adequacy.md §3.4` upgrades the one-liner "the proofs are straightforward" to a full "Adequacy of `@`" proposition with term-by-term unfolding; the remaining five tensor combinators get a table whose every row makes the proof template explicit.
  - `effects.md §4a` adds explicit inference rules for the four chart firings (`Base`, `Lift_T`, `Handle_{T→S}`, `Eliminate_T`, `Swap_{T|U}`), turning the previously prose-only joint type-and-effect dispatch into a proof system.
  - Stale class-name references across the corpus updated: `TypeExpr` → `ObjectExpr`, `TypeProduct` → `ObjectProduct`, `TypeEffectApply` → `ObjectEffectApply` (the AST class was renamed and the docs had not tracked it).
  - `adequacy.md §3.7` references the real method names (`_compile_program`, not `_compile_program_body`; dispatch key `compose`, not `compose_deductions`).
  - `adequacy.md §4`: drop references to `tests/test_resolution_lenses.py`, which no longer exists.
- **British → American spelling sweep across all 14 semantics chapters.** marginalisation → marginalization, realise → realize, behaviour → behavior, catalogue → catalog, modelling → modeling, analyse → analyze, etc.

### Fixed

- **`Compiler.signatures`, `Compiler.categories` now exposed to the REPL's bare-name lookup.** Previously, `:type SomeSignature` returned "unknown name" because signatures and categories were not in either the value-level or type-level buckets the REPL consulted. They are now classified as type-level (a signature denotes a generalised algebraic theory; a category denotes an atom universe) and respond to `:kind`.
- **Contraction and rule signatures render correctly under `:type`.** Contractions get an operadic `c :: (A_1, …, A_k) -> B` signature; rules get the `r :: prem |- concl` schema form.

## [0.12.0] - 2026-05-21

### Added

- **`::` scope paths everywhere a binding name is taken.** `:info`, `:type`, `:doc`, `:browse`, `:plate`, `:graph`, `:where`, `:effects`, `:shape` all accept a `::`-separated scope path. The leftmost segment is a top-level binding; each subsequent segment looks up a named child in that binding's scope. Coverage across every container kind: `program` (typed parameters + sample / observe / let / marginalize / return steps; recursing into nested marginalize bodies), `deduction` (rules / atoms / lexicon entries), `signature` (sorts / constructors / binders / vertex_kinds / edge_kinds), `encoder` (op_rules / init_rules / message_rules / update_rules / var_inits), `decoder` (per-constructor heads), `bundle` (member rule names), `contraction` (input parameter names). Examples: `lda::theta` resolves to the sample site inside the lda program; `lda::z::w` to the observe site inside the lda program's marginalize block; `LF::Term` to the Term sort inside the LF signature; `CCG::fwd_app` to the forward-application rule inside the CCG deduction.
- **`quivers.analysis.scope` module.** New `ScopedRef` value type, `resolve_scoped_path(compiler, path)` resolver, `scope_children(ref)` view, `find_all_references(compiler, name)` reverse lookup. Foundation for every scope-aware REPL feature.
- **Env-tree click navigation on every nested node.** Each env-tree node now carries its full `::` path on `node.data`. Clicking any node (top-level binding, program step, deduction rule, signature sort, bundle member) fires `:info PATH` against that exact binding. Previously only top-level bindings were clickable; nested children either did nothing or raised "undefined morphism" errors when the click handler tried to dispatch against the rich signature label.
- **Scope-aware tab completion.** `lda::` completes against the lda program's children; `lda::z::` completes against the marginalize block's inner scope; a bare-name prefix like `thet` surfaces every scoped descendant whose final segment matches (`lda::theta`).
- **`quivers.analysis.plate_graph` module.** Extractor that walks a compiled QVR program and builds a `PlateGraph` capturing nodes (latent / observed / marginalized / deterministic), plates (with nested parents), and dependency edges. The grouping plate of a marginalize block propagates correctly to nested observes via the `[over=G]` axis; the `[via=idx]` fibration index is correctly treated as a routing label rather than an additional plate. Handles nested marginalize blocks recursively.
- **`:plate PROGRAM` meta-command** with five output formats: default Rich table (kind / variable / family / plates / parents), `--mermaid` (Mermaid `graph TD` source with `subgraph` clusters per plate), `--dot` (Graphviz DOT with `cluster_*` subgraphs), `--tikz` (LaTeX TikZ + bayesnet snippet), `--daft` (Python script using the `daft` library), and `--open` (renders via daft or graphviz to a temp PNG and launches the system default viewer; falls back to Mermaid source if no renderer is installed).
- **`:graph PROGRAM` meta-command.** Vertical step-flow view of a program: one row per sample / observe / let / marginalize / return step with its dependency parents on the side. No 2D edge routing in the in-TUI view so the output is robust on any terminal width. Same `--mermaid` / `--dot` / `--open` flags as `:plate`.
- **`:where NAME` meta-command.** Lists every scope path in the loaded module whose final segment is `NAME`, sorted by depth. Useful for finding cross-references between programs, deductions, and other declarations.
- **`:effects PROGRAM` meta-command.** Prints the program's declared `[effects=[...]]` set alongside the effect set inferred from the body (Sample / Score / Marginal / Pure based on the step kinds present). Flags leak (body uses effects not declared) and unused (declared but not used) divergences.
- **`:shape PROGRAM` meta-command.** Pretty-prints the program's [`ChainShape`](https://quivers.dev/api/analysis/chain_shape): per-step depth, kind, intermediate axis size, source location. Useful for auditing chain depth before fitting.
- **Modal `:help` dialog.** Promotes `:help` from "write to the output log" to a proper Textual `ModalScreen` overlay with its own focus, ESC-to-close, and a live filter input. Lists every meta-command grouped by category (loading / inspection / program exploration / live editing / control) plus the full keybinding table. The TUI's `F1` binding pushes the same modal.

### Changed

- **TUI env-tree builder unified.** Replaced the 12 per-kind `_children_for_*` builders with a single uniform walker that consults `scope_children()`. Each node's display label comes from a single per-kind type-line renderer; each node's `data` is its full scope path. Result: every container kind expands to its declared children in a single layered tree without duplicate per-kind logic.
- **`Compiler.compile_env()` returns every populated bucket.** Adds `programs`, `deductions`, `signatures`, `encoders`, `decoders`, `losses`, `bundles`, `contractions`, `transformations` to the union, so consumers that walk the env dict see every declared atom.

### Fixed

- **`Compiler.losses` and `compile_env()` called `reg.entries()` (parentheses).** `LossRegistry.entries` is a plain list attribute, not a method. The misplaced call broke every module that declared a `loss`. The accessors now read the attribute directly.

## [0.11.5] - 2026-05-21

### Fixed

- **`qvr repl` rendered every token in the same colour on customised terminal palettes.** The `STYLE_TABLE` used palette-indexed colour names (`"bold magenta"`, `"bold blue"`, `"bold cyan"`, `"default"`). Terminals whose palettes mapped those four into the same warm hue (common in custom themes) collapsed every span into a single colour, so `:info`'s body looked uniformly red. Switched the table to truecolor `#RRGGBB` codes (One-Dark inspired) so palette mapping does not apply and the keyword / type / operator / variable distinctions remain visible regardless of the user's terminal theme.
- **Clicking a program / deduction / signature / encoder / decoder node in the env tree raised a "compile error: undefined morphism" or did nothing at all.** The click handler read the node's display label (`lda(alpha : Real, beta : Real) : Word -> Word`) and dispatched `:info` against that whole string. After 0.11.3 added nested-children expansion, expandable nodes also stopped firing the handler entirely because of an `allow_expand` gate. The handler now reads the bare binding name from a dedicated `node.data` slot populated at tree-build time, and the `allow_expand` gate is gone, so a click on any named declaration fires `:info NAME` correctly.

### Added

- **Comprehensive TUI regression suite at `tests/cli/test_repl_tui.py`.** 20 tests covering: click-target resolution under every node shape (root / category heading / named binding / nested step / non-identifier data); the `STYLE_TABLE` truecolor invariant; each per-kind nested-children builder; the rendered ANSI for a real `:info` body (truecolor codes only, distinct codes per token class, keyword / type colour distinct); the full `:type` and `:browse` signature lines including typed parameter lists; the completion engine surfacing program names with the correct kind detail; and the TUI module's import-cleanliness on a minimal install.

## [0.11.4] - 2026-05-21

### Fixed

- **`:type` on a parametric program dropped its parameter list.** Typed program parameters (`alpha : Real`, `beta : Real`, `G : FinSet`, `k : Mor[A, B]`) live on the AST's `type_params` slot, not on `params` (which holds bare names). The REPL session and the TUI env-tree builder were both reading only `params`, so loading `lda.qvr` and running `:type lda` printed `program lda : Word -> Word` instead of `program lda(alpha : Real, beta : Real) : Word -> Word`; the env tree's program node had the same problem. Both call sites now walk both slots and render the typed parameter list with its `ScalarParam` / `ObjectParam` / `MorphismParam` annotation.

## [0.11.3] - 2026-05-21

### Fixed

- **REPL environment was missing eight declaration categories.** `qvr repl`, `:browse`, and the TUI env browser only surfaced `objects` / `spaces` / `morphisms` / `rules` — every other top-level declaration (`program`, `composition`, `deduction`, `signature`, `encoder`, `decoder`, `loss`, `bundle`, `contraction`) compiled successfully but was invisible at the user-facing surface. Loading [`lda.qvr`](https://quivers.dev/examples/lda) showed three objects and "0 programs" despite the declared `program lda`. The compiler now exposes public `@property` accessors (`programs`, `deductions`, `signatures`, `encoders`, `decoders`, `losses`, `bundles`, `contractions`, `transformations`) and `compile_env()` returns the full set; the REPL session, `:browse`, the completer, and the TUI status bar / env tree all surface every populated bucket.

### Added

- **Nested env-tree rendering.** The TUI env pane now expands structural declarations to their internal AST shape on click: a `program` opens to its `sample` / `observe` / `let` / `marginalize` / `return` step list (with `marginalize` recursively opening to its body); a `deduction` opens to its `rules` (each labelled with its `premises |- conclusion` line) plus `semiring` / `tolerance` metadata; a `signature` opens to its `sorts` / `constructors` / `binders` / `vertex_kinds` / `edge_kinds` tables; a `bundle` opens to its constituent rule names. The plain-text `:browse` meta-command renders the same hierarchy as indented text so plain-mode users (`qvr repl --plain`, Jupyter kernel) see the same structure the TUI shows.

## [0.11.2] - 2026-05-21

### Changed

- **`panproto>=0.48.4` and `panproto-grammars-all>=0.48.4`.** Upstream now vendors the homogenized QVR grammar (the unified `KIND NAME : SIGNATURE [k = v, ...] [~ INIT] [BODY]` surface, the `composition NAME as <level>` keyword, the `[role=...]` option-block roles, the indented-body deductions / signatures / encoders / decoders / marginalize blocks). The `QVR_USE_LOCAL_GRAMMAR` shim is no longer required for the runtime parser: a fresh wheel install parses every gallery example out of the box.

### Fixed

- **`qvr repl`, `qvr-lsp`, `qvr-kernel` parse-error on every `.qvr` load.** 0.11.0 / 0.11.1 against `panproto-grammars-all 0.48.3` (the latest at release time) used a pre-homogenization grammar whose `object_decl` node had no `init` field; the in-tree parser walker raised `ParseError: object_decl missing value` on the first homogenized declaration. With `panproto-grammars-all>=0.48.4` the vendored grammar matches the walker's expectations and every example in `docs/examples/source/` loads cleanly.

## [0.11.1] - 2026-05-20

### Fixed

- **Wheel shipped without `grammar.json`.** `_grammar_introspection` walks the tree-sitter `grammar.json` to derive the keyword / punctuation / builtin sets the Pygments lexer, the REPL completer, the TUI highlighter, and the LSP semantic-tokens legend all consume. The canonical file lives at `grammars/qvr/src/grammar.json` (regenerated by `tree-sitter generate`), which sits outside `src/quivers/` and so was excluded from the wheel build. The 0.11.0 install crashed on first import of `quivers.dsl.pygments_lexer` with `FileNotFoundError: grammars/qvr/src/grammar.json not found above ...`, which in turn blocked `qvr repl`, `qvr-lsp`, and `qvr-kernel`. A package-local copy at `src/quivers/dsl/_grammar_data/grammar.json` is now committed and included in the wheel; `_grammar_json_path()` prefers the package-local copy and falls back to the in-tree source for editable installs. `tools/sync_grammar_data.py` keeps the two copies in lockstep, with a `--check` mode CI can gate on.

## [0.11.0] - 2026-05-20

### Added

- **Homogenized DSL surface.** Every declaration follows the unified `KIND NAME : SIGNATURE [k = v, ...] [~ INIT] [BODY]` skeleton: `morphism`, `object`, `composition`, `program`, `deduction`, `signature`, `encoder`, `decoder`, `loss`, `category`, `bundle`, `schema`, `rule`, `let`, `export`. Per-role morphism keywords (`latent`, `kernel`, `observed`, `embed`, `discretize`) collapse into `morphism X : ... [role=ROLE]`. Brace-bodied declarations (`algebra X { ... }`, `deduction X : ... { ... }`, `signature X { sorts { ... } }`, `marginalize ... in { ... }`, `atoms { ... }`, `lexicon { ... }`) become indented bodies under the unified header. Effect signatures live in the option block as `[effects = [Sample, Score, Marginal, Pure]]` rather than `! E1, E2, ...`. Observation fibrations are `[via = idx]` and grouping plates are `[over = G, reduction = R]` in the option block instead of keyword clauses. Morphism replication is `[replicate = N]`. The pragma surface is `#[k = v, ...]` (outer, decorates the next declaration) and `#![k = v, ...]` (inner, decorates the enclosing module); per-line rule and lexicon pragmas (`#[learnable]`, `#[bounded]`, `parent = ...`) replace the legacy `@ learnable` marker.
- **`composition NAME as <level>` keyword.** A single surface for algebraic composition rules (algebra / semigroupoid / bilinear_form / rule), with either a registry lookup (`composition product_fuzzy as algebra`) or an indented inline body (`composition my_godel as algebra` followed by `tensor_op(a, b) = ...`).
- **`ContinuousSpace` family registry.** Eleven continuous-space constructors (`Real`, `Simplex`, `PositiveReals`, `UnitInterval`, `Sphere`, `Ball`, `Covariance`, `Correlation`, `CholeskyFactor`, `Orthogonal`, `Stiefel`, `LowerTriangular`, `Diagonal`) ship as `ContinuousSpace` subclasses dispatched by the homogenized `DiscreteConstructor` / `ContinuousConstructor` AST nodes. Discrete and continuous space initialisers share the same `object X : <init>` surface.
- **`quivers.inference.lifts` module.** Four general-purpose Bayesian-lift helpers:
  - [`bayesian_lift_parameters`](https://quivers.dev/api/inference/lifts) lifts every learnable `nn.Parameter` into a Normal-prior sample site, returning a [`MonadicProgram`](https://quivers.dev/api/continuous/programs) that SVI and NUTS consume uniformly. The new `additional_latents` argument lifts intermediate program latents as joint NUTS variables via an exact placeholder-cancellation construction; the lifted log-density equals `log p(theta) + log p_inner(z, y | x, theta)` pointwise, with no Monte-Carlo noise across leapfrog steps. The module docstring includes a methodological-notes section justifying the Normal-prior choice (maximum entropy on R^n; equivalence to L2 regularization; computational fit with NUTS) and the placeholder-cancellation theorem with proof.
  - [`lift_to_bayesian_program`](https://quivers.dev/api/inference/lifts) lifts a parameter-only morphism plus any `torch.distributions.Distribution` observation family into a Bayesian program. Define `location_fn` to read the location from a draw `rsample(x)`, a `tensor` attribute, or a forward call `prog(x)`.
  - [`lift_from_log_prob`](https://quivers.dev/api/inference/lifts) lifts a parameter-only model whose forward is already a `log_prob(x, y)` function (the VAE / encoder-decoder pattern).
  - [`monte_carlo_log_joint`](https://quivers.dev/api/inference/lifts) wraps a program so its `log_joint` MC-draws named intermediate `sample` sites and returns the conditional data likelihood, with the prior-cancellation correction applied automatically. Documented honestly as a single-sample MC estimator valid for SVI as a stochastic gradient estimator; the function's docstring notes that for rigorous NUTS the joint lift via `additional_latents` is the correct route.
- **`quivers.stochastic.deduction` package.** Reorganised the deduction-system surface from the previous flat `quivers.deduction_fit` module into a coherent package with one canonical import path. Subpackages: `primitives` (the abstract `Axiom`, `Deduction`, `Goal`, `Schedule`, `DeductiveSystem` building blocks), `fit` (point-estimate gradient fitting via `adam_fit_deduction`), `bayes` (posterior wrapping via `nuts_program_from_deduction`), `sample` (exact length-conditional forward sampling via `sample_corpus`). The model type `DeductionSystem` is re-exported from the package root alongside the operations and `bayesian_lift_parameters` (re-exported from `quivers.inference.lifts`).
- **`ScanMorphism.log_joint` accepts a dict signature.** The recurrent-cell scan morphism's `log_joint` now accepts the hidden-state trajectory either positionally as a tensor or via a `{state_key: tensor}` dict (default `state_key = "h"`), so the standard inference contract `log_joint(x, observations: dict)` works without an adapter at the call site.
- **`qvr migrate` subcommand.** Forward-migrates user `.qvr` source files across the QVR grammar release chain (v0.2.0 through HEAD). The CLI composes the adjacent-pair hop migrators in `quivers.cli.migrations` automatically; `--from VER` and `--to VER` pin the boundary, `--dry-run` reports without writing, `--output DIR` writes migrated copies. `--check` mode validates the migration chain against the panproto VCS schema diff and reports any rule removed in an adjacent grammar revision that the corresponding hop migrator has no converter for.
- **In-tree panproto VCS for the grammar.** `grammars/qvr/vcs/.panproto/` holds a content-addressed schema chain with one tagged commit per grammar release (`v0.2.0` through `v0.11.0`). `grammars/qvr/vcs/build_schemas.py` walks tagged grammar revisions, builds a `panproto.Schema` keyed by rule name, and commits each as a tagged VCS commit. The migration system uses these commits to derive coverage reports and detect uncovered removed-rule gaps in any adjacent-pair migrator.
- **Comprehensive `## Try it` sections in every example doc.** All 28 gallery examples (regressions, latent-variable models, state-space and time-series, language models, encoder-decoder, weighted deductions) ship a verified three-block runnable Try-it section: synthetic-data generation under known true parameters, an SVI fit, and a Bayesian posterior block. Every block executes in CI via `test_gallery_try_it_blocks_execute`. Illustrative-budget caveat at the top of each section explicitly notes the SVI / NUTS budgets are sized for tens-of-seconds CI runs, not production convergence.
- **Example walkthrough alignment.** All 28 example docs' `## Overview` and `## Walkthrough` prose audited against the actual `.qvr` source; the 13 docs with prose-vs-source drift (most severely `pcfg.md` and `montague-nli.md`, whose embedded `## QVR Source` blocks described entirely different models than the actual source) were rewritten in place.
- **Examples gallery index restructured** as a flat grouped list of one-line example descriptions linking to each gallery doc.
- **API reference structure expanded.** New pages for `api/inference/lifts`, `api/inference/mcmc`, `api/inference/elbo`, `api/continuous/scan`, `api/continuous/inline`, `api/stochastic/agenda`, `api/stochastic/deduction` (+ four subpages: `primitives`, `fit`, `bayes`, `sample`). The `qvr migrate`, `qvr repl`, and `qvr lsp` subcommands are documented in `api/cli.md`.
- **Denotational semantics extensions.** `docs/semantics/programs.md` gains a §7 "Bayesian lifts" with five propositions and proofs (placeholder-cancellation for the parameter lift, the observation-family lift, the log-prob lift, the single-sample MC bias bound via Jensen, the CRF-vs-PCFG distinction for `nuts_program_from_deduction`). `docs/semantics/adequacy.md` gains a §3.7b on adequacy of the lift theorems. `docs/semantics/types-and-spaces.md` §1 and §4 cover all 13 `ContinuousSpace` variants with set-builder denotations. `docs/semantics/grammar.md` rewrites `composition_rule_decl` EBNF to match the unified surface. `docs/semantics/expressions.md` §3.4 notes the dict-signature route on `ScanMorphism.log_joint`.
- **`qvr migrate` documentation.** `docs/guides/migration.md` covers the `--from` / `--to` / `--dry-run` / `--output` / `--check` flag set with worked examples.

### Changed

- **`quivers.deduction_fit` module removed.** Imports move to `quivers.stochastic.deduction` (or `quivers.inference.lifts` for `bayesian_lift_parameters`). Pre-1.0 clean break, no compat shim. The 20+ docs and tests that referenced the old path are updated.
- **Docstring cross-references converted to mkdocstrings autorefs.** All 1103 Sphinx-style `:func:`X`` / `:class:`X`` / `:mod:`X`` / `:meth:`X`` / `:attr:`X`` / `:data:`X`` / `:exc:`X`` role markers in source docstrings (132 files) are now either mkdocstrings autorefs (for internal symbols the docs build resolves) or plain inline code (for external / unresolved references). Sphinx role markers no longer render as ugly grey code spans in the API docs.
- **DSL surface drift across the entire test and doc corpus.** Every fixture, every embedded source string, every walkthrough prose reference is on the current homogenized surface. `mkdocs build --strict` produces zero warnings; `pytest tests/` reports 2009 passing, 140 skipped, zero failing.

### Fixed

- **Grammar parser-recovery bugs.** `encoder_decl` and `composition_decl` previously used `optional(body), $._newline`, which let the trailing `$._newline` swallow the next top-level statement after an indented body. Replaced with `choice(body, $._newline)` so the `$._dedent` properly terminates and the following statement parses. `parser.c`, `grammar.json`, and `node-types.json` regenerated.
- **`ScanMorphism.log_joint` dict-vs-positional adapter** unified into the morphism itself so call sites no longer need a `DictWrap` shim.
- **`_TruncNorm` distribution shim** in `quivers.continuous.inline` now carries `event_shape` and `batch_shape` attributes so the generic family-`log_prob` path treats it uniformly with stock `torch.distributions` families.
- **Formula compiler** (`quivers.formulas.compile`) emits `object Resp : FinSet N` via the homogenized `DiscreteConstructor` initialiser and accepts both old and new shapes on the reverse-pass decoder.
- **Dataset schema** (`quivers.data.schema`) emits `object X : FinSet N` in the prelude returned from `DatasetSchema.declarations_qvr` and the `compose` wrapper.
- **Compiler template-locals walker** (`quivers.dsl.compiler.programs._collect_template_local_names`) now walks the surface `SampleStep` / `ObserveStep` / `MarginalizeStep` nodes (was only walking the legacy `BindStep` IR), so locally-bound names in parametric program templates are correctly captured during alpha-renaming.
- **Compiler structural pass** (`quivers.dsl.compiler.structural._compile_signature`) reads `dim` and `vocab` from each sort and vertex-kind's `options` block (the homogenized surface) rather than from removed direct attributes. `_compile_loss` accepts numeric-literal `weight = N` in the loss option block.
- **`docs/developer/homogenization-plan.md` removed.** Internal design-tracking doc with phase counts and version anchors; not appropriate for shipped documentation.

### Editor packages

- **VS Code extension `editors/vscode-qvr` bumped to 0.6.0.** Syntax highlighting refreshed for the homogenized grammar (the unified declaration keywords, the option-block surface, the new pragma markers, the `composition NAME as <level>` keyword, the `sample` / `observe` / `score` / `marginalize` / `binders` program-step keywords). Tracks the new shared `STYLE_TABLE` so VS Code, the REPL TUI, the Pygments lexer, and the LSP semantic-tokens legend all paint the same source the same colour.
- **Zed extension `editors/zed-extension-qvr` bumped to 0.2.0.** Tree-sitter `highlights.scm` regenerated from the homogenized grammar via the shared `grammars/qvr/queries/_generate.py` script, so the Zed mirror tracks the canonical highlights file automatically.

## [0.10.0] - 2026-05-17

### Added

- **`qvr repl` — GHCi-style interactive type explorer.** Four-pane [Textual](https://textual.textualize.io/) TUI (top status bar; input editor with bracket pairing and auto-indent; eval log with live syntax highlighting; environment browser with namespace tree, fuzzy filter, and click-to-`:info`; auto-hiding watches and diagnostics strips), plus a [prompt_toolkit](https://python-prompt-toolkit.readthedocs.io/) single-line fallback (`--plain` / non-TTY). Meta-commands `:load`, `:reload`, `:type`, `:kind`, `:info` (`--python` opts in to the didactic AST), `:doc`, `:browse`, `:dump` (`--json` opts in to `model_dump_json`), `:edit` (opens `$EDITOR` and splices the result back), `:trace`, `:save`, `:watch`, `:unwatch`, `:set`, `:help`, `:quit`, with the short aliases GHCi users expect (`:l`, `:r`, `:t`, `:k`, `:i`, `:b`, `:s`, `:w`, `:h`, `:q`). Bare lines compile as appended statements into the live module or fall through to `:type`. Persistent input history at `~/.config/quivers/history` (`Ctrl-Up` / `Ctrl-Down` walks it). `Tab` cycles through env, grammar-keyword, builtin, and path completions. `Ctrl-P` opens a Textual command palette over every meta-command. `Ctrl-G` / `Ctrl-O` / `F8` evaluate; the bindings are picked to clear every layer of OS, terminal, XON/XOFF, and `TextArea` keymap interference on macOS, Linux, and Windows. Install with `pip install 'quivers[repl]'`.
- **Live syntax highlighting shared with the editor.** A single `STYLE_TABLE` and tree-sitter-driven tokenizer (`quivers.cli.repl_highlight`) feeds the TUI's `RichLog`, the prompt_toolkit lexer, the Jupyter kernel's mimetype hint, and the LSP's `semanticTokens/full` legend. The tokenizer is env-aware: identifiers the grammar can't classify in an ERROR context are upgraded to the env-known kind (`type` / `function` / `namespace`), so the same name reads the same colour across every surface. Adding a keyword to `grammars/qvr/grammar.js` paints it everywhere automatically.
- **File-watcher auto-reload.** The TUI polls the loaded file's mtime once per second and re-runs `:reload` when it advances, printing the diff. Pinned `:watch` expressions re-evaluate against the new env. Off via `:set autoload_on_save=false`.
- **Pinned watches.** `:watch EXPR` adds EXPR to a dedicated panel (auto-hidden when empty) and re-evaluates after every recompile; `:unwatch EXPR` removes one, `:unwatch` alone clears all.
- **Click-to-info and click-to-edit.** Identifiers in rendered eval-log output (anything the env classified as a type / function / namespace) are clickable links that fire `:info NAME`. The `-- declared at PATH:LINE:COL` footer underneath each `:info` body is also clickable; it launches `$EDITOR +LINE PATH`.
- **Inline diagnostic markers.** Compile, parse, and constraint errors that carry a known location move the input pane's cursor selection to the offending span so the user sees where to look without leaving the editor.
- **Jupyter kernel.** `qvr-kernel install` (or `qvr kernel install`) registers a `quivers` kernelspec whose cell evaluator is the same `ReplSession` driving the REPL. Cells with a leading `:` dispatch to meta-commands; blank lines split independent statement chunks within a cell. Tab-completion (`do_complete`) and Shift-Tab inspect (`do_inspect` → `:info`) share the REPL's completer and renderer. The kernelspec advertises `pygments_lexer: qvr` so notebook frontends highlight cells via the bundled Pygments lexer.
- **`qvr-lsp` — Language Server (LSP 3.17).** [pygls](https://github.com/openlawlibrary/pygls) 2.x server with incremental document sync, `publishDiagnostics` (parser + constraint solver + compiler with source ranges), `semanticTokens/full` (driven by the shared `STYLE_TABLE`), `hover` (QVR declaration sliced verbatim from the original source plus the didactic AST stacked beneath under a collapsed `<details>`, pretty-printed one field per indented line), `definition`, `references`, `documentSymbol` (`Class` for objects/spaces, `Function` for morphisms, `Variable` otherwise), `completion` (same engine as the REPL), and `formatting` (canonical re-emission via [`module_to_source`](https://quivers.dev/api/dsl/emit)). Install with `pip install 'quivers[lsp]'`. New console scripts `qvr-lsp` and `qvr-kernel`; new subcommands `qvr repl`, `qvr lsp`, `qvr kernel`.
- **First-party VS Code / Cursor extension.** `editors/vscode-qvr` (v0.5.0) bundles a [`vscode-languageclient`](https://github.com/microsoft/vscode-languageclient-node) bridge to `qvr-lsp` plus the existing TextMate grammar. Auto-discovers the server in (1) `qvr.lsp.path` (with `${workspaceFolder}` expansion), (2) `<workspace>/.venv/bin/qvr-lsp`, (3) `<workspace>/.venv/Scripts/qvr-lsp.exe`, (4) `$VIRTUAL_ENV/bin/qvr-lsp`, (5) `$PATH`. Configurable via `qvr.lsp.enabled`, `qvr.lsp.path`, `qvr.lsp.args`.
- **First-party Zed extension wiring.** `editors/zed-extension-qvr` adds `qvr-lsp` as a `language_server` entry; Zed spawns it automatically on `.qvr` files.
- **`:save FILE` meta-command.** Writes the live module (including any statements appended in the session) back to disk via `module_to_source`. Defaults to the loaded path when no argument is given.
- **Optional dependency groups.** `[repl]` (Textual, prompt_toolkit, rich, ipykernel, jupyter_client) and `[lsp]` (pygls, lsprotocol). `pip install quivers` alone keeps the core dependency list unchanged — none of the interactive tooling is mandatory.
- **Comprehensive interactive guide.** New [`guides/repl-and-lsp.md`](https://quivers.dev/guides/repl-and-lsp) covers every meta-command, every keybinding (with the cross-platform reasoning), the layout, the file watcher, semantic highlighting, themes, the Jupyter kernel, the LSP capabilities, and per-editor wiring instructions. Cross-linked from the README, `docs/index.md`, `getting-started/installation.md`, `getting-started/quickstart.md`, and `getting-started/highlighting.md`.

### Changed

- **panproto bumped to >=0.47.3 and panproto-grammars-all to >=0.47.3.** The current QVR tree-sitter grammar (with the `alias`, `export`, `program`, kernel-decl forms) is now vendored upstream; the local-grammar override (`QVR_USE_LOCAL_GRAMMAR=1`) is no longer necessary for either the runtime or the CI test suite.

### Fixed

- **pygls 2.x API migration.** `LanguageServer.publish_diagnostics` was removed upstream in favour of `text_document_publish_diagnostics(PublishDiagnosticsParams(...))`. The previous call surfaced as an `AttributeError` dialog in VS Code on every save.

## [0.9.1] - 2026-05-16

### Fixed

- **`MonadicProgram.log_joint` rank-promotes upstream continuous values for single-arg steps.** When a draw step's `args` was a single name, `_resolve_input` returned the env tensor verbatim, so a 1-D continuous draw (the shape `Guide.rsample` emits for a 1-D `Euclidean` codomain) fed `nn.Linear` as a `(B,)` row vector and crashed the downstream `_NeuralSource` matmul with `mat1 and mat2 shapes cannot be multiplied (1xB and 1xH)`. Single-arg continuous inputs are now promoted to `(B, 1)` via the same rule `_stack_tensors` already applied for the multi-arg branch, with integer-dtype inputs (which feed `nn.Embedding` lookups) left untouched. `_NeuralSource.forward` also unsqueezes a stray rank-1 input as a belt-and-braces guard against custom `ContinuousMorphism`s regressing the same way. Affects every shipped `Conditional*` family sitting downstream of a 1-D continuous step; surfaced by direct `MonadicProgram(steps=[...])` users on the first batched `svi.step`.

## [0.9.0] - 2026-05-15

### Added

- **Comprehensive PyTorch primitive surface for let-expression bodies.** The let-expression compiler now resolves 86 named primitives drawn from `torch.nn.functional` and `torch`: every standard activation (`relu`, `gelu`, `silu`/`swish`, `mish`, `elu`, `selu`, `leaky_relu`, `prelu`, `rrelu`, `hardtanh`, `hardshrink`, `softplus`, `softshrink`, `softsign`, `hardsigmoid`, `hardswish`, `sigmoid`, `logsigmoid`, `tanh`, `tanhshrink`, `threshold`, `glu`), simplex maps (`softmax`, `log_softmax`, `softmin`, `normalize`), pointwise transcendentals (`exp`, `expm1`, `log`, `log1p`, `log2`, `log10`, `sqrt`, `rsqrt`, `square`, `abs`, `neg`, `sign`, `reciprocal`, `clamp`), trig / hyperbolic (`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `asinh`, `acosh`, `atanh`), rounding (`floor`, `ceil`, `round`, `trunc`), special functions (`erf`, `erfc`, `erfinv`, `lgamma`, `digamma`), `dim=-1` reductions (`sum`, `mean`, `var`, `std`, `min`, `max`, `argmin`, `argmax`, `prod`, `amax`, `amin`, `logsumexp`, `norm`), cumulative / ordering ops (`cumsum`, `cumprod`, `cummax`, `cummin`, `flip`, `sort`), and training-mode primitives (`dropout`, `alpha_dropout`, `layer_norm`, `rms_norm`). Reductions take `dim=-1` by convention; reductions over a named axis go through the typed `contraction` surface.
- **User-defined programs callable from encoder bodies.** Encoder / decoder / loss rule bodies (and any let-expression context) can now invoke top-level `program` declarations, `let`-bound morphisms, `encoder`s, `decoder`s, and `deduction`s by name. The call form `f(arg, ...)` resolves first against the primitive table, then against the structural-globals dict, then against the user-declared constructor set. A deterministic program is a Dirac Kleisli arrow embedding Smooth into Kleisli(Giry); calling it from an encoder body composes the two Smooth pieces and stays in Smooth.
- **Compile-time arity checking on let-expression calls.** For user-defined callables (`Morphism`, `MonadicProgram`, plain Python callables) the compiler verifies the positional argument count at compile time and raises `CompileError("call to 'f': expected N positional argument(s), got M")`. Variadic callables (`*args`) skip the check. `Morphism` is unary; `MonadicProgram` arity equals `len(params)` when present, else 1.
- **Runtime tensor-shape errors wrapped at call sites.** A `RuntimeError` or `TypeError` raised inside a user-defined callable surfaces as `CompileError("call to 'f' failed: ...")`, so shape mismatches name the call site instead of producing a bare PyTorch trace.
- **DSL `[init=auto]` annotation on latent declarations.** `latent f : A -> B [init=auto]` overrides the default `randn * scale` init with the algebra's initialization recipe. Through `LatentMorphism`'s sigmoid bijector (for ProductFuzzy / Boolean / Gödel / Łukasiewicz / Probability) the raw parameter is set via `logit(value)`; for other algebras the recipe is applied to the raw parameter directly. The annotation rides on the existing `option_block` grammar; no new keywords.
- **Encoder factory form: `encoder NAME over SIG using FACTORY [k=v, ...]`.** An alternative to the explicit `{ ... }` body that invokes a shipped builder from `quivers.structural.shapes` (`rnn_encoder`, `transformer_encoder`, `bow_encoder`, `tree_lstm_encoder`, `gnn_encoder`) with optional kwarg overrides. The two forms are mutually exclusive on one declaration and can coexist in the same module. The registry mapping factory name → import path lives in `quivers.dsl.compiler.structural._ENCODER_FACTORY_REGISTRY`.
- **`quivers.analysis` package** — algebra-guided training tooling.
  - [`ChainShape.from_module(module)`](https://quivers.dev/api/analysis/chain_shape) walks a compiled QVR `Module` and produces a per-step record (`StepShape`) with bound variable name, source line / col, chain depth (1-indexed at the first stochastic bind), governing algebra, and inferred intermediate axis size.
  - [`Algebra.init_spec(depth, intermediate_size) -> InitSpec`](https://quivers.dev/api/analysis/init_spec) returns the closed-form initialization recipe per algebra (product-fuzzy `p ≈ ln(2)/k`, Łukasiewicz `p ≈ 1/k`, log-prob `-ln k`, Markov logits at 0, tropical/max-plus/real `1/√k`, Boolean/Gödel idempotent at 1/2, probability/counting `1/k`). [`recommend_init`](https://quivers.dev/api/analysis/init_spec) maps every latent in a module to its `InitSpec`; [`apply_init_spec`](https://quivers.dev/api/analysis/init_spec) materializes the recipe onto a learnable tensor via `torch.nn.init`.
  - [`saturation_warnings(module)`](https://quivers.dev/api/analysis/saturation) returns source-keyed `SaturationWarning` diagnoses for every latent whose recipe differs materially (> 20% in location or scale) from a default `Normal(0, 1)`.
- **Type-driven contraction wiring.** `contraction NAME(args) : DOM -> COD` blocks no longer require a hand-written einsum string. The compiler infers the einsum from the typed signature: axes that appear in the output propagate; axes that appear in ≥ 2 inputs but not the output get contracted via the rule's join; axes that appear in exactly one input but not the output are flagged with a source-keyed error pointing at the disambiguators. Two opt-in clauses for the cases inference can't derive: `share T1, T2, ...` keeps the listed axes element-wise even when shared across inputs; `wiring "<einsum>"` remains as the explicit escape hatch (diagonal extraction, reorderings, etc.).

## [0.8.0] - 2026-05-15

### Changed

- **BREAKING: `fit(..., sampler=...)` renamed to `fit(..., method=...)`.** SVI is not a sampler (it fits a variational `Guide` by optimization); the parameter selects an inference algorithm. The literal values (`"nuts"`, `"hmc"`, `"svi"`) are unchanged. Update call sites `sampler="..."` → `method="..."`.
- **BREAKING: random-effect terms emitted in non-centered form by default.** `(slope | g)` formulae now compile to a standard-Normal plate draw `z_g_<slope> : g <- Normal(0, 1)` plus a deterministic `let alpha_g_per_row = sigma_g * z_g_<slope>[g_idx]`, rather than the textbook centered `alpha_g : g <- Normal(0, sigma_g)`. Same posterior mathematically; the funnel that wrecks centered hierarchical sampling under HMC / NUTS and under-shrinks variance components under VI is gone. Pass `fit(..., reparameterize="centered")` to recover the previous behaviour.

### Added

- **`fit(..., guide=...)`** exposes guide selection for SVI (previously hard-coded to [`AutoNormalGuide`](https://quivers.dev/api/inference/guides/normal)). Accepts any [`Guide`](https://quivers.dev/api/inference/guides/base) subclass: `AutoMultivariateNormalGuide`, `AutoLowRankMultivariateNormalGuide`, `AutoLaplaceApproximation`, `AutoIAFGuide`, etc. The class is constructed internally with `(program, observed_names=...)`.
- **`fit(..., reparameterize=...)`** controls the parameterization of random effects. `"noncentered"` (default; recommended by Stan / brms) or `"centered"`. `formula_to_qvr` takes the same parameter; `BayesianFit.reparameterize` records the choice so `qvr_source` echoes the actual emitted form.
- **[Tutorial 8: Analysis pipelines](https://quivers.dev/tutorials/python/08-analysis-pipelines).** Step-by-step walkthrough of the formula → fit → diagnostics surface on synthetic data: Gaussian SVI fit, hierarchical SVI, NUTS Bernoulli + PSIS-LOO model comparison, ArviZ posterior-predictive checks, the lens round-trip. Every Python block verified end-to-end against the running runtime.

### Fixed

- **NUTS / HMC on hierarchical formula models** no longer dies with `Sizes of tensors must match except in dimension 1`. `MonadicProgram._stack_tensors` broadcasts size-1 leading dims against the maximum batch in the input list, so a scalar latent (`sigma`) and a per-row tensor (`mu`) can be concatenated ahead of an indexed observe.

## [0.7.1] - 2026-05-15

### Changed

- **`FormulaToQVRModule` complement is `FormulaData`, not `Formula`.** The lens was declared as `Lens[Formula, Module, Formula]` — the lazy function-lens idiom in which the entire source rides as complement and `backward` is `const`. The honest setup is `Lens[Formula, Module, FormulaData]`: the structural fields of the formula (which columns exist, intercept flag, random-effect group / slope structure, family choice, response identifier) are recoverable from the emitted `Module` via a new `_decode_module` walker, and only the un-decodable fields ride in the complement (per-row data arrays, original pre-[`_qvr_name`](https://quivers.dev/api/formulas/formula) identifier names, `term` / `name` presentation labels, the original formula string). `backward(module, complement)` now performs a real decode + fuse pass. GetPut holds for every formula. New public symbol: [`FormulaData`](https://quivers.dev/api/formulas/formula#quivers.formulas.formula.FormulaData) in `quivers.formulas.formula`.

## [0.7.0] - 2026-05-15

### Changed

- **BREAKING: `quantale` → `algebra` across DSL, Python API, and docs.** The `quantale` keyword and every `Quantale`-named symbol overclaimed the algebraic structure: seven of the eleven built-in cases fail strict quantale-distributivity in [Kelly's sense](https://ncatlab.org/nlab/show/enriched+category). The new term *algebra* names the structure $(V, \otimes, \oplus, \mathbf{1})$ honestly; the subclass that does satisfy the strict laws keeps the name *strict quantale* and is identified inline in [Algebras §2](https://quivers.dev/semantics/algebras/#2-algebraic-scope). Migration:

  | Old | New |
  |-----|-----|
  | `quantale X` (DSL keyword) | `algebra X` |
  | `Quantale` (abstract base) | `Algebra` |
  | `BooleanQuantale`, `LukasiewiczQuantale`, `GodelQuantale`, `TropicalQuantale`, `MaxPlusQuantale`, `LogProbQuantale`, `RealQuantale`, `ProbabilityQuantale`, `CountingQuantale`, `MarkovQuantale` | `BooleanAlgebra`, `LukasiewiczAlgebra`, `GodelAlgebra`, `TropicalAlgebra`, `MaxPlusAlgebra`, `LogProbAlgebra`, `RealAlgebra`, `ProbabilityAlgebra`, `CountingAlgebra`, `MarkovAlgebra` |
  | `ProductFuzzy` | `ProductFuzzyAlgebra` |
  | `DualQuantale`, `CustomQuantale`, `QuantaleFromCallables` | `DualAlgebra`, `CustomAlgebra`, `AlgebraFromCallables` |
  | `QuantaleHomomorphism` | `AlgebraHomomorphism` |
  | `Algebra.compatible_quantales()` | `Algebra.compatible_algebras()` |
  | `_QUANTALE_REGISTRY`, `_register_extra_quantales` | `_ALGEBRA_REGISTRY`, `_register_extra_algebras` |
  | compiler env binding `__quantale__` | `__algebra__` |
  | `QuantaleDecl` AST node | `AlgebraDecl` |
  | `quivers.core.quantales` module | `quivers.core.algebras` |
  | `quivers.core.quantale_morphisms` module | `quivers.core.algebra_morphisms` |
  | `quivers.stochastic.quantale` re-export | **deleted**; import `MarkovAlgebra`, `MARKOV` from `quivers.core.algebras` |
  | `quivers.Algebra` (Eilenberg-Moore monad algebra) | `quivers.MonadAlgebra` (the public re-export; inside `quivers.monadic.algebras` the class is still named `Algebra`) |

  Singletons (`PRODUCT_FUZZY`, `BOOLEAN`, `LUKASIEWICZ`, `GODEL`, `TROPICAL`, `MAX_PLUS`, `LOG_PROB`, `REAL`, `PROBABILITY`, `COUNTING`, `MARKOV`, `REICHENBACH`, `MATERIAL_IMPLICATION`) keep their names. Registry key strings (`"product_fuzzy"`, `"boolean"`, ...) keep their names.

### Added: analysis pipelines (formula → fit → diagnostics)

- **`quivers.formulas`: brms-style formula frontend.** A typed AST lens compiles `y ~ x + (1 | g)` formulas through the existing QVR DSL without touching source strings: the lens emits a [`quivers.dsl.ast_nodes.Module`](https://quivers.dev/api/dsl/ast_nodes) directly and the existing Compiler consumes it. R / brms behaviour is faithful: orthogonal polynomials by default (`poly(x, k)` matches `stats::poly`), one coefficient per design-matrix column (`poly(x, 2)` produces `beta_poly_x_2_1` / `beta_poly_x_2_2`), R-style numeric transforms wired in (`log`, `exp`, `sqrt`, ...), and the family registry (`gaussian`, `bernoulli`, `binomial`, `categorical`, `poisson`, `negative_binomial`, `gamma`, `beta`, `student_t`, `cumulative`) drives the inverse-link + observe step. One-line entry is `fit("y ~ x + (1|g)", data=df, family=, sampler=, ...)` returning a [`BayesianFit`](https://quivers.dev/api/formulas/fit) `dx.Model`; `formula_to_qvr` emits the same module as canonical `.qvr` source. Gated behind the `formulas` extra.
- **`quivers.data`: DataFrame schema bridge.** [`DatasetSchema`](https://quivers.dev/api/data/schema) turns a pandas / polars / Narwhals-compatible dataframe into the object cardinalities, observations dict, and plate-index codes a QVR program needs. `compose(qvr_body, schema)` prepends inferred `object X : N` declarations to a user-written program body so the user only writes the program body. Four missing-data policies: `raise`, `drop`, `impute`, `mask`. Gated behind the `data` extra.
- **`quivers.diagnostics`: ArviZ adapter.** Glue layer between quivers' inference records and the ArviZ 1.x `xarray.DataTree` surface. [`to_datatree`](https://quivers.dev/api/diagnostics/arviz_io) wraps quivers' per-site sample tensors, log-densities, acceptance rates, and divergences into the canonical ArviZ groups (consumable by `plot_trace`, `plot_forest`, `plot_ppc`, `loo`, `compare`, `hdi`, ...). [`compare`](https://quivers.dev/api/diagnostics/comparison) delegates to ArviZ's PSIS-LOO ranking ([Yao et al. 2018](https://doi.org/10.1214/17-BA1091)). [`posterior_predictive_check`](https://quivers.dev/api/diagnostics/predictive_checks) computes the canonical posterior-predictive p-value for a user-chosen test statistic. Gated behind the `diagnostics` extra.
- **`quivers.dsl.emit`: AST → `.qvr` source serializer.** [`module_to_source`](https://quivers.dev/api/dsl/emit) walks a `Module` AST and produces canonical `.qvr` source; the round-trip `loads(module_to_source(m)) == m` is exercised on every formula in the test suite.
- **`TransformedMorphism`.** `Morphism.change_base`, `.dagger`, `.trace`, and `.refactor` now return a [`TransformedMorphism`](https://quivers.dev/api/core/morphism_transformations) whose `.tensor` is recomputed from the source morphism's tensor on every access, keeping autograd graphs alive across transforms.
- **Posterior-recovery test marker.** Ten end-to-end recovery tests under `tests/test_formulas.py::TestPosteriorRecovery` fit synthetic data with known true coefficients (Gaussian / Bernoulli / Poisson / Gamma, hierarchical random intercepts, multi-predictor regression, log transforms, polynomial terms, interactions, random slopes); marked `@pytest.mark.slow` and deselected by default (`pytest --runslow tests/` to include).

### Changed: regression examples

- Drop the spurious `x : Resp <- Normal(0, 1)` declarations from every regression example (`bayesian_regression`, `beta_regression`, `dirichlet_regression`, `horseshoe_regression`, `negbin_regression`, `zip_regression`): predictors are exogenous data and flow through the host-data channel as free variables in `let` expressions, not as latent draws. Gallery markdown explainers updated to match.

## [0.6.0] - 2026-05-14

### Added

- **Factor expressions: `let f = factor v_1 : I_1, ..., v_n : I_n in <body>`.** A new let-expression form that assembles an indexed tensor of shape `(|I_1|, ..., |I_n|, *body_shape)` by evaluating `<body>` once per cell of the Cartesian product of binder indices. The categorical content is the left adjoint of multi-axis indexing: factor is to indexing as a (co)limit cone is to its components. A single-binder pattern-match form `factor v : I in { 0 -> e_0, 1 -> e_1, ... }` is also supported for cell-structured priors (label coverage and in-range labels are checked at compile time). Closes [#19](https://github.com/quivers-dev/quivers/issues/19).

## [0.5.0] - 2026-05-13

### Headline additions

- **Axis-role surface on every distribution clause.** Kernel
  declarations, latent priors, sample steps, and observe steps
  accept an optional `over <axes> [iid over <axes>]` post-clause.
  `over` names the **event axes** of the family; remaining axes are
  iid (categorically a product of independent distributions).  Axis
  names resolve against the named factors of the surrounding
  morphism's dom/cod; `dom`/`cod` are shortcuts when that side is a
  single unfactored object.  The axis count must match the family's
  declared `event_rank` (0 / 1 / 2 for scalar / vector / matrix
  families); mismatch is a compile-time error rather than a silent
  reinterpretation, preserving the categorical distinction between
  a dense MVN over `dim(A)*dim(B)` and a `MatrixNormal` with
  Kronecker structure `V (X) U`.
- **Unified `kernel` keyword.** The `continuous` and `stochastic`
  declaration keywords are removed.  A `kernel f : A -> B`
  declaration without a `~` clause is a finite-set lookup-table
  kernel; with `~ Family [options] [axes]` it is a parametric kernel
  whose family parameters come from the input by a neural parameter
  network at sample time.
- **Latent morphism priors.** A `latent f : A -> B ~ Family(args)
  [options] [over <axes>]` clause puts a prior on the morphism's
  representing tensor (factor-analysis / PPCA / BNN idiom).
- **Four new conditional families.**
  [`ConditionalMatrixNormal`](https://quivers.dev/api/continuous/families#quivers.continuous.families.ConditionalMatrixNormal)
  (Kronecker covariance, event_rank 2);
  [`ConditionalInverseWishart`](https://quivers.dev/api/continuous/families#quivers.continuous.families.ConditionalInverseWishart)
  (conjugate covariance prior, event_rank 2);
  [`ConditionalGaussianProcess`](https://quivers.dev/api/continuous/families#quivers.continuous.families.ConditionalGaussianProcess)
  (RBF / Matern 5/2 / linear kernels with learnable length scale
  and amplitude, event_rank 1); and
  [`ConditionalHorseshoe`](https://quivers.dev/api/continuous/families#quivers.continuous.families.ConditionalHorseshoe)
  (Carvalho-Polson-Scott global-local shrinkage with a 16-point
  Gauss-Legendre quadrature giving the exact marginal log-prob,
  event_rank 1).
- **Example gallery, 36 examples.** Regression (Bayesian, beta,
  Dirichlet, negative-binomial, horseshoe, ZIP); latent-variable
  (factor analysis, PPCA, LDA, IRT-2PL, PMF, BNN, GMM, VAE);
  time-series and state-space (HMM discrete, continuous HMM,
  linear-Gaussian SSM, deep Markov, AR(1), stochastic volatility,
  changepoint, Weibull survival); sequence architectures (vanilla
  RNN, LSTM, GRU, bidirectional RNN, transformer; all as language
  models; one seq2seq with encoder + decoder); formal grammars
  (PCFG, CCG, Lambek calculus, multimodal TLG, custom rules,
  Montague NLI, quantifier scope, event-structure latent class).
  Each example uses at least one distinguishing quivers feature
  (axis-role priors, marginalize, change_base, encoder block,
  scan, deduction declarations) and runs end-to-end on synthetic
  data.

### Refactors

- `src/quivers/continuous/bayesian.py` renamed to `plate.py` and
  further split: `_DeterministicMorphism`, `cumsum`, `softmax`,
  `cholesky_quad_form` moved to `quivers.continuous.deterministic`;
  `CholeskyFactor` continuous space moved to
  `quivers.continuous.spaces`; `LKJCorrelationFactor` and
  `Truncated` moved to `quivers.continuous.families`; `plate.py`
  now strictly holds the plate / vectorized-observe /
  grouped-marginalize machinery.
- `src/quivers/dsl/compiler.py` (~6300 LOC) split into a package
  `src/quivers/dsl/compiler/` with one module per concern
  (`_prelude`, `core`, `declarations`, `programs`, `structural`,
  `deductions`, `resolution`, `expressions`).  Public import paths
  unchanged.

A substantive expansion of the inference layer plus the full
implementation of scoped grouped `marginalize` blocks (issue #9),
a unified distribution family registry with every torch.distributions
family exposed inline, the Tier-1 through Tier-6 benchmark grid
emitting `docs/developer/inference-benchmarks.md`, and the
categorical refinements from issues #15-#17 (algebra duality,
shape-aware change-of-base, storage-level shape compatibility).
Pre-1.0 clean break: no backwards-compatibility shims; user code
that relied on the `SVI(loss=...)` keyword should switch to
`SVI(objective=...)`, `Predictive(guide=...)` should use the
positional `posterior` argument, and imports from
`quivers.core.extra_algebras` move to `quivers.core.algebras`.

### Added: algebra duality and user-defined algebras

- **`Algebra.dual()`** returns a `DualAlgebra` whose
  `tensor_op` and `join` swap roles under the de-Morgan
  involution. `ProductFuzzy.dual` gives the canonical
  Reichenbach-flavor probabilistic-implication composition
  (`⊗ = noisy-OR`, `⋁ = product reduction`); `Boolean.dual`
  gives `(OR, AND)`; `Lukasiewicz.dual` gives the bounded-sum
  t-conorm pair; `Godel.dual` gives `(max, min)`.
- **Named singletons** `REICHENBACH`, `BOOLEAN_DUAL`,
  `DUAL_LUKASIEWICZ`, `DUAL_GODEL` exported from
  `quivers.core.algebras` and registered with the DSL algebra
  catalog so users can write `algebra reichenbach`.
- **`CustomAlgebra`** accepts custom `tensor_op` and `join`
  / `unit` / `zero` / `negate` callables for arbitrary
  user-defined algebras, with construction-time sanity checks
  on the identity / absorbing axioms.

### Added: functorial change-of-base

- **`MorphismTransformation` ABC** in
  `quivers.core.morphism_transformations`: shape-aware
  change-of-base for transformations that don't factor pointwise
  through a algebra homomorphism. Concrete subclasses:
  `Softmax(axis_object)`, `L1Normalize(axis_object)`,
  `L2Normalize(axis_object)`, `BayesInvert(prior)`.
- **`Morphism.change_base`** now dispatches on either a
  `AlgebraHomomorphism` (pointwise) or a `MorphismTransformation`
  (shape-aware). The latter may swap the morphism's domain and
  codomain (used by `BayesInvert`).

### Added: first-class transformations in the DSL

- **Trans values** are now full DSL values: a transformation (a
  `AlgebraHomomorphism` or `MorphismTransformation`) can be
  let-bound, composed with `>>>`, and passed to `change_base`.
  The transformation namespace is disjoint from the morphism
  namespace; let-binding routes based on the RHS shape.
- **Constructors** are bare-verb names (`softmax(B)`,
  `l1_normalize(B)`, `l2_normalize(B)`, `bayes_invert(prior)`).
  The Python-side factory names in
  `quivers.core.morphism_transformations` follow the same
  spelling, `softmax`, `l1_normalize`, `l2_normalize`,
  `bayes_invert`, replacing the previous `*_over` suffixes.
- **Singletons** (`expectation`, `log_prob`, `material_implication`,
  `boolean_embedding`, `probability_clamp`, `probability_to_real`,
  `counting_from_real`, `counting_to_real`, `threshold`, `max_plus`)
  resolve by bare name, both directly inside `change_base` and as
  let-bindings (`let phi = expectation`).
- **`t1 >>> t2`** composes two transformations; nested chains
  flatten and each adjacent `target` / `source` boundary is
  type-checked at compile time. Inline or via let:
  ```
  let phi = softmax(B) >>> expectation
  let g = f.change_base(phi)
  ```

  Pre-1.0 clean break: the previous mini-surface
  `change_base(softmax_over(B))` is removed. Users on 0.4.x
  rename `softmax_over` → `softmax`, `l1_normalize_over` →
  `l1_normalize`, `l2_normalize_over` → `l2_normalize` (DSL and
  Python API both).

### Added: multi-observe grouped `marginalize` blocks

A grouped `marginalize` block now supports multiple `observe`
steps in the same body, each carrying its own `via <idx>` clause.
The runtime scatter-sums each observe's `(N_m, K)` per-row
per-class log-likelihood into the same `(|G|, K)` accumulator
before the log-sum-exp; categorically the right Kan extension
along the coproduct fibration $\coprod_m r_m : \coprod_m
\mathrm{Resp}_m \to G$. The single-observe case is the unary
slice; the multi-observe case unblocks hierarchical-Bayes
models where multiple heterogeneous response axes share a
per-group class indicator (the canonical pattern in the Stan
likelihoods that motivated the work).

- Surface change: the `via <idx>` clause moves from the
  `marginalize` header to each `observe` step. The marginalize
  header now declares only the grouping plate (`over G` or
  `over G * H`); each observe inside the body carries its own
  `via <idx>` (or `via product(idx_a, idx_b)`) clause. A
  grouped body whose observe lacks a `via` is rejected at
  compile time with a typed error.
- Runtime: `quivers.continuous.bayesian.marginalize_grouped`
  accepts either a single `(N, K)` log-likelihood tensor and
  fibration (single-observe path) or a parallel list of
  `(N_m, K)` tensors and fibrations (multi-observe path).
- Pre-1.0 clean break: the previous `marginalize ... over G via
  idx in { ... }` header form is removed. Users on 0.4.x with
  a grouped marginalize block move the `via <idx>` clause from
  the header onto the observe inside the body; a single
  per-block fibration becomes a single observe carrying that
  fibration. Multi-block patterns where two marginalize blocks
  shared a class prior collapse to a single block with two
  observes (per the canonical pattern in the issue that
  motivated this).
- `src/quivers/dsl/examples/event_structure.qvr` updated to the
  single-block-with-two-observes form.

### Added: documentation overhaul

- Two-track tutorial structure: a new **QVR DSL track** (seven
  chapters, model development to inference, side-by-side with
  PyMC / NumPyro / Stan) and a refreshed **Python API track**
  (two new chapters covering first-class transformations and
  the composition-rule hierarchy).
- New denotational-semantics page,
  `docs/semantics/composition-rules.md`, formalizing the
  `CompositionRule → Semigroupoid → Algebra` hierarchy,
  operadic n-ary contractions via flat wirings, and the sort
  `Trans[V, W]` for first-class transformations.
- New conceptual guide `docs/guides/transformations.md` covering
  the transformation surface and the composition-rule hierarchy
  end-to-end.
- Updated `docs/semantics/grammar.md` and `docs/guides/dsl.md`
  EBNF productions to reflect 0.5.0 surface: `>>>`, `change_base`,
  composition-rule keywords, contraction declarations, grouped
  `marginalize`, the full compose-operator family.
- `README.md` and `docs/index.md` rewritten with separate
  framings (probabilistic-programming user vs library
  developer); architecture and inference-stack diagrams render
  in Mermaid.
- New module `quivers.core.trans` exposing the `TransSeq` class
  and `compose_trans` function as the Python-side surface for
  the DSL's `>>>` operator; `Morphism.change_base` accepts
  `TransSeq` natively.
- QVR syntax highlighting refreshed across all three rendering
  surfaces: the Pygments lexer
  (`src/quivers/dsl/pygments_lexer.py`), the tree-sitter
  highlights query (`grammars/qvr/queries/highlights.scm`), and
  the VSCode TextMate grammar
  (`editors/vscode-qvr/syntaxes/qvr.tmLanguage.json`).
- Restored the MkDocs hook
  `docs/hooks/register_qvr_lexer.py` and wired it through
  `mkdocs.yml`; Mermaid rendering enabled via `pymdownx.superfences`
  custom-fence classifier plus a `mermaid-init.js` themer.

### Added: shape compatibility under product / factored codomains

- **Storage-level init check**: `observed f : A -> B = from_data("KEY")`
  now matches the init tensor against the declared codomain on
  *numel* rather than per-axis shape. A flat init whose total
  cardinality matches a declared product codomain is accepted
  and reshaped to the factored layout.
- **`Morphism.refactor(domain=..., codomain=...)`** exposes the
  reshape as a user-facing method: switch a morphism's view
  between flat and product factorings of isomorphic objects.

### Changed: module consolidation

- `quivers.core.extra_algebras` is **deleted**. All its classes
  (Lukasiewicz, Godel, Tropical, MaxPlus, LogProb, Real,
  Probability, Counting) and singletons now live in
  `quivers.core.algebras` alongside ProductFuzzy and Boolean.
  Internal imports updated; user code that imported from
  `extra_algebras` must update to import from `algebras`.

### Added: distribution-family wrappers

- **`ConditionalMixture`** wraps a `ConditionalX` family in a
  K-component mixture with learnable mixture logits.
- **`ConditionalIndependent`** reinterprets a base distribution's
  trailing batch dim as an event dim (analogue of
  `torch.distributions.Independent`).
- **`ConditionalTransformed`** pushes a base through a chain of
  bijectors, applying the log-det-Jacobian correction in `log_prob`.

### Fixed: HMC at constrained-support boundaries

- HMC's potential function now catches `torch.distributions`'
  support-validation errors and returns `-inf`; the kernel reads
  non-finite log-densities as divergent transitions and rejects
  them in the Metropolis step. Eliminates the prior ERROR cells
  in the benchmark matrix at the Gamma / InverseGamma /
  HalfNormal support boundaries.

### Changed: codebase-wide American spelling

- All British spellings (centered / normalize / parameterize /
  optimize / reparameterise / recognize / factorize / initialise
  / specialize / organize / minimize / maximize / discretize and
  their derived forms) converted to American spellings.
  `eight_schools_centred.qvr` renamed to `eight_schools_centered.qvr`
  with the program names updated to match.

### Added: unified distribution family registry

- **`FamilySpec` and `ParamSpec`** in
  `quivers.continuous.family_spec`, a single source of truth per
  family. Both the conditional path
  (`_IndependentConditional` and the hand-written `ConditionalX`
  classes) and the inline path (`FixedDistribution` /
  `MixedInlineDistribution`) read from the same record. Replaces
  the previous duplication between `families.py` and `inline.py`.
- **Inline coverage for 11 previously registry-only families**:
  Cauchy, Laplace, Gumbel, StudentT, Chi2, InverseGamma, Weibull,
  Pareto, Kumaraswamy, ContinuousBernoulli, FisherSnedecor. Every
  family declared via `_make_family` now auto-registers its
  fixed-inline factory, mixed-inline builder, and support
  constraint from the spec.
- **New families**: ConditionalPoisson, ConditionalGeometric,
  ConditionalNegativeBinomial, ConditionalVonMises plus their
  inline factories. Brings the registry to 34 distinct
  distribution families.
- **`_IndependentConditional` is shape- and discreteness-aware**:
  continuous-reparameterised, continuous-non-reparameterised
  (VonMises), and discrete (Poisson / Geometric / Bernoulli /
  Categorical) all share the same generic conditional class via
  a `discrete` flag plus a fall-back to `.sample()` when the
  underlying distribution lacks `rsample`.

### Added: benchmark suite expansion

- **Tier 1 conjugate**: normal_inverse_gamma (joint mean / variance
  recovery), gamma_exponential, bayes_linear_regression
  (well-conditioned).
- **Tier 2 hierarchical**: eight_schools_centred and
  eight_schools_noncentred (Rubin 1981 / Gelman et al. 2013) with
  cached NUTS-derived posterior moments.
- **Tier 3 hard geometry**: neal_funnel (scale-of-scale dependency,
  Neal 2003), ill_conditioned_mvn (per-dim posteriors with
  eigenvalues across four decades).
- **Tier 6 constrained support**: half_normal_scale (positive
  support), truncated_normal_recovery (unit interval).
- **Metrics extension**: gaussian_kl (closed-form KL between two
  Gaussians), wasserstein_2_1d (sorted-quantile W₂),
  total_variation_grid (TV against a density evaluated by quadrature), split_r_hat and effective_sample_size (Vehtari et al.
  2021).
- **Runner** (`tests/benchmarks/runner.py`) drives an algorithm ×
  problem grid across AutoNormalGuide, AutoMultivariateNormalGuide,
  AutoLaplaceApproximation, HMCKernel, NUTSKernel and emits
  `docs/developer/inference-benchmarks.md`. Capture problems
  document expected failure modes (mean-field underfit on
  correlated MVN / funnel posteriors).

### Added: earlier 0.5.0 work


### Added: inference layer

- **`LatentRegistry`**: per-site introspection helper that every
  guide and MCMC kernel consumes. Walks the model's `_step_specs`
  once at construction and exposes per-site (support, dims, plate
  vs scalar, bijector, flat-vector offsets) plus flatten /
  unflatten between site dicts and a single flat unconstrained
  vector.
- **Transforms / flows**: `TransformModule` cooperative base
  inheriting both `torch.distributions.transforms.Transform` and
  `torch.nn.Module`. Primitives: `AffineCouplingTransform` (RealNVP),
  `MaskedAutoregressiveTransform` (MAF), `InverseAutoregressiveTransform`
  (IAF), `NeuralSplineCouplingTransform` (NSF rational-quadratic
  spline coupling), `LULinearTransform` (Glow), `BatchNormTransform`,
  plus `MADE` and helper masks.
- **Variational objectives**: `Objective` ABC and four
  implementations: `ELBO`, `IWAEBound` (Burda-Grosse-Salakhutdinov
  2016), `RenyiBound` (Li-Turner 2016), `VRIWAEBound`
  (Daudel-Douc-Roueff 2023). Each accepts a pluggable
  `GradientEstimator` strategy: `Reparameterised` (default),
  `StickingTheLanding` (Roeder-Wu-Duvenaud 2017),
  `DoublyReparameterised` (Tucker-Lawson-Gu-Maddison 2019; default
  for IWAE), `ScoreFunction`.
- **Guide zoo**: `AutoMultivariateNormalGuide` (full-rank Cholesky
  Gaussian), `AutoLowRankMultivariateNormalGuide` (Σ = W W^T +
  diag(σ²) via Woodbury), `AutoNormalizingFlow` (configurable transform stack), `AutoIAFGuide` (preconfigured IAF stack with
  reverse permutations), `AutoNeuralSplineGuide` (NSF coupling
  stack), `AutoLaplaceApproximation` (two-phase: SVI MAP then
  Hessian-derived Gaussian), `AutoMixtureGuide` (Gumbel-Softmax
  mixture of component guides).
- **MCMC**: `HMCKernel` and `NUTSKernel` operating on the flat
  unconstrained latent vector via the `LatentRegistry`. Both
  support identity / diagonal / dense mass matrices, Nesterov
  dual-averaging step-size adaptation (Hoffman-Gelman 2014 Alg 6),
  and Welford-online mass-matrix adaptation. `MCMC` driver orchestrates
  parallel chains with warmup-then-sample phases and produces
  `MCMCResult` carrying per-site posterior draws + split-R̂ + ESS
  diagnostics.
- **Hybrid samplers**: `AutoDAIS` (differentiable annealed
  importance sampling guide; Geffner-Domke 2021 / Zhang et al.
  2021) and `WarmupThenHMC` (SVI warmup then MCMC seeded from the
  guide's posterior mean).
- **`Predictive`** now accepts either a `Guide` or an `MCMCResult`
  as its posterior; the MCMC overload iterates the recorded
  posterior draws.

### Added: issue #9: scoped grouped `marginalize` blocks

- **`marginalize <v> : K <- F(probs) over G via idx in { ... }`**
  with the full feature surface from issue #9:
  - **Arbitrary nesting** of grouped marginalize blocks. The
    runtime distinguishes the innermost level (which has a row
    axis and a fibration to scatter along) from outer levels
    (which consume already-reduced contributions broadcast over
    the surviving outer class axes), so a stack of N blocks
    composes to the correct hierarchical log-mixture. Tested at
    depths 3-7.
  - **Product fibrations** via `via product(idx_a, idx_b, ...)`
    paired with `over G * H` product grouping plates.
  - **`reduction = logsumexp | sum | mean`** per block.
  - **Continuous latents in scope** inside the body; the compiler
    binds the latent name to `torch.arange(K)` so let-arithmetic
    referencing the latent broadcasts across the class axis.
  - **Body vectorization**: the body's terminal `observe` step is
    captured by the compiler (`GroupedBodyObserveStep` IR) and its
    per-row per-class log-likelihood is stored at the latent's
    environment slot for the marginalize callable to consume. No
    user-side `let` boilerplate.
- `quivers.continuous.bayesian.marginalize_grouped` generalized
  to accept multi-axis broadcast inputs, product fibrations, and
  the three reduction modes.
- `dsl/examples/event_structure.qvr` now uses real `observe`
  steps inside the grouped blocks.

### Added: synthetic benchmark suite

- `tests/benchmarks/` with Tier-1 conjugate (Beta-Bernoulli,
  Normal-Normal) and Tier-3 hard-geometry (correlated MVN)
  benchmarks. Models live in `tests/benchmarks/models/*.qvr` as
  canonical didactic models; dataset / reference modules are plain
  functions returning `(model, observations, true_params)`. The
  Tier-3 suite includes a capture test for the mean-field failure
  mode on a correlated posterior.

### Added: V-Cat categorical surface

- **Backend-agnostic morphism → `nn.Module` adapter**
  (`quivers.core.morphisms.as_torch_module`). Every binding site
  that calls `add_module` (`MonadicProgram` step list,
  `FanOutMorphism`, parametric programs) funnels through the
  adapter so non-Module morphisms (`LatentMorphism`,
  `ComposedMorphism`, `ProductMorphism`, …) bind without crashing.
  The wrapper attaches the original categorical morphism on
  `_morphism` for runtime recovery; `MonadicProgram.rsample`
  detects V-Cat steps and computes them as deterministic tensor
  applications.
- **Multi-algebra composition** with one operator per algebra.
  `>>` (ProductFuzzy default), `<<` (reverse), `>=>` (Kleisli),
  `*>` (Markov sum-product), `~>` (LogProb log-space),
  `||>` (Gödel min/max + Heyting), `?>` (Viterbi max-plus),
  `&&>` (Boolean), `+>` (Łukasiewicz), `$>` (Real sum-product),
  `%>` (Probability sum-product). Each operator carries its
  algebra; cross-operator chains require explicit
  `.change_base(φ)`. Five new algebra classes:
  `MaxPlusAlgebra` (Viterbi / MAP), `LogProbAlgebra`
  (log-space sum-product), `RealAlgebra` (sum-product on ℝ),
  `ProbabilityAlgebra` (sum-product on [0, 1]), `CountingAlgebra`
  (sum-product on non-negative integers). The last three mirror
  the corresponding arcweight weight-set semirings (`RealWeight`,
  `ProbabilityWeight`, `IntegerWeight`) and round out the
  built-in algebra catalog to eleven distinct algebras.
- **Algebra homomorphisms** (`quivers.core.algebra_morphisms`)
  for change-of-base: `Expectation`, `LogProb`, `MaxPlus`,
  `Threshold`, `MaterialImplication`, `Embedding`, `IdentityHom`,
  `ProbabilityClamp` (Real → Probability), `CountingFromReal`
  (Real → Counting via floor), `ProbabilityToReal` and
  `CountingToReal` (sub-algebra inclusions). Module-level
  singletons (`EXPECTATION`, `LOG_PROB_HOM`, `MAX_PLUS_HOM`,
  `MATERIAL_IMPLICATION`, `PROBABILITY_CLAMP`,
  `COUNTING_FROM_REAL`, `PROBABILITY_TO_REAL`,
  `COUNTING_TO_REAL`); factory helpers `threshold(tau)` /
  `embedding(src, tgt)`; a `HOMOMORPHISM_REGISTRY` keyed by
  `(source.name, target.name)`; and `lookup_homomorphism()`.
  Morphisms expose `.change_base(phi)` to apply a homomorphism;
  the DSL surface is `f.change_base(name)` with the catalog
  wired into the compiler (`expectation`, `log_prob`,
  `max_plus`, `material_implication`, `threshold`,
  `boolean_embedding`, `probability_clamp`,
  `probability_to_real`, `counting_from_real`,
  `counting_to_real`).
- **Compact-closed surface** on V-Cat morphisms: `f.dagger`
  (transpose), `f.trace(A)` (categorical trace), `cup(A)` and
  `cap(A)` (unit / counit). Each operation is well-defined for
  every algebra; the semantic interpretation depends on the
  active algebra (ProductFuzzy: tensor transpose; Markov:
  Bayes inversion; Viterbi: max-plus reversal; Boolean:
  relational converse).
- **Data-derived and expression-derived initialisers** for
  morphism declarations. `observed f : A -> B = from_data("KEY")`
  reads the morphism's tensor from the data dictionary at runtime.
  Pass it as `data=` to `quivers.dsl.loads` or `load`, or call
  `Compiler.bind_data(...)`.
  `inner.freeze` is a postfix that materialises an expression's
  tensor with `.detach().clone()` and wraps the result as a
  parameter-free `ObservedMorphism`. Expression-derived
  initialisers without `.freeze` propagate gradient lineage; the
  declaration's type-check accepts shape-compatible inits and
  re-tags them with the user-declared domain / codomain.

### Changed

- **`SVI`** takes an `objective: Objective` instead of `loss: ELBO`.
- **`Predictive`** takes a positional `posterior: Guide | MCMCResult`
  instead of a `guide:` keyword.
- The variational machinery moved off `PlateDraw` (`kl_to_prior`
  removed; the deeper migration of `_mean`/`_log_scale` happens
  in v0.5.0 alongside the rest of the refactor).
- `MonadicProgram` binding sites no longer crash on V-Cat
  morphisms; the runtime applies them as deterministic tensor
  steps.
- `FanOutMorphism` accepts both ContinuousMorphism and V-Cat
  morphism components; non-continuous components are wrapped in
  `DiscreteAsContinuous` so the fan-out loop dispatches uniformly.

### Removed

- `PlateDraw.kl_to_prior` (no callers; the Guide hierarchy owns
  variational distributions now).
- `quivers.inference.elbo` (re-exported from
  `quivers.inference.objectives` as `ELBO`).

## [0.4.1] - 2026-05-12

Three connected bug fixes that unblock hierarchical-Bayesian
workflows under the 0.4 surface. No grammar or parser changes;
panproto does not need to revendor `panproto-grammars-all` for this
release.

### Fixed

- **Variational guides respect constrained supports.**
  `quivers.inference.AutoNormalGuide` and
  `quivers.inference.AutoDeltaGuide` previously sampled in
  unconstrained real space for every latent and fed the result
  into the prior's `log_prob`, which raised
  `ValueError: Expected value to be within the support of the
  distribution` for any constrained family (`HalfNormal`, `Beta`,
  `Uniform`, `Exponential`, `Gamma`, `LogNormal`, `LogitNormal`,
  `HalfCauchy`, `Dirichlet`, …). Every `ContinuousMorphism` now
  exposes a `support: Constraint` property; the inline
  distributions (`FixedDistribution`, `MixedInlineDistribution`,
  `DirectBernoulli`, `DirectTruncatedNormal`) and the
  family-conditional distributions in `quivers.continuous.families`
  override it with the correct constraint. The auto-guides sample
  `z ~ Normal(loc, scale)` in unconstrained space, push through
  `biject_to(support)` to land on the constrained side, and
  evaluate `log_prob` with the Jacobian correction
  (`log N(z) + log|det J_{T^{-1}}(v)|`). The simplex case routes
  through `StickBreakingTransform` and accounts for the d ↔ d-1
  dimension reduction. This is the same construction Pyro's
  `AutoNormal` uses.

- **`condition(model, data)` exposes host data to `let`-expression
  gather, and plate latents are batch-invariant.** Keys in the
  conditioning data dict that do not match a declared sample /
  observe site are pre-populated into the trace environment as
  deterministic values, visible to `let`-expression evaluation.
  Free variables in `let` expressions (variables not bound by any
  sample / observe / let / lambda step) are no longer rejected at
  compile time; the runtime resolves them against the
  conditioning data dict. Together with the batch-invariant plate
  semantics below, this unlocks the canonical crossed-random-
  effects idiom:
  ```
  program p : Resp -> Resp
      by_subj : Subj <- Normal(0.0, 1.0)
      let mu = sigmoid(by_subj[subj_idx])
      observe r : Resp <- Bernoulli(mu)
      return mu

  cond = condition(p.morphism, {"subj_idx": idx, "r": y})
  ```
  Plate draws (`v : A <- F(args)`) are now batch-invariant: the
  latent is a single shared tensor of shape `(|A|, *B.shape)` :
  the standard Pyro / NumPyro semantic, instead of being
  replicated against the program input's leading batch axis. The
  gather `by_subj[subj_idx]` along the plate axis then produces a
  per-row predictor of shape `(N_resp,)` that broadcasts cleanly
  against an observed `Resp`-plate kernel. Scalar-per-row plates
  (`Normal`, `HalfNormal`, …) drop the trailing length-1 axis so
  the latent has the natural `(|A|,)` shape. Both
  :class:`AutoNormalGuide` and :class:`AutoDeltaGuide` were
  updated to advertize the same shape on the variational side:
  plate latents are stored as `(|A|, unconstrained_dim)` parameter
  tensors and sampled batch-invariant so ELBO substitution into
  the model's log-joint env aligns shape-by-shape with the
  model's :class:`PlateDraw` output. (Without this, the SVI step
  ran into an `IndexError` from the plate-axis gather even though
  `cond.trace(...)` on the same model succeeded.)

- **Inline `Dirichlet` accepted as a prior with scalar or vector
  concentration.** `pc <- Dirichlet(α)` and
  `pc <- Dirichlet([α_1, …, α_K])` both compile. For scalar `α`,
  the simplex dimension is inferred from the program's declared
  codomain (`dim` for a `ContinuousSpace`, `cardinality` for a
  `SetObject`, or 2 as a minimum); for a per-component vector,
  the simplex dimension is the number of literals. The
  `make_fixed_dirichlet` factory accepts both single-element
  sequences (treated as symmetric) and per-component sequences.
  Previous behavior was to raise
  `distribution family 'Dirichlet' is not supported as an inline
  distribution; declare it as a continuous morphism instead`, or
  to crash on the vector form with
  `TypeError: make_fixed_dirichlet() takes 2 positional arguments
  but 4 were given`.

### Internal

- `ContinuousMorphism.support` defaults to `constraints.real`;
  every constrained-output subclass overrides it. Variational
  guides consume this through
  `torch.distributions.constraint_registry.biject_to`.
- `_FAMILY_SUPPORTS` in `quivers.continuous.inline` maps each
  inline family to its support, applied by
  `make_inline_distribution` when constructing a
  `MixedInlineDistribution`. `Uniform` and `TruncatedNormal`
  specialize to the actual interval when both bounds are literal.
- `trace()` pre-populates `env` with the non-site keys of the
  observations dict before the program's steps run.
- `_validate_let_expr_vars` treats unbound names as deferred host
  references; the eval-time evaluator raises a clear `KeyError` if
  the value is missing.
- `PlateDraw.rsample` is batch-invariant: returns
  `(|A|, *B.shape)` regardless of the program input's batch axis;
  scalar-per-row plates squeeze the trailing length-1 dimension.
  `PlateDraw.log_prob` accepts either the natural plate-latent
  shape or the legacy flat `(batch, |A| · prod(B))` shape for
  back-compat.
- `_VECTOR_PARAM_FAMILIES` in `quivers.continuous.inline` lists
  the inline families whose all-literal factory takes a single
  vector argument rather than splatting positional floats; the
  parser's flattened literal sequence is re-bundled into a list
  before the factory call. Currently `{"Dirichlet"}`; the
  mechanism is ready for `MultivariateNormal`, `Wishart`, and
  `LKJCorrelationFactor` as those land.
- `make_fixed_dirichlet` treats a single-element concentration
  sequence as a scalar (symmetric Dirichlet), broadcast to the
  codomain's simplex dimension; multi-element sequences must
  match the codomain dimension exactly.

### Tests

`tests/test_inference_constrained.py` (21 cases): every supported
constrained family under both auto-guides, host-data passing
through `condition`, the end-to-end Bernoulli hierarchical-
regression observation kernel that exercises the plate-gather →
observe-plate composition, an SVI-step regression that verifies
the guide / model plate shapes align and the ELBO descends with
``loc_by_subj`` driven negative by all-zero responses, and inline
Dirichlet with both scalar and vector concentrations.

## [0.4.0] - 2026-05-12

This release lands three deeply-interconnected bodies of work in a
single minor bump, all motivated by the goal of making quivers a
unified surface for probabilistic, weighted-deductive, and
neural-symbolic programs:

1. **DSL surface homogenization**, one Kleisli-bind sigil `<-`,
   type-annotated indexed binds, scoped `marginalize`, and
   `!`-prefixed effect signatures.
2. **Agenda-based weighted-deduction framework**, a single
   engine subsuming CKY, Earley, Viterbi, inside-outside,
   semi-naive Datalog, A\* parsing, Knuth's algorithm, and MLTT
   proof search, declared via `deduction { … }` blocks with
   first-class differentiable charts.
3. **Hierarchical-Bayesian + arrow / algebraic-effects substrate**
  , plate draws, vectorized observations, marginalization,
   LKJ priors, Cholesky factor spaces, the Hughes arrow tower
   (`Arrow`, `ArrowChoice`, `ArrowApply`, `ArrowLoop`,
   `ArrowZero`, `ArrowPlus`), stdlib monads / monad transformers,
   algebraic effects + handlers via `FreeMonad`.
4. **Structural compression: signatures, encoders, decoders,
   losses**, a uniform algebraic interface for compressing
   arbitrary structured objects (sequences, trees, graphs, charts,
   typed lambda terms) to fixed-length vectors and decoding them
   back under a learned distribution. Realizes transformers,
   tree-LSTMs, graph-NNs, autoregressive LMs, VAEs, and
   vector-inside-outside parsers as instances of one F-algebra /
   F-coalgebra pattern.

### Changed (breaking, pre-1.0 clean cut)

Surface DSL homogenization. The program-block surface is reorganized
around a single Kleisli-bind sigil `<-`, type-annotated indexing on
the binder, scoped marginalization, and `!`-prefixed effect
signatures. The categorical denotation is unchanged; only the surface
forms shift to a Haskell-PPL aesthetic.

- **`draw v ~ F(args)` → `v <- F(args)`**: the `draw` keyword is
  retired in favor of the unique Kleisli-bind sigil `<-`. The
  surface-arrow alternative (the v0.4 do-notation `v <- F` form) is
  unified with the new sigil; there is now one and only one way to
  introduce a random variable.
- **`draw v : A -> K ~ F(args)` → `v : A <- F(args)`**: indexed
  (plate) binds use a type annotation on the binder rather than a
  separate keyword family. The per-fiber codomain is taken from the
  family; the `: A` annotation declares the index set.
- **`observe v ~ F(args)` → `observe v <- F(args)`**: scored binds
  retain the `observe` prefix; the rest of the line matches the
  Kleisli-bind shape.
- **`observe r[n] ~ F(args) for n in N` → `observe r : N <- F(args)`** :
  the vectorized-observe `for n in N` shape collapses into the
  type-annotated form. Bracket-indexed family arguments `theta[N]`
  annotate that an argument is a section of an N-indexed family.
- **`marginalize c` (trailing) → `marginalize c : A <- F(args) in { … }`** :
  marginalization is always scoped; the integration target and the
  scope are visible at the binding site. The categorical pushforward
  becomes visually local to its binding.
- **`posterior name (model) [params] : dom -> cod` → `program name (params) : dom -> cod ! Pure over model`** :
  posterior blocks are encoded as `program` declarations with a
  `! Pure` effect signature and an `over model` modifier. The
  parser routes such programs to the posterior registry and the
  compiler enforces the determinism constraint.
- **`!` effect signature on programs**: `program P : X -> Y ! Sample, Score`
  declares the body's capability set. Effects: `Sample`,
  `Score`, `Marginal`, `Pure`. The compiler verifies the body's
  actual effects are a subset of the declared set (or rejects
  any effect when `Pure` is declared).
- **`output X` → `export X`**: module-level exports replace
  `output`; multiple `export` declarations per module are allowed.
- **Drop labeled-tuple return form**: the v0.4 `return (a: x, b: y)`
  form was purely syntactic rebinding without semantic effect; it
  is removed as dead surface.

### Internal

- `BindStep` unifies the four old step shapes (`DrawStep`,
  `PlateDrawStep`, `VectorisedObserveStep`, `MarginalizeStep`) at
  the AST level; the old shapes remain as compiler-internal IR
  consumed by the runtime step-builder. The parser emits only
  `BindStep` and `LetStep`; the compiler's `_expand_bind_steps`
  pass translates to the internal IR.
- `ProgramDecl` gains `effects: frozenset[str] | None` and
  `over_model: str | None` fields.
- `MonadicProgram` gains an `effect_set: frozenset[str] | None`
  field for introspection by downstream inference / dispatch code.
- `ExportDecl` replaces `OutputDecl`. The first declared export
  is the module's primary output; subsequent exports are
  accessible as additional module bindings.
- The DSL's `<-` arrow now binds with `prec.right`, eliminating
  the previous GLR ambiguity between draw-args and following
  steps.

### Migration guide

For most programs the mechanical translation is:

| pre-0.4                                      | 0.4                                                 |
|----------------------------------------------|-----------------------------------------------------|
| `draw v ~ F(args)`                           | `v <- F(args)`                                      |
| `draw v : A -> K ~ F(args)`                  | `v : A <- F(args)`                                  |
| `observe v ~ F(args)`                        | `observe v <- F(args)`                              |
| `observe r[n] ~ F(args) for n in N`          | `observe r : N <- F(args)`                          |
| `marginalize c`                              | `marginalize c <- F(args) in { … }`                 |
| `posterior P (M) [v] : … ` body              | `program P(v) : … ! Pure over M ` body              |
| `output E`                                   | `export E`                                          |

### Tests

- All example `.qvr` files migrated to the 0.4 surface.
- Tree-sitter corpus covers the new surface shapes (20/20 parses).

### Agenda-based weighted-deduction framework

0.4 also lands the full agenda-engine substrate
underneath a declarative `deduction { … }` block. The framework
subsumes CKY, Earley, Viterbi, inside-outside, semi-naive Datalog
evaluation, A* parsing, Knuth's algorithm, depth-first MLTT
proof search, and edit-distance dynamic programming as parameter
settings on a single engine.

- **Surface form**:
  ```qvr
  import std.semiring

  deduction CG[S = std.semiring.LogProb] : Atom -> Atom [start=S, depth=4, tolerance=0.0]
      atoms NP, S, VP
      rule fwd_app : X/Y, Y |- X
      rule bwd_app : Y, Y\X |- X
  ```
  Single-uppercase-letter pattern names (`X`, `Y`) bind as
  wildcards; non-wildcard atoms match literally. The block
  declares the seven irreducible parameters of an agenda-based
  deduction (item algebra via atoms, rule set, semiring, axiom
  source, goal predicate, start symbol, depth bound). Concrete
  parsing strategies are selected by the compiler from these
  parameters.

- **Charts as first-class differentiable values**: each
  deduction's runtime view exposes
  `chart.weight(item)`, `chart.enumerate(pattern)`,
  `chart.derivations(item)`, `chart.goal_weight()`, all returning
  `torch.Tensor` values whose gradients flow back through the
  agenda's semiring operations to any `requires_grad=True`
  axiom / rule weight, enabling end-to-end gradient-based
  learning over deduction systems (the Goodman 1999 semiring
  framework lifted to PyTorch tensors).

- **Pre-registered stdlib deductions**
  (`quivers.stochastic.stdlib`): `CCG`, `Lambek`, `STLC`,
  `MLTT`, `Datalog`, `Dijkstra`, `HMM`, `ViterbiHMM`,
  `EditDistance`. Users import and run them directly:
  ```python
  from quivers.stochastic.stdlib import Datalog
  view = Datalog(edge_axioms)
  reaches = view.enumerate(("reach", source, Wildcard("Y")))
  ```

- **Agenda strategies**: `cky_agenda()`, `earley_agenda()`,
  `viterbi_agenda(priority_fn)`, `astar_agenda(g_plus_h)`,
  `knuth_agenda()`, `depth_first_agenda()`,
  `semi_naive_agenda()`. Strategy independence
  (Goodman 1999 §3) is verified in `test_agenda.py`: under
  idempotent semirings, chart values agree across all
  strategies.

- **panproto integration**: `QVR_DEDUCTION_PROTOCOL` and
  `extract_deduction_schema(compiler)` make deduction systems
  first-class panproto schemas. Schema morphisms over the
  protocol correspond to deduction-system specializations
  (e.g., CCG ⊂ Lambek ⊂ MultimodalLambek).

### Structural compression: signatures, encoders, decoders, losses

The release lands a uniform algebraic interface for compressing
arbitrary structured objects to fixed-length vectors and decoding
them back under a learned distribution. Categorically: every
constructor algebra a user declares is the initial Σ-algebra `T_Σ`
of a multi-sorted signature; a **encoder** is a Σ-algebra
homomorphism `T_Σ → Vec_D`, and a **decoder** is a Kleisli
coalgebra `Vec_D → Kern(T_Σ)`. The encoder's recursion and
decoder's corecursion follow the declared signature. The analyst
defines the parametric function for each operation. This
construction applies to RNN / transformer / tree-LSTM / graph-NN encoders,
autoregressive LM and variational decoders, and the proposal's
vector inside-outside parser (the chart's item signature is Σ, the
parser's `combine` / `split^L,R` are the per-operation encoder
functions, the attention-weighted aggregation lives entirely
inside the encoder, outside the chart's role, so the
semiring abstraction is not broken).

- **Signature blocks** declare sorts, constructors, binders, and
  (for graph signatures) vertex / edge kinds:
  <!-- compile: false, because a released entry keeps the signature block as it shipped; the current form, a syntax declaration with its binders written as scopes, compiles on the structural compression signatures guide -->
  ```qvr
  syntax LF
      sorts
          Term : object [dim=64]
          Type : object [dim=32]
          Name : data   [dim=32, vocab=["dog", "cat", "every"]]
      constructors
          Const : Name      -> Term
          App   : Term, Term -> Term
      constructors
          Lam : (ty : Type), (x : Term : ty).Term -> Term
  ```
  Three sort kinds: `object` (recursively decoded), `data`
  (opaque raw values; data sorts may declare a closed vocabulary
  via `vocab { … }` of string / integer / float literals),
  `index` (de-Bruijn slots). The reserved `BoundVar` op is a
  built-in de-Bruijn reference; binders thread a typed context Γ
  carrying `(var_sort, embedding, type_term)` per scope entry.
  Binder variables may carry an annotation sort via
  `binds (x : Term : ty : Type)`, the variable's type is
  structurally tracked through the de-Bruijn context.
- **Encoder blocks** declare an F-algebra homomorphism
  `T_Σ → Vec_D`. Write a body for a constructor or let the
  compiler build a two-layer MLP from its argument dimensions. Sequence sugar, `Cons(head, tail) recurrent
  state |-> body` for left-folds and `Cons(head, tail) attention
  prefix |-> body` for iterative outside-in walks that thread a
  running prefix list, handles RNN / transformer-shaped
  encoders uniformly. Graph signatures use a
  `message_passing`-shaped body (`init[V]`, `message[E]`,
  `update[V]`, `readout`, `iterations N`).
- **Decoder blocks** are Kleisli coalgebras `Vec_D → Kern(T_Σ)`
  with `sample(vec) -> Term` and `log_prob(term, vec) -> Tensor`.
  Per-sort `structure` / `primitive` / `factor` / `binder_select`
  heads are learnable neural networks. The decoder's corecursion
  chooses a structure and a factor split. It extends Γ at binders,
  falls back to in-scope variables at BoundVar, and stops at the
  depth bound. Scoring an observed term of the wrong canonical
  shape raises a typed diagnostic.
- **`var_init` per (var_sort, annot_sort) pair**: multiple
  `var_init Term from Type as ty |-> body` declarations per
  encoder, one per pair of sorts the signature's binders
  introduce; the compiler scaffolds defaults for omitted pairs.
- **Stdlib shapes** (`quivers.structural.shapes`): `Seq[A]` with
  `rnn_encoder`, `transformer_encoder`, `bow_encoder`,
  `ar_decoder`; `Tree[L, B]` with `tree_lstm_encoder` and
  `tree_decoder`; `Graph[V, E]` with `graph_signature` and
  `gnn_encoder` (per-edge-kind message MLP, per-vertex-kind
  GRU update, mean / sum / max readout).
- **Deduction integration**: a `deduction` block may declare an
  item `signature` and attach a `encoder`; the chart's
  `embedding(item)` query returns a differentiable vector
  computed by the attached encoder's algebra-homomorphism
  recursion over the chart-item term.
- **Loss attachments** (`loss <name> [weight ...] [on <site>] { body }`):
  attachable at `global`, `program <name>`, `deduction <name>`,
  `encoder <name>`, `decoder <name>`, `rule <name> in <D>`,
  and `chart of <D>` sites. Rule-attached losses fire on every
  rule application during chart construction (the agenda's
  `_fire` path invokes a registered `rule_callback` with the
  full antecedent list); chart-attached losses fire once on the
  completed chart. `LossRegistry.evaluate_on(kind, target, env)`
  returns the weighted partial sum for a given attachment site;
  `ChartView.attached_loss` exposes the accumulated rule + chart
  losses fired during a deduction's run.
- **Optional `export`**: a module with only signatures /
  encoders / decoders / losses (no top-level morphism) now
  compiles into a `Program(None)` container; the artifacts are
  reachable through `prog.signatures` / `prog.encoders` /
  `prog.decoders` / `prog.losses`. The previous `no export
  declaration found` hard error is replaced by a precise
  diagnostic on `forward()`.
- **Strict declaration discipline**: every sort referenced in a
  constructor's domain or a binder's variables / scoped
  arguments / codomain must be declared in the signature's
  `sorts { … }` block. If a sort lacks an inline `dim`, every
  encoder or decoder over the signature must declare that dimension. Reserved op names
  (`BoundVar`, `Data`) are rejected as user-declared constructors
  or binders. `vocab` clauses are only valid on `data` sorts;
  duplicate vocabulary entries are rejected.
- **Public surface**: `quivers.structural` exports `Signature`,
  `Sort`, `Constructor`, `Binder`, `BinderVarSpec`,
  `BinderArgSpec`, `VertexKind`, `EdgeKind`, `Term`, `Context`,
  `EMPTY_CONTEXT`, `DataLeaf`, `Encoder`, `Decoder`,
  `LossEntry`, `LossRegistry`, `bound_var`, `make_term`.
  `quivers.structural.shapes` exports the canonical sequence /
  tree / graph factories.
- **27 new tests** in `tests/test_structural.py` cover every
  surface form, every strict-rule diagnostic, the typed-binder
  discipline, end-to-end compression and decoding for sequences /
  trees / graphs, rule-attached and chart-attached loss firing,
  per-pair `var_init` overrides, recurrent / attention modes, and
  the data-sort vocabulary pipeline.

### Hierarchical-Bayesian primitives and arrow / effects tower

### Added

- Hierarchical-Bayesian modeling primitives in `quivers.continuous.bayesian`, each carrying its categorical denotation in **Kern**:
  - `PlateDraw(index_size, family, domain)`, finite-domain-indexed draw realized as a Kern-morphism `A → B` by the natural isomorphism `Kern(1, B^A) ≅ Kern(A, B)`; subclass of `ContinuousMorphism` so it threads through the existing `MonadicProgram` step machinery.
  - `VectorisedObserve(family, response)`, batched-observation kernel `Φ → G_{≤1}(Φ)` with score `∏_n p_F(r_obs(n); θ(n, φ))`.
  - `marginalize_categorical(log_probs)`, program-level pushforward through `π_{Φ\C}` realized as `log_sum_exp` over the class axis.
  - `LKJCorrelationFactor(K, eta)`, LKJ prior on `CholeskyFactor(K)` via the Lewandowski-Kurowicka-Joe onion method; analytic `log_prob` matches Stan's `lkj_corr_cholesky_lpdf`.
  - `Truncated(base, lower, upper)`, generic interval-truncation combinator (rejection sampling with Monte-Carlo truncation-mass estimation).
  - `cumsum(K)`, `softmax(K)`, deterministic morphisms for monotone splines and simplex projection.
  - `cholesky_quad_form(K)`, covariance reconstruction `Σ = diag(s) L L^T diag(s)`.
  - `CholeskyFactor(K)` `ContinuousSpace`, manifold of K×K lower-triangular factors of correlation matrices.
- Surface syntax for hierarchical-Bayesian models in `.qvr`:
  - `draw v : A -> K ~ Family(args)`, finite-domain-indexed plate draw.
  - `observe r[n] ~ Family(args) for n in N`, vectorized observation.
  - `marginalize c`, program-level discrete-latent marginalization.
  - `arr[idx]`, Kleisli pullback gather expression inside `let`-bodies.
  - `posterior name (model) : domain -> codomain { steps return ... }`, deterministic post-conditioning block whose body consumes posterior latents.
  - Parametric programs: `program name (G : FinSet, scale : Real, prior : Mor[A, B]) : dom -> cod ...`, programs polymorphic over objects, scalars, and morphisms; denote dependent kernels `Π(p:P).Kern(dom(p), cod(p))`. Instantiated at each call site `draw v ~ name(args)` by parameter substitution + α-renaming, so each call contributes fresh latent factors to the caller's joint kernel. Supports the random-effects reuse story without tying latents across call sites.
  - Let-expression builtins: `cumsum`, `softmax`, `cholesky_quad_form` join the existing `sigmoid` / `exp` / `log` / `abs` / `softplus`.
- AST nodes in `quivers.dsl.ast_nodes`: `PlateDrawStep`, `VectorisedObserveStep`, `MarginalizeStep`, `LetExprIndex`, `PosteriorDecl`; each docstring carries the Kern denotation.
- Stan-model port at `src/quivers/dsl/examples/event_structure.qvr`, a faithful translation of the four-class telicity × durativity latent-class model from `~/Projects/supertelicity/analysis/event-structure-induction/models/event-structure-model.stan`, demonstrating crossed random effects, ordinal monotone splines, vectorized observations, and `marginalize` over the discrete latent class.
- `tests/test_bayesian.py`: 15 tests covering every new primitive and every new AST node's parse / compile round-trip, plus a compile-time smoke test on the Stan-model port.

### Changed

- `_walk_program_step` return type widened from `DrawStep | LetStep` to the `ProgramStep` union root.
- Tree-sitter grammar regenerated (`grammars/qvr/src/parser.c`, `grammar.json`, `node-types.json`) to recognize the new program steps and top-level declarations.

### Added

- Pattern-polymorphic `schema` declarations: `schema r[X, Y : Cat] : (X/Y) * Y -> X`. Subsumes `rule` with explicit parameter types and a unified domain/codomain shape.
- New SetObject variants: `EnumSet(name, elements)` for named-element finite sets, `FreeResiduated(generators, depth, ops)` for residuated category universes. New surface syntax `object Atoms = {NP, S, VP}` and `object Cat = FreeResiduated(Atoms, depth=4, ops=[slash])`.
- `FreeMonoid` surface form: `object Free = FreeMonoid(X, max_length=4)`.
- `TypeSlash` and `TypeEffectApply` `TypeExpr` variants, residuated patterns and effect-typed types are first-class. The `CatPattern` AST family is removed (folded into `TypeExpr`).
- `chart_fold(lex=, binary=, unary=, start=, depth=, effect_depth=, handlers=)` primitive expression, desugared form of `parser(rules=...)`. `unary=` is wired through the inside algorithm's reflexive-transitive unary-rule closure. `handlers=` post-composes effect handlers on the parser output as log-space transition morphisms.
- `.curry_right` / `.curry_left` postfix combinators witnessing the residuation isomorphisms; backed by `quivers.core.morphisms.CurriedMorphism`.
- Typeclass tower in `quivers.monadic.typeclasses`: `Functor`, `Applicative`, `Monad`, `Alternative`, `MonadPlus`, `Foldable`, `Traversable`, `MonadTrans`. Concrete monads (`FuzzyPowersetMonad`, `FreeMonoidMonad`, `GiryMonad`) subclass `Monad` directly.
- Stdlib effect instances in `quivers.monadic.instances`: `Identity`, `Maybe`, `Alternative_`, `Continuation`, `State`, `Reader`, `Writer`, `List`. All operations (`pure`, `fmap`, `apply`, `join`, `bind`, `lift_a2`, `empty`, `alt`, `foldr`, `traverse`) are concrete V-relation realizations; function-space-dependent operations encode `[A → B]` as a finite `FinSet` of cardinality `|B|^|A|`. Monad transformers in `quivers.monadic.transformers`: `StateT`, `ReaderT`, `MaybeT`, `ContT`, `WriterT`.
- Algebraic effects + handlers in `quivers.monadic.algebraic`: `Operation`, `EffectSignature`, `Handler`, `FreeMonad`. `FreeMonad` carrier is the bounded-depth signature-tree set realized as a flat `FinSet` with structural decomposition via `_decompose_carrier_index` / `_compose_carrier_index`; `pure`, `fmap`, `join`, `bind`, `lift_a2` satisfy the monad laws up to truncation. `Handler.run` is the post-order tree fold interpreting each leaf through `return_clause` and each operation node through `operation_clauses`. `EffectSignature.to_theory()` and `Handler.as_theory_morphism()` realize the panproto-side theory and theory morphism.
- `quivers.monadic.bridges`: `Kleisli`, `ArrowMonad`, `CoKleisli`, `kleisli`, `arrow_monad`, `cokleisli` connecting the monad and arrow towers. `Kleisli.compose` is fmap-then-join with structural recovery of the underlying B; `Kleisli.first` is realized via the canonical monad strength `σ = (pure × id) >> lift_a2(id_{A⊗B})`; `Kleisli.app` routes through the Applicative apply. `ArrowMonad` provides `fmap/pure/apply/join/bind/lift_a2` via the underlying arrow's `arr`/`id_arr`/`app`/`compose`. `CoKleisli` is registered as `Category_`; promotion to `Arrow` takes an explicit comonad costrength through `first_via_costrength(f, C, costrength)`.
- `quivers.arrows` package, Hughes-style arrow hierarchy (`Category_`, `Arrow`, `ArrowChoice`, `ArrowApply`, `ArrowLoop`, `ArrowZero`, `ArrowPlus`) with panproto-theory mirrors. New `quivers.arrows.instances` with `VRel`, `Function`, `Stochastic` arrow instances; `loop_arr` realized via the V-quantale iterative trace (Joyal-Street-Verity 1996, §3).
- `quivers.stochastic.effect_lifts.class_directed_lifts`: class-driven schema lifting for effect-typed parsers. `make_swap_schema` / `swap_rule_set` emit `swap_TU` schemas from registered `DistributiveLaw` instances for commutation firings.
- `quivers.core._factories` module, concrete morphism constructors `inj`, `case`, `pi`, `pair`, `parallel`, `terminal`, `constant`, `distrib_right`, `coproduct_map`. The algebra on which the stdlib monads, arrows, and algebraic-effects layer are built.
- New tree-sitter grammar at `grammars/qvr/` with regenerated parser; the unified `_type_expr` family subsumes the prior `_cat_pattern` productions.
- Local-grammar override at `quivers.dsl._dev_grammar` (activated by `QVR_USE_LOCAL_GRAMMAR=1`) using panproto 0.47's first-class `AstParserRegistry.override_grammar()` API. Compiles the in-tree grammar and installs it into the standard registry when the upstream `panproto-grammars-all` bundle hasn't yet vendored the latest grammar source.
- `docs/guides/effects.md` and `docs/semantics/effects.md`, user guide and formal denotational layer for the typeclass + algebraic-effects framework.
- `quantifier_scope.qvr` example demonstrating Charlow-style scope-taking via `Continuation`.

### Changed

- The `Monad` ABC is the typeclass-tower one (`quivers.monadic.typeclasses.Monad`); the previous parallel ABC in `quivers.monadic.monads` is removed. Concrete monads provide both the typeclass operations (`pure`, `apply`, `join`) and the Eilenberg–Moore aliases (`unit`, `multiply`).
- `RuleDecl` premises and conclusion are typed at `TypeExpr` (previously `CatPattern`).
- `ObjectDecl` admits both `: type_expr` and `= initializer` forms.
- With `categories=` omitted, `parser(...)` infers category atoms from the unique `FreeResiduated` in scope.
- `QVR_PROGRAM_PROTOCOL` extended with `enum_set`, `free_residuated`, `schema_decl` vertex kinds.
- `InsideAlgorithm` accepts an optional `unary` morphism; the chart fills with reflexive-transitive unary-rule closure at each cell.
- `chart_fold(effect_depth>0)` records the depth as informational metadata. The `binary` morphism implements the lifted firings, for instance as constructed by `lift_rule_set` over declared effects. `_ChartHandlerComposite` post-composes the `handlers=` as log-space transitions.
- Denotational-semantics docs: corrected marginalization formulas (proper handling of residual input `Y`), Kleisli composition ordering in `programs.md` (`s_1 ⋄ ⋯ ⋄ s_n ⋄ ret`, not the reverse), scan formula typing in `expressions.md`, profunctor typing in `grammar.md`, the row-stochastic/`column-stochastic` distinction in `morphisms.md`, the `arrow_monad ∘ kleisli ≅ id` natural isomorphism in `effects.md`.

### Fixed

- `FreeMonad` carrier no longer collapses under `CoproductSet` auto-flattening when the leaf type is itself a coproduct; the flat-`FinSet` representation preserves the recursive leaf-vs-operation structure.
- `FreeMonad.lift_a2` is the correct free-monad applicative recursion (bi-depth `(d_a, d_b, d_c)` tracking with proper continuation re-encoding), replacing a prior block-identity rule that misrepresented op-summand handling.
- `FreeMonad.join` splices outer trees correctly through `_carrier_op_offset`, replacing a prior block-identity that mapped op-summand indices without accounting for the differing inner/outer continuation cardinalities.
- `CoKleisli.first` was type-incorrect (`W(A) × C → B × C` vs the required `W(A × C) → B × C`); now registered as `Category_` only, Pass a comonad costrength to `first_via_costrength` to promote it to `Arrow`.
- `List.fmap_obj` accepts non-`FinSet` inputs by re-encoding via cardinality; `List(List(A))` now type-checks and the monad laws hold on its own image.
- `TypeCoproduct` was already correctly handled at `resolution.py:119`; documented as such.
- Bridge round-trip claim in `effects.md` §7 corrected from `=` to `≅` (Hughes 2000 proves natural isomorphism via the `1 ⊗ A ≅ A` unitor, not equality).

### Upstream

- panproto/panproto#89 closed and shipped in panproto 0.47.0, first-class runtime grammar override via `AstParserRegistry.override_grammar()`.
- panproto/didactic#38 closed and shipped in didactic 0.7.0, `tuple[Model, ...]` field types accept any `dx.Model` element directly (the workaround tuple-of-`TaggedUnion`-roots is no longer needed).
- panproto/didactic#39 closed and shipped in didactic 0.7.0, `dx.field(opaque=True)` for fields typed at typeclass ABCs (`Monad`, `ArrowApply`, etc.); opaque fields preserve in-process identity through `with_` but drop to `None` on JSON round-trip.

### Dependencies

- `panproto >= 0.47.0` (was `>= 0.45.0`).
- `panproto-grammars-all >= 0.47.0` (was `>= 0.45.0`).
- `didactic >= 0.7.1` (was `>= 0.6.0`).

## [0.3.0] - 2026-04-12

This release provides effects integration: a typeclass +
algebraic-effects substrate underneath the DSL, joint type-and-effect
schema lifting in the chart parser, and a substantially expanded
surface for categorial grammars driven by it.

### Surface

- **Unified type-expression family.** The categorial-pattern
  sublanguage (`CatPattern`, `CatPatternSlash`, `CatPatternProduct`)
  is folded into `TypeExpr`. Slash patterns (`X/Y`, `X\Y`) parse as
  `TypeSlash`; effect-typed applications (`T(X)`, `Cont_S(NP)`) parse
  as `TypeEffectApply`. Rule and schema premises / conclusions are
  typed at `TypeExpr` uniformly.
- **`schema` declarations.** Pattern-polymorphic morphism schemas
  with explicit parameter types and a unified domain / codomain
  shape: `schema forward_app[X, Y : Cat] : (X/Y) * Y -> X`. Arity is
  derived from the domain shape, a 2-component `TypeProduct`
  produces a binary chart-rule, otherwise unary.
- **`EnumSet` and `FreeResiduated` object initializers.**
  `object Atoms = {NP, S, VP}` declares an `EnumSet`;
  `object Cat = FreeResiduated(Atoms, depth=2, ops=[slash])` declares
  the residuated category universe over an `EnumSet` of generators,
  closed under the listed connectives up to a bounded nesting depth.
- **`FreeMonoid` object surface.** `object Strings = FreeMonoid(X, max_length=4)`
  parses, walks, and compiles to a runtime `FreeMonoid` carrier.
- **`chart_fold(...)` primitive.** `chart_fold(lex=…, binary=…,
  unary=…, start=…, depth=…, effect_depth=…)` exposes the inside
  algorithm as a first-class morphism expression. Accepts unary
  binaries via the reflexive-transitive closure of unary chart cells.
- **Residuation-witness combinators.** `.curry_right` and
  `.curry_left` postfix methods realize the right / left
  residuation isomorphism on a binary morphism. Forward / backward
  application become *theorems* derivable from identity + curry
  once joint type-and-effect dispatch fires.
- **`alias` declarations.** Object-shaped aliases (`alias Pair = X *
  Y`) bind a resolved `SetObject` in the compiler environment;
  residuated aliases (`alias VP = S \ NP`) are stored for syntactic
  substitution at schema-pattern use sites. Duplicate-declaration
  and shadowing diagnostics included.
- **`bundle` declarations.** `bundle CCG = [forward_app,
  backward_app, harmonic_composition]` names a tuple of rule
  references that `parser(rules=…)` and `chart_fold(binary=…)`
  splice into the rule list. Bundles can reference other bundles;
  the expander detects cycles.
- **Doc comments.** Lines starting with `##` attach to the next
  declaration that carries a docs field (`object`, `morphism`,
  `schema`, `program`, `alias`, `bundle`). Plain `#` line comments
  continue to be dropped at parse time.

### Categorial-effects substrate

- **Typeclass tower** (`quivers.monadic.typeclasses`). `Functor` /
  `Applicative` / `Monad` / `Alternative` / `MonadPlus` /
  `Foldable` / `Traversable` / `MonadTrans`. Each ABC documents its
  laws; the runtime law-check scaffold lives in `laws.py`.
- **Arrow tower** (`quivers.arrows`). `Category_` / `Arrow` /
  `ArrowChoice` / `ArrowApply` / `ArrowLoop` / `ArrowZero` /
  `ArrowPlus` (Hughes 2000 §3). `ArrowApply` is bridged to `Monad`;
  `ArrowLoop` is the denotational target of `chart_fold`'s loop.
- **Stdlib effect instances** (`quivers.monadic.instances`).
  `Identity`, `Maybe`, `Alternative_` (Hamblin powerset),
  `Continuation(answer)`, `State(state)`, `Reader(env)`,
  `Writer(monoid)`, `List(max_length)`. Each is a `dx.Model`
  registered against its appropriate ABC via `ABC.register(...)`,
  with concrete V-relation realizations of `pure` / `fmap` /
  `apply` / `join` / `bind` / `lift_a2`.
- **Monad transformers** (`quivers.monadic.transformers`).
  `StateT(state)`, `ReaderT(env)`, `MaybeT`, `ContT(answer)`,
  `WriterT(monoid)`.
- **Algebraic effects + handlers** (`quivers.monadic.algebraic`).
  `Operation`, `EffectSignature`, `Handler`, `FreeMonad(signature)`
  with a bounded-depth flat-FinSet carrier that preserves the
  recursive leaf-vs-operation structure. `Handler.run` is a
  post-order tree fold; a handler is a panproto theory morphism
  from `sig.to_theory()` into the target monad's theory.
- **Bridges** (`quivers.monadic.bridges`). `Kleisli(monad)` wraps a
  `Monad` as `Arrow` / `ArrowApply` with concrete strength and app;
  `ArrowMonad(arrow)` wraps an `ArrowApply` as a `Monad`. The
  Joyal–Street–Verity iterative trace realizes `loop_arr`.

### Chart parser

- **Class-directed lifts** (`quivers.stochastic.effect_lifts.class_directed_lifts`).
  Given a base `SchemaDecl` and an effect, returns the tuple of
  lifted schemas keyed by the effect's typeclass interface:
  `Applicative` → `pure_T` / `apply_T`; `Monad` → adds `bind_T`
  (Charlow's scope-extruding lift); `Alternative` → adds `alt_T`;
  `MonadPlus` is their union. Dispatch is on the typeclass, never
  the effect's identity, so adding a new effect or a new typeclass
  extends the lifting machinery automatically.
- **`lift_rule_set(base, effects)`** applies the dispatch matrix
  pairwise across a rule-set and an effect-stack, returning the
  union of base + lifted schemas; consumed uniformly by the
  chart-fold runtime.
- **`chart_fold` end-to-end.** The compiler path drops the previous
  `effect_depth > 0` guard, composes handlers as log-space
  transitions on the parser output, and emits `swap_TU` schemas
  from registered `DistributiveLaw` instances.

### Tooling

- **`qvr check` CLI** (`quivers.cli.{__init__,check}`). Parse +
  constraint-solver + compile pipeline over a list of `.qvr` files;
  structured JSON output via `--json`; exit codes `0` / `1` / `2`
  for clean / error / usage. Registered as the `qvr` console script.
- **Constraint solver** (`quivers.dsl.constraints.check_constraints`).
  Walks the parsed AST and reports `residuated_constraint`,
  `effect_constraint`, and `bundle_unknown_member` violations
  without invoking the full compiler. Surfaced via `qvr check`.
- **Pygments lexer** (`quivers.dsl.pygments_lexer`). Driven by the
  in-tree tree-sitter parser via the `_dev_grammar` shim, so the
  highlighter always reflects the authoritative grammar.
- **Highlight queries** (`grammars/qvr/queries/highlights.scm`)
  refreshed for `schema_decl`, `type_slash`, `type_effect_apply`,
  `chart_fold`, `curry_right` / `curry_left`, `EnumSet` /
  `FreeResiduated` / `FreeMonoid`, `alias_decl`, `bundle_decl`.
- **GitHub linguist** (`.gitattributes`). `.qvr` classified as
  detectable; tree-sitter generated artefacts marked vendored /
  generated.

### Examples + documentation

- **`quantifier_scope.qvr`**: Charlow-style scope-taking grammar
  using the `Continuation` effect, exercising the new surface
  (`EnumSet`, `FreeResiduated`, `schema`, `Cont_S(X)`) end-to-end.
- **`docs/guides/effects.md`**: typeclass + algebraic-effects
  framework: monad and arrow towers, stdlib effect instances,
  class-driven schema lifting, joint type-and-effect dispatch,
  bridges between the two towers.
- **`docs/semantics/effects.md`**: denotational layer: panproto-
  theory mirrors of each typeclass, effect-typed schema
  denotations as natural transformations, joint type-and-effect
  chart dispatch, lifting-adequacy theorem, conservativity over
  the bare-grammar fragment.
- **`docs/getting-started/architecture.md`**: `quivers/arrows/`
  section added; `quivers/monadic/` rewritten to cover the
  typeclass spine, transformers, algebraic effects, bridges,
  theories, laws.
- **mkdocstrings stubs** for every new public module:
  `quivers.monadic.{typeclasses,instances,transformers,algebraic,bridges,theories,laws}`,
  `quivers.arrows.{typeclasses,theories}`,
  `quivers.stochastic.effect_lifts`.

### Internal

- **Program theory** (`quivers.dsl.program_theory`). Vertex kinds
  extended with `enum_set`, `free_residuated`, `schema_decl`.
  `write_set_object` branches for `EnumSet` (name + element
  constraints) and `FreeResiduated` (depth + op constraints +
  `generators` edge to an `enum_set`).
- **Local-grammar override** (`quivers.dsl._dev_grammar`). Adopts
  panproto 0.47's first-class `AstParserRegistry.override_grammar`
  API, replacing the previous ctypes-pinned-buffer shim. Activated
  by `QVR_USE_LOCAL_GRAMMAR=1` until `panproto-grammars-all` vendors
  the new QVR grammar.
- **`quivers.core._factories`**: the concrete morphism alphabet
  (coproduct injection / case eliminator, product projection /
  pairing, parallel pair, distributivity, terminal, constant,
  coproduct functorial action) on which the typeclass realizations
  are built.
- **Legacy `Monad` ABC removed.** `quivers.monadic.monads` no
  longer ships a parallel `Monad`; `FuzzyPowersetMonad`,
  `FreeMonoidMonad`, and `GiryMonad` subclass the typeclass `Monad`
  directly. The Eilenberg–Moore aliases (`unit`, `multiply`,
  `kleisli_compose`) are kept as convenience methods.
  `FreeMonoidMonad.join` now does the full word-concatenation
  tensor with truncation beyond `max_length`.

### Dependencies

- `panproto >= 0.47.0` (was `>= 0.45.0`).
- `panproto-grammars-all >= 0.47.0` (was `>= 0.45.0`).
- `didactic >= 0.7.0` (was `>= 0.6.0`).

### Tests

- 986 tests pass under `QVR_USE_LOCAL_GRAMMAR=1`. New surface
  coverage: 32 cases in `tests/test_dsl_extensions.py` (aliases,
  bundles, doc comments, FreeMonoid surface, constraint solver,
  `qvr check` CLI, highlight-query parity, Pygments lexer
  round-trips, grammar-shape parity across every example).
- Monad unit laws hold on `Identity`, `Maybe`, `Alternative_`,
  `State`, `Reader`, `Writer`; `FreeMonad` left / right unit laws
  hold up to truncation; trace yanking and identity verified on
  `VRel`.

### Key citations

- Charlow, S. (2025). [*Static and dynamic exceptional scope*](https://doi.org/10.1093/jos/ffad012). Journal of Semantics, 42(4), 353–398.
- Bumford, D. and Charlow, S. (forthcoming, 2026). [*Effect-Driven Interpretation: Functors for Natural Language Composition*](https://www.cambridge.org/core/elements/abs/effectdriven-interpretation/56671E539160AAA1DACF8555B82A2FE4). Elements in Semantics, Cambridge University Press. Online ISBN 9781009285377; preprint [arXiv:2504.00316](https://arxiv.org/abs/2504.00316).
- Hughes, J. (2000). [*Generalising monads to arrows*](https://doi.org/10.1016/S0167-6423(99)00023-4). Science of Computer Programming 37(1–3):67–111.
- Bauer, A. and Pretnar, M. (2015). [*Programming with algebraic effects and handlers*](https://doi.org/10.1016/j.jlamp.2014.02.001). Journal of Logical and Algebraic Methods in Programming 84(1):108–123.
- Plotkin, G. and Power, J. (2003). [*Algebraic operations and generic effects*](https://doi.org/10.1023/A:1023064908962). Applied Categorical Structures 11(1):69–94.
- Joyal, A., Street, R., and Verity, D. (1996). [*Traced monoidal categories*](https://doi.org/10.1017/S0305004100074338). Mathematical Proceedings of the Cambridge Philosophical Society 119(3):447–468.
- McBride, C. and Paterson, R. (2008). [*Applicative programming with effects*](https://doi.org/10.1017/S0956796807006326). Journal of Functional Programming 18(1):1–13.

## [0.2.0] - 2026-05-06

### Changed

- Every record-shaped value type (AST nodes, `FinSet`, `ProductSet`, `CoproductSet`, `ContinuousSpace` variants, `Category` variants, `RuleSystem`) is now a `didactic.api.Model`. Recursive sums are `dx.TaggedUnion` roots discriminated by a `kind: Literal[...]` field. JSON round-trips via `model_dump_json` / `model_validate_json` are available on every value type.
- Resolution from `TypeExpr` / `SpaceExpr` AST trees to runtime `SetObject` / `ContinuousSpace` values is expressed as a `dx.Lens` family in `quivers.dsl.resolution`.
- Variadic constructors `ProductSet(A, B, C)` and `CoproductSet(A, B, C)` are replaced by keyword form `ProductSet(components=(A, B, C))` and `CoproductSet(components=(A, B, C))`. The flattening converter preserves the previous flattening behavior.
- Continuous spaces (`Euclidean`, `Simplex`, `PositiveReals`, `ProductSpace`) expose public `name` and `dim` fields (no longer private with property accessors).
- Minimum supported Python is now 3.14.

### Added

- A tree-sitter grammar for the QVR DSL at `grammars/qvr/`, registered with panproto's `panproto-grammars-all` distribution.
- `quivers.dsl.parser` delegates parsing to panproto via the `qvr` tree-sitter grammar.
- `quivers.dsl.program_theory` defines `QVR_PROGRAM_PROTOCOL` and `extract_program_schema`, lifting every compiled program to a panproto `Schema` for use with `panproto schema diff`, `panproto lens generate`, and related tooling.
- A `Denotational Semantics` documentation section giving a formal, compositional semantics for the DSL across the discrete, stochastic, and continuous strata, plus an adequacy theorem connecting the compiler implementation to the denotation.
- The `RuleSystem` cross-field axioms (`__axioms__`) require `binary_weights` and `unary_weights`, when present, to have the same lengths as `binary_rules` and `unary_rules`, respectively.
- `.github/workflows/release.yml` builds an sdist + wheel on tag push and publishes to PyPI via the quivers-dev/quivers OIDC trusted publisher.
- Pull request template under `.github/PULL_REQUEST_TEMPLATE.md` and issue templates under `.github/ISSUE_TEMPLATE/`.

### Removed

- `quivers.dsl.lexer` and `quivers.dsl.tokens`: the hand-written lexer is replaced by panproto's tree-sitter–integrated lexing.
- `LexError`: lexical errors now surface as `ParseError`.

## [0.1.0] - 2026-03-26

### Added

#### Core Categorical Algebra

- Fundamental category types and morphisms
- Object declarations and morphism composition
- Support for latent and observed morphisms
- Basic categorical operations and abstractions

#### Stochastic Morphisms

- Stochastic morphism declarations and semantics
- Integration with probability theory
- Support for morphism composition in stochastic settings

#### Continuous Distributions (30+ Families)

- Normal distribution and variants (LogitNormal, TruncatedNormal)
- Beta, Dirichlet for probability simplices
- Exponential family: Exponential, Gamma, Chi2
- Heavy-tailed: Cauchy, StudentT, Pareto
- Bounded: Uniform, Kumaraswamy
- Half-variants: HalfCauchy, HalfNormal
- Transformed: LogNormal, Gumbel, Laplace, Weibull
- Multivariate: MultivariateNormal, LowRankMVN, Wishart
- Bernoulli variants: Bernoulli, ContinuousBernoulli, RelaxedBernoulli
- Advanced: RelaxedOneHotCategorical, FisherSnedecor
- Normalized flows: Flow
- Categorical and discrete approximations

#### Monadic Programs

- Draw statements for sampling from morphisms
- Observe statements for conditioning and likelihood
- Return statements with optional labeled outputs
- Variable binding and destructuring in patterns
- Program parameters and composition

#### QVR DSL

- Complete lexer with token recognition for all language constructs
- Recursive descent parser with full grammar support
- Abstract syntax tree (AST) node definitions
- Program block execution with proper scoping
- Let bindings for expression computation
- Built-in let functions: sigmoid, exp, log, abs, softplus
- Comment support (#)
- Type expressions: products (*), coproducts (+)
- Expression operators: composition (>>), tensor product (@), marginalization
- Indentation-aware program body parsing
- Specialized handling for draw/observe arguments

#### Variational Inference Layer

- Inference interface for probabilistic programs
- Support for approximate posterior computation
- Integration with continuous distribution families
