# Experiments

An experiment declaration closes a run so it can have a content identity.
That identity keys the cache and determines which run a stored check refers to.
The semantics below specifies which data a run accepts, which provenance it records,
and what a reference check compares. The [experiment reference](../reference/qvr/experiments.md)
gives the surface forms.

## Resolution

An experiment of module $M$ is resolved against the module graph rooted at $M$, loaded with the
experiment's `link` clauses as fillings of the package's [holes](linking.md), so the program it
runs is the linked program. Resolution fixes:

1. the *entry* $e$, the flat-program name of the `program` clause's declaration, read in $M$'s
   scope like any reference;
2. when the experiment has `handle` clauses $h_1, \ldots, h_k$ (outermost first), the computation
   $E.\mathsf{entry}$ with the entry's parameters, whose body is
   $\mathsf{handle}\ h_1 \ldots \mathsf{handle}\ h_k\ \mathsf{in}\ e(x_1, \ldots, x_n)$; its result
   type is the outermost handler's output type and its row is the entry's row without the handled
   instances, with the rows the handlers' clauses perform. The kernel checks it like any computation,
   so a handler that does not handle its instance's interface is refused. The experiment then runs
   $E.\mathsf{entry}$ in place of $e$;
3. the *assignment* $\sigma$, mapping each name of a `data`, `fix`, or `sweep` clause to its value.
   A name can be a local used by a `let`, a parameter of the entry, or a sample site of a
   program run. Each parameter of a computation receives its value from one of these
   clauses or from a `let`. A name given twice is refused. A sweep can also name only a sweep
   of an upstream experiment (see [Upstream experiments](#upstream-experiments)), in which case
   it indexes the upstream's points and gives the entry nothing;
4. the method $m$ and its options $o$, every option the experiment omits taking its declared
   default;
5. the seed $s$.

A module with [typed holes](typed-holes.md) is refused before anything runs, and so is a program
that needs a hole no link fills.

## Points and their hashes

The sweeps $x_1 \in V_1, \ldots, x_r \in V_r$ define the finite index type $V_1 \times \cdots
\times V_r$, and the experiment is the family of runs indexed by it. Each point $p = (v_1, \ldots,
v_r)$ extends the assignment with $x_i \mapsto v_i$. Its *point hash* is

$$
h(p) = \mathsf{H}\bigl(\mathsf{kind}, \mathsf{hash}(e), \{(x, \mathsf{pin}(x))\}, \{(x, \sigma_p(x))\}, m, o, s, \{(x, \pi_x, h(u_x(p)))\}\bigr)
$$

Here $\mathsf{hash}(e)$ is the entry's [content hash](content-identity.md), and $\mathsf{pin}(x)$
pairs the data reader key with the file digest. Quivers sorts each set by name before hashing. For a fit,
$\mathsf{hash}(e)$ also covers the program's interpretation bindings and the digest of its program
source (the source hashes of the statements the entry reaches, in the root and in every module it
imports, with the hole fillings; see [content identity](content-identity.md#what-a-fit-is-keyed-by)),
which the fitted model is compiled from. The last set has one triple for each upstream data clause
$x$: its projection $\pi_x$ (empty for a run's value) and the hash of the upstream point $u_x(p)$
it reads; an experiment without upstream clauses hashes without it, so its hash does not depend on
whether other experiments read it. When an experiment uses `let`, its ordered bindings
contribute their checked computations, bound names, and dependency names to the entry hash. The
experiment's hash is the digest of its points' hashes in index order.

Comments, formatting, spelling out a default option, and reordering independent
clauses preserve a point's hash. The hash changes when the entry or a dependency
has different checked content, an input has a different pin or value, or the
handler, inference settings, or seed changes. Quivers can compute this hash without opening data
files when all digests are recorded inline or in the experiment lockfile. For an unlocked local
input it obtains the digest from the current file bytes.

## Upstream experiments

A data clause `data x <- experiment E` binds $x$ to the result of the experiment $E$, its
*upstream*. An undotted $E$ is an experiment of the reader's module. A dotted $E = P.e$ is the
experiment $e$ of the module $m$ the reader's import $P$ names (an alias, or the path of an
import without one), and $m$ must be read from a file: a hole has no experiments. An experiment
is the pair of its declaring module and its name, so $e$ of $m$ and an $e$ of the reader are
distinct. The upstream is planned at the file that declares it, as a direct run of it is, so its
points, data, dependencies, and pins are those of its own module. Resolution resolves $E$ first,
so the experiments and their upstream clauses form a graph that must be acyclic; a cycle is
refused, and the refusal gives its path, with each experiment's module when the cycle spans modules.

When $E$ sweeps $y_1 \in W_1, \ldots, y_q \in W_q$, the reading experiment must sweep each
$y_j$ over exactly $W_j$, and its point $p$ reads the upstream point $u_x(p)$ with the same value
of each $y_j$. A $y_j$ the reading experiment does not sweep, or sweeps over other values, is
refused, since no point of $E$ would be determined.

The value bound is read from the record of $u_x(p)$:

- when $E$ is a run, the value it returned, read back at its checked type $\tau$; the parameter
  $x$ fills, when there is one, must have type $\tau$ under some assignment of the extents the
  entry leaves open (each solved once, from the shape of the value), and a `let` reading $x$
  checks against $\tau$;
- when $E$ is a fit, the projection $\pi_x$: the posterior mean of a site or of every site
  (a record labelled by site), or $K$ draws of a site or of every site, the draws at positions
  $\lfloor iN/K \rfloor$, $0 \le i < K$, of the $N$ draws in chain order. A fit without a
  projection, a projection that refers to a site the program does not have, and $K > N$ are refused.

Running a point whose record is absent first runs the upstream points it reads, each reusing its
own stored record. A point's record lists each upstream point hash and record key it read, with the
upstream's module, and
its PROV account has an entity for each, derived from that upstream run's result.

## Data integrity

Before running a point or returning its cached record, Quivers reads each data file, its own and
those of every experiment it reads through upstream clauses, and checks its BLAKE3 digest against
the resolved pin. In locked mode each declared file needs an inline
or lockfile pin. If both are present, they must agree.

A `data` clause that reads a package [data dependency](../reference/qvr/packages.md#data-dependencies)
is pinned by `qvr.lock`. The experiment lockfile records the same pin, and the two must agree. The
content is read through the package and checked against that pin, so a dependency enters the point
hash exactly as a file of the same content and the same reader does.

A checked reader binds a closed QIEC type declared in the module. For a Layers
snapshot, the reader's version and lexicon tree identify the decoding contract.
They enter the point hash and the keys of any `let` bindings that use the file.
The decoded value is determined by that contract and the pinned bytes.

## Caching by constructive trace

A point's *record* is stored in the project's [artifact
store](../api/incremental/store.md) under the key $\mathsf{H}(h(p), \mathsf{engine})$, where
$\mathsf{engine}$ is the [engine identity](../api/incremental/engine.md). Running the point again
with an unchanged hash reads the record and computes nothing: the record is the point's
constructive trace, the value stored under a key that determines it, as in a build system with
content-addressed outputs. A point whose hash changed runs again, and the others of the same
experiment are read. The computation itself goes through the
[fit cache](../api/incremental/fits.md), so a run or fit computed for another experiment with the
same inputs is reused.

A record holds the experiment's inputs (the entry's name and content hash, the data pins, the
values, the method and options, the seed, the links, the handlers, and every source file of the
program with its digest and its Software Heritage identifier) and its outputs: a run's value and
trace, or a fit's posterior draws with each site's mean, standard deviation, $\hat R$, and
effective sample sizes, and the same for each reported value.

## Reports

A fit of a program $e$ reports the values $r_1, \ldots, r_k$: those of $e$'s `report` steps,
then the items of its returned value other than a site or parameter returned under its own name.
For each retained draw $\theta^{(c, d)}$ of chain $c$, the reference machine runs $e$ with its
data and every sample site given $\theta^{(c, d)}$; since every other step is deterministic given
these, the run determines $r_j^{(c, d)}$, the value of $r_j$ at that draw. When $e$ has `report`
steps, the run is of the computation $e.\mathsf{reports}$, $e$'s body returning the pair of its
result and the record of its report values. The draws $r_j^{(c, d)}$ are stored and summarized as
a site's are, under $r_j$'s name, so a projection or document selector reads them as it reads a
site. The names $r_1, \ldots, r_k$ enter the point hash when $k > 0$.

## Provenance

A record is stated in the W3C PROV data model, serialized as PROV-JSON. Each run is one *bundle*
named by its point hash, in which

- the run is an *activity* with its start and end times;
- the program, its source files, its data files, its configuration, and the upstream results it
  read are *entities* that the run *used*, each with its content hash or point hash;
- the result is an *entity* the run *generated*, *derived from* the program and the data, and
  *attributed to* the quivers engine, a *software agent* *associated with* the run.

A source file carries its Software Heritage identifier `swh:1:cnt:<sha1_git>`, the intrinsic
identifier of its content, under which the archive serves the file once it is archived.

An experiment's runs are packaged as a Workflow Run RO-Crate. The module declaring the experiment
is the crate's main *computational workflow*, whose formal parameters are the names the experiment
gives values to; each run is a `CreateAction` whose instrument is the workflow, whose objects are
the data files and values it used, and whose results are its record and its PROV account; and the
crate conforms to the Process Run Crate, Workflow Run Crate, and Workflow RO-Crate profiles.

## Let bindings

At each sweep point, a `let` extends the environment of data, fixed values,
sweep values, and earlier bindings. It introduces a fresh name. Its checked
right-hand side has an empty residual effect row. A binding for an entry
parameter must have the type of that parameter. Every foreign handler a
binding reaches must have declared semantics.

The runner caches each right-hand side by its checked content, the engine, and
the values and provenance of its free locals. A file contributes its reader and
content pin. An earlier binding contributes its artifact key. Changing a sweep
value leaves bindings that have no dependency on it reusable. Changing the
experiment's seed leaves pure bindings reusable.

The point hash includes these computations and the binding flow. Each run
record stores the artifact key and dependencies of every binding. The
provenance export relates the artifact to those dependencies and to the point
that uses it.

## Reference checks

A reference file stores, for each point by its swept values, a run's value or each site's
posterior mean $\bar\theta^{\mathrm{ref}}$ and standard deviation $s^{\mathrm{ref}}$, as posteriordb
stores reference posteriors. With the pinned tolerances $\tau_{\mathrm{mean}}$ and
$\tau_{\mathrm{sd}}$, a fit passes at a site when, elementwise,

$$
\lvert \bar\theta - \bar\theta^{\mathrm{ref}} \rvert \le \tau_{\mathrm{mean}}\, s^{\mathrm{ref}}
\qquad\text{and}\qquad
\lvert s - s^{\mathrm{ref}} \rvert \le \tau_{\mathrm{sd}}\, s^{\mathrm{ref}},
$$

and a run passes when its value lies within $\tau_{\mathrm{value}}$ of the reference's (a value
that is not a number must be equal). Each compared statistic needs a pinned tolerance, and the
reference file is pinned like a data file, so a check never compares against a reference other than
the one the experiment names.

## References

- Gelman et al. 2020, [Bayesian workflow](https://doi.org/10.48550/arXiv.2011.01808).
- Magnusson et al. 2024, [posteriordb: testing, benchmarking and developing Bayesian inference algorithms](https://doi.org/10.48550/arXiv.2407.04967).
- W3C 2013, [PROV-O: The PROV Ontology](https://www.w3.org/TR/prov-o/), and [PROV-JSON](https://www.w3.org/Submission/prov-json/).
- Soiland-Reyes et al. 2022, [Packaging research artefacts with RO-Crate](https://doi.org/10.3233/DS-210053).
- Leo et al. 2024, [Recording provenance of workflow runs with RO-Crate](https://doi.org/10.1371/journal.pone.0309210).
- Di Cosmo, Gruenpeter, and Zacchiroli 2020, [Referencing source code artifacts: a separate concern in software citation](https://doi.org/10.1109/MCSE.2019.2963148).
- Mokhov, Mitchell, and Peyton Jones 2018, [Build systems à la carte](https://doi.org/10.1145/3236774).
