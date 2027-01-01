# Execution and tooling

The command line, the [REPL](../../guides/repl-and-lsp.md#the-repl) with its terminal interface
(TUI), and the Python API share an execution interface. Each can list checked entry points and
run them with a set of static arguments, value arguments, and runtime providers. The
*reference machine* interprets the Quivers Indexed Effect Core (QIEC), and execution failures
use stable `qiec-run-*` diagnostics
([reference machine](../../developer/qiec.md#reference-evaluator)).

## Check before you run

`qvr check` parses, compiles, and validates one or more files, each with the
[modules](modules.md) it imports:

```bash
qvr check model.qvr
qvr check model.qvr other.qvr
qvr check --target stan model.qvr
qvr check pkg.experiments.boolean --root .
```

A dotted module path is resolved below the `--root` directories (the working directory by
default), and a file's imports below its own directory unless `--root` is given. A diagnostic in
an imported module names that module's file and line.

Without `--target`, it reports parser, constraint, compiler, and QIEC diagnostics. With a target,
it also analyzes the reachable QIEC computation graph and reports each feature the target lacks as
`qiec:capability:*` or as a more specific QIEC code. `qvr transpile --to TARGET` then runs the
renderer and writes target source, and it can report restrictions particular to that renderer.
Running the generated source tests it with the target's own toolchain. `qvr check --json` emits the
diagnostics as JSON. A [typed hole](typed-holes.md) is reported as a `note` with code `qiec-hole`,
giving its goal type and the bindings in scope; notes are not errors, so a module with holes
checks. Posterior inference is run through the
[inference drivers](../../guides/inference-foundations.md), not through `qvr run`.

The [language server](../../guides/repl-and-lsp.md#the-language-server) and the REPL take the same
option:

```bash
qvr lsp --target numpyro
qvr repl --target numpyro model.qvr
```

The VS Code and Cursor extension exposes the target as the setting `qvr.transpileTarget`. A client
may change it with `workspace/didChangeConfiguration`, and the server then rechecks every open
document without reparsing it.

The CLI, REPL, language server, and Jupyter kernel share the same target preflight.
It first checks reachable capabilities, then derives a target plan if those checks pass.
All four preserve diagnostic kinds, messages, and source locations. Retargeting an open
document reuses its checked module; a successful preflight still requires rendering and
execution with the target's toolchain.

## List entry points

An *entry point* is a named computation or program that a module exposes to `qvr run`,
[`Program.run`][quivers.program.Program.run], and the transpilers.

```bash
qvr run model.qvr --list
qvr run pkg.experiments.boolean:fit '[0.5]' --root .
```

`qvr run` takes a file or a dotted module path, optionally with the entry after a colon. The
entries are the module's own computations and programs, exported or not; an imported module's
entries are listed by running that module. `qvr doc` renders a module's public interface.

The listing marks each entry as a `computation` (declared with `define`) or a `program`, and shows
its value parameters, static binders, residual effects, result type, and, for a program, its sample
sites. Omitting both the entry name and `--list` prints the same listing. In Python:

```python
from quivers.dsl import load

compiled = load("docs/examples/source/bayesian_regression.qvr")
for entry in compiled.entry_points():
    print(entry.name, entry.kind, entry.result)
```

## Run an entry

### Computation arguments

Value arguments are JSON literals in declaration order:

```bash
qvr run functions.qvr robustify 8.0
qvr run functions.qvr pair 1 '[2.0, 3.0]'
```

Static binders are closed by name:

```bash
qvr run vectors.qvr total 1.0 2.0 3.0 --static n=3
```

A static value is a closed type, index, effect application, or, for a `Nat` binder, an integer. No
source variable may remain free in it.

A `Nat` binder that shapes an axis of a parameter's type may be left out: the run reads it off the
argument, as a program's run reads an extent off its data: for `define ones[n : Nat](messages :
String[Fin n])`, `qvr run model.qvr ones '["a", "b", "c"]'` fixes `n` at 3. A binder that is given
must agree with the arguments it shapes, and a binder no parameter's axis shapes must be given.

### JSON arguments {#json-arguments}

A JSON argument, a `--data` binding, an experiment's `data` file, and a fit's input are read at the
parameter's checked type:

| Checked type | JSON form |
| --- | --- |
| `Unit` | `null` |
| a number, a truth value, or a tensor of them | a number, a Boolean, or nested arrays of them |
| `String`, or a tensor of strings | a string, or nested arrays of strings |
| a record `{a : A, b : B}` | an object with exactly those keys |
| a variant `<a : A, b : B>` | an object with one key, the label, holding the payload |
| a product `A * B` | an array with one item per component |
| a sum `A + B` | an object with one key, `inj[k]` for the summand at position `k`, holding that summand's element |
| a family shaped like a list (a constructor with no fields and one taking an element and the family, as `std.data.List`) | an array of elements |
| a family shaped like an option (a constructor with no fields and one with one field, as `std.data.Option`) | `null` for the empty case, the payload otherwise |
| any other family without indices | an object with one key, a constructor, holding an array of its fields |
| a tensor of records, variants, products, sums, or families | nested arrays of their forms |

An element of a finite type other than `Fin n` may also be given as its position, an integer, in
the type's [enumeration](finite-axes.md#tensor-types), and a tensor of such elements as nested
arrays of positions or an integer tensor: at `Color + Bool`, `3` is `inj[1](false)`, which `{"inj[1]": false}` also writes, and at `Color *
Bool`, `5` is `(Blue, true)`. The position is the one `from_int[T]` reads. The form is told by the
type: the JSON form of a finite type writes no integer, except an option whose payload is a number,
which is written as its payload and is not read by position. A position outside the type, or a
number that is not an integer, is refused with the type and its size: `7 is not a position of
Color, whose 3 elements are at the integer positions 0 to 2`. An element a run returns, as a value
or a sampled site, is read back as the element it is, in either form. An integer given at `Fin n`
is the element itself and is refused outside `0` to `n - 1`.

A family's form is read off its constructors, never its name, so a family of one's own with the
form of a list or an option reads like `std.data.List` or `std.data.Option`. A ragged collection
is a list of records, or a tensor of options (`(Option[Real])[Fin n]` with `null` where a value is
missing). A value that does not read is refused with the argument's position, parameter, and
checked type, then the path into it and the type expected there:
`argument 0 (r) does not inhabit {hyp : String, refs : Seq[{text : String, who : String}], score :
Maybe[Real]}: $r.refs[0] does not read as {text : String, who : String}: missing text`; an experiment
refuses a data file at its `data` clause, `cannot bind 'r' from 'r.json': ...`.

`--exact` runs a computation over the rationals instead of `float64`. A float argument is the
decimal it spells, and the result is exact:

```bash
qvr run --exact model.qvr posterior 0.25 0.6 0.2
# posterior = 1/2 : Real
```

An operation whose result is in general irrational, such as `exp`, `log`, `sqrt`, or `sigmoid`,
stops an exact run with an error that names it ([exact evaluation](../../semantics/testing.md#the-exact-number-domain)).

`qvr run` refuses a module with [typed holes](typed-holes.md), listing every hole. `--holes` runs
a computation of such a module on the reference machine instead; a result that needs a hole's
value is reported as indeterminate, and a program run is still refused:

```bash
qvr run --holes holed.qvr use 4
# use = indeterminate, stopped where ?helper is needed : Int
```

Inside a project (a directory with `qvr.toml`, `.qvr`, or `.git`, or with `$QVR_CACHE_DIR` set),
`qvr run FILE` keeps the checked module in the project cache. A later run of the same file reads it
instead of checking the module graph again, as long as the file, every module it imports, every
table a relation reads, and the package's manifest and lockfile are unchanged and the same version
of Quivers runs it; any change checks again. A fit checks its program once: the program is
lowered under a placeholder module name, with a record of every identity derived from that name,
and the experiment plan (which names the module after its file) and the fit (which names it
`source`) each give it their name by re-deriving those identities. The result equals checking the
module under that name, so every hash an experiment record or lockfile holds is unchanged. The
lowering is kept in the project cache under the program's sources, the tables it reads, and the
engine, with no module name in the key.

Every command that checks a program, `qvr check` and `qvr test` among them, keeps the program's
checked lowering, the checked QIEC module with the source companions a compiler reads beside it, for
the command and in the project cache. The key is the text of the flat program, which holds every
module it imports, with the names it is lowered under, the bytes of every table a relation reads,
and the engine identity, which covers the version and sources of Quivers, its grammar, the
distributions it depends on, its numerical backends, and the platform. Two compilers of one program in a command lower it once, and
a later command on an unchanged program reads the lowering instead of lowering again. A lowering is
kept only after the kernel recheck of its module passed, and never for a module with typed holes,
whose goals are reported from that recheck. It is stored as data: the checked module and its
interpretation bindings as one table of QIEC nodes, in which each distinct subterm is written once
and referred to by its index, and the declarations the meta phase
generated as the JSON of their statements, so reading an entry decodes data and runs no code; the
store checks each entry's digest on every read, and an entry that does not decode is removed and
lowered again. `--no-cache` keeps lowerings for the command only.

A command reads its engine identity from the files of Quivers and of the packages it depends on,
while the code it runs was imported from them earlier or later. If one of these files changes after
the command starts, the command stops using the cache: it finds no entry that depends on the
engine, writes none, and computes each result again. It does so without an error or a warning. The
`quivers._engine_files` logger reports the file at debug level. Records that are named by their own
content, such as the record of an experiment's run, are kept as usual. The check compares the size
and times of each file, so it misses an edit undone within the resolution of the file system's
times.

Suppose `shapes` imports `units` and calls `units.scale`. Editing the body of `scale` causes the
compiler to lower the computations in `units` again. If the call in `shapes` depends only on the
declaration of `scale`, the compiler can reuse its caller. Changing the type of `scale` invalidates
that caller as well.

The cache key includes the module's own declarations, the interfaces of the modules it reaches,
the instances at builtin types, the checking options and the engine identity. An interface retains
each computation's header and all other declarations in full. Line and column numbers do not enter
the key. A body whose source positions cannot be recovered in its own module is lowered again.
The stored form is data, and the kernel rechecks a body read from the cache before a program uses it.
The importing program's own code, a functor application, a module that reaches a hole, and an
instance written because the importing program asked for it are lowered by each program.

The packages of a workspace share these bodies when `$QVR_CACHE_DIR` names one directory for all of
them. A continuous-integration job can save that directory and restore it in a later run: an entry
is read only when its key, recomputed from the sources and the engine of that run, is the same, so a
restored cache of other sources or of another version of Quivers is never read, and `qvr check`
reports what it reports with an empty one.

A kept module is stored as a Python pickle, which runs code when it is read, so each entry is
signed with a key kept in the user's own configuration directory (`$XDG_CONFIG_HOME/quivers/cache-key`,
by default `~/.config/quivers/cache-key`, made on first use and readable by its owner alone). An
entry is read only when its signature is that key's: an unsigned entry, or one signed with another
key, such as a cache shipped inside someone else's project, is never loaded; it is removed and the
module checked again. A key file that cannot be read or does not hold a key stops the run with
`qiec-run-cache`, which reports the file.

### Reusing dependency checks

Suppose two packages import the same twenty dependencies. Set `QVR_CACHE_DIR` to one directory
before locking either package. After the first lock, `qvr lock` and `qvr build` can reuse the
checked core hashes of all twenty dependencies in the second package. Both commands still load
and link the sources, check visibility, interfaces and holes, and check the root package's own
modules. The same comparisons against published hashes and lockfile pins apply on a cache hit.

The `checked-pin` entries identify the sources of a module and its imports, the interpreted
program, the active features and the engine. Editing an imported definition can thus prompt a
fresh check even when its type stays the same. Moving a checkout leaves these identities intact
for ordinary source files. A relation that reads a file also depends on the path used to resolve
the table and on its bytes. Moving that checkout may trigger another check. Only successful
checks enter the store. A failed check reports the error in the current checkout.

For an offline CI build, save and restore `$QVR_CACHE_DIR` and the fetched sources and records
under `.qvr/packages` alongside the checkout containing `qvr.lock`. The members of a workspace
share the `.qvr/packages` beside its `qvr-workspace.toml`. Run `qvr build --offline`.
Use `qvr cache list --namespace checked-pin` to inspect the entries and `qvr cache prune` to
evict old entries.

Each dependency entry signs the address and the core hash together with the account's cache key.
Use the same private key across trusted runners only. Keep it outside the cache and away from
untrusted jobs, including pull requests that can run arbitrary code. Anyone who can read the key
can sign a check result. A runner with a different key checks the dependency again, as it does for
a missing, corrupt or misplaced entry.

### Program data and sites

A program's parameters are given as positional JSON arguments or as named `--data` bindings. Each
`--site NAME=JSON` conditions one sample site on a value, and every site not named is drawn:

```bash
qvr run model.qvr regression \
  --data x='[0.0, 1.0, 2.0]' \
  --data y='[0.1, 1.2, 1.9]' \
  --site slope=0.9 \
  --site intercept=0.1 \
  --site sigma=0.3 \
  --seed 7 \
  --json
```

A parameter whose type has an axis named by a finite type, such as `Real[Subject, Item]`, takes
labeled data: an array in xarray's dictionary form, `{"dims": [...], "coords": {...}, "data": [...]}`,
or a table, `{"columns": {...}}`. The labels are checked against the type's axes and coordinates and
put in the order the type fixes; a missing or unknown coordinate fails the run with `qiec-run-data`
([Programs and data](finite-axes.md#programs-and-data)).

Each invocation owns its data, observations, sites, generator state, parameter store, score
accumulator, and [execution trace](../../guides/inference-foundations.md#trace-and-sample-sites),
the record of every site's value and log density. No handler or mutable provider state is shared
with the next invocation. [`Program.run`][quivers.program.Program.run] takes the same names:

<!-- python: skip -->
```python
run = compiled.run(
    "regression",
    data={"x": [0.0, 1.0, 2.0], "y": [0.1, 1.2, 1.9]},
    sites={"slope": 0.9, "intercept": 0.1, "sigma": 0.3},
    seed=7,
)
print(run.value, run.log_joint)
```

It returns an [`EntryRun`][quivers.qiec.entries.EntryRun]. Numeric values and the log joint
remain tensors. The trace holds the events that `qvr run --trace` prints. The `to_data()` method
converts the tensors to plain data for the payload that `qvr run --json` prints.

## Compile a tensor computation

The reference machine automatically compiles eligible tensor computations,
including those inside an effectful computation. For instance, a handler may
read a weight, resume a computation that projects a batch of inputs with that
weight, then receive another request. The machine performs both requests.
The compiled code reads the weight of the current resumption each time.

The compiler caches code by checked module and specialized computation.
It keeps the machine's calls, traversals and trace events in order. A step
budget, a live observer or an exact number domain keeps execution on the
interpreter. Automatic compilation currently targets ordinary CPU tensors in
single or double precision. Where a rewrite could affect a later decision
or a higher derivative, the machine retains the source operations. For
instance, a traversal computes its attention scores separately for each
head. An unsupported region leaves its subcomputations eligible for
compilation.

By default, automatic compilation preserves the order of floating point
operations. If you can tolerate a change in rounding, pass a number
domain that permits fusion. For instance, given a computation that
updates a cache under a handler, you can write

```python
from quivers.qiec import NumberDomain

domain = NumberDomain(real="float32", fused=True)
step = model.run("decode", *inputs, numbers=domain)
```

This choice applies to eligible pure tensor regions in the invocation.
The machine continues to run the handler. Use finite inputs and intermediate
scores. A difference in the last bit of a score can affect a comparison
and thus which operations the handler sees. Leave fusion off if your
program relies on those decisions or on higher derivatives of an
operation whose fused kernel implements only first derivatives. Exact
rational arithmetic precludes fusion.

For a pure computation called repeatedly from Python, you can also
specialize its static arguments once
with [`Program.compile_tensor`][quivers.program.Program.compile_tensor].
Pass the tensors in declaration order. Each call constructs the gradient graph
for the current inputs when PyTorch has gradient tracking enabled.

```python
import torch
from quivers.dsl import loads

model = loads("""
define project[n : Nat](x : Real[Fin n, Fin 4], w : Real[Fin 4, Fin 3]) : Real[Fin n, Fin 3] !{} =
    return matmul(x, w)
""")
project = model.compile_tensor("project", static_arguments=("n=8",))
x = torch.randn(8, 4)
w = torch.randn(4, 3, requires_grad=True)
y = project(x, w)
torch.testing.assert_close(y, x @ w)
y.square().sum().backward()
assert w.grad is not None
```

The callable accepts dense tensors of the specialized shapes on the same
device. Use a single floating dtype for `Real`, `torch.int64` for `Int` and
`torch.bool` for `Bool`. At least one input must be real. Prepare a new
callable when the static arguments change. The compiler reads the checked
declarations before seeing any tensor data. A change to the weights, row
indices or visibility mask thus requires no recompilation.

The supported fragment includes nonrecursive pure calls, projections from
records of tensor parameters, dense contractions, and comprehensions and
traversals that the compiler can express as whole tensor operations. A full
axis traversal can cancel a gather. A traversal of a prefix cannot. The
compiler may fuse root mean square normalization and scaled dot product
attention, including a guarded masked normalization that returns zero on
an empty row. Use finite inputs and intermediate scores. Evaluation order
and floating point rounding may differ from the reference machine.

A tensor literal can hold real, integer or Boolean entries computed from
the inputs, at any rank, and it can stand wherever a tensor can. A
position projected onto `Fin n` is checked on every call unless the axis
it ranges over already proves the bound, and one outside raises the
error of the reference machine at that term. A pure computation may also
handle the effects of a program whose sites are all observed, for instance
to return its log density. The densities of the registered families are
PyTorch's, checked at their parameters and differentiable in them. A
traversal of such a computation scores all of its rows at once.

An ordering check can compare the current position with `amax(positions)`
before appending a row to a cache. At a tie, `amax(positions) < position` is false.
The compiler handles `sum`, `prod`, `amax` and `amin` over static real vectors,
including comprehensions. If a computation takes a function argument, the
compiler can specialize calls to known functions, including definitions
in a local `where` block. A choice of function that depends on tensor data
can prevent specialization.

The explicit entry must have positive static extents. It can return a
real scalar, a tensor or a closed record. In each case, the inputs can
include closed records. A Python mapping at each level of the record must have
exactly the declared fields, in any order. A field can hold a tensor,
another record, or scalar `Int` or `Bool` metadata. For instance,
one invocation of a decoder can return its next state as a field of a
`RuntimeRecord`. Pass that state directly to the next invocation. Field
labels must match the declaration. An integer cursor is a signed 64-bit
value. A compiled call keeps this cursor on the host. A call through
`Program.run` represents it as a scalar tensor. The prepared call accepts
either a Python integer or a scalar CPU tensor of the corresponding type.

In a record computation the compiler can specialize up to two successive
decisions on host metadata along each execution path. On the CPU a
decision can also count positions in Boolean or integer metadata. For
instance, a decoder can count cached positions in the current segment
at or beyond the position of a proposed write.

A call that needs such a count requires CPU inputs. The compiler rejects
accelerator inputs to that call before reading any values. It also
rejects branch decisions that depend on floating-point tensor values.

Unsupported computations raise `ValueError` during preparation. Use
[`Program.run`][quivers.program.Program.run] for draws, handlers that
cannot be discharged, traces, exact arithmetic and other computations
outside this fragment.

## Test a module

`qvr test` runs the [`test`, `property` and `example` declarations](testing.md) a module states
beside its code, by default exactly over the rationals:

```bash
qvr test model.qvr
qvr test --json models/
qvr test --mutate grammar.qvr
```

## Execution controls

| Option | Meaning |
| --- | --- |
| `--seed N` | seed the reference generator that draws the sites not given with `--site` |
| `--fuel STEPS` | stop after `STEPS` evaluation steps with `qiec-run-fuel` |
| `--trace` | print the execution trace events to stderr (without `--json`) |
| `--json` | print, on success, the value, result type, runtime label, trace, entry kind, and for a program the log joint, or, on failure, the diagnostics |
| `--runtime FILE.json` | use the provider configuration in `FILE.json` instead of the entry's default runtime |

*Fuel* is a bound on the number of evaluation steps. Without `--fuel` a run has no bound, so a
recursive `define` or a generated [deduction](../../guides/deduction.md#the-framework) that does
not terminate runs until it is stopped.

## Runtime providers

A *runtime provider* is an object that binds handlers and type validators, held only in the
running Python process, into a run ([`RuntimeProvider`][quivers.qiec.execution.RuntimeProvider]).
It gives the behavior for a typed request, such as drawing from a distribution or calling an
attached [encoder](../../guides/structural-compression-signatures-and-encoders.md#encoder-blocks).
A serialized module records only what it needs and under which stable identifier. It never holds a
Python callable or a mutable object, so a checked module can be inspected and exchanged without
executable content.

A provider configuration names providers and their options:

```json
{
  "providers": [
    {"name": "core", "options": {}}
  ]
}
```

The `core` provider gives the reference machine, the distribution families, the standard
[handlers](effects-and-handlers.md#handler-declarations), search, weights, and parameter lookup. An
installed package may register another provider under the `quivers.qiec_runtime` entry-point group.

A configuration is the whole runtime of a run: a handler it does not bind stays unbound, and a run
that reaches it is refused with "no runtime clauses are attached". A *foreign* handler, such as the
enumeration of a `marginalize` block, the search or settlement of a deduction, or a query of a
text relation, states in its declaration what it computes, and the core provider serves it by that
statement when the configuration names it with `{"kind": "declared"}` under `handlers`:

```json
{
  "providers": [
    {"name": "core", "options": {"handlers": {"Linear.query_linear_goal": {"kind": "declared"}}}}
  ]
}
```

A computation's *default runtime*,
[`computation_runtime`][quivers.qiec.program_runtime.computation_runtime], is the core provider
configured this way for every foreign handler the computation may reach. Without `--runtime`,
`qvr run` and the REPL run each entry under its default runtime; so do `qvr test`,
`qvr experiment`, meta evaluation, and law checks.
[`run_named`][quivers.qiec.execution.run_named] called without a configuration attaches the core
provider alone.

When a structural program is invoked through `Program.run`, the core provider is composed with the
attachments for its compiled encoders and decoders.

A configuration is data and cannot contain a Python callable. Before evaluation begins, the module
and the provider are matched by their stable attachment, handler, instance, and operation
identifiers.

## REPL and TUI

`qvr repl model.qvr` starts an interactive session, in the TUI unless `--plain` is given. The
commands that run entry points are:

| Command | Purpose |
| --- | --- |
| `:run` | list entry points |
| `:run NAME JSON ...` | invoke a computation |
| `:run NAME --data x=JSON --site z=JSON` | invoke a program |
| `:evidence FILE` | verify and show pinned publication results |
| `:runtime` | show the active provider configuration |
| `:runtime core` | select a registered provider |
| `:runtime FILE.json` | load a provider configuration |
| `:detach` | detach every runtime provider |
| `:effects NAME` | show the declared and inferred effects |
| `:browse index_maps` | list the module's declared index maps |
| `:dump NAME --json` | print the declaration's syntax tree as JSON |

The TUI status bar shows the active runtime and the last result. Every command and key binding is
listed in [Interactive tools: REPL, kernel, and language server](../../guides/repl-and-lsp.md).

The Jupyter kernel preserves each blank-separated chunk's output and stops at the first error.
A closed object prelude in an object-only session shares one preparation pass. Meta-commands,
executable declarations, watches, and symbolic extents keep sequential preparation, including
their generator state and intermediate diagnostics.

[`Model`][quivers.modeling.Model] retains checked evidence for its original source AST. Binding
can reuse that evidence while the source is identical; object specialization, template cloning,
and source replacement require fresh checking. Reusing a model thus keeps each binding's data
and specialized input contract independent.

Type-expression probes likewise retain the loaded module's checked evidence while
allocating fresh native compiler state. Static target renderers reuse one capability
selection within each render; a later render checks its own module again.

## Language-server features

The QVR language server (LSP) uses the compiler's typed source model. It provides:

- parser, checker, QIEC, and target capability diagnostics, each with a source range;
- hovers for declarations, spliced definitions, calls, operations, instances, and inferred rows;
- definitions, references, and renaming for symbols the QVR source declares, across the
  [modules](modules.md) below the workspace folders, with open buffers read over the files on
  disk;
- nested document symbols for handler clauses, locals, calls, program scopes, and index maps with their clauses;
- completion of operations, names, keywords, built-ins, and paths by context;
- semantic tokens classified by the rules of the Pygments lexer; and
- formatting through the QVR emitter.

The VS Code, Cursor, and Zed extensions start `qvr-lsp`. Neovim and other clients launch it over
stdio. [Editor support](../../getting-started/highlighting.md) gives the installation, and the
[LSP capability table](../../guides/repl-and-lsp.md#capabilities) lists the supported methods.

## Transpilation

`qvr transpile --list-targets` prints the targets, and `qvr transpile --help` prints the options:
`--to TARGET` for one target, `--to-all` for every target, `-o FILE` for the output of one target,
`-d DIR` for the files of `--to-all`, and `--index-map FILE` for the layout of every tensor-typed
parameter as JSON, each axis with its name, extent, and coordinates in position order
([Transpilation](finite-axes.md#transpilation)). Check the target first, then transpile:

```bash
qvr check --target pyro model.qvr
qvr transpile --to pyro model.qvr
```

Pyro, NumPyro, PyMC, Edward2, Turing, Gen, WebPPL, and Church render every reachable QIEC
computation as a function in the target language, called through one convention for all eight
([target calling convention](../../developer/qiec.md#target-runtime-abi)). Stan emits a closed, monomorphic scalar
computation with no effects as a user-defined function. BUGS and JAGS accept a measured subset of
programs and refuse calls they cannot express (`call:graph:*`). The generated
[transpilation support matrix](../../transpile-support.md) reports, feature by feature and example
by example, what each target accepts.

QVR counts indices from zero, and so does every value a program holds that a subscript reads: a
`factor` binder, a marginalized latent, an index covariate such as `group_idx`, and a class (a
`Categorical`, `OrderedLogistic`, or `OrderedProbit` outcome, or a drawn class), which is held as its
position. A caller passes
every target the same zero-based data, and a drawn class is returned zero-based.

| Target | Origin of its arrays | What the generated program does |
| --- | --- | --- |
| Pyro, NumPyro, PyMC, Edward2, WebPPL, Church | zero | reads every value as QVR does |
| Stan, Turing, Gen | one | keeps each value zero-based and adds one where it subscripts an array or where a categorical family scores it, so `y[2 - t]` reads the entry it reads in QVR |
| JAGS | one | as Stan, and binds an observed class code, shifted by one, in its `data` block |
| BUGS | one | as Stan, but refuses an observed class code with `observe:class-code:<name>`, since BUGS has no `data` block to shift it in and no statement that adds an arbitrary log density to score it |

Stan has no discrete parameters and refuses a drawn class with `sample:discrete-latent:<name>`.
Marginalize the class instead ([exact marginalization](probabilistic-programs.md#exact-marginalization)).

## Stable diagnostic families

| Prefix | Raised by |
| --- | --- |
| `parse` | the source grammar |
| `compile` and the codes of particular constraints | surface resolution and elaboration |
| `qiec-*` | the QIEC checker: kinds, types, rows, coverage, and module validation |
| `qiec-run-*` | entry selection, arguments, providers, evaluation, and results |
| `qiec:capability:*` | a target that cannot represent a reachable checked feature |
| `call:graph:*` | a target that cannot keep a reachable call |

Tests and scripts should match the stable code. The message explains the particular source form,
and its wording may change.

## Grammar ownership and Panproto

quivers holds the grammar that defines QVR. [tree-sitter](https://tree-sitter.github.io/) is the
parser generator in which the grammar is written, and
[panproto](https://github.com/panproto/panproto) is the schema and migration toolkit that versions
it.

- `grammars/qvr/grammar.js` defines the tree-sitter grammar.
- The generated parser sources and the compiled parser libraries ship in the quivers wheel.
- A manifest checks that the grammar, the generated sources, the queries, and the compiled parser
  agree.
- quivers installs this parser into panproto's parser registry before it parses any QVR source.

The package `panproto-grammars-all` gives the grammars of the other languages that the eleven
transpile targets emit. Its copy of the QVR grammar may lag behind the one in quivers, and this does
not change how quivers parses `.qvr` files. panproto gives the generic parse tree and composes the
chain of grammar migrations that `qvr migrate` applies.

For editor highlighting, build against `grammars/qvr/` in the quivers repository or install one of
the quivers editor extensions. An editor pointed at panproto's grammar package may load an older
QVR grammar that lacks some tokens.

### Format identifiers

Three identifiers name three formats, and each can change without the others:

| Identifier | Names |
| --- | --- |
| `qvr-source/v0.22` | the source grammar and its elaboration to QIEC |
| `qiec-core/v1alpha2` | the typed core that checked modules are written in |
| `qiec-json/v4` | the deterministic JSON serialization of a checked module |

New syntax that elaborates to existing core terms changes the first identifier and not the second,
and a new serialization changes the third without changing how `.qvr` files parse. Code that
exchanges checked modules tests the second and third, and editors and migration tools test the
first.

## Before a release

The [release workflow tutorial](../../tutorials/qvr/13-release-workflow.md) checks every source and
promised target, runs each public entry point, and inspects a trace before a module is published.
