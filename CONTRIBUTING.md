# Contributing to Quivers

This guide covers setting up a development environment, understanding the project structure, and contributing code to the quivers library.

## Development Environment Setup

### Prerequisites

- Python 3.14 or later
- pip or conda
- git
- A C toolchain (`cc`, Clang, GCC, or MSVC) for editable parser builds

### Installation

Clone the repository and install in development mode:

```bash
git clone https://github.com/quivers-dev/quivers
cd quivers
pip install -e ".[dev]"
```

This installs the package in editable mode along with development dependencies.

### Running Tests

Run the full test suite:

```bash
python -m pytest tests/ -x
```

The `-x` flag stops at the first failure, which is useful for iterative development. For more options:

```bash
python -m pytest tests/ -v                  # verbose
python -m pytest tests/ -k test_name        # run specific tests
python -m pytest tests/path/to/test_file.py # run specific file
```

### Test tiers

Three independent markers govern runtime. Tests marked `probe` drive a real
probabilistic programming language inside a Docker container to compare its
log density against the reference. Recovery and benchmark tests are marked
`slow`, and performance parity tests are marked `perf`; the default
`pyproject.toml` configuration deselects both.

Use these commands for the common tiers:

```bash
python -m pytest tests/ -m "not slow and not probe and not perf"  # fast, no Docker
python -m pytest tests/ -m "not slow and not perf and probe"      # container probes
python -m pytest tests/ -m slow                       # recovery + benchmarks
python -m pytest tests/ -m perf -p no:xdist          # performance parity
python -m pytest tests/ --runslow                     # the complete suite
```

The marker is applied by module, from the registry in
`tests/transpile/conftest.py`, and audited against the source: a module
that calls `run_probe` without appearing there fails
`test_probe_marker_registry.py`, so a new probe module cannot land in
the cheap tier by omission.

Probe cells need Docker. The session fixture starts the daemon and
builds any missing images rather than skipping, since a skipped check
is a silent gap. Set `QUIVERS_SKIP_DOCKER=1` to opt out, which is
appropriate when running only `-m "not slow and not probe"`.

### Running tests in parallel

Both tiers are parallel-safe: probe scratch directories are unique per
call, containers are anonymous, and the image build is serialised
across workers by a file lock.

```bash
OMP_NUM_THREADS=1 python -m pytest tests/ -m "not slow and not probe" -n 4 --dist loadfile
OMP_NUM_THREADS=1 python -m pytest tests/ -m "not slow and probe" -n 4
```

The tensors of the suite are small, so a process gains nothing from
several threads, and several workers with several threads each slow one
another down.

### Performance parity

Tests marked `perf` time a QVR program against the same computation written
directly in PyTorch or SciPy, as a competent user writes it (vectorized calls,
`torch.distributions` with `validate_args=False`, a hand-written loop only
where the recursion has no closed form). They live in `tests/benchmarks/parity/`, one
`test_<feature family>.py` file per family, cover every compiled surface
(`log_joint` and its gradient, sampling, potentials and leapfrog trajectories,
SVI steps, marginalized chains, folds and scans, kernel builtins, constrained
families) at realistic sizes and at small sizes where per-call overhead
dominates, are deselected by default, and run in the `Timing` jobs of CI, one
test after another in the pytest process, at one thread. Run them with

```bash
python -m pytest -m perf tests/benchmarks/parity -p no:xdist
QUIVERS_PARITY_REPORT=parity-report python -m pytest -m perf tests/benchmarks/parity/test_matmul.py
```

The second form also writes `parity.json` and `parity.md` into
`parity-report/`. A case is one test that compiles its program once through
[`quivers.dsl.loads`](https://quivers.dev/api/dsl/) in a module-scoped fixture, builds its inputs from a fixed seed,
and calls `parity.check(...)` (the `parity` fixture is a `ParityRecorder` from
`tests/benchmarks/parity/harness.py`) with the QVR computation, the reference,
the inputs, pinned value and gradient tolerances, the inputs to differentiate,
and, for a random computation, the seed both sides draw from in the agreement
check. The check compares the values and gradients, then times the
computation alone (under `torch.no_grad`) and with its gradient: five warm-up
calls of each, then pairs of repeats taken back to back in alternating order,
every repeat running enough calls to last 50 ms, with the garbage collector
paused.

For each mode, the harness exponentiates the 20% trimmed mean of
`log(qvr_time / reference_time)` and computes a 99.9% percentile bootstrap
interval with a fixed seed. The timing meets the 1.05× target when the upper
bound is at most 1.05. When the interval straddles the target, the harness
adds half as many pairs again, starting at 31 pairs and stopping at 481
pairs or ten minutes. A result that remains inconclusive does not fail.

A lower bound above 1.05 fails the local parity check. CI records the same
verdict and issues a warning for a lower bound above 1.05 through 1.10.
A lower bound above 1.10 in either mode fails CI. A value or gradient
disagreement, an invalid measurement, or a missing report also fails CI.

On pull requests, the planner runs the timing jobs for changes to the
implementation, tests, tools, lexicons, gallery examples, and shared inputs
such as dependencies and workflows. Merge queues, pushes to `main`, scheduled
runs, and manual runs always include the timing jobs.

CI measures the transpilation support table one backend at a time.
`Suite coverage` checks that each backend reported every program once and
compares the assembled page byte for byte with `docs/transpile-support.md`.
Run `python -m tests.transpile.support_matrix --check` to check the whole
page locally.

### What CI verifies

[`.config/verification.toml`](.config/verification.toml) declares it, and
`tools/verification.py` derives every job of `.github/workflows/ci.yml` from it.

- **Buckets** hold the ordinary tests, which run on every change. A file that no
  bucket lists belongs to the last one, so a new test file needs no entry.
- **Gates** hold the slow tests, the probes, the performance parity cases, and
  the documentation blocks. A gate
  runs on a change that can affect it: one that touches a module its tests can
  import, a file it declares in `reads`, or a file that nothing accounts for. The
  modules come from the import graph of the checkout
  (`tools/import_graph.py`), and a gate that opens a file outside its closure
  fails, so a closure that is too small does not go unnoticed.
- A push to `main` runs every gate, and so does a dispatch of the workflow. A
  daily run on `main` uses the newest version of every dependency instead of the
  versions of `uv.lock`.

Every test has exactly one job. A test marked `slow`, `probe` or `perf` that no gate claims
stops the job that collects it, and the `Suite coverage` job compares what every
job collected, ran, and skipped: a test that did not run, that ran twice, or that
was skipped for a reason the declaration does not list fails the run.

Run one job locally, or check the declaration, with

```bash
python tools/verification.py run "library 1/10"
python tools/verification.py check
```

A job runs whole units, longest first: a test file, a function of a long file, a
part of a long parametrized function, one long test, or one documentation page.
`.config/test-durations.json` holds the durations that divide and balance them. To
refresh it, download the `verification-*` artifacts of a run into a directory:

```bash
gh run download RUN --pattern 'verification-*' --dir reports-of-a-run
python tools/verification.py record reports-of-a-run
```

`python tools/verification.py prune` drops the durations of tests that were
renamed or removed, which the check asks for.

The jobs `Record the previous release` and `Compare release values` run the
programs of the previous release there and at the commit, on the same inputs and
draws, and compare each value and log density
(`tests/cli/release_values/compare_releases.py`). They read the programs of this
repository, those its tests hold as text, and those of the published packages
the gallery pins. Package workspaces are not among them. A program whose inputs
are sentences alone is run on at most four words. The report counts those that
no such sentence ran inside the domains of their laws. A program that the
comparison does not reach fails unless
`tests/cli/release_values/changes/<release>.toml` lists it with a reason, and a
listed program that it does reach fails too. A job that fails prints the entries
it lacks with the reason left empty. A value changed on purpose needs an entry
that quotes the CHANGELOG. When a job nears its time limit, raise
`RELEASE_PARTS` in `.github/workflows/ci.yml`.

A job that the infrastructure failed is re-run once its attempt completes, up
to the third attempt, by `.github/workflows/retry-infrastructure-failures.yml`
for a push or a pull request of this repository. `tools/ci_retry.py` counts
three failures as the infrastructure's: no hosted runner acquired the job, the
runner shut down, lost its connection, or failed under the job, or the job's
own setup or a pinned action lost the network before any code of the
repository ran. A job that failed in a test or a check is never re-run, an
attempt with such a failure is not re-run at all, and the job summary of each
retry names what it re-ran and why, or why it re-ran nothing. `CI status`
judges the attempt a retry makes like any other.

### Releasing

A release publishes only a commit that CI certified. The `Release verification`
check passes on a commit when the CI run of a push to `main`, or of a dispatch,
passed with every gate run and every probe executed rather than answered from a
stored measurement. `require-verified.yml` looks for that check and for `CI status`
on the tagged commit before anything is built, and the release stops if either is
missing.

1. Merge the release commit to `main` and wait for its CI run to pass. To certify a
   commit that a push did not, run `gh workflow run ci.yml --ref BRANCH`.
2. Tag that commit `vMAJOR.MINOR.PATCH` and push the tag. If the tag was pushed before the run
   passed, publish it from `main` when it has:
   `gh workflow run release.yml --ref main -f tag=vMAJOR.MINOR.PATCH`.

The source distribution and the Linux and Windows wheels must all build before
any is published. No CI job runs on macOS, since GitHub's hosted macOS runners
are often unavailable. The release workflow builds the macOS wheel in a job of
its own and publishes it once it builds, after the other distributions. A
release whose macOS job failed or found no runner is published without that
wheel. To add it later, once a runner is available, run
`gh workflow run release.yml --ref main -f tag=vMAJOR.MINOR.PATCH -f macos-wheel-only=true`,
which builds the macOS wheel of the tagged commit and adds it to the release on
PyPI and GitHub.

### Caching probe measurements

A probe pays for a language runtime rather than for the container.
Loading Turing into a fresh Julia session costs seconds, while the
container itself starts in a fraction of one, and many cells measure
the same density and then assert different things about it. Point
`QUIVERS_PROBE_CACHE` at a directory to memoise those measurements:

```bash
QUIVERS_PROBE_CACHE=.probe-cache python -m pytest tests/ -m "not slow and probe"
```

The key covers the image ID, the emitted source, the points, the shape
and dtype tables, and the probe script together with its reshape
helpers, all hashed by content. Keying on the image ID rather than the
tag is what makes a rebuilt image miss instead of answering from
before it changed.

Caching is off unless the variable is set. A memoised measurement is
only as sound as its key, so a run that gates a release executes every
container for real. With `QUIVERS_PROBE_CACHE_RECORD=1` the directory is
only written: a run on `main` stores what it measured, and a pull request
may reuse it.

## Project Structure

```
quivers/
├── docs/                          # Documentation
│   ├── api/                       # API reference
│   ├── developer/                 # Developer documentation
│   ├── getting-started/           # User guides
│   ├── guides/                    # Long-form guides
│   └── tutorials/                 # Tutorials
├── grammars/qvr/                  # Authoritative QVR grammar and editor queries
├── src/quivers/                   # Main package
│   ├── __init__.py
│   ├── analysis/                  # Static program and plate analysis
│   ├── arrows/                    # Hughes-style arrow hierarchy
│   ├── categorical/               # Categorical algebra
│   ├── continuous/                # Continuous distributions (more than 40 families)
│   ├── core/                      # Core types and utilities
│   ├── data/                      # Data-frame schemas and encoders
│   ├── diagnostics/               # ArviZ-compatible diagnostics
│   ├── dsl/                       # QVR DSL (grammar walker, compiler, emitter)
│   ├── effects/                   # Algebraic effect handlers
│   ├── enriched/                  # Enriched categories
│   ├── formulas/                  # Formula parsing and model construction
│   ├── inference/                 # Variational inference
│   ├── kernel/                    # Jupyter kernel
│   ├── lsp/                       # Language Server Protocol implementation
│   ├── monadic/                   # Monadic programs (draw, observe, return)
│   ├── qiec/                      # Typed indexed-effect core and evaluator
│   ├── stochastic/                # Stochastic morphisms
│   ├── structural/                # Structural encoders, decoders, and losses
│   └── transpile/                 # Cross-language PPL emitters
├── tests/                         # Test suite (mirrors src structure)
├── pyproject.toml                 # Package metadata
└── mkdocs.yml                     # Documentation config
```

## Code Style Conventions

### Type Hints

Include type hints in all function signatures. Use modern Python 3.14+ syntax:

- Use `dict[K, V]` not `Dict[K, V]`
- Use `list[T]` not `List[T]`
- Use `X | None` not `Optional[X]`
- Use `tuple[T, ...]` for variable-length tuples

```python
def process_data(values: list[float], multiplier: float = 1.0) -> dict[str, float]:
    """Process numeric data."""
    return {str(i): v * multiplier for i, v in enumerate(values)}
```

Do not use type hints in function bodies or variable assignments unless necessary for clarity in complex code sections.

### Docstrings

Use numpy-style docstrings for all public modules, classes, and functions:

```python
def calculate_entropy(probabilities: list[float]) -> float:
    """Calculate Shannon entropy of a probability distribution.

    Parameters
    ----------
    probabilities : list[float]
        Probabilities that sum to 1.0.

    Returns
    -------
    float
        Shannon entropy in nats.

    Raises
    ------
    ValueError
        If probabilities do not sum to approximately 1.0.

    Examples
    --------
    >>> entropy([0.5, 0.5])
    0.6931471805599453
    """
```

### Comments

Use lowercase inline comments to clarify non-obvious logic:

```python
# compute sufficient statistics for exponential family
sufficient_stats = compute_stats(data)

# handle edge case where prior is uniform
if prior_strength == 0:
    posterior = likelihood
```

Avoid stating the obvious. Comments should explain "why," not "what."

### Python Version and Modern Features

Maintain compatibility with Python 3.14 and later. Use modern features:

- Type union syntax: `X | None` instead of `Union[X, None]`
- Positional-only parameters: `def func(a, /, b)`

### Exports

What a module exports, and where users import it from, follows the
[export policy](docs/developer/public-api.md): every public module declares `__all__`, each
package re-exports its modules' public names, public signatures name
only public types, and every public name renders in the API reference.
`tests/test_public_api.py` and `tools/check_api_reference.py` enforce it.

### Record types

Use `dx.Model` for AST nodes and for validated value records in Quivers,
including public options, checked plans, and tool diagnostics. Define
cross-field checks with `@dx.model_validator()` and update immutable values
with `with_`. When a record contributes to a persisted identity, project it
to the existing wire schema before hashing it.

Use standard-library dataclasses for records in code that must run without
Didactic. The standalone publication verifier is one such boundary. Its
request, run-reference, and projection types travel with an exported Quarto
document and share the same wire schema with the in-process tools.

### Opaque didactic fields

didactic's `Model.__eq__` and `Model.__hash__` read only a model's
encoded storage, which an opaque field (`dx.field(opaque=True)`) does
not enter, so a plain `dx.Model` treats values that differ in an opaque
field as equal, and its pickle hooks drop the field. Prefer a typed
field whenever didactic can encode the type (`dict[str, str]`,
`dict[str, tuple[int, ...]]`, nested models). When a field must stay
opaque, the model subclasses `quivers._values.ValueModel` and the field
declares how it enters equality, hashing, copying, and pickling:

- `extras=OPAQUE_BY_VALUE` for data: compared by content (arrays
  exactly by dtype, shape, and bytes; mappings by key set; tuples
  elementwise), and frozen at construction (arrays become read-only
  copies, mappings read-only proxies);
- `extras=OPAQUE_BY_IDENTITY` for live runtime objects (tensors,
  modules, callables, AST nodes, dataframes): compared by object
  identity.

State the policy in the class docstring. `tests/test_opaque_field_policies.py`
fails on any opaque field without a declared policy and on any model
with an opaque field that is not a `ValueModel`.

## The DSL Pipeline

The QVR DSL processes `.qvr` files through these stages:

### 1. Grammar and parsing (`grammars/qvr/`, `dsl/parser/`)

There is no hand-written lexer or recursive-descent parser. The
grammar is a [tree-sitter](https://tree-sitter.github.io/) grammar
(`grammars/qvr/grammar.js`). Platform wheels include a native parser bound to
the generated source by an integrity manifest; editable checkouts compile that
source into a content-addressed development cache. The resulting parser is
registered directly with panproto's `AstParserRegistry`. Parsing a `.qvr`
source yields a panproto schema
(the parse tree as vertices, edges, and field constraints), and the
walkers in `src/quivers/dsl/parser/` turn that schema into AST nodes.
The walker rejects any `ERROR` or missing node, so a malformed source
fails loudly with a line and column rather than parsing to a silently
different tree.

Editing the grammar means editing `grammar.js`, regenerating with
`tree-sitter generate`, updating the package mirrors and editor queries, and
recording the new schema and immutable parser source in `grammars/qvr/vcs/`.
The `qvr migrate` chain carries `.qvr` sources across grammar releases.

### 2. AST nodes (`dsl/ast_nodes/`)

Each grammar production maps to a [didactic](https://github.com/panproto/didactic)
model, not a dataclass. Statement variants live under a `dx.TaggedUnion`
keyed on `kind`; leaf records are `dx.Model` subclasses:

```python
class ProgramDecl(Statement):
    name: str
    params: tuple[str, ...] | None = None
    type_params: tuple[ProgramParam, ...] | None = None
    binders: tuple[QiecBinder, ...] = ()
    value_parameters: tuple[QiecValueParameter, ...] = ()
    domain: ObjectExpr
    codomain: ObjectExpr
    options: tuple[OptionEntry, ...] = ()
    draws: tuple[ProgramStep, ...] = ()
    return_vars: tuple[str, ...] = ()
    return_labels: tuple[str, ...] | None = None
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["program_decl"] = "program_decl"
```

`binders` holds the shared static telescope, and `value_parameters` holds
typed runtime inputs. `type_params` retains program-specific object and
morphism specialization metadata plus scalar partial-application metadata.
Bare names in `params` identify domain projections. Runtime input annotations
perform no draw or score; their types are checked independently of those effects.

### 3. Compilation (`dsl/compiler/`)

The compiler walks the AST and builds executable programs:

- Resolves object and morphism references against the module's declarations.
- Reads each declaration's option block against a closed key set, reporting an unknown key with a did-you-mean suggestion.
- Expands surface program steps (`sample`, `observe`, `marginalize`, `let`, `score`) into the internal bind IR.
- Emits a [`Program`][quivers.program.Program] whose morphism is a Kleisli arrow in the (discrete or continuous) Giry monad.

## Adding a New Distribution Family

Most independent families use the single registry in
`src/quivers/continuous/family_spec.py`. If PyTorch already provides
the distribution, add an `_make_family(...)` call in
`src/quivers/continuous/families.py` with the parameter names and
bijectors that map unconstrained parameters onto their supports.
That call creates the `Conditional*` class and registers both inline
DSL paths.

<!-- python: skip -->
```python
ConditionalMyFamily = _make_family(
    "ConditionalMyFamily",
    MyTorchDistribution,
    [("loc", "id"), ("scale", "softplus")],
    "Conditional MyFamily(loc(x), scale(x)).",
)
```

Families with vector or matrix events, custom constructors, or
nonstandard sampling behavior need a hand-written
`ContinuousMorphism` plus a `FamilySpec` whose override fields point
to that implementation. An entirely new underlying distribution may
also require a `torch.distributions.Distribution` implementation.

Add registry, fixed-inline, mixed-inline, conditional sampling, and
`log_prob` coverage. `tests/test_family_registry.py` contains the
shared registry checks; specialized behavior belongs under
`tests/continuous/`. Document the family in
`docs/guides/continuous-families.md` and
`docs/api/continuous/families.md`.

## Testing Philosophy

- Write tests for all public APIs
- Test both happy paths and edge cases
- Use pytest fixtures for common setup
- Organize tests to mirror the source tree structure
- Aim for clear, descriptive test names: `test_<function>_<condition>_<expected>`

## Git Workflow

1. Create a feature branch: `git checkout -b feature/description`
2. Make focused commits with clear messages
3. Push to your fork and open a pull request
4. Ensure all tests pass before requesting review
5. Respond to feedback and update as needed

## Questions and Issues

Open an issue on the [GitHub repository](https://github.com/quivers-dev/quivers) for bugs, feature requests, or questions.
