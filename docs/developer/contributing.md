# Contributing to Quivers

Check a syntax change with the parser and compiler tests. For distributions and
inference, compare numerical scores and
[posterior behavior](../tutorials/qvr/08-diagnostics-and-comparison.md#convergence-diagnostics).
For transpilation, test the emitted syntax and evaluate the emitted and source
[log joint densities](../tutorials/python/05-variational-inference.md#tracing-the-model)
at the same points. The [architecture overview](../getting-started/architecture.md)
identifies the packages responsible for each stage.

## Record types

Quivers uses `dx.Model` for checked and serializable records, including
learning plans and editor diagnostics. The standalone publication verifier
uses standard-library dataclasses for its portable evidence protocol. The
[contributor guide](https://github.com/quivers-dev/quivers/blob/main/CONTRIBUTING.md#record-types)
describes validation and wire compatibility at this boundary.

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

This installs the package in editable mode with its development dependencies.

### Running Tests

Run the full test suite:

```bash
python -m pytest tests/ -x
```

The `-x` flag stops at the first failure. Other common options:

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

The `probe` marker is applied by module, from the registry in `tests/transpile/conftest.py`. A
module that calls `run_probe` without appearing in that registry fails
`test_probe_marker_registry.py`, so a new probe module cannot land in the fast tier by omission.

Probe cells need Docker. The session fixture starts the daemon and builds any missing images, so
the requested checks run rather than being skipped. Setting `QUIVERS_SKIP_DOCKER=1` turns this
off, which suits a run of `-m "not slow and not probe"` only.

### Running tests in parallel

Both tiers can run in parallel. Each probe call gets its own scratch directory, containers are
anonymous, and a file lock serializes the image build across workers.

```bash
python -m pytest tests/ -m "not slow and not probe" -n auto --dist loadfile
python -m pytest tests/ -m "not slow and probe" -n auto
```

Use `--dist loadfile` for the fast tier. Each of its tests takes far less time than handing it
to a worker costs, so whole files are distributed rather than single tests.

Set `OMP_NUM_THREADS=1` with either: the tensors of the suite are small, and several workers with
several threads each slow one another down.

### Performance parity

Tests marked `perf` time a QVR program against the same computation written
directly in PyTorch or SciPy, as a competent user writes it (vectorized calls,
`torch.distributions` with `validate_args=False`, a hand-written loop only
where the recursion has no closed form). They are in `tests/benchmarks/parity/`, one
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
[`quivers.dsl.loads`][quivers.dsl.loads] in a module-scoped fixture, builds its inputs from a fixed seed,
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

[`.config/verification.toml`](https://github.com/quivers-dev/quivers/blob/main/.config/verification.toml)
declares it, and `tools/verification.py` derives every CI job from it. Ordinary tests run on every
change. The slow tests, the probes, the performance parity cases, and the documentation blocks form
gates, and a gate runs on a
change that can affect it: one that touches a module its tests can import, a file it declares, or a
file that nothing accounts for. A push to `main` runs every gate, and a release publishes only a
commit on which that run passed. After a run, the `Suite coverage` job checks that every collected
test ran once in the job that owns it. To run one job locally, or to check the declaration:

```bash
python tools/verification.py run "library 1/10"
python tools/verification.py check
```

`CONTRIBUTING.md` describes how durations are recorded and how a release commit is certified.

### Caching probe measurements

Loading Turing into a fresh Julia session costs seconds, while the container
starts in a fraction of one. Several cells measure the same density before
checking different properties of it. Point `QUIVERS_PROBE_CACHE` at a directory
to memoize those measurements and avoid repeating the runtime startup:

```bash
QUIVERS_PROBE_CACHE=.probe-cache python -m pytest tests/ -m "not slow and probe"
```

The key covers the image ID, the emitted source, the points, the shape
and dtype tables, and the probe script together with its reshape
helpers, all hashed by content. Rebuilding an image changes its ID and
invalidates the cached result even when its tag stays the same.

Caching is off unless the variable is set. A cached measurement is only as sound as its key, so
a run that gates a release should execute every container.

## Project Structure

```
quivers/
├── docs/                          # Site sources for mkdocs
│   ├── api/                       # API reference (mkdocstrings directives)
│   ├── developer/                 # Contributor notes
│   ├── examples/                  # Example gallery
│   ├── getting-started/           # Installation, quickstart, concepts
│   ├── guides/                    # Guides by feature area
│   ├── hooks/                     # mkdocs hooks (bibliography, changelog mirror, lexer)
│   ├── reference/qvr/             # QVR language reference
│   ├── semantics/                 # Denotational semantics of QVR
│   ├── tutorials/                 # Python and QVR tutorials
│   └── references.bib             # Bibliography
├── editors/                       # Editor extensions (VS Code, Zed)
├── grammars/qvr/                  # Tree-sitter grammar for QVR
│   ├── grammar.js                 # Handwritten grammar definition
│   ├── src/                       # Generated grammar.json, parser.c, node-types.json
│   ├── test/corpus/               # Tree-sitter fixtures
│   ├── queries/                   # Editor highlight queries
│   └── vcs/                       # panproto schema history of the grammar
├── src/quivers/                   # Main package
│   ├── analysis/                  # Static analysis of chains and plates
│   ├── arrows/                    # Arrow type classes
│   ├── categorical/               # Functors, natural transformations, monoidal structure
│   ├── cli/                       # qvr command line: check, run, transpile, migrate, REPL
│   ├── continuous/                # Continuous families, programs (MonadicProgram), scans
│   ├── core/                      # Objects, morphisms, Algebra and composition rules
│   ├── data/                      # Data-frame schemas and encoders
│   ├── diagnostics/               # Convergence, calibration, comparison (ArviZ I/O)
│   ├── dsl/                       # QVR front end
│   │   ├── parser/                # Parse tree to AST
│   │   ├── ast_nodes/             # didactic Model AST nodes
│   │   ├── compiler/              # AST to Program, with resolution and call lowering
│   │   ├── qiec_lowering.py       # Elaboration and checking into QIEC
│   │   ├── emit.py                # AST to QVR source printer
│   │   ├── program_theory.py      # QVR_PROGRAM_PROTOCOL and schema extraction
│   │   └── pygments_lexer.py      # Pygments lexer for highlighting
│   ├── effects/                   # Effect handlers for probabilistic programs
│   ├── enriched/                  # Ends, Kan extensions, profunctors, optics
│   ├── formulas/                  # Regression formulas compiled to QVR
│   ├── inference/                 # SVI, guides, MCMC, SMC, DAIS, lifts, posterior predictive
│   ├── kernel/                    # Jupyter kernel
│   ├── lsp/                       # Language server
│   ├── monadic/                   # Monad and comonad type classes, algebras, distributive laws
│   ├── qiec/                      # QIEC data model, checker, serialization, reference machine
│   ├── stochastic/                # Finite stochastic morphisms, semirings, weighted deduction
│   ├── structural/                # Encoders, decoders, and losses over term signatures
│   ├── transpile/                 # Lowering and renderers for target PPLs
│   └── program.py                 # Program, the compiled module container
├── tests/                         # Test suite; subdirectories for dsl, qiec, transpile, and others
├── tools/                         # API reference, docstring, and release checks
├── scripts/                       # Rendered math check for the built site
├── pyproject.toml                 # Package metadata and pytest configuration
└── mkdocs.yml                     # Site configuration
```

## Code Style Conventions

### Type Hints

Every function signature carries type hints, written in the syntax of Python 3.14:

- `dict[K, V]`, not `Dict[K, V]`
- `list[T]`, not `List[T]`
- `X | None`, not `Optional[X]` or `Union[X, None]`
- `tuple[T, ...]` for tuples of any length

```python
def process_data(values: list[float], multiplier: float = 1.0) -> dict[str, float]:
    """Process numeric data."""
    return {str(i): v * multiplier for i, v in enumerate(values)}
```

Annotate local variables only where the type is not evident from the code.

### Docstrings

Public modules, classes, and functions have numpy-style docstrings with `Parameters`, `Returns`,
and `Raises` sections:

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

Inline comments are lowercase and explain why the code does something, not what it does:

```python
# compute sufficient statistics for exponential family
sufficient_stats = compute_stats(data)

# handle edge case where prior is uniform
if prior_strength == 0:
    posterior = likelihood
```

### Python Version and Language Features

The package targets Python 3.14 and later. Code uses union syntax (`X | None`), positional-only
parameters (`def func(a, /, b)`), and `Literal[...]` discriminators for `dx.TaggedUnion` variants.

### Value types are didactic Models

[didactic](https://github.com/panproto/didactic) is the library whose `Model` types hold the
data values of quivers. Values with named fields (AST nodes, `FinSet`, `ProductSet`, `CoproductSet`,
the `ContinuousSpace` and `Category` variants, `RuleSystem`) subclass `didactic.api.Model`.
Recursive sums are `dx.TaggedUnion` roots discriminated by a `kind: Literal[...]` field.
`dx.field(..., converter=...)` normalizes a field (for instance, flattening nested `ProductSet`
components), `@dx.derived` declares a computed field, and `__axioms__` states invariants across
fields.

Models that hold tensors, callables, or mutable runtime state declare those fields
with `dx.field(opaque=True)` and an explicit equality policy. Live runtime objects
compare by identity. Recursive immutable children compare by value. Constructors
and `with_` validate field updates while preserving tensor references and gradients.

### Exports

What a module exports, and where it is imported from, follows the [export policy](public-api.md).
Every public module declares `__all__`, each package re-exports its modules' public names, public
signatures name only public types, and every public name renders in the API reference.
`tests/test_public_api.py` and `tools/check_api_reference.py` enforce the policy.

## The DSL Pipeline

`quivers.dsl.load(path)` and `quivers.dsl.loads(source)` take a `.qvr` file through four stages.
Parsing builds an abstract syntax tree (AST). Resolution determines what each name and object
expression refers to. Elaboration rewrites every executable declaration into explicit terms of the
[Quivers Indexed Effect Core](qiec.md) (QIEC), the typed core language, and checks their types
and effects. Compilation builds the PyTorch objects that run the model.

For instance, `observe y <- Normal(loc=mu, scale=sigma)` specifies a distribution and an observation. Its QIEC
term evaluates the density at `y` and asks the `score` instance to add the log weight. The
[reference machine](qiec.md#reference-evaluator) (the library's interpreter for QIEC), the
[compiled runtime](../guides/dsl-overview.md#compilation-pipeline) (its PyTorch implementation),
and the transpilers all read that one operation.

### 1. Parsing

`quivers.dsl.parser.parse(source)` and `parse_file(path)` register the generated QVR grammar and
its native parser with the `AstParserRegistry` of [panproto](https://github.com/panproto/panproto),
which drives [tree-sitter](https://tree-sitter.github.io/). Platform wheels load the verified
native parser directly. An editable checkout may compile a development parser, cached under a
hash of its source. The parser walker then converts the parse tree into a tree of `dx.Model` AST
nodes. Lexical and syntactic errors both raise `ParseError`.

Each syntax construct is a `dx.Model`, and recursive sums (`ObjectExpr`, `Expr`, `LetExprNode`,
`ProgramStep`, `Statement`) are `dx.TaggedUnion` roots:

<!-- python: skip -->
```python
from typing import Literal
from quivers.dsl.ast_nodes import ObjectExpr, OptionEntry, ProgramParam, ProgramStep, Statement
from quivers.dsl.ast_nodes.qiec import QiecBinder, QiecValueParameter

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

`type_params` holds program-specific static object and morphism metadata,
plus runtime scalar metadata used for named partial application;
`binders` holds the shared QIEC static telescope; and `value_parameters` holds
typed runtime inputs. Bare domain names remain in `params`. Header annotations
thus share the core's checked parameter representation, without adding a new
kind of executable body step.

### 2. Resolution

`quivers.dsl.compiler.resolution._ResolutionMixin` resolves an `ObjectExpr` to either a discrete
`SetObject` or a `ContinuousSpace`. `_resolve_any_space` performs the shared dispatch, and the
narrower helpers reject a result of the wrong kind.

### 3. Elaboration and checking

`quivers.dsl.qiec_lowering.lower_qvr_to_qiec(module)` produces the checked `QiecModule`:

1. it expands the weights of networks declared with `weights=latent` into explicit draws;
2. it projects the module's indexed declarations through didactic's GADT API, and didactic's
   `lower_checked` checks that projection against its first-order theory;
3. it elaborates every executable declaration, programs included, into QIEC terms;
4. it checks the lowered module again with the QIEC checker.

A rejected module raises `QiecDiagnosticError` with a stable code and a source position. A program
whose elaboration is not defined raises the code `qiec-program-gap`. The compiler then lowers the
module without its programs and records the gap on the module. The [QIEC developer note](qiec.md)
describes what each declaration elaborates to.

A refusal writes a name as the source at the refused line would write it: bare where the item is
declared, imported or opened there, and otherwise through the shortest path that scope has to its
module (an import's alias or path, a module binding, or a module parameter). A refusal in a
functor's body that arises only at one application ends with that application, as in
`(in the instance Linking(Odd))`. A new message gets this from the pieces it is built of: state it
as a `phrase` and mention each name, type, row and effect instance through `mention_name`,
`mention_static`, `mention_type`, `mention_row` or `mention_entry`, and never format a stored name
such as `main.M:item` or an instance's identifier into the text. The module system's own diagnostics write a module through `written_module_at`. The reporters
spell the mentions with the scopes elaboration records (`Module.spellings`).

### 4. Compilation

`quivers.dsl.compiler.Compiler(ast).compile()` compiles each statement in order. It resolves
object expressions, checks that domains and codomains agree, lowers a program's calls of
computations into compiled steps, and builds the morphism graph. It then wraps the exported
morphism in a `quivers.Program` and attaches the checked QIEC module from stage 3 as
`program.qiec`. A program whose calls the compiler cannot turn into steps compiles to a
`CheckedProgram`, which runs on the reference machine.

### Schema extraction

`quivers.dsl.program_theory.extract_program_schema(compiler)` walks the resolved environment and
emits a `panproto.Schema` over `QVR_PROGRAM_PROTOCOL`. `diff_program_schemas` then compares two
programs, and panproto can generate migration lenses between them. The protocol's name identifies the
form of the schemas. A change to that form, such as a new vertex kind or edge label, takes a new name,
and `tests/test_program_theory.py` pins the form of each name.

## Adding a New Distribution Family

Most families with independent coordinates use the single registry in
`src/quivers/continuous/family_spec.py`. If PyTorch already provides the distribution, add an
`_make_family(...)` call in `src/quivers/continuous/families.py` with the parameter names and the
bijectors that map unconstrained parameters onto their supports. That call creates the
`Conditional*` class and registers both inline forms in the DSL.

<!-- python: skip -->
```python
ConditionalMyFamily = _make_family(
    "ConditionalMyFamily",
    MyTorchDistribution,
    [("loc", "id"), ("scale", "softplus")],
    "Conditional MyFamily(loc(x), scale(x)).",
)
```

A family with vector or matrix events, a custom constructor, or nonstandard sampling needs a
hand-written `ContinuousMorphism` and a `FamilySpec` whose override fields point to it. An
entirely new distribution may also need a `torch.distributions.Distribution` implementation.

Test the registry entry, the fixed and mixed inline forms, conditional sampling, and `log_prob`.
`tests/test_family_registry.py` holds the shared registry checks, and behavior specific to one
family belongs under `tests/continuous/`. Document the family in
`docs/guides/continuous-families.md` and `docs/api/continuous/families.md`.

## Checks a change must pass

Continuous integration runs the following on every pull request, and each can be run locally:

| Check | Command |
|---|---|
| Lint and formatting | `ruff check src/ tests/` and `ruff format --check src/ tests/` |
| Docstring sections in `quivers.qiec` | `python tools/docstring_audit.py --check src/quivers/qiec` |
| Types | `pyright src/quivers` |
| Site build | `mkdocs build --strict` |
| Package browser | Run the browser checks below after building the site |
| API reference coverage | `python tools/check_api_reference.py site` |
| Rendered math | `python scripts/check_rendered_math.py site` |
| Tests | the tiers above |

The package browser loads the catalog first. When someone opens a
QVR listing or a module graph, a worker runs the same tree-sitter parser
as the documentation lexer. The browser build exports the lexer's token
rules and compiles the checked-in parser to WebAssembly.

For a local preview, start in the repository root with the documentation
environment active, Node.js 22 or later, npm, Chrome, and the tree-sitter
CLI (0.26.7) on your path. The first WebAssembly build downloads the
WASI SDK if it is missing from the tree-sitter cache.

```sh
mkdocs build --strict
cd tools/package-index
npm ci --ignore-scripts --no-audit --no-fund
npm test
npm run build
npm run test:browser
cd ../..
python -m http.server --directory site --bind 127.0.0.1
```

Open `http://127.0.0.1:8000/packages/` to browse public records. The
browser tests intercept those requests and use local records instead.
Rebuild the JavaScript after each clean site build.

The docstring audit reports the number of Python files examined separately
from files with findings. Missing paths and an empty `--check` scope fail
rather than reporting an unaudited success.

Probe selection compares the exact base and head commit trees from the
Actions event. Missing commits are fetched individually at depth one;
selection does not call GitHub's pull-request-files or generated-diff API.
Markdown-only changes and unchanged trees skip probes. Every other changed
path, including a deleted source file or either side of a rename, enables
them. Filenames are read with NUL delimiters, and manual runs always enable
probes. A failed fetch or diff fails detection rather than skipping tests.

Wheel CI on Linux and Windows, and the release build of every platform wheel, macOS included,
also install the built artifact and run
`python tools/release_wheel_smoke.py <checkout-path>` with the source checkout
excluded from `PYTHONPATH`. This check disables parser compiler fallbacks and
exercises the installed native/reference runtimes, dependent input binding,
exact integer literals, normalized count scores and gradients, and count
representation limits. It also checks every bundled migration parser.

`tests/test_doc_blocks.py` compiles every Markdown document under `docs/` and `README.md` as the
modules it contains ([`document_units`][quivers.literate.documents.document_units]), checks the
prose references and woven results of every literate `.qvr.md` page, and runs every Python block
under `docs/tutorials/`. Outside tutorials, `<!-- python: run -->`
opts a Python block into execution, including API pages, guides, and `README.md`.
Blocks in the same file share an execution namespace in document order. An HTML
comment on the line before a fence chooses the mode:
`<!-- compile: cumulative -->` joins it to the document's module of cumulative blocks (every
unmarked block of a `.qvr.md` page is part of that module), an unmarked block of an ordinary page
is a module of its own, `<!-- compile: qiec -->` lowers a block through QIEC as well,
`<!-- compile: file PATH -->` makes it a file of the document's package,
`<!-- compile: refused "TEXT" -->` requires the compiler to refuse it with that text, and
`<!-- python: skip -->` excludes a Python block. A QVR block that cannot be any of these is
marked `<!-- compile: false, because REASON -->`, and the gate refuses the marker without a
reason. The ```` ```qvr example ```` fences of a `.qvr.md` page run as its tests. A diagnostic
reports the document's line. A change to a documented behavior thus changes its documentation in
the same commit.

## Commits and pull requests

Commit messages follow the conventional form `type(scope): summary`. The type is one of `feat`,
`fix`, `refactor`, `docs`, `test`, `chore`, `perf`, `build`, or `ci`, and the scope is the name of a module
or package (`inference`, `continuous`, `transpile`, `dsl`). Work on a branch and open a pull
request against `main`.

Keep feature commits separate from the version and changelog preparation commit.
Prepare those commits in that order, then open the pull request using the
repository template, with concrete examples and validation results. Merge only
after the required checks pass. A release tag follows the merge and successful
main-branch CI; opening or updating a feature pull request does not authorize a
tag or release. Root and developer changelogs must remain byte-identical.

Grammar changes prepare their untagged HEAD snapshots during development.
Use `python grammars/qvr/vcs/build_schemas.py --revision HEAD` to append the
current schema without rebuilding tagged history. Historical schema identities
and `SCHEMA_COMMITS` entries are immutable; a feature branch must not reset them.
[Changing the QVR language](language-changes.md) gives the whole procedure for a
language change, and the
[migration guide](../guides/migration.md#maintaining-the-migration-chain) describes the
migration chain it extends.

## Questions and Issues

Bugs, feature requests, and questions go to the
[issue tracker](https://github.com/quivers-dev/quivers/issues).
