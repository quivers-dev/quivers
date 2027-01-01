# Tests, properties, and examples

Use a `test` to check one claim, a `property` to quantify over its variables, or an
`example` to check the result of a documented use. `qvr test` runs them on the
[reference machine](../../developer/qiec.md#reference-evaluator). Its default arithmetic is
exact over the rationals, so state an exact expected value.

Tests are not part of the code they check. The parser keeps them apart from the module's
declarations, the compiler never sees them, and the content hash of the code
([`code_digest`][quivers.testing.cache.code_digest]) is the same with or without them. Each test
has a content hash of its own ([`declaration_digest`][quivers.testing.cache.declaration_digest]),
and `qvr test` reruns a test only when its hash, the code's hash, or its options change.

A test, a property, or an example is declared at the top level of a file, where `qvr test` runs it,
or in the body of a [module with parameters](signatures-and-functors.md), where it runs once for
each application ([below](#tests-of-a-functor)). One declared in the body of a signature or of a
module without parameters is refused with its location, since it would never run.

## Tests

A `test` has a title, optional options, and a body of steps:

```qvr
define posterior(prior : Real, hit : Real, false_alarm : Real) : Real !{} =
    let joint = prior * hit
    return joint / (joint + (1.0 - prior) * false_alarm)

test "one positive observation halves a quarter prior's odds against" =
    let p = posterior(prior=1/4, hit=3/5, false_alarm=1/5)
    expect p == 1/2 exactly
    expect p > 1/3
```

`let NAME = TERM` binds a value for the rest of the body. `expect TERM` asserts that the term is
true. When the term is a comparison, the report states both sides, so a failure reads
`line 9: 1/2 == (exactly) 1/3 does not hold`. The body stops at the first expectation that fails.

A term is a [pure expression](types-and-indexed-families.md#pure-expressions), evaluated by the
test runner:

| Term | Value |
| --- | --- |
| `3`, `-2` | an integer |
| `0.25`, `1e-3` | the rational the decimal spells: `0.25` is one quarter |
| `+`, `-`, `*` | exact arithmetic; integers stay integers |
| `/`, `%` | exact division (`1/4` is one quarter) and integer remainder |
| `==`, `!=`, `<`, `<=`, `>`, `>=`, `&&`, `||`, `not` | comparisons and truth values |
| `(a, b)`, `[a, b]` | a tuple, or the entries of a tensor |
| `xs[i]`, `xs[i, j]` | an entry of a tuple or tensor, one integer index per axis |
| `name` | a `let` binding or a property's variable, else a constructor without fields |
| `f(args)` | a run of the computation or program `f`, or the constructor `f` applied to its fields |
| `f[S, ...](args)` | the same, with `f`'s static binders instantiated in order: a computation's or program's, or for a constructor its family's parameters and then its own binders |
| `r.field`, `sum(xs)`, any other pure form | the value a definition body gives it: the module's checker types it and the reference machine runs it in the test's number domain |

A form the table does not list, such as a record projection `r.left` or `r.inner.left`, or a builtin call `sum(q)`, is read as a definition body reads it. The module's checker types it, reading each name in scope at the type its binding states, and the reference machine runs it in the test's number domain, so `sum` over exact rationals is exact. A property's variable has its declared type. A `let` bound to a call of a computation has that computation's result type, a data value has its family's type, and a literal, a list or a tuple of typed parts has the type it writes. A wrong field or a wrong arity is refused with the checker's own message. An entry `xs[i]` has the type of the entries of `xs`. A form that reads a name whose binding states no type, such as the list `[1, true]` of two types, is refused as not supported in a property, and the message reports the form.

A call runs the named computation of the module on the reference machine. Arguments are positional
or named by the parameter (`prior=1/4`); a named argument whose name is a static binder of the
computation instantiates it (`length(A=Int, xs=...)`). Static arguments may instead be given in brackets, in the order of the binders, as in the module's code (`length[Int](xs)`). A constructor's static binders, its family's parameters and then its own, are solved by the checker: from the type the value is passed at, from its arguments, and from any given in brackets, so neither `Just(5)` nor `Just[Int](5)` needs a type from its context and `Read(t)` of a constructor `Read[a : Ty] : Term -> Reading(a)` is built at the index its parameter fixes. Each argument is checked against the type of
the parameter it is passed to, which is how an integer literal becomes a `Real` and how a
constructor of a family with parameters gets its type. A constructor applied to fields builds a
value of its family, so `Push(true, Empty)` is a value a test can pass to a computation. The
module's checker reads the application as it reads one in a definition, so `Push(3, Empty)` is
refused at `3` with the code and message a definition gets, and so are a literal outside a data
sort's vocabulary and a text an alphabet reads in two ways. A variable or a run's result keeps its
type there: an `Int` is no `Real`. Only arithmetic written in the test is read at the type of its
field, since the test computes it exactly: `1/2` is a `Real`, and `4/2` is a `Real` or an `Int`. A run's result is read as a
number, a tensor, a string, a tuple, a data value, a record, or a variant. A record compares field by
field, and a variant by its alternative and the value it carries. A tensor compares with a tensor, so a program whose result is a `Real 1` value, a tensor of one entry as a `Real 1` input is, is compared as `[0.5]` or read as `x[0]`; comparing a tensor with a number makes the test an error that names both. A run that returns a function makes the test an error, because a test has no way to compare
two functions. A
computation over [any deduction extending a signature](composable-deductions.md) takes its
deduction first, as it does in a declaration: `is_sentence(Grammar, Grammar.span(0, 2, Grammar.S))`
runs the instance of `is_sentence` at the deduction `Grammar`, and a deduction that does not extend
the parameter's signature is refused before any test runs.

## Tests of a functor

A law that every instance of a signature should satisfy is written once, in a module over the
signature, and tested at each module it is applied to:

<!-- compile: standalone -->
```qvr
signature Entails
    family Formula : Type
    define entails(g : Formula, a : Formula) : Bool !{}

module Laws(E : Entails)
    property "reflexivity" [cases=20, seed=1, size=3] forall (a : E.Formula) =
        expect E.entails(a, a)

family Letter : Type
    constructor P : Letter
    constructor Q : Letter

module Equal : Entails
    export family Formula : Type = Letter
    export define entails(g : Formula, a : Formula) : Bool !{} =
        return g == a

module EqualLaws = Laws(Equal)
```

`qvr test` reports `EqualLaws: reflexivity`, at the line of the property, in the file that declares
it. The property's variable ranges over the values of `Letter`, here both of them. The names in a
test and the types of a property's variables are checked against the parameters' signatures whether
or not the module is applied; its expectations are evaluated at each application only.

Each application that the tested file declares gives its own results, including one inside a module
the file declares or applies, which is named by its path, as in `Suite.Laws: reflexivity`. An
application is the module and its arguments, so a second name for the same application repeats
nothing. The applications an imported file declares are tested by `qvr test` on that file. When an
application gives a property's variable a type with no generated values, such as a function type,
`qvr test` refuses the application and reports the type. A module that no file applies runs none of its
tests.

## Exact and floating tests

A test runs in one *number domain*. By default, the machine computes with exact rationals
and the two infinities. Thus a deduction over `std.semiring.Tropical` can use `exactly`.
The minimum of positive infinity and a finite cost is that cost. An indeterminate
operation, such as subtracting an infinity from itself, stops the test with an error. A result that
leaves the run as a float reports an infinity as the float infinity. `std.math.inf()` takes a
logarithm, so a test that calls it needs `[numbers=float64]`. An operation the rationals are closed under (the field operations, comparisons, rounding,
sums and products along axes, indexing) is computed exactly. Any other operation, such as `exp`,
`log`, `sqrt`, or `sigmoid`, stops the run with an error that names it, because its result is in
general irrational.

An equality between reals states which comparison it means:

| Form | Meaning |
| --- | --- |
| `expect a == b exactly` | `a` and `b` are the same extended rational |
| `expect a == b within t` | `a` and `b` differ by at most `t`; the test is floating (`float64`) |

An equality of reals that says neither is an error, and so is `exactly` in a floating test or
`within` in a test declared exact. The tolerance is written in the test and nowhere else: no
command-line option widens it.

```qvr
define posterior(prior : Real, hit : Real, false_alarm : Real) : Real !{} =
    let joint = prior * hit
    return joint / (joint + (1.0 - prior) * false_alarm)

test "the float computation agrees within rounding" =
    expect posterior(0.25, 0.6, 0.2) == 0.5 within 1e-12
```

A test that runs a `program`, or a computation that uses an operation outside the rationals,
declares floating numbers with `[numbers=float64]` (or `float32`). A test runs a program, or calls
a computation, as `qvr run` does. Every run draws with the test's `seed`: a `define` with the row
`!{random}` that draws is served from it, as a program's samples are, and each call starts the
generator afresh, so a seeded test is reproducible. No test-only program is needed to check a
sampler, so a module that tests its own sampler this way stays importable. Any other instance a
computation's row leaves to the caller has no handler around a test's call: a `define` with the
row `!{score}` is refused with `qiec-run-unhandled`, which reports the request, the instance, and the
row. Call it from a computation that handles the instance.

## Properties

A `property` quantifies its body over typed variables:

```qvr
define both(a : Bool, b : Bool) : Bool !{} =
    if a then
        return b
    else
        return false

define double(n : Int) : Int !{} =
    return n + n

define posterior(prior : Real, hit : Real, false_alarm : Real) : Real !{} =
    let joint = prior * hit
    return joint / (joint + (1.0 - prior) * false_alarm)

property "conjunction commutes" forall (x : Bool, y : Bool) =
    expect both(x, y) == both(y, x)

property "doubling makes even numbers" [cases=200, seed=7] forall (n : Int) =
    expect double(n) % 2 == 0

property "a posterior is a probability" forall (p : Real in [0, 1/3, 1/2, 1], h : Real in [1/10, 1]) =
    let q = posterior(p, h, 1/2)
    expect q >= 0 && q <= 1
```

The first property checks four assignments and the third checks eight. Whenever
every variable has finite support, the checker enumerates each assignment.
The support comes from an explicit `in [...]` list or a finite type such as
`Bool`, `Unit`, a product or a closed record of finite types, or a tensor with
finite elements and a literal shape. A closed family also qualifies if it has neither parameters
nor indices and its constructors are nonrecursive. If the assignment count
exceeds `limit`, the exhaustive check refuses to run.

Otherwise the property draws `cases` assignments from the seeded source, with sizes growing to
`size`, in the manner of QuickCheck [@claessen2000quickcheck]. A variable of a finite type is drawn
uniformly. `Int` ranges over `[-size, size]`, `Real` over rationals `p/q` with `|p| <= size²` and
`q <= size`, `String` over lowercase words of length at most `size`, and a recursive family over
values at most `size` constructors deep. A record is drawn and shrunk field by field. Every family has a generator built from its constructors
alone, so no generator is written by hand. A family whose module declares a computation
`F__arbitrary(size : Int) : F` draws its values by running it instead, which is the form a derived
`Arbitrary` instance takes.

A failing assignment is *shrunk*. The runner tries smaller candidates for one variable at a time
and keeps the first that still fails, until none does or `shrinks` candidates have been tried. An
integer shrinks toward zero, a rational toward smaller denominators and then toward zero, a string
by deletion, a listed value to the values listed before it, and a data value first to its subterms of
the same type and then field by field. The report gives the minimal counterexample:

```qvr
family Bits : Type
    constructor Empty : Bits
    constructor Push : Bool, Bits -> Bits

define size(xs : Bits) : Int !{} =
    case xs motive => Int
        Empty =>
            return 0
        Push(bit, rest) =>
            let tail <- size(rest)
            return 1 + tail

property "every word is short" [cases=60, seed=5] forall (xs : Bits) =
    expect size(xs) < 3
```

```text
FAIL  bits.qvr:13 property 'every word is short' [24 drawn cases]
      line 14: 3 < 3 does not hold
      xs = Push(false, Push(false, Push(false, Empty)))
      (shrunk in 1 step)
```

## Options

Every option is pinned in the declaration. `qvr test` has no flag that changes one.

| Option | Default | Meaning |
| --- | --- | --- |
| `numbers` | `exact`, or `float64` when an expectation says `within` | the number domain: `exact`, `float64`, or `float32` |
| `cases` | `100` | assignments a property draws when a variable is infinite |
| `seed` | `0` | the seed of those draws and of every program run |
| `size` | `20` | the largest size a drawn value has |
| `limit` | `10000` | the most assignments an exhaustive check enumerates |
| `fuel` | `1000000` | the step budget of each run |
| `shrinks` | `1000` | the most candidates shrinking tries |

## Examples

An `example` declaration has the same body as a test. It documents a use of the module, and its
expectations check what the use returns:

```qvr
define double(n : Int) : Int !{} =
    return n + n

example "doubling three" =
    expect double(3) == 6
```

An example can also be written in the doc comment of the declaration it documents. A doc line
`example "title":` opens it, and the doc lines indented under it are its body:

```qvr
#! The posterior probability of a hypothesis after one observation.
#! example "a quarter prior":
#!     expect posterior(1/4, 3/5, 1/5) == 1/2 exactly
define posterior(prior : Real, hit : Real, false_alarm : Real) : Real !{} =
    let joint = prior * hit
    return joint / (joint + (1.0 - prior) * false_alarm)
```

An option block written before the colon, `example "title" [numbers=float64]:`, is the example's,
with the options and refusals of a declaration's:

```qvr
#! The posterior probability of a hypothesis after one observation.
#! example "a quarter prior in floating point" [numbers=float64]:
#!     expect posterior(0.25, 0.6, 0.2) == 0.5 within 1e-12
define posterior(prior : Real, hit : Real, false_alarm : Real) : Real !{} =
    let joint = prior * hit
    return joint / (joint + (1.0 - prior) * false_alarm)
```

Such an example is reported with the declaration it documents as its subject. A literate module
format registers its file suffix with
[`register_source_loader`][quivers.testing.runner.register_source_loader], and the examples its
prose carries run beside the module's own.

## Running tests

```bash
qvr test model.qvr
qvr test studies/example.qvr.md --root .
qvr test models/
qvr test --match posterior model.qvr
qvr test --json models/ > report.json
qvr test --no-cache model.qvr
```

A file argument names one module. A directory argument selects the QVR and literate QVR modules
below it. A module within a package is tested in its package's build, including its dependency
pins. For a module outside a package, imports are relative to the module file's directory.
Repeat `--root` to declare the directories to search explicitly, including with `--mutate`.

Each module is checked before its tests run, by the check
[`check_flat_program`][quivers.dsl.check_flat_program] that `quivers.dsl.load`,
`qvr check`, `qvr lock`, and `qvr build` make: its module layer through the checking program, every
declaration of the run-time program, the [theories, views, and models](theories.md), and the laws
of every signature a module matches. A module that this check refuses fails to load and runs no
test, whether or not it declares tests, so `qvr test` passes only modules that every other command
accepts. A module that needs a hole no link fills is checked through its checking program, and its
tests cannot run, since it has no run-time program. The verdict of a module that passes is kept in
the project cache under the key of its checked program, so a module checked once is not checked
again until its source or the compiler changes; `--no-cache` keeps verdicts for the one run.

The plain output prints one line per law the module satisfies, saying whether it was checked at
every assignment or tested and at how many cases: each equation of the theory of each
[model](theories.md#models) it declares, and each law of each signature a module matches
([signatures and functors §laws](signatures-and-functors.md#laws)). Then it prints one line per test, then the counterexample
and the failing expectation of each failure, and a summary. `--json` prints the report of
[`TestReport.to_data`][quivers.testing.runner.TestReport.to_data]: `ok`, the counts by status
(`passed`, `failed`, `error`, `cached`, `modules_failed`), the same counts per package, and per
module its path, the content hash of its code, its law reports, and one record per test. A test record holds its
kind, title, line, status, number domain, case count, whether it was exhaustive, its expectations
with both sides rendered, its message, its counterexample and shrink count, its content hash, and
whether its pass came from the cache. A test that fails reports `failed`. A test that cannot be
evaluated reports `error`: a term names nothing, an argument has the wrong type, an exact run meets
an inexact operation, or an option is ill-formed.

The exit status is 0 when every module loads and every test passes, and 1 otherwise. A pass is
cached under `$XDG_CACHE_HOME/quivers/tests` (or `~/.cache/quivers/tests`), and is reused only by the
same build of Quivers with the same dependencies. A failure is never
cached, and `--no-cache` runs every test.

## Mutation testing

`qvr test --mutate` asks whether the tests would notice a wrong module. It makes one small change
to the module's code at a time, a *mutant*, and runs every test against each mutant:

| Operator | Change |
| --- | --- |
| `drop-rule` | remove one inference rule of a deduction, or a top-level `rule` |
| `drop-entry` | remove one lexical entry |
| `swap-category` | give one lexical entry the category of the next entry with a different one |
| `constant` | replace an integer `n` by `n + 1` and by `n - 1`, a real `c` by `0` and `2c` (or `1` when `c` is zero), a truth value by its negation |

A mutant is *killed* when some test fails or errs against it. It is *invalid* when the compiler
rejects it, and it *survives* when every test still passes. A survivor is a change the tests cannot
tell from the original: a behavior the suite does not check, or a change that does not alter the
module's meaning. The module's tests must pass before any mutant runs.

```bash
qvr test --mutate suite.qvr
qvr test --mutate --operators drop-rule,drop-entry grammar.qvr
qvr test --mutate --json suite.qvr
```

`--operators` runs the mutants of the named operators only. For the module

```qvr
define posterior(prior : Real, hit : Real, false_alarm : Real) : Real !{} =
    let joint = prior * hit
    return joint / (joint + (1.0 - prior) * false_alarm)

define unchecked(flag : Bool) : Int !{} =
    if flag then
        return 7
    else
        return 9

test "posterior at a quarter" =
    expect posterior(1/4, 3/5, 1/5) == 1/2 exactly

test "unchecked runs" =
    expect unchecked(true) > 0
```

the exact test kills both mutants of the constant `1.0`, while the second test is too weak to
notice a change to `7` and nothing runs the `else` branch:

```text
suite.qvr: 2/6 mutants killed (0 rejected by the compiler)
  SURVIVED suite.qvr:7:15 constant: 7 -> 8
  SURVIVED suite.qvr:7:15 constant: 7 -> 6
  SURVIVED suite.qvr:9:15 constant: 9 -> 10
  SURVIVED suite.qvr:9:15 constant: 9 -> 8
```

The exit status is 1 when any mutant survives. The JSON report lists every mutant with its
operator, location, description, status, and the test that killed it.

## Python

```python
from pathlib import Path

from quivers.testing import ResultCache, run_paths
from quivers.testing.mutation import mutate_module

report = run_paths([Path("model.qvr")], cache=ResultCache())
assert report.ok, report.to_data()

mutation = mutate_module(Path("grammar.qvr"))
for mutant in mutation.survivors:
    print(mutant.line, mutant.description)
```

[`run_paths`][quivers.testing.runner.run_paths] returns a
[`TestReport`][quivers.testing.runner.TestReport];
[`mutate_module`][quivers.testing.mutation.mutate_module] returns a
[`MutationReport`][quivers.testing.mutation.MutationReport]. A run of one computation in the exact
domain passes [`NumberDomain.exact()`][quivers.qiec.numbers.NumberDomain.exact] to
[`run_named`][quivers.qiec.execution.run_named], whose real results are then
[`RationalTensor`][quivers.core.exact.RationalTensor] values.
