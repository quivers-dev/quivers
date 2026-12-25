# QVR language reference

The compiler parses and checks a `.qvr` file before executing, fitting, or transpiling its
declarations. Every executable declaration elaborates to the *Quivers Indexed Effect Core*
(QIEC), which represents indexed families, effect rows, and handlers. The
[reference machine](../../developer/qiec.md#reference-evaluator) interprets QIEC directly,
and the transpilers read it when lowering a program to a target. The
[QIEC developer note](../../developer/qiec.md) defines its checker, serialization, and
runtime interface.

A *computation* is a typed procedure that returns a value and may perform
[effects](https://en.wikipedia.org/wiki/Effect_system): requests, such as drawing a random value,
that a *handler* answers, possibly by resuming the suspended computation
[@plotkin2003algebraic; @plotkin2009handlers]. Its
*effect row* lists the effect instances it may still request [@leijen2014koka]. *Elaboration* is
the compiler step that rewrites a declaration into explicit QIEC terms. A `define` declaration
writes a computation directly, and a probabilistic `program`, a `deduction`, a `parser(...)`
built from rule schemata, and a structural `encoder`, `decoder`, or `loss` elaborate to
computations. Since every declaration reaches the same core, `qvr run`, `Program.run`, the REPL, the language server,
and the transpilers report the same types, [effect rows](effects-and-handlers.md#effect-rows),
and diagnostic codes.

## Pages

The reference is organized by declaration kind: each page gives the surface of the declarations
named in its row, with examples that compile.

### Families, values, and types

| Declarations | Page |
| --- | --- |
| `index`, `family` with its constructors, `pattern`; constructor values and `case` | [Types and indexed families](types-and-indexed-families.md) |
| `record`, record and variant values, row-polymorphic computations, function values, `where` | [Records, variants, and function values](records-variants-and-functions.qvr.md) |
| tensor types over finite types, `for` tabulations, selection by value, typed reductions, labeled data | [Tensors indexed by finite types](finite-axes.md) |
| `map`, `fold`, `traverse`, and normalization over tensors of fixed shape | [Finite collection expressions](collection-expressions.qvr.md) |
| solves, factorizations, spectral decompositions, matrix functions, and norms over batched matrices | [Dense linear algebra](linear-algebra.md) |

### Computations, effects, and programs

| Declarations | Page |
| --- | --- |
| `define`, calls, recursion, branching, pure and effectful binding | [Computations](computations.md) |
| `effect`, `instance`, `handler`, `effect_law`, effect rows | [Effects and handlers](effects-and-handlers.md) |
| `program` with draws, observations, calls, [marginalization](probabilistic-programs.md#exact-marginalization), groups, and scans | [Probabilistic programs](probabilistic-programs.md) |
| what parsers, deductions, and structural models elaborate to | [Generated computation graphs](generated-computations.md) |

### Object languages

| Declarations | Page |
| --- | --- |
| `syntax` with its `equations`, `judgment` | [Object languages: syntax, equations, and judgments](object-languages.md) |
| `notation`, `open notation`, quotations `[| ... |]` | [Notation and quotation](notation.md) |
| `meta define`, `meta import`, `static assert`, splices, `deriving` | [The meta phase and deriving](meta-and-deriving.md) |

### Deductions

| Declarations | Page |
| --- | --- |
| `deduction signature`, `deduction ... extends`, `rule` schemata and `rules` instantiations, generic code over extensions | [Composable deductions and rule schemata](composable-deductions.md) |
| `lexicon`, `categories`, polymorphic entries, `template`, `lexical rule`, `refines` | [Lexicons: polymorphic entries, lexical rules, and refinements](lexical-entries.md) |
| `index map`, named lexical entries, and `interpret ... [reindex=..., mapped=...]` | [Reindexed proof interpretations](../../guides/deduction.md#reindexed-proof-interpretations) |
| `semiring`, a deduction's semiring parameter `[S = I]` or `[S : T]` | [Semirings](semirings.md) |

### Modules and packages

| Declarations | Page |
| --- | --- |
| `import`, `open`, `export`, qualified and generated names | [Modules](modules.md) |
| `signature`, `module`, functors and their application, `:`, `:>`, `with`, module parameters, `implicit module` | [Signatures, functors, and module parameters](signatures-and-functors.md) |
| `hole`, `link`, `share`, and sites across instances | [Holes, linking, and sites](linking-and-sites.md) |
| `qvr.toml`, lockfiles, versions, indexes, dependency lenses, the grammar and language-model packages | [Packages, lockfiles, and versions](packages.md) |
| `qvr hash`, `qvr cache`, declaration identities and incremental builds | [Content identity and reuse](../../semantics/content-identity.md) |
| `experiment` with its data pins, inference method, seed, and sweeps | [Experiments](experiments.md) |
| `.qvr.md` documents, `qvr example` fences, prose references, woven results | [Literate modules](literate-modules.md) |

### Theories

| Declarations | Page |
| --- | --- |
| `theory`, `include`, sums, `renaming`, `hiding`, instantiation, `view`, `model`, `reduct`, `free` | [Theories, views, and models](theories.md) |

### Tests, holes, and tools

| Declarations | Page |
| --- | --- |
| `test`, `property`, `example`, exact evaluation, mutation runs | [Tests, properties, and examples](testing.md) |
| typed holes `?name`, goals, runs around holes | [Typed holes](typed-holes.md) |
| `qvr migrate`, grammar revision paths, and migrations of Markdown fences | [Migrating QVR source](../../guides/migration.md) |
| entry points, runtime providers, [execution traces](../../guides/inference-foundations.md#trace-and-sample-sites), the language server, targets | [Execution and tooling](execution-and-tooling.md) |

The production rules of the grammar are summarized in the
[QIEC fragment of the grammar](../../semantics/grammar.md#11-qiec-fragment).

## Parameter telescopes {#parameter-telescopes}

A *telescope* is an ordered parameter list whose later types may mention earlier
parameters [@debruijn1991telescopic]. QVR uses this structure to express dependencies
between an input's type and the indices or objects chosen for a computation.
The two stages are visible in both computation and program headers:

```text
define f[n : Nat](x : Real[Fin n]) : Real !{} = ...
program p[Row : FinSet](x : Real[Fin Row]) : Row -> Out
    ...
```

Parameter lists may use hanging multiline layout, and an explicit empty runtime
list is written `()`. The same list layout applies to a computation's static
and value telescopes and to a family's index telescope. Line breaks inside
the delimiters do not begin a body or change a parameter's stage.

The brackets contain static parameters used in checking and specialization.
The parentheses contain runtime values. A runtime value may vary between
executions of one specialized program; a static argument selects that program's
types and structure. Giving an argument implicitly is a separate question:
binding can recover an omitted extent from a tensor's checked shape, but that
extent still occupies the static context.

A program runtime parameter `(count : Nat)` is an integer value restricted to
nonnegative values. Its checked representation uses the arithmetic type `Int`
and retains the nonnegative restriction in the input contract. This differs
from `[n : Nat]`, which binds a static index and can determine a tensor shape.

A static telescope follows the declaration's name, before its runtime
parameters and type. A declaration option block, such as `[effects=[Sample]]`,
follows the type. Position and the binder form `name : kind` distinguish a
telescope from options, whose entries use names or `name=value`.

The table gives the corresponding interpretation for each declaration and application.

| Construct | Static information | Runtime information |
| --- | --- | --- |
| `define f[A : Type](x : A)` and `f[Real](value)` | type, index, or effect arguments in brackets | value parameters and arguments in parentheses |
| `program p[Row : FinSet](x : Real[Fin Row])` | shared QIEC static telescope, extended with object and morphism binders | covariates, responses, and scalar hyperparameters |
| `schema app[X, Y : Cat] : ...` and `rule app[X, Y] : ...` | category-pattern variables filled by static substitution | the resulting morphism's arguments, after matching |
| `C[A, n](field)`, or `C(field)` with the statics inferred | family parameters and constructor indices | constructor fields |
| parameterized effects and handlers | interfaces, indices, and types selected by their static telescopes | operation arguments, return values, and resumed values |
| `family Vec[A : Type](n : Nat) : Type` | both the uniform parameter `A` and the refinable index `n` | no value is given by declaring the family |
| `A[Fin n]` | element type and shape | tensor entries given by a value parameter |
| `contraction f(g : A -> B, ...)` | the declared types of its inputs | the morphisms given, composed under the contraction's wiring |

Parentheses thus do not universally mean runtime application. In a *family type*,
`Vec[A](n)` separates uniform parameters from indices that constructors and case
analysis refine; both belong to static type information. And a distribution
application such as `Normal(loc=mean, scale=sigma)` receives runtime distribution
parameters, though its named argument syntax differs from an ordinary positional call.
For instance, the `concentration` argument of a tail family is a runtime
real value, while `[n : Nat]` may fix the number of responses. A parameter
that changes a distribution's support is still a value parameter; it does
not become a static index merely because it is called a shape parameter.

Rule and schema variables use brackets because they are substituted in types
and patterns. A contraction's morphism inputs remain parenthesized because the
contraction combines the morphisms given. Likewise, names attached to an
encoder or decoder identify given components, rather than quantified type
variables. These forms retain their own typing rules while making the stage
of a program or computation parameter explicit.

Input annotations have no probabilistic effect. An annotation says which values
are admissible; `sample`, `observe`, `score`, and explicit effect requests say
what execution does. This separation lets a response and a covariate share one
type while retaining different roles in fitting and prediction.

Shared syntax does not imply that every executor supports every specialization.
The symbolic checker accepts QIEC type, effect, and index binders alongside
program object and morphism binders. The tensor compiler specializes supported
finite objects and natural-number extents; a structured computation may remain
a `CheckedProgram`, with its checked interface intact. The
[execution reference](execution-and-tooling.md) gives the separate capability boundary.

The shared binder sorts do not give every source application the same
argument grammar. A program call's `[...]` accepts names and
signed numeric literals, followed by kind checking. It does not accept
arbitrary structured type, effect, or index-constructor expressions there.
Typed `define` calls use the QIEC static-argument grammar. This is a
restriction of the program-call syntax, separate from what its
checked telescope can represent.

## A minimal mixed module

The module below declares an indexed family `Measurement`, whose type records whether a value is
present, an effect `Robust` with a handler `half_weight` that halves the value it is asked to
shrink, a pure computation `robustify` that installs that handler, and a probabilistic program
`observations` that calls `robustify`. Every handler in it has a body written in QVR, so it runs
with the built-in `core` [runtime provider](execution-and-tooling.md#runtime-providers) alone.

<!-- compile: qiec -->
```qvr
index Availability = Observed | Missing

family Measurement(s : Availability) : Type
    constructor Present : Real -> Measurement(Observed)
    constructor Absent : Measurement(Missing)

effect Robust
    shrink : Real -> Real

instance robust : Robust

handler half_weight for Robust : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    shrink(x : Real) resumes 1 =>
        resume(0.5 * x)

define robustify(x : Real) : Real !{} =
    handle robust with half_weight in
        let adjusted <- perform robust.shrink(x)
        return adjusted

object Row : FinSet 8

object Values : Real 1

program observations : Row -> Values
    let location <- sample Normal(loc=0.0, scale=2.0)
    let scale <- sample HalfNormal(scale=1.0)
    let centre <- robustify(location)
    observe y : Row <- Normal(loc=centre, scale=scale)
    return y

export observations
```

`robustify` and `observations` are both [entry points](execution-and-tooling.md#list-entry-points),
the named computations a module exposes to `qvr run` and `Program.run`. `observations` performs
effects through the two built-in [effect instances](effects-and-handlers.md#prelude-interfaces)
`random` and `score`, and each invocation installs a handler for both. The call to `robustify` is
pure because `half_weight` handles the only effect its body performs.

## Compilation and execution map

The diagram follows a source file from parsing to its two consumers. The *reference machine* is the
library's interpreter for QIEC, the closest standard notion being a definitional interpreter
[@reynolds1972definitional], and it fixes what a checked program means operationally
([reference machine](../../developer/qiec.md#reference-evaluator)). The transpilers lower the same
module to an intermediate representation (IR) shared by all targets and render it for each target.

```mermaid
flowchart TB
    subgraph AUTHOR["Source boundary"]
        direction LR
        S["QVR source<br/><small>qvr-source/v0.22</small>"] -->|parse| P["Quivers parser"] --> A["Typed source AST"]
    end
    subgraph CORE["Checked interchange boundary"]
        direction LR
        A -->|elaborate + check| Q["QIEC module<br/><small>qiec-core/v1alpha2</small>"]
        Q -->|serialize| J["qiec-json/v4"]
    end
    subgraph CONSUMERS["Consumers"]
        direction LR
        Q -->|evaluate| R["Reference machine"] --> C["qvr run · REPL · Program.run"]
        Q -->|lower| T["Target-independent IR"] --> H["11 host-language targets"]
    end
    class S qv-input
    class P,A,Q,J,T qv-checked
    class R,C,H qv-output
```

The three identifiers in the diagram name the source grammar, the core, and the serialized form.
They are listed under [format identifiers](execution-and-tooling.md#format-identifiers).

## Target support

The reference machine runs every well-typed computation and every distribution family. A computation
that calls a neural network, such as a structural
[encoder](../../guides/structural-compression-signatures-and-encoders.md#encoder-blocks), also
needs a runtime provider that holds the PyTorch module. A transpile target either emits the whole
reachable computation graph or refuses it with a stable `qiec:capability:*` diagnostic, and it never
drops an unsupported body. What each target accepts is listed under
[Transpilation](execution-and-tooling.md#transpilation).

## Tutorials and examples

The QVR tutorials on [indexed data and total functions](../../tutorials/qvr/09-indexed-data.md),
[effects and handlers](../../tutorials/qvr/10-effects-and-handlers.md),
[parsing as an effectful computation](../../tutorials/qvr/11-parsing-and-search.md), and
[tree autoencoders](../../tutorials/qvr/12-structural-autoencoders.md) build one feature
each. The [Tenure in Minimalist Parsing](../../examples/minimalist-parsing-tenure.md)
example uses a typed Minimalist Grammar proof to derive a predictor for a reading-time model.
