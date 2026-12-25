# Object languages

An *object language* is a language a QVR module describes and computes with. A
grammar's derivations may have lambda terms as meanings, for instance, or a model
may score the formulas of a logic. The syntax of the object language and a
relation such as typing are separate declarations. Up to five declarations
state the successive layers of the presentation.

1. a **binding signature** (`syntax Σ`), which fixes the terms;
2. an **equational theory** (an `equations` block of `Σ`), which fixes when two terms are equal and
   how a term computes;
3. **judgments** (`judgment J`), which relate terms by inference rules;
4. **notations** (`notation N for Σ`), which fix how terms are written and printed;
5. **derived instances** (`deriving (...) for Σ.S`), generic operations computed from the
   signature's description.

This chapter states what an object language denotes as a whole and how the layers depend on one
another. The pages it links state each layer precisely:

| Layer | Page |
| --- | --- |
| signatures, terms, and the generated operations | [Tree and graph autoencoders §1](structural.md#1-signatures) |
| equations, rewriting, normalization, saturation | [Equations and normalization](equations.md) |
| moded judgments, checking, inference, charts | [Judgments](judgments.md) |
| productions, reading, hygiene, printing | [Notation and quotation](notation.md) |
| descriptions, deriving handlers, naturality | [The meta phase and deriving](meta.md#descriptions-and-derived-operations) |

The standard library's `std.syntax.lambda` is a complete instance: a simply typed lambda
calculus with products and a [monad](https://ncatlab.org/nlab/show/monad), its computation rules as oriented equations, and a paper
notation (`λx. f x`, `⟨a, b⟩`, `m >>= λx. n`); `std.syntax.types` adds its typing judgment.

## Extension

`syntax Σ' extends Σ_1, ..., Σ_n` denotes the signature $\Sigma' = \Delta \cup \bigcup_i \Sigma_i$,
where $\Delta$ holds the declared sorts, constructors and equations and the union identifies symbols by
the syntax that declares them, so a shared $\Sigma_i$ is included once. Every constructor of $\Delta$
builds a sort of $\Delta$. A term of an inherited sort $S$ is thus a term of the $\Sigma_i$ that
declares it,

$$
T_{\Sigma'}(\Gamma)_S = T_{\Sigma_i}(\Gamma|_{\Sigma_i})_S,
$$

where $\Gamma|_{\Sigma_i}$ keeps the variables whose sorts $\Sigma_i$ has. The inclusion
$\Sigma_i \hookrightarrow \Sigma'$ is conservative in both senses: it adds no term to an inherited sort,
and since every equation of $\Delta$ relates terms of a sort of $\Delta$, no equality between
inherited terms. The family $\Sigma'.S$ is therefore the family $\Sigma_i.S$, and a function defined by
recursion on it stays total.

## 1. The layers and where they run

Every layer elaborates to something the checked core can run or the host can decide, and nothing
in an object language needs a core construct of its own.

```mermaid
flowchart TB
    S["syntax Σ<br/><small>sorts, constructors, binding arities</small>"] --> F["Families Σ.S<br/><small>checked QIEC data with Σ.S.var</small>"]
    S --> O["Generated term operations<br/><small>shift, subst, instantiate, occurs, eq, ord, hash, show</small>"]
    S --> E["equations<br/><small>oriented rules and laws</small>"]
    E --> T["Program.theories<br/><small>rewriting, NbE, e-graphs on the host</small>"]
    E --> N["Σ.S.normalize, Σ.S.equal_modulo<br/><small>checked computations, for rules in the supported fragment</small>"]
    S --> J["judgment J<br/><small>moded rules over Σ's terms</small>"]
    J --> P["Program.judgments<br/><small>checker, inferencer, chart under any semiring</small>"]
    J --> L["[lexicon=G]<br/><small>static check of a deduction's logical forms</small>"]
    S --> Q["notation N<br/><small>productions over Σ</small>"]
    Q --> R["quotations [| ... |]<br/><small>elaborated to constructor trees</small>"]
    Q --> W["Σ.S.show<br/><small>printing through open notations</small>"]
    F --> D["deriving<br/><small>Eq, Ord, Hash, Show, Fold, Quote, ...</small>"]
    class S,E,J,Q qv-input
    class F,O,N,R,W,D qv-checked
    class T,P,L qv-output
```

The split between the checked core and the host follows decidability. Everything that is a total
function of a term with a fixed shape of recursion (the structural operations, the normalizer of a
rule set in the supported fragment, a derived instance) is generated as a checked QIEC computation,
so programs, deductions, encoders, and every transpile target use it as ordinary code. A procedure
that searches (equality saturation, [normalization by evaluation](https://en.wikipedia.org/wiki/Normalisation_by_evaluation) over a typing judgment, derivation
search with unification) runs on the host, through
[`SignatureTheory`][quivers.structural.theories.theory.SignatureTheory] and
[`JudgmentSystem`][quivers.structural.theories.judgments.JudgmentSystem], and reports its result
with the evidence it found.

## 2. Terms

A binding signature $\Sigma$ declares sorts and constructors, and each argument of a constructor
has its own *binding arity*: the variables, each with a sort, that are in scope in that argument
and nowhere else. `Let : Term, (x : Term).Term -> Term` binds `x` in its second argument only. A
bound variable may be annotated by an earlier labeled argument of the same constructor,
`Lam : (ty : Type), (x : Term : ty).Term -> Term`, which records the variable's type in the term.
This is the many-sorted second-order abstract syntax of Fiore, Plotkin, and Turi
[@fiore1999abstract; @fiore2010second]: the terms of $\Sigma$ in a context $\Gamma$ form a
[presheaf](https://ncatlab.org/nlab/show/presheaf) over contexts, and the terms as a whole are the
[initial algebra](https://ncatlab.org/nlab/show/initial+algebra+of+an+endofunctor) of the
signature's endofunctor, so a definition by structural recursion that respects variables has
exactly one solution.

Terms are stored in [de Bruijn](https://en.wikipedia.org/wiki/De_Bruijn_index) form [@debruijn1972lambda]. Alpha-equivalent terms are thus
the same value, and alpha-equality, hashing, and ordering are structural. Renaming and
substitution are defined once for every signature by recursion on the binding arities, with one
index space for each sort of variables, as in Autosubst 2 [@stark2019autosubst]; the compiler
generates them per sort as checked computations
(`Σ.S.shift.V`, `Σ.S.subst.V`, `Σ.S.instantiate.V`, `Σ.S.occurs.V`), together with the structural
`Σ.S.eq`, `Σ.S.ord`, and `Σ.S.hash`, and `Σ.S.show`, which prints with fresh names. Each generated
operation agrees with its host counterpart in
[`quivers.structural.binding`][quivers.structural.binding] on every term, which the test suite checks
differentially ([structural §1.2.1](structural.md#121-generated-operations)).

The terms of each object sort are an ordinary checked family `Σ.S`, whose constructors are the
signature's constructors into `S` and the variable constructor `Σ.S.var(i)`. This is the decision
that makes an object language usable from the rest of QVR: a program samples terms, a deduction's
logical forms are terms, a `case` analyzes them with the exhaustiveness check of any family, and an
encoder folds them, with no conversion at any boundary.

## 3. Equality

An `equations` block turns $T_\Sigma$ into the terms of an
[equational theory](https://ncatlab.org/nlab/show/equational+theory): two terms are equal when the
equations prove them equal. Its oriented rules `l ~> r` and laws `l = r` are second-order
equations, whose metavariables may be applied to bound variables (`App(Lam(x. M[x]), N) ~> M[N]`)
[@fiore2010algebraic]. The theory is decided by three procedures, each chosen by the shape of the
equations it serves, never by constructor names ([equations](equations.md)):

* **Rewriting** decides the oriented rules. A left side must be a Miller pattern
  [@miller1991logic], so matching has at most one solution and the rules form a higher-order
  pattern rewrite system [@mayr1998higher]. Termination is proved by a recursive path order
  [@dershowitz1982orderings] or recorded as assumed, and every critical pair, computed by
  higher-order pattern unification, must join. A terminating system whose critical pairs all join
  is confluent, so its normal forms decide its equational theory [@hamana2017decidable]. A
  non-joining pair is refused with its peak and both normal forms.
* **Normalization by evaluation** decides the type-directed laws (eta, surjective pairing, the
  monad laws) over the typing judgment `[typing=J]` names [@berger1991inverse;
  @filinski2001normalization].
* **Equality saturation** in a slotted [e-graph](https://en.wikipedia.org/wiki/E-graph) decides the remaining laws that rename without
  substituting, such as commutativity under binders [@willsey2021egg; @schneider2025slotted].

Under a confluent terminating system, `innermost`, `outermost`, and
`nodewise` reach the same normal form. The choice of strategy changes the
work of normalization. The `nodewise` strategy normalizes each node as it is built from
normalized arguments, which suits a term assembled bottom up, such as the meaning of a derivation
built on a chart: no unreduced meaning is ever stored.

The status of each property is recorded, not presumed. Termination and confluence are
[`Proved`][quivers.core.laws.Proved] when the checks establish them and
[`Assumed`][quivers.core.laws.Assumed] when the block declares `assume terminating`; a
non-terminating system declared terminating may then loop, and the host normalizer raises
[`RewriteLimitExceeded`][quivers.structural.rewriting.RewriteLimitExceeded] at its step bound.

## 4. Relations between terms

A judgment $J(a_1 : S_1\ m_1, \ldots, a_n : S_n\ m_n)$ is a relation between terms of $\Sigma$,
presented by inference rules whose premises and conclusions are second-order patterns, with a mode
$m_i \in \{\mathtt{in}, \mathtt{out}\}$ for each argument [@dunfield2021bidirectional]. Its
denotation is the least relation closed under the rules, and the declaration gives that relation
three readings ([judgments](judgments.md)):

1. as a **procedure**, when the modes check: the inputs determine the outputs by a syntax-directed
   search with higher-order pattern unification, which checks a typing and infers a type;
2. as a **weighted deduction** over the judgment's instances, so the same rules run on the chart
   under any [semiring](https://en.wikipedia.org/wiki/Semiring), the Boolean semiring giving derivability and the log semiring a
   distribution over typings when rules carry `#[weight=w]`;
3. as a **static check**: with `[lexicon=G]`, every logical form of the deduction `G` must have a
   typing in the empty context, or `qvr check` fails at the entry.

The second reading is what joins object languages to the rest of the deduction machinery: a typing
relation is not a separate engine but one more deduction, evaluated by the agenda engine that runs
grammars ([weighted deduction](grammar.md)). A lexicon's `semantics Ty` reuses the third reading:
every written or synthesized meaning must have a typing in `Ty`
([lexicons §5](lexical-entries.md#5-semantic-types-and-the-typing-check)).

## 5. Concrete syntax

A notation is a set of productions over $\Sigma$, each a shape of tokens and holes with a template
term, ordered by a precedence graph. A quotation `[| λx. f x |]` denotes the unique term of the
sort it is checked at that the active productions read it as; no reading, or two, is refused with
the productions involved ([notation](notation.md)). Reading never changes the grammar: the parser
reads a quotation as a token tree, and its structure comes from the notations active where it
stands.

The term a quotation denotes is a constructor tree of $\Sigma$ in de Bruijn form, so a quotation is
a value of `Σ.S` like any other, and two quotations that differ by a renaming of bound names are
one value. Names introduced by a production and names written by the author are kept apart by sets
of scopes [@flatt2016binding], so a notation cannot capture an author's variable. Printing
inverts reading: `Σ.S.show` is generated from the notations the root module opens, and reading a
printed term gives the term back.

Notation is scoped to modules. `open notation N` activates `N` for the rest of the opening module
only, so a module never changes how another module's quotations read.

## 6. Generic operations

A family's *description* is the code of the [polynomial functor](https://ncatlab.org/nlab/show/polynomial+functor) whose initial algebra the family is
[@chapman2010levitation]. The signature sorts `Σ.S` are meta-phase families, so their descriptions
are available to deriving handlers, which compute instances (`Eq`, `Ord`, `Hash`, `Show`, `Fold`,
`Quote[T via q]`, `Arbitrary`) as meta computations over descriptions
([meta](meta.md#descriptions-and-derived-operations)). For a syntax sort, a derived `Show` calls
`Σ.S.show` and so prints through the open notations, and a derived `Hash` calls `Σ.S.hash`.

`Quote[T via q]` deserves a word, since it connects object languages to grammars. A [signature
morphism](../reference/qvr/meta-and-deriving.md#quote) $q$ assigns each constructor of a family a term of $T$, and the derived `quote` is the
[catamorphism](https://en.wikipedia.org/wiki/Catamorphism) with that algebra, so it is the unique structure-preserving map. Reifying a
deduction's items as terms of an object language is thus a fold determined by its clauses, and the
uniqueness of folds gives the naturality law along every deduction extension that keeps the
clauses ([composable deductions §6](composable-deductions.md#6-folds-and-naturality)).

## 7. Object languages across modules

`export syntax`, `export judgment`, and `export notation` make each layer a public name, so an
object language may be split across modules and composed by import: `std.syntax.lambda` declares
the terms, equations, and notation, and `std.syntax.types` imports it and declares the unification
of its types and its typing judgment. The layers keep their origin when imported, as every declaration does
([module calculus §7](module-calculus.md#7-composition-by-colimit-identity-by-origin)), so two
modules that import one syntax share its families and its generated operations, and a term built
by one is a value of the other's family.

A binding signature is not a [theory](theories.md) in the sense of the theory layer, and the two
are kept apart by design. A `theory` is a generalized algebraic theory, whose operations bind no
variables and whose models are finite interpretations; a `syntax` has binders and its equations
are decided by the rewriting, evaluation, and saturation procedures above. A `theory` describes
structures that many modules may realize; a `syntax` describes one language whose terms are data.

## 8. Guarantees and limits

The object-language layer guarantees:

1. **Alpha-invariance.** Every operation on terms (equality, hashing, ordering, normalization,
   printing, quotation, derived instances) respects [alpha-equivalence](https://ncatlab.org/nlab/show/alpha-equivalence), because terms are stored
   without bound names.
2. **Sound equality.** Every procedure reports two terms equal only when the equations prove them
   equal; rewriting is also complete for a confluent terminating rule set, and normalization by
   evaluation for the type-directed structures it recognizes.
3. **Recorded assumptions.** An unproved termination claim, and the confluence that rests on it,
   are recorded as assumed in the law registry, never as proved.
4. **Agreement.** Each generated checked computation agrees with its host counterpart, which the
   test suite checks differentially.

The limits are those of the procedures. Equality saturation stops at a limit, so a pair it cannot
relate is reported unequal, and the theory is not complete once saturation laws are present.
Higher-order unification outside the pattern fragment is refused rather than approximated. A
judgment's search is complete only when it terminates, which holds for syntax-directed rules; a
search that is not bounded by its inputs stops at a depth bound and reports it. And the checked
normalizer is generated only for rule sets in the supported fragment, so a theory outside it is
decided on the host alone.
